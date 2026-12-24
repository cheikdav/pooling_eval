"""Generate ground-truth evaluation data.

Two independent modes (each enabled if its config block is non-trivial):

1. Trajectories: N on-policy rollouts saved as `trajectories.npz`. Used for
   the trajectory-viz mode and the PPO-gradient mode (which needs many
   trajectories for a low-variance gradient estimate).

2. Reset-states: sample states along a few seed trajectories, then for each
   state do many resets to estimate V(s), Q(s, a), A(s, a) = Q - V. Output
   saved as `reset_states.npz` with mean/std/stderr per estimate.

Output dir: {data_NNN}/eval_NNN/ (resolved via the registry from eval params).
"""

import argparse
import json
import multiprocessing as mp
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm

from src.config import ExperimentConfig
from src.env_utils import ALGORITHM_MAP
from src.generate_data import episodes_to_batch
from src.rollouts import BatchPolicy, collect_episodes, episode_seeds, make_envs, run_batch, worker, worker_pool
from src.data_preprocessing import discounted_cumsum
from src.policy_gradient import compute_surrogate_gradient


# Rollouts per run_batch call in reset-state mode (all start from the same state).
ROLLOUT_BATCH = 100


# --- Mode 1: trajectories ---------------------------------------------------

def _collect_chunk(job):
    n, seed = job
    w = worker()
    return collect_episodes(w['config'], w['policy'], n, seed)


def generate_trajectories(config: ExperimentConfig, policy_path: Path, output_path: Path,
                          n_workers: int = None):
    n_total = config.evaluation.trajectories.n_total
    seed = config.evaluation.seed
    n_workers = min(n_workers or mp.cpu_count(), n_total)
    print(f"\nGenerating {n_total} trajectories (seed={seed}, {n_workers} workers)")

    sizes = [len(c) for c in np.array_split(np.arange(n_total), n_workers)]
    jobs = [(n, int(episode_seeds(seed, 1, k)[0])) for k, n in enumerate(sizes)]
    with worker_pool(config, policy_path, n_workers) as pool:
        episodes = [ep for chunk in pool.map(_collect_chunk, jobs) for ep in chunk]
    batch = episodes_to_batch(episodes)
    np.savez_compressed(output_path, **batch)

    print(f"  Saved {n_total} trajectories to {output_path}")
    print(f"  Mean return: {batch['episode_returns'].mean():.2f} ± {batch['episode_returns'].std():.2f}")
    print(f"  Mean length: {batch['episode_lengths'].mean():.1f}")


# --- Mode 2: reset states ---------------------------------------------------

def generate_seed_trajectories(config: ExperimentConfig, policy: BatchPolicy) -> List[Dict[str, np.ndarray]]:
    """Seed trajectories with simulator state, used to sample reset states."""
    n = config.evaluation.reset_states.n_seed_trajectories
    seeds = [config.evaluation.seed + 1 + i for i in range(n)]
    torch.manual_seed(config.evaluation.seed)
    envs = make_envs(config, n)
    results = run_batch(envs, policy, gamma=1.0, seeds=seeds, record_sim_state=True)
    return [{'qpos': r['qpos'], 'qvel': r['qvel'], 'obs': r['observations'], 'actions': r['actions']}
            for r in results]


def sample_states(trajectories: List[Dict[str, np.ndarray]],
                  stride: int, n_states_max: int) -> List[Dict[str, np.ndarray]]:
    """Subsample states with given stride; cap at n_states_max via uniform thinning."""
    states = []
    for traj in trajectories:
        T = len(traj['obs'])
        for t in range(0, T, stride):
            states.append({
                'qpos': traj['qpos'][t],
                'qvel': traj['qvel'][t],
                'obs': traj['obs'][t],
                'action': traj['actions'][t],
            })
    if n_states_max > 0 and len(states) > n_states_max:
        idx = np.linspace(0, len(states) - 1, n_states_max).astype(int)
        states = [states[i] for i in idx]
    return states


def rollout_keep_horizon(gamma: float, lambda_max: float, tol: float = 1e-6) -> int:
    """Steps of a Q-rollout to store so GAE-λ at step 0 is exact up to `tol`.

    A_GAE-λ(s_0) = Σ_k (γλ)^k δ_k, so steps with (γλ)^k < tol are negligible for
    every λ <= lambda_max. λ = 1 is handled separately from the stored full return.
    """
    return int(np.ceil(np.log(tol) / np.log(gamma * lambda_max)))


def _process_state(args):
    """Worker task: V and Q rollouts for one state. Keeps the first n_rollouts_keep Q-rollouts."""
    state_idx, qpos, qvel, action, n_rollouts, n_keep, keep_horizon, gamma, seed = args
    w = worker()
    policy = w['policy']
    envs = w.setdefault('envs', make_envs(w['config'], ROLLOUT_BATCH))
    max_steps = int(10 / (1 - gamma))
    torch.manual_seed(int(episode_seeds(seed, 1, state_idx)[0]))

    def rollouts(kind, first_action=None):
        returns, kept = [], []
        for c, start in enumerate(range(0, n_rollouts, ROLLOUT_BATCH)):
            b = min(ROLLOUT_BATCH, n_rollouts - start)
            record = keep_horizon if (first_action is not None and start < n_keep) else 0
            results = run_batch(envs[:b], policy, gamma, seeds=episode_seeds(seed, b, state_idx, kind, c),
                                start_state=(qpos, qvel), first_action=first_action,
                                max_steps=max_steps, record_steps=record,
                                record_fields=('observations', 'rewards'))
            returns += [r['return'] for r in results]
            kept += [{'observations': r['observations'].astype(np.float32),
                      'rewards': r['rewards'].astype(np.float32)}
                     for k, r in enumerate(results) if start + k < n_keep and record]
        return np.array(returns), kept

    v_returns, _ = rollouts(kind=0)
    q_returns, kept_rollouts = rollouts(kind=1, first_action=action)
    kept = None
    if kept_rollouts:
        kept = {
            'observations': np.concatenate([r['observations'] for r in kept_rollouts]),
            'rewards': np.concatenate([r['rewards'] for r in kept_rollouts]),
            'lengths': np.array([len(r['rewards']) for r in kept_rollouts], dtype=np.int32),
            'returns': q_returns[:len(kept_rollouts)].copy(),
        }
    return state_idx, v_returns, q_returns, kept


def generate_reset_states(config: ExperimentConfig, policy_path: Path,
                          output_path: Path, rollouts_output_dir: Path,
                          n_workers: int = None):
    rs = config.evaluation.reset_states
    gamma = config.value_estimators.training.gamma
    n_keep = min(rs.n_rollouts_keep, rs.n_rollouts)
    keep_horizon = rollout_keep_horizon(gamma, rs.rollouts_keep_lambda_max)

    stride = rs.state_stride
    if stride == "auto":
        stride = max(1, int(0.1 / (1 - gamma)))
    stride = int(stride)

    print(f"\nReset-states mode: stride={stride}, n_seed_trajectories={rs.n_seed_trajectories}, "
          f"n_states_max={rs.n_states_max}, n_rollouts={rs.n_rollouts}, n_rollouts_keep={n_keep}, "
          f"keep_horizon={keep_horizon} (lambda_max={rs.rollouts_keep_lambda_max})")

    print("Generating seed trajectories...")
    seed_trajs = generate_seed_trajectories(config, BatchPolicy(config, policy_path, config.data_generation.deterministic_policy))
    for i, traj in enumerate(seed_trajs):
        print(f"  Trajectory {i}: T={len(traj['obs'])}")

    states = sample_states(seed_trajs, stride, rs.n_states_max)
    print(f"Sampled {len(states)} states from seed trajectories")

    args_list = [
        (i, s['qpos'], s['qvel'], s['action'], rs.n_rollouts, n_keep, keep_horizon, gamma,
         config.evaluation.seed)
        for i, s in enumerate(states)
    ]

    print(f"Computing V/Q ({rs.n_rollouts} rollouts each, batches of {ROLLOUT_BATCH}) for "
          f"{len(states)} states (n_workers={n_workers or 'all CPUs'})...")
    with worker_pool(config, policy_path, n_workers) as pool:
        results = list(tqdm(pool.imap(_process_state, args_list),
                            total=len(args_list), desc="States"))

    results.sort(key=lambda r: r[0])
    n_states = len(results)
    n = rs.n_rollouts

    out = {
        'states': np.stack([s['obs'] for s in states]),
        'qpos': np.stack([s['qpos'] for s in states]),
        'qvel': np.stack([s['qvel'] for s in states]),
        'actions': np.stack([np.atleast_1d(s['action']) for s in states]),
        'v_mean': np.zeros(n_states),
        'v_std': np.zeros(n_states),
        'v_stderr': np.zeros(n_states),
        'q_mean': np.zeros(n_states),
        'q_std': np.zeros(n_states),
        'q_stderr': np.zeros(n_states),
        'advantage_mean': np.zeros(n_states),
        'advantage_stderr': np.zeros(n_states),
    }

    kept_list = []
    for state_idx, v, q, kept in results:
        out['v_mean'][state_idx] = v.mean()
        out['v_std'][state_idx] = v.std(ddof=1)
        out['v_stderr'][state_idx] = out['v_std'][state_idx] / np.sqrt(n)
        out['q_mean'][state_idx] = q.mean()
        out['q_std'][state_idx] = q.std(ddof=1)
        out['q_stderr'][state_idx] = out['q_std'][state_idx] / np.sqrt(n)
        out['advantage_mean'][state_idx] = out['q_mean'][state_idx] - out['v_mean'][state_idx]
        out['advantage_stderr'][state_idx] = np.sqrt(
            out['v_stderr'][state_idx] ** 2 + out['q_stderr'][state_idx] ** 2
        )
        if kept is not None:
            kept['state_idx'] = np.full(len(kept['lengths']), state_idx, dtype=np.int32)
            kept['rollout_idx'] = np.arange(len(kept['lengths']), dtype=np.int32)
            kept_list.append(kept)

    np.savez_compressed(output_path, **out)
    print(f"Saved reset-states ground truth to {output_path}")
    print(f"  V: mean={out['v_mean'].mean():.3f}, mean_stderr={out['v_stderr'].mean():.3f}")
    print(f"  Q: mean={out['q_mean'].mean():.3f}, mean_stderr={out['q_stderr'].mean():.3f}")
    print(f"  A: mean={out['advantage_mean'].mean():.3f}, mean_stderr={out['advantage_stderr'].mean():.3f}")

    if n_keep > 0:
        # Flat float32 arrays; rollout i spans lengths[i] rows. Only the first
        # keep_horizon steps are stored; `returns` is the full discounted return.
        rollouts_out = {k: np.concatenate([d[k] for d in kept_list]) for k in kept_list[0]}
        rollouts_out.update(keep_horizon=np.int64(keep_horizon), gamma=np.float64(gamma),
                            lambda_max=np.float64(rs.rollouts_keep_lambda_max))
        # One uncompressed .npy per array so evaluators can memory-map them
        # (compression saved ~10% on these floats but cost a full decompress per load).
        rollouts_output_dir.mkdir(parents=True, exist_ok=True)
        for name, array in rollouts_out.items():
            np.save(rollouts_output_dir / f"{name}.npy", array)
        print(f"Saved {len(rollouts_out['lengths'])} Q-rollouts ({n_keep} per state, "
              f"first {keep_horizon} steps each) to {rollouts_output_dir}")


# --- Reference gradient (eval-data level) -----------------------------------

def generate_reference_gradient(config: ExperimentConfig, policy_path: Path,
                                trajectories_path: Path, output_path: Path):
    """Compute g_true_ref = ∇θ E[A · log π_θ] with unbiased A on all trajectories.

    A_t = G_t − b(s_t) where b is a state-only baseline (any baseline preserves
    unbiasedness; we use the configured choice for variance reduction only).
    """
    gamma = config.value_estimators.training.gamma
    baseline_type = config.evaluation.gradient_reference.baseline

    print(f"\nComputing reference gradient (baseline={baseline_type}, gamma={gamma})...")
    AlgorithmClass = ALGORITHM_MAP[config.policy.algorithm]
    model = AlgorithmClass.load(policy_path, device='cpu')
    for p in model.policy.parameters():
        p.requires_grad_(True)

    batch = np.load(trajectories_path, allow_pickle=True)
    obs_list = list(batch['observations'])
    act_list = list(batch['actions'])
    rew_list = list(batch['rewards'])

    G_per_traj = [discounted_cumsum(r, gamma) for r in rew_list]
    G = np.concatenate(G_per_traj, axis=0)
    obs_flat = np.concatenate(obs_list, axis=0).astype(np.float32)
    act_flat = np.concatenate(act_list, axis=0).astype(np.float32)

    if baseline_type == "batch_mean":
        b = float(G.mean())
    elif baseline_type == "zero":
        b = 0.0
    else:
        raise ValueError(f"Unknown baseline: {baseline_type}")
    A = (G - b).astype(np.float32)

    grad = compute_surrogate_gradient(model, obs_flat, act_flat, A)

    np.savez_compressed(output_path,
                        grad=grad,
                        baseline=baseline_type,
                        baseline_value=np.float64(b),
                        n_trajectories=np.int64(len(obs_list)),
                        n_transitions=np.int64(len(obs_flat)),
                        param_count=np.int64(len(grad)))
    print(f"Saved reference gradient ({len(grad)} params, baseline_value={b:.3f}) to {output_path}")


# --- Main -------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate ground-truth evaluation data")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--policy-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Override eval data dir (default: registry-resolved {data_NNN}/eval_NNN/)")
    parser.add_argument("--n-workers", type=int, default=None,
                        help="Parallel worker processes (default: all CPUs)")
    parser.add_argument("--mode", type=str, default="all",
                        choices=["all", "trajectories", "reset_states", "reference_gradient"])
    args = parser.parse_args()

    config = ExperimentConfig.from_yaml(args.config)
    policy_path = args.policy_path or config.get_policy_dir() / "policy_final.zip"
    output_dir = args.output_dir or config.get_eval_data_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Eval data output dir: {output_dir}")

    do_traj = args.mode in ("all", "trajectories") and config.evaluation.trajectories.n_total > 0
    do_reset = args.mode in ("all", "reset_states") and config.evaluation.reset_states.n_seed_trajectories > 0
    do_grad = args.mode in ("all", "reference_gradient") and config.evaluation.trajectories.n_total > 0

    if do_traj:
        generate_trajectories(config, policy_path, output_dir / "trajectories.npz", args.n_workers)

    if do_reset:
        generate_reset_states(config, policy_path,
                              output_dir / "reset_states.npz",
                              output_dir / "reset_states_rollouts",
                              args.n_workers)

    if do_grad:
        generate_reference_gradient(config, policy_path,
                                    output_dir / "trajectories.npz",
                                    output_dir / "reference_gradient.npz")

    metadata = {
        'experiment_id': config.experiment_id,
        'gamma': config.value_estimators.training.gamma,
        'evaluation': {
            'trajectories': {
                'n_total': config.evaluation.trajectories.n_total,
                'n_save': config.evaluation.trajectories.n_save,
            },
            'reset_states': {
                'n_seed_trajectories': config.evaluation.reset_states.n_seed_trajectories,
                'state_stride': config.evaluation.reset_states.state_stride,
                'n_states_max': config.evaluation.reset_states.n_states_max,
                'n_rollouts': config.evaluation.reset_states.n_rollouts,
                'n_rollouts_keep': config.evaluation.reset_states.n_rollouts_keep,
            },
            'gradient_reference': {
                'baseline': config.evaluation.gradient_reference.baseline,
            },
            'seed': config.evaluation.seed,
        },
    }
    with open(output_dir / "eval_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"\nDone. Metadata at {output_dir / 'eval_metadata.json'}")


if __name__ == "__main__":
    main()
