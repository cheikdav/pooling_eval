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

import gymnasium as gym
import numpy as np
import torch
from tqdm import tqdm

from src.config import ExperimentConfig
from src.env_utils import ALGORITHM_MAP, create_vec_env
from src.generate_data import collect_episodes_parallel, episodes_to_batch
from src.data_preprocessing import discounted_cumsum
from src.policy_gradient import compute_surrogate_gradient, full_data_ceiling, split_half_cosines


def get_full_state(env) -> Tuple[np.ndarray, np.ndarray]:
    return env.unwrapped.data.qpos.copy(), env.unwrapped.data.qvel.copy()


def restore_full_state(env, qpos: np.ndarray, qvel: np.ndarray):
    env.unwrapped.set_state(qpos, qvel)


def get_obs(env) -> np.ndarray:
    return env.unwrapped._get_obs()


# --- Mode 1: trajectories ---------------------------------------------------

def generate_trajectories(config: ExperimentConfig, model, env,
                          use_vec_normalize: bool, output_path: Path):
    n_total = config.evaluation.trajectories.n_total
    seed = config.evaluation.seed
    print(f"\nGenerating {n_total} trajectories (seed={seed})")

    np.random.seed(seed)
    torch.manual_seed(seed)

    episodes = collect_episodes_parallel(
        env, model, n_total,
        deterministic=config.data_generation.deterministic_policy,
        use_vec_normalize=use_vec_normalize,
        seed=seed,
    )
    batch = episodes_to_batch(episodes)
    np.savez_compressed(output_path, **batch)

    print(f"  Saved {n_total} trajectories to {output_path}")
    print(f"  Mean return: {batch['episode_returns'].mean():.2f} ± {batch['episode_returns'].std():.2f}")
    print(f"  Mean length: {batch['episode_lengths'].mean():.1f}")


# --- Mode 2: reset states ---------------------------------------------------

def generate_seed_trajectory(env_name: str, max_episode_steps: int,
                             policy_path: str, algorithm: str,
                             deterministic: bool, seed: int) -> Dict[str, np.ndarray]:
    """Roll out one episode under the policy, capturing per-step (qpos, qvel, obs, action)."""
    AlgorithmClass = ALGORITHM_MAP[algorithm]
    model = AlgorithmClass.load(policy_path)
    env = gym.make(env_name, max_episode_steps=max_episode_steps)
    env.reset(seed=seed)

    qposs, qvels, obss, actions = [], [], [], []
    obs = get_obs(env)
    done = truncated = False
    while not (done or truncated):
        qposs.append(env.unwrapped.data.qpos.copy())
        qvels.append(env.unwrapped.data.qvel.copy())
        obss.append(obs.copy())
        action, _ = model.predict(obs, deterministic=deterministic)
        actions.append(np.asarray(action).copy())
        obs, _, done, truncated, _ = env.step(action)

    env.close()
    return {
        'qpos': np.array(qposs),
        'qvel': np.array(qvels),
        'obs': np.array(obss),
        'actions': np.array(actions),
    }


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


def _rollout(env, model, qpos, qvel, gamma, max_steps, deterministic,
             vec_normalize, initial_action=None, record_steps=0):
    """Reset to (qpos, qvel), optionally play initial_action, then play policy until done.

    Returns the discounted return. If record_steps > 0, also returns the raw
    (unnormalized) observations and rewards of the first record_steps steps.
    """
    env.reset()
    restore_full_state(env, qpos, qvel)
    raw_obs = get_obs(env)
    normalize = (lambda o: vec_normalize.normalize_obs(o[None])[0]) if vec_normalize is not None else (lambda o: o)

    total = 0.0
    discount = 1.0
    step = 0
    done = truncated = False
    obs_list, rew_list = [], []

    def play(action):
        nonlocal raw_obs, total, discount, step, done, truncated
        if step < record_steps:
            obs_list.append(raw_obs.copy())
        raw_obs, reward, done, truncated, _ = env.step(action)
        if step < record_steps:
            rew_list.append(float(reward))
        total += discount * reward
        discount *= gamma
        step += 1

    if initial_action is not None:
        play(initial_action)
    while not (done or truncated) and step < max_steps:
        action, _ = model.predict(normalize(raw_obs), deterministic=deterministic)
        play(action)

    if record_steps > 0:
        return total, {
            'observations': np.array(obs_list, dtype=np.float32),
            'rewards': np.array(rew_list, dtype=np.float32),
        }
    return total


def _process_state(args):
    """Worker: V and Q rollouts for one state. Records first n_rollouts_keep Q-rollouts."""
    (state_idx, qpos, qvel, action, env_name, policy_path, algorithm,
     max_episode_steps, n_rollouts, n_rollouts_keep, keep_horizon, gamma, deterministic,
     vec_normalize_path) = args

    AlgorithmClass = ALGORITHM_MAP[algorithm]
    model = AlgorithmClass.load(policy_path)
    env = gym.make(env_name, max_episode_steps=max_episode_steps)

    vec_normalize = None
    if vec_normalize_path is not None and Path(vec_normalize_path).exists():
        from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
        dummy = DummyVecEnv([lambda: gym.make(env_name, max_episode_steps=max_episode_steps)])
        vec_normalize = VecNormalize.load(str(vec_normalize_path), dummy)
        vec_normalize.training = False
        vec_normalize.norm_reward = False

    max_steps = int(10 / (1 - gamma))

    v_returns = np.array([
        _rollout(env, model, qpos, qvel, gamma, max_steps, deterministic, vec_normalize)
        for _ in range(n_rollouts)
    ])

    q_returns = []
    kept_trajs = []
    for k in range(n_rollouts):
        if k < n_rollouts_keep:
            ret, traj = _rollout(env, model, qpos, qvel, gamma, max_steps, deterministic,
                                 vec_normalize, initial_action=action, record_steps=keep_horizon)
            kept_trajs.append(traj)
        else:
            ret = _rollout(env, model, qpos, qvel, gamma, max_steps, deterministic,
                           vec_normalize, initial_action=action)
        q_returns.append(ret)
    q_returns = np.array(q_returns)
    kept = None
    if kept_trajs:
        kept = {
            'observations': np.concatenate([t['observations'] for t in kept_trajs]),
            'rewards': np.concatenate([t['rewards'] for t in kept_trajs]),
            'lengths': np.array([len(t['rewards']) for t in kept_trajs], dtype=np.int32),
            'returns': q_returns[:len(kept_trajs)].copy(),
        }

    env.close()
    return state_idx, v_returns, q_returns, kept


def generate_reset_states(config: ExperimentConfig, policy_path: Path,
                          output_path: Path, rollouts_output_path: Path,
                          n_workers: int = None):
    rs = config.evaluation.reset_states
    gamma = config.value_estimators.training.gamma
    env_params = config.get_data_env_params()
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
    seed_trajs = []
    for i in range(rs.n_seed_trajectories):
        traj = generate_seed_trajectory(
            config.environment.name, env_params['max_episode_steps'],
            str(policy_path), config.policy.algorithm,
            deterministic=config.data_generation.deterministic_policy,
            seed=config.evaluation.seed + 1 + i,
        )
        seed_trajs.append(traj)
        print(f"  Trajectory {i}: T={len(traj['obs'])}")

    states = sample_states(seed_trajs, stride, rs.n_states_max)
    print(f"Sampled {len(states)} states from seed trajectories")

    vec_normalize_path = (
        policy_path.parent / "vec_normalize.pkl"
        if config.policy.use_vec_normalize else None
    )
    args_list = [
        (i, s['qpos'], s['qvel'], s['action'],
         config.environment.name, str(policy_path), config.policy.algorithm,
         env_params['max_episode_steps'], rs.n_rollouts, n_keep, keep_horizon, gamma,
         config.data_generation.deterministic_policy,
         str(vec_normalize_path) if vec_normalize_path else None)
        for i, s in enumerate(states)
    ]

    print(f"Computing V/Q ({rs.n_rollouts} rollouts each) for {len(states)} states "
          f"in parallel (n_workers={n_workers or 'all CPUs'})...")
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_workers) as pool:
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
        np.savez_compressed(rollouts_output_path, **rollouts_out)
        print(f"Saved {len(rollouts_out['lengths'])} Q-rollouts ({n_keep} per state, "
              f"first {keep_horizon} steps each) to {rollouts_output_path}")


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

    # Reference noise: gradients from random halves of the trajectories.
    n_splits = config.evaluation.gradient_reference.n_splits
    split_cos = np.array([])
    ceiling = np.nan
    if n_splits > 0 and len(obs_list) >= 2:
        adv_list = np.split(A, np.cumsum([len(o) for o in obs_list])[:-1])
        split_cos = split_half_cosines(model, [o.astype(np.float32) for o in obs_list],
                                       [a.astype(np.float32) for a in act_list], adv_list,
                                       n_splits, seed=config.evaluation.seed)
        ceiling = full_data_ceiling(split_cos.mean())
        print(f"Split-half cosine: {split_cos.mean():.3f} (range {split_cos.min():.3f}-"
              f"{split_cos.max():.3f} over {n_splits} splits); ceiling cos(ref, true) ~ {ceiling:.3f}")

    np.savez_compressed(output_path,
                        grad=grad,
                        baseline=baseline_type,
                        baseline_value=np.float64(b),
                        n_trajectories=np.int64(len(obs_list)),
                        n_transitions=np.int64(len(obs_flat)),
                        param_count=np.int64(len(grad)),
                        split_half_cos=split_cos,
                        ceiling=np.float64(ceiling))
    print(f"Saved reference gradient ({len(grad)} params, baseline_value={b:.3f}) to {output_path}")


# --- Main -------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate ground-truth evaluation data")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--policy-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Override eval data dir (default: registry-resolved {data_NNN}/eval_NNN/)")
    parser.add_argument("--n-workers", type=int, default=None,
                        help="Workers for reset-state rollouts (default: all CPUs)")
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
        AlgorithmClass = ALGORITHM_MAP[config.policy.algorithm]
        model = AlgorithmClass.load(policy_path)
        vec_normalize_path = (
            policy_path.parent / "vec_normalize.pkl"
            if config.policy.use_vec_normalize else None
        )
        env_params = config.get_data_env_params()
        env, use_vec_normalize = create_vec_env(
            config, n_envs=config.data_generation.n_envs,
            use_monitor=False, vec_normalize_path=vec_normalize_path,
            seed=config.evaluation.seed, **env_params,
        )
        generate_trajectories(config, model, env, use_vec_normalize,
                              output_dir / "trajectories.npz")
        env.close()

    if do_reset:
        generate_reset_states(config, policy_path,
                              output_dir / "reset_states.npz",
                              output_dir / "reset_states_rollouts.npz",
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
