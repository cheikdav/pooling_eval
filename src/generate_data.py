"""Generate episode data using a trained policy."""

import argparse
import json
import multiprocessing as mp
import numpy as np
from pathlib import Path
from typing import Dict, List

from src.config import ExperimentConfig
from src.env_utils import ALGORITHM_MAP
from src.rollouts import collect_episodes, worker, worker_pool


def episodes_to_batch(episodes: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Convert a list of episode dicts into batch dict format."""
    batch_data = {
        'observations': [],
        'actions': [],
        'rewards': [],
        'dones': [],
        'next_observations': [],
        'truncated': [],
        'episode_lengths': [],
        'episode_returns': [],
    }

    for episode in episodes:
        for key in episode:
            batch_data[key].append(episode[key])
        batch_data['episode_lengths'].append(len(episode['rewards']))
        batch_data['episode_returns'].append(episode['rewards'].sum())

    for key in batch_data.keys():
        if key not in ['episode_lengths', 'episode_returns', 'truncated']:
            batch_data[key] = np.array(batch_data[key], dtype=object)
    batch_data['truncated'] = np.array(batch_data['truncated'], dtype=bool)
    batch_data['episode_lengths'] = np.array(batch_data['episode_lengths'])
    batch_data['episode_returns'] = np.array(batch_data['episode_returns'])
    return batch_data


def save_and_log_batch(batch_data: dict, output_path: Path, batch_name: str) -> dict:
    """Save batch data and return statistics."""
    np.savez_compressed(output_path, **batch_data)

    mean_return = batch_data['episode_returns'].mean()
    std_return = batch_data['episode_returns'].std()
    mean_length = batch_data['episode_lengths'].mean()

    print(f"  Mean return: {mean_return:.2f} ± {std_return:.2f}")
    print(f"  Mean episode length: {mean_length:.1f}\n")

    return {
        'name': batch_name,
        'mean_return': mean_return,
        'std_return': std_return,
        'mean_length': mean_length,
    }


def _compute_batch_seeds(config: ExperimentConfig):
    """Compute deterministic seed assignments for tuning + training batches."""
    base = config.data_generation.seed
    seeds = {}
    idx = 0

    if config.data_generation.tuning_episodes > 0:
        seeds['tuning'] = base + idx
        idx += 1

    seeds['training'] = []
    for i in range(config.data_generation.n_batches):
        seeds['training'].append(base + idx)
        idx += 1

    return seeds


def _collect_and_save_batch(job) -> list:
    """Worker task: collect n_train + n_val episodes and save them as two batch files."""
    batch_name, n_train, n_val, seed, output_dir = job
    w = worker()
    episodes = collect_episodes(w['config'], w['policy'], n_train + n_val, seed)
    parts = [(batch_name, episodes[:n_train])]
    if n_val > 0:
        parts.append((f"{batch_name}_validation", episodes[n_train:]))
    stats = []
    for name, eps in parts:
        s = save_and_log_batch(episodes_to_batch(eps), Path(output_dir) / f"{name}.npz", name)
        stats.append({**s, 'batch_seed': seed})
    return stats


def generate_data(config: ExperimentConfig, policy_path: Path, output_dir: Path,
                  phase: str = "all", start_batch_idx: int = 0, end_batch_idx: int = None,
                  n_workers: int = None):
    """Generate episode batches using the trained policy, one batch per worker task.

    Phases:
        "all" — tuning + training
        "tuning" — only batch_tuning (+ validation)
        "training" — only regular batches (respects start/end_batch_idx)
    """
    valid_phases = ("all", "tuning", "training")
    if phase not in valid_phases:
        raise ValueError(f"Invalid phase '{phase}'. Must be one of {valid_phases}")
    if config.policy.algorithm not in ALGORITHM_MAP:
        raise ValueError(f"Unknown algorithm: {config.policy.algorithm}")

    output_dir.mkdir(parents=True, exist_ok=True)
    policy_metadata = {}
    policy_metadata_path = policy_path.parent / "policy_metadata.json"
    if policy_metadata_path.exists():
        with open(policy_metadata_path, 'r') as f:
            policy_metadata = json.load(f)

    dg = config.data_generation
    batch_seeds = _compute_batch_seeds(config)
    jobs = []
    if phase in ("all", "tuning") and 'tuning' in batch_seeds:
        jobs.append(("batch_tuning", dg.tuning_episodes, dg.validation_episodes_per_batch,
                     batch_seeds['tuning'], str(output_dir)))
    if phase in ("all", "training"):
        for i in range(dg.n_batches):
            if i < start_batch_idx or (end_batch_idx is not None and i >= end_batch_idx):
                continue
            jobs.append((f"batch_{i}", dg.episodes_per_batch, dg.validation_episodes_per_batch,
                         batch_seeds['training'][i], str(output_dir)))

    print(f"\nGenerating data using policy from {policy_path}")
    print(f"Environment: {config.environment.name} | phase: {phase} | "
          f"deterministic policy: {dg.deterministic_policy} | batches: {len(jobs)}")
    print(f"Output directory: {output_dir}\n")

    with worker_pool(config, policy_path, min(n_workers or mp.cpu_count(), max(len(jobs), 1))) as pool:
        all_batch_stats = [s for stats in pool.imap(_collect_and_save_batch, jobs) for s in stats]
    total_episodes = sum(n_train + n_val for _, n_train, n_val, _, _ in jobs)

    np.savez(output_dir / "data_statistics.npz", batch_stats=all_batch_stats,
             config_seed=dg.seed, total_episodes=total_episodes)

    data_metadata = {
        'policy_path': str(policy_path),
        'deterministic_policy': dg.deterministic_policy,
        'total_episodes': int(total_episodes),
        'n_batches': dg.n_batches,
        'episodes_per_batch': dg.episodes_per_batch,
        'tuning_episodes': dg.tuning_episodes,
        'validation_episodes_per_batch': dg.validation_episodes_per_batch,
        'seed': dg.seed,
        'policy_metadata': policy_metadata,
    }
    metadata_path = output_dir / "data_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(data_metadata, f, indent=2)
    print(f"Data generation complete! {total_episodes} episodes saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Generate episode data using trained policy")
    parser.add_argument("--config", type=Path, required=True, help="Path to config YAML file")
    parser.add_argument("--policy-path", type=Path, default=None,
                        help="Path to trained policy (default: experiments/<experiment_id>/policy/policy_final.zip)")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory (default: experiments/<experiment_id>/data)")
    parser.add_argument("--phase", type=str, default="all", choices=["all", "tuning", "training"],
                        help="Which data to generate (default: all)")
    parser.add_argument("--start-batch-idx", type=int, default=0,
                        help="Skip training batches before this index (for resuming)")
    parser.add_argument("--end-batch-idx", type=int, default=None,
                        help="Stop after this training batch index (exclusive)")
    parser.add_argument("--n-workers", type=int, default=None,
                        help="Parallel worker processes, one batch each at a time (default: all CPUs)")
    args = parser.parse_args()

    config = ExperimentConfig.from_yaml(args.config)

    policy_path = args.policy_path or config.get_policy_dir() / "policy_final.zip"
    output_dir = args.output_dir or config.get_data_dir()

    output_dir.mkdir(parents=True, exist_ok=True)
    config.save(output_dir / "config.yaml")

    generate_data(config, policy_path, output_dir,
                  phase=args.phase,
                  start_batch_idx=args.start_batch_idx,
                  end_batch_idx=args.end_batch_idx,
                  n_workers=args.n_workers)


if __name__ == "__main__":
    main()
