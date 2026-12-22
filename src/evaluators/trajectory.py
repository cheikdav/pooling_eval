"""Trajectory-mode evaluation: V_est at every step of saved trajectories + MC return."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ExperimentConfig
from src.data_preprocessing import discounted_cumsum
from src.evaluators._common import load_v_estimator, predict_episodes, results_root


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--n-episodes", type=int, required=True)
    parser.add_argument("--batch-idx", type=int, required=True)
    args = parser.parse_args()

    config = ExperimentConfig.from_yaml(args.config)
    gamma = config.value_estimators.training.gamma
    n_save = config.evaluation.trajectories.n_save

    traj_path = config.get_eval_data_dir() / "trajectories.npz"
    batch = np.load(traj_path, allow_pickle=True)
    obs_list = list(batch['observations'])[:n_save]
    rew_list = list(batch['rewards'])[:n_save]

    estimator = load_v_estimator(config, args.method, args.n_episodes, args.batch_idx)

    lengths = np.array([len(o) for o in obs_list], dtype=np.int64)
    flat = lambda arrays: np.concatenate([np.empty(0)] + list(arrays)).astype(np.float64)
    df = pd.DataFrame({
        'episode_idx': np.repeat(np.arange(len(lengths), dtype=np.int64), lengths),
        't': np.arange(lengths.sum(), dtype=np.int64) - np.repeat(np.cumsum(lengths) - lengths, lengths),
        'batch_name': str(args.batch_idx),
        'v_pred': flat(predict_episodes(estimator, obs_list)),
        'mc_return': flat(discounted_cumsum(rew, gamma) for rew in rew_list),
    })
    out_dir = results_root(config, args.method) / "trajectory" / str(args.n_episodes) / f"batch_{args.batch_idx}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "predictions.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()
