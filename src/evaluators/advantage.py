"""Advantage-mode evaluation: A_GAE-λ on each Q-rollout vs ground-truth A, for all λ at once."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ExperimentConfig
from src.evaluators._common import lam_dir, load_v_estimator, predict_flat, results_root


def gae_at_start(rewards, values, lengths, gamma, lam):
    """A_GAE-λ at the first step of each rollout, vectorized over flat rollouts.

    A_0 = Σ_k (γλ)^k δ_k with δ_k = r_k + γ V(s_{k+1}) − V(s_k) and V = 0 after the
    last stored step (same convention as gae_advantage with last_value=0).
    """
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    next_values = np.append(values[1:], 0.0)
    next_values[starts[1:] - 1] = 0.0
    deltas = rewards + gamma * next_values - values
    pos = np.arange(len(rewards)) - np.repeat(starts, lengths)
    return np.add.reduceat(deltas * (gamma * lam) ** pos, starts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--n-episodes", type=int, required=True)
    parser.add_argument("--batch-idx", type=int, required=True)
    parser.add_argument("--lams", type=float, nargs="+", required=True, help="GAE lambdas")
    args = parser.parse_args()

    config = ExperimentConfig.from_yaml(args.config)
    gamma = config.value_estimators.training.gamma

    rollouts_path = config.get_eval_data_dir() / "reset_states_rollouts.npz"
    if not rollouts_path.exists():
        raise FileNotFoundError(
            f"reset_states_rollouts.npz not found at {rollouts_path}. "
            f"Set evaluation.reset_states.n_rollouts_keep > 0 and rerun generate_eval_data."
        )
    r = np.load(rollouts_path)
    lambda_max = float(r['lambda_max'])
    bad = [lam for lam in args.lams if lam > lambda_max and lam != 1.0]
    if bad:
        raise ValueError(f"Rollouts were stored for λ <= {lambda_max} (and λ = 1); cannot evaluate λ = {bad}")

    lengths = r['lengths'].astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    rewards = r['rewards'].astype(np.float64)

    estimator = load_v_estimator(config, args.method, args.n_episodes, args.batch_idx)
    values = predict_flat(estimator, r['observations']).astype(np.float64)

    for lam in args.lams:
        if lam == 1.0:
            a_preds = r['returns'] - values[starts]   # Σ γ^k r_k − V(s_0), full rollout
        else:
            a_preds = gae_at_start(rewards, values, lengths, gamma, lam)
        df = pd.DataFrame({
            'batch_name': str(args.batch_idx),
            'lambda': lam,
            'state_idx': r['state_idx'].astype(np.int64),
            'rollout_idx': r['rollout_idx'].astype(np.int64),
            'a_pred': a_preds,
        })
        out_dir = (results_root(config, args.method) / "advantage" / lam_dir(lam)
                   / str(args.n_episodes) / f"batch_{args.batch_idx}")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "predictions.parquet"
        df.to_parquet(out_path, index=False)
        print(f"Saved {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()
