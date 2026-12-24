"""Advantage-mode evaluation: A_GAE-λ on each Q-rollout vs ground-truth A.

One job evaluates several estimators for all λ, reading the stored rollouts once,
one chunk at a time."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ExperimentConfig
from src.evaluators._common import lam_dir, load_rollouts, load_v_estimator, predict_flat, results_root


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


def rollout_chunks(lengths: np.ndarray, max_steps: int):
    """Split flat rollouts into ranges of whole rollouts with at most max_steps steps
    (or one rollout, if longer). Yields (first, end) rollout and (start, stop) step indices."""
    ends = np.cumsum(lengths)
    first = 0
    while first < len(lengths):
        start = int(ends[first - 1]) if first else 0
        end = max(int(np.searchsorted(ends, start + max_steps, side='right')), first + 1)
        yield first, end, start, int(ends[end - 1])
        first = end


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--n-episodes", type=int, required=True)
    parser.add_argument("--batch-idx", type=int, nargs="+", required=True,
                        help="Batches whose estimators to evaluate (the rollouts are read once for all)")
    parser.add_argument("--lams", type=float, nargs="+", required=True, help="GAE lambdas")
    parser.add_argument("--chunk-steps", type=int, default=4_000_000,
                        help="Stored steps read and processed at a time (bounds memory)")
    args = parser.parse_args()

    config = ExperimentConfig.from_yaml(args.config)
    gamma = config.value_estimators.training.gamma

    r = load_rollouts(config.get_eval_data_dir() / "reset_states_rollouts")
    lambda_max = float(r['lambda_max'])
    bad = [lam for lam in args.lams if lam > lambda_max and lam != 1.0]
    if bad:
        raise ValueError(f"Rollouts were stored for λ <= {lambda_max} (and λ = 1); cannot evaluate λ = {bad}")

    lengths = np.asarray(r['lengths'], dtype=np.int64)
    returns = np.asarray(r['returns'])
    estimators = {b: load_v_estimator(config, args.method, args.n_episodes, b) for b in args.batch_idx}
    a_preds = {(b, lam): np.empty(len(lengths)) for b in estimators for lam in args.lams}

    for first, end, start, stop in rollout_chunks(lengths, args.chunk_steps):
        obs = np.asarray(r['observations'][start:stop])
        rewards = np.asarray(r['rewards'][start:stop], dtype=np.float64)
        chunk_lengths = lengths[first:end]
        chunk_starts = np.concatenate([[0], np.cumsum(chunk_lengths)[:-1]])
        for b, estimator in estimators.items():
            values = predict_flat(estimator, obs).astype(np.float64)
            for lam in args.lams:
                if lam == 1.0:   # Σ γ^k r_k − V(s_0), full rollout
                    a_preds[b, lam][first:end] = returns[first:end] - values[chunk_starts]
                else:
                    a_preds[b, lam][first:end] = gae_at_start(rewards, values, chunk_lengths, gamma, lam)

    state_idx = np.asarray(r['state_idx'], dtype=np.int64)
    rollout_idx = np.asarray(r['rollout_idx'], dtype=np.int64)
    for (b, lam), a_pred in a_preds.items():
        df = pd.DataFrame({
            'batch_name': str(b),
            'lambda': lam,
            'state_idx': state_idx,
            'rollout_idx': rollout_idx,
            'a_pred': a_pred,
        })
        out_dir = (results_root(config, args.method) / "advantage" / lam_dir(lam)
                   / str(args.n_episodes) / f"batch_{b}")
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "predictions.parquet"
        df.to_parquet(out_path, index=False)
        print(f"Saved {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()
