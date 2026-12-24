"""Select the best sweep trial and write its hyperparameters to the results tree.

Reads the per-(trial, episode count) JSON files written by `src.sweep`, ranks
trials by mean normalized loss across episode counts, and writes the winner's
hyperparameters to `sweeps/tuned_hyperparams.json` (read by train_estimator)
plus a ranked `sweeps/sweep_results.csv` for inspection.

Usage:
    uv run -m src.select_hyperparameters --sweep-dir .../sweeps \
        --output .../sweeps/tuned_hyperparams.json
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_trials(sweep_dir: Path) -> tuple[list[dict], list[int]]:
    """Return one row per trial ({'trial', 'params', 'losses': {n_ep: loss}}) and the episode counts."""
    rows = defaultdict(lambda: {'losses': {}})
    for path in sorted(sweep_dir.glob("trial_*/*.json")):
        with open(path) as f:
            r = json.load(f)
        row = rows[r['trial']]
        row['trial'], row['params'] = r['trial'], r['params']
        row['losses'][r['num_episodes']] = r['best_mc_loss']
    ep_counts = sorted({n for row in rows.values() for n in row['losses']})
    return [rows[t] for t in sorted(rows)], ep_counts


def rank_trials(rows: list[dict], ep_counts: list[int]) -> tuple[list[dict], list[str]]:
    """Score each complete, finite trial by its mean loss relative to the best at each episode count.

    A score of 1.0 means best at every episode count. Returns the scored rows
    sorted best first, and warnings about skipped or suspicious trials.
    """
    warnings = []
    valid = []
    for row in rows:
        losses = [row['losses'].get(n) for n in ep_counts]
        if any(v is None or not np.isfinite(v) for v in losses):
            warnings.append(f"Trial {row['trial']}: missing or non-finite loss, skipped")
        else:
            valid.append({**row, 'loss_vector': np.array(losses)})
    if not valid:
        return [], warnings

    loss_matrix = np.stack([r['loss_vector'] for r in valid])
    normalized = loss_matrix / np.maximum(loss_matrix.min(axis=0), 1e-12)
    for row, norm in zip(valid, normalized):
        row['normalized'] = norm
        row['score'] = float(norm.mean())
    valid.sort(key=lambda r: r['score'])

    best = valid[0]
    if best['score'] > 1.5:
        warnings.append(f"Best score is {best['score']:.2f} (ideal 1.0): no trial is good "
                        "at every episode count.")
    for n, norm in zip(ep_counts, best['normalized']):
        if norm > 2.0:
            warnings.append(f"Best trial is {norm:.1f}x worse than the best at {n} episodes.")
    return valid, warnings


def write_results_csv(path: Path, ranked: list[dict], ep_counts: list[int]):
    keys = list(ranked[0]['params'])
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['rank', 'trial', 'score', *keys, *(f"loss_{n}ep" for n in ep_counts)])
        for i, r in enumerate(ranked, 1):
            writer.writerow([i, r['trial'], r['score'], *(r['params'][k] for k in keys),
                             *r['loss_vector']])


def main():
    parser = argparse.ArgumentParser(description="Select the best sweep trial.")
    parser.add_argument("--sweep-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="Destination for tuned_hyperparams.json")
    parser.add_argument("--top-n", type=int, default=10)
    args = parser.parse_args()

    rows, ep_counts = load_trials(args.sweep_dir)
    ranked, warnings = rank_trials(rows, ep_counts)
    for w in warnings:
        print(f"WARNING: {w}")
    if not ranked:
        raise SystemExit(f"No valid sweep trials in {args.sweep_dir}")

    print(f"{len(ranked)} valid trials; top {min(args.top_n, len(ranked))} by mean normalized loss:")
    for i, r in enumerate(ranked[:args.top_n], 1):
        losses = "  ".join(f"{n}ep={l:.4g}" for n, l in zip(ep_counts, r['loss_vector']))
        print(f"  {i:>2}. trial {r['trial']:>3}  score={r['score']:.3f}  {r['params']}  {losses}")

    write_results_csv(args.sweep_dir / "sweep_results.csv", ranked, ep_counts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(ranked[0]['params'], f, indent=2, sort_keys=True)
    print(f"Selected trial {ranked[0]['trial']}: {ranked[0]['params']} -> {args.output}")


if __name__ == "__main__":
    main()
