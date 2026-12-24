"""Hyperparameter sweep: one training run per (trial, episode count).

All trials are drawn up front from the method's `tuning` block, so every
(trial, n_episodes) pair is an independent Snakemake job. Each job trains on
batch_tuning.npz and writes its best validation loss to a JSON file;
`src.select_hyperparameters` then picks the winner.

    tuning:
      n_trials: 32       # random search; omit for a full grid over lists
      seed: 0
      space:
        learning_rate: {low: 1.0e-4, high: 1.0e-2, log: true}
        batch_size: [64, 128, 256, 512]

Usage:
    uv run -m src.sweep --config configs/hopper/config.yaml --method td \
        --trial 3 --n-episodes 10 --output .../sweeps/trial_3/10.json
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from src.config import ExperimentConfig


def draw_trials(tuning: dict) -> list[dict]:
    """Return the list of hyperparameter dicts to evaluate, deterministically.

    List-valued parameters are choices, dict-valued ones are {low, high, log}
    ranges. With `n_trials` set, each trial samples every parameter
    independently; without it, the trials are the full grid over the lists.
    """
    space = tuning['space']
    n_trials = tuning.get('n_trials')

    if n_trials is None:
        ranges = [k for k, v in space.items() if not isinstance(v, list)]
        if ranges:
            raise ValueError(f"Grid search needs a list of values for every parameter, "
                             f"got ranges for {ranges}; set n_trials for random search.")
        return [dict(zip(space, combo)) for combo in itertools.product(*space.values())]

    rng = np.random.default_rng(tuning.get('seed', 0))
    trials = []
    for _ in range(n_trials):
        trial = {}
        for key, spec in space.items():
            if isinstance(spec, list):
                trial[key] = spec[rng.integers(len(spec))]
            else:
                low, high = float(spec['low']), float(spec['high'])
                if spec.get('log', False):
                    trial[key] = float(np.exp(rng.uniform(np.log(low), np.log(high))))
                else:
                    trial[key] = float(rng.uniform(low, high))
        trials.append(trial)
    return trials


def main():
    parser = argparse.ArgumentParser(description="Run one sweep trial for one episode count.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method", type=str, required=True)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--n-episodes", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    # Imported here so that the Snakefile can import draw_trials without torch.
    from src.train_estimator import apply_hyperparams, assert_no_cuda_probe_stall, train_one_estimator

    config = ExperimentConfig.from_yaml(args.config)
    assert_no_cuda_probe_stall()
    method_config = next(mc for mc in config.value_estimators.method_configs
                         if mc.name == args.method)
    params = draw_trials(method_config.tuning)[args.trial]
    print(f"Trial {args.trial}, {args.n_episodes} episodes: {params}")

    result = train_one_estimator(
        config=config,
        method_config=apply_hyperparams(method_config, params),
        batch_path=config.get_data_dir() / "batch_tuning.npz",
        output_dir=args.output.parent,
        batch_name="tuning",
        n_episodes=args.n_episodes,
        use_wandb=False,
        sweep_mode=True,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump({'trial': args.trial, 'params': params, **result}, f, indent=2)
    print(f"Best MC loss {result['best_mc_loss']:.6f}, written to {args.output}")


if __name__ == "__main__":
    main()
