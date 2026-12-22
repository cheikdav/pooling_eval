"""Shared helpers for the per-mode evaluators."""

from pathlib import Path
from typing import Optional

import numpy as np

from src.config import BaseEstimatorConfig, ExperimentConfig
from src.data_preprocessing import discounted_cumsum
from src.estimators import ESTIMATOR_REGISTRY


def find_method_config(config: ExperimentConfig, method_name: str) -> BaseEstimatorConfig:
    for mc in config.value_estimators.method_configs:
        if mc.name == method_name:
            return mc
    raise ValueError(f"Method '{method_name}' not found in config")


def load_v_estimator(config: ExperimentConfig, method_name: str,
                     n_episodes: int, batch_idx: int, device: str = "cpu"):
    method_config = find_method_config(config, method_name)
    estimator_dir = config.get_estimator_dir(method_config)
    ckpt_path = estimator_dir / str(n_episodes) / f"batch_{batch_idx}" / "estimator.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Estimator checkpoint not found: {ckpt_path}")
    cls = ESTIMATOR_REGISTRY[type(method_config)]
    return cls.load_estimator(ckpt_path, device=device)


def results_root(config: ExperimentConfig, method_name: str) -> Path:
    """`{method}_estimator_NNN/eval_NNN/results/`."""
    method_config = find_method_config(config, method_name)
    return config.get_eval_dir(method_config) / "results"


def lam_dir(lam: float) -> str:
    """Format a λ as a stable directory token, e.g. 0.95 → 'lambda_0.95'."""
    return f"lambda_{lam:g}"


def gae_advantage(rewards: np.ndarray, values: np.ndarray, gamma: float,
                  lam: float, last_value: float = 0.0) -> np.ndarray:
    """A_GAE-λ at every step of one trajectory.

    A_t = δ_t + γλ · A_{t+1}, where δ_t = r_t + γ·V(s_{t+1}) − V(s_t).
    Truncates with last_value (0 = treat as terminal).
    """
    values = np.asarray(values, dtype=np.float64)
    next_values = np.append(values[1:], last_value)
    deltas = np.asarray(rewards, dtype=np.float64) + gamma * next_values - values
    return discounted_cumsum(deltas, gamma * lam)


def predict_flat(estimator, obs: np.ndarray, chunk_size: int = 65536) -> np.ndarray:
    """V_est for a (n, obs_dim) array, in chunks to bound memory."""
    return np.concatenate([
        np.asarray(estimator.predict(obs[i:i + chunk_size].astype(np.float32))).reshape(-1)
        for i in range(0, len(obs), chunk_size)
    ])


def predict_episodes(estimator, obs_list, chunk_size: int = 65536):
    """V_est for a list of variable-length episodes using a few large predict calls."""
    if len(obs_list) == 0:
        return []
    lengths = [len(o) for o in obs_list]
    values = predict_flat(estimator, np.concatenate(obs_list, axis=0), chunk_size)
    return np.split(values, np.cumsum(lengths)[:-1])
