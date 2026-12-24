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


class NpyRows:
    """Rows of a .npy file, read from disk when sliced.

    Unlike a memory map, this keeps virtual memory at the size of what is read,
    which matters under SGE's h_vmem limit.
    """

    def __init__(self, path: Path):
        self.path = path
        with open(path, 'rb') as f:
            version = np.lib.format.read_magic(f)
            read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                           else np.lib.format.read_array_header_2_0)
            self.shape, fortran_order, self.dtype = read_header(f)
            self.offset = f.tell()
        assert not fortran_order, path
        self.row_size = int(np.prod(self.shape[1:]))

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, rows: slice) -> np.ndarray:
        start, stop, step = rows.indices(len(self))
        assert step == 1, "only contiguous row ranges are supported"
        with open(self.path, 'rb') as f:
            f.seek(self.offset + start * self.row_size * self.dtype.itemsize)
            data = np.fromfile(f, dtype=self.dtype, count=(stop - start) * self.row_size)
        return data.reshape((stop - start,) + tuple(self.shape[1:]))


# Per-step arrays of the stored rollouts; read in chunks, everything else is small.
ROLLOUT_STEP_ARRAYS = ('observations', 'rewards')


def load_rollouts(rollouts_dir: Path) -> dict:
    """Stored Q-rollouts: per-step arrays as NpyRows (read on slicing), the rest in memory."""
    if not rollouts_dir.is_dir():
        raise FileNotFoundError(
            f"No stored Q-rollouts at {rollouts_dir}. Set "
            f"evaluation.reset_states.n_rollouts_keep > 0 and rerun generate_eval_data.")
    return {p.stem: NpyRows(p) if p.stem in ROLLOUT_STEP_ARRAYS else np.load(p)
            for p in sorted(rollouts_dir.glob("*.npy"))}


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
