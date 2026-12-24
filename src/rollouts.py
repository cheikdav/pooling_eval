"""Batched policy rollouts shared by training-data and evaluation-data generation.

A batch of environments is stepped in lockstep with one policy call per step for
all active environments, instead of one call per environment step.
"""

import multiprocessing as mp
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from src.config import ExperimentConfig
from src.env_utils import ALGORITHM_MAP, make_env_fn


class BatchPolicy:
    """Trained SB3 policy acting on a batch of raw observations.

    Applies the saved VecNormalize observation statistics when the policy was
    trained with them, so callers always work with raw observations.
    """

    def __init__(self, config: ExperimentConfig, policy_path: Path, deterministic: bool):
        policy_path = Path(policy_path)
        self.model = ALGORITHM_MAP[config.policy.algorithm].load(policy_path, device="cpu")
        self.deterministic = deterministic
        self.vec_normalize = None
        if config.policy.use_vec_normalize:
            vn_path = policy_path.parent / "vec_normalize.pkl"
            if not vn_path.exists():
                raise FileNotFoundError(f"use_vec_normalize is set but {vn_path} does not exist")
            with open(vn_path, "rb") as f:
                self.vec_normalize = pickle.load(f)

    def __call__(self, raw_obs: np.ndarray) -> np.ndarray:
        obs = self.vec_normalize.normalize_obs(raw_obs) if self.vec_normalize is not None else raw_obs
        actions, _ = self.model.predict(obs, deterministic=self.deterministic)
        return actions


def make_envs(config: ExperimentConfig, n: int) -> list:
    """n data-generation environments with the configured env params (time limit, noise)."""
    params = config.get_data_env_params()
    return [make_env_fn(config.environment.name, use_monitor=False, **params)() for _ in range(n)]


STEP_FIELDS = ('observations', 'actions', 'rewards', 'dones', 'next_observations')


def run_batch(envs: Sequence, policy: BatchPolicy, gamma: float, seeds: Sequence[int],
              start_state: Optional[tuple] = None, first_action: Optional[np.ndarray] = None,
              max_steps: Optional[int] = None, record_steps: float = np.inf,
              record_fields: Sequence[str] = STEP_FIELDS,
              record_sim_state: bool = False) -> List[Dict]:
    """Run one rollout in each env, in lockstep.

    Each env is reset with its seed. If start_state = (qpos, qvel) is given, the
    simulator is then set to that state, and first_action (if given) is played
    before the policy takes over. A rollout ends on termination, the env time
    limit, or after max_steps steps.

    Returns one dict per env with the discounted 'return', 'length', 'terminated',
    'truncated', and for the first record_steps steps the record_fields (a subset of
    STEP_FIELDS), plus 'qpos', 'qvel' if record_sim_state.
    """
    n = len(envs)
    obs = np.empty((n, envs[0].observation_space.shape[0]))
    for i, env in enumerate(envs):
        obs[i], _ = env.reset(seed=int(seeds[i]))
        if start_state is not None:
            env.unwrapped.set_state(*start_state)
            obs[i] = env.unwrapped._get_obs()

    keys = list(record_fields)
    if record_sim_state:
        keys += ['qpos', 'qvel']
    rec = [{k: [] for k in keys} for _ in range(n)]
    out = [dict(terminated=False, truncated=False) for _ in range(n)]
    returns, discount = np.zeros(n), np.ones(n)
    steps = np.zeros(n, dtype=int)
    active = list(range(n))
    first_step = True

    while active:
        if first_step and first_action is not None:
            actions = np.repeat(np.asarray(first_action)[None], len(active), axis=0)
        else:
            actions = policy(obs[active])
        first_step = False
        still_active = []
        for j, i in enumerate(active):
            if steps[i] < record_steps and record_sim_state:
                rec[i]['qpos'].append(envs[i].unwrapped.data.qpos.copy())
                rec[i]['qvel'].append(envs[i].unwrapped.data.qvel.copy())
            next_obs, reward, terminated, truncated, _ = envs[i].step(actions[j])
            done = terminated or truncated
            if steps[i] < record_steps:
                r = rec[i]
                if 'observations' in r:
                    r['observations'].append(obs[i].copy())
                if 'actions' in r:
                    r['actions'].append(actions[j])
                if 'rewards' in r:
                    r['rewards'].append(reward)
                if 'dones' in r:
                    r['dones'].append(done)
                if 'next_observations' in r:
                    r['next_observations'].append(next_obs)
            returns[i] += discount[i] * reward
            discount[i] *= gamma
            steps[i] += 1
            obs[i] = next_obs
            if done or (max_steps is not None and steps[i] >= max_steps):
                # Same convention as SB3's TimeLimit.truncated: a terminal step is not a truncation.
                out[i].update(terminated=bool(terminated), truncated=bool(truncated and not terminated))
            else:
                still_active.append(i)
        active = still_active

    for i in range(n):
        out[i].update({k: np.array(v) for k, v in rec[i].items()})
        out[i]['return'] = returns[i]
        out[i]['length'] = int(steps[i])
    return out


def episode_seeds(base_seed: int, n: int, *keys: int) -> np.ndarray:
    """n reproducible env seeds derived from base_seed and extra integer keys."""
    return np.random.SeedSequence([base_seed, *keys]).generate_state(n)


def collect_episodes(config: ExperimentConfig, policy: BatchPolicy, n_episodes: int, seed: int) -> List[Dict]:
    """n_episodes full episodes (reset -> done), in the format episodes_to_batch expects."""
    torch.manual_seed(seed)
    envs = make_envs(config, n_episodes)
    results = run_batch(envs, policy, gamma=1.0, seeds=episode_seeds(seed, n_episodes))
    for env in envs:
        env.close()
    keep = ['observations', 'actions', 'rewards', 'dones', 'next_observations']
    return [{**{k: r[k] for k in keep}, 'truncated': r['truncated']} for r in results]


# --- Worker pool: each worker loads the policy once ---------------------------

_WORKER: Dict = {}


def _init_worker(config: ExperimentConfig, policy_path: str):
    torch.set_num_threads(1)
    _WORKER.update(config=config, policy=BatchPolicy(config, Path(policy_path),
                                                     config.data_generation.deterministic_policy))


def worker() -> Dict:
    """Per-process state: 'config', 'policy', and anything a task caches (e.g. envs)."""
    return _WORKER


def worker_pool(config: ExperimentConfig, policy_path: Path, n_workers: Optional[int]):
    ctx = mp.get_context("spawn")
    return ctx.Pool(n_workers, initializer=_init_worker, initargs=(config, str(policy_path)))
