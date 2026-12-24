"""Value estimator base."""

from abc import abstractmethod
from pathlib import Path
from typing import Dict, Any, Optional
import copy

import numpy as np
import torch
import torch.nn as nn

from src.data_preprocessing import make_loader
from src.estimators.feature_extractors import (
    FeatureExtractor,
    create_feature_extractor,
    create_feature_extractor_from_saved_info,
)


class ValueNetwork(nn.Module):
    """MLP for value function approximation."""

    def __init__(self, feature_dim: int, hidden_sizes: list, activation: str = "relu"):
        super().__init__()
        self.feature_dim = feature_dim
        self.hidden_sizes = hidden_sizes

        layers = []
        prev_size = feature_dim
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "tanh":
                layers.append(nn.Tanh())
            else:
                raise ValueError(f"Unknown activation: {activation}")
            prev_size = hidden_size
        layers.append(nn.Linear(prev_size, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


class ValueEstimator(nn.Module):
    """Base class for all value estimators.

    Subclasses override `compute_targets(batch)`, the algorithm-specific hook.
    The training loop lives in src.train_estimator.fit; it calls
    prepare_training() once, then on_epoch_start / on_step_start / on_step_end.
    Constructor arguments go in self.hparams so checkpoints can rebuild the module.
    """

    def __init__(
        self,
        obs_dim: int,
        discount_factor: float,
        feature_extractor_save_info: dict,
        device_str: str = "auto",
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.discount_factor = discount_factor
        self.device_str = device_str
        self.hparams: Dict[str, Any] = {}

        self.feature_extractor = create_feature_extractor_from_saved_info(
            feature_extractor_save_info, device=device_str
        )

        self.mean_reward = 0.0
        self._reward_sum = 0.0
        self._reward_count = 0
        self._n_terminated = 0
        self._reward_centering = False
        self._features_cached = False

        # Periodic-refresh schedule for offline target methods. None disables.
        self.recompute_every: Optional[int] = None
        self.recompute_unit: str = "epoch"
        self._train_dataset = None
        self._pre_val_dataset = None
        self.cached_targets: Optional[torch.Tensor] = None

    @property
    def device(self) -> torch.device:
        param = next(self.parameters(), None)
        return param.device if param is not None else torch.device('cpu')

    @property
    def reward_offset(self) -> float:
        return self.mean_reward / (1 - self.discount_factor) if self.mean_reward != 0.0 else 0.0

    def compute_targets(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Default: look up precomputed targets by row index.

        Online-target methods (e.g. TD with Polyak target net) override this
        to compute targets live per minibatch.
        """
        idx = batch['idx']
        return self.cached_targets[idx].to(idx.device if isinstance(idx, torch.Tensor) else self.device)

    def recompute_targets(self, dataset) -> None:
        """Refresh self.cached_targets from the dataset. Default is a no-op.

        Offline-target methods override this to write into self.cached_targets.
        Called once at fit start and then on the schedule given by
        (recompute_every, recompute_unit).
        """
        pass

    def _get_features(self, batch):
        if 'features' in batch and 'next_features' in batch:
            return batch['features'], batch['next_features']
        obs = batch['observations']
        next_obs = batch['next_observations']
        return self.feature_extractor(obs), self.feature_extractor(next_obs)

    def predict(self, observations: np.ndarray, features: Optional[torch.Tensor] = None) -> np.ndarray:
        """Predict values for an array of observations (returns uncentered values)."""
        self.eval()
        with torch.no_grad():
            if features is None:
                if observations.dtype == np.object_:
                    observations = observations.astype(np.float32)
                obs = torch.as_tensor(observations, dtype=torch.float32).to(self.device)
                features = self.feature_extractor(obs)
            else:
                features = features.to(self.device)
            values = self._predict_from_features(features)
        return values + self.reward_offset

    @abstractmethod
    def _predict_from_features(self, features: torch.Tensor) -> np.ndarray:
        ...

    # --- pre-training pass (normalizer init + reward stats) + feature caching ---
    def configure_pretraining(self, train_dataset, val_dataset, batch_size: int,
                              reward_centering: bool):
        """Attach preprocessing context. Called before training."""
        self._pre_train_dataset = train_dataset
        self._pre_val_dataset = val_dataset
        self._pre_batch_size = batch_size
        self._reward_centering = reward_centering
        self._train_dataset = train_dataset

    def prepare_training(self):
        if self._features_cached:
            return
        # Pre-training pass over ACTIVE states only — the normalizer and reward
        # stats should reflect the data that drives gradients/loss.
        self.feature_extractor.train()
        loader = make_loader(self._pre_train_dataset, self._pre_batch_size, active_only=True)
        with torch.no_grad():
            for mb in loader:
                obs = mb['observations'].to(self.device)
                self.feature_extractor(obs)
                self._reward_sum += mb['rewards'].sum().item()
                self._reward_count += len(mb['rewards'])
                self._n_terminated += mb['dones'].sum().item()
        self.feature_extractor.eval()

        if self._reward_centering and self._reward_count > 0:
            eff = self._reward_count + self._n_terminated / (1 - self.discount_factor)
            self.mean_reward = self._reward_sum / eff

        # Cache features into both datasets (with the now-frozen normalizer)
        self._cache_features(self._pre_train_dataset)
        if self._pre_val_dataset is not None:
            self._cache_features(self._pre_val_dataset)
        self._features_cached = True

        # Initial target recompute for offline methods. No-op for online TD.
        self.recompute_targets(self._train_dataset)

    def on_epoch_start(self, epoch: int):
        if self.recompute_every is None or self.recompute_unit != "epoch":
            return
        if epoch == 0:
            return  # initial recompute already happened in prepare_training
        if epoch % self.recompute_every == 0:
            self.recompute_targets(self._train_dataset)

    def on_step_start(self, step: int):
        """Called before optimizer step `step` (0-indexed, counted over the whole run)."""
        if self.recompute_every is None or self.recompute_unit != "batch":
            return
        if step == 0:
            return  # initial recompute already happened in prepare_training
        if step % self.recompute_every == 0:
            self.recompute_targets(self._train_dataset)

    def on_step_end(self):
        """Called after each optimizer step. Default is a no-op."""
        pass

    def _cache_features(self, dataset):
        loader = make_loader(dataset, self._pre_batch_size)
        feat_dim = self.feature_extractor.get_feature_dim()
        n = len(dataset)
        all_feat = torch.zeros(n, feat_dim)
        all_next = torch.zeros(n, feat_dim)
        with torch.no_grad():
            i = 0
            for mb in loader:
                j = i + len(mb['observations'])
                f = self.feature_extractor(mb['observations'].to(self.device)).cpu()
                nf = self.feature_extractor(mb['next_observations'].to(self.device)).cpu()
                all_feat[i:j] = f
                all_next[i:j] = nf
                i = j
        dataset.set_features(all_feat, all_next)

    # --- checkpointing ---
    def save_checkpoint(self, path: Path):
        """Save an inference-only checkpoint (same layout as the former Lightning ones)."""
        ckpt = {'state_dict': self.state_dict(), 'hyper_parameters': dict(self.hparams)}
        self.on_save_checkpoint(ckpt)
        torch.save(ckpt, path)

    # Checkpoints are inference-only: value_net + feature extractor (both in
    # state_dict), hyperparameters, and mean_reward. Training state (optimizer,
    # target nets) is not saved, so training cannot be resumed from them.
    def on_save_checkpoint(self, ckpt):
        ckpt['mean_reward'] = self.mean_reward
        ckpt['feature_extractor_info'] = self.feature_extractor.get_save_info()

    def on_load_checkpoint(self, ckpt):
        self.mean_reward = ckpt.get('mean_reward', 0.0)
        if 'feature_extractor_state_dict' in ckpt:  # older checkpoints
            self.feature_extractor.load_state_dict(ckpt['feature_extractor_state_dict'])

    @classmethod
    def load_estimator(cls, path: Path, device: str = "auto"):
        """Load an estimator from a checkpoint (also reads checkpoints saved by Lightning)."""
        if device == "auto":
            device_obj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device_obj = torch.device(device)

        ckpt = torch.load(path, map_location=device_obj, weights_only=False)
        hparams = ckpt['hyper_parameters']
        hparams = dict(hparams)
        hparams['device_str'] = device
        estimator = cls(**hparams)
        estimator.load_state_dict(ckpt['state_dict'], strict=False)
        estimator.on_load_checkpoint(ckpt)
        estimator.to(device_obj)
        estimator.eval()
        return estimator
