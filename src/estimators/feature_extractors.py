"""Feature extractors for value estimators."""

from abc import ABC, abstractmethod
from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
from stable_baselines3 import PPO, A2C, SAC, TD3
from sklearn.kernel_approximation import RBFSampler


class RunningNormalizer(nn.Module):
    """Tracks running mean and std for online normalization."""

    def __init__(self, dim: int, epsilon: float = 1e-8, min_var: float = 1e-4):
        super().__init__()
        self.epsilon = epsilon
        self.min_var = min_var
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('var', torch.ones(dim))
        self.register_buffer('mask', torch.ones(dim))
        self.register_buffer('count', torch.tensor(0))

    def update(self, data: torch.Tensor) -> None:
        batch_mean = data.mean(dim=0)
        batch_var = data.var(dim=0, unbiased=False)
        batch_count = data.shape[0]

        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        self.mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta**2 * self.count * batch_count / total_count
        self.var = M2 / total_count
        self.count = total_count

        self.mask = (self.var >= self.min_var).float()

    def forward(self, data: torch.Tensor) -> torch.Tensor:
        normalized = (data - self.mean) / torch.sqrt(self.var + self.epsilon)
        return normalized * self.mask


class FeatureExtractor(nn.Module, ABC):
    """Abstract base class for feature extraction.

    Template method pattern: forward() handles normalization, _forward() extracts features.
    Normalization statistics only update during training mode.

    Args:
        normalize: None (no normalization), 'pre' (before extraction), or 'post' (after extraction)
        repr_dim: Dimension of extracted features (before bias)
        obs_dim: Dimension of observations (required if normalize='pre')
    """

    def __init__(self, normalize: str = 'post', repr_dim: int = None, obs_dim: int = None):
        super().__init__()
        self.normalize = normalize
        self.repr_dim = repr_dim
        self.obs_dim = obs_dim
        self.add_bias = False  # Can be set to True by estimators that need it (e.g., LeastSquares)

        # Create normalizer based on mode
        if self.normalize == 'pre':
            if obs_dim is None:
                raise ValueError("obs_dim is required when normalize='pre'")
            self.normalizer = RunningNormalizer(obs_dim)
        elif self.normalize == 'post':
            self.normalizer = RunningNormalizer(repr_dim)
        else:  # normalize is None
            self.normalizer = None

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # Pre-normalization: normalize observations before feature extraction
        if self.normalize == 'pre':
            if self.training:
                self.normalizer.update(observations)
            observations = self.normalizer(observations)

        # Feature extraction
        features = self._forward(observations)

        # Post-normalization: normalize features after extraction
        if self.normalize == 'post':
            if self.training:
                self.normalizer.update(features)
            features = self.normalizer(features)

        # Add bias column if requested
        if self.add_bias:
            bias = torch.ones(features.shape[0], 1, device=features.device)
            features = torch.cat([features, bias], dim=1)

        return features

    @abstractmethod
    def _forward(self, observations: torch.Tensor) -> torch.Tensor:
        pass

    def get_feature_dim(self) -> int:
        return self.repr_dim + 1 if self.add_bias else self.repr_dim

    def get_save_info(self) -> dict:
        """Return metadata needed to reconstruct this feature extractor.

        Returns:
            Dictionary with common fields (type, normalize, repr_dim) and subclass-specific metadata
        """
        info = {
            'normalize': self.normalize,
            'repr_dim': self.repr_dim,
        }
        info.update(self._get_type_specific_info())
        return info

    @abstractmethod
    def _get_type_specific_info(self) -> dict:
        """Return type-specific metadata needed to reconstruct this feature extractor.

        Returns:
            Dictionary with 'type' key and any type-specific parameters
        """
        pass


class IdentityExtractor(FeatureExtractor):
    """Returns observations as features."""

    def __init__(self, obs_dim: int, normalize: str = 'post'):
        super().__init__(normalize=normalize, repr_dim=obs_dim, obs_dim=obs_dim)

    def _forward(self, observations: torch.Tensor) -> torch.Tensor:
        return observations

    def _get_type_specific_info(self) -> dict:
        return {
            'type': 'identity',
        }


class PolicyRepresentationExtractor(FeatureExtractor):
    """Extracts frozen intermediate representations from a trained policy network."""

    def __init__(self, policy_path: str, algorithm: str, device: str = "auto", normalize: str = 'post'):
        if device == "auto":
            device_obj = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device_obj = torch.device(device)

        self.policy_path = policy_path
        self.algorithm = algorithm.lower()
        self.device = device_obj

        policy_path_obj = Path(policy_path)
        if not policy_path_obj.exists():
            raise FileNotFoundError(f"Policy not found at {policy_path}")

        policy_classes = {
            'ppo': PPO,
            'a2c': A2C,
            'sac': SAC,
            'td3': TD3,
        }

        if self.algorithm not in policy_classes:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")

        policy = policy_classes[self.algorithm].load(policy_path, device=device_obj)

        obs_dim = policy.observation_space.shape[0]
        with torch.no_grad():
            dummy_obs = torch.zeros(1, obs_dim, device=device_obj)
            if self.algorithm in ['ppo', 'a2c']:
                dummy_features = policy.policy.features_extractor(dummy_obs)
                dummy_latent = policy.policy.mlp_extractor.forward_actor(dummy_features)
            elif self.algorithm in ['sac', 'td3']:
                dummy_features = policy.actor.features_extractor(dummy_obs)
                dummy_latent = policy.actor.latent_pi(dummy_features)
            else:
                raise ValueError(f"Unsupported algorithm for representation extraction: {self.algorithm}")

        super().__init__(normalize=normalize, repr_dim=dummy_latent.shape[-1], obs_dim=obs_dim)

        if self.algorithm in ['ppo', 'a2c']:
            self.features_extractor = policy.policy.features_extractor
            self.repr_net = policy.policy.mlp_extractor
        elif self.algorithm in ['sac', 'td3']:
            self.features_extractor = policy.actor.features_extractor
            self.repr_net = policy.actor.latent_pi

        for param in self.repr_net.parameters():
            param.requires_grad = False
        self.repr_net.eval()

        if self.features_extractor is not None:
            for param in self.features_extractor.parameters():
                param.requires_grad = False
            self.features_extractor.eval()

    def _forward(self, observations: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if self.algorithm in ['ppo', 'a2c']:
                extracted_features = self.features_extractor(observations)
                features = self.repr_net.forward_actor(extracted_features)
            elif self.algorithm in ['sac', 'td3']:
                extracted_features = self.features_extractor(observations)
                features = self.repr_net(extracted_features)
            else:
                raise ValueError(f"Unsupported algorithm: {self.algorithm}")

        return features

    def _get_type_specific_info(self) -> dict:
        return {
            'type': 'policy_representation',
            'policy_path': self.policy_path,
            'algorithm': self.algorithm,
        }


class RBFExtractor(FeatureExtractor):
    """Extracts RBF kernel features using sklearn's RBFSampler.

    The random projection (rbf_sampler.random_weights_ / random_offset_) is not
    saved in checkpoints: it is regenerated from `seed` when the estimator is
    loaded. This relies on RBFSampler drawing the same numbers for the same seed,
    so a scikit-learn (or numpy) version change between training and evaluation
    could silently change the features. If that becomes a concern, register the
    two arrays as buffers so they live in state_dict (about
    n_components * (obs_dim + 1) floats, ~180 KB for 4096 components on Hopper).
    """

    def __init__(self, obs_dim: int, n_components: int = 100, gamma: float = 1.0, seed: int = 42, normalize: str = 'post'):
        self.obs_dim = obs_dim
        self.n_components = n_components
        self.gamma = gamma
        self.seed = seed

        self.rbf_sampler = RBFSampler(
            n_components=n_components,
            gamma=gamma,
            random_state=seed
        )

        dummy_obs = np.zeros((1, obs_dim))
        self.rbf_sampler.fit(dummy_obs)

        super().__init__(normalize=normalize, repr_dim=n_components, obs_dim=obs_dim)

    def _forward(self, observations: torch.Tensor) -> torch.Tensor:
        obs_np = observations.cpu().numpy()
        features_np = self.rbf_sampler.transform(obs_np)
        features = torch.from_numpy(features_np).float().to(observations.device)
        return features

    def _get_type_specific_info(self) -> dict:
        return {
            'type': 'rbf',
            'obs_dim': self.obs_dim,
            'gamma': self.gamma,
            'seed': self.seed,
        }


def create_feature_extractor(config, obs_dim: int, device: str = "auto") -> FeatureExtractor:
    """Factory function to create feature extractor from config.

    Args:
        config: FeatureExtractorConfig or None (defaults to IdentityExtractor)
        obs_dim: Observation dimension
        device: Device to use

    Returns:
        FeatureExtractor instance
    """
    from src.config import FeatureExtractorConfig, FeatureExtractorType

    if config is None:
        return IdentityExtractor(obs_dim, normalize='post')

    if not isinstance(config, FeatureExtractorConfig):
        raise ValueError(f"Expected FeatureExtractorConfig, got {type(config)}")

    if config.type == FeatureExtractorType.IDENTITY:
        return IdentityExtractor(obs_dim, normalize=config.normalize)

    elif config.type == FeatureExtractorType.POLICY_REPRESENTATION:
        if config.policy_path is None:
            raise ValueError("policy_path is required for policy_representation feature extractor")
        if config.algorithm is None:
            raise ValueError("algorithm is required for policy_representation feature extractor")

        return PolicyRepresentationExtractor(
            policy_path=config.policy_path,
            algorithm=config.algorithm,
            device=device,
            normalize=config.normalize
        )

    elif config.type == FeatureExtractorType.RBF:
        return RBFExtractor(
            obs_dim=obs_dim,
            n_components=config.n_components if config.n_components is not None else 100,
            gamma=config.gamma if config.gamma is not None else 1.0,
            seed=config.seed if config.seed is not None else 42,
            normalize=config.normalize
        )

    else:
        raise ValueError(f"Unknown feature extractor type: {config.type}")


def create_feature_extractor_from_saved_info(save_info: dict, device: str = "auto") -> FeatureExtractor:
    """Reconstruct a feature extractor from saved metadata.

    Args:
        save_info: Dictionary returned by FeatureExtractor.get_save_info()
        device: Device to use

    Returns:
        FeatureExtractor instance
    """
    extractor_type = save_info['type']
    normalize = save_info['normalize']
    repr_dim = save_info['repr_dim']

    # Backward compatibility: convert old boolean normalize to new string format
    if isinstance(normalize, bool):
        normalize = 'post' if normalize else None

    if extractor_type == 'identity':
        return IdentityExtractor(
            obs_dim=repr_dim,
            normalize=normalize
        )

    elif extractor_type == 'policy_representation':
        return PolicyRepresentationExtractor(
            policy_path=save_info['policy_path'],
            algorithm=save_info['algorithm'],
            device=device,
            normalize=normalize
        )

    elif extractor_type == 'rbf':
        return RBFExtractor(
            obs_dim=save_info['obs_dim'],
            n_components=repr_dim,
            gamma=save_info['gamma'],
            seed=save_info['seed'],
            normalize=normalize
        )

    else:
        raise ValueError(f"Unknown feature extractor type: {extractor_type}")
