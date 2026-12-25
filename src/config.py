"""Configuration management for experiments."""

import yaml
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Type, Union
from dataclasses import dataclass, field
from enum import Enum


def resolve_param_for_episodes(param_value: Union[Any, Dict], num_episodes: int) -> Any:
    """Resolve a parameter value for a specific episode count.

    If param_value is a dict with 'default' key, returns the episode-specific
    value if present, otherwise returns the default. If param_value is not a dict,
    returns it as-is.

    Args:
        param_value: Either a scalar value or a dict like {default: val, 100: val2, ...}
        num_episodes: Number of episodes to resolve for

    Returns:
        Resolved parameter value

    Examples:
        >>> resolve_param_for_episodes(0.001, 100)
        0.001
        >>> resolve_param_for_episodes({default: 0.001, 1000: 0.002}, 100)
        0.001
        >>> resolve_param_for_episodes({default: 0.001, 1000: 0.002}, 1000)
        0.002
    """
    if not isinstance(param_value, dict):
        return param_value

    if 'default' not in param_value:
        raise ValueError(f"Dict-based parameter must have 'default' key: {param_value}")

    # Try exact match first
    if num_episodes in param_value:
        return param_value[num_episodes]

    # Try string key (YAML might parse as string)
    if str(num_episodes) in param_value:
        return param_value[str(num_episodes)]

    return param_value['default']


# Sentinel for "not set, use environment default"
_UNSET = "__UNSET__"


@dataclass
class EnvironmentConfig:
    name: str
    max_episode_steps: Optional[int] = None
    reset_noise_scale: Optional[float] = None
    action_noise_std: Optional[float] = None


@dataclass
class PolicyConfig:
    algorithm: str
    total_timesteps: int
    learning_rate: float
    n_steps: int = 2048
    batch_size: int = 64
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    n_envs: int = 1
    ent_coef: float = 0.0  # Entropy coefficient for exploration
    clip_range: float = 0.2  # Clipping parameter for PPO
    max_grad_norm: float = 0.5  # Max gradient norm for gradient clipping
    vf_coef: float = 0.5  # Value function coefficient
    learning_starts: int = 100  # SAC/DQN: Number of steps before learning starts
    buffer_size: int = 1000000  # SAC/DQN: Replay buffer size
    tau: float = 0.005  # SAC/DQN: Soft update coefficient for target networks
    train_freq: int = 1  # SAC/DQN: Update the model every train_freq steps
    gradient_steps: int = 1  # SAC/DQN: How many gradient steps per environment step
    policy_kwargs: Dict[str, Any] = field(default_factory=dict)
    kwargs: Dict[str, Any] = field(default_factory=dict)
    use_vec_normalize: bool = False
    normalize_obs: bool = True
    normalize_reward: bool = True
    vec_normalize_kwargs: Dict[str, Any] = field(default_factory=dict)
    seed: Optional[int] = None
    # Per-stage overrides (None = use environment default)
    max_episode_steps: Optional[Union[int, str]] = _UNSET
    reset_noise_scale: Optional[Union[float, str]] = _UNSET
    action_noise_std: Optional[Union[float, str]] = _UNSET


@dataclass
class DataGenerationConfig:
    n_batches: int
    episodes_per_batch: int
    deterministic_policy: bool = False
    n_envs: int = 1
    tuning_episodes: int = 0
    validation_episodes_per_batch: int = 0
    seed: Optional[int] = None
    # Per-stage overrides (None = use environment default)
    max_episode_steps: Optional[Union[int, str]] = _UNSET
    reset_noise_scale: Optional[Union[float, str]] = _UNSET
    action_noise_std: Optional[Union[float, str]] = _UNSET


@dataclass
class ValueEstimatorTrainingConfig:
    max_epochs: int = 1000
    batch_size: int = 256
    convergence_patience: int = 50
    convergence_threshold: float = 1e-4
    eval_frequency: int = 10
    gamma: float = 0.99
    episode_subsets: Optional[List[int]] = None
    shuffle_frequency: int = 100  # Re-shuffle DataLoader every N epochs (0 = never, 1 = every epoch)
    truncation_coefficient: float = 5.0  # Discard last truncation_coefficient/(1-gamma) states from each episode
    reward_centering: bool = False  # Subtract mean reward from all rewards (for NN methods)
    seed: Optional[int] = None


class FeatureExtractorType(str, Enum):
    """Enum for feature extractor types."""
    IDENTITY = "identity"
    POLICY_REPRESENTATION = "policy_representation"
    RBF = "rbf"


class EstimatorType(str, Enum):
    """Enum for estimator types."""
    MONTE_CARLO = "monte_carlo"
    TD = "td"
    TD_LAMBDA = "td_lambda"
    LEAST_SQUARES_MC = "least_squares_mc"
    LEAST_SQUARES_TD = "least_squares_td"


@dataclass
class FeatureExtractorConfig:
    """Configuration for feature extraction."""
    type: FeatureExtractorType = FeatureExtractorType.IDENTITY
    normalize: Optional[Literal['pre', 'post']] = 'post'  # None = no normalization, 'pre' = before extraction, 'post' = after extraction
    policy_path: Optional[str] = None  # Required for policy_representation type
    algorithm: Optional[str] = None  # Required for policy_representation type (PPO, A2C, SAC, TD3)
    n_components: Optional[int] = None  # Required for rbf type
    gamma: Optional[float] = None  # Optional for rbf type (default: 1.0)
    seed: Optional[int] = None  # Optional for rbf type (default: 42)


@dataclass
class BaseEstimatorConfig:
    """Base configuration with parameters common to all estimators.

    Hyperparameters can be specified as:
    - Scalars: Apply to all episode counts (e.g., learning_rate: 0.001)
    - Dicts: Specify default and per-episode overrides (e.g., learning_rate: {default: 0.001, 1000: 0.002})
    """
    name: str  # Name for this method config (used in output paths, logs, etc.)
    type: EstimatorType  # Method type
    learning_rate: Union[float, Dict] = 0.001
    batch_size: Optional[Union[int, Dict]] = None  # Override global batch_size if set
    max_epochs: Optional[Union[int, Dict]] = None  # Override global max_epochs if set
    feature_extractor: Optional[FeatureExtractorConfig] = None  # Feature extraction config
    network: Optional['NetworkConfig'] = None  # Method-specific network config (overrides global if set)
    reward_centering: Optional[bool] = None  # Override global reward_centering if set
    # If set, the method opts into the hyperparameter sweep path. Methods
    # without `tuning` skip the sweep stage and train with fixed hyperparams.
    # The dict can be empty (marker only) or carry sweep-specific settings.
    tuning: Optional[Dict[str, Any]] = None

    def resolve_for_episodes(self, num_episodes: int) -> "BaseEstimatorConfig":
        """Create a copy of this config with all parameters resolved for a specific episode count.

        Args:
            num_episodes: Number of episodes to resolve for

        Returns:
            New config instance with resolved scalar values
        """
        import copy
        resolved = copy.deepcopy(self)

        # Collect all annotations from this class and parent classes via MRO
        all_annotations = {}
        for cls in reversed(type(resolved).__mro__):
            if hasattr(cls, '__annotations__'):
                all_annotations.update(cls.__annotations__)

        # Resolve each field that might be a dict
        for field_name in all_annotations:
            if field_name in ['name', 'type']:  # Skip non-resolvable fields
                continue
            if hasattr(resolved, field_name):
                current_value = getattr(resolved, field_name)
                setattr(resolved, field_name, resolve_param_for_episodes(current_value, num_episodes))

        return resolved

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to JSON-serializable dictionary."""
        from dataclasses import asdict, is_dataclass

        result = {}
        for key, value in self.__dict__.items():
            if value is None:
                continue
            elif is_dataclass(value):
                result[key] = asdict(value)
            elif isinstance(value, Enum):
                result[key] = value.value
            else:
                result[key] = value
        return result


@dataclass
class MonteCarloConfig(BaseEstimatorConfig):
    """Monte Carlo estimator configuration (only uses base parameters)."""
    pass


@dataclass
class TDConfig(BaseEstimatorConfig):
    """TD(0) estimator configuration (neural net with target network)."""
    target_update_rate: Union[float, Dict] = 1.0e-5


@dataclass
class TDLambdaConfig(BaseEstimatorConfig):
    """TD(lambda) estimator configuration. Offline target refresh.

    `lam=0.0` => one-step TD(0) with hard target snapshot.
    `lam=1.0` => MC return on terminated trajectories.
    """
    lam: Union[float, Dict] = 0.95
    recompute_every: Union[int, Dict] = 1
    recompute_unit: str = "epoch"  # "epoch" or "batch"


@dataclass
class LeastSquaresMCConfig(BaseEstimatorConfig):
    """Least Squares Monte Carlo estimator configuration."""
    ridge_lambda: Union[float, Dict] = 1e-6  # Ridge regularization parameter
    n_components: Optional[int] = None  # Number of SVD components (None = no reduction)


@dataclass
class LeastSquaresTDConfig(BaseEstimatorConfig):
    """Least Squares Temporal Difference estimator configuration."""
    ridge_lambda: Union[float, Dict] = 1e-6  # Ridge regularization parameter
    n_components: Optional[int] = None  # Number of SVD components (None = no reduction)


# Registry mapping EstimatorType to config class
ESTIMATOR_CONFIG_REGISTRY: Dict[EstimatorType, Type[BaseEstimatorConfig]] = {
    EstimatorType.MONTE_CARLO: MonteCarloConfig,
    EstimatorType.TD: TDConfig,
    EstimatorType.TD_LAMBDA: TDLambdaConfig,
    EstimatorType.LEAST_SQUARES_MC: LeastSquaresMCConfig,
    EstimatorType.LEAST_SQUARES_TD: LeastSquaresTDConfig,
}


@dataclass
class ValueEstimatorsConfig:
    training: ValueEstimatorTrainingConfig
    method_configs: List[BaseEstimatorConfig] = field(default_factory=list)


@dataclass
class NetworkConfig:
    hidden_sizes: List[int]
    activation: str = "relu"
    device: str = "auto"  # "cpu" or "auto" (GPU if available, else CPU)


@dataclass
class LoggingConfig:
    use_wandb: bool = True
    wandb_project: str = "pooling-eval"
    wandb_entity: Optional[str] = None
    log_frequency: int = 10
    wandb_mode: str = "online"  # "online" (sync immediately) or "offline" (sync at end)

    def get_project_name(self, env_name: str) -> str:
        """Get environment-specific W&B project name.

        Args:
            env_name: Full environment name (e.g., "Hopper-v5")

        Returns:
            Project name in format: {base_project}-{simplified_env_name}
            Example: "pooling-eval-hopper"
        """
        simplified = env_name.lower()
        if '-v' in simplified:
            simplified = simplified.rsplit('-v', 1)[0]
        simplified = simplified.replace('/', '-').replace('_', '-')
        return f"{self.wandb_project}-{simplified}"


@dataclass
class CodeVersions:
    """Code version numbers for reproducibility tracking."""
    policy: int = 1
    data: int = 1
    estimator: int = 1
    evaluation: int = 1

    @classmethod
    def load(cls, search_dir: Path = None) -> "CodeVersions":
        """Load code_versions.yaml, searching from search_dir up to the repo root."""
        if search_dir is None:
            search_dir = Path.cwd()
        current = Path(search_dir).resolve()
        while True:
            candidate = current / "code_versions.yaml"
            if candidate.exists():
                with open(candidate, 'r') as f:
                    data = yaml.safe_load(f) or {}
                return cls(**data)
            parent = current.parent
            if parent == current:
                break
            current = parent
        return cls()


@dataclass
class TrajectoriesEvalConfig:
    """N on-policy rollouts; first n_save are the viz subset, all N are kept for gradient eval."""
    n_total: int = 0   # 0 disables this mode
    n_save: int = 0


@dataclass
class ResetStatesEvalConfig:
    """Sample states from seed trajectories, then reset many times to compute V/Q/A ground truth."""
    n_seed_trajectories: int = 0   # 0 disables this mode
    state_stride: Union[int, str] = "auto"  # "auto" -> max(1, int(0.1/(1-gamma)))
    n_states_max: int = 0
    n_rollouts: int = 50           # used for ground-truth Q stats
    n_rollouts_keep: int = 0       # save trajectories of first N rollouts per (s, a); 0 = none
    rollouts_keep_lambda_max: float = 0.99  # store enough steps for exact GAE-λ up to this λ (λ=1 uses the stored return)


@dataclass
class GradientReferenceConfig:
    """Reference gradient computed at eval-data level for the gradient mode."""
    baseline: str = "batch_mean"   # "batch_mean" | "zero"


@dataclass
class AdvantageModeConfig:
    """Per-mode config — does not affect eval_NNN identity (post-processing only)."""
    lambdas: List[float] = field(default_factory=list)


@dataclass
class GradientModeConfig:
    """Per-mode config — does not affect eval_NNN identity (post-processing only)."""
    lambdas: List[float] = field(default_factory=list)
    n_chunks: int = 4
    transition_checkpoints: List[int] = field(default_factory=list)


@dataclass
class EvalModesConfig:
    """Per-mode evaluation knobs (do not enter eval_NNN identity)."""
    value: bool = True
    trajectory: bool = True
    advantage: AdvantageModeConfig = field(default_factory=AdvantageModeConfig)
    gradient: GradientModeConfig = field(default_factory=GradientModeConfig)


@dataclass
class EvaluationConfig:
    """Configuration for ground-truth evaluation data generation + per-mode eval knobs."""
    trajectories: TrajectoriesEvalConfig = field(default_factory=TrajectoriesEvalConfig)
    reset_states: ResetStatesEvalConfig = field(default_factory=ResetStatesEvalConfig)
    gradient_reference: GradientReferenceConfig = field(default_factory=GradientReferenceConfig)
    modes: EvalModesConfig = field(default_factory=EvalModesConfig)
    seed: Optional[int] = None


@dataclass
class ExperimentConfig:
    experiment_id: str
    environment: EnvironmentConfig
    policy: PolicyConfig
    data_generation: DataGenerationConfig
    value_estimators: ValueEstimatorsConfig
    network: NetworkConfig
    logging: LoggingConfig
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    code_versions: CodeVersions = field(default_factory=CodeVersions)
    data_root: str = "."  # Root directory for all experiment outputs
    logs_root: str = "."  # Root directory for logs and wandb

    def _resolve_env_param(self, stage_value, env_value):
        """Resolve a per-stage override: _UNSET means use env default."""
        if stage_value is _UNSET:
            return env_value
        return stage_value

    def get_policy_env_params(self):
        """Get resolved (max_episode_steps, reset_noise_scale, action_noise_std) for policy training."""
        p = self.policy
        e = self.environment
        return {
            'max_episode_steps': self._resolve_env_param(p.max_episode_steps, e.max_episode_steps),
            'reset_noise_scale': self._resolve_env_param(p.reset_noise_scale, e.reset_noise_scale),
            'action_noise_std': self._resolve_env_param(p.action_noise_std, e.action_noise_std),
        }

    def get_data_env_params(self):
        """Get resolved (max_episode_steps, reset_noise_scale, action_noise_std) for data generation."""
        dg = self.data_generation
        e = self.environment
        return {
            'max_episode_steps': self._resolve_env_param(dg.max_episode_steps, e.max_episode_steps),
            'reset_noise_scale': self._resolve_env_param(dg.reset_noise_scale, e.reset_noise_scale),
            'action_noise_std': self._resolve_env_param(dg.action_noise_std, e.action_noise_std),
        }

    def _get_env_root(self) -> Path:
        """Get the environment-level root: {data_root}/experiments/{env_name}/"""
        return Path(self.data_root) / "experiments" / self.environment.name

    def get_policy_dir(self) -> Path:
        """Resolve policy directory: {env_root}/policy_NNN/policy/"""
        from src.registry import resolve_dir, get_policy_params
        policy_parent = resolve_dir(self._get_env_root(), "policy", get_policy_params(self))
        return policy_parent / "policy"

    def get_data_dir(self) -> Path:
        """Resolve data directory: {env_root}/policy_NNN/data_NNN/data/"""
        from src.registry import resolve_dir, get_policy_params, get_data_params
        policy_parent = resolve_dir(self._get_env_root(), "policy", get_policy_params(self))
        data_parent = resolve_dir(policy_parent, "data", get_data_params(self))
        return data_parent / "data"

    def get_estimator_dir(self, method_config: 'BaseEstimatorConfig') -> Path:
        """Resolve estimator directory for a specific method.

        Returns: {env_root}/policy_NNN/data_NNN/{method}_estimator_NNN/
        """
        from src.registry import resolve_dir, get_policy_params, get_data_params, get_estimator_params
        policy_parent = resolve_dir(self._get_env_root(), "policy", get_policy_params(self))
        data_parent = resolve_dir(policy_parent, "data", get_data_params(self))
        prefix = f"{method_config.name}_estimator"
        return resolve_dir(data_parent, prefix, get_estimator_params(self, method_config))

    def get_eval_dir(self, method_config: 'BaseEstimatorConfig') -> Path:
        """Resolve evaluation directory for a specific method.

        Returns: {env_root}/policy_NNN/data_NNN/{method}_estimator_NNN/eval_NNN/
        """
        from src.registry import resolve_dir, get_eval_params
        estimator_dir = self.get_estimator_dir(method_config)
        return resolve_dir(estimator_dir, "eval", get_eval_params(self))

    def get_eval_data_dir(self) -> Path:
        """Resolve ground-truth eval-data directory: {data_NNN}/eval_NNN/.

        Identity = eval params; shared across all methods.
        """
        from src.registry import resolve_dir, get_policy_params, get_data_params, get_eval_params
        policy_parent = resolve_dir(self._get_env_root(), "policy", get_policy_params(self))
        data_parent = resolve_dir(policy_parent, "data", get_data_params(self))
        return resolve_dir(data_parent, "eval", get_eval_params(self))

    def get_logs_dir(self) -> Path:
        return Path(self.logs_root) / "experiments" / "logs"

    def get_wandb_dir(self) -> Path:
        return Path(self.logs_root) / "experiments" / "wandb"

    @classmethod
    def from_yaml(cls, path: Path) -> "ExperimentConfig":
        """Load configuration from YAML file.

        Supports two formats:
        1. Legacy: All config in a single file with method_configs list
        2. New: Main config with 'methods' list, loads each method from <method_name>.yaml
        """
        path = Path(path)
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)

        # Check if using new format (methods list instead of method_configs)
        if 'value_estimators' in config_dict:
            ve_dict = config_dict['value_estimators']
            if 'methods' in ve_dict and 'method_configs' not in ve_dict:
                # New format: load method configs from separate files
                method_configs = []
                config_dir = path.parent

                for method_name in ve_dict['methods']:
                    method_file = config_dir / f"{method_name}.yaml"
                    if not method_file.exists():
                        raise FileNotFoundError(
                            f"Method config file not found: {method_file}\n"
                            f"Expected file for method '{method_name}' in {config_dir}"
                        )

                    with open(method_file, 'r') as f:
                        method_dict = yaml.safe_load(f)

                    # Add name if not present (use filename)
                    if 'name' not in method_dict:
                        method_dict['name'] = method_name

                    method_configs.append(method_dict)

                # Replace methods list with loaded method_configs
                ve_dict['method_configs'] = method_configs
                del ve_dict['methods']

        # Load code versions from standalone file (search from config file's directory)
        code_versions = CodeVersions.load(search_dir=path.parent)
        config_dict['code_versions'] = code_versions

        config = cls.from_dict(config_dict)
        # Stash the absolute source path so downstream stages (e.g. Snakemake
        # shell rules) can reference the original config file.
        config._config_path = path.resolve()
        return config

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "ExperimentConfig":
        """Create configuration from dictionary."""
        # Parse nested configs
        env_config = EnvironmentConfig(**config_dict['environment'])
        policy_config = PolicyConfig(**config_dict['policy'])
        data_gen_config = DataGenerationConfig(**config_dict['data_generation'])
        network_config = NetworkConfig(**config_dict['network'])
        logging_config = LoggingConfig(**config_dict['logging'])
        eval_dict = config_dict.get('evaluation', {})
        traj_dict = eval_dict.get('trajectories', {})
        reset_dict = eval_dict.get('reset_states', {})
        gradref_dict = eval_dict.get('gradient_reference', {})
        modes_dict = eval_dict.get('modes', {})
        adv_dict = modes_dict.get('advantage', {})
        grad_dict = modes_dict.get('gradient', {})
        evaluation_config = EvaluationConfig(
            trajectories=TrajectoriesEvalConfig(**traj_dict),
            reset_states=ResetStatesEvalConfig(**reset_dict),
            gradient_reference=GradientReferenceConfig(**gradref_dict),
            modes=EvalModesConfig(
                value=bool(modes_dict.get('value', True)),
                trajectory=bool(modes_dict.get('trajectory', True)),
                advantage=AdvantageModeConfig(**adv_dict),
                gradient=GradientModeConfig(**grad_dict),
            ),
            seed=eval_dict.get('seed'),
        )

        # Parse value estimators config
        ve_dict = config_dict['value_estimators']
        training_config = ValueEstimatorTrainingConfig(**ve_dict['training'])

        # Parse method configs using registry
        method_configs = []
        if 'method_configs' in ve_dict:
            for method_dict in ve_dict['method_configs']:
                # Get the type and look up the config class
                estimator_type = EstimatorType(method_dict['type'])
                config_class = ESTIMATOR_CONFIG_REGISTRY[estimator_type]

                # Convert any dict values with integer keys to string keys
                # (YAML parses numeric keys as integers, but we need strings for per-episode configs)
                cleaned_dict = {}
                for key, value in method_dict.items():
                    if key == 'feature_extractor' and isinstance(value, dict):
                        # Parse nested FeatureExtractorConfig
                        cleaned_dict[key] = FeatureExtractorConfig(**value)
                    elif key == 'network' and isinstance(value, dict):
                        # Parse nested NetworkConfig
                        cleaned_dict[key] = NetworkConfig(**value)
                    elif isinstance(value, dict):
                        # Convert integer keys to strings
                        cleaned_value = {str(k): v for k, v in value.items()}
                        cleaned_dict[key] = cleaned_value
                    else:
                        cleaned_dict[key] = value

                # Create the config instance
                method_config = config_class(**cleaned_dict)
                method_configs.append(method_config)

        value_estimators_config = ValueEstimatorsConfig(
            training=training_config,
            method_configs=method_configs
        )

        config = cls(
            experiment_id=config_dict['experiment_id'],
            environment=env_config,
            policy=policy_config,
            data_generation=data_gen_config,
            value_estimators=value_estimators_config,
            network=network_config,
            logging=logging_config,
            evaluation=evaluation_config,
            code_versions=config_dict.get('code_versions', CodeVersions()),
            data_root=config_dict.get('data_root', '.'),
            logs_root=config_dict.get('logs_root', config_dict.get('data_root', '.'))
        )
        config._validate_seeds()
        config._validate_episode_subsets()
        return config

    def _validate_episode_subsets(self):
        """Each episode subset must fit in the batch it is drawn from.

        Training keeps the first n episodes of a batch, so a subset larger than the
        batch would silently train on fewer episodes than its label says.
        """
        subsets = self.value_estimators.training.episode_subsets
        if not subsets:
            return
        largest = max(subsets)
        dg = self.data_generation
        if largest > dg.episodes_per_batch:
            raise ValueError(
                f"episode_subsets go up to {largest} but data_generation.episodes_per_batch "
                f"is {dg.episodes_per_batch}; set episodes_per_batch >= {largest}.")
        if (any(mc.tuning is not None for mc in self.value_estimators.method_configs)
                and largest > dg.tuning_episodes):
            raise ValueError(
                f"episode_subsets go up to {largest} but data_generation.tuning_episodes "
                f"is {dg.tuning_episodes}; sweeps train every subset on the tuning batch, "
                f"so set tuning_episodes >= {largest}.")

    def _validate_seeds(self):
        """Ensure all seeds are explicitly provided (no implicit defaults)."""
        missing = []
        if self.policy.seed is None:
            missing.append('policy.seed')
        if self.data_generation.seed is None:
            missing.append('data_generation.seed')
        if self.value_estimators.training.seed is None:
            missing.append('value_estimators.training.seed')
        if self.evaluation.seed is None:
            missing.append('evaluation.seed')
        if missing:
            raise ValueError(
                f"Seeds must be explicitly provided in config. Missing: {', '.join(missing)}"
            )

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for serialization."""
        def dataclass_to_dict(obj):
            if hasattr(obj, '__dataclass_fields__'):
                return {k: dataclass_to_dict(v) for k, v in obj.__dict__.items()
                        if v is not None and v is not _UNSET and not k.startswith('_')}
            elif isinstance(obj, list):
                return [dataclass_to_dict(item) for item in obj]
            elif isinstance(obj, Enum):
                return obj.value
            else:
                return obj

        result = dataclass_to_dict(self)
        return result

    def save(self, path: Path):
        """Save configuration to YAML file."""
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)
