"""Train a single value estimator for one (batch, n_episodes) unit.

This module is the per-estimator training entry point. Each invocation trains
exactly ONE estimator — one method on one data batch for one episode count.
Fan-out over methods, batches, and episode counts is handled by the Snakemake
workflow at the repo root.
"""

# Suppress torch's CUDA driver probe on CPU-only nodes. The torch wheel from
# PyPI is built with CUDA (torch==2.9.1+cu128); on a node without an NVIDIA
# driver, every Adam.step() calls _cuda_graph_capture_health_check ->
# is_available() -> cudaGetDeviceCount, which retries cuInit and stalls ~95ms
# per call. Set CUDA_VISIBLE_DEVICES="" only when no driver is present; on
# GPU nodes leave it alone so torch can use the GPU. Must run before torch
# is imported.
import os
if ("CUDA_VISIBLE_DEVICES" not in os.environ
        and not os.path.exists("/proc/driver/nvidia/version")):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import copy
import json
import math
import random
import time
import zlib
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src.config import (
    ExperimentConfig, BaseEstimatorConfig, resolve_param_for_episodes,
    FeatureExtractorType,
)
from src.estimators import ESTIMATOR_REGISTRY
from src.data_preprocessing import preprocess_episodes, TransitionDataset


METHOD_ABBREV = {'monte_carlo': 'MC', 'td': 'TD', 'td_lambda': 'TDλ'}


def assert_no_cuda_probe_stall(threshold_ms: float = 10.0) -> None:
    """Fail fast if Adam.step() is paying a slow CUDA-driver probe.

    On CPU-only nodes with a CUDA-built torch wheel and no NVIDIA driver,
    each Adam step calls is_available() -> cudaGetDeviceCount, which stalls
    ~95ms. A tiny Linear+Adam loop normally runs in <1ms/step on CPU; if it
    is much slower, the env-var fix isn't active and the run will be ~50x
    slower than expected.
    """
    m = torch.nn.Linear(8, 1)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    x = torch.randn(4, 8)
    for _ in range(3):  # warmup
        opt.zero_grad(); m(x).sum().backward(); opt.step()
    t0 = time.perf_counter()
    for _ in range(20):
        opt.zero_grad(); m(x).sum().backward(); opt.step()
    per_step_ms = (time.perf_counter() - t0) / 20 * 1000
    if per_step_ms > threshold_ms:
        raise RuntimeError(
            f"Adam step took {per_step_ms:.1f} ms (threshold {threshold_ms} ms). "
            "This usually means torch's CUDA driver probe is firing on every "
            "Adam.step() because the CUDA-built torch wheel is running on a "
            "node without an NVIDIA driver. Aborting before wasting hours on "
            "a ~50x-slower run. Fix: ensure CUDA_VISIBLE_DEVICES='' is set "
            "before importing torch (this module sets it via os.environ at "
            "the top), or install the CPU torch wheel."
        )


def get_method_abbreviation(method_name: str) -> str:
    return METHOD_ABBREV.get(method_name, method_name)


def load_batch_data(batch_path: Path, max_episodes: int = None) -> dict:
    data = np.load(batch_path, allow_pickle=True)
    batch = {}
    for key in data.keys():
        if key in ['observations', 'actions', 'rewards', 'dones', 'next_observations']:
            eps = [arr for arr in data[key]]
            batch[key] = eps if max_episodes is None else eps[:max_episodes]
        else:
            batch[key] = data[key]
    return batch


def stable_seed(base_seed: int, *parts) -> int:
    """Derive a seed from base_seed and parts that is identical in every process.

    Python's hash() of strings is randomized per process (PYTHONHASHSEED), so it
    cannot be used for reproducible seeds.
    """
    key = "/".join(str(p) for p in parts).encode()
    return base_seed + zlib.crc32(key) % (2**31)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def apply_hyperparams(method_config: BaseEstimatorConfig, params: dict):
    """Return a copy of method_config with the given hyperparameter values merged in."""
    updated = copy.deepcopy(method_config)
    for key, value in params.items():
        if value is None:
            continue
        if key == 'rbf_n_components' and updated.feature_extractor is not None:
            updated.feature_extractor.n_components = int(value)
        elif key == 'rbf_gamma' and updated.feature_extractor is not None:
            updated.feature_extractor.gamma = float(value)
        elif hasattr(updated, key):
            current = getattr(updated, key)
            if isinstance(current, bool):
                setattr(updated, key, bool(value))
            elif isinstance(current, int):
                setattr(updated, key, int(value))
            else:
                setattr(updated, key, value)
        else:
            raise ValueError(f"Unknown hyperparameter '{key}' for method {method_config.name}")
    return updated


def apply_tuned_hyperparams(method_config: BaseEstimatorConfig, tuned_path: Path):
    """Return a copy of method_config with values from tuned_hyperparams.json merged in."""
    if not tuned_path.exists():
        return method_config
    with open(tuned_path, 'r') as f:
        return apply_hyperparams(method_config, json.load(f))


def _resolve_method_config(method_config, num_episodes, experiment_config):
    """Resolve per-episode hyperparams and auto-set policy_path if needed."""
    resolved = method_config.resolve_for_episodes(num_episodes)
    if (resolved.feature_extractor
            and resolved.feature_extractor.type == FeatureExtractorType.POLICY_REPRESENTATION
            and resolved.feature_extractor.policy_path is None):
        policy_path = experiment_config.get_policy_dir() / "policy_final.zip"
        resolved.feature_extractor.policy_path = str(policy_path)
    return resolved


FIELDS = ('rewards', 'dones', 'mc_returns', 'features', 'next_features')


def _batches(data: dict, batch_size: int, generator: Optional[torch.Generator] = None):
    """Yield minibatches of the given tensors, in random order if a generator is given."""
    n = len(data['idx'])
    order = (torch.randperm(n, generator=generator, device=data['idx'].device)
             if generator is not None else None)
    for i in range(0, n, batch_size):
        sel = order[i:i + batch_size] if order is not None else slice(i, i + batch_size)
        yield {k: v[sel] for k, v in data.items()}


def _active_tensors(dataset: TransitionDataset, device) -> dict:
    """Active rows of the dataset's cached features and targets, on device."""
    idx = dataset.active.nonzero(as_tuple=True)[0]
    data = {k: getattr(dataset, k)[idx].to(device) for k in FIELDS}
    data['idx'] = idx.to(device)
    return data


def fit(module, train_dataset, val_dataset, batch_size: int, max_epochs: int,
        val_every: int, patience: int, min_delta: float, log_fn=None):
    """Train `module` with Adam, keeping the weights with the lowest monitored loss.

    Monitors the validation MC loss every `val_every` epochs, or the training
    MC loss every epoch without a validation set. Stops when the monitored loss
    has not improved by more than `min_delta` for `patience` checks, or is not
    finite. Loads the best weights into `module` before returning train info.
    """
    module.prepare_training()
    device = module.device
    train = _active_tensors(train_dataset, device)
    val = _active_tensors(val_dataset, device) if val_dataset is not None else None
    if val is None:
        val_every = 1
    optimizer = module.configure_optimizers()
    generator = torch.Generator(device=device)
    generator.manual_seed(torch.initial_seed() + 1)  # derived from the run seed

    best, best_epoch, best_state = float('inf'), None, None
    stop_best, wait = float('inf'), 0
    step, epoch = 0, 0
    start = time.perf_counter()
    while epoch < max_epochs:
        module.train()
        module.on_epoch_start(epoch)
        sums, n_rows = {}, 0
        for batch in _batches(train, batch_size, generator):
            module.on_step_start(step)
            loss, metrics = module.training_step(batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            module.on_step_end()
            step += 1
            n = len(batch['idx'])
            for k, v in metrics.items():
                sums[k] = sums.get(k, 0.0) + v * n
            n_rows += n
        epoch += 1
        logs = {k: (v / n_rows).item() for k, v in sums.items()}

        if epoch % val_every == 0:
            if val is not None:
                module.eval()
                total = sum(module.validation_step(b) * len(b['idx'])
                            for b in _batches(val, batch_size))
                logs['val/mc_loss'] = (total / len(val['idx'])).item()
            current = logs['val/mc_loss' if val is not None else 'train/mc_loss']
            if current < best:
                best, best_epoch = current, epoch
                best_state = copy.deepcopy(module.state_dict())
            if not math.isfinite(current):
                print(f"Monitored loss is {current} at epoch {epoch}; stopping.")
                break
            if current < stop_best - min_delta:
                stop_best, wait = current, 0
            else:
                wait += 1
                if wait >= patience:
                    break
        if log_fn is not None:
            log_fn({**logs, 'epoch': epoch})

    if best_state is not None:
        module.load_state_dict(best_state)
    module.eval()
    return best, {
        'best_epoch': best_epoch,
        'epochs_trained': epoch,
        'max_epochs': max_epochs,
        'stopped_early': epoch < max_epochs,
        'train_seconds': round(time.perf_counter() - start, 2),
    }


def train_single_estimator(
    method_config: BaseEstimatorConfig,
    train_batch: dict,
    validation_dataset,
    config: ExperimentConfig,
    method_name: str,
    batch_name: str,
    num_episodes: int,
    use_wandb: bool,
    checkpoint_path: Optional[Path] = None,
):
    """Train one estimator; save the best weights to checkpoint_path if given.

    Returns (best_mc_loss, trained_module, train_info); the module holds the best weights.
    """
    gamma = config.value_estimators.training.gamma
    training_config = config.value_estimators.training
    obs_dim = train_batch['observations'].shape[-1]

    resolved_config = _resolve_method_config(method_config, num_episodes, config)

    ModuleClass = ESTIMATOR_REGISTRY[type(resolved_config)]
    module = ModuleClass.from_config(resolved_config, config.network, obs_dim, gamma)
    module.to("cuda" if torch.cuda.is_available() else "cpu")

    # Resolve batch_size and max_epochs for this episode count
    batch_size_raw = (resolved_config.batch_size if resolved_config.batch_size is not None
                     else training_config.batch_size)
    batch_size = resolve_param_for_episodes(batch_size_raw, num_episodes)
    max_epochs_raw = (resolved_config.max_epochs if resolved_config.max_epochs is not None
                     else training_config.max_epochs)
    max_epochs = resolve_param_for_episodes(max_epochs_raw, num_episodes)

    # Reward centering (method override takes precedence)
    reward_centering = (resolved_config.reward_centering
                       if resolved_config.reward_centering is not None
                       else training_config.reward_centering)

    train_dataset = TransitionDataset(train_batch)
    module.configure_pretraining(
        train_dataset=train_dataset,
        val_dataset=validation_dataset,
        batch_size=batch_size,
        reward_centering=reward_centering,
    )

    # Validate every eval_frequency epochs (at least once); patience is
    # converted from epochs to validation checks.
    has_val = validation_dataset is not None
    val_every = max(1, min(training_config.eval_frequency, max_epochs)) if has_val else 1
    patience = math.ceil(training_config.convergence_patience / val_every)

    run = None
    if use_wandb and config.logging.use_wandb:
        import wandb
        run = wandb.init(
            project=config.logging.get_project_name(config.environment.name),
            entity=config.logging.wandb_entity,
            name=f"{get_method_abbreviation(method_name)} ({config.environment.name}, "
                 f"#{batch_name}, #ep {num_episodes})",
            group=config.experiment_id,
            mode=config.logging.wandb_mode,
            dir=(str(config.get_estimator_dir(method_config) / "wandb_offline")
                 if config.logging.wandb_mode == "offline" else None),
            tags=[method_name, f"batch_{batch_name}", f"{num_episodes}_episodes",
                  config.environment.name],
            config={k: v for k, v in module.hparams.items() if k != 'feature_extractor_save_info'},
        )

    best, train_info = fit(
        module, train_dataset, validation_dataset, batch_size, max_epochs,
        val_every, patience, training_config.convergence_threshold,
        log_fn=run.log if run is not None else None,
    )
    if run is not None:
        run.finish()

    if checkpoint_path is not None:
        module.save_checkpoint(checkpoint_path)
    return best, module, train_info


def train_one_estimator(
    config: ExperimentConfig,
    method_config: BaseEstimatorConfig,
    batch_path: Path,
    output_dir: Path,
    batch_name: str,
    n_episodes: int,
    use_wandb: bool = True,
    sweep_mode: bool = False,
) -> dict:
    """Train one estimator for a single (batch, n_episodes) unit.

    Atomic training operation. Fan-out over methods, batches, and episode counts
    is the caller's responsibility.
    """
    gamma = config.value_estimators.training.gamma
    truncation_coefficient = config.value_estimators.training.truncation_coefficient
    method_name = method_config.name

    if not sweep_mode:
        tuned_path = config.get_estimator_dir(method_config) / "sweeps" / "tuned_hyperparams.json"
        method_config = apply_tuned_hyperparams(method_config, tuned_path)

    train_seed = stable_seed(config.value_estimators.training.seed,
                             method_name, batch_name, n_episodes)
    seed_everything(train_seed)

    # Validation batch
    validation_batch_path = batch_path.parent / f"{batch_path.stem}_validation.npz"
    validation_dataset = None
    if validation_batch_path.exists():
        print(f"Found validation batch at {validation_batch_path}")
        val_raw = load_batch_data(validation_batch_path)
        val_proc = preprocess_episodes(val_raw, gamma, truncation_coefficient)
        validation_dataset = TransitionDataset(val_proc)
    else:
        print(f"No validation batch at {validation_batch_path}; training without validation.")

    # Training batch (capped to n_episodes for subset ablation)
    train_raw = load_batch_data(batch_path, max_episodes=n_episodes)
    train_batch = preprocess_episodes(train_raw, gamma, truncation_coefficient)

    episodes_dir = output_dir / str(n_episodes) / f"batch_{batch_name}"
    if not sweep_mode:
        episodes_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = episodes_dir / "estimator.pt"

    print(f"\nTraining {method_name}  batch={batch_name}  n_ep={n_episodes}")

    best_mc_loss, module, train_info = train_single_estimator(
        method_config, train_batch, validation_dataset, config, method_name, batch_name,
        n_episodes, use_wandb=use_wandb and not sweep_mode,
        checkpoint_path=None if sweep_mode else checkpoint_path,
    )

    if not sweep_mode:
        print(f"Saved estimator (best MC loss={best_mc_loss:.6f}) to {checkpoint_path}")

        stats = {
            'method': method_name,
            'batch_name': batch_name,
            'n_episodes': n_episodes,
            'final_mc_loss': best_mc_loss,
            **train_info,
        }
        with open(episodes_dir / "training_stats.json", 'w') as f:
            json.dump(stats, f, indent=2)

        data_metadata = {}
        data_metadata_path = batch_path.parent / "data_metadata.json"
        if data_metadata_path.exists():
            with open(data_metadata_path, 'r') as f:
                data_metadata = json.load(f)

        estimator_metadata = {
            'method': method_name,
            'batch_name': batch_name,
            'n_episodes': n_episodes,
            'batch_path': str(batch_path),
            'gamma': gamma,
            'final_mc_loss': best_mc_loss,
            'seed': config.value_estimators.training.seed,
            'max_epochs': config.value_estimators.training.max_epochs,
            'convergence_threshold': config.value_estimators.training.convergence_threshold,
            'convergence_patience': config.value_estimators.training.convergence_patience,
            'estimator_config': asdict(method_config),
            'network_config': {
                'hidden_sizes': config.network.hidden_sizes,
                'activation': config.network.activation,
            },
            'data_metadata': data_metadata,
            **train_info,  # last, so the resolved max_epochs wins over the global one
        }
        with open(episodes_dir / "estimator_metadata.json", 'w') as f:
            json.dump(estimator_metadata, f, indent=2)

    print(f"Training complete for {method_name} batch_{batch_name} n_ep={n_episodes}.")
    return {'num_episodes': n_episodes, 'best_mc_loss': best_mc_loss, **train_info}


def main():
    parser = argparse.ArgumentParser(
        description="Train one value estimator for a single (batch, n_episodes) unit."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method", type=str, required=True)
    parser.add_argument("--batch-idx", type=int, required=True)
    parser.add_argument("--n-episodes", type=int, required=True)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    config = ExperimentConfig.from_yaml(args.config)
    assert_no_cuda_probe_stall()

    method_config = None
    for mc in config.value_estimators.method_configs:
        if mc.name == args.method:
            method_config = mc
            break
    if method_config is None:
        available = [mc.name for mc in config.value_estimators.method_configs]
        parser.error(f"Method '{args.method}' not found. Available: {available}")

    batch_name = str(args.batch_idx)
    batch_path = config.get_data_dir() / f"batch_{batch_name}.npz"
    output_dir = config.get_estimator_dir(method_config)

    output_dir.mkdir(parents=True, exist_ok=True)
    config.save(output_dir / "config.yaml")

    train_one_estimator(
        config=config,
        method_config=method_config,
        batch_path=batch_path,
        output_dir=output_dir,
        batch_name=batch_name,
        n_episodes=args.n_episodes,
        use_wandb=not args.no_wandb,
    )


if __name__ == "__main__":
    main()
