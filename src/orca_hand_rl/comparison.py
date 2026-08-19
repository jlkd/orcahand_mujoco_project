"""Matched, checkpoint-based evaluation for ORCA Hand control policies.

The evaluator deliberately keeps training-framework concerns at the boundary:
Stable-Baselines3 PPO policies are loaded through SB3, while FlashSAC actors are
loaded read-only from an external FlashSAC checkout.  Every policy is evaluated
on the exact same ``(object_jitter, reset_seed)`` cells and the realized object
position is recorded so that the matching can be audited after the run.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import re
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np


SUPPORTED_ALGORITHMS = ("ppo", "flashsac", "prior")
RESULT_FORMAT_VERSION = 1


@dataclass(frozen=True)
class PolicySpec:
    """Description of one policy checkpoint in a comparison.

    ``environment_steps`` should mean simulator transitions, not optimizer or
    vector-environment interaction steps.  It is optional, but convergence
    plots are only meaningful when it is supplied in the same units for both
    algorithms.
    """

    label: str
    algorithm: str
    checkpoint: Path | None = None
    train_seed: int | None = None
    environment_steps: int | None = None

    def __post_init__(self) -> None:
        algorithm = self.algorithm.lower()
        object.__setattr__(self, "algorithm", algorithm)
        if algorithm not in SUPPORTED_ALGORITHMS:
            raise ValueError(
                f"Unsupported algorithm {self.algorithm!r}; choose one of "
                f"{SUPPORTED_ALGORITHMS}"
            )
        if not self.label.strip():
            raise ValueError("Policy labels must not be empty")
        if algorithm == "prior" and self.checkpoint is not None:
            raise ValueError("The motion-prior baseline does not take a checkpoint")
        if algorithm != "prior" and self.checkpoint is None:
            raise ValueError(f"{algorithm} requires a checkpoint path")
        if self.environment_steps is not None and self.environment_steps < 0:
            raise ValueError("environment_steps must be non-negative")

    def to_json(self) -> dict[str, Any]:
        result = asdict(self)
        result["checkpoint"] = (
            str(self.checkpoint.resolve()) if self.checkpoint is not None else None
        )
        return result


@dataclass
class PolicyHandle:
    """A framework-independent deterministic policy and its load metadata."""

    predict: Callable[[np.ndarray], np.ndarray]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class _PolicyEvaluationJob:
    """Pickle-safe inputs for evaluating one checkpoint in a worker process."""

    spec: PolicySpec
    task: str
    seeds: tuple[int, ...]
    jitters: tuple[float, ...]
    flashsac_root: Path
    device: str
    max_episode_steps: int | None


def _resolve_checkpoint(path: str | Path, algorithm: str) -> Path:
    checkpoint = Path(path).expanduser()
    if algorithm == "ppo" and not checkpoint.exists():
        zipped = checkpoint.with_suffix(".zip")
        if zipped.exists():
            checkpoint = zipped
    checkpoint = checkpoint.resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    if algorithm == "flashsac":
        actor_path = checkpoint / "actor.pt" if checkpoint.is_dir() else checkpoint
        if not actor_path.is_file():
            raise FileNotFoundError(
                "A FlashSAC checkpoint must be actor.pt or a directory containing "
                f"actor.pt: {checkpoint}"
            )
    return checkpoint


def _infer_train_seed(path: Path) -> int | None:
    for part in reversed(path.parts):
        match = re.search(r"(?:^|[_-])seed[_-]?(\d+)", part, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def _ppo_sidecar(path: Path) -> dict[str, Any]:
    metadata_path = path.parent / "metadata.json"
    if not metadata_path.is_file():
        return {}
    try:
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def checkpoint_policy_spec(
    algorithm: str,
    checkpoint: str | Path,
    *,
    label: str | None = None,
    train_seed: int | None = None,
    environment_steps: int | None = None,
) -> PolicySpec:
    """Build a spec and infer safe metadata available beside the checkpoint."""

    algorithm = algorithm.lower()
    if algorithm not in {"ppo", "flashsac"}:
        raise ValueError("checkpoint_policy_spec supports ppo or flashsac")
    path = _resolve_checkpoint(checkpoint, algorithm)
    sidecar = _ppo_sidecar(path) if algorithm == "ppo" else {}
    if train_seed is None:
        sidecar_seed = sidecar.get("seed")
        train_seed = (
            int(sidecar_seed)
            if isinstance(sidecar_seed, (int, np.integer))
            else _infer_train_seed(path)
        )
    if environment_steps is None and algorithm == "ppo":
        sidecar_steps = sidecar.get("trained_timesteps")
        if isinstance(sidecar_steps, (int, np.integer)):
            environment_steps = int(sidecar_steps)

    if label is None:
        if algorithm == "ppo":
            label = f"ppo:{path.parent.name}/{path.stem}"
        else:
            checkpoint_dir = path if path.is_dir() else path.parent
            label = f"flashsac:{checkpoint_dir.parent.name}/{checkpoint_dir.name}"
    return PolicySpec(
        label=label,
        algorithm=algorithm,
        checkpoint=path,
        train_seed=train_seed,
        environment_steps=environment_steps,
    )


def load_policy_manifest(path: str | Path) -> list[PolicySpec]:
    """Load policy specs from a JSON manifest.

    Relative checkpoint paths are interpreted relative to the manifest.  The
    accepted top-level form is either ``{"policies": [...]}`` or a bare list.
    """

    manifest_path = Path(path).expanduser().resolve()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = data.get("policies") if isinstance(data, dict) else data
    if not isinstance(entries, list):
        raise ValueError("Manifest must be a list or an object with a policies list")

    specs: list[PolicySpec] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest policy {index} must be an object")
        algorithm = str(entry.get("algorithm", "")).lower()
        if algorithm == "prior":
            specs.append(
                PolicySpec(
                    label=str(entry.get("label", "motion_prior")),
                    algorithm="prior",
                    environment_steps=0,
                )
            )
            continue
        raw_checkpoint = entry.get("checkpoint")
        if not isinstance(raw_checkpoint, str) or not raw_checkpoint:
            raise ValueError(f"Manifest policy {index} has no checkpoint")
        checkpoint = Path(raw_checkpoint).expanduser()
        if not checkpoint.is_absolute():
            checkpoint = manifest_path.parent / checkpoint
        environment_steps = entry.get("environment_steps")
        if environment_steps is None:
            environment_steps = entry.get("env_steps")
        specs.append(
            checkpoint_policy_spec(
                algorithm,
                checkpoint,
                label=str(entry["label"]) if "label" in entry else None,
                train_seed=(
                    int(entry["train_seed"])
                    if entry.get("train_seed") is not None
                    else None
                ),
                environment_steps=(
                    int(environment_steps) if environment_steps is not None else None
                ),
            )
        )
    validate_policy_specs(specs)
    return specs


def validate_policy_specs(specs: Sequence[PolicySpec]) -> None:
    if not specs:
        raise ValueError("At least one policy is required")
    labels = [spec.label for spec in specs]
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        raise ValueError(f"Policy labels must be unique; duplicates: {duplicates}")


def _strip_state_prefixes(state_dict: Mapping[str, Any]) -> dict[str, Any]:
    prefixes = ("_orig_mod.", "module.")
    cleaned: dict[str, Any] = {}
    for raw_key, value in state_dict.items():
        key = str(raw_key)
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    changed = True
        cleaned[key] = value
    return cleaned


def infer_flashsac_actor_shape(
    state_dict: Mapping[str, Any],
) -> tuple[int, int, int, int]:
    """Infer ``(observation_dim, action_dim, hidden_dim, num_blocks)``."""

    state = _strip_state_prefixes(state_dict)
    try:
        embed_weight = state["embedder.w.w.weight"]
        mean_bias = state["predictor.mean_bias"]
        hidden_dim, observation_dim = (int(v) for v in embed_weight.shape)
        action_dim = int(mean_bias.shape[0])
    except (KeyError, AttributeError, TypeError, ValueError) as exc:
        raise ValueError(
            "Unrecognized FlashSAC actor state dict; expected embedder.w.w.weight "
            "and predictor.mean_bias"
        ) from exc
    block_ids = {
        int(match.group(1))
        for key in state
        if (match := re.match(r"encoder\.(\d+)\.", key)) is not None
    }
    if not block_ids or block_ids != set(range(max(block_ids) + 1)):
        raise ValueError("FlashSAC actor encoder blocks are missing or non-contiguous")
    return observation_dim, action_dim, hidden_dim, len(block_ids)


def _load_flashsac_layer_module(flashsac_root: Path) -> ModuleType:
    layer_path = flashsac_root / "flash_rl" / "agents" / "flashSAC" / "layer.py"
    if not layer_path.is_file():
        raise FileNotFoundError(
            "Could not find FlashSAC actor layers at "
            f"{layer_path}; pass the correct --flashsac-root"
        )
    digest = hashlib.sha1(str(layer_path).encode("utf-8")).hexdigest()[:12]
    module_name = f"_orca_hand_external_flashsac_layer_{digest}"
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(module_name, layer_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load FlashSAC layer module from {layer_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module

    # layer.py imports one small distribution helper through FlashSAC's package
    # hierarchy. Importing that hierarchy normally also imports the training
    # stack (including JAX), which actor-only evaluation neither needs nor
    # should require. Supply the helper temporarily while executing layer.py,
    # then restore the interpreter's module table exactly as it was.
    dependency_names = (
        "flash_rl",
        "flash_rl.agents",
        "flash_rl.agents.utils",
        "flash_rl.agents.utils.distribution",
    )
    missing = object()
    previous_modules = {
        name: sys.modules.get(name, missing) for name in dependency_names
    }
    import torch.nn.functional as functional

    for package_name in dependency_names[:-1]:
        package = ModuleType(package_name)
        package.__path__ = []  # type: ignore[attr-defined]
        package.__package__ = package_name
        sys.modules[package_name] = package
    distribution = ModuleType(dependency_names[-1])

    def safe_tanh_log_det_jacobian(value: Any) -> Any:
        return 2.0 * (math.log(2.0) - value - functional.softplus(-2.0 * value))

    distribution.safe_tanh_log_det_jacobian = safe_tanh_log_det_jacobian  # type: ignore[attr-defined]
    sys.modules[dependency_names[-1]] = distribution
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    finally:
        for name, previous in previous_modules.items():
            if previous is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous  # type: ignore[assignment]
    return module


def _load_torch_checkpoint(actor_path: Path, device: str) -> Mapping[str, Any]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Loading PPO or FlashSAC checkpoints requires PyTorch. Run the "
            "comparison with an interpreter that has torch installed."
        ) from exc
    try:
        checkpoint = torch.load(actor_path, map_location=device, weights_only=True)
    except TypeError:  # PyTorch before weights_only was added.
        checkpoint = torch.load(actor_path, map_location=device)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"FlashSAC actor checkpoint is not a mapping: {actor_path}")
    state = checkpoint.get("network_state_dict", checkpoint)
    if not isinstance(state, Mapping):
        raise ValueError(f"FlashSAC checkpoint has no network state: {actor_path}")
    return state


def load_flashsac_policy(
    checkpoint: str | Path,
    *,
    observation_dim: int,
    action_dim: int,
    flashsac_root: str | Path,
    device: str = "cpu",
) -> PolicyHandle:
    """Load only the deterministic actor from an external FlashSAC checkpoint.

    This avoids importing FlashSAC's training stack (JAX, replay buffers, Hydra,
    and critic state are unnecessary for evaluation) while using the actor
    layer implementation from the specified external checkout.
    """

    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise RuntimeError("FlashSAC actor evaluation requires PyTorch") from exc

    checkpoint_path = _resolve_checkpoint(checkpoint, "flashsac")
    actor_path = (
        checkpoint_path / "actor.pt" if checkpoint_path.is_dir() else checkpoint_path
    )
    state = _load_torch_checkpoint(actor_path, device)
    cleaned_state = _strip_state_prefixes(state)
    ckpt_obs_dim, ckpt_action_dim, hidden_dim, num_blocks = infer_flashsac_actor_shape(
        cleaned_state
    )
    if ckpt_obs_dim != observation_dim or ckpt_action_dim != action_dim:
        raise ValueError(
            "FlashSAC checkpoint/environment dimension mismatch: checkpoint "
            f"expects obs={ckpt_obs_dim}, action={ckpt_action_dim}, but task has "
            f"obs={observation_dim}, action={action_dim}. This usually means the "
            "checkpoint was trained for a different task or observation layout."
        )

    root = Path(flashsac_root).expanduser().resolve()
    layers = _load_flashsac_layer_module(root)

    class ExternalFlashSACActor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedder = layers.FlashSACEmbedder(
                input_dim=ckpt_obs_dim, hidden_dim=hidden_dim
            )
            self.encoder = nn.ModuleList(
                [layers.FlashSACBlock(hidden_dim) for _ in range(num_blocks)]
            )
            self.post_norm = layers.UnitRMSNorm(hidden_dim)
            self.predictor = layers.NormalTanhPolicy(
                hidden_dim=hidden_dim, action_dim=ckpt_action_dim
            )

        def get_mean_and_std(
            self, observations: Any, training: bool
        ) -> tuple[Any, Any]:
            features = self.embedder(observations, training)
            for block in self.encoder:
                features = block(features, training)
            features = self.post_norm(features)
            return self.predictor.get_mean_and_std(features, training)

    actor = ExternalFlashSACActor().to(device)
    actor.load_state_dict(cleaned_state, strict=True)
    actor.eval()

    def predict(observation: np.ndarray) -> np.ndarray:
        obs = torch.as_tensor(
            np.asarray(observation, dtype=np.float32), device=device
        ).reshape(1, observation_dim)
        with torch.inference_mode():
            mean, _ = actor.get_mean_and_std(obs, training=False)
            action = torch.tanh(mean)
        return action[0].detach().cpu().numpy().astype(np.float32, copy=False)

    return PolicyHandle(
        predict=predict,
        metadata={
            "actor_path": str(actor_path),
            "flashsac_root": str(root),
            "observation_dim": ckpt_obs_dim,
            "action_dim": ckpt_action_dim,
            "hidden_dim": hidden_dim,
            "num_blocks": num_blocks,
            "device": device,
        },
    )


def load_policy(
    spec: PolicySpec,
    *,
    observation_dim: int,
    action_dim: int,
    flashsac_root: str | Path,
    device: str = "cpu",
) -> PolicyHandle:
    """Load a deterministic policy behind a common NumPy callable."""

    if spec.algorithm == "prior":
        return PolicyHandle(
            predict=lambda observation: np.zeros(action_dim, dtype=np.float32),
            metadata={
                "observation_dim": observation_dim,
                "action_dim": action_dim,
                "controller": "zero residual (motion prior alone)",
            },
        )
    if spec.algorithm == "flashsac":
        assert spec.checkpoint is not None
        return load_flashsac_policy(
            spec.checkpoint,
            observation_dim=observation_dim,
            action_dim=action_dim,
            flashsac_root=flashsac_root,
            device=device,
        )

    assert spec.checkpoint is not None
    try:
        from stable_baselines3 import PPO
    except ImportError as exc:
        raise RuntimeError(
            "PPO checkpoint evaluation requires stable-baselines3"
        ) from exc
    model = PPO.load(spec.checkpoint, env=None, device=device)
    model_obs_shape = getattr(model.observation_space, "shape", None)
    model_action_shape = getattr(model.action_space, "shape", None)
    if model_obs_shape != (observation_dim,) or model_action_shape != (action_dim,):
        raise ValueError(
            "PPO checkpoint/environment dimension mismatch: checkpoint expects "
            f"obs={model_obs_shape}, action={model_action_shape}, but task has "
            f"obs={(observation_dim,)}, action={(action_dim,)}"
        )

    def predict(observation: np.ndarray) -> np.ndarray:
        action, _ = model.predict(observation, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    return PolicyHandle(
        predict=predict,
        metadata={
            "observation_dim": observation_dim,
            "action_dim": action_dim,
            "device": str(model.device),
            "stable_baselines3_class": type(model).__name__,
        },
    )


def _object_position(env: Any, info: Mapping[str, Any]) -> list[float | None]:
    base_env = getattr(env, "unwrapped", env)
    getter = getattr(base_env, "_object_pos", None)
    if callable(getter):
        try:
            position = np.asarray(getter(), dtype=np.float64).reshape(-1)
            if position.size >= 3 and np.all(np.isfinite(position[:3])):
                return [float(value) for value in position[:3]]
        except (AttributeError, TypeError, ValueError):
            pass
    height = info.get("object_height")
    return [None, None, float(height) if height is not None else None]


def _optional_float(info: Mapping[str, Any], key: str) -> float | None:
    value = info.get(key)
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _finite_mean(values: Iterable[float | None]) -> float | None:
    finite = [
        float(value) for value in values if value is not None and math.isfinite(value)
    ]
    return float(np.mean(finite)) if finite else None


def run_matched_episode(
    env: Any,
    policy: Callable[[np.ndarray], np.ndarray],
    *,
    reset_seed: int,
    object_jitter: float,
    action_dim: int,
    max_episode_steps: int | None = None,
) -> dict[str, Any]:
    """Run one deterministic episode and retain task-relevant diagnostics."""

    obs, info = env.reset(
        seed=int(reset_seed), options={"object_jitter": float(object_jitter)}
    )
    initial_position = _object_position(env, info)
    heights: list[float | None] = [_optional_float(info, "object_height")]
    contacts: list[float | None] = []
    residual_norms: list[float | None] = []
    action_norms: list[float] = []
    physical_closures: list[float | None] = []
    reach_distances: list[float | None] = []
    prior_scores: list[float | None] = []
    right_margins: list[float | None] = []

    episode_return = 0.0
    episode_length = 0
    ever_success = bool(info.get("is_success", False))
    ever_dropped = bool(info.get("dropped", False))
    terminated = truncated = capped = False
    start = time.perf_counter()
    while not (terminated or truncated):
        action = np.asarray(policy(np.asarray(obs)), dtype=np.float32)
        if action.shape != (action_dim,):
            raise ValueError(
                f"Policy returned action shape {action.shape}; expected {(action_dim,)}"
            )
        if not np.all(np.isfinite(action)):
            raise FloatingPointError("Policy returned a non-finite action")
        obs, reward, terminated, truncated, info = env.step(action)
        episode_return += float(reward)
        episode_length += 1
        action_norms.append(float(np.linalg.norm(action)))
        heights.append(_optional_float(info, "object_height"))
        contacts.append(_optional_float(info, "contact_count"))
        residual_norms.append(_optional_float(info, "residual_action_norm"))
        physical_closures.append(_optional_float(info, "physical_closure"))
        reach_distances.append(_optional_float(info, "reach_distance"))
        prior_scores.append(_optional_float(info, "action_prior_score"))
        right_margins.append(_optional_float(info, "robot_right_margin"))
        ever_success = ever_success or bool(info.get("is_success", False))
        ever_dropped = ever_dropped or bool(info.get("dropped", False))
        if (
            max_episode_steps is not None
            and episode_length >= max_episode_steps
            and not (terminated or truncated)
        ):
            capped = True
            break
    wall_seconds = time.perf_counter() - start

    finite_heights = [value for value in heights if value is not None]
    finite_contacts = [value for value in contacts if value is not None]
    finite_residuals = [value for value in residual_norms if value is not None]
    finite_closures = [value for value in physical_closures if value is not None]
    finite_reaches = [value for value in reach_distances if value is not None]
    finite_prior_scores = [value for value in prior_scores if value is not None]
    finite_margins = [value for value in right_margins if value is not None]
    initial_height = initial_position[2]

    if ever_success:
        termination_reason = "success"
    elif ever_dropped:
        termination_reason = "dropped"
    elif capped:
        termination_reason = "evaluation_cap"
    elif truncated:
        termination_reason = "environment_truncated"
    elif terminated:
        termination_reason = "environment_terminated"
    else:  # Defensive: the loop always exits through one of the cases above.
        termination_reason = "unknown"

    max_height = max(finite_heights) if finite_heights else None
    return {
        "eval_seed": int(reset_seed),
        "object_jitter": float(object_jitter),
        "initial_object_x": initial_position[0],
        "initial_object_y": initial_position[1],
        "initial_object_z": initial_position[2],
        "episode_return": float(episode_return),
        "episode_length": episode_length,
        "success": ever_success,
        "dropped": ever_dropped,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "evaluation_capped": capped,
        "termination_reason": termination_reason,
        "final_object_height": finite_heights[-1] if finite_heights else None,
        "max_object_height": max_height,
        "min_object_height": min(finite_heights) if finite_heights else None,
        "max_height_gain": (
            float(max_height - initial_height)
            if max_height is not None and initial_height is not None
            else None
        ),
        "final_contacts": finite_contacts[-1] if finite_contacts else None,
        "max_contacts": max(finite_contacts) if finite_contacts else None,
        "mean_contacts": _finite_mean(finite_contacts),
        "contact_step_fraction": (
            float(np.mean(np.asarray(finite_contacts) > 0.0))
            if finite_contacts
            else None
        ),
        "three_contact_step_fraction": (
            float(np.mean(np.asarray(finite_contacts) >= 3.0))
            if finite_contacts
            else None
        ),
        "final_residual_norm": finite_residuals[-1] if finite_residuals else None,
        "mean_residual_norm": _finite_mean(finite_residuals),
        "max_residual_norm": max(finite_residuals) if finite_residuals else None,
        "mean_action_norm": _finite_mean(action_norms),
        "max_action_norm": max(action_norms) if action_norms else None,
        "final_physical_closure": finite_closures[-1] if finite_closures else None,
        "max_physical_closure": max(finite_closures) if finite_closures else None,
        "final_reach_distance": finite_reaches[-1] if finite_reaches else None,
        "min_reach_distance": min(finite_reaches) if finite_reaches else None,
        "mean_action_prior_score": _finite_mean(finite_prior_scores),
        "min_robot_right_margin": min(finite_margins) if finite_margins else None,
        "episode_wall_seconds": float(wall_seconds),
    }


def _evaluate_policy_job(
    job: _PolicyEvaluationJob,
    progress: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load and evaluate one policy across its complete matched grid.

    Keeping this function at module scope and passing only ``job`` to the
    process pool means policy objects, environments, and callbacks are never
    pickled.  ``progress`` is used only by the serial path.
    """

    from orca_hand_rl.envs import make_env

    spec = job.spec
    env = make_env(job.task, seed=job.seeds[0])
    try:
        base_env = getattr(env, "unwrapped", env)
        if not hasattr(base_env, "object_jitter"):
            raise ValueError(
                f"Task {job.task!r} does not expose object_jitter; choose an "
                "arm/object task for this robustness comparison"
            )
        observation_shape = getattr(env.observation_space, "shape", None)
        action_shape = getattr(env.action_space, "shape", None)
        if (
            observation_shape is None
            or len(observation_shape) != 1
            or action_shape is None
            or len(action_shape) != 1
        ):
            raise ValueError("Comparison requires flat observation and action spaces")
        observation_dim = int(observation_shape[0])
        action_dim = int(action_shape[0])
        if progress:
            progress(f"Loading {spec.label} ({spec.algorithm})")
        handle = load_policy(
            spec,
            observation_dim=observation_dim,
            action_dim=action_dim,
            flashsac_root=job.flashsac_root,
            device=job.device,
        )
        episodes: list[dict[str, Any]] = []
        for jitter in job.jitters:
            for seed in job.seeds:
                if progress:
                    progress(f"Evaluating {spec.label}: jitter={jitter:g}, seed={seed}")
                row = run_matched_episode(
                    env,
                    handle.predict,
                    reset_seed=seed,
                    object_jitter=jitter,
                    action_dim=action_dim,
                    max_episode_steps=job.max_episode_steps,
                )
                row.update(
                    {
                        "task": job.task,
                        "algorithm": spec.algorithm,
                        "policy_label": spec.label,
                        "checkpoint": (
                            str(spec.checkpoint.resolve())
                            if spec.checkpoint is not None
                            else None
                        ),
                        "train_seed": spec.train_seed,
                        "environment_steps": spec.environment_steps,
                    }
                )
                episodes.append(row)
        return episodes, handle.metadata
    finally:
        env.close()


def _initialize_cpu_evaluation_worker() -> None:
    """Keep per-process PyTorch inference from oversubscribing CPU cores."""

    try:
        import torch
    except ImportError:
        return
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch allows this setting only before inter-op work starts. A
        # launcher may already have initialized it, and one thread is merely a
        # performance optimization rather than a correctness requirement.
        pass


def evaluate_comparison(
    specs: Sequence[PolicySpec],
    *,
    task: str,
    eval_seeds: Sequence[int],
    object_jitters: Sequence[float],
    flashsac_root: str | Path,
    device: str = "cpu",
    max_episode_steps: int | None = None,
    progress: Callable[[str], None] | None = None,
    workers: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Evaluate all specs on one shared seed/jitter grid.

    The serial default retains the original execution and progress behavior.
    With ``workers > 1``, each process loads one policy at a time and evaluates
    its entire grid. Results are restored to policy/jitter/seed input order,
    regardless of the order in which worker processes finish.
    """

    validate_policy_specs(specs)
    seeds = [int(seed) for seed in eval_seeds]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("eval_seeds must be a non-empty sequence of unique integers")
    jitters = [float(value) for value in object_jitters]
    if not jitters or any(not math.isfinite(value) or value < 0 for value in jitters):
        raise ValueError("object_jitters must contain finite, non-negative values")
    if len(jitters) != len(set(jitters)):
        raise ValueError("object_jitters must not contain duplicates")
    if max_episode_steps is not None and max_episode_steps <= 0:
        raise ValueError("max_episode_steps must be positive")
    if isinstance(workers, bool):
        raise ValueError("workers must be a positive integer")
    try:
        worker_count = int(workers)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("workers must be a positive integer") from exc
    if worker_count <= 0 or worker_count != workers:
        raise ValueError("workers must be a positive integer")
    if worker_count > 1 and str(device).lower() != "cpu":
        raise ValueError("Parallel evaluation requires device='cpu'")

    jobs = [
        _PolicyEvaluationJob(
            spec=spec,
            task=task,
            seeds=tuple(seeds),
            jitters=tuple(jitters),
            flashsac_root=Path(flashsac_root).expanduser().resolve(),
            device=device,
            max_episode_steps=max_episode_steps,
        )
        for spec in specs
    ]

    episodes: list[dict[str, Any]] = []
    policy_metadata: dict[str, dict[str, Any]] = {}
    if worker_count == 1:
        for job in jobs:
            rows, metadata = _evaluate_policy_job(job, progress)
            episodes.extend(rows)
            policy_metadata[job.spec.label] = metadata
        return episodes, policy_metadata

    actual_workers = min(worker_count, len(jobs))
    if progress:
        progress(f"Evaluating {len(jobs)} policies with {actual_workers} CPU workers")
    ordered_results: list[tuple[list[dict[str, Any]], dict[str, Any]] | None] = [
        None
    ] * len(jobs)
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=actual_workers,
        mp_context=context,
        initializer=_initialize_cpu_evaluation_worker,
    ) as executor:
        future_indices = {
            executor.submit(_evaluate_policy_job, job): index
            for index, job in enumerate(jobs)
        }
        for future in as_completed(future_indices):
            index = future_indices[future]
            spec = jobs[index].spec
            try:
                result = future.result()
            except Exception as exc:
                for pending in future_indices:
                    pending.cancel()
                raise RuntimeError(
                    f"Parallel evaluation failed for policy {spec.label!r}"
                ) from exc
            ordered_results[index] = result
            if progress:
                progress(f"Completed {spec.label} ({len(result[0])} episodes)")

    for job, result in zip(jobs, ordered_results):
        if result is None:  # Defensive: every submitted future must complete.
            raise RuntimeError(f"No evaluation result for policy {job.spec.label!r}")
        rows, metadata = result
        episodes.extend(rows)
        policy_metadata[job.spec.label] = metadata
    return episodes, policy_metadata


_SUMMARY_METRICS: tuple[tuple[str, str], ...] = (
    ("success", "success_rate"),
    ("dropped", "drop_rate"),
    ("episode_return", "return"),
    ("episode_length", "episode_length"),
    ("final_object_height", "final_object_height"),
    ("max_object_height", "max_object_height"),
    ("max_height_gain", "max_height_gain"),
    ("max_contacts", "max_contacts"),
    ("mean_contacts", "contacts"),
    ("contact_step_fraction", "contact_step_fraction"),
    ("three_contact_step_fraction", "three_contact_step_fraction"),
    ("mean_residual_norm", "residual_norm"),
    ("max_residual_norm", "max_residual_norm"),
    ("mean_action_norm", "action_norm"),
    ("max_physical_closure", "physical_closure"),
    ("min_reach_distance", "min_reach_distance"),
    ("min_robot_right_margin", "min_robot_right_margin"),
    ("episode_wall_seconds", "wall_seconds"),
)


def _numeric_values(rows: Sequence[Mapping[str, Any]], key: str) -> np.ndarray:
    values: list[float] = []
    for row in rows:
        value = row.get(key)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            values.append(number)
    return np.asarray(values, dtype=np.float64)


def _add_metric_stats(
    target: dict[str, Any], rows: Sequence[Mapping[str, Any]], source: str, name: str
) -> None:
    values = _numeric_values(rows, source)
    target[f"{name}_count"] = int(values.size)
    if values.size == 0:
        target[f"mean_{name}"] = None
        target[f"std_{name}"] = None
        target[f"sem_{name}"] = None
        return
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    target[f"mean_{name}"] = mean
    target[f"std_{name}"] = std
    target[f"sem_{name}"] = float(std / math.sqrt(values.size))


def _checkpoint_mean_stats(
    rows: Sequence[Mapping[str, Any]], source: str
) -> tuple[float | None, float | None, float | None, int]:
    """Statistics across checkpoint means, preserving training-seed variation."""

    checkpoint_groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        checkpoint_groups[str(row.get("policy_label"))].append(row)
    means = np.asarray(
        [
            float(np.mean(values))
            for checkpoint_rows in checkpoint_groups.values()
            if (values := _numeric_values(checkpoint_rows, source)).size
        ],
        dtype=np.float64,
    )
    if not means.size:
        return None, None, None, 0
    std = float(np.std(means, ddof=1)) if means.size > 1 else 0.0
    return (
        float(np.mean(means)),
        std,
        float(std / math.sqrt(means.size)),
        int(means.size),
    )


def aggregate_results(episodes: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return checkpoint-level and algorithm/step-level summaries."""

    summaries: list[dict[str, Any]] = []
    grouping_modes = (
        (
            "checkpoint",
            (
                "task",
                "algorithm",
                "policy_label",
                "checkpoint",
                "train_seed",
                "environment_steps",
                "object_jitter",
            ),
        ),
        (
            "algorithm_step",
            ("task", "algorithm", "environment_steps", "object_jitter"),
        ),
    )
    for scope, keys in grouping_modes:
        groups: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
        for row in episodes:
            groups[tuple(row.get(key) for key in keys)].append(row)
        for group_key, rows in groups.items():
            summary = {key: value for key, value in zip(keys, group_key)}
            summary["scope"] = scope
            summary["episode_count"] = len(rows)
            summary["checkpoint_count"] = len({row.get("policy_label") for row in rows})
            summary["eval_seed_count"] = len({row.get("eval_seed") for row in rows})
            for source, name in _SUMMARY_METRICS:
                _add_metric_stats(summary, rows, source, name)
                if scope == "algorithm_step":
                    checkpoint_mean, checkpoint_std, checkpoint_sem, count = (
                        _checkpoint_mean_stats(rows, source)
                    )
                    summary[f"checkpoint_mean_{name}"] = checkpoint_mean
                    summary[f"between_checkpoint_std_{name}"] = checkpoint_std
                    summary[f"between_checkpoint_sem_{name}"] = checkpoint_sem
                    summary[f"{name}_checkpoint_count"] = count
            # Convenient, conventional aliases for the most-read columns.
            summary["success_rate"] = summary["mean_success_rate"]
            summary["drop_rate"] = summary["mean_drop_rate"]
            summaries.append(summary)
    summaries.sort(
        key=lambda row: (
            str(row.get("scope")),
            str(row.get("algorithm")),
            -1
            if row.get("environment_steps") is None
            else int(row["environment_steps"]),
            float(row.get("object_jitter", 0.0)),
            str(row.get("policy_label", "")),
        )
    )
    return summaries


def paired_results(
    episodes: Sequence[Mapping[str, Any]], reference_label: str
) -> list[dict[str, Any]]:
    """Compute seed-paired deltas against one reference checkpoint."""

    labels = {str(row.get("policy_label")) for row in episodes}
    if reference_label not in labels:
        raise ValueError(
            f"Reference label {reference_label!r} is absent; available labels: "
            f"{sorted(labels)}"
        )
    by_cell = {
        (
            str(row.get("policy_label")),
            float(row["object_jitter"]),
            int(row["eval_seed"]),
        ): row
        for row in episodes
    }
    results: list[dict[str, Any]] = []
    for comparison_label in sorted(labels - {reference_label}):
        comparator_rows = [
            row for row in episodes if row.get("policy_label") == comparison_label
        ]
        for jitter in sorted({float(row["object_jitter"]) for row in comparator_rows}):
            pairs: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
            for comparison in comparator_rows:
                if float(comparison["object_jitter"]) != jitter:
                    continue
                reference = by_cell.get(
                    (reference_label, jitter, int(comparison["eval_seed"]))
                )
                if reference is not None:
                    pairs.append((reference, comparison))
            if not pairs:
                continue
            first_reference = pairs[0][0]
            first_comparison = pairs[0][1]
            result: dict[str, Any] = {
                "reference_label": reference_label,
                "reference_algorithm": first_reference.get("algorithm"),
                "reference_train_seed": first_reference.get("train_seed"),
                "reference_environment_steps": first_reference.get("environment_steps"),
                "comparison_label": comparison_label,
                "comparison_algorithm": first_comparison.get("algorithm"),
                "comparison_train_seed": first_comparison.get("train_seed"),
                "comparison_environment_steps": first_comparison.get(
                    "environment_steps"
                ),
                "object_jitter": jitter,
                "pair_count": len(pairs),
            }
            for source, name in (
                ("success", "success_rate"),
                ("dropped", "drop_rate"),
                ("episode_return", "return"),
                ("max_object_height", "max_object_height"),
                ("max_height_gain", "max_height_gain"),
                ("max_contacts", "max_contacts"),
                ("mean_residual_norm", "residual_norm"),
            ):
                differences: list[float] = []
                for reference, comparison in pairs:
                    ref_value = reference.get(source)
                    cmp_value = comparison.get(source)
                    if ref_value is not None and cmp_value is not None:
                        differences.append(float(cmp_value) - float(ref_value))
                values = np.asarray(differences, dtype=np.float64)
                if values.size:
                    std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
                    sem = float(std / math.sqrt(values.size))
                    result[f"mean_{name}_delta"] = float(np.mean(values))
                    result[f"std_{name}_delta"] = std
                    result[f"sem_{name}_delta"] = sem
                    result[f"ci95_low_{name}_delta"] = float(
                        np.mean(values) - 1.96 * sem
                    )
                    result[f"ci95_high_{name}_delta"] = float(
                        np.mean(values) + 1.96 * sem
                    )
                else:
                    result[f"mean_{name}_delta"] = None
            success_deltas = [
                int(bool(comparison.get("success")))
                - int(bool(reference.get("success")))
                for reference, comparison in pairs
            ]
            result["success_wins"] = success_deltas.count(1)
            result["success_losses"] = success_deltas.count(-1)
            result["success_ties"] = success_deltas.count(0)
            position_deltas: list[float] = []
            for reference, comparison in pairs:
                for axis in ("x", "y", "z"):
                    ref_value = reference.get(f"initial_object_{axis}")
                    cmp_value = comparison.get(f"initial_object_{axis}")
                    if ref_value is not None and cmp_value is not None:
                        position_deltas.append(abs(float(cmp_value) - float(ref_value)))
            result["max_initial_position_mismatch"] = (
                max(position_deltas) if position_deltas else None
            )
            result["resets_match"] = bool(
                position_deltas and max(position_deltas) <= 1e-12
            )
            results.append(result)
    return results


def _csv_fieldnames(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    preferred = [
        "scope",
        "task",
        "algorithm",
        "policy_label",
        "reference_label",
        "comparison_label",
        "checkpoint",
        "train_seed",
        "environment_steps",
        "object_jitter",
        "eval_seed",
        "success",
        "dropped",
        "episode_return",
        "episode_length",
    ]
    all_fields = {str(key) for row in rows for key in row}
    return [field for field in preferred if field in all_fields] + sorted(
        all_fields - set(preferred)
    )


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fields = _csv_fieldnames(rows)
    with path.open("w", encoding="utf-8", newline="") as stream:
        if not fields:
            stream.write("\n")
            return
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _latest_algorithm_rows(
    episodes: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    selected: list[Mapping[str, Any]] = []
    algorithms = sorted({str(row.get("algorithm")) for row in episodes})
    for algorithm in algorithms:
        rows = [row for row in episodes if row.get("algorithm") == algorithm]
        steps = [
            int(row["environment_steps"])
            for row in rows
            if row.get("environment_steps") is not None
        ]
        if steps:
            latest = max(steps)
            rows = [row for row in rows if row.get("environment_steps") == latest]
        selected.extend(rows)
    return selected


def _plot_mean_and_sem(
    rows: Sequence[Mapping[str, Any]], metric: str
) -> tuple[float, float] | None:
    """Use between-checkpoint SEM, falling back to episode SEM for one seed."""

    checkpoint_mean, _, checkpoint_sem, checkpoint_count = _checkpoint_mean_stats(
        rows, metric
    )
    if checkpoint_mean is None:
        return None
    if checkpoint_count > 1:
        assert checkpoint_sem is not None
        return checkpoint_mean, checkpoint_sem
    values = _numeric_values(rows, metric)
    episode_sem = (
        float(np.std(values, ddof=1) / math.sqrt(values.size))
        if values.size > 1
        else 0.0
    )
    return checkpoint_mean, episode_sem


def plot_robustness(episodes: Sequence[Mapping[str, Any]], path: str | Path) -> None:
    """Plot latest-checkpoint robustness versus object-position jitter."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = _latest_algorithm_rows(episodes)
    metrics = (
        ("success", "Success rate", (0.0, 1.05)),
        ("dropped", "Drop rate", (0.0, 1.05)),
        ("episode_return", "Episode return", None),
        ("max_object_height", "Maximum object height (m)", None),
        ("max_contacts", "Maximum contact bodies", None),
        ("mean_residual_norm", "Mean residual action norm", None),
    )
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.5))
    display_names = {
        "flashsac": "FlashSAC",
        "ppo": "PPO",
        "prior": "Motion prior",
    }
    algorithms = sorted({str(row.get("algorithm")) for row in selected})
    for axis, (metric, title, ylim) in zip(axes.flat, metrics):
        for algorithm in algorithms:
            algo_rows = [row for row in selected if row.get("algorithm") == algorithm]
            xs: list[float] = []
            means: list[float] = []
            sems: list[float] = []
            for jitter in sorted({float(row["object_jitter"]) for row in algo_rows}):
                stats = _plot_mean_and_sem(
                    [row for row in algo_rows if float(row["object_jitter"]) == jitter],
                    metric,
                )
                if stats is None:
                    continue
                xs.append(1000.0 * jitter)
                mean, sem = stats
                means.append(mean)
                sems.append(sem)
            if xs:
                axis.errorbar(
                    xs,
                    means,
                    yerr=sems,
                    marker="o",
                    capsize=3,
                    linewidth=1.8,
                    label=display_names.get(algorithm, algorithm),
                )
        axis.set_title(title)
        axis.set_xlabel("Object XY jitter radius (mm)")
        axis.set_xticks(sorted(set(xs)))
        axis.set_xlim(
            min(xs) - 1.0 if xs else 0.0,
            max(xs) + 1.0 if xs else 1.0,
        )
        axis.grid(alpha=0.25)
        if ylim is not None:
            axis.set_ylim(*ylim)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.955),
            ncol=max(1, len(labels)),
        )
    fig.suptitle("ORCA Hand matched robustness evaluation (latest checkpoint)", y=0.995)
    fig.subplots_adjust(top=0.86, bottom=0.09, hspace=0.38, wspace=0.26)
    fig.savefig(Path(path), dpi=180)
    plt.close(fig)


def plot_convergence(episodes: Sequence[Mapping[str, Any]], path: str | Path) -> bool:
    """Plot matched checkpoint curves; return False when steps are unavailable."""

    rows = [
        row
        for row in episodes
        if row.get("environment_steps") is not None
        and row.get("algorithm") in {"ppo", "flashsac"}
    ]
    step_sets = {
        algorithm: {
            int(row["environment_steps"])
            for row in rows
            if row.get("algorithm") == algorithm
        }
        for algorithm in ("ppo", "flashsac")
    }
    # A two-point curve for only one algorithm (or a learned checkpoint plus
    # the step-zero motion prior) cannot answer a convergence comparison. Only
    # plot when both algorithms share at least two environment-step budgets.
    if len(step_sets["ppo"] & step_sets["flashsac"]) < 2:
        return False

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    styles = ("-", "--", ":", "-.")
    display_names = {"flashsac": "FlashSAC", "ppo": "PPO"}
    algorithms = sorted({str(row.get("algorithm")) for row in rows})
    jitters = sorted({float(row["object_jitter"]) for row in rows})
    for algorithm in algorithms:
        for jitter_index, jitter in enumerate(jitters):
            curve_rows = [
                row
                for row in rows
                if row.get("algorithm") == algorithm
                and float(row["object_jitter"]) == jitter
            ]
            if not curve_rows:
                continue
            steps = sorted({int(row["environment_steps"]) for row in curve_rows})
            label = f"{display_names.get(algorithm, algorithm)}, jitter={1000.0 * jitter:g} mm"
            for axis, metric in zip(axes, ("success", "episode_return")):
                means: list[float] = []
                sems: list[float] = []
                valid_steps: list[int] = []
                for step in steps:
                    stats = _plot_mean_and_sem(
                        [
                            row
                            for row in curve_rows
                            if int(row["environment_steps"]) == step
                        ],
                        metric,
                    )
                    if stats is None:
                        continue
                    valid_steps.append(step)
                    mean, sem = stats
                    means.append(mean)
                    sems.append(sem)
                if valid_steps:
                    axis.errorbar(
                        valid_steps,
                        means,
                        yerr=sems,
                        marker="o",
                        capsize=3,
                        linestyle=styles[jitter_index % len(styles)],
                        label=label,
                    )
    axes[0].set_ylabel("Success rate")
    axes[0].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("Episode return")
    for axis in axes:
        axis.set_xlabel("Environment transitions")
        axis.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.94),
            ncol=2,
        )
    fig.suptitle("ORCA Hand checkpoint convergence", y=0.995)
    fig.subplots_adjust(top=0.80, bottom=0.14, wspace=0.26)
    fig.savefig(Path(path), dpi=180)
    plt.close(fig)
    return True


def runtime_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": sys.version.split()[0]}
    for module_name in ("numpy", "mujoco", "gymnasium", "torch", "stable_baselines3"):
        try:
            module = __import__(module_name)
        except ImportError:
            versions[module_name] = None
        else:
            versions[module_name] = str(getattr(module, "__version__", "unknown"))
    return versions


def write_comparison_outputs(
    output_dir: str | Path,
    *,
    task: str,
    specs: Sequence[PolicySpec],
    eval_seeds: Sequence[int],
    object_jitters: Sequence[float],
    episodes: Sequence[Mapping[str, Any]],
    policy_metadata: Mapping[str, Mapping[str, Any]],
    reference_label: str,
    make_plots: bool = True,
    overwrite: bool = False,
) -> dict[str, str]:
    """Write detailed, aggregate, paired, and visual comparison artifacts."""

    destination = Path(output_dir).expanduser().resolve()
    artifact_names = (
        "results.json",
        "episodes.csv",
        "summary.csv",
        "paired.csv",
        "robustness.png",
        "convergence.png",
    )
    existing = [
        destination / name for name in artifact_names if (destination / name).exists()
    ]
    if existing and not overwrite:
        raise FileExistsError(
            "Comparison outputs already exist; choose another directory or pass "
            f"overwrite=True: {existing[0]}"
        )
    destination.mkdir(parents=True, exist_ok=True)

    episode_rows = [dict(row) for row in episodes]
    summaries = aggregate_results(episode_rows)
    paired = paired_results(episode_rows, reference_label)
    episodes_path = destination / "episodes.csv"
    summary_path = destination / "summary.csv"
    paired_path = destination / "paired.csv"
    results_path = destination / "results.json"
    write_csv(episodes_path, episode_rows)
    write_csv(summary_path, summaries)
    write_csv(paired_path, paired)

    payload = {
        "format_version": RESULT_FORMAT_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": task,
        "eval_seeds": [int(seed) for seed in eval_seeds],
        "object_jitters": [float(value) for value in object_jitters],
        "reference_label": reference_label,
        "policies": [spec.to_json() for spec in specs],
        "policy_load_metadata": {
            str(label): dict(metadata) for label, metadata in policy_metadata.items()
        },
        "versions": runtime_versions(),
        "episodes": episode_rows,
        "summary": summaries,
        "paired": paired,
    }
    results_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    outputs = {
        "results_json": str(results_path),
        "episodes_csv": str(episodes_path),
        "summary_csv": str(summary_path),
        "paired_csv": str(paired_path),
    }
    if make_plots:
        robustness_path = destination / "robustness.png"
        plot_robustness(episode_rows, robustness_path)
        outputs["robustness_plot"] = str(robustness_path)
        convergence_path = destination / "convergence.png"
        if plot_convergence(episode_rows, convergence_path):
            outputs["convergence_plot"] = str(convergence_path)
        elif convergence_path.exists():
            convergence_path.unlink()
    return outputs
