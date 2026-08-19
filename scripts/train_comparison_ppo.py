#!/usr/bin/env python3
"""Train the matched PPO baseline for the ORCA Hand FlashSAC comparison.

This entry point intentionally fixes the task definition used by the comparison:
the right-side residual physical grasp, 15 mm uniform XY object jitter, eight
seeded environments, and a 760-step episode horizon.  Its deterministic policy mean is
initialized to the exact zero residual, so checkpoint zero is the motion prior.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gymnasium
import mujoco
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

from orca_hand_rl.right_side_grasp_env import (
    ArmOrcaRightSideResidualPhysicalGraspEnv,
)


TASK = "physical_grasp_right_residual"
OBJECT_JITTER = 0.015
MAX_EPISODE_STEPS = 760
FRAME_SKIP = 5
NUM_ENVS = 8
INITIAL_ACTION_STD = 0.08
INITIAL_LOG_STD = float(np.log(INITIAL_ACTION_STD))


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _checkpoint_steps(
    total_timesteps: int,
    checkpoint_every: int,
    rollout_steps: int,
    num_envs: int,
) -> list[int]:
    """Return update-aligned checkpoint budgets, including zero and the end."""

    if total_timesteps <= 0:
        raise ValueError("timesteps must be positive")
    if checkpoint_every <= 0:
        raise ValueError("checkpoint-every must be positive")
    if rollout_steps <= 1:
        raise ValueError("rollout-steps must be greater than one")
    if num_envs <= 0:
        raise ValueError("num-envs must be positive")

    milestones = [0, *range(checkpoint_every, total_timesteps, checkpoint_every)]
    milestones.append(total_timesteps)
    deltas = np.diff(milestones)
    rollout_transitions = rollout_steps * num_envs
    misaligned = [
        (start, stop)
        for start, stop, delta in zip(milestones, milestones[1:], deltas)
        if int(delta) % rollout_transitions != 0
    ]
    if misaligned:
        intervals = ", ".join(f"{start}->{stop}" for start, stop in misaligned)
        raise ValueError(
            "Every checkpoint interval must contain a whole number of PPO "
            f"rollouts ({rollout_steps} steps x {num_envs} envs = "
            f"{rollout_transitions} transitions); misaligned intervals: {intervals}"
        )
    return milestones


def _make_training_env(seed: int, run_dir: Path, num_envs: int) -> VecEnv:
    def make_env() -> ArmOrcaRightSideResidualPhysicalGraspEnv:
        return ArmOrcaRightSideResidualPhysicalGraspEnv(
            max_episode_steps=MAX_EPISODE_STEPS,
            frame_skip=FRAME_SKIP,
            object_jitter=OBJECT_JITTER,
        )

    # ``make_vec_env`` uses ``seed + rank`` for both environment resets and
    # action-space seeding. DummyVecEnv keeps this deterministic without any
    # process-scheduling dependence while still collecting eight transitions
    # at each vector step.
    return make_vec_env(
        make_env,
        n_envs=num_envs,
        seed=seed,
        monitor_dir=str(run_dir),
        monitor_kwargs={"info_keywords": ("is_success",)},
        vec_env_cls=DummyVecEnv,
    )


def _build_model(
    env: VecEnv,
    *,
    seed: int,
    run_dir: Path,
    rollout_steps: int,
    verbose: int,
) -> PPO:
    """Build PPO with the arm-task settings from ``scripts/train.py``."""

    return PPO(
        policy="MlpPolicy",
        env=env,
        seed=seed,
        verbose=verbose,
        device="cpu",
        tensorboard_log=str(run_dir / "tensorboard"),
        policy_kwargs={"net_arch": [128, 128], "log_std_init": INITIAL_LOG_STD},
        n_steps=rollout_steps,
        batch_size=64,
        n_epochs=2,
        learning_rate=1e-5,
        gamma=0.98,
        gae_lambda=0.95,
        ent_coef=0.0,
        clip_range=0.1,
        target_kl=0.01,
    )


def initialize_exact_zero_residual(model: PPO) -> None:
    """Make the deterministic mean exactly equal to the zero residual."""

    action_net = model.policy.action_net
    with torch.no_grad():
        action_net.weight.zero_()
        action_net.bias.zero_()
    if torch.count_nonzero(action_net.weight).item() != 0:
        raise RuntimeError("PPO action-head weights did not initialize to zero")
    if torch.count_nonzero(action_net.bias).item() != 0:
        raise RuntimeError("PPO action-head bias did not initialize to zero")


def _model_settings(model: PPO) -> dict[str, Any]:
    return {
        "policy": "MlpPolicy",
        "net_arch": [128, 128],
        "log_std_init": INITIAL_LOG_STD,
        "initial_action_std": INITIAL_ACTION_STD,
        "n_steps": int(model.n_steps),
        "batch_size": int(model.batch_size),
        "n_epochs": int(model.n_epochs),
        "learning_rate": 1e-5,
        "gamma": float(model.gamma),
        "gae_lambda": float(model.gae_lambda),
        "ent_coef": float(model.ent_coef),
        "clip_range": 0.1,
        "target_kl": float(model.target_kl),
        "num_envs": int(model.n_envs),
        "device": str(model.device),
    }


def _checkpoint_metadata(
    *,
    checkpoint_path: Path,
    seed: int,
    environment_steps: int,
    training_seconds: float,
    wall_seconds: float,
    num_updates: int,
) -> dict[str, Any]:
    return {
        "task": TASK,
        "algorithm": "ppo",
        "seed": seed,
        "train_seed": seed,
        "trained_timesteps": environment_steps,
        "environment_steps": environment_steps,
        "checkpoint": str(checkpoint_path.resolve()),
        "training_seconds": training_seconds,
        "wall_seconds": wall_seconds,
        "num_updates": num_updates,
        "environment": {
            "object_jitter": OBJECT_JITTER,
            "object_jitter_distribution": "uniform independently in XY",
            "max_episode_steps": MAX_EPISODE_STEPS,
            "frame_skip": FRAME_SKIP,
            "observation_shape": [43],
            "action_shape": [8],
        },
        "initialization": {
            "deterministic_mean": "exact zero residual",
            "action_head_weight_nonzeros_at_step_zero": 0,
            "action_head_bias_nonzeros_at_step_zero": 0,
        },
        "created_at_utc": _utc_now(),
    }


def _save_checkpoint(
    model: PPO,
    run_dir: Path,
    *,
    seed: int,
    environment_steps: int,
    training_seconds: float,
    wall_seconds: float,
) -> dict[str, Any]:
    checkpoint_dir = run_dir / "checkpoints" / f"step_{environment_steps:09d}"
    checkpoint_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_stem = checkpoint_dir / "model"
    model.save(checkpoint_stem)
    checkpoint_path = checkpoint_stem.with_suffix(".zip")
    metadata = _checkpoint_metadata(
        checkpoint_path=checkpoint_path,
        seed=seed,
        environment_steps=environment_steps,
        training_seconds=training_seconds,
        wall_seconds=wall_seconds,
        num_updates=int(model._n_updates),
    )
    _write_json(checkpoint_dir / "metadata.json", metadata)
    return metadata


def _root_metadata(
    *,
    args: argparse.Namespace,
    model: PPO,
    milestones: list[int],
    checkpoints: list[dict[str, Any]],
    status: str,
    started_at_utc: str,
    script_wall_seconds: float,
    training_seconds: float,
    error: str | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": status,
        "task": TASK,
        "algorithm": "ppo",
        "seed": args.seed,
        "train_seed": args.seed,
        "requested_timesteps": args.timesteps,
        "trained_timesteps": int(model.num_timesteps),
        "environment_steps": int(model.num_timesteps),
        "checkpoint_every": args.checkpoint_every,
        "checkpoint_steps": milestones,
        "rollout_steps": args.rollout_steps,
        "training_seconds": training_seconds,
        "script_wall_seconds": script_wall_seconds,
        "started_at_utc": started_at_utc,
        "updated_at_utc": _utc_now(),
        "environment": {
            "object_jitter": OBJECT_JITTER,
            "object_jitter_distribution": "uniform independently in XY",
            "max_episode_steps": MAX_EPISODE_STEPS,
            "frame_skip": FRAME_SKIP,
            "observation_shape": [43],
            "action_shape": [8],
        },
        "seed_semantics": {
            "global_and_algorithm_seed": args.seed,
            "training_env_seed": args.seed,
            "num_training_envs": args.num_envs,
            "per_env_training_seeds": [
                args.seed + rank for rank in range(args.num_envs)
            ],
            "evaluation_seeds": "not consumed here; supplied to the matched evaluator",
        },
        "initialization": {
            "deterministic_mean": "exact zero residual",
            "stochastic_log_std": INITIAL_LOG_STD,
            "stochastic_action_std": INITIAL_ACTION_STD,
            "initial_checkpoint_environment_steps": 0,
        },
        "hyperparameters": _model_settings(model),
        "checkpoints": checkpoints,
        "versions": {
            "python_torch": torch.__version__,
            "stable_baselines3": stable_baselines3.__version__,
            "gymnasium": gymnasium.__version__,
            "mujoco": mujoco.__version__,
            "numpy": np.__version__,
        },
    }
    if error is not None:
        result["error"] = error
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train update-aligned PPO checkpoints for the matched OrcaHand "
            "physical_grasp_right_residual comparison."
        )
    )
    parser.add_argument("--timesteps", type=int, default=102_400)
    parser.add_argument("--checkpoint-every", type=int, default=10_240)
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=128,
        help="PPO rollout length; checkpoint intervals must be divisible by it.",
    )
    parser.add_argument("--num-envs", type=int, default=NUM_ENVS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--verbose", type=int, choices=(0, 1, 2), default=1)
    return parser


def main() -> None:
    parser = _parser()
    args = parser.parse_args()
    if args.torch_threads <= 0:
        parser.error("--torch-threads must be positive")
    try:
        milestones = _checkpoint_steps(
            args.timesteps,
            args.checkpoint_every,
            args.rollout_steps,
            args.num_envs,
        )
    except ValueError as exc:
        parser.error(str(exc))

    default_name = (
        f"comparison_ppo_seed_{args.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    )
    run_dir = (args.run_dir or Path("runs") / default_name).resolve()
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"run directory already exists: {run_dir}")

    torch.set_num_threads(args.torch_threads)
    started_at_utc = _utc_now()
    script_start = time.perf_counter()
    training_seconds = 0.0
    checkpoints: list[dict[str, Any]] = []
    train_env = _make_training_env(args.seed, run_dir, args.num_envs)
    model = _build_model(
        train_env,
        seed=args.seed,
        run_dir=run_dir,
        rollout_steps=args.rollout_steps,
        verbose=args.verbose,
    )
    initialize_exact_zero_residual(model)

    try:
        checkpoints.append(
            _save_checkpoint(
                model,
                run_dir,
                seed=args.seed,
                environment_steps=0,
                training_seconds=0.0,
                wall_seconds=time.perf_counter() - script_start,
            )
        )
        _write_json(
            run_dir / "metadata.json",
            _root_metadata(
                args=args,
                model=model,
                milestones=milestones,
                checkpoints=checkpoints,
                status="running",
                started_at_utc=started_at_utc,
                script_wall_seconds=time.perf_counter() - script_start,
                training_seconds=training_seconds,
            ),
        )

        for start_step, stop_step in zip(milestones, milestones[1:]):
            delta = stop_step - start_step
            phase_start = time.perf_counter()
            model.learn(
                total_timesteps=delta,
                reset_num_timesteps=False,
                log_interval=1,
                tb_log_name=f"PPO_seed_{args.seed}",
            )
            training_seconds += time.perf_counter() - phase_start
            if model.num_timesteps != stop_step:
                raise RuntimeError(
                    "PPO did not stop at the requested transition budget: "
                    f"expected {stop_step}, got {model.num_timesteps}"
                )
            checkpoint = _save_checkpoint(
                model,
                run_dir,
                seed=args.seed,
                environment_steps=stop_step,
                training_seconds=training_seconds,
                wall_seconds=time.perf_counter() - script_start,
            )
            checkpoints.append(checkpoint)
            _write_json(
                run_dir / "metadata.json",
                _root_metadata(
                    args=args,
                    model=model,
                    milestones=milestones,
                    checkpoints=checkpoints,
                    status="running",
                    started_at_utc=started_at_utc,
                    script_wall_seconds=time.perf_counter() - script_start,
                    training_seconds=training_seconds,
                ),
            )
            print(
                json.dumps(
                    {
                        "checkpoint": checkpoint["checkpoint"],
                        "environment_steps": stop_step,
                        "training_seconds": training_seconds,
                    }
                ),
                flush=True,
            )

        final_stem = run_dir / "final_model"
        model.save(final_stem)
        metadata = _root_metadata(
            args=args,
            model=model,
            milestones=milestones,
            checkpoints=checkpoints,
            status="complete",
            started_at_utc=started_at_utc,
            script_wall_seconds=time.perf_counter() - script_start,
            training_seconds=training_seconds,
        )
        metadata["model"] = str(final_stem.with_suffix(".zip").resolve())
        _write_json(run_dir / "metadata.json", metadata)
        print(json.dumps(metadata, indent=2), flush=True)
    except BaseException as exc:
        _write_json(
            run_dir / "metadata.json",
            _root_metadata(
                args=args,
                model=model,
                milestones=milestones,
                checkpoints=checkpoints,
                status="failed",
                started_at_utc=started_at_utc,
                script_wall_seconds=time.perf_counter() - script_start,
                training_seconds=training_seconds,
                error=f"{type(exc).__name__}: {exc}",
            ),
        )
        raise
    finally:
        train_env.close()


if __name__ == "__main__":
    main()
