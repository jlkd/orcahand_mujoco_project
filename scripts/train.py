#!/usr/bin/env python3
"""Train PPO or SAC on an ORCA Hand task."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.monitor import Monitor

from orca_hand_rl.envs import TASK_NAMES, make_env
from orca_hand_rl.rollout import evaluate


def model_policy(model: PPO | SAC):
    def policy(obs: np.ndarray) -> np.ndarray:
        action, _ = model.predict(obs, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    return policy


def build_model(algo: str, env: gym.Env, seed: int, run_dir: Path) -> PPO | SAC:
    arm_grasp = env.unwrapped.__class__.__name__ in {
        "ArmOrcaTableGraspEnv",
        "ArmOrcaPhysicalGraspEnv",
        "ArmOrcaResidualPhysicalGraspEnv",
        "ArmOrcaRightSidePhysicalGraspEnv",
        "ArmOrcaRightSideResidualPhysicalGraspEnv",
        "OpenArmOrcaPhysicalGraspEnv",
        "OpenArmOrcaResidualPhysicalGraspEnv",
    }
    common: dict[str, Any] = {
        "policy": "MlpPolicy",
        "env": env,
        "seed": seed,
        "verbose": 1,
        "device": "cpu",
        "tensorboard_log": str(run_dir / "tensorboard"),
        "policy_kwargs": {"net_arch": [128, 128]},
    }
    if algo == "ppo":
        # The 17-D action space makes PPO's default unit Gaussian excessively
        # noisy. A smaller initial standard deviation preserves exploration
        # while letting the policy observe useful pose transitions.
        common["policy_kwargs"] = {
            "net_arch": [128, 128],
            "log_std_init": -2.5 if arm_grasp else -1.0,
        }
        return PPO(
            **common,
            n_steps=256 if arm_grasp else 512,
            batch_size=64,
            n_epochs=2 if arm_grasp else 5,
            learning_rate=1e-5 if arm_grasp else 3e-4,
            gamma=0.98,
            gae_lambda=0.95,
            ent_coef=0.0,
            clip_range=0.1 if arm_grasp else 0.2,
            target_kl=0.01 if arm_grasp else 0.03,
        )
    if algo == "sac":
        return SAC(
            **common,
            learning_rate=3e-4,
            buffer_size=200_000,
            learning_starts=1_000,
            batch_size=256,
            gamma=0.98,
            train_freq=1,
            gradient_steps=1,
        )
    raise ValueError(f"Unsupported algorithm: {algo}")


def bootstrap_cylinder_actor(model: PPO, env: gym.Env) -> None:
    """Initialize PPO's deterministic mean with the validated grasp command."""

    base_env = env.unwrapped
    target = np.asarray(base_env.grasp_target_action, dtype=np.float32)
    action_net = model.policy.action_net
    with torch.no_grad():
        action_net.weight.zero_()
        action_net.bias.copy_(
            torch.as_tensor(target, dtype=action_net.bias.dtype, device=action_net.bias.device)
        )


def bootstrap_arm_actor(
    model: PPO,
    env: gym.Env,
    *,
    seed: int,
    episodes: int = 12,
    gradient_steps: int = 600,
) -> dict[str, float | int]:
    """Imitate the validated reach-close-lift curriculum before PPO updates."""

    base_env = env.unwrapped
    if not hasattr(base_env, "expert_action"):
        raise TypeError("Arm bootstrap requires an environment with expert_action()")

    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        terminated = truncated = False
        while not (terminated or truncated):
            action = np.asarray(base_env.expert_action(), dtype=np.float32)
            observations.append(np.asarray(obs, dtype=np.float32).copy())
            actions.append(action.copy())
            obs, _, terminated, truncated, _ = env.step(action)

    obs_tensor = torch.as_tensor(np.asarray(observations), dtype=torch.float32)
    action_tensor = torch.as_tensor(np.asarray(actions), dtype=torch.float32)
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(seed)
    final_loss = float("nan")
    model.policy.set_training_mode(True)
    for _ in range(gradient_steps):
        indices = torch.randint(
            len(observations),
            (min(128, len(observations)),),
            generator=generator,
        )
        distribution = model.policy.get_distribution(obs_tensor[indices])
        mean_action = distribution.distribution.mean
        loss = torch.nn.functional.mse_loss(mean_action, action_tensor[indices])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.policy.parameters(), max_norm=1.0)
        optimizer.step()
        final_loss = float(loss.detach())
    model.policy.set_training_mode(False)
    return {
        "demonstration_steps": len(observations),
        "gradient_steps": gradient_steps,
        "final_mse": final_loss,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASK_NAMES, default="pose")
    parser.add_argument("--algo", choices=("ppo", "sac"), default="ppo")
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument(
        "--bootstrap-cylinder",
        action="store_true",
        help="Warm-start cylinder PPO with the validated grasp command before RL fine-tuning.",
    )
    parser.add_argument(
        "--bootstrap-arm",
        action="store_true",
        help="Warm-start arm-grasp PPO from validated reach/close/lift demonstrations.",
    )
    args = parser.parse_args()

    if args.timesteps <= 0 or args.eval_episodes <= 0:
        parser.error("timesteps and eval-episodes must be positive")
    if args.bootstrap_cylinder and (args.task != "cylinder" or args.algo != "ppo"):
        parser.error("--bootstrap-cylinder currently requires --task cylinder --algo ppo")
    if args.bootstrap_arm and (
        args.task
        not in {
            "arm_grasp",
            "physical_grasp",
            "physical_grasp_residual",
            "physical_grasp_right",
            "physical_grasp_right_residual",
            "openarm_physical_grasp",
            "openarm_physical_grasp_residual",
        }
        or args.algo != "ppo"
    ):
        parser.error(
            "--bootstrap-arm requires an arm grasp task with --algo ppo"
        )
    if args.bootstrap_cylinder and args.bootstrap_arm:
        parser.error("choose only one bootstrap mode")

    default_name = f"{args.task}_{args.algo}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = (args.run_dir or Path("runs") / default_name).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    train_env = Monitor(
        make_env(args.task, seed=args.seed),
        filename=str(run_dir / "monitor.csv"),
        info_keywords=("is_success",),
    )
    eval_env = make_env(args.task, seed=args.seed + 10_000)
    try:
        model = build_model(args.algo, train_env, args.seed, run_dir)
        before = evaluate(
            eval_env,
            model_policy(model),
            episodes=args.eval_episodes,
            seed=args.seed + 10_000,
        )
        print("Before training:", json.dumps(before, sort_keys=True))

        after_bootstrap = None
        bootstrap_details = None
        if args.bootstrap_cylinder:
            bootstrap_cylinder_actor(model, train_env)
        elif args.bootstrap_arm:
            bootstrap_details = bootstrap_arm_actor(
                model,
                train_env,
                seed=args.seed,
            )
        if args.bootstrap_cylinder or args.bootstrap_arm:
            after_bootstrap = evaluate(
                eval_env,
                model_policy(model),
                episodes=args.eval_episodes,
                seed=args.seed + 10_000,
            )
            print("After grasp bootstrap:", json.dumps(after_bootstrap, sort_keys=True))
            model.save(run_dir / "bootstrap_model")

        model.learn(total_timesteps=args.timesteps, log_interval=1)
        model_path = run_dir / "final_model"
        model.save(model_path)

        after = evaluate(
            eval_env,
            model_policy(model),
            episodes=args.eval_episodes,
            seed=args.seed + 10_000,
        )
        print("After training:", json.dumps(after, sort_keys=True))

        metadata = {
            "task": args.task,
            "algorithm": args.algo,
            "requested_timesteps": args.timesteps,
            "trained_timesteps": model.num_timesteps,
            "seed": args.seed,
            "bootstrap_cylinder": args.bootstrap_cylinder,
            "bootstrap_arm": args.bootstrap_arm,
            "bootstrap_details": bootstrap_details,
            "model": str(model_path.with_suffix(".zip")),
            "before_training": before,
            "after_bootstrap": after_bootstrap,
            "after_training": after,
            "versions": {
                "mujoco": mujoco.__version__,
                "numpy": np.__version__,
                "stable_baselines3": stable_baselines3.__version__,
                "torch": torch.__version__,
            },
        }
        (run_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(metadata, indent=2))
    finally:
        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
