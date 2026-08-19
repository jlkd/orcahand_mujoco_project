#!/usr/bin/env python3
"""Validate an ORCA task and take a short random rollout."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import imageio.v3 as iio
from stable_baselines3.common.env_checker import check_env

from orca_hand_rl.envs import TASK_NAMES, make_env


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASK_NAMES, default="pose")
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--snapshot", type=Path)
    output.add_argument("--human", action="store_true")
    args = parser.parse_args()

    render_mode = "rgb_array" if args.snapshot else "human" if args.human else None
    env = make_env(args.task, render_mode=render_mode, seed=args.seed)
    try:
        check_env(env, warn=True)
        obs, info = env.reset(seed=args.seed)
        rewards = []
        for _ in range(args.steps):
            obs, reward, terminated, truncated, info = env.step(
                env.action_space.sample()
            )
            rewards.append(float(reward))
            if args.human:
                time.sleep(1.0 / 30.0)
            if terminated or truncated:
                obs, info = env.reset()

        if args.snapshot:
            args.snapshot.parent.mkdir(parents=True, exist_ok=True)
            frame = env.render()
            iio.imwrite(args.snapshot, frame)

        print(
            json.dumps(
                {
                    "task": args.task,
                    "observation_shape": list(env.observation_space.shape),
                    "action_shape": list(env.action_space.shape),
                    "action_low": float(env.action_space.low.min()),
                    "action_high": float(env.action_space.high.max()),
                    "steps": args.steps,
                    "mean_reward": sum(rewards) / len(rewards),
                    "last_info": {
                        key: value
                        for key, value in info.items()
                        if isinstance(value, (bool, int, float))
                    },
                    "snapshot": str(args.snapshot) if args.snapshot else None,
                },
                indent=2,
            )
        )
    finally:
        env.close()


if __name__ == "__main__":
    main()
