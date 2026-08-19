#!/usr/bin/env python3
"""Evaluate a saved ORCA policy, optionally recording MP4/GIF or showing a GUI."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from stable_baselines3 import PPO, SAC

from orca_hand_rl.envs import TASK_NAMES, make_env
from orca_hand_rl.rollout import evaluate
from orca_hand_rl.viewer_process import (
    ViewerClosed,
    run_isolated_viewer,
    viewer_is_closed,
    write_result,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--task", choices=TASK_NAMES)
    parser.add_argument("--algo", choices=("ppo", "sac"))
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--human", action="store_true")
    parser.add_argument("--_viewer-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_result-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.human and not args._viewer_child:
        print(json.dumps(run_isolated_viewer(), indent=2))
        return

    model_path = args.model.resolve()
    run_dir = model_path.parent
    metadata_path = run_dir / "metadata.json"
    metadata = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    task = args.task or metadata.get("task")
    algo = args.algo or metadata.get("algorithm")
    if task not in TASK_NAMES or algo not in {"ppo", "sac"}:
        parser.error("task/algo must be supplied or available in metadata.json")
    if args.video and args.human:
        parser.error("choose either --video or --human")

    render_mode = "rgb_array" if args.video else "human" if args.human else None
    env = make_env(task, render_mode=render_mode, seed=args.seed)
    model_cls = PPO if algo == "ppo" else SAC
    model = model_cls.load(model_path, env=None, device="cpu")

    writer = None
    if args.video:
        args.video.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(args.video, fps=30)

    def policy(obs: np.ndarray) -> np.ndarray:
        if args.human and viewer_is_closed(env):
            raise ViewerClosed("MuJoCo viewer was closed")
        action, _ = model.predict(obs, deterministic=True)
        if args.human:
            time.sleep(1.0 / 30.0)
        return np.asarray(action, dtype=np.float32)

    try:
        try:
            metrics = evaluate(
                env,
                policy,
                episodes=args.episodes,
                seed=args.seed,
                frame_callback=writer.append_data if writer else None,
            )
        except ViewerClosed:
            metrics = {
                "cancelled": True,
                "reason": "viewer_closed",
                "requested_episodes": args.episodes,
            }
        metrics.update(
            {
                "task": task,
                "algorithm": algo,
                "model": str(model_path),
                "video": str(args.video.resolve()) if args.video else None,
            }
        )
        write_result(args._result_file, metrics)
    finally:
        if writer is not None:
            writer.close()
        env.close()


if __name__ == "__main__":
    main()
