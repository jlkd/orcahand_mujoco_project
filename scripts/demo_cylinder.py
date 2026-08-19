#!/usr/bin/env python3
"""Run the deterministic grasp-pose controller for the cylinder task."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from orca_hand_rl import OrcaHandCylinderGraspEnv
from orca_hand_rl.rollout import evaluate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--video", type=Path)
    output.add_argument("--human", action="store_true")
    args = parser.parse_args()

    render_mode = "rgb_array" if args.video else "human" if args.human else None
    env = OrcaHandCylinderGraspEnv(render_mode=render_mode)
    writer = None
    if args.video:
        args.video.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(args.video, fps=30)

    def scripted_policy(_: np.ndarray) -> np.ndarray:
        if args.human:
            time.sleep(1.0 / 30.0)
        return env.grasp_target_action

    try:
        metrics = evaluate(
            env,
            scripted_policy,
            episodes=args.episodes,
            seed=args.seed,
            frame_callback=writer.append_data if writer else None,
        )
        metrics["controller"] = "scripted_grasp_target"
        metrics["video"] = str(args.video.resolve()) if args.video else None
        print(json.dumps(metrics, indent=2))
    finally:
        if writer is not None:
            writer.close()
        env.close()


if __name__ == "__main__":
    main()
