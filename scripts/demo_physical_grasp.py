#!/usr/bin/env python3
"""Show or record the unassisted arm-mounted ORCA cylinder grasp."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from orca_hand_rl import ArmOrcaPhysicalGraspEnv
from orca_hand_rl.viewer_process import (
    ViewerClosed,
    run_isolated_viewer,
    viewer_is_closed,
    write_result,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--video", type=Path)
    output.add_argument("--human", action="store_true")
    parser.add_argument("--_viewer-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_result-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.human and not args._viewer_child:
        print(json.dumps(run_isolated_viewer(), indent=2))
        return

    render_mode = "rgb_array" if args.video else "human" if args.human else None
    env = ArmOrcaPhysicalGraspEnv(render_mode=render_mode)
    writer = None
    if args.video:
        args.video.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(args.video, fps=30)

    returns: list[float] = []
    lengths: list[int] = []
    successes: list[bool] = []
    final_infos: list[dict] = []
    result: dict
    try:
        try:
            for episode in range(args.episodes):
                _, info = env.reset(seed=args.seed + episode)
                episode_return = 0.0
                terminated = truncated = False
                steps = 0
                while not (terminated or truncated):
                    if args.human and viewer_is_closed(env):
                        raise ViewerClosed("MuJoCo viewer was closed")
                    _, reward, terminated, truncated, info = env.step(
                        env.expert_action()
                    )
                    episode_return += float(reward)
                    steps += 1
                    if writer is not None:
                        frame = env.render()
                        if frame is not None:
                            writer.append_data(frame)
                    if args.human:
                        time.sleep(1.0 / 30.0)
                returns.append(episode_return)
                lengths.append(steps)
                successes.append(bool(info["is_success"]))
                final_infos.append(info)

            result = {
                "episodes": args.episodes,
                "mean_return": float(np.mean(returns)),
                "mean_length": float(np.mean(lengths)),
                "success_rate": float(np.mean(successes)),
                "task": "physical_grasp",
                "controller": "collision_free_scripted_grasp",
                "grasp_assist": False,
                "weld_active": False,
                "final_object_height": float(
                    np.mean([info["object_height"] for info in final_infos])
                ),
                "final_contact_count": float(
                    np.mean([info["contact_count"] for info in final_infos])
                ),
                "final_physical_closure": float(
                    np.mean([info["physical_closure"] for info in final_infos])
                ),
                "video": str(args.video.resolve()) if args.video else None,
            }
        except ViewerClosed:
            result = {
                "cancelled": True,
                "reason": "viewer_closed",
                "task": "physical_grasp",
            }
        write_result(args._result_file, result)
    finally:
        if writer is not None:
            writer.close()
        env.close()


if __name__ == "__main__":
    main()
