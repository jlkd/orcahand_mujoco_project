#!/usr/bin/env python3
"""Show or record the unassisted ORCA right-side cylinder grasp."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from orca_hand_rl import ArmOrcaRightSidePhysicalGraspEnv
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
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=3,
        help="Record every Nth simulator frame (default: 3 at 10 fps).",
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--video", type=Path)
    output.add_argument("--human", action="store_true")
    parser.add_argument("--_viewer-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_result-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.episodes <= 0:
        parser.error("--episodes must be positive")
    if args.frame_stride <= 0:
        parser.error("--frame-stride must be positive")
    if args.human and not args._viewer_child:
        print(json.dumps(run_isolated_viewer(), indent=2))
        return

    render_mode = "rgb_array" if args.video else "human" if args.human else None
    env = ArmOrcaRightSidePhysicalGraspEnv(render_mode=render_mode)
    writer = None
    if args.video:
        args.video.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(
            args.video, fps=max(1, env.metadata["render_fps"] // args.frame_stride)
        )

    returns: list[float] = []
    lengths: list[int] = []
    final_infos: list[dict] = []
    result: dict
    try:
        try:
            for episode in range(args.episodes):
                _, info = env.reset(seed=args.seed + episode)
                terminated = truncated = False
                episode_return = 0.0
                steps = 0
                while not (terminated or truncated):
                    if args.human and viewer_is_closed(env):
                        raise ViewerClosed("MuJoCo viewer was closed")
                    _, reward, terminated, truncated, info = env.step(
                        env.expert_action()
                    )
                    episode_return += float(reward)
                    steps += 1
                    if writer is not None and steps % args.frame_stride == 0:
                        frame = env.render()
                        if frame is not None:
                            writer.append_data(frame)
                    if args.human:
                        time.sleep(1.0 / 30.0)
                returns.append(episode_return)
                lengths.append(steps)
                final_infos.append(info)

            result = {
                "episodes": args.episodes,
                "mean_return": float(np.mean(returns)),
                "mean_length": float(np.mean(lengths)),
                "success_rate": float(
                    np.mean([bool(info["is_success"]) for info in final_infos])
                ),
                "task": "physical_grasp_right",
                "controller": "right_side_contact_only_motion_prior",
                "grasp_side": "robot_right",
                "pose_source": "manual_actuator_reference",
                "final_robot_right_margin": float(
                    np.mean([info["robot_right_margin"] for info in final_infos])
                ),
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
                "task": "physical_grasp_right",
            }
        write_result(args._result_file, result)
    finally:
        if writer is not None:
            writer.close()
        env.close()


if __name__ == "__main__":
    main()
