"""Shared evaluation helpers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import gymnasium as gym
import numpy as np


Policy = Callable[[np.ndarray], np.ndarray]


def evaluate(
    env: gym.Env,
    policy: Policy,
    *,
    episodes: int,
    seed: int,
    frame_callback: Callable[[np.ndarray], None] | None = None,
) -> dict[str, Any]:
    returns: list[float] = []
    lengths: list[int] = []
    successes: list[bool] = []
    final_errors: list[float] = []

    for episode in range(episodes):
        obs, info = env.reset(seed=seed + episode)
        episode_return = 0.0
        episode_length = 0
        terminated = truncated = False
        while not (terminated or truncated):
            action = policy(obs)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_return += float(reward)
            episode_length += 1
            if frame_callback is not None:
                frame = env.render()
                if frame is not None:
                    frame_callback(frame)

        returns.append(episode_return)
        lengths.append(episode_length)
        successes.append(bool(info.get("is_success", False)))
        error = info.get(
            "pose_error",
            info.get("red_face_up_angle_rad", info.get("distance_to_target")),
        )
        if error is not None:
            final_errors.append(float(error))

    result: dict[str, Any] = {
        "episodes": episodes,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_length": float(np.mean(lengths)),
        "success_rate": float(np.mean(successes)),
    }
    if final_errors:
        result["mean_final_error"] = float(np.mean(final_errors))
    return result
