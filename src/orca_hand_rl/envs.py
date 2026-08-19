"""Gymnasium tasks used by the ORCA Hand training scripts."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
from orca_sim import OrcaHandRight, OrcaHandRightCubeOrientation

from orca_hand_rl.arm_grasp_env import ArmOrcaTableGraspEnv
from orca_hand_rl.cylinder_env import OrcaHandCylinderGraspEnv
from orca_hand_rl.physical_grasp_env import (
    ArmOrcaPhysicalGraspEnv,
    ArmOrcaResidualPhysicalGraspEnv,
)
from orca_hand_rl.right_side_grasp_env import (
    ArmOrcaRightSidePhysicalGraspEnv,
    ArmOrcaRightSideResidualPhysicalGraspEnv,
)
from orca_hand_rl.openarm_grasp_env import (
    OpenArmOrcaPhysicalGraspEnv,
    OpenArmOrcaResidualPhysicalGraspEnv,
)

TASK_NAMES = (
    "pose",
    "cube",
    "cylinder",
    "arm_grasp",
    "physical_grasp",
    "physical_grasp_residual",
    "physical_grasp_right",
    "physical_grasp_right_residual",
    "openarm_physical_grasp",
    "openarm_physical_grasp_residual",
)


class NormalizedActionWrapper(gym.ActionWrapper):
    """Expose any finite continuous actuator range as a [-1, 1] Box."""

    def __init__(self, env: gym.Env) -> None:
        if not isinstance(env.action_space, spaces.Box):
            raise TypeError("NormalizedActionWrapper requires a Box action space")
        if not np.all(np.isfinite(env.action_space.low)) or not np.all(
            np.isfinite(env.action_space.high)
        ):
            raise ValueError("Action limits must be finite")
        super().__init__(env)
        self._low = env.action_space.low.astype(np.float32).copy()
        self._high = env.action_space.high.astype(np.float32).copy()
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=env.action_space.shape,
            dtype=np.float32,
        )

    def action(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float32)
        scaled = self._low + 0.5 * (action + 1.0) * (self._high - self._low)
        return np.clip(scaled, self._low, self._high).astype(np.float32)

    def reverse_action(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float32)
        normalized = 2.0 * (action - self._low) / (self._high - self._low) - 1.0
        return np.clip(normalized, -1.0, 1.0).astype(np.float32)


class OrcaHandPoseReachEnv(OrcaHandRight):
    """Learn a visible finger-flexion pose with dense joint-space rewards.

    This deliberately simple task is a fast end-to-end RL benchmark. The policy
    controls all 17 ORCA actuators. It starts near the open-hand pose and must
    move the MCP/PIP joints to a flexed target while keeping wrist and abduction
    joints near neutral.
    """

    def __init__(
        self,
        render_mode: str | None = None,
        version: str = "v2",
        *,
        max_episode_steps: int = 100,
        reset_noise_scale: float = 0.04,
        success_tolerance: float = 0.055,
    ) -> None:
        self.max_episode_steps = int(max_episode_steps)
        self.reset_noise_scale = float(reset_noise_scale)
        self.success_tolerance = float(success_tolerance)
        self._elapsed_steps = 0
        super().__init__(render_mode=render_mode, version=version)

        self._ctrl_low = self.action_low.copy()
        self._ctrl_high = self.action_high.copy()
        self._ctrl_span = self._ctrl_high - self._ctrl_low
        self._actuator_qpos_indices = self._resolve_actuator_qpos_indices()
        self.target_qpos = self._make_target_pose()
        self.target_action = self._ctrl_to_normalized(self.target_qpos)
        self._last_normalized_action = np.zeros(self.model.nu, dtype=np.float32)

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.model.nu,),
            dtype=np.float32,
        )
        obs = self._get_obs()
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=obs.shape,
            dtype=np.float64,
        )

    def _resolve_actuator_qpos_indices(self) -> np.ndarray:
        indices = np.empty(self.model.nu, dtype=np.int32)
        for actuator_id in range(self.model.nu):
            joint_id = int(self.model.actuator_trnid[actuator_id, 0])
            if int(self.model.jnt_type[joint_id]) != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError("Pose task only supports hinge-joint actuators")
            indices[actuator_id] = int(self.model.jnt_qposadr[joint_id])
        return indices

    def _make_target_pose(self) -> np.ndarray:
        target = np.zeros(self.model.nu, dtype=np.float32)
        for actuator_id in range(self.model.nu):
            name = self.model.actuator(actuator_id).name
            if name.endswith("-mcp_actuator") or name.endswith("-pip_actuator"):
                fraction = 0.70
                target[actuator_id] = (
                    self._ctrl_low[actuator_id]
                    + fraction * self._ctrl_span[actuator_id]
                )
            elif name == "right_t-cmc_actuator":
                target[actuator_id] = 0.15
            else:
                target[actuator_id] = 0.0
        return np.clip(target, self._ctrl_low, self._ctrl_high)

    def _ctrl_to_normalized(self, ctrl: np.ndarray) -> np.ndarray:
        return np.clip(
            2.0 * (ctrl - self._ctrl_low) / self._ctrl_span - 1.0,
            -1.0,
            1.0,
        ).astype(np.float32)

    def _normalized_to_ctrl(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float32)
        return (
            self._ctrl_low + 0.5 * (action + 1.0) * self._ctrl_span
        ).astype(np.float32)

    def _get_obs(self) -> np.ndarray:
        base_obs = super()._get_obs()
        if not hasattr(self, "target_action"):
            return base_obs
        return np.concatenate([base_obs, self.target_action.astype(np.float64)])

    def _pose_error(self) -> float:
        qpos = self.data.qpos[self._actuator_qpos_indices]
        return float(np.mean(np.abs(qpos - self.target_qpos) / self._ctrl_span))

    def _action_error(self) -> float:
        return float(
            np.mean(np.abs(self._last_normalized_action - self.target_action)) / 2.0
        )

    def _get_reward(self) -> float:
        pose_error = self._pose_error()
        dense_reward = 1.0 - np.clip(pose_error, 0.0, 1.0)
        command_reward = 0.5 * (1.0 - np.clip(self._action_error(), 0.0, 1.0))
        success_bonus = 1.0 if pose_error <= self.success_tolerance else 0.0
        return float(dense_reward + command_reward + success_bonus)

    def _get_terminated(self) -> bool:
        return self._pose_error() <= self.success_tolerance

    def _get_truncated(self) -> bool:
        return self._elapsed_steps >= self.max_episode_steps

    def _get_info(self) -> dict[str, Any]:
        error = self._pose_error()
        return {
            "pose_error": error,
            "action_error": self._action_error(),
            "is_success": error <= self.success_tolerance,
            "elapsed_steps": self._elapsed_steps,
            "target_action": self.target_action.copy(),
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        gym.Env.reset(self, seed=seed)
        self._elapsed_steps = 0
        self._last_normalized_action[:] = 0.0

        if options is not None:
            return super().reset(seed=None, options=options)

        qpos = self.model.qpos0.copy()
        noise = self.np_random.uniform(
            low=-self.reset_noise_scale * self._ctrl_span,
            high=self.reset_noise_scale * self._ctrl_span,
        )
        qpos[self._actuator_qpos_indices] = np.clip(
            qpos[self._actuator_qpos_indices] + noise,
            self._ctrl_low,
            self._ctrl_high,
        )
        qvel = np.zeros(self.model.nv, dtype=np.float64)
        return super().reset(seed=None, options={"qpos": qpos, "qvel": qvel})

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape:
            raise ValueError(
                f"Expected action shape {self.action_space.shape}, got {action.shape}"
            )
        self._elapsed_steps += 1
        self._last_normalized_action[:] = np.clip(action, -1.0, 1.0)
        ctrl = self._normalized_to_ctrl(self._last_normalized_action)
        return super().step(ctrl)


def make_env(
    task: str,
    *,
    render_mode: str | None = None,
    version: str = "v2",
    seed: int | None = None,
) -> gym.Env:
    """Construct one of the supported normalized-action environments."""

    if task == "pose":
        env: gym.Env = OrcaHandPoseReachEnv(
            render_mode=render_mode,
            version=version,
        )
    elif task == "cube":
        env = NormalizedActionWrapper(
            OrcaHandRightCubeOrientation(
                render_mode=render_mode,
                version=version,
            )
        )
    elif task == "cylinder":
        env = OrcaHandCylinderGraspEnv(render_mode=render_mode)
    elif task == "arm_grasp":
        env = ArmOrcaTableGraspEnv(render_mode=render_mode)
    elif task == "physical_grasp":
        env = ArmOrcaPhysicalGraspEnv(render_mode=render_mode)
    elif task == "physical_grasp_residual":
        env = ArmOrcaResidualPhysicalGraspEnv(render_mode=render_mode)
    elif task == "physical_grasp_right":
        env = ArmOrcaRightSidePhysicalGraspEnv(render_mode=render_mode)
    elif task == "physical_grasp_right_residual":
        env = ArmOrcaRightSideResidualPhysicalGraspEnv(render_mode=render_mode)
    elif task == "openarm_physical_grasp":
        env = OpenArmOrcaPhysicalGraspEnv(render_mode=render_mode)
    elif task == "openarm_physical_grasp_residual":
        env = OpenArmOrcaResidualPhysicalGraspEnv(render_mode=render_mode)
    else:
        raise ValueError(f"Unknown task {task!r}; choose one of {TASK_NAMES}")

    if seed is not None:
        env.action_space.seed(seed)
    return env
