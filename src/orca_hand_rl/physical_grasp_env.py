"""Unassisted tabletop cylinder grasp with an arm-mounted ORCA Hand."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import mujoco
import numpy as np
from gymnasium import spaces

from orca_hand_rl.arm_grasp_env import ArmOrcaTableGraspEnv
from orca_hand_rl.arm_model import PHYSICAL_GRASP_SCENE


class ArmOrcaPhysicalGraspEnv(ArmOrcaTableGraspEnv):
    """Reach, physically grasp, and lift a vertical tabletop cylinder.

    No weld, mocap attachment, or object teleportation is present.  The policy
    controls seven arm targets and one coordinated 17-DoF ORCA grasp command.
    Success requires measured finger flexion, simultaneous contacts from at
    least three hand bodies, and a sustained physical lift.
    """

    ARM_HIGH = np.array(
        [-0.264983, -0.122966, 0.136762, -1.808341, 1.572402, 1.440494, -0.902092],
        dtype=np.float64,
    )
    ARM_PREGRASP = np.array(
        [-0.114873, -0.001509, 0.003120, -2.152882, 1.509323, 1.477410, -1.368848],
        dtype=np.float64,
    )
    ARM_GRASP = np.array(
        [-0.264236, 0.092120, -0.124079, -2.034030, 1.368158, 1.237662, -1.376466],
        dtype=np.float64,
    )
    ARM_LIFT = np.array(
        [-0.076282, -0.012690, -0.313775, -1.858761, 1.455555, 1.197321, -1.082315],
        dtype=np.float64,
    )
    OBJECT_START = np.array([0.70, -0.10, 0.455], dtype=np.float64)
    OBJECT_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    SUCCESS_HEIGHT = 0.55

    HIGH_END = 160
    DESCEND_END = 280
    APPROACH_END = 380
    CLOSE_END = 540
    LIFT_END = 760

    def __init__(
        self,
        render_mode: str | None = None,
        *,
        max_episode_steps: int = 800,
        frame_skip: int = 5,
        object_jitter: float = 0.0,
        required_lift_steps: int = 12,
        model_builder: Callable[..., mujoco.MjModel] | None = None,
        arm_joint_names: Sequence[str] | None = None,
        arm_actuator_names: Sequence[str] | None = None,
    ) -> None:
        # Parent initialization calls _get_obs/_get_info once.  Reserve the
        # final observation width until compiled actuator indices are known.
        self._flex_qpos: np.ndarray | None = None
        kwargs: dict[str, Any] = {}
        if model_builder is not None:
            kwargs["model_builder"] = model_builder
        super().__init__(
            render_mode=render_mode,
            max_episode_steps=max_episode_steps,
            frame_skip=frame_skip,
            object_jitter=object_jitter,
            grasp_assist=False,
            required_lift_steps=required_lift_steps,
            scene_path=PHYSICAL_GRASP_SCENE,
            arm_joint_names=arm_joint_names,
            arm_actuator_names=arm_actuator_names,
            **kwargs,
        )
        flex_qpos: list[int] = []
        for actuator_id in self._hand_actuators:
            name = self.model.actuator(int(actuator_id)).name
            if name.endswith("-mcp_actuator") or name.endswith("-pip_actuator"):
                joint_id = int(self.model.actuator_trnid[int(actuator_id), 0])
                flex_qpos.append(int(self.model.jnt_qposadr[joint_id]))
        self._flex_qpos = np.asarray(flex_qpos, dtype=np.int32)
        obs = self._get_obs()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=obs.shape, dtype=np.float64
        )

    @staticmethod
    def _interpolate(start: np.ndarray, end: np.ndarray, fraction: float) -> np.ndarray:
        fraction = float(np.clip(fraction, 0.0, 1.0))
        return (1.0 - fraction) * start + fraction * end

    def _action_for(self, arm_qpos: np.ndarray, closure: float) -> np.ndarray:
        return np.r_[self._arm_to_action(arm_qpos), 2.0 * closure - 1.0].astype(
            np.float32
        )

    def expert_action(self) -> np.ndarray:
        """Return the collision-free reach, close, and lift demonstration."""

        step = self._elapsed_steps
        if step < self.HIGH_END:
            return self._action_for(self.ARM_HIGH, 0.0)
        if step < self.DESCEND_END:
            fraction = (step - self.HIGH_END) / (self.DESCEND_END - self.HIGH_END)
            return self._action_for(
                self._interpolate(self.ARM_HIGH, self.ARM_PREGRASP, fraction), 0.0
            )
        if step < self.APPROACH_END:
            fraction = (step - self.DESCEND_END) / (
                self.APPROACH_END - self.DESCEND_END
            )
            return self._action_for(
                self._interpolate(self.ARM_PREGRASP, self.ARM_GRASP, fraction), 0.0
            )
        if step < self.CLOSE_END:
            return self._action_for(self.ARM_GRASP, 1.0)
        if step < self.LIFT_END:
            fraction = (step - self.CLOSE_END) / (self.LIFT_END - self.CLOSE_END)
            return self._action_for(
                self._interpolate(self.ARM_GRASP, self.ARM_LIFT, fraction), 1.0
            )
        return self._action_for(self.ARM_LIFT, 1.0)

    def _physical_closure_score(self) -> float:
        if self._flex_qpos is None:
            return 0.0
        actual = self.data.qpos[self._flex_qpos]
        targets = np.asarray(
            [
                self.hand_close_ctrl[index]
                for index, actuator_id in enumerate(self._hand_actuators)
                if self.model.actuator(int(actuator_id)).name.endswith("-mcp_actuator")
                or self.model.actuator(int(actuator_id)).name.endswith("-pip_actuator")
            ]
        )
        return float(np.mean(np.clip(actual / targets, 0.0, 1.0)))

    def _get_obs(self) -> np.ndarray:
        base = super()._get_obs()
        if self._flex_qpos is None:
            flex = np.zeros(10, dtype=np.float64)
        else:
            flex = self.data.qpos[self._flex_qpos].copy()
        physical = np.array(
            [self._physical_closure_score(), self._last_contacts / 6.0],
            dtype=np.float64,
        )
        return np.concatenate([base, flex, physical])

    def _dropped(self) -> bool:
        pos = self._object_pos()
        return bool(
            pos[2] < 0.30
            or pos[0] < 0.15
            or pos[0] > 1.0
            or abs(pos[1]) > 0.48
        )

    def _instant_lift_condition(self) -> bool:
        return bool(
            self._object_pos()[2] >= self.SUCCESS_HEIGHT
            and self._last_contacts >= 3
            and self._physical_closure_score() >= 0.55
        )

    def _get_reward(self) -> float:
        distance = self._reach_distance()
        reach_score = float(np.exp(-10.0 * distance))
        contact_score = min(self._last_contacts, 5) / 5.0
        closure_score = self._physical_closure_score() * float(
            np.exp(-12.0 * distance)
        )
        height_score = float(
            np.clip(
                (self._object_pos()[2] - self.OBJECT_START[2])
                / (self.SUCCESS_HEIGHT - self.OBJECT_START[2]),
                0.0,
                1.0,
            )
        )
        reward = (
            0.15 * reach_score
            + 0.15 * contact_score
            + 0.15 * closure_score
            + 0.30 * height_score
            + 0.55 * self._action_prior_score()
        )
        if self._is_success():
            reward += 5.0
        if self._dropped():
            reward -= 3.0
        return float(reward)

    def _get_info(self) -> dict[str, Any]:
        return {
            "is_success": self._is_success(),
            "dropped": self._dropped(),
            "assisted_grasp": False,
            "weld_active": False,
            "reach_distance": self._reach_distance(),
            "object_height": float(self._object_pos()[2]),
            "lift_steps": self._lift_steps,
            "contact_count": self._last_contacts,
            "commanded_closure": self._closure(),
            "physical_closure": self._physical_closure_score(),
            "action_prior_score": self._action_prior_score(),
            "elapsed_steps": self._elapsed_steps,
        }

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != self.action_space.shape:
            raise ValueError(
                f"Expected action shape {self.action_space.shape}, got {action.shape}"
            )
        self._last_action[:] = np.clip(action, -1.0, 1.0)
        self.data.ctrl[self._arm_actuators] = self._action_to_arm(
            self._last_action[:7]
        )
        self.data.ctrl[self._hand_actuators] = self._closure() * self.hand_close_ctrl
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self._elapsed_steps += 1
        self._last_contacts = self._count_hand_contacts()

        if self._instant_lift_condition():
            self._lift_steps += 1
        else:
            self._lift_steps = max(0, self._lift_steps - 1)

        terminated = self._is_success() or self._dropped()
        truncated = self._elapsed_steps >= self.max_episode_steps
        reward = self._get_reward()
        info = self._get_info()
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), reward, terminated, truncated, info


class ArmOrcaResidualPhysicalGraspEnv(ArmOrcaPhysicalGraspEnv):
    """Residual-RL version of the verified physical grasp.

    The nominal collision-free motion is a fixed prior.  The policy learns
    small corrections to seven arm targets and the coordinated hand closure,
    which avoids destructive whole-workspace exploration around a thin object.
    """

    RESIDUAL_SCALE = np.array(
        [0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.04, 0.10], dtype=np.float32
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._baseline_action: np.ndarray | None = None
        self._last_residual = np.zeros(8, dtype=np.float32)
        super().__init__(*args, **kwargs)

    def expert_action(self) -> np.ndarray:
        """The demonstrated residual is zero around the motion prior."""

        return np.zeros(8, dtype=np.float32)

    def _motion_prior_action(self) -> np.ndarray:
        return ArmOrcaPhysicalGraspEnv.expert_action(self)

    def _action_prior_score(self) -> float:
        baseline = (
            self._motion_prior_action()
            if self._baseline_action is None
            else self._baseline_action
        )
        error = float(np.mean(np.square(self._last_action - baseline)))
        return float(np.exp(-12.0 * error))

    def _get_info(self) -> dict[str, Any]:
        info = super()._get_info()
        info["residual_action_norm"] = float(np.linalg.norm(self._last_residual))
        info["control_mode"] = "residual_motion_prior"
        return info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        residual = np.asarray(action, dtype=np.float32)
        if residual.shape != self.action_space.shape:
            raise ValueError(
                f"Expected action shape {self.action_space.shape}, got {residual.shape}"
            )
        self._last_residual[:] = np.clip(residual, -1.0, 1.0)
        self._baseline_action = self._motion_prior_action()
        executed = np.clip(
            self._baseline_action + self.RESIDUAL_SCALE * self._last_residual,
            -1.0,
            1.0,
        ).astype(np.float32)
        return super().step(executed)
