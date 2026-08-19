"""OpenArm-mounted ORCA Hand physical cylinder grasp tasks."""

from __future__ import annotations

from typing import Any

import numpy as np

from orca_hand_rl.arm_model import build_openarm_hand_model
from orca_hand_rl.physical_grasp_env import ArmOrcaPhysicalGraspEnv


class OpenArmOrcaPhysicalGraspEnv(ArmOrcaPhysicalGraspEnv):
    """Reach, close, and physically lift with OpenArm's right arm and ORCA."""

    MIN_ROBOT_RIGHT_MARGIN = 0.05

    # These poses reproduce the lateral power-grasp orientation from the
    # verified Panda+ORCA task, rotated 45 degrees around world Z.  The
    # rotation puts the wrist on the robot-right (negative-Y) side of the
    # cylinder while retaining the proven finger/object geometry.
    ARM_HIGH = np.array(
        [
            1.183117440,
            1.288672430,
            -1.570700000,
            1.559202810,
            -1.570700000,
            0.351038650,
            0.983922430,
        ],
        dtype=np.float64,
    )
    ARM_PREGRASP = np.array(
        [
            0.784339420,
            0.889848890,
            -1.570700000,
            0.969713130,
            -1.570700000,
            0.785300000,
            0.786036360,
        ],
        dtype=np.float64,
    )
    ARM_GRASP = np.array(
        [
            0.907775390,
            0.591438590,
            -1.500614720,
            0.510940580,
            -1.570120720,
            0.626199010,
            0.684755470,
        ],
        dtype=np.float64,
    )
    ARM_LIFT = np.array(
        [
            1.196198940,
            0.917130760,
            -1.570700000,
            1.045278730,
            -1.570700000,
            0.372637350,
            0.876989320,
        ],
        dtype=np.float64,
    )
    ARM_HOME = ARM_HIGH.copy()
    OBJECT_START = np.array([0.55, -0.10, 0.455], dtype=np.float64)
    OBJECT_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    SUCCESS_HEIGHT = 0.52

    HIGH_END = 120
    DESCEND_END = 260
    APPROACH_END = 400
    CLOSE_END = 560
    LIFT_END = 770

    def __init__(
        self,
        render_mode: str | None = None,
        *,
        max_episode_steps: int = 800,
        frame_skip: int = 5,
        object_jitter: float = 0.002,
        required_lift_steps: int = 12,
    ) -> None:
        self._orca_mount: int | None = None
        super().__init__(
            render_mode=render_mode,
            max_episode_steps=max_episode_steps,
            frame_skip=frame_skip,
            object_jitter=object_jitter,
            required_lift_steps=required_lift_steps,
            model_builder=build_openarm_hand_model,
            arm_joint_names=tuple(
                f"openarm_right_joint{index}" for index in range(1, 8)
            ),
            arm_actuator_names=tuple(
                f"right_joint{index}_ctrl" for index in range(1, 8)
            ),
        )

        # OpenArm's stock position servos are intentionally compliant.  A
        # tabletop grasp needs tighter tracking under the ORCA Hand's mass,
        # while keeping the upstream torque limits unchanged.  Scaling kp and
        # its matching bias term together preserves a true position servo.
        self.model.actuator_gainprm[self._arm_actuators, 0] *= 3.0
        self.model.actuator_biasprm[self._arm_actuators, 1] *= 3.0
        self.model.dof_damping[self._arm_dofs] *= 2.0
        self._orca_mount = self.model.body("orca_mount").id
        self.reset(seed=0)

    def expert_action(self) -> np.ndarray:
        """Return the OpenArm-specific approach, wrap, and lift prior."""

        step = self._elapsed_steps
        if step < self.HIGH_END:
            return self._action_for(self.ARM_HIGH, 0.0)
        if step < self.DESCEND_END:
            fraction = (step - self.HIGH_END) / (
                self.DESCEND_END - self.HIGH_END
            )
            arm = self._interpolate(self.ARM_HIGH, self.ARM_PREGRASP, fraction)
            return self._action_for(arm, 0.0)
        if step < self.APPROACH_END:
            fraction = (step - self.DESCEND_END) / (
                self.APPROACH_END - self.DESCEND_END
            )
            arm = self._interpolate(self.ARM_PREGRASP, self.ARM_GRASP, fraction)
            return self._action_for(arm, 0.0)
        if step < self.CLOSE_END:
            fraction = (step - self.APPROACH_END) / (
                self.CLOSE_END - self.APPROACH_END
            )
            return self._action_for(self.ARM_GRASP, fraction)
        if step < self.LIFT_END:
            fraction = (step - self.CLOSE_END) / (self.LIFT_END - self.CLOSE_END)
            arm = self._interpolate(self.ARM_GRASP, self.ARM_LIFT, fraction)
            return self._action_for(arm, 1.0)
        return self._action_for(self.ARM_LIFT, 1.0)

    def _robot_right_margin(self) -> float:
        if self._orca_mount is None:
            return float("nan")
        return float(self._object_pos()[1] - self.data.xpos[self._orca_mount, 1])

    def _instant_lift_condition(self) -> bool:
        return bool(
            super()._instant_lift_condition()
            and self._robot_right_margin() >= self.MIN_ROBOT_RIGHT_MARGIN
        )

    def _get_info(self) -> dict[str, Any]:
        info = super()._get_info()
        info.update(
            {
                "arm_model": "openarm_v2_right",
                "hand_model": "orca_right_v2",
                "grasp_assist": False,
                "grasp_side": "robot_right",
                "robot_right_margin": self._robot_right_margin(),
            }
        )
        return info


class OpenArmOrcaResidualPhysicalGraspEnv(OpenArmOrcaPhysicalGraspEnv):
    """Eight-dimensional PPO residual around the verified OpenArm prior."""

    RESIDUAL_SCALE = np.array(
        [0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.08],
        dtype=np.float32,
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._baseline_action: np.ndarray | None = None
        self._last_residual = np.zeros(8, dtype=np.float32)
        super().__init__(*args, **kwargs)

    def expert_action(self) -> np.ndarray:
        """A demonstration is zero residual around the motion prior."""

        return np.zeros(8, dtype=np.float32)

    def _motion_prior_action(self) -> np.ndarray:
        return OpenArmOrcaPhysicalGraspEnv.expert_action(self)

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
        info["control_mode"] = "openarm_residual_motion_prior"
        return info

    def step(self, action: np.ndarray):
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
