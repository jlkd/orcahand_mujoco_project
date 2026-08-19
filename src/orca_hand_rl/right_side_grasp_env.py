"""Right-side physical cylinder grasp variants for the arm-mounted ORCA Hand."""

from __future__ import annotations

from typing import Any

import numpy as np

from orca_hand_rl.physical_grasp_env import ArmOrcaPhysicalGraspEnv


class ArmOrcaRightSidePhysicalGraspEnv(ArmOrcaPhysicalGraspEnv):
    """Pre-shape, physically grasp, and lift from the cylinder's right side.

    This is a separate directional variant of ``ArmOrcaPhysicalGraspEnv``.
    The side is defined in the robot frame, not in camera image coordinates:
    stand at the arm base and look toward the cylinder.  The wrist must remain
    on the right of that base-to-object axis.  The high approach pose is the
    user-validated manual actuator configuration shown in MuJoCo's Control
    panel; its wrist margin is +0.237 m before approaching the cylinder.

    The episode begins at a collision-free pose 20 mm above the final grasp.
    The coordinated fingers flex during the short descent, establish genuine
    multi-body contacts, and retain the cylinder during the lift.  There is no
    weld, mocap attachment, or object teleportation.
    """

    MANUAL_REFERENCE_ARM = np.array(
        [-0.55, 0.652, 0.145, -0.985, -1.71, 2.53, -0.695],
        dtype=np.float64,
    )
    # World orientation of orca_grasp_site at MANUAL_REFERENCE_ARM, in
    # (w, x, y, z) order.  This orientation is preserved through the approach.
    RIGHT_GRASP_QUAT = np.array(
        [0.60968219, 0.35906879, 0.61749420, -0.34359591],
        dtype=np.float64,
    )
    ROBOT_BASE_XY = np.array([0.0, 0.0], dtype=np.float64)
    MIN_ROBOT_RIGHT_MARGIN = 0.08

    ARM_APPROACH = np.array(
        MANUAL_REFERENCE_ARM,
        dtype=np.float64,
    )
    ARM_PREGRASP = np.array(
        [
            -0.501860202,
            0.112056992,
            0.103515864,
            -1.872760295,
            -2.048454839,
            2.402846061,
            -0.160214514,
        ],
        dtype=np.float64,
    )
    ARM_GRASP = np.array(
        [
            -0.485158285,
            -0.049507799,
            0.119350471,
            -2.139021043,
            -2.102076191,
            2.332668458,
            -0.042768795,
        ],
        dtype=np.float64,
    )
    ARM_LIFT = np.array(
        [
            -0.491574701,
            -0.125187945,
            0.099077142,
            -2.011771844,
            -1.923750233,
            2.444977038,
            -0.293241282,
        ],
        dtype=np.float64,
    )

    # Parent reset uses ARM_HOME dynamically, so only this new task starts in
    # the right-side pre-grasp.  The original task retains its normal home pose.
    ARM_HOME = ARM_APPROACH.copy()
    SUCCESS_HEIGHT = 0.515

    # Restrict residual exploration to the validated manual-pose corridor.
    ARM_SAFE_LOW = np.array(
        [-0.65, -0.225188, -0.000923, -2.239021, -2.202076, 2.232668, -0.795],
        dtype=np.float64,
    )
    ARM_SAFE_HIGH = np.array(
        [-0.385158, 0.752, 0.245, -0.885, -1.61, 2.63, 0.057231],
        dtype=np.float64,
    )
    GRASP_SITE_TARGET = np.array([0.665, -0.10, 0.48], dtype=np.float64)

    PREGRASP_END = 180
    APPROACH_END = 280
    CLOSE_END = 420
    LIFT_END = 720

    def __init__(
        self,
        render_mode: str | None = None,
        *,
        max_episode_steps: int = 760,
        frame_skip: int = 5,
        object_jitter: float = 0.0,
        required_lift_steps: int = 12,
    ) -> None:
        super().__init__(
            render_mode=render_mode,
            max_episode_steps=max_episode_steps,
            frame_skip=frame_skip,
            object_jitter=object_jitter,
            required_lift_steps=required_lift_steps,
        )

    def expert_action(self) -> np.ndarray:
        """Return the right-side descend, wrap, and lift motion prior."""

        step = self._elapsed_steps
        if step < self.PREGRASP_END:
            fraction = step / self.PREGRASP_END
            arm = self._interpolate(
                self.ARM_APPROACH, self.ARM_PREGRASP, fraction
            )
            return self._action_for(arm, 0.0)
        if step < self.APPROACH_END:
            fraction = (step - self.PREGRASP_END) / (
                self.APPROACH_END - self.PREGRASP_END
            )
            arm = self._interpolate(self.ARM_PREGRASP, self.ARM_GRASP, fraction)
            return self._action_for(arm, fraction)
        if step < self.CLOSE_END:
            return self._action_for(self.ARM_GRASP, 1.0)
        if step < self.LIFT_END:
            fraction = (step - self.CLOSE_END) / (self.LIFT_END - self.CLOSE_END)
            arm = self._interpolate(self.ARM_GRASP, self.ARM_LIFT, fraction)
            return self._action_for(arm, 1.0)
        return self._action_for(self.ARM_LIFT, 1.0)

    def _robot_right_margin(self) -> float:
        """Signed wrist distance from the base-to-object axis.

        Positive is to the robot's right when viewed from the base toward the
        cylinder.  The ORCA mount is used as the wrist reference point.
        """

        object_xy = self._object_pos()[:2]
        forward = object_xy - self.ROBOT_BASE_XY
        norm = float(np.linalg.norm(forward))
        if norm < 1e-9:
            return 0.0
        forward /= norm
        robot_right = np.array([forward[1], -forward[0]], dtype=np.float64)
        wrist_xy = self.data.xpos[self.model.body("orca_mount").id, :2]
        return float(np.dot(wrist_xy - object_xy, robot_right))

    def _instant_lift_condition(self) -> bool:
        return bool(
            super()._instant_lift_condition()
            and self._robot_right_margin() >= self.MIN_ROBOT_RIGHT_MARGIN
        )

    def _get_info(self) -> dict[str, Any]:
        info = super()._get_info()
        info.update(
            {
                "grasp_side": "robot_right",
                "pose_source": "manual_actuator_reference",
                "robot_right_margin": self._robot_right_margin(),
                "minimum_robot_right_margin": self.MIN_ROBOT_RIGHT_MARGIN,
                "grasp_site_target": self.GRASP_SITE_TARGET.copy(),
            }
        )
        return info


class ArmOrcaRightSideResidualPhysicalGraspEnv(
    ArmOrcaRightSidePhysicalGraspEnv
):
    """PPO-ready residual controller around the right-side motion prior."""

    RESIDUAL_SCALE = np.array(
        [0.015, 0.015, 0.015, 0.015, 0.015, 0.015, 0.015, 0.08],
        dtype=np.float32,
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._baseline_action: np.ndarray | None = None
        self._last_residual = np.zeros(8, dtype=np.float32)
        super().__init__(*args, **kwargs)

    def expert_action(self) -> np.ndarray:
        """The demonstrated residual is zero around the right-side prior."""

        return np.zeros(8, dtype=np.float32)

    def _motion_prior_action(self) -> np.ndarray:
        return ArmOrcaRightSidePhysicalGraspEnv.expert_action(self)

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
        info["control_mode"] = "right_side_residual_motion_prior"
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
        safe_arm = np.clip(
            self._action_to_arm(executed[:7]), self.ARM_SAFE_LOW, self.ARM_SAFE_HIGH
        )
        executed[:7] = self._arm_to_action(safe_arm).astype(np.float32)
        return super().step(executed)
