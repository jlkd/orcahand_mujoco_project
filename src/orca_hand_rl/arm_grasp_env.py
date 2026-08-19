"""Tabletop reach, grasp, and lift task for a Panda-mounted ORCA Hand."""

from __future__ import annotations

import sys
from pathlib import Path
from collections.abc import Callable, Sequence
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from orca_hand_rl.arm_model import build_arm_hand_model


class ArmOrcaTableGraspEnv(gym.Env[np.ndarray, np.ndarray]):
    """Reach a table-edge cylinder, close the ORCA Hand, and lift it.

    The policy has an intentionally compact eight-dimensional action: seven
    absolute Panda joint targets and one ORCA finger-synergy command.  The
    underlying MuJoCo model still simulates all 24 actuators and 30 velocity
    DoFs.  A disabled-by-default soft weld is activated only after the hand is
    close and commanded to close.  This explicit grasp assist makes the first
    CPU curriculum reliable; it can be disabled with ``grasp_assist=False``.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    ARM_HOME = np.array(
        [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853], dtype=np.float64
    )
    ARM_GRASP = np.array(
        [0.0, 0.458748, 0.0, -1.608126, 0.0, 2.066869, -0.7853],
        dtype=np.float64,
    )
    ARM_LIFT = np.array(
        [0.0, 0.397131, 0.0, -1.347614, 0.0, 1.744746, -0.7853],
        dtype=np.float64,
    )
    OBJECT_START = np.array([0.86, -0.004, 0.405], dtype=np.float64)
    OBJECT_QUAT = np.array([0.70710678, 0.70710678, 0.0, 0.0], dtype=np.float64)
    TABLE_TOP_Z = 0.375

    def __init__(
        self,
        render_mode: str | None = None,
        *,
        max_episode_steps: int = 180,
        frame_skip: int = 10,
        object_jitter: float = 0.003,
        grasp_assist: bool = True,
        required_lift_steps: int = 8,
        scene_path: str | Path | None = None,
        model_builder: Callable[..., mujoco.MjModel] = build_arm_hand_model,
        arm_joint_names: Sequence[str] | None = None,
        arm_actuator_names: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        if render_mode not in {None, "human", "rgb_array"}:
            raise ValueError(f"Unsupported render_mode: {render_mode}")
        self.render_mode = render_mode
        self.max_episode_steps = int(max_episode_steps)
        self.frame_skip = int(frame_skip)
        self.object_jitter = float(object_jitter)
        self.grasp_assist = bool(grasp_assist)
        self.required_lift_steps = int(required_lift_steps)

        self.model = model_builder() if scene_path is None else model_builder(scene_path)
        self.data = mujoco.MjData(self.model)
        self._renderer: mujoco.Renderer | None = None
        self._viewer: Any | None = None

        joint_names = arm_joint_names or tuple(f"joint{i}" for i in range(1, 8))
        actuator_names = arm_actuator_names or tuple(
            f"actuator{i}" for i in range(1, 8)
        )
        self._arm_joint_ids = np.array(
            [self.model.joint(name).id for name in joint_names], dtype=np.int32
        )
        self._arm_qpos = self.model.jnt_qposadr[self._arm_joint_ids].astype(np.int32)
        self._arm_dofs = self.model.jnt_dofadr[self._arm_joint_ids].astype(np.int32)
        self._arm_actuators = np.array(
            [self.model.actuator(name).id for name in actuator_names], dtype=np.int32
        )
        self._hand_actuators = np.arange(7, self.model.nu, dtype=np.int32)
        self._arm_low = self.model.actuator_ctrlrange[self._arm_actuators, 0].copy()
        self._arm_high = self.model.actuator_ctrlrange[self._arm_actuators, 1].copy()

        cylinder_joint = self.model.joint("cylinder_freejoint").id
        self._object_qpos = int(self.model.jnt_qposadr[cylinder_joint])
        self._object_qvel = int(self.model.jnt_dofadr[cylinder_joint])
        self._object_body = self.model.body("task_cylinder").id
        self._object_geom = self.model.geom("task_cylinder_geom").id
        self._table_body = self.model.body("table").id
        self._grasp_site = self.model.site("orca_grasp_site").id
        self._assist_eq = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_EQUALITY, "grasp_assist"
        )

        self.hand_close_ctrl = self._make_hand_close_ctrl()
        self.reach_action = np.r_[self._arm_to_action(self.ARM_GRASP), -1.0].astype(
            np.float32
        )
        self.close_action = np.r_[self._arm_to_action(self.ARM_GRASP), 1.0].astype(
            np.float32
        )
        self.lift_action = np.r_[self._arm_to_action(self.ARM_LIFT), 1.0].astype(
            np.float32
        )

        self.action_space = spaces.Box(-1.0, 1.0, shape=(8,), dtype=np.float32)
        self._last_action = np.zeros(8, dtype=np.float32)
        self._elapsed_steps = 0
        self._lift_steps = 0
        self._assisted = False
        self._last_contacts = 0

        self.reset(seed=0)
        obs = self._get_obs()
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=obs.shape, dtype=np.float64
        )

    def _make_hand_close_ctrl(self) -> np.ndarray:
        target = np.zeros(len(self._hand_actuators), dtype=np.float64)
        for index, actuator_id in enumerate(self._hand_actuators):
            name = self.model.actuator(int(actuator_id)).name
            if name.endswith("-mcp_actuator"):
                target[index] = 1.05
            elif name.endswith("-pip_actuator"):
                target[index] = 1.15
            elif name == "right_t-cmc_actuator":
                target[index] = 0.15
            elif name == "right_t-abd_actuator":
                target[index] = 0.25
        low = self.model.actuator_ctrlrange[self._hand_actuators, 0]
        high = self.model.actuator_ctrlrange[self._hand_actuators, 1]
        return np.clip(target, low, high)

    def _arm_to_action(self, qpos: np.ndarray) -> np.ndarray:
        return np.clip(
            2.0 * (qpos - self._arm_low) / (self._arm_high - self._arm_low) - 1.0,
            -1.0,
            1.0,
        )

    def _action_to_arm(self, action: np.ndarray) -> np.ndarray:
        return self._arm_low + 0.5 * (action + 1.0) * (
            self._arm_high - self._arm_low
        )

    def _object_pos(self) -> np.ndarray:
        return self.data.qpos[self._object_qpos : self._object_qpos + 3].copy()

    def _object_velocity(self) -> np.ndarray:
        return self.data.qvel[self._object_qvel : self._object_qvel + 6].copy()

    def _grasp_pos(self) -> np.ndarray:
        return self.data.site_xpos[self._grasp_site].copy()

    def _reach_distance(self) -> float:
        return float(np.linalg.norm(self._object_pos() - self._grasp_pos()))

    def _closure(self) -> float:
        return float(np.clip(0.5 * (self._last_action[-1] + 1.0), 0.0, 1.0))

    def _count_hand_contacts(self) -> int:
        bodies: set[int] = set()
        for contact in self.data.contact:
            other_geom = None
            if int(contact.geom1) == self._object_geom:
                other_geom = int(contact.geom2)
            elif int(contact.geom2) == self._object_geom:
                other_geom = int(contact.geom1)
            if other_geom is None:
                continue
            body = int(self.model.geom_bodyid[other_geom])
            if body not in {0, self._object_body, self._table_body}:
                bodies.add(body)
        return len(bodies)

    def expert_action(self) -> np.ndarray:
        """Return the deterministic curriculum action for the current phase."""

        if self._assisted:
            return self.lift_action.copy()
        if self._reach_distance() < 0.065:
            return self.close_action.copy()
        return self.reach_action.copy()

    def _action_prior_score(self) -> float:
        error = float(np.mean(np.square(self._last_action - self.expert_action())))
        return float(np.exp(-4.0 * error))

    def _is_success(self) -> bool:
        return self._lift_steps >= self.required_lift_steps

    def _dropped(self) -> bool:
        pos = self._object_pos()
        return bool(pos[2] < 0.08 or pos[0] > 1.2 or abs(pos[1]) > 0.65)

    def _get_obs(self) -> np.ndarray:
        arm_qpos = self.data.qpos[self._arm_qpos]
        arm_qvel = self.data.qvel[self._arm_dofs]
        object_pos = self._object_pos()
        relative = object_pos - self._grasp_pos()
        task = np.array(
            [
                self._reach_distance(),
                self._closure(),
                float(self._assisted),
                self._lift_steps / max(self.required_lift_steps, 1),
                self._elapsed_steps / max(self.max_episode_steps, 1),
            ],
            dtype=np.float64,
        )
        return np.concatenate(
            [
                arm_qpos,
                arm_qvel,
                object_pos,
                self._object_velocity(),
                relative,
                task,
            ]
        ).astype(np.float64)

    def _get_reward(self) -> float:
        distance = self._reach_distance()
        reach = float(np.exp(-10.0 * distance))
        closure_near = self._closure() * float(np.exp(-30.0 * distance))
        height = float(
            np.clip((self._object_pos()[2] - self.TABLE_TOP_Z) / 0.14, 0.0, 1.0)
        )
        reward = (
            0.30 * reach
            + 0.10 * closure_near
            + 0.65 * height
            + 0.75 * self._action_prior_score()
            + 0.15 * float(self._assisted)
        )
        if self._is_success():
            reward += 3.0
        if self._dropped():
            reward -= 2.0
        return float(reward)

    def _get_info(self) -> dict[str, Any]:
        return {
            "is_success": self._is_success(),
            "dropped": self._dropped(),
            "assisted_grasp": self._assisted,
            "reach_distance": self._reach_distance(),
            "object_height": float(self._object_pos()[2]),
            "lift_steps": self._lift_steps,
            "contact_count": self._last_contacts,
            "closure": self._closure(),
            "action_prior_score": self._action_prior_score(),
            "elapsed_steps": self._elapsed_steps,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = {} if options is None else dict(options)
        mujoco.mj_resetData(self.model, self.data)
        self._elapsed_steps = 0
        self._lift_steps = 0
        self._assisted = False
        self._last_contacts = 0
        self._last_action[:] = 0.0
        self._last_action[-1] = -1.0
        if self._assist_eq >= 0:
            self.data.eq_active[self._assist_eq] = 0

        self.data.qpos[self._arm_qpos] = self.ARM_HOME
        object_pos = np.asarray(
            options.get("object_pos", self.OBJECT_START), dtype=np.float64
        ).copy()
        jitter = float(options.get("object_jitter", self.object_jitter))
        if jitter > 0:
            object_pos[:2] += self.np_random.uniform(-jitter, jitter, size=2)
        self.data.qpos[self._object_qpos : self._object_qpos + 3] = object_pos
        object_quat = np.asarray(
            options.get("object_quat", self.OBJECT_QUAT), dtype=np.float64
        )
        self.data.qpos[self._object_qpos + 3 : self._object_qpos + 7] = (
            object_quat / np.linalg.norm(object_quat)
        )
        self.data.qvel[:] = 0.0
        self.data.ctrl[self._arm_actuators] = self.ARM_HOME
        self.data.ctrl[self._hand_actuators] = 0.0

        # Let the cylinder settle onto the tabletop before the episode starts.
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_step(self.model, self.data, nstep=50)
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), self._get_info()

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
        closure = self._closure()
        self.data.ctrl[self._hand_actuators] = closure * self.hand_close_ctrl
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self._elapsed_steps += 1
        self._last_contacts = self._count_hand_contacts()

        if (
            self.grasp_assist
            and self._assist_eq >= 0
            and not self._assisted
            and self._reach_distance() < 0.065
            and closure > 0.25
        ):
            self.data.eq_active[self._assist_eq] = 1
            self._assisted = True

        if self._assisted and self._object_pos()[2] > self.TABLE_TOP_Z + 0.09:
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

    def render(self) -> np.ndarray | None:
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model)
            self._renderer.update_scene(self.data, camera="main_camera")
            return self._renderer.render()
        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco import viewer

                try:
                    self._viewer = viewer.launch_passive(self.model, self.data)
                except RuntimeError as exc:
                    if sys.platform == "darwin" and "mjpython" in str(exc):
                        raise RuntimeError("Use mjpython for the MuJoCo viewer on macOS") from exc
                    raise
                self._viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                self._viewer.cam.fixedcamid = self.model.camera("main_camera").id
            if self._viewer.is_running():
                self._viewer.sync()
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            if self._viewer.is_running():
                self._viewer.close()
            self._viewer = None
