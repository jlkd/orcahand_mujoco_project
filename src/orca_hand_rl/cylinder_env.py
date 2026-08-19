"""Cylinder grasp-and-hold task for the ORCA Hand."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CYLINDER_SCENE = PROJECT_ROOT / "assets" / "scene_right_cylinder_grasp.xml"


class OrcaHandCylinderGraspEnv(gym.Env[np.ndarray, np.ndarray]):
    """Close the 17-DoF right hand around a cylinder and hold it.

    The hand is fixed in the official v2 palm-up pose. The cylinder begins just
    above the palm. Dense rewards encourage a stable multi-body grasp, while a
    grasp-pose prior makes the first curriculum stage tractable on CPU.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        render_mode: str | None = None,
        *,
        max_episode_steps: int = 200,
        required_hold_steps: int = 30,
        position_jitter: float = 0.003,
        hand_reset_noise: float = 0.02,
        frame_skip: int = 5,
    ) -> None:
        super().__init__()
        if render_mode not in {None, "human", "rgb_array"}:
            raise ValueError(f"Unsupported render_mode: {render_mode}")
        if not CYLINDER_SCENE.exists():
            raise FileNotFoundError(f"Cylinder scene not found: {CYLINDER_SCENE}")

        self.render_mode = render_mode
        self.max_episode_steps = int(max_episode_steps)
        self.required_hold_steps = int(required_hold_steps)
        self.position_jitter = float(position_jitter)
        self.hand_reset_noise = float(hand_reset_noise)
        self.frame_skip = int(frame_skip)

        self.model = mujoco.MjModel.from_xml_path(str(CYLINDER_SCENE))
        self.data = mujoco.MjData(self.model)
        self._renderer: mujoco.Renderer | None = None
        self._viewer: Any | None = None

        self._cylinder_body_id = self.model.body("task_cylinder").id
        self._cylinder_geom_id = self.model.geom("task_cylinder_geom").id
        cylinder_joint_id = self.model.joint("cylinder_freejoint").id
        self._cylinder_qpos_adr = int(self.model.jnt_qposadr[cylinder_joint_id])
        self._cylinder_qvel_adr = int(self.model.jnt_dofadr[cylinder_joint_id])
        self._target_site_id = self.model.site("cylinder_hold_target").id

        self._ctrl_low = self.model.actuator_ctrlrange[:, 0].astype(np.float32)
        self._ctrl_high = self.model.actuator_ctrlrange[:, 1].astype(np.float32)
        self._ctrl_span = self._ctrl_high - self._ctrl_low
        self._actuator_qpos_indices = self._resolve_actuator_qpos_indices()
        self.grasp_target_ctrl = self._make_grasp_target_ctrl()
        self.grasp_target_action = self._ctrl_to_normalized(self.grasp_target_ctrl)
        self._flex_actuator_ids = np.array(
            [
                i
                for i in range(self.model.nu)
                if self.model.actuator(i).name.endswith("-mcp_actuator")
                or self.model.actuator(i).name.endswith("-pip_actuator")
            ],
            dtype=np.int32,
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.model.nu,),
            dtype=np.float32,
        )
        self._last_action = np.zeros(self.model.nu, dtype=np.float32)
        self._elapsed_steps = 0
        self._hold_steps = 0
        self._last_contact_count = 0

        mujoco.mj_forward(self.model, self.data)
        self._default_cylinder_pos = self.data.qpos[
            self._cylinder_qpos_adr : self._cylinder_qpos_adr + 3
        ].copy()
        self._default_cylinder_quat = self.data.qpos[
            self._cylinder_qpos_adr + 3 : self._cylinder_qpos_adr + 7
        ].copy()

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
                raise ValueError("Cylinder task only supports hinge-joint actuators")
            indices[actuator_id] = int(self.model.jnt_qposadr[joint_id])
        return indices

    def _make_grasp_target_ctrl(self) -> np.ndarray:
        target = np.zeros(self.model.nu, dtype=np.float32)
        for actuator_id in range(self.model.nu):
            name = self.model.actuator(actuator_id).name
            if name.endswith("-mcp_actuator"):
                target[actuator_id] = 1.05
            elif name.endswith("-pip_actuator"):
                target[actuator_id] = 1.15
            elif name == "right_t-cmc_actuator":
                target[actuator_id] = 0.15
            elif name == "right_t-abd_actuator":
                target[actuator_id] = 0.25
            else:
                target[actuator_id] = 0.0
        return np.clip(target, self._ctrl_low, self._ctrl_high)

    def _ctrl_to_normalized(self, ctrl: np.ndarray) -> np.ndarray:
        # Preserve the hand's natural semantics: normalized zero is the
        # physical zero/open-hand command, even though actuator ranges are
        # asymmetric around zero.
        return np.clip(
            np.where(
                ctrl >= 0.0,
                ctrl / self._ctrl_high,
                ctrl / (-self._ctrl_low),
            ),
            -1.0,
            1.0,
        ).astype(np.float32)

    def _normalized_to_ctrl(self, action: np.ndarray) -> np.ndarray:
        return np.where(
            action >= 0.0,
            action * self._ctrl_high,
            action * (-self._ctrl_low),
        ).astype(np.float32)

    def _cylinder_pos(self) -> np.ndarray:
        return self.data.qpos[
            self._cylinder_qpos_adr : self._cylinder_qpos_adr + 3
        ].copy()

    def _cylinder_quat(self) -> np.ndarray:
        return self.data.qpos[
            self._cylinder_qpos_adr + 3 : self._cylinder_qpos_adr + 7
        ].copy()

    def _cylinder_qvel(self) -> np.ndarray:
        return self.data.qvel[
            self._cylinder_qvel_adr : self._cylinder_qvel_adr + 6
        ].copy()

    def _target_pos(self) -> np.ndarray:
        return self.data.site_xpos[self._target_site_id].copy()

    def _contacting_hand_bodies(self) -> set[int]:
        body_ids: set[int] = set()
        for contact in self.data.contact:
            other_geom = None
            if int(contact.geom1) == self._cylinder_geom_id:
                other_geom = int(contact.geom2)
            elif int(contact.geom2) == self._cylinder_geom_id:
                other_geom = int(contact.geom1)
            if other_geom is None:
                continue
            body_id = int(self.model.geom_bodyid[other_geom])
            if body_id not in {0, self._cylinder_body_id}:
                body_ids.add(body_id)
        return body_ids

    def _distance_to_target(self) -> float:
        return float(np.linalg.norm(self._cylinder_pos() - self._target_pos()))

    def _action_prior_error(self) -> float:
        return float(np.mean(np.abs(self._last_action - self.grasp_target_action)) / 2.0)

    def _action_prior_score(self) -> float:
        mean_squared_error = float(
            np.mean(np.square(self._last_action - self.grasp_target_action))
        )
        return float(np.exp(-6.0 * mean_squared_error))

    def _closure_score(self) -> float:
        qpos = self.data.qpos[self._actuator_qpos_indices[self._flex_actuator_ids]]
        target = self.grasp_target_ctrl[self._flex_actuator_ids]
        return float(np.mean(np.clip(qpos / target, 0.0, 1.0)))

    def _cylinder_dropped(self) -> bool:
        pos = self._cylinder_pos()
        return bool(pos[2] < 0.08 or np.linalg.norm(pos[:2] - self._target_pos()[:2]) > 0.28)

    def _instant_hold_condition(self) -> bool:
        linear_speed = float(np.linalg.norm(self._cylinder_qvel()[:3]))
        return bool(
            self._last_contact_count >= 2
            and self._closure_score() >= 0.55
            and self._cylinder_pos()[2] > 0.14
            and self._distance_to_target() < 0.06
            and linear_speed < 0.5
        )

    def _is_success(self) -> bool:
        return self._hold_steps >= self.required_hold_steps

    def _get_obs(self) -> np.ndarray:
        relative_pos = self._cylinder_pos() - self._target_pos()
        task_state = np.array(
            [
                self._last_contact_count / 4.0,
                self._hold_steps / max(self.required_hold_steps, 1),
                self._closure_score(),
            ],
            dtype=np.float64,
        )
        return np.concatenate(
            [
                self.data.qpos.copy(),
                self.data.qvel.copy(),
                relative_pos,
                task_state,
            ]
        )

    def _get_reward(self) -> float:
        distance = self._distance_to_target()
        pos = self._cylinder_pos()
        qvel = self._cylinder_qvel()

        position_score = float(np.exp(-20.0 * distance))
        height_score = float(np.clip((pos[2] - 0.08) / 0.107, 0.0, 1.0))
        contact_score = min(self._last_contact_count, 3) / 3.0
        stability_score = float(
            np.exp(-2.0 * np.linalg.norm(qvel[:3]) - 0.05 * np.linalg.norm(qvel[3:]))
        )
        action_prior_score = self._action_prior_score()
        closure_score = self._closure_score()

        reward = (
            0.05 * position_score
            + 0.05 * height_score
            + 0.10 * contact_score
            + 0.05 * stability_score
            + 0.55 * action_prior_score
            + 0.20 * closure_score
        )
        if self._is_success():
            reward += 2.0
        if self._cylinder_dropped():
            reward -= 2.0
        return float(reward)

    def _get_info(self) -> dict[str, Any]:
        qvel = self._cylinder_qvel()
        return {
            "cylinder_pos": self._cylinder_pos(),
            "cylinder_quat": self._cylinder_quat(),
            "distance_to_target": self._distance_to_target(),
            "linear_speed": float(np.linalg.norm(qvel[:3])),
            "angular_speed": float(np.linalg.norm(qvel[3:])),
            "contact_count": self._last_contact_count,
            "hold_steps": self._hold_steps,
            "action_prior_error": self._action_prior_error(),
            "action_prior_score": self._action_prior_score(),
            "closure_score": self._closure_score(),
            "is_success": self._is_success(),
            "dropped": self._cylinder_dropped(),
            "elapsed_steps": self._elapsed_steps,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self._elapsed_steps = 0
        self._hold_steps = 0
        self._last_contact_count = 0
        self._last_action[:] = 0.0
        options = {} if options is None else dict(options)

        hand_qpos = self.model.qpos0[: self._cylinder_qpos_adr].copy()
        hand_noise = float(options.get("hand_reset_noise", self.hand_reset_noise))
        if hand_noise > 0:
            noise = self.np_random.uniform(
                -hand_noise * self._ctrl_span,
                hand_noise * self._ctrl_span,
            )
            hand_qpos[self._actuator_qpos_indices] = np.clip(
                hand_qpos[self._actuator_qpos_indices] + noise,
                self._ctrl_low,
                self._ctrl_high,
            )

        cylinder_pos = np.asarray(
            options.get("cylinder_pos", self._default_cylinder_pos), dtype=np.float64
        ).copy()
        jitter = float(options.get("position_jitter", self.position_jitter))
        if jitter > 0:
            cylinder_pos[:2] += self.np_random.uniform(-jitter, jitter, size=2)
        cylinder_quat = np.asarray(
            options.get("cylinder_quat", self._default_cylinder_quat), dtype=np.float64
        )

        self.data.qpos[: self._cylinder_qpos_adr] = hand_qpos
        self.data.qpos[
            self._cylinder_qpos_adr : self._cylinder_qpos_adr + 3
        ] = cylinder_pos
        self.data.qpos[
            self._cylinder_qpos_adr + 3 : self._cylinder_qpos_adr + 7
        ] = cylinder_quat / np.linalg.norm(cylinder_quat)
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = self.data.qpos[self._actuator_qpos_indices]
        mujoco.mj_forward(self.model, self.data)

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
        self.data.ctrl[:] = self._normalized_to_ctrl(self._last_action)
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        self._elapsed_steps += 1
        self._last_contact_count = len(self._contacting_hand_bodies())

        if self._instant_hold_condition():
            self._hold_steps += 1
        else:
            self._hold_steps = max(0, self._hold_steps - 2)

        terminated = self._is_success() or self._cylinder_dropped()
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
            self._renderer.update_scene(self.data)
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
                mujoco.mjv_defaultFreeCamera(self.model, self._viewer.cam)
            self._viewer.sync()
        return None

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
