import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from orca_hand_rl import (
    ArmOrcaPhysicalGraspEnv,
    ArmOrcaRightSidePhysicalGraspEnv,
    ArmOrcaRightSideResidualPhysicalGraspEnv,
    ArmOrcaResidualPhysicalGraspEnv,
    ArmOrcaTableGraspEnv,
    OpenArmOrcaResidualPhysicalGraspEnv,
    OrcaHandCylinderGraspEnv,
)
from orca_hand_rl.envs import NormalizedActionWrapper, OrcaHandPoseReachEnv, make_env
from orca_hand_rl.arm_model import build_openarm_hand_model


def test_pose_env_passes_checker_and_steps() -> None:
    env = OrcaHandPoseReachEnv(max_episode_steps=5)
    try:
        check_env(env, warn=True)
        obs, info = env.reset(seed=7)
        assert obs.shape == (51,)
        assert env.action_space.shape == (17,)
        assert np.all(env.action_space.low == -1.0)
        assert np.all(env.action_space.high == 1.0)
        assert info["pose_error"] > env.success_tolerance

        for _ in range(5):
            obs, reward, terminated, truncated, info = env.step(
                env.action_space.sample()
            )
        assert truncated or terminated
        assert np.isfinite(reward)
    finally:
        env.close()


def test_target_controller_solves_pose_task() -> None:
    env = OrcaHandPoseReachEnv(max_episode_steps=100)
    try:
        env.reset(seed=1)
        for _ in range(100):
            _, _, terminated, truncated, info = env.step(env.target_action)
            if terminated or truncated:
                break
        assert info["is_success"]
        assert terminated
    finally:
        env.close()


def test_cube_factory_normalizes_actions() -> None:
    env = make_env("cube")
    try:
        assert isinstance(env, NormalizedActionWrapper)
        check_env(env, warn=True)
        obs, info = env.reset(seed=0)
        obs, reward, terminated, truncated, info = env.step(
            np.zeros(17, dtype=np.float32)
        )
        assert obs.shape == (51,)
        assert np.isfinite(reward)
    finally:
        env.close()


def test_cylinder_env_passes_checker() -> None:
    env = OrcaHandCylinderGraspEnv(
        max_episode_steps=20,
        position_jitter=0.0,
        hand_reset_noise=0.0,
    )
    try:
        check_env(env, warn=True)
        obs, info = env.reset(seed=0)
        assert obs.shape == (53,)
        assert env.action_space.shape == (17,)
        assert info["contact_count"] == 0
        assert not info["is_success"]
    finally:
        env.close()


def test_scripted_cylinder_grasp_succeeds() -> None:
    env = OrcaHandCylinderGraspEnv(
        max_episode_steps=100,
        position_jitter=0.0,
        hand_reset_noise=0.0,
    )
    try:
        env.reset(seed=0)
        for _ in range(100):
            _, _, terminated, truncated, info = env.step(env.grasp_target_action)
            if terminated or truncated:
                break
        assert terminated
        assert info["is_success"]
        assert not info["dropped"]
        assert info["contact_count"] >= 2
    finally:
        env.close()


def test_open_hand_does_not_count_as_cylinder_grasp() -> None:
    env = OrcaHandCylinderGraspEnv(
        max_episode_steps=100,
        position_jitter=0.0,
        hand_reset_noise=0.0,
    )
    try:
        env.reset(seed=0)
        zero_action = np.zeros(17, dtype=np.float32)
        for _ in range(100):
            _, _, terminated, truncated, info = env.step(zero_action)
            if terminated or truncated:
                break
        assert not info["is_success"]
        assert info["dropped"]
    finally:
        env.close()


def test_arm_grasp_env_composes_arm_and_hand() -> None:
    env = ArmOrcaTableGraspEnv(
        max_episode_steps=5,
        object_jitter=0.0,
    )
    try:
        check_env(env, warn=True)
        obs, info = env.reset(seed=0)
        assert obs.shape == (31,)
        assert env.action_space.shape == (8,)
        assert env.model.nu == 24
        assert env.model.nv == 30
        assert not info["assisted_grasp"]
    finally:
        env.close()


def test_arm_expert_reaches_grasps_and_lifts() -> None:
    env = ArmOrcaTableGraspEnv(
        max_episode_steps=100,
        object_jitter=0.0,
    )
    try:
        env.reset(seed=0)
        for _ in range(100):
            _, _, terminated, truncated, info = env.step(env.expert_action())
            if terminated or truncated:
                break
        assert terminated
        assert info["is_success"]
        assert info["assisted_grasp"]
        assert info["contact_count"] >= 1
        assert info["object_height"] > env.TABLE_TOP_Z + 0.09
    finally:
        env.close()


def test_physical_arm_grasp_has_real_joint_ranges_and_no_weld() -> None:
    env = ArmOrcaPhysicalGraspEnv(max_episode_steps=800)
    try:
        obs, info = env.reset(seed=0)
        assert obs.shape == (43,)
        assert env.model.neq == 0
        assert not info["assisted_grasp"]
        assert not info["weld_active"]
        index_mcp = env.model.joint("right_i-mcp").id
        assert env.model.jnt_range[index_mcp, 1] > 1.7
    finally:
        env.close()


def test_physical_arm_expert_grasps_and_lifts_without_assist() -> None:
    env = ArmOrcaPhysicalGraspEnv(max_episode_steps=800)
    try:
        env.reset(seed=0)
        for _ in range(env.max_episode_steps):
            _, _, terminated, truncated, info = env.step(env.expert_action())
            if terminated or truncated:
                break
        assert terminated
        assert info["is_success"]
        assert not info["assisted_grasp"]
        assert not info["weld_active"]
        assert info["contact_count"] >= 3
        assert info["physical_closure"] >= 0.55
        assert info["object_height"] >= env.SUCCESS_HEIGHT
    finally:
        env.close()


def test_zero_residual_preserves_physical_grasp() -> None:
    env = ArmOrcaResidualPhysicalGraspEnv(max_episode_steps=800)
    try:
        env.reset(seed=0)
        for _ in range(env.max_episode_steps):
            _, _, terminated, truncated, info = env.step(
                np.zeros(8, dtype=np.float32)
            )
            if terminated or truncated:
                break
        assert terminated
        assert info["is_success"]
        assert info["control_mode"] == "residual_motion_prior"
        assert info["residual_action_norm"] == 0.0
        assert info["contact_count"] >= 3
        assert not info["weld_active"]
    finally:
        env.close()


def test_right_side_expert_physically_grasps_and_lifts() -> None:
    env = ArmOrcaRightSidePhysicalGraspEnv()
    try:
        env.reset(seed=0)
        margins = []
        for _ in range(env.max_episode_steps):
            _, _, terminated, truncated, info = env.step(env.expert_action())
            margins.append(info["robot_right_margin"])
            if terminated or truncated:
                break
        assert terminated
        assert info["is_success"]
        assert info["grasp_side"] == "robot_right"
        assert info["pose_source"] == "manual_actuator_reference"
        assert np.allclose(env.ARM_APPROACH, [-0.55, 0.652, 0.145, -0.985, -1.71, 2.53, -0.695])
        assert info["robot_right_margin"] >= env.MIN_ROBOT_RIGHT_MARGIN
        assert info["contact_count"] >= 3
        assert min(margins) >= env.MIN_ROBOT_RIGHT_MARGIN
        assert info["physical_closure"] >= 0.55
        assert info["object_height"] >= env.SUCCESS_HEIGHT
        assert not info["assisted_grasp"]
        assert not info["weld_active"]
    finally:
        env.close()


def test_zero_residual_preserves_right_side_grasp() -> None:
    env = ArmOrcaRightSideResidualPhysicalGraspEnv()
    try:
        env.reset(seed=0)
        margins = []
        for _ in range(env.max_episode_steps):
            _, _, terminated, truncated, info = env.step(
                np.zeros(8, dtype=np.float32)
            )
            margins.append(info["robot_right_margin"])
            if terminated or truncated:
                break
        assert terminated
        assert info["is_success"]
        assert info["control_mode"] == "right_side_residual_motion_prior"
        assert info["residual_action_norm"] == 0.0
        assert info["contact_count"] >= 3
        assert min(margins) >= env.MIN_ROBOT_RIGHT_MARGIN
        assert not info["weld_active"]
    finally:
        env.close()


def test_official_openarm_orca_composition() -> None:
    model = build_openarm_hand_model()
    assert model.nu == 24
    assert model.nv == 30
    assert model.neq == 0
    assert model.actuator(0).name == "right_joint1_ctrl"
    assert model.actuator(7).name == "right_wrist_actuator"
    index_mcp = model.joint("right_i-mcp").id
    assert model.jnt_range[index_mcp, 1] > 1.7


def test_openarm_zero_residual_physically_grasps_from_robot_right() -> None:
    env = OpenArmOrcaResidualPhysicalGraspEnv(object_jitter=0.0)
    try:
        env.reset(seed=0)
        for _ in range(env.max_episode_steps):
            _, _, terminated, truncated, info = env.step(
                np.zeros(8, dtype=np.float32)
            )
            if terminated or truncated:
                break
        assert terminated
        assert info["is_success"]
        assert info["arm_model"] == "openarm_v2_right"
        assert info["hand_model"] == "orca_right_v2"
        assert info["grasp_side"] == "robot_right"
        assert info["robot_right_margin"] >= env.MIN_ROBOT_RIGHT_MARGIN
        assert info["contact_count"] >= 3
        assert info["physical_closure"] >= 0.55
        assert info["object_height"] >= env.SUCCESS_HEIGHT
        assert env.model.nu == 24
        assert env.model.neq == 0
        assert not info["weld_active"]
    finally:
        env.close()


def test_unknown_task_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown task"):
        make_env("not-a-task")
