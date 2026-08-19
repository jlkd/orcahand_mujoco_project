"""Compose the Panda arm, official ORCA Hand, table, and grasp object."""

from __future__ import annotations

from pathlib import Path

import mujoco


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PANDA_MODEL = (
    PROJECT_ROOT
    / "third_party"
    / "mujoco_menagerie"
    / "franka_emika_panda"
    / "panda_nohand.xml"
)
ORCA_ATTACHMENT_MODEL = PROJECT_ROOT / "assets" / "orca_right_attachment.xml"
TABLE_SCENE = PROJECT_ROOT / "assets" / "scene_arm_table_grasp.xml"
PHYSICAL_GRASP_SCENE = PROJECT_ROOT / "assets" / "scene_arm_physical_grasp.xml"
OPENARM_PEDESTAL = (
    PROJECT_ROOT / "third_party" / "openarm_mujoco" / "v2" / "openarm_pedestal.xml"
)


def build_arm_hand_model(scene_path: str | Path = TABLE_SCENE) -> mujoco.MjModel:
    """Build one model by attaching the ORCA subtree to the Panda flange.

    MuJoCo's MjSpec attachment API copies the complete kinematic subtree plus
    its actuators, defaults, contact exclusions, and referenced mesh assets.
    This keeps both downloaded upstream descriptions unmodified.
    """

    scene_path = Path(scene_path)
    for path in (PANDA_MODEL, ORCA_ATTACHMENT_MODEL, scene_path):
        if not path.exists():
            raise FileNotFoundError(f"Required model file is missing: {path}")

    panda = mujoco.MjSpec.from_file(str(PANDA_MODEL))
    orca = mujoco.MjSpec.from_file(str(ORCA_ATTACHMENT_MODEL))
    attachment_site = panda.site("attachment_site")
    if attachment_site is None:
        raise ValueError("Panda model does not define attachment_site")
    panda.attach(orca, site=attachment_site, prefix="", suffix="")

    scene = mujoco.MjSpec.from_file(str(scene_path))
    arm_frame = scene.worldbody.add_frame(name="arm_base_frame")
    scene.attach(panda, frame=arm_frame, prefix="", suffix="")
    return scene.compile()


def build_openarm_hand_model(
    scene_path: str | Path = PHYSICAL_GRASP_SCENE,
) -> mujoco.MjModel:
    """Attach ORCA to the official OpenArm v2 right wrist.

    The upstream pedestal is bimanual and includes parallel grippers.  This
    composition keeps the right seven-DoF arm, removes both stock gripper
    fingers and the unused left arm, and attaches the unmodified ORCA subtree
    at OpenArm's documented right end-effector control site.
    """

    scene_path = Path(scene_path)
    for path in (OPENARM_PEDESTAL, ORCA_ATTACHMENT_MODEL, scene_path):
        if not path.exists():
            raise FileNotFoundError(f"Required model file is missing: {path}")

    openarm = mujoco.MjSpec.from_file(str(OPENARM_PEDESTAL))
    for name, rgba in (
        ("white", [1.0, 1.0, 1.0, 1.0]),
        ("invisible", [1.0, 1.0, 1.0, 0.0]),
    ):
        material = openarm.add_material(name=name)
        material.rgba = rgba

    unused_actuators = (
        "right_finger1_ctrl",
        "left_joint1_ctrl",
        "left_joint2_ctrl",
        "left_joint3_ctrl",
        "left_joint4_ctrl",
        "left_joint5_ctrl",
        "left_joint6_ctrl",
        "left_joint7_ctrl",
        "left_finger1_ctrl",
    )
    for name in unused_actuators:
        actuator = openarm.actuator(name)
        if actuator is not None:
            openarm.delete(actuator)
    for name in (
        "openarm_right_ee_inner_finger",
        "openarm_right_ee_outer_finger",
        "openarm_left_base_link",
    ):
        body = openarm.body(name)
        if body is not None:
            openarm.delete(body)

    orca = mujoco.MjSpec.from_file(str(ORCA_ATTACHMENT_MODEL))
    attachment_site = openarm.site("right_ee_control_point")
    if attachment_site is None:
        raise ValueError("OpenArm v2 model does not define right_ee_control_point")
    openarm.attach(orca, site=attachment_site, prefix="", suffix="")
    # ORCA's description includes a forearm/tower volume behind the wrist.
    # A 120 mm adapter along OpenArm's tool axis keeps that volume clear of
    # link 5 while preserving the documented end-effector attachment frame.
    orca_mount = openarm.body("orca_mount")
    if orca_mount is None:
        raise ValueError("Attached ORCA model does not define orca_mount")
    orca_mount.pos = [0.0, -0.12, 0.0]

    scene = mujoco.MjSpec.from_file(str(scene_path))
    frame = scene.worldbody.add_frame(name="openarm_base_frame")
    scene.attach(openarm, frame=frame, prefix="", suffix="")
    return scene.compile()


def save_composed_xml(path: str | Path) -> Path:
    """Save a flattened, inspectable MJCF copy of the composed model."""

    output = Path(path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    panda = mujoco.MjSpec.from_file(str(PANDA_MODEL))
    orca = mujoco.MjSpec.from_file(str(ORCA_ATTACHMENT_MODEL))
    panda.attach(orca, site=panda.site("attachment_site"), prefix="", suffix="")
    scene = mujoco.MjSpec.from_file(str(TABLE_SCENE))
    frame = scene.worldbody.add_frame(name="arm_base_frame")
    scene.attach(panda, frame=frame, prefix="", suffix="")
    scene.to_file(str(output))
    return output
