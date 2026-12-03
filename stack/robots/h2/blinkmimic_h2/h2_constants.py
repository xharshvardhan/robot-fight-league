"""Unitree H2 (29 joints, head locked) for the BlinkMimic tracker. Lives in a BlinkMimic checkout as
src/blinkmimic/h2/h2_constants.py, with robots/h2/{h2.xml,meshes} copied to data/h2_description/.

Torque limits are the URDF's. ASSUMPTION: Unitree publishes no reflected motor inertia for H2, so the armature of each
joint is set in proportion to its torque limit, at the G1's ratio (1.5e-4 kg m^2 per N m). Gains then follow the G1
recipe: 10 Hz natural frequency on the armature, damping ratio 2, action scale 0.25 * effort / stiffness.
"""

from __future__ import annotations

import os

import mujoco
import numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from blinkmimic.dr import DomainRandCfg
from blinkmimic.robot import MotionArrays, RobotSpec

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MJCF_PATH = os.path.join(REPO, "data", "h2_description", "h2.xml")
MOTION_DIR = os.path.join(REPO, "data", "cmu_h2")

NATURAL_FREQ = 10 * 2.0 * 3.1415926535
DAMPING_RATIO = 2.0
ARMATURE_PER_NM = 1.5e-4
STIFF = float(os.environ.get("BM_STIFF") or 1.0)        # "fight-spec": multiplies every joint's stiffness

LEG = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_roll", "ankle_pitch"]
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
JOINT_NAMES = ([f"left_{j}_joint" for j in LEG] + [f"right_{j}_joint" for j in LEG] + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
               + [f"left_{j}_joint" for j in ARM] + [f"right_{j}_joint" for j in ARM])
TRACKED_BODIES = [
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_pitch_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_pitch_link", "torso_link",
    "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
]  # fmt: skip
EFFORT = {"hip_pitch": 360.0, "hip_roll": 360.0, "hip_yaw": 360.0, "knee": 360.0, "ankle_roll": 19.0, "ankle_pitch": 66.88,
          "waist_yaw": 120.0, "waist_roll": 180.0, "waist_pitch": 180.0, "shoulder_pitch": 130.0, "shoulder_roll": 60.0,
          "shoulder_yaw": 60.0, "elbow": 60.0, "wrist_roll": 60.0, "wrist_pitch": 10.0, "wrist_yaw": 10.0}


def motor_of(joint_name: str) -> tuple[float, float]:
    effort = EFFORT[joint_name.replace("left_", "").replace("right_", "").replace("_joint", "")]
    return effort, ARMATURE_PER_NM * effort


def _kp(arm):
    return STIFF * arm * NATURAL_FREQ**2


def _kd(arm):
    return STIFF**0.5 * 2.0 * DAMPING_RATIO * arm * NATURAL_FREQ


DEFAULT_JOINT_POS = {
    ".*_hip_pitch_joint": -0.312,
    ".*_knee_joint": 0.669,
    ".*_ankle_pitch_joint": -0.363,
    ".*_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
}


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(MJCF_PATH)
    for geom in spec.geoms:                                  # collision geoms touch the ground only; no self-collision
        if geom.contype or geom.conaffinity:
            geom.contype, geom.conaffinity = 0, 1
    return spec


def _actuators() -> tuple[BuiltinPositionActuatorCfg, ...]:
    return tuple(BuiltinPositionActuatorCfg(target_names_expr=(n,), stiffness=_kp(motor_of(n)[1]), damping=_kd(motor_of(n)[1]),
                                            effort_limit=motor_of(n)[0], armature=motor_of(n)[1]) for n in JOINT_NAMES)


def get_robot_cfg() -> EntityCfg:
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0), joint_pos=DEFAULT_JOINT_POS, joint_vel={".*": 0.0}),
        spec_fn=get_spec,
        articulation=EntityArticulationInfoCfg(actuators=_actuators(), soft_joint_pos_limit_factor=0.9),
    )


def load_csv(path: str) -> MotionArrays:
    """30 fps rows of root position, root quaternion (xyzw), 29 joint angles (motions/retarget.py with ROBOT=h2)."""
    raw = np.loadtxt(path, delimiter=",")
    return raw[:, :3], np.concatenate((raw[:, 6:7], raw[:, 3:6]), -1), raw[:, 7:36], 30.0


SPEC = RobotSpec(
    name="h2",
    mjcf_path=MJCF_PATH,
    joint_names=tuple(JOINT_NAMES),
    tracked_bodies=tuple(TRACKED_BODIES),
    default_joint_pos=DEFAULT_JOINT_POS,
    action_scale={n: 0.25 * motor_of(n)[0] / _kp(motor_of(n)[1]) for n in JOINT_NAMES},
    com_body="torso_link",
    com_range=((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05)),
    robot_cfg=get_robot_cfg,
    motion_dir=MOTION_DIR,
    motion_glob="*.csv",
    load_motion=load_csv,
    **({"dr": DomainRandCfg(push_interval_s=(1.0, 3.0), push_velocity=(float(os.environ["BM_PUSH"]),) * 2 + (0.2, 0.52, 0.52, 0.78))} if os.environ.get("BM_PUSH") else {}),
)
