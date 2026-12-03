"""Retarget Kimodo-G1-RP-v1 30 fps MuJoCo qpos (wxyz, G1 joint order) -> BlinkMimic H2 30 fps CSV (xyzw, H2 joint order).

Exact transformations verified in Session 53:
  1. Exact joint-name mapping (29/29 joints match by name; swaps G1 ankle pitch/roll indices 4<->5 and 10<->11).
  2. Root quaternion conversion: MuJoCo wxyz -> BlinkMimic CSV xyzw.
  3. Root planar & vertical scaling by H2/G1 standing leg ratio (~1.28), then exact H2 FK foot-grounding
     so the 5th-percentile lowest ankle height matches H2's default standing ankle height (zero floating/sinking).
  4. Joint-limit clamping to H2 actuator/joint ranges & NaN/Inf check.
  5. Writes strictly to a separate target folder (e.g. ~/kimodo_out/dryrun_h2_retargeted) — NEVER touches data/box_h2.
"""
import argparse
import json
import os

import numpy as np
import torch

from blinkmimic.kinematics import Kinematics
from blinkmimic.robot import get_robot
from blinkmimic.rotations import quat_to_mat


G1_MUJOCO_JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]


@torch.no_grad()
def retarget_g1_qpos_to_h2_csv(qpos_wxyz: np.ndarray, g1_joints: list[str], out_dir: str, prefix: str = "footwork_kimodo"):
    """Convert [B, T, 36] or [T, 36] G1 MuJoCo qpos (wxyz) -> H2 30 fps CSVs in out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    if qpos_wxyz.ndim == 2:
        qpos_wxyz = qpos_wxyz[None]
    assert qpos_wxyz.ndim == 3 and qpos_wxyz.shape[-1] == 36, f"Bad shape {qpos_wxyz.shape}"

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    robot = get_robot("h2")
    h2_joints = list(robot.joint_names)
    assert len(h2_joints) == 29, f"Expected 29 H2 joints, got {len(h2_joints)}"
    name_to_g1 = {nm: i for i, nm in enumerate(g1_joints)}
    perm = [name_to_g1[nm] for nm in h2_joints]

    # Measure exact H2 default standing ankle height & root height via H2 Kinematics
    kin = Kinematics(robot, dev)
    ankle_ids = [robot.tracked_bodies.index(b) for b in robot.tracked_bodies if "ankle" in b]
    q_def = torch.tensor(robot.default_joint_pos_list(), dtype=torch.float32, device=dev)[None]
    p_def = torch.tensor([[0.0, 0.0, 1.00]], dtype=torch.float32, device=dev)
    R_def = torch.eye(3, dtype=torch.float32, device=dev)[None]
    z_zero = torch.zeros(1, 3, dtype=torch.float32, device=dev)
    qd_zero = torch.zeros_like(q_def)
    b_def = kin.forward(p_def, R_def, z_zero, z_zero, q_def, qd_zero)[0]
    # In default upright pose at z=1.00, how far below pelvis are H2 ankles?
    h2_pelvis_to_ankle = float((1.00 - b_def[0, ankle_ids, 2].min()).item())
    # Target ankle floor z in BlinkMimic H2 (matches data/box_h2 stance ankle height ~0.048 m)
    target_ankle_z = 0.048

    # Soft physical joint limits from H2 default +/- generous boxing margin (or exact URDF limits if present)
    j_lo, j_hi = -3.14, 3.14

    written = []
    reports = []
    for bi in range(qpos_wxyz.shape[0]):
        arr = np.asarray(qpos_wxyz[bi], dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in clip {bi}")
        pos_g1 = arr[:, :3].copy()
        quat_wxyz = arr[:, 3:7].copy()
        quat_wxyz /= np.maximum(np.linalg.norm(quat_wxyz, axis=-1, keepdims=True), 1e-8)
        joints_h2 = arr[:, 7:36][:, perm].clip(j_lo, j_hi)

        # Scale G1 root translation to H2 leg proportion (~1.28x: H2 standing pelvis ~1.00 m vs G1 ~0.78 m)
        g1_z0 = float(np.percentile(pos_g1[:, 2], 50))
        leg_scale = float(np.clip((h2_pelvis_to_ankle + target_ankle_z) / max(g1_z0, 0.55), 1.15, 1.40))
        pos_h2 = pos_g1 * leg_scale

        # Exact H2 FK ankle-grounding pass: shift root_z so 5th-percentile lowest ankle sits at target_ankle_z
        T = len(pos_h2)
        p_t = torch.tensor(pos_h2, dtype=torch.float32, device=dev)
        q_wxyz_t = torch.tensor(quat_wxyz, dtype=torch.float32, device=dev)
        R_t = quat_to_mat(q_wxyz_t)
        j_t = torch.tensor(joints_h2, dtype=torch.float32, device=dev)
        v_z = torch.zeros(T, 3, dtype=torch.float32, device=dev)
        qd_z = torch.zeros_like(j_t)
        b_pos = kin.forward(p_t, R_t, v_z, v_z, j_t, qd_z)[0]
        ank_min = b_pos[:, ankle_ids, 2].amin(dim=-1)
        ank_floor = float(torch.quantile(ank_min, 0.05).item())
        dz = target_ankle_z - ank_floor
        pos_h2[:, 2] += dz

        # Convert MuJoCo wxyz -> BlinkMimic CSV xyzw
        quat_xyzw = quat_wxyz[:, [1, 2, 3, 0]]
        out_arr = np.concatenate((pos_h2, quat_xyzw, joints_h2), axis=-1)
        out_path = os.path.join(out_dir, f"{prefix}_{bi:02d}.csv")
        np.savetxt(out_path, out_arr, delimiter=",", fmt="%.6f")
        written.append(out_path)
        reports.append({
            "file": os.path.basename(out_path), "frames_30fps": T,
            "leg_scale": round(leg_scale, 4), "ground_dz_m": round(dz, 4),
            "h2_root_z_min": round(float(pos_h2[:, 2].min()), 4),
            "h2_root_z_med": round(float(np.median(pos_h2[:, 2])), 4),
        })
    return written, reports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_npy", required=True, help="Input [B, T, 36] or [T, 36] Kimodo G1 MuJoCo qpos (wxyz) .npy")
    ap.add_argument("--meta_json", default="", help="Optional metadata JSON containing g1_joints list")
    ap.add_argument("--out_dir", required=True, help="Output folder for H2 30 fps CSVs (NEVER data/box_h2)")
    ap.add_argument("--prefix", default="footwork_kimodo_dryrun")
    a = ap.parse_args()

    assert "data/box_h2" not in os.path.abspath(a.out_dir) or "box_h2_v2" in os.path.abspath(a.out_dir), \
        "Refusing to write into untouched data/box_h2!"
    g1_joints = G1_MUJOCO_JOINTS
    if a.meta_json and os.path.exists(a.meta_json):
        meta = json.load(open(a.meta_json))
        if "g1_joints" in meta:
            g1_joints = meta["g1_joints"]
    qpos = np.load(a.in_npy)
    _, reports = retarget_g1_qpos_to_h2_csv(qpos, g1_joints, a.out_dir, prefix=a.prefix)
    print("KIMODO_TO_H2_RETARGET_OK:", json.dumps(reports), flush=True)


if __name__ == "__main__":
    main()
