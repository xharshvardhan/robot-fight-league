"""Automatic 16-move kinematic labeler for 0.4 s windows in data/box_h2.

Shared between offline MotionLib labeling and online zero-RL body evaluation so
training labels and body-eval pass marks use the exact same kinematic definitions.

Audit CLI (runs in seconds without MuJoCo):
  PYTHONPATH=src:tools_s ROBOT=h2 python tools_s/label_moves.py --motion_dir data/box_h2
"""
import argparse
import json
import math
from collections import Counter

import torch

from blinkmimic.rotations import mv3
from ring import ROBOT, SIZE, _heading, _wrap, _yaw

H = 20  # 0.4 s at 50 Hz

MOVES = (
    "bounce_guard",
    "jab_head",
    "jab_body",
    "cross_head",
    "cross_body",
    "lead_hook",
    "rear_hook",
    "lead_uppercut",
    "rear_uppercut",
    "slip_left",
    "slip_right",
    "duck_weave",
    "step_in",
    "step_back",
    "circle_left",
    "circle_right",
)
EXTRA_MOVES = (
    "pivot_left",
    "pivot_right",
    "pull_back",
    "high_shell",
    "feint_jab",
    "level_feint",
)
MOVES_22 = MOVES + EXTRA_MOVES
MOVE_ID = {name: i for i, name in enumerate(MOVES)}
MOVE_ID_22 = {name: i for i, name in enumerate(MOVES_22)}
PUNCH_IDS = frozenset(range(1, 9))


@torch.no_grad()
def classify_windows(root_p: torch.Tensor, root_R: torch.Tensor, limb_p: torch.Tensor, qd_max: torch.Tensor, extended: bool = False) -> torch.Tensor:
    """Classify [B, T, ...] 0.4 s trajectories (T=H+1=21) into {-1, 0..len(MOVES)-1}.

    Args:
        root_p: [B, T, 3] world pelvis positions.
        root_R: [B, T, 3, 3] world pelvis rotation matrices.
        limb_p: [B, T, 4, 3] world [left_wrist, right_wrist, left_ankle, right_ankle] positions.
        qd_max: [B] max absolute joint velocity across the window.
    """
    B, T, _ = root_p.shape
    dev = root_p.device
    p0, R0 = root_p[:, 0], root_R[:, 0]
    Ht = _yaw(_heading(R0)).transpose(-1, -2)  # [B, 3, 3]

    # Root and hand trajectories in start heading frame (x=forward, y=left, z=up)
    rp = mv3(Ht[:, None], root_p - p0[:, None])  # [B, T, 3]
    hp_pel = mv3(Ht[:, None, None], limb_p[:, :, :2] - root_p[:, :, None])  # [B, T, 2, 3]
    hv = (hp_pel[:, 1:] - hp_pel[:, :-1]) * 50.0  # [B, T-1, 2, 3]

    # Head proxy trajectory (pelvis + 0.6 * SIZE * torso_up, matches brain.py:31)
    head_w = root_p + 0.6 * SIZE * root_R[:, :, :, 2]
    head_rel = mv3(Ht[:, None], head_w - head_w[:, :1])  # [B, T, 3]
    ankle_z = limb_p[:, :, 2:, 2]  # [B, T, 2]

    # --- 1. Punches (onset in first 0.28 s = ticks 0..14 so chunks launch immediately) ---
    tp_lim = min(14, hv.shape[1])
    hv_p, hp_p = hv[:, :tp_lim], hp_pel[:, :tp_lim + 1]
    inward_sign = torch.tensor([-1.0, 1.0], device=dev)[None, None, :]

    v_fwd = hv_p[..., 0].amax(1)  # [B, 2]
    v_up = hv_p[..., 2].amax(1)  # [B, 2]
    v_in = (hv_p[..., 1] * inward_sign).amax(1)  # [B, 2]
    speed_max = hv_p.norm(dim=-1).amax(1)  # [B, 2]

    dx_hand = hp_p[..., 0].amax(1) - hp_p[:, 0, :, 0]  # [B, 2]
    dz_hand = hp_p[..., 2].amax(1) - hp_p[:, 0, :, 2]  # [B, 2]
    dy_in = ((hp_p[..., 1] - hp_p[:, :1, :, 1]) * inward_sign).amax(1)  # [B, 2]
    start_z_rel = hp_p[:, 0, :, 2]  # [B, 2]

    tp = hp_p[..., 0].argmax(1)  # [B, 2]
    b_idx = torch.arange(B, device=dev)[:, None]
    h_idx = torch.arange(2, device=dev)[None, :]
    peak_z_rel = hp_p[b_idx, tp, h_idx, 2]  # [B, 2]

    win_hand = speed_max.argmax(-1)  # [B] 0=left, 1=right
    pick = lambda x: x[torch.arange(B, device=dev), win_hand]  # noqa: E731

    spd = pick(speed_max)
    vf, vu, vi = pick(v_fwd), pick(v_up), pick(v_in)
    dxh, dzh, dyi = pick(dx_hand), pick(dz_hand), pick(dy_in)
    sz, pz = pick(start_z_rel), pick(peak_z_rel)

    is_upper = (spd > 2.0 * SIZE) & (vu > 1.8 * SIZE) & (dzh > 0.22 * SIZE) & (dxh > 0.10 * SIZE) & (sz < 0.32 * SIZE)
    is_hook = (~is_upper) & (spd > 2.0 * SIZE) & (vi > 1.8 * SIZE) & (dyi > 0.25 * SIZE) & (vi > 1.15 * vf.clamp(min=0.1))
    is_straight = (~is_upper) & (~is_hook) & (vf > 2.0 * SIZE) & (dxh > 0.20 * SIZE)
    is_head = pz >= 0.32 * SIZE

    # --- 2. Defensive head movement (onset in first 0.32 s) ---
    td_lim = min(17, head_rel.shape[1])
    pel_dx, pel_dy = rp[:, -1, 0], rp[:, -1, 1]
    head_dz_min = head_rel[:, :td_lim, 2].amin(1)
    head_dy_max = head_rel[:, :td_lim, 1].amax(1)
    head_dy_min = head_rel[:, :td_lim, 1].amin(1)
    upright_ok = root_p[:, :, 2].amin(1) > 0.55 * SIZE

    is_duck = upright_ok & (head_dz_min < -0.10 * SIZE) & (pel_dx > -0.15 * SIZE)
    is_slip_l = upright_ok & (~is_duck) & (head_dy_max > 0.11 * SIZE) & (pel_dy.abs() < 0.10 * SIZE) & (pel_dx > -0.15 * SIZE)
    is_slip_r = upright_ok & (~is_duck) & (~is_slip_l) & (head_dy_min < -0.11 * SIZE) & (pel_dy.abs() < 0.10 * SIZE) & (pel_dx > -0.15 * SIZE)

    # --- 3. Footwork ---
    foot_lifted = ankle_z.amax((1, 2)) > 0.065 * SIZE
    root_spd = rp[:, -1, :2].norm(dim=-1) / ((T - 1) * 0.02)
    moving_feet = foot_lifted | (root_spd > 0.4)
    is_step_in = moving_feet & (pel_dx > 0.14 * SIZE) & (pel_dx.abs() >= pel_dy.abs())
    is_step_back = moving_feet & (pel_dx < -0.14 * SIZE) & (pel_dx.abs() >= pel_dy.abs())
    is_circle_l = moving_feet & (pel_dy > 0.12 * SIZE) & (pel_dy.abs() > pel_dx.abs())
    is_circle_r = moving_feet & (pel_dy < -0.12 * SIZE) & (pel_dy.abs() > pel_dx.abs())

    # --- 4. Active light guard vs dead frozen frames ---
    hands_up = hp_pel[:, :, :, 2].amin((1, 2)) > 0.20 * SIZE
    lean_ok = R0[:, 2, 2] > 0.965  # within ~15 deg
    active = (qd_max >= 0.25) | (rp[:, :, 2].std(1) > 0.008)
    is_guard = upright_ok & hands_up & lean_ok & active

    out = torch.full((B,), -1, dtype=torch.long, device=dev)
    out = torch.where(is_guard, MOVE_ID["bounce_guard"], out)
    if extended:
        # 6 high-support moves audited in data/box_h2 (indices 16..21; never steal punches, slips, ducks, or steps)
        is_high_shell = is_guard & (hp_pel[:, :, :, 2].amin((1, 2)) > 0.36 * SIZE)
        hdz_min_f = head_rel[:, :min(15, head_rel.shape[1]), 2].amin(1)
        is_level_feint = upright_ok & (hdz_min_f < -0.045 * SIZE) & (hdz_min_f >= -0.10 * SIZE) & (head_rel[:, -1, 2] > -0.02 * SIZE)
        dx_l = hp_p[:, :, 0, 0].amax(1) - hp_p[:, 0, 0, 0]
        retract_l = (hp_p[:, :, 0, 0].amax(1) - hp_pel[:, -1, 0, 0]) > 0.04 * SIZE
        is_feint_jab = upright_ok & (v_fwd[:, 0] > 1.2 * SIZE) & (dx_l > 0.06 * SIZE) & (dx_l < 0.20 * SIZE) & retract_l
        dyaw = _wrap(_heading(root_R[:, -1]) - _heading(R0))
        is_pivot_l = upright_ok & (dyaw > math.radians(24.0))
        is_pivot_r = upright_ok & (dyaw < -math.radians(24.0))
        is_pull_back = upright_ok & (head_rel[:, :td_lim, 0].amin(1) < -0.10 * SIZE) & (pel_dx > -0.14 * SIZE)
        out = torch.where(is_high_shell, MOVE_ID_22["high_shell"], out)
        out = torch.where(is_level_feint, MOVE_ID_22["level_feint"], out)
        out = torch.where(is_feint_jab, MOVE_ID_22["feint_jab"], out)
        out = torch.where(is_pivot_r, MOVE_ID_22["pivot_right"], out)
        out = torch.where(is_pivot_l, MOVE_ID_22["pivot_left"], out)
    out = torch.where(is_circle_r, MOVE_ID["circle_right"], out)
    out = torch.where(is_circle_l, MOVE_ID["circle_left"], out)
    out = torch.where(is_step_back, MOVE_ID["step_back"], out)
    out = torch.where(is_step_in, MOVE_ID["step_in"], out)
    if extended:
        out = torch.where(is_pull_back, MOVE_ID_22["pull_back"], out)
    out = torch.where(is_slip_r, MOVE_ID["slip_right"], out)
    out = torch.where(is_slip_l, MOVE_ID["slip_left"], out)
    out = torch.where(is_duck, MOVE_ID["duck_weave"], out)
    # Punches take highest priority
    out = torch.where(is_straight & (win_hand == 0) & is_head, MOVE_ID["jab_head"], out)
    out = torch.where(is_straight & (win_hand == 0) & ~is_head, MOVE_ID["jab_body"], out)
    out = torch.where(is_straight & (win_hand == 1) & is_head, MOVE_ID["cross_head"], out)
    out = torch.where(is_straight & (win_hand == 1) & ~is_head, MOVE_ID["cross_body"], out)
    out = torch.where(is_hook & (win_hand == 0), MOVE_ID["lead_hook"], out)
    out = torch.where(is_hook & (win_hand == 1), MOVE_ID["rear_hook"], out)
    out = torch.where(is_upper & (win_hand == 0), MOVE_ID["lead_uppercut"], out)
    out = torch.where(is_upper & (win_hand == 1), MOVE_ID["rear_uppercut"], out)
    return out


@torch.no_grad()
def label_motion_lib(m, limbs, h: int = H, batch: int = 8192, extended: bool = False) -> torch.Tensor:
    """Return int64 labels [num_frames] in {-1, 0..V-1} on m.root_p.device."""
    dev = m.root_p.device
    F_tot = m.root_p.shape[0]
    labels = torch.full((F_tot,), -1, dtype=torch.long, device=dev)
    ar = torch.arange(h + 1, device=dev)
    left_rem = m.clip_end[m.clip_id] - torch.arange(F_tot, device=dev)
    valid = (left_rem > h + 1) & (m.root_p[:, 2] > 0.60 * SIZE)
    idx_all = valid.nonzero(as_tuple=False).squeeze(-1)

    for f in idx_all.split(batch):
        win = f[:, None] + ar[None, :]  # [B, H+1]
        labels[f] = classify_windows(
            m.root_p[win],
            m.root_R[win],
            m.body_p[win][:, :, limbs],
            m.qd[win].abs().amax((1, 2)),
            extended=extended,
        )
    return labels


def audit_against_filenames(m, labels, moves=MOVES):
    """Return counts (total and train/held split) and DuoBox filename cross-tab."""
    lab = labels.cpu().tolist()
    cid = m.clip_id.cpu().tolist()
    counts = {name: 0 for name in moves}
    counts["frozen_or_skip"] = 0
    train_counts = {name: 0 for name in moves}
    held_counts = {name: 0 for name in moves}
    tags = ("jab", "cross", "hook", "upper", "shanbi", "fanji", "comb", "free", "boxing", "guard", "footwork")
    xtab = {t: Counter() for t in tags}

    for i, y in enumerate(lab):
        name = moves[y] if 0 <= y < len(moves) else "frozen_or_skip"
        counts[name] += 1
        if 0 <= y < len(moves):
            if cid[i] % 10 == 0:
                held_counts[name] += 1
            else:
                train_counts[name] += 1
        cname = m.names[cid[i]].lower()
        for t in tags:
            if t in cname:
                xtab[t][name] += 1

    return {
        "total_frames": len(lab),
        "counts": counts,
        "train_counts": train_counts,
        "held_counts": held_counts,
        "filename_crosstab": {t: dict(c.most_common(6)) for t, c in xtab.items() if c},
    }


if __name__ == "__main__":
    from blinkmimic.kinematics import Kinematics
    from blinkmimic.motion import MotionLib
    from blinkmimic.robot import get_robot

    ap = argparse.ArgumentParser()
    ap.add_argument("--motion_dir", required=True)
    ap.add_argument("--min_frames", type=int, default=800)
    ap.add_argument("--extended", action="store_true")
    a = ap.parse_args()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    robot = get_robot(ROBOT)
    kin = Kinematics(robot, dev)
    m = MotionLib.from_dir(a.motion_dir, robot, kin, dev)
    limbs = [robot.tracked_bodies.index(b) for b in sorted((b for b in robot.tracked_bodies if "wrist_yaw" in b or "ankle" in b), key=lambda b: ("ankle" in b, "right" in b))]
    moves = MOVES_22 if a.extended else MOVES
    labels = label_motion_lib(m, limbs, extended=a.extended)
    rep = audit_against_filenames(m, labels, moves=moves)
    rep["active_at_min_frames"] = [nm for nm in moves if rep["counts"][nm] >= a.min_frames and rep["train_counts"][nm] >= 100]
    print(json.dumps(rep, indent=2), flush=True)
