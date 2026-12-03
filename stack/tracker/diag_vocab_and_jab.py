"""Diagnostic: (1) Left-jab & all 8 punches kinematics + live contact impulse across real clips, skill_v4, skill_v5, skill_v7;
(2) Audit data/box_h2 for wider-vocabulary candidate moves (feints, pivots, pull-back, high shell, 2-punch combos).

Run on the training machine (~2 min):
  PYTHONPATH=src:tools_s ROBOT=h2 SEE=1 VIEW=140 MUJOCO_GL=egl python tools_s/diag_vocab_and_jab.py \
      --ckpt logs/h2_v1/ckpt_008000.pt --motion_dir data/box_h2 --lang logs/move_v1.pt \
      --skills logs/skill_v4.pt,logs/skill_v5.pt,logs/skill_v7.pt
"""
import argparse
import json
import math
import re

import torch

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from label_moves import H, MOVES, MOVE_ID, PUNCH_IDS, classify_windows, label_motion_lib
from ring import CLOSE_LO, SIZE, STRIKE_V, STRIKER, Ring, _heading, _wrap, _yaw
from skill_vocab import load_skill_vocab

PUNCH_NAMES = [MOVES[i] for i in sorted(PUNCH_IDS)]


@torch.no_grad()
def audit_wider_vocab(m, limbs, raw_labels):
    """Audit candidate new moves beyond the 16 existing moves in data/box_h2."""
    dev = m.root_p.device
    F_tot = m.root_p.shape[0]
    cid = m.clip_id
    held = (cid % 10 == 0)
    left_rem = m.clip_end[cid] - torch.arange(F_tot, device=dev)

    # --- A. Single-chunk (0.4 s, H=20) candidate moves ---
    ar20 = torch.arange(H + 1, device=dev)
    valid20 = (left_rem > H + 1) & (m.root_p[:, 2] > 0.60 * SIZE)
    idx20 = valid20.nonzero(as_tuple=False).squeeze(-1)

    cands_single = {
        "feint_jab": [0, 0],        # [train, held]
        "feint_cross": [0, 0],
        "pull_back": [0, 0],        # head pulls back without full step_back
        "pivot_left": [0, 0],       # heading yaw > +22 deg
        "pivot_right": [0, 0],      # heading yaw < -22 deg
        "high_shell": [0, 0],       # tight high guard (both hands >= 0.36*SIZE)
        "level_feint": [0, 0],      # quick moderate head dip & return
    }
    inward_sign = torch.tensor([-1.0, 1.0], device=dev)[None, None, :]

    for f in idx20.split(8192):
        win = f[:, None] + ar20[None, :]
        rp_w = m.root_p[win]
        rR_w = m.root_R[win]
        lp_w = m.body_p[win][:, :, limbs]
        p0, R0 = rp_w[:, 0], rR_w[:, 0]
        Ht = _yaw(_heading(R0)).transpose(-1, -2)
        rp = mv3(Ht[:, None], rp_w - p0[:, None])
        hp = mv3(Ht[:, None, None], lp_w[:, :, :2] - rp_w[:, :, None])
        hv = (hp[:, 1:] - hp[:, :-1]) * 50.0
        head_w = rp_w + 0.6 * SIZE * rR_w[:, :, :, 2]
        head_rel = mv3(Ht[:, None], head_w - head_w[:, :1])
        upright = rp_w[:, :, 2].amin(1) > 0.55 * SIZE

        # Raw label not already a full punch
        not_punch = ~((raw_labels[f] >= 1) & (raw_labels[f] <= 8))
        # Feint jab / cross: fast short forward twitch (0.06..0.20*SIZE) with retraction, not full punch
        dx_max = hp[..., 0].amax(1) - hp[:, 0, :, 0]
        dx_end = hp[:, -1, :, 0] - hp[:, 0, :, 0]
        vf_max = hv[..., 0].amax(1)
        retract = (hp[..., 0].amax(1) - hp[:, -1, :, 0]) > 0.04 * SIZE
        feint_l = upright & not_punch & (vf_max[:, 0] > 1.2 * SIZE) & (dx_max[:, 0] > 0.06 * SIZE) & (dx_max[:, 0] < 0.22 * SIZE) & retract[:, 0]
        feint_r = upright & not_punch & (vf_max[:, 1] > 1.2 * SIZE) & (dx_max[:, 1] > 0.06 * SIZE) & (dx_max[:, 1] < 0.22 * SIZE) & retract[:, 1]

        # Pull-back evade: head moves backward > 0.10*SIZE while pelvis moves back < 0.14*SIZE
        head_dx_min = head_rel[:, :17, 0].amin(1)
        pull = upright & not_punch & (head_dx_min < -0.10 * SIZE) & (rp[:, -1, 0].abs() < 0.14 * SIZE)

        # Pivots: net heading change > 22 deg (0.384 rad)
        dyaw = _wrap(_heading(rR_w[:, -1]) - _heading(R0))
        piv_l = upright & not_punch & (dyaw > math.radians(22.0))
        piv_r = upright & not_punch & (dyaw < -math.radians(22.0))

        # Tight high shell guard: both hands >= 0.36*SIZE above pelvis throughout window
        h_high = upright & not_punch & (hp[:, :, :, 2].amin((1, 2)) > 0.36 * SIZE) & (R0[:, 2, 2] > 0.965)

        # Level-change feint: head dips -0.10..-0.045*SIZE then rises back > -0.02*SIZE
        hdz_min = head_rel[:, :15, 2].amin(1)
        hdz_end = head_rel[:, -1, 2]
        lvl = upright & not_punch & (hdz_min < -0.045 * SIZE) & (hdz_min >= -0.10 * SIZE) & (hdz_end > -0.02 * SIZE)

        h_m = held[f]
        for nm, mask in (
            ("feint_jab", feint_l), ("feint_cross", feint_r), ("pull_back", pull),
            ("pivot_left", piv_l), ("pivot_right", piv_r), ("high_shell", h_high), ("level_feint", lvl),
        ):
            cands_single[nm][0] += int((mask & ~h_m).sum().item())
            cands_single[nm][1] += int((mask & h_m).sum().item())

    # --- B. Two-step combination patterns within 0.4–0.6 s (frame f + frame f+10..20) ---
    # Check sequential move pairs using raw_labels at t0 and t0+dt (dt in 8..18 ticks = 0.16..0.36 s)
    valid30 = (left_rem > 32) & (m.root_p[:, 2] > 0.60 * SIZE)
    idx30 = valid30.nonzero(as_tuple=False).squeeze(-1)
    y0 = raw_labels[idx30]
    # Look at labels at offsets +10, +14, +18 ticks (0.20..0.36 s later)
    y_fut = torch.stack([raw_labels[idx30 + d] for d in (10, 14, 18)], dim=1)  # [M, 3]
    h30 = held[idx30]

    jab_ids = (MOVE_ID["jab_head"], MOVE_ID["jab_body"])
    cross_ids = (MOVE_ID["cross_head"], MOVE_ID["cross_body"])
    lhook_id, rhook_id = MOVE_ID["lead_hook"], MOVE_ID["rear_hook"]
    head_p = (MOVE_ID["jab_head"], MOVE_ID["cross_head"], MOVE_ID["lead_hook"], MOVE_ID["rear_hook"], MOVE_ID["lead_uppercut"], MOVE_ID["rear_uppercut"])
    body_p = (MOVE_ID["jab_body"], MOVE_ID["cross_body"])
    dodge_ids = (MOVE_ID["slip_left"], MOVE_ID["slip_right"], MOVE_ID["duck_weave"])

    def is_in(t, ids):
        out = torch.zeros_like(t, dtype=torch.bool)
        for i in ids:
            out |= (t == i)
        return out

    combos = {}
    for nm, m0, m1 in (
        ("combo_1_2_jab_cross", is_in(y0, jab_ids), is_in(y_fut, cross_ids).any(1)),
        ("combo_cross_lhook", is_in(y0, cross_ids), (y_fut == lhook_id).any(1)),
        ("combo_jab_rhook", is_in(y0, jab_ids), (y_fut == rhook_id).any(1)),
        ("combo_body_to_head", is_in(y0, body_p), is_in(y_fut, head_p).any(1)),
        ("combo_head_to_body", is_in(y0, head_p), is_in(y_fut, body_p).any(1)),
        ("combo_slip_counter", is_in(y0, dodge_ids), is_in(y_fut, tuple(PUNCH_IDS)).any(1)),
        ("combo_double_jab", is_in(y0, jab_ids), (raw_labels[idx30 + 16] == MOVE_ID["jab_head"]) & (raw_labels[idx30 + 8] != MOVE_ID["jab_head"])),
    ):
        both = m0 & m1
        combos[nm] = {"train": int((both & ~h30).sum().item()), "held": int((both & h30).sum().item())}

    return {
        "single_04s": {k: {"train": v[0], "held": v[1], "total": v[0] + v[1]} for k, v in cands_single.items()},
        "combos_06s": combos,
    }


@torch.no_grad()
def eval_punches(ring, lang, lk, zs, raw_labels, sk_name, sk, sck, bouts=128):
    """Evaluate all 8 punches in (A) open air from guard and (B) live contact vs stationary guard target at 0.78*SIZE."""
    dev = ring.dev
    m = ring.motion
    N = bouts
    ids = torch.arange(N, device=dev)
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone = torch.tensor([bool(re.search("head|d435|mid360|torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    left_part = torch.tensor(["left" in x for x in parts], device=dev)

    left_rem = m.clip_end[m.clip_id] - torch.arange(m.root_p.shape[0], device=dev)
    held = (m.clip_id % 10 == 0)
    guard_pool = ((raw_labels == MOVE_ID["bounce_guard"]) & (left_rem > H + 5) & held).nonzero(as_tuple=False).squeeze(-1)
    if len(guard_pool) < N:
        guard_pool = ((raw_labels == MOVE_ID["bounce_guard"]) & (left_rem > H + 5)).nonzero(as_tuple=False).squeeze(-1)

    torch.manual_seed(0)
    g_red = guard_pool[torch.randint(len(guard_pool), (N,), device=dev)]
    g_blue = guard_pool[torch.randint(len(guard_pool), (N,), device=dev)]

    out = {}
    for p_name in PUNCH_NAMES:
        raw_id = MOVE_ID[p_name]
        is_left_move = p_name.startswith(("jab", "lead"))
        if sk is None:
            # Real clip replay: start directly at held-out onset frames of this punch!
            prev5 = torch.maximum(torch.arange(m.root_p.shape[0], device=dev) - 5, m.clip_start[m.clip_id])
            pool = ((raw_labels == raw_id) & (raw_labels != raw_labels[prev5]) & (left_rem > H + 2) & held).nonzero(as_tuple=False).squeeze(-1)
            if len(pool) < 16:
                pool = ((raw_labels == raw_id) & (left_rem > H + 2)).nonzero(as_tuple=False).squeeze(-1)
            torch.manual_seed(raw_id)
            f0 = pool[torch.randint(len(pool), (N,), device=dev)]
            plan = zs[f0[:, None] + torch.arange(1, H + 1, device=dev)]
        else:
            if p_name not in sck["active_moves"]:
                continue
            mid = sck["active_moves"].index(p_name)
            f0 = g_red
            z0 = zs[f0]
            mc = torch.full((N,), mid, dtype=torch.long, device=dev)
            mp, _ = sk.p(z0, mc)
            plan = sk.chunk(z0, mc, mp)

        # Place Red at (0,0) facing +x, Blue at (0.78*SIZE, 0) facing -x holding bounce_guard!
        xy_r = torch.zeros(N, 2, device=dev)
        hd_r = torch.zeros(N, device=dev)
        xy_b = torch.stack((torch.full((N,), 0.78 * SIZE, device=dev), torch.zeros(N, device=dev)), -1)
        hd_b = torch.full((N,), math.pi, device=dev)
        for s, f_s, xy, hd in (("red", f0, xy_r, hd_r), ("blue", g_blue, xy_b, hd_b)):
            ring._anchor(s, ids, f_s, xy, hd)
            p, R, v, w, q, qd = m.ref_state(f_s)
            e = ring.scene[s]
            e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
            e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
            e.write_joint_position_to_sim(q)
            e.write_joint_velocity_to_sim(qd)
            e.set_joint_position_target(q)
        ring.seen.clear()
        ring.sim.forward()
        ring.fresh[:] = True

        # Blue stays in bounce_guard (held real guard frame)
        z_blue_guard = zs[g_blue]
        cmd_blue = lang.read(z_blue_guard)

        rp_tr, rR_tr, lp_tr, qd_tr = [], [], [], []
        p_init, R_init = ring.world("red")[:2]
        rp_tr.append(p_init.clone())
        rR_tr.append(R_init.clone())
        lp_tr.append(ring.limbs_now("red")[0].clone())
        qd_tr.append(ring.scene["red"].data.joint_vel.abs().amax(-1).clone())

        hit_ns = torch.zeros(N, device=dev)
        left_ns = torch.zeros(N, device=dev)
        right_ns = torch.zeros(N, device=dev)

        for t in range(H):
            ring.command["red"] = lang.read(plan[:, t])
            ring.command["blue"] = cmd_blue
            ring.contacts = []
            ring.tick()
            p_r, R_r = ring.world("red")[:2]
            rp_tr.append(p_r.clone())
            rR_tr.append(R_r.clone())
            lp_tr.append(ring.limbs_now("red")[0].clone())
            qd_tr.append(ring.scene["red"].data.joint_vel.abs().amax(-1).clone())
            if ring.contacts:
                call = torch.cat(ring.contacts)
                call = call[(call[:, 5] == 1) & striker[call[:, 6].long()] & zone[call[:, 3].long()]]
                if len(call):
                    sc = ((call[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * call[:, 0]
                    ei = call[:, 4].long()
                    lf = left_part[call[:, 6].long()]
                    hit_ns.index_add_(0, ei, sc)
                    left_ns.index_add_(0, ei, sc * lf.float())
                    right_ns.index_add_(0, ei, sc * (~lf).float())

        rp_t = torch.stack(rp_tr, 1)
        rR_t = torch.stack(rR_tr, 1)
        lp_t = torch.stack(lp_tr, 1)
        qd_m = torch.stack(qd_tr, 1).amax(1)
        pred_y = classify_windows(rp_t, rR_t, lp_t, qd_m)

        Ht = _yaw(_heading(rR_t[:, 0])).transpose(-1, -2)
        hp = mv3(Ht[:, None, None], lp_t[:, :, :2] - rp_t[:, :, None])
        hv = (hp[:, 1:] - hp[:, :-1]) * 50.0
        spd_h = hv.norm(dim=-1).amax(1)  # [N, 2]
        vf_h = hv[..., 0].amax(1)        # [N, 2]
        dx_h = hp[..., 0].amax(1) - hp[:, 0, :, 0]  # [N, 2]
        want_h = 0 if is_left_move else 1
        correct_hand = (spd_h.argmax(-1) == want_h).float().mean().item()

        out[p_name] = {
            "match": round((pred_y == raw_id).float().mean().item(), 3),
            "hand_ok": round(correct_hand, 3),
            "v_fwd": round(vf_h[:, want_h].mean().item(), 2),
            "spd": round(spd_h[:, want_h].mean().item(), 2),
            "dx_m": round(dx_h[:, want_h].mean().item(), 3),
            "landed_Ns": round(hit_ns.mean().item(), 3),
            "hit_pct": round((hit_ns > 0).float().mean().item(), 3),
            "left_Ns": round(left_ns.mean().item(), 3),
            "right_Ns": round(right_ns.mean().item(), 3),
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--motion_dir", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--skills", default="logs/skill_v4.pt,logs/skill_v5.pt,logs/skill_v7.pt")
    ap.add_argument("--bouts", type=int, default=128)
    a = ap.parse_args()

    dev = "cuda:0"
    ring = Ring(a.bouts, a.ckpt, a.motion_dir, dev)
    lang, lk = move_lang.load(a.lang, dev)
    m = ring.motion
    ring.reset = lambda i: None
    with torch.no_grad():
        allf = torch.arange(m.root_p.shape[0], device=dev)
        zs = torch.cat([lang.write(move_lang.commands(m, x, lk["G"])) for x in allf.split(8192)])
        raw_labels = label_motion_lib(m, ring.limbs, h=H)

    print("=== WIDER VOCAB AUDIT ===", flush=True)
    wider = audit_wider_vocab(m, ring.limbs, raw_labels)
    print(json.dumps(wider, indent=2), flush=True)

    print("=== PUNCH DIAGNOSTIC ===", flush=True)
    res = {"real_clips": eval_punches(ring, lang, lk, zs, raw_labels, "real_clips", None, None, bouts=a.bouts)}
    for sp in [x.strip() for x in a.skills.split(",") if x.strip()]:
        sk, sck = load_skill_vocab(sp, dev)
        res[sp] = eval_punches(ring, lang, lk, zs, raw_labels, sp, sk, sck, bouts=a.bouts)
    print(json.dumps(res, indent=2), flush=True)
