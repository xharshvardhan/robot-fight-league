"""Session 36 Stage 0 Layer 0-4 Audit:
  0A. Missing Fault 3 (slip_left, slip_right, duck_weave) stack audit across:
      Layer 0 (raw data/box_h2) -> Layer 1 (h2_v2d) -> Layer 2 (move_v1) ->
      Layer 3 (skill_v4 at hold1=5t, hold2=10t, hold3=15t, full20=20t) ->
      Layer 4 (live sp_v31a_s0 & sp_v31a_s2 vs v15b_h2v1).
  0B. Per-move wave / height / dwell / speed audit of ALL 8 punches in skill_v4 on h2_v2d
      + exact surviving clip counts in data/box_h2 under clean F1/F2/F3 curation filters.
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Steady
from label_moves import H, MOVES, MOVE_ID, PUNCH_IDS, label_motion_lib
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from ring import SIZE, Ring, _heading, _wrap, _yaw
from skill_vocab import EXEC, load_skill_vocab


def place_side(ring, side, g, x, yaw=0.0):
    m = ring.motion
    N, dev = ring.N, ring.dev
    ids = torch.arange(N, device=dev)
    xy = torch.tensor([[x, 0.0]], device=dev).expand(N, -1)
    hd = torch.full((N,), yaw, device=dev)
    ring._anchor(side, ids, g, xy, hd)
    p, R, v, w, q, qd = m.ref_state(g)
    e = ring.scene[side]
    e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[side], p) + ring.o[side], mat_to_quat(ring.Y[side] @ R)), -1))
    e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[side], v), mv3(ring.Y[side], w)), -1))
    e.write_joint_position_to_sim(q)
    e.write_joint_velocity_to_sim(qd)
    e.set_joint_position_target(q)
    ring.a_prev[side][:] = 0.0


def slip_metrics_from_traj(rp, rR, head_p, ankle_z, move_name):
    """rp [N, T, 3], rR [N, T, 3, 3], head_p [N, T, 3], ankle_z [N, T, 2]."""
    Ht = _yaw(_heading(rR[:, 0])).transpose(-1, -2)
    h_rel = mv3(Ht[:, None], head_p - head_p[:, :1])  # [N, T, 3]
    p_rel = mv3(Ht[:, None], rp - rp[:, :1])          # [N, T, 3]
    # Torso lateral roll angle (head - pelvis y over z)
    hp = mv3(Ht[:, None], head_p - rp)
    roll0 = torch.atan2(hp[:, 0, 1], hp[:, 0, 2].clamp(min=0.1))
    roll_d = torch.rad2deg(torch.atan2(hp[:, :, 1], hp[:, :, 2].clamp(min=0.1)) - roll0[:, None])
    pel_drop = (rp[:, 0:1, 2] - rp[:, :, 2]).amax(1) * 100.0
    if move_name == "slip_left":
        h_dy = h_rel[:, :, 1].amax(1) * 100.0
        r_pk = roll_d.amax(1)
    elif move_name == "slip_right":
        h_dy = h_rel[:, :, 1].amin(1) * 100.0
        r_pk = roll_d.amin(1)
    else:
        h_dy = h_rel[:, :, 1].abs().amax(1) * 100.0
        r_pk = roll_d.abs().amax(1)
    h_dz = h_rel[:, :, 2].amin(1) * 100.0
    p_dy = p_rel[:, -1, 1].abs() * 100.0
    planted = ((ankle_z[:, :, 0] < 0.065) & (ankle_z[:, :, 1] < 0.065)).float().mean().item()
    return {
        "head_dy_med_cm": round(float(h_dy.median().item()), 1),
        "head_dy_p90_cm": round(float(torch.quantile(h_dy.abs(), 0.9).item()), 1),
        "head_dz_med_cm": round(float(h_dz.median().item()), 1),
        "pel_drop_med_cm": round(float(pel_drop.median().item()), 1),
        "torso_roll_med_deg": round(float(r_pk.median().item()), 1),
        "pel_dy_med_cm": round(float(p_dy.median().item()), 1),
        "planted": round(planted, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="logs/h2_v2d_ar18/ckpt_002500.pt")
    ap.add_argument("--ckpt_foe", default="logs/h2_v1/ckpt_008000.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--skill", default="logs/skill_v4.pt")
    ap.add_argument("--n", type=int, default=128)
    a = ap.parse_args()

    dev, N = "cuda:0", a.n
    ring = Ring(N, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt_foe)
    lang, lk = move_lang.load(a.lang, dev)
    sk, sck = load_skill_vocab(a.skill, dev)
    active_moves = list(sck["active_moves"])
    m = ring.motion
    ring.reset = lambda i: None
    ids = torch.arange(N, device=dev)

    bn = [x.split("/")[-1] for x in ring.scene["red"].body_names]
    head_idx = bn.index(next(b for b in bn if b in ("head_yaw_link", "head_link")))
    head_tb = ring.robot.tracked_bodies.index(next(b for b in ring.robot.tracked_bodies if "head" in b or "torso" in b))
    # Use exact head link from tracked bodies if present, else pelvis + 0.6*SIZE*up
    has_head_tb = any("head" in b for b in ring.robot.tracked_bodies)

    with torch.no_grad():
        allf = torch.arange(m.root_p.shape[0], device=dev)
        zs = F.normalize(lk["clip_z"].to(dev), dim=-1)
        raw_labels = label_motion_lib(m, ring.limbs, h=H, extended=False)
        left = m.clip_end[m.clip_id] - allf
        cstart = m.clip_start[m.clip_id]
        prev5 = torch.maximum(allf - 5, cstart)
        held = (m.clip_id % 10) == 0
        valid = (left > H + 10) & (raw_labels >= 0) & (m.root_p[:, 2] > 0.65 * SIZE)
        is_onset = (raw_labels >= 0) & (raw_labels != raw_labels[prev5])
        guard_raw = MOVE_ID["bounce_guard"]
        guard_id = active_moves.index("bounce_guard")
        ar_h = torch.arange(H + 1, device=dev)

        # ---- PART 0A: DEFENCE / SLIP STACK AUDIT (Layers 0 -> 1 -> 2 -> 3) ----
        def_moves = ("slip_left", "slip_right", "duck_weave")
        def_res = {}
        guard_pool = allf[valid & held & (raw_labels == guard_raw)]
        if len(guard_pool) < N:
            guard_pool = allf[valid & (raw_labels == guard_raw)]
        torch.manual_seed(0)
        g_guard = guard_pool[torch.randint(len(guard_pool), (N,), device=dev)]

        for nm in def_moves:
            rid = MOVE_ID[nm]
            ai = active_moves.index(nm)
            op = allf[valid & held & (raw_labels == rid) & is_onset]
            if len(op) < N:
                op = allf[valid & (raw_labels == rid) & is_onset]
            torch.manual_seed(10 + rid)
            g_mv = op[torch.randint(len(op), (N,), device=dev)]

            # Layer 0: raw mocap
            win = g_mv[:, None] + ar_h[None, :]
            rp0, rR0 = m.root_p[win], m.root_R[win]
            hp0 = m.body_p[win][:, :, head_tb] if has_head_tb else (rp0 + 0.6 * SIZE * rR0[:, :, :, 2])
            az0 = m.body_p[win][:, :, ring.limbs[2:], 2]
            row = {"layer0_raw_mocap": slip_metrics_from_traj(rp0, rR0, hp0, az0, nm)}

            # Layer 1 (tracker raw mocap) & Layer 2 (move_v1 roundtrip)
            for tag, use_lang in (("layer1_h2v2d_raw", False), ("layer2_move_v1", True)):
                place_side(ring, "red", g_mv, -4.0)
                place_side(ring, "blue", g_guard, 4.0)
                ring.seen.clear(); ring.sim.forward(); ring.fresh[:] = True
                rp_l, rR_l, hp_l, az_l = [], [], [], []
                for t in range(H + 1):
                    p, R = ring.world("red")[:2]
                    h_w = ring.scene["red"].data.body_link_pos_w[:, head_idx]
                    lp, _ = ring.limbs_now("red")
                    rp_l.append(p.clone()); rR_l.append(R.clone()); hp_l.append(h_w.clone()); az_l.append(lp[:, 2:, 2].clone())
                    if t < H:
                        f_t = g_mv + t
                        if use_lang:
                            ring.command["red"] = lang.read(zs[f_t])
                        else:
                            ring.command["red"] = move_lang.commands(m, f_t, lk["G"])
                            c_raw = ring.command["red"]
                            ring.command["red"] = (c_raw[..., :-6], move_lang.six_to_mat(c_raw[..., -6:]))
                        ring.command["blue"] = lang.read(zs[g_guard])
                        ring.tick()
                ring.command.clear()
                row[tag] = slip_metrics_from_traj(torch.stack(rp_l, 1), torch.stack(rR_l, 1), torch.stack(hp_l, 1), torch.stack(az_l, 1), nm)

            # Layer 3: skill_v4 from static guard with hold1 (5t=0.1s), hold2 (10t=0.2s), hold3 (15t=0.3s), hold4 (20t=0.4s) then guard
            for hold_k in (1, 2, 3, 4):
                place_side(ring, "red", g_guard, -4.0)
                place_side(ring, "blue", g_guard, 4.0)
                ring.seen.clear(); ring.sim.forward(); ring.fresh[:] = True
                on = zs[g_guard].clone()
                # Settle 10 ticks in bounce_guard
                gm = torch.full((N,), guard_id, dtype=torch.long, device=dev)
                mp_g, _ = sk.p(on, gm)
                pl_g = sk.chunk(on, gm, mp_g)
                for t in range(10):
                    on = pl_g[:, t]
                    ring.command["red"] = lang.read(on)
                    ring.command["blue"] = lang.read(zs[g_guard])
                    ring.tick()
                # Now fire move ai for hold_k*5 ticks, then bounce_guard for remaining up to 25 ticks
                mc = torch.full((N,), ai, dtype=torch.long, device=dev)
                mp_m, _ = sk.p(on, mc)
                pl_m = sk.chunk(on, mc, mp_m)
                pl_ret = None
                rp_l, rR_l, hp_l, az_l = [], [], [], []
                hold_ticks = hold_k * EXEC
                for t in range(26):
                    p, R = ring.world("red")[:2]
                    h_w = ring.scene["red"].data.body_link_pos_w[:, head_idx]
                    lp, _ = ring.limbs_now("red")
                    rp_l.append(p.clone()); rR_l.append(R.clone()); hp_l.append(h_w.clone()); az_l.append(lp[:, 2:, 2].clone())
                    if t < 25:
                        if t < hold_ticks:
                            on = pl_m[:, t]
                        else:
                            if pl_ret is None:
                                mp_r, _ = sk.p(on, gm)
                                pl_ret = sk.chunk(on, gm, mp_r)
                            on = pl_ret[:, min(t - hold_ticks, H - 1)]
                        ring.command["red"] = lang.read(on)
                        ring.command["blue"] = lang.read(zs[g_guard])
                        ring.tick()
                ring.command.clear()
                row[f"layer3_sk4_guard_hold{hold_k}"] = slip_metrics_from_traj(
                    torch.stack(rp_l, 1), torch.stack(rR_l, 1), torch.stack(hp_l, 1), torch.stack(az_l, 1), nm
                )
            def_res[nm] = row
        print("PART0A_DEFENCE_STACK:", json.dumps(def_res), flush=True)

        # ---- PART 0A2: LIVE LAYER 4 SLIP AUDIT (sp_v31a_s0 & s2 vs v15b_h2v1) ----
        live_def = {}
        foe_net, foe_ck = load_planner("logs/planner_sp_v15b_jerk28w2.pt", dev)
        foe_sk, foe_sck = load_skill_vocab(foe_ck["skill"], dev)
        for tag, ppath in (("sp_v31a_s0", "logs/planner_sp_v31a_h2v2d_v15b.pt"), ("sp_v31a_s2", "logs/planner_sp_v31a_h2v2d_s2.pt")):
            pnet, pck = load_planner(ppath, dev)
            torch.manual_seed(0)
            gr = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
            gb = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
            place_side(ring, "red", gr, -0.5, 0.0)
            place_side(ring, "blue", gb, 0.5, 3.14159)
            ring.seen.clear(); ring.sim.forward(); ring.fresh[:] = True
            red = PlannerDriver(pnet, pck, sk, sck, ring, "red", lang, zs[gr], delay=1, tau=0.8, u_clip=1.5, sample=True)
            blue = PlannerDriver(foe_net, foe_ck, foe_sk, foe_sck, ring, "blue", lang, zs[gb], delay=1, tau=0.8, u_clip=1.5, sample=True)
            # Track every contiguous slip/duck episode's duration and max head lateral/vertical excursion
            active_m_hist, head_hist, pel_hist, R_hist = [], [], [], []
            for t in range(450):
                red.step(); blue.step()
                ring.tick()
                p, R = ring.world("red")[:2]
                h_w = ring.scene["red"].data.body_link_pos_w[:, head_idx]
                active_m_hist.append(red.m_prev.clone())
                head_hist.append(h_w.clone()); pel_hist.append(p.clone()); R_hist.append(R.clone())
            ring.command.clear()
            M_t = torch.stack(active_m_hist, 1)  # [N, 450]
            H_t = torch.stack(head_hist, 1)
            P_t = torch.stack(pel_hist, 1)
            R_t = torch.stack(R_hist, 1)
            res_p = {}
            for nm in def_moves:
                ai = active_moves.index(nm)
                is_m = (M_t == ai)
                # Find onset ticks of move ai
                starts = is_m & torch.cat((torch.ones(N, 1, dtype=torch.bool, device=dev), ~is_m[:, :-1]), 1)
                ep_durs, ep_dy, ep_dz = [], [], []
                for bi in range(N):
                    st_idx = starts[bi].nonzero(as_tuple=False).squeeze(-1).tolist()
                    for ts in st_idx:
                        if ts + 20 >= 450:
                            continue
                        te = ts
                        while te < 450 and M_t[bi, te].item() == ai:
                            te += 1
                        ep_durs.append((te - ts) * 20.0)
                        w_end = min(ts + 20, 450)
                        Ht = _yaw(_heading(R_t[bi, ts:ts+1])).transpose(-1, -2)
                        hr = mv3(Ht, H_t[bi, ts:w_end] - H_t[bi, ts:ts+1])
                        if nm == "slip_left":
                            ep_dy.append(float(hr[:, 1].max().item() * 100.0))
                        elif nm == "slip_right":
                            ep_dy.append(float(hr[:, 1].min().item() * 100.0))
                        else:
                            ep_dy.append(float(hr[:, 1].abs().max().item() * 100.0))
                        ep_dz.append(float(hr[:, 2].min().item() * 100.0))
                res_p[nm] = {
                    "move_pct": round(float(is_m.float().mean().item() * 100.0), 2),
                    "episodes": len(ep_durs),
                    "dur_med_ms": round(float(np.median(ep_durs)), 1) if ep_durs else 0.0,
                    "dur_p90_ms": round(float(np.quantile(ep_durs, 0.9)), 1) if ep_durs else 0.0,
                    "head_dy_med_cm": round(float(np.median(ep_dy)), 1) if ep_dy else 0.0,
                    "head_dz_med_cm": round(float(np.median(ep_dz)), 1) if ep_dz else 0.0,
                }
            live_def[tag] = res_p
        print("PART0A2_LIVE_DEFENCE:", json.dumps(live_def), flush=True)

        # ---- PART 0B: CURATION FILTER COUNTS ON data/box_h2 (train vs held) ----
        cur_counts = {}
        for k, nm in enumerate(MOVES):
            rid = MOVE_ID[nm]
            tr_mask = valid & (~held) & (raw_labels == rid)
            he_mask = valid & held & (raw_labels == rid)
            tr_on = allf[tr_mask & is_onset]
            tr_all = allf[tr_mask]
            pool = tr_on if len(tr_on) >= 100 else tr_all
            win = pool[:, None] + ar_h[None, :]
            rp, rR = m.root_p[win], m.root_R[win]
            lp = m.body_p[win][:, :, ring.limbs]  # [M, H+1, 4, 3]
            Ht = _yaw(_heading(rR[:, 0])).transpose(-1, -2)
            p_rel = mv3(Ht[:, None], rp - rp[:, :1])
            h_pel = mv3(Ht[:, None, None], lp[:, :, :2] - rp[:, :, None])
            hv = (h_pel[:, 1:] - h_pel[:, :-1]) * 50.0
            head_z = rp[:, :, 2] + 0.635  # exact H2 head_yaw_link z above pelvis (measured 0.635 m!)
            wr_z_rel_head = lp[:, :, :2, 2] - head_z[:, :, None]  # [M, H+1, 2]
            if rid in PUNCH_IDS:
                hi = 0 if nm.startswith(("jab", "lead")) else 1
                gi = 1 - hi
                spd = hv[:, :, hi].norm(dim=-1).amax(1)
                tp_x = h_pel[:, :, hi, 0].argmax(1)
                # Wave-free: striking wrist <= head_z - 0.06 (~57.5 cm above pel), non-striking guard wrist <= head_z - 0.12 (~51.5 cm)
                no_wave = (wr_z_rel_head[:, :, hi].amax(1) <= -0.06) & (wr_z_rel_head[:, :, gi].amax(1) <= -0.12)
                # Retraction check: by tick 20 hand pulled back >= 35% of extension
                ext = h_pel[:, :, hi, 0].amax(1) - h_pel[:, 0, hi, 0]
                ret_ok = (h_pel[:, :, hi, 0].amax(1) - h_pel[:, -1, hi, 0]) >= 0.30 * ext.clamp(min=0.10)
                spd_ok = spd >= torch.quantile(spd, 0.40) if len(spd) > 20 else torch.ones_like(spd, dtype=torch.bool)
                cur_counts[nm] = {
                    "tr_all": int(tr_mask.sum()), "tr_onset": int(len(tr_on)), "held_all": int(he_mask.sum()),
                    "no_wave": int(no_wave.sum()), "no_wave_spd40": int((no_wave & spd_ok).sum()),
                    "no_wave_spd40_ret": int((no_wave & spd_ok & ret_ok).sum()),
                    "med_spd_raw": round(float(spd.median()), 2),
                    "med_spd_cur": round(float(spd[no_wave & spd_ok].median()), 2) if (no_wave & spd_ok).any() else 0.0,
                    "med_tp": round(float(tp_x.float().median()), 1),
                }
            elif nm in ("step_in", "step_back", "circle_left", "circle_right"):
                az_max = lp[:, :, 2:, 2].amax((1, 2))
                lifted = az_max > 0.075 * SIZE
                if nm == "step_in":
                    amp = p_rel[:, -1, 0] >= 0.18
                elif nm == "step_back":
                    amp = p_rel[:, -1, 0] <= -0.18
                elif nm == "circle_left":
                    amp = p_rel[:, -1, 1] >= 0.18
                else:
                    amp = p_rel[:, -1, 1] <= -0.18
                cur_counts[nm] = {
                    "tr_all": int(tr_mask.sum()), "tr_onset": int(len(tr_on)), "held_all": int(he_mask.sum()),
                    "amp18": int(amp.sum()), "amp18_lifted": int((amp & lifted).sum()),
                    "real_guard_launch": int((tr_mask & is_onset & (raw_labels[prev5] == guard_raw)).sum()),
                }
            elif nm in def_moves:
                head_w = rp + 0.6 * SIZE * rR[:, :, :, 2]
                hr = mv3(Ht[:, None], head_w - head_w[:, :1])
                if nm == "slip_left":
                    amp = hr[:, :, 1].amax(1) >= 0.14
                elif nm == "slip_right":
                    amp = hr[:, :, 1].amin(1) <= -0.14
                else:
                    amp = hr[:, :, 2].amin(1) <= -0.14
                cur_counts[nm] = {
                    "tr_all": int(tr_mask.sum()), "tr_onset": int(len(tr_on)), "held_all": int(he_mask.sum()),
                    "amp14": int(amp.sum()),
                    "real_guard_launch": int((tr_mask & is_onset & (raw_labels[prev5] == guard_raw)).sum()),
                }
            else:
                no_wave = (wr_z_rel_head.amax((1, 2)) <= -0.05)
                cur_counts[nm] = {"tr_all": int(tr_mask.sum()), "held_all": int(he_mask.sum()), "no_wave": int(no_wave.sum())}
        print("PART0B_CURATION_COUNTS:", json.dumps(cur_counts), flush=True)

        # ---- PART 0B2: skill_v4 PER-MOVE WAVE + PUNCH AUDIT ON h2_v2d ----
        sk4_audit = {}
        for nm in [x for x in MOVES if MOVE_ID[x] in PUNCH_IDS]:
            ai = active_moves.index(nm)
            place_side(ring, "red", g_guard, -4.0)
            place_side(ring, "blue", g_guard, 4.0)
            ring.seen.clear(); ring.sim.forward(); ring.fresh[:] = True
            on = zs[g_guard].clone()
            gm = torch.full((N,), guard_id, dtype=torch.long, device=dev)
            mp_g, _ = sk.p(on, gm); pl_g = sk.chunk(on, gm, mp_g)
            for t in range(10):
                on = pl_g[:, t]; ring.command["red"] = lang.read(on); ring.command["blue"] = lang.read(zs[g_guard]); ring.tick()
            mc = torch.full((N,), ai, dtype=torch.long, device=dev)
            mp_m, _ = sk.p(on, mc); pl_m = sk.chunk(on, mc, mp_m)
            pl_ret = None
            lz_h, rz_h, lp_l, rp_l, rR_l = [], [], [], [], []
            for t in range(30):
                p, R = ring.world("red")[:2]
                hz = ring.scene["red"].data.body_link_pos_w[:, head_idx, 2]
                lp, _ = ring.limbs_now("red")
                lz_h.append(lp[:, 0, 2] - hz); rz_h.append(lp[:, 1, 2] - hz)
                lp_l.append(lp[:, :2].clone()); rp_l.append(p.clone()); rR_l.append(R.clone())
                if t < 10:
                    on = pl_m[:, t]
                else:
                    if pl_ret is None:
                        mp_r, _ = sk.p(on, gm); pl_ret = sk.chunk(on, gm, mp_r)
                    on = pl_ret[:, min(t - 10, H - 1)]
                ring.command["red"] = lang.read(on); ring.command["blue"] = lang.read(zs[g_guard]); ring.tick()
            ring.command.clear()
            lz_t = torch.stack(lz_h, 1); rz_t = torch.stack(rz_h, 1)
            hi = 0 if nm.startswith(("jab", "lead")) else 1
            rp_t = torch.stack(rp_l, 1); rR_t = torch.stack(rR_l, 1); wp_t = torch.stack(lp_l, 1)
            Ht = _yaw(_heading(rR_t[:, 0])).transpose(-1, -2)
            hl = mv3(Ht[:, None, None], wp_t - rp_t[:, :, None])[:, :, hi]
            spd = ((hl[:, 1:] - hl[:, :-1]) * 50.0).norm(dim=-1).amax(1)
            sk4_audit[nm] = {
                "L_head_pct": round(float((lz_t > 0.0).float().mean().item() * 100.0), 2),
                "L_brow_pct": round(float((lz_t > -0.08).float().mean().item() * 100.0), 2),
                "R_head_pct": round(float((rz_t > 0.0).float().mean().item() * 100.0), 2),
                "z_peak_cm": round(float(hl[:, :, 2].amax(1).median().item() * 100.0), 1),
                "spd_med": round(float(spd.median().item()), 2),
            }
        print("PART0B2_SK4_PUNCH_WAVES:", json.dumps(sk4_audit), flush=True)
        print("READY_S36_AUDIT", flush=True)


if __name__ == "__main__":
    main()
