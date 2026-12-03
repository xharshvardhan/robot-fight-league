"""Session 32 Stage 0: Full 5-Layer Punch-Quality & Target-Steerability Stack Audit.

Diagnoses why Coach punch_quality has stayed at 3-4 across Sessions 24-31 ("arm-only pushed
punches, lingering extended fist, no hip/shoulder rotation, straight-line head hunting,
no hooks/body shots/combos") by measuring the EXACT SAME metrics across every layer:
  Layer 0: Raw human mocap clips in data/box_h2 (kinematic ground truth)
  Layer 1: Trackers directly following raw clips (h2_v1 vs h2_v2d_ar18)
  Layer 2: 32-D move_lang (logs/move_v1.pt) reconstruction of raw clips on h2_v2d_ar18
  Layer 3a: Move book (skill_v4.pt) prior_mean execution + strike_hold truncation
            (hold=2/10t -> guard vs hold=3/15t vs full H=20/0.4s chunk)
  Layer 3b: Move book (skill_v4.pt) latent u steerability cone (K=128 random u in [-1.8, 1.8]):
            how many cm left/right (y) and up/down (z) can u actually steer a fist?
  Layer 4: Live RL fighters (sp_v15b on h2_v1, sp_v31a_s0 & sp_v31c on h2_v2d_ar18):
            hip/shoulder rotation, peak speed, extension dwell & snap-back time, hook arc,
            combo chaining (<0.6s), and real-head error decomposition.

Run (~3-4 min on A100):
  PYTHONPATH=src:tools_s ROBOT=h2 SEE=1 VIEW=140 MUJOCO_GL=egl python tools_s/diag_s32_punch_stack.py
"""
import argparse
import json
import math
import re

import torch

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3, quat_to_mat
from brain import Steady
from diag_punch_aiming import get_target_body_ids, reset_pair
from label_moves import H, MOVE_ID, MOVE_ID_22, PUNCH_IDS, label_motion_lib
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from ring import CLOSE_LO, SIZE, STRIKE_V, STRIKER, Ring, _heading, _wrap, _yaw
from skill_vocab import DU, EXEC, load_skill_vocab


PUNCH_MOVES = ("jab_head", "cross_head", "lead_hook", "rear_hook", "rear_uppercut", "cross_body")


def _body_yaw(quat_w):
    return _heading(quat_to_mat(quat_w))


def _shoulder_yaw(arms_w):
    # arms_w: [N, 4, 3] = [L_sh, R_sh, L_el, R_el]; L_sh - R_sh points +y when facing +x
    v = arms_w[:, 0, :2] - arms_w[:, 1, :2]
    return torch.atan2(-v[:, 0], v[:, 1])


def _place_solo(ring, f0):
    N, dev, m = ring.N, ring.dev, ring.motion
    ids = torch.arange(N, device=dev)
    xy_r = torch.zeros(N, 2, device=dev)
    xy_b = torch.tensor([3.5, 0.0], device=dev).expand(N, 2)
    ring.command.clear()
    for s, f, xy, hd in (("red", f0, xy_r, torch.zeros(N, device=dev)), ("blue", f0, xy_b, torch.full((N,), math.pi, device=dev))):
        ring._anchor(s, ids, f, xy, hd)
        p, R, v, w, q, qd = m.ref_state(f)
        e = ring.scene[s]
        e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
        e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
        e.write_joint_position_to_sim(q)
        e.write_joint_velocity_to_sim(qd)
        e.set_joint_position_target(q)
        ring.a_prev[s][:] = 0.0
    ring.seen.clear()
    ring.sim.forward()
    ring.fresh[:] = True


def _measure_punch_trace(rp, rR, torso_yaw, sh_yaw, wp, wv, hi, dt=0.02):
    """rp:[N,T,3], rR:[N,T,3,3], torso_yaw/sh_yaw:[N,T], wp/wv:[N,T,2,3]."""
    N, T, _ = rp.shape
    dev = rp.device
    ar = torch.arange(N, device=dev)
    hd0 = _heading(rR[:, 0])
    Ht0 = _yaw(hd0).transpose(-1, -2)

    # Hand position & velocity in start heading frame relative to instantaneous pelvis
    h_loc = mv3(Ht0[:, None], wp[:, :, hi] - rp)  # [N, T, 3]
    hv_loc = mv3(Ht0[:, None], wv[:, :, hi])      # [N, T, 3]
    spd = wv[:, :, hi].norm(dim=-1)               # [N, T]

    # Peak extension (max forward x in ticks 2..20)
    t_pk = 2 + h_loc[:, 2:min(22, T), 0].argmax(1)
    x0 = h_loc[:, 0, 0]
    x_pk = h_loc[ar, t_pk, 0]
    y_pk = h_loc[ar, t_pk, 1]
    z_pk = h_loc[ar, t_pk, 2]
    dx_ext = x_pk - x0

    # Retraction after peak: does hand pull back >=50% of dx_ext within 12 ticks (0.24s) of peak?
    retract_ms = []
    retracted_ok = []
    ext_dwell_ms = []
    for i in range(N):
        tp = int(t_pk[i].item())
        ext_i = float(dx_ext[i].item())
        thr_ret = float(x0[i].item()) + 0.50 * max(0.10, ext_i)
        # Dwell above 75% extension
        thr_hi = float(x0[i].item()) + 0.75 * max(0.10, ext_i)
        dwell = int((h_loc[i, :min(T, 30), 0] >= thr_hi).sum().item())
        ext_dwell_ms.append(dwell * dt * 1000.0)
        # First tick after peak returning below 50% extension
        post = h_loc[i, tp:min(T, tp + 18), 0]
        hit = (post <= thr_ret).nonzero(as_tuple=False)
        if len(hit):
            retract_ms.append(int(hit[0].item()) * dt * 1000.0)
            retracted_ok.append(1.0)
        else:
            retract_ms.append(18 * dt * 1000.0)
            retracted_ok.append(0.0)

    # Hip (pelvis) & shoulder yaw rotation over ticks 0..t_pk+2
    pel_yaw = _heading(rR)  # [N, T]
    d_pel = _wrap(pel_yaw - pel_yaw[:, :1]).abs().amax(1) * (180.0 / math.pi)
    d_tor = _wrap(torso_yaw - torso_yaw[:, :1]).abs().amax(1) * (180.0 / math.pi)
    d_sh = _wrap(sh_yaw - sh_yaw[:, :1]).abs().amax(1) * (180.0 / math.pi)
    sh_vel = (_wrap(sh_yaw[:, 1:] - sh_yaw[:, :-1]).abs() / dt).amax(1) * (180.0 / math.pi)
    # Lateral arc (for hooks): range of y in ticks 0..t_pk+4
    y_arc = (h_loc[:, :min(22, T), 1].amax(1) - h_loc[:, :min(22, T), 1].amin(1))
    # Level drop (pelvis z drop for body punches)
    pel_drop = (rp[:, 0, 2] - rp[:, :min(22, T), 2].amin(1))

    med = lambda x: round(float(torch.tensor(x, dtype=torch.float32).median().item()), 2) if not torch.is_tensor(x) else round(float(x.median().item()), 2)
    return {
        "reach_x_cm": round(float(x_pk.median().item()) * 100, 1),
        "dx_ext_cm": round(float(dx_ext.median().item()) * 100, 1),
        "t_peak_ms": round(float(t_pk.float().median().item()) * dt * 1000, 0),
        "spd_peak_m_s": round(float(spd[:, :min(22, T)].amax(1).median().item()), 2),
        "pel_yaw_deg": med(d_pel),
        "torso_yaw_deg": med(d_tor),
        "sh_yaw_deg": med(d_sh),
        "sh_yaw_vel_dps": round(float(sh_vel.median().item()), 0),
        "y_arc_cm": round(float(y_arc.median().item()) * 100, 1),
        "pel_drop_cm": round(float(pel_drop.median().item()) * 100, 1),
        "ext_dwell_ms": round(float(torch.tensor(ext_dwell_ms).median().item()), 0),
        "retract_ms": round(float(torch.tensor(retract_ms).median().item()), 0),
        "retract_pct": round(sum(retracted_ok) / max(1, len(retracted_ok)), 3),
        "z_peak_cm": round(float(z_pk.median().item()) * 100, 1),
    }


@torch.no_grad()
def run_layer_clip_audit(ring, lang, lk, sk, sck, pools, guard_pool, mode="raw_mocap", hold_ticks=20, T_run=32):
    """Evaluate all PUNCH_MOVES for one layer mode."""
    N, dev, m = ring.N, ring.dev, ring.motion
    bn = [x.split("/")[-1] for x in ring.scene["red"].body_names]
    torso_idx = bn.index("torso_link")
    am = sck["active_moves"]
    gid = am.index("bounce_guard")
    out = {}

    for mv in PUNCH_MOVES:
        if mv not in pools or len(pools[mv]) == 0:
            continue
        hi = 0 if mv.startswith(("jab", "lead")) else 1
        torch.manual_seed(100 + MOVE_ID_22[mv])
        if mode.startswith("skill_"):
            # Start from real guard frame (just like live fights!)
            f0 = guard_pool[torch.randint(len(guard_pool), (N,), device=dev)]
        else:
            pool = pools[mv]
            f0 = pool[torch.randint(len(pool), (N,), device=dev)]

        _place_solo(ring, f0)
        Y_r, o_r = ring.Y["red"].clone(), ring.o["red"].clone()
        on_r = lang.write(move_lang.commands(m, f0, lk["G"]))
        on_b = on_r.clone()
        mid = am.index(mv) if mv in am else gid
        m_t = torch.full((N,), mid, dtype=torch.long, device=dev)
        g_t = torch.full((N,), gid, dtype=torch.long, device=dev)

        plan_p = None
        plan_g = None
        if mode.startswith("skill_"):
            mp, _ = sk.p(on_r, m_t)
            plan_p = sk.chunk(on_r, m_t, mp)

        rp_l, rR_l, ty_l, sy_l, wp_l, wv_l = [], [], [], [], [], []
        prev_wp = None
        for t in range(T_run):
            if mode == "raw_mocap":
                ft = torch.minimum(f0 + t, m.clip_end[m.clip_id[f0]] - 1)
                p, R, v, w, q, qd = m.ref_state(ft)
                e = ring.scene["red"]
                e.write_root_link_pose_to_sim(torch.cat((mv3(Y_r, p) + o_r, mat_to_quat(Y_r @ R)), -1))
                e.write_root_link_velocity_to_sim(torch.cat((mv3(Y_r, v), mv3(Y_r, w)), -1))
                e.write_joint_position_to_sim(q)
                e.write_joint_velocity_to_sim(qd)
                ring.sim.forward()
                pw, Rw = ring.world("red")[:2]
                wp, _ = ring.limbs_now("red")
                wv = ((wp - prev_wp) / 0.02) if prev_wp is not None else torch.zeros_like(wp)
                prev_wp = wp.clone()
            else:
                if mode == "tracker_raw":
                    ring.command.clear()
                elif mode == "move_lang":
                    ft = torch.minimum(f0 + t, m.clip_end[m.clip_id[f0]] - 1)
                    z_ft = lang.write(move_lang.commands(m, ft, lk["G"]))
                    ring.command["red"] = lang.read(z_ft)
                    ring.command["blue"] = lang.read(on_b)
                elif mode == "skill_hold_to_guard":
                    if t < hold_ticks:
                        on_r = plan_p[:, min(t, plan_p.shape[1] - 1)]
                    else:
                        if (t - hold_ticks) % EXEC == 0:
                            mg, _ = sk.p(on_r, g_t)
                            plan_g = sk.chunk(on_r, g_t, mg)
                        on_r = plan_g[:, (t - hold_ticks) % EXEC]
                    ring.command["red"] = lang.read(on_r)
                    ring.command["blue"] = lang.read(on_b)
                elif mode == "skill_repeat_punch":
                    # Simulates planner re-picking the same punch at strike_hold=2 (t=10)
                    if t < hold_ticks:
                        on_r = plan_p[:, min(t, plan_p.shape[1] - 1)]
                    elif t < 2 * hold_ticks:
                        if t == hold_ticks:
                            mp2, _ = sk.p(on_r, m_t)
                            plan_p = sk.chunk(on_r, m_t, mp2)
                        on_r = plan_p[:, min(t - hold_ticks, plan_p.shape[1] - 1)]
                    else:
                        if (t - 2 * hold_ticks) % EXEC == 0:
                            mg, _ = sk.p(on_r, g_t)
                            plan_g = sk.chunk(on_r, g_t, mg)
                        on_r = plan_g[:, (t - 2 * hold_ticks) % EXEC]
                    ring.command["red"] = lang.read(on_r)
                    ring.command["blue"] = lang.read(on_b)
                ring.contacts = []
                ring.tick()
                pw, Rw = ring.world("red")[:2]
                wp, wv = ring.limbs_now("red")

            d = ring.scene["red"].data
            ty = _body_yaw(d.body_link_quat_w[:, torso_idx])
            sy = _shoulder_yaw(ring.arms_now("red"))
            rp_l.append(pw.clone())
            rR_l.append(Rw.clone())
            ty_l.append(ty.clone())
            sy_l.append(sy.clone())
            wp_l.append(wp[:, :2].clone())
            wv_l.append(wv[:, :2].clone())

        ring.command.clear()
        out[mv] = _measure_punch_trace(
            torch.stack(rp_l, 1), torch.stack(rR_l, 1),
            torch.stack(ty_l, 1), torch.stack(sy_l, 1),
            torch.stack(wp_l, 1), torch.stack(wv_l, 1), hi,
        )
    return out


@torch.no_grad()
def skill_u_steerability_cone(ring, lang, lk, sk, sck, guard_pool, n_starts=8, K_u=16):
    """Measure the ACTUAL reachable 3D fist cone across K_u random u samples in [-1.8, 1.8] from identical guard starts!"""
    assert n_starts * K_u == ring.N
    N, dev, m = ring.N, ring.dev, ring.motion
    am = sck["active_moves"]
    ar = torch.arange(N, device=dev)
    out = {}

    for mv in PUNCH_MOVES:
        if mv not in am:
            continue
        hi = 0 if mv.startswith(("jab", "lead")) else 1
        mid = am.index(mv)
        torch.manual_seed(777 + mid)
        f_g = guard_pool[torch.randint(len(guard_pool), (n_starts,), device=dev)]
        f0 = f_g.repeat_interleave(K_u)
        _place_solo(ring, f0)
        on_r = lang.write(move_lang.commands(m, f0, lk["G"]))
        on_b = on_r.clone()
        m_t = torch.full((N,), mid, dtype=torch.long, device=dev)

        # Spread u across [-1.8, 1.8] (std=1.2) with k=0 being prior_mean u=0
        u = (1.2 * torch.randn(n_starts, K_u, DU, device=dev)).clamp(-1.8, 1.8)
        u[:, 0] = 0.0
        mp, lp = sk.p(on_r, m_t)
        plan = sk.chunk(on_r, m_t, mp + lp.exp() * u.reshape(N, DU))

        h_loc_l, spd_l, fell = [], [], torch.zeros(N, dtype=torch.bool, device=dev)
        p0, R0 = ring.world("red")[:2]
        Ht0 = _yaw(_heading(R0)).transpose(-1, -2)
        for t in range(H):
            ring.command["red"] = lang.read(plan[:, t])
            ring.command["blue"] = lang.read(on_b)
            ring.contacts = []
            ring.tick()
            pw, _ = ring.world("red")[:2]
            wp, wv = ring.limbs_now("red")
            fell |= (pw[:, 2] < 0.50 * SIZE)
            h_loc_l.append(mv3(Ht0, wp[:, hi] - pw))
            spd_l.append(wv[:, hi].norm(dim=-1))
        ring.command.clear()

        h_t = torch.stack(h_loc_l, 1)  # [N, H, 3]
        sp_t = torch.stack(spd_l, 1)
        tp = 2 + h_t[:, 2:16, 0].argmax(1)
        pk = h_t[ar, tp].reshape(n_starts, K_u, 3)  # [G, K_u, 3]
        vpk = sp_t[:, :16].amax(1).reshape(n_starts, K_u)
        ok = (~fell).reshape(n_starts, K_u)

        # Within each identical guard start, measure max-min and p90-p10 span of fist (x, y, z) at peak!
        x_span, y_span, z_span, y_std, z_std = [], [], [], [], []
        y_base, z_base = [], []
        for g in range(n_starts):
            m_ok = ok[g] & (vpk[g] > 1.5)
            if int(m_ok.sum().item()) >= 4:
                pts = pk[g, m_ok]
                x_span.append((pts[:, 0].max() - pts[:, 0].min()).item() * 100)
                y_span.append((pts[:, 1].max() - pts[:, 1].min()).item() * 100)
                z_span.append((pts[:, 2].max() - pts[:, 2].min()).item() * 100)
                y_std.append(pts[:, 1].std().item() * 100)
                z_std.append(pts[:, 2].std().item() * 100)
                y_base.append(pk[g, 0, 1].item() * 100)
                z_base.append(pk[g, 0, 2].item() * 100)
        mean = lambda xs: round(sum(xs) / max(1, len(xs)), 1)
        out[mv] = {
            "x_span_cm": mean(x_span),
            "y_span_cm": mean(y_span),
            "z_span_cm": mean(z_span),
            "y_std_cm": mean(y_std),
            "z_std_cm": mean(z_std),
            "base_y_cm": mean(y_base),
            "base_z_cm": mean(z_base),
            "valid_frac": round(float((ok & (vpk > 1.5)).float().mean().item()), 3),
        }
    return out


@torch.no_grad()
def live_fighter_punch_quality(ring, lang, lk, planner_path, foe_path, bouts=128, seconds=9.0):
    """Measure live-fight hip/shoulder rotation, retraction dwell, combo chaining (<0.6s), and body/hook share."""
    dev, N, T = ring.dev, bouts, int(seconds * 50)
    m = ring.motion
    bn = [x.split("/")[-1] for x in ring.scene["red"].body_names]
    torso_idx = bn.index("torso_link")
    head_b_idx, _ = get_target_body_ids(ring, "blue")

    torch.manual_seed(0)
    g_r = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    g_b = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    r = SIZE * (0.8 + 0.9 * torch.rand(N, device=dev))
    th = math.radians(30.0) * (2 * torch.rand(N, device=dev) - 1)
    xy_r = torch.zeros(N, 2, device=dev)
    xy_b = torch.stack((r * torch.cos(th), r * torch.sin(th)), -1)
    reset_pair(ring, g_r, g_b, xy_r, torch.zeros(N, device=dev), xy_b, th + math.pi)

    net_r, ck_r = load_planner(planner_path, dev)
    sk_r, sck_r = load_skill_vocab(ck_r["skill"], dev)
    red = PlannerDriver(net_r, ck_r, sk_r, sck_r, ring, "red", lang, lang.write(move_lang.commands(m, g_r, lk["G"])), delay=1, tau=0.85, u_clip=1.8, sample=True)

    net_b, ck_b = load_planner(foe_path, dev)
    sk_b, sck_b = load_skill_vocab(ck_b["skill"], dev)
    blue = PlannerDriver(net_b, ck_b, sk_b, sck_b, ring, "blue", lang, lang.write(move_lang.commands(m, g_b, lk["G"])), delay=1, tau=0.85, u_clip=1.8, sample=True)

    steady = Steady(ring)
    hp_l, hv_l, pel_y_l, tor_y_l, sh_y_l, th_l, mv_l = [], [], [], [], [], [], []
    am = sck_r["active_moves"]
    for _ in range(T):
        red.step()
        blue.step()
        ring.contacts = []
        ring.tick()
        steady.see(("red",))
        pr, Rr = ring.world("red")[:2]
        wp, wv = ring.limbs_now("red")
        Ht = _yaw(_heading(Rr)).transpose(-1, -2)
        d = ring.scene["red"].data
        hp_l.append(mv3(Ht[:, None], wp[:, :2] - pr[:, None]))
        hv_l.append(mv3(Ht[:, None], wv[:, :2]))
        pel_y_l.append(_heading(Rr))
        tor_y_l.append(_body_yaw(d.body_link_quat_w[:, torso_idx]))
        sh_y_l.append(_shoulder_yaw(ring.arms_now("red")))
        tgt_h = ring.scene["blue"].data.body_link_pos_w[:, head_b_idx]
        th_l.append(mv3(Ht, tgt_h - pr))
        mv_l.append(red.m_prev.clone())
    ring.command.clear()

    hp_t = torch.stack(hp_l, 0)       # [T, N, 2, 3]
    hv_t = torch.stack(hv_l, 0)       # [T, N, 2, 3]
    py_t = torch.stack(pel_y_l, 0)    # [T, N]
    ty_t = torch.stack(tor_y_l, 0)    # [T, N]
    sy_t = torch.stack(sh_y_l, 0)     # [T, N]
    th_t = torch.stack(th_l, 0)       # [T, N, 3]
    mv_t = torch.stack(mv_l, 0)       # [T, N]

    # Detect punches per bout, measure rotation, speed, dwell, retraction, combos (<0.6s between distinct punches)
    spd_pk, sh_rot, tor_rot, pel_rot, ret_ms, ret_ok, dwell_ms, d_head, combos, total_ex = [], [], [], [], [], [], [], [], 0, 0
    left_p, right_p, hook_p, body_p = 0, 0, 0, 0
    for n in range(N):
        events = []
        for h in range(2):
            v = hv_t[:, n, h, 0]
            cross = ((v[1:] > 1.8) & (v[:-1] <= 1.8)).nonzero(as_tuple=False).squeeze(-1) + 1
            last_t = -20
            for t0 in cross.tolist():
                if t0 - last_t < 15 or t0 + 25 >= T:
                    continue
                last_t = t0
                tp = t0 + int(hp_t[t0:t0 + 15, n, h, 0].argmax().item())
                events.append((t0, tp, h))
                if h == 0:
                    left_p += 1
                else:
                    right_p += 1
                mname = am[int(mv_t[min(tp, T - 1), n].item())]
                if "hook" in mname:
                    hook_p += 1
                if mname.endswith("_body"):
                    body_p += 1

                # Rotation over [t0-3 .. tp+2]
                a0, a1 = max(0, t0 - 3), min(T, tp + 3)
                sh_rot.append(float(_wrap(sy_t[a0:a1, n] - sy_t[a0, n]).abs().max().item()) * (180.0 / math.pi))
                tor_rot.append(float(_wrap(ty_t[a0:a1, n] - ty_t[a0, n]).abs().max().item()) * (180.0 / math.pi))
                pel_rot.append(float(_wrap(py_t[a0:a1, n] - py_t[a0, n]).abs().max().item()) * (180.0 / math.pi))
                spd_pk.append(float(hv_t[t0:t0 + 15, n, h].norm(dim=-1).max().item()))
                d_head.append(float((hp_t[tp, n, h] - th_t[tp, n]).norm().item()))

                # Retraction & dwell
                x_base = float(hp_t[max(0, t0 - 2), n, h, 0].item())
                x_pk = float(hp_t[tp, n, h, 0].item())
                dx = max(0.10, x_pk - x_base)
                post = hp_t[tp:min(T, tp + 18), n, h, 0]
                hit = (post <= x_base + 0.50 * dx).nonzero(as_tuple=False)
                if len(hit):
                    ret_ms.append(int(hit[0].item()) * 20.0)
                    ret_ok.append(1.0)
                else:
                    ret_ms.append(360.0)
                    ret_ok.append(0.0)
                # Extended dwell >= 0.35 m forward around peak
                w_ext = hp_t[max(0, t0):min(T, tp + 20), n, h, 0]
                dwell_ms.append(int((w_ext >= 0.35).sum().item()) * 20.0)

        # Count 2+ punch chains separated by <= 0.60 s (30 ticks)
        events.sort()
        i = 0
        while i < len(events):
            total_ex += 1
            j = i + 1
            while j < len(events) and (events[j][0] - events[j - 1][0]) <= 30:
                j += 1
            if j - i >= 2:
                combos += 1
            i = j

    med = lambda xs: round(float(torch.tensor(xs, dtype=torch.float32).median().item()), 2) if xs else 0.0
    tot_p = max(1, left_p + right_p)
    return {
        "punches_per_bout": round((left_p + right_p) / N, 2),
        "left_punch_share": round(left_p / tot_p, 3),
        "hook_move_share": round(hook_p / tot_p, 3),
        "body_move_share": round(body_p / tot_p, 3),
        "combo_exchange_pct": round(combos / max(1, total_ex), 3),
        "within_25cm_head_pct": round(sum(1 for x in d_head if x < 0.25) / max(1, len(d_head)), 3),
        "spd_peak_med_m_s": med(spd_pk),
        "pel_yaw_med_deg": med(pel_rot),
        "torso_yaw_med_deg": med(tor_rot),
        "sh_yaw_med_deg": med(sh_rot),
        "ext_dwell_ms": med(dwell_ms),
        "retract_ms": med(ret_ms),
        "retract_pct": round(sum(ret_ok) / max(1, len(ret_ok)), 3),
        "steady": steady.report(),
    }


def main():
    dev, N = "cuda:0", 128
    lang, lk = move_lang.load("logs/move_v1.pt", dev)
    sk, sck = load_skill_vocab("logs/skill_v4.pt", dev)

    # Ring 1: h2_v2d_ar18 (solo + frozen-foe live fights)
    ring_v2d = Ring(N, "logs/h2_v2d_ar18/ckpt_002500.pt", "data/box_h2", dev, ckpt_blue="logs/h2_v1/ckpt_008000.pt")
    ring_v2d.reset = lambda i: None
    m = ring_v2d.motion
    allf = torch.arange(m.root_p.shape[0], device=dev)
    raw22 = label_motion_lib(m, ring_v2d.limbs, h=H, extended=True)
    left = m.clip_end[m.clip_id] - allf
    cstart = m.clip_start[m.clip_id]
    prev5 = torch.maximum(allf - 5, cstart)
    valid = (left > 45) & (raw22 >= 0) & (m.root_p[:, 2] > 0.65 * SIZE)
    is_onset = (raw22 >= 0) & (raw22 != raw22[prev5])

    pools = {}
    for mv in PUNCH_MOVES:
        op = allf[valid & (raw22 == MOVE_ID_22[mv]) & is_onset]
        pools[mv] = op if len(op) >= 32 else allf[valid & (raw22 == MOVE_ID_22[mv])]
    guard_pool = allf[valid & (raw22 == MOVE_ID_22["bounce_guard"])]

    rep = {}
    rep["layer0_raw_mocap"] = run_layer_clip_audit(ring_v2d, lang, lk, sk, sck, pools, guard_pool, mode="raw_mocap")
    rep["layer1_tracker_h2_v2d"] = run_layer_clip_audit(ring_v2d, lang, lk, sk, sck, pools, guard_pool, mode="tracker_raw")
    rep["layer2_move_lang_v1_on_h2_v2d"] = run_layer_clip_audit(ring_v2d, lang, lk, sk, sck, pools, guard_pool, mode="move_lang")
    rep["layer3a_skill_v4_hold2_to_guard"] = run_layer_clip_audit(ring_v2d, lang, lk, sk, sck, pools, guard_pool, mode="skill_hold_to_guard", hold_ticks=10)
    rep["layer3a_skill_v4_hold3_to_guard"] = run_layer_clip_audit(ring_v2d, lang, lk, sk, sck, pools, guard_pool, mode="skill_hold_to_guard", hold_ticks=15)
    rep["layer3a_skill_v4_full20_to_guard"] = run_layer_clip_audit(ring_v2d, lang, lk, sk, sck, pools, guard_pool, mode="skill_hold_to_guard", hold_ticks=20)
    rep["layer3a_skill_v4_hold2_repeat"] = run_layer_clip_audit(ring_v2d, lang, lk, sk, sck, pools, guard_pool, mode="skill_repeat_punch", hold_ticks=10)
    rep["layer3b_skill_v4_u_cone"] = skill_u_steerability_cone(ring_v2d, lang, lk, sk, sck, guard_pool, n_starts=8, K_u=16)

    rep["layer4_live_sp_v31a_s0_h2v2d"] = live_fighter_punch_quality(
        ring_v2d, lang, lk, "logs/planner_sp_v31a_h2v2d_v15b.pt", "logs/planner_sp_v15b_jerk28w2.pt",
    )
    rep["layer4_live_sp_v31c_aim20_h2v2d"] = live_fighter_punch_quality(
        ring_v2d, lang, lk, "logs/planner_sp_v31c_h2v2d_aim20.pt", "logs/planner_sp_v15b_jerk28w2.pt",
    )
    del ring_v2d
    torch.cuda.empty_cache()

    # Ring 2: h2_v1 (Layer 1 tracker + Layer 4 frozen leader sp_v15b)
    ring_v1 = Ring(N, "logs/h2_v1/ckpt_008000.pt", "data/box_h2", dev)
    ring_v1.reset = lambda i: None
    rep["layer1_tracker_h2_v1"] = run_layer_clip_audit(ring_v1, lang, lk, sk, sck, pools, guard_pool, mode="tracker_raw")
    rep["layer4_live_sp_v15b_h2v1"] = live_fighter_punch_quality(
        ring_v1, lang, lk, "logs/planner_sp_v15b_jerk28w2.pt", "logs/planner_sp_v15b_jerk28w2.pt",
    )
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
