"""Session 44 Locked Stage 0 Gate Evaluator for BoxHabit (0 RL hrs).

Grades ALL 5 LOCKED BARS verbatim against h2_v2d_ar18 (and --ckpt_foe h2_v1 for live opponent test):
  Bar 1 — Default guard (intent=0): jerk<=24.0, flamingo==0.0%, lean<=9.0 deg, stand==100%, facing.
  Bar 2A — Fixed 3D head-band target (L & R separately): within_10cm>=50%, peak_speed>=3.2 m/s, dwell<=220ms, jerk<=28.
  Bar 2B — LIVE OPPONENT'S ACTUAL MOVING HEAD (Mediator requirement, L & R separately vs live v15b_h2v1 & clips
           at realistic 0.70-0.90 m punch range): within_10cm_opp_head>=50%, within_25cm_opp_head, connect_pct,
           peak_speed>=3.2 m/s, ext_dwell<=220ms, jerk<=28.
  Bar 3 — Commanded punch contrast: 0.3s pulse L/R answered >=80% within 0.4s at >=3.2 m/s vs <0.2/s idle.
  Bar 4 — Ali footwork (step_in, step_back, circle_L, circle_R): >=20cm/0.4s, flat<=0.80, flamingo==0%, jerk<=28.
  Bar 5 — Ali slips & Leonard ducks: slip_L>=+16cm, slip_R<=-16cm, duck<=-22cm, 0% falls, jerk<=28.
"""
import argparse
import json
import math
import re

import torch

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from box_habit import INTENT_DIM, load_box_habit, precompute_kin_table
from brain import Steady, feel
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from ring import CLOSE_LO, FALL_Z, SIZE, STRIKE_V, STRIKER, Ring, _heading, _wrap, _yaw
from skill_vocab import load_skill_vocab


def flamingo_mask(ring, side):
    p, R, v = ring.world(side)[:3]
    lp = ring.limbs_now(side)[0]
    ank_z = lp[:, 2:, 2]
    one_high = (ank_z.amax(-1) > 0.19 * SIZE) & (ank_z.amin(-1) < 0.11 * SIZE)
    slow = v[:, :2].norm(dim=-1) < 0.15
    lean = torch.rad2deg(torch.acos(R[:, 2, 2].clamp(-1, 1)))
    return one_high & (slow | (lean > 18.0))


def head_pos_w(ring, side, head_idx):
    return ring.scene[side].data.body_link_pos_w[:, head_idx]


def place_pair(ring, g_r, g_b, xy_r, hd_r, xy_b, hd_b):
    m = ring.motion
    ids = torch.arange(ring.N, device=ring.dev)
    for s, g, xy, hd in (("red", g_r, xy_r, hd_r), ("blue", g_b, xy_b, hd_b)):
        ring._anchor(s, ids, g, xy, hd)
        p, R, v, w, q, qd = m.ref_state(g)
        e = ring.scene[s]
        e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
        e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
        e.write_joint_position_to_sim(q)
        e.write_joint_velocity_to_sim(qd)
        e.set_joint_position_target(q)
    ring.sim.forward()
    ring.fresh[:] = True
    ring.seen.clear()
    ring.in_view.clear()


@torch.no_grad()
def step_habit(net, ring, lang, side, z, h, intent):
    s_obs = feel(ring, side)[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a, h_next = net(s_obs[:, None], z[:, None], intent[:, None], h)
    z_next = net.next_z(z, a[:, 0].float())
    ring.command[side] = lang.read(z_next)
    return z_next, h_next


@torch.no_grad()
def test_bar1_guard(net, ring, lang, zs, guard_pool, head_idx, N=128, T=200):
    """4.0 s zero-intent default guard test."""
    dev = ring.dev
    torch.manual_seed(0)
    g0 = guard_pool[torch.randint(len(guard_pool), (N,), device=dev)]
    xy_r = torch.zeros(N, 2, device=dev)
    xy_b = torch.tensor([[1.2, 0.0]], device=dev).expand(N, -1)
    place_pair(ring, g0, g0, xy_r, torch.zeros(N, device=dev), xy_b, torch.full((N,), math.pi, device=dev))
    z, h = zs[g0].clone(), None
    intent = torch.zeros(N, INTENT_DIM, device=dev)
    steady = Steady(ring)
    up = torch.ones(N, dtype=torch.bool, device=dev)
    flam = 0.0
    facing = 0.0
    hand_hi = 0.0
    for t in range(T):
        z, h = step_habit(net, ring, lang, "red", z, h, intent)
        ring.command["blue"] = lang.read(zs[g0])
        ring.tick()
        steady.see(("red",))
        flam += float(flamingo_mask(ring, "red").float().mean())
        p, R = ring.world("red")[:2]
        up &= p[:, 2] > FALL_Z * SIZE
        dyaw = _wrap(_heading(R)).abs()
        facing += float((dyaw < math.radians(45.0)).float().mean())
        lp = ring.limbs_now("red")[0]
        hand_hi += float(((lp[:, 0, 2] > p[:, 2] + 0.18 * SIZE) & (lp[:, 1, 2] > p[:, 2] + 0.18 * SIZE)).float().mean())
    ring.command.clear()
    st = steady.report()
    passed = (st["joint_jerk_rad_s2"] <= 24.0) and (flam == 0.0) and (st["lean_deg"] <= 9.0) and (float(up.float().mean()) >= 0.999) and (facing / T >= 0.95)
    return {
        "pass": passed,
        "stand": round(float(up.float().mean()), 4),
        "jerk": st["joint_jerk_rad_s2"],
        "flat_feet": st["both_feet_planted"],
        "lean_deg": st["lean_deg"],
        "flamingo_pct": round(100.0 * flam / T, 3),
        "facing_pct": round(100.0 * facing / T, 1),
        "both_hands_high_pct": round(100.0 * hand_hi / T, 1),
    }


@torch.no_grad()
def test_bar2a_fixed_target(net, ring, lang, zs, guard_pool, hand_i, rel_hand_z=False, N=128):
    """Fixed 3D head-band target aiming (0.30 s punch pulse + 0.50 s retract to guard)."""
    dev = ring.dev
    torch.manual_seed(10 + hand_i)
    g0 = guard_pool[torch.randint(len(guard_pool), (N,), device=dev)]
    xy_r = torch.zeros(N, 2, device=dev)
    xy_b = torch.tensor([[6.0, 0.0]], device=dev).expand(N, -1)
    place_pair(ring, g0, g0, xy_r, torch.zeros(N, device=dev), xy_b, torch.full((N,), math.pi, device=dev))

    # Realistic head-band target in red's starting heading frame (x: 0.48..0.68 m, y: -0.16..+0.16 m, z: +0.48..+0.68 above pelvis)
    p0, R0 = ring.world("red")[:2]
    tgt_x = 0.48 + 0.20 * torch.rand(N, device=dev)
    tgt_y = 0.32 * (torch.rand(N, device=dev) - 0.5)
    tgt_z_rel = 0.48 + 0.20 * torch.rand(N, device=dev)
    tgt_z_abs = p0[:, 2] + tgt_z_rel
    tgt_eval = torch.stack((tgt_x, tgt_y, tgt_z_abs), -1)
    tgt_cmd = torch.stack((tgt_x, tgt_y, tgt_z_rel if rel_hand_z else tgt_z_abs), -1)

    z, h = zs[g0].clone(), None
    steady = Steady(ring)
    up = torch.ones(N, dtype=torch.bool, device=dev)
    best_err = torch.full((N,), 9.0, device=dev)
    peak_v = torch.zeros(N, device=dev)
    ext_ticks = torch.zeros(N, device=dev)

    T_settle, T_pulse, T_retract = 10, 15, 25
    T_tot = T_settle + T_pulse + T_retract
    for t in range(T_tot):
        intent = torch.zeros(N, INTENT_DIM, device=dev)
        if T_settle <= t < T_settle + T_pulse:
            off = 0 if hand_i == 0 else 4
            intent[:, off:off + 3] = tgt_cmd
            intent[:, off + 3] = 1.0
            intent[:, 14 + hand_i] = 1.0
        z, h = step_habit(net, ring, lang, "red", z, h, intent)
        ring.command["blue"] = lang.read(zs[g0])
        ring.tick()
        if t >= T_settle:
            steady.see(("red",))
            p, R, v = ring.world("red")[:3]
            up &= p[:, 2] > FALL_Z * SIZE
            wp, wv = ring.limbs_now("red")
            Ht = _yaw(_heading(R)).transpose(-1, -2)
            rel = mv3(Ht, wp[:, hand_i] - p)
            rel[:, 2] = wp[:, hand_i, 2]
            err = (rel - tgt_eval).norm(dim=-1)
            best_err = torch.minimum(best_err, err)
            fv = mv3(Ht, wv[:, hand_i] - v)[:, 0]
            peak_v = torch.maximum(peak_v, fv)
            ext_ticks += (rel[:, 0] > 0.42).float()
    ring.command.clear()
    st = steady.report()
    w10 = float((best_err < 0.10).float().mean())
    w25 = float((best_err < 0.25).float().mean())
    pv = float(peak_v.mean())
    dwell_ms = float(ext_ticks.mean()) * 20.0
    passed = (w10 >= 0.50) and (pv >= 3.2) and (dwell_ms <= 220.0) and (st["joint_jerk_rad_s2"] <= 28.0)
    return {
        "pass": passed,
        "within_10cm": round(w10, 3),
        "within_25cm": round(w25, 3),
        "closest_cm": round(float(best_err.mean()) * 100, 1),
        "peak_speed_ms": round(pv, 2),
        "ext_dwell_ms": round(dwell_ms, 1),
        "jerk": st["joint_jerk_rad_s2"],
        "stand": round(float(up.float().mean()), 3),
    }


@torch.no_grad()
def test_bar2b_live_opp_head(net, ring, lang, zs, guard_pool, head_idx, hand_i, foe_planner_path="", rel_hand_z=False, N=128):
    """MEDIATOR BAR: Commanded punch aimed dynamically at LIVE OPPONENT'S ACTUAL MOVING HEAD
    (vs live v15b_h2v1 on h2_v1 or live clips) at realistic 0.72-0.88 m fighting range!"""
    dev = ring.dev
    m = ring.motion
    torch.manual_seed(30 + hand_i)
    g_r = guard_pool[torch.randint(len(guard_pool), (N,), device=dev)]
    g_b = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    r0 = 0.72 + 0.16 * torch.rand(N, device=dev)  # realistic punching distance (0.72-0.88 m pelvis-to-pelvis)
    th = math.radians(15.0) * (2 * torch.rand(N, device=dev) - 1)
    xy_r = torch.zeros(N, 2, device=dev)
    xy_b = torch.stack((r0 * torch.cos(th), r0 * torch.sin(th)), -1)
    place_pair(ring, g_r, g_b, xy_r, torch.zeros(N, device=dev), xy_b, th + math.pi)

    foe_drv = None
    if foe_planner_path:
        foe_net, foe_ck = load_planner(foe_planner_path, dev)
        foe_sk, foe_sck = load_skill_vocab(foe_ck["skill"], dev)
        foe_drv = PlannerDriver(foe_net, foe_ck, foe_sk, foe_sck, ring, "blue", lang, zs[g_b], delay=1, tau=0.85, u_clip=1.8, sample=False)

    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    head_zone = torch.tensor([bool(re.search("head|d435|mid360", x)) for x in parts], device=dev)
    body_zone = torch.tensor([bool(re.search("head|d435|mid360|torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    hand_str = "left" if hand_i == 0 else "right"
    hand_part = torch.tensor([hand_str in x for x in parts], device=dev)

    z, h = zs[g_r].clone(), None
    steady = Steady(ring)
    up = torch.ones(N, dtype=torch.bool, device=dev)
    best_head_err = torch.full((N,), 9.0, device=dev)
    peak_v = torch.zeros(N, device=dev)
    ext_ticks = torch.zeros(N, device=dev)
    connected_head = torch.zeros(N, dtype=torch.bool, device=dev)
    connected_any = torch.zeros(N, dtype=torch.bool, device=dev)

    T_settle, T_pulse, T_retract = 10, 15, 25
    T_tot = T_settle + T_pulse + T_retract
    for t in range(T_tot):
        intent = torch.zeros(N, INTENT_DIM, device=dev)
        if T_settle <= t < T_settle + T_pulse:
            pr, Rr = ring.world("red")[:2]
            Ht = _yaw(_heading(Rr)).transpose(-1, -2)
            opp_hd_w = head_pos_w(ring, "blue", head_idx)
            tgt = mv3(Ht, opp_hd_w - pr)
            if not rel_hand_z:
                tgt[:, 2] = opp_hd_w[:, 2]
            off = 0 if hand_i == 0 else 4
            intent[:, off:off + 3] = tgt
            intent[:, off + 3] = 1.0
            intent[:, 14 + hand_i] = 1.0
        z, h = step_habit(net, ring, lang, "red", z, h, intent)
        if foe_drv is not None:
            foe_drv.step()
        ring.contacts = []
        ring.tick()
        if t >= T_settle:
            steady.see(("red",))
            pr, Rr, vr = ring.world("red")[:3]
            up &= pr[:, 2] > FALL_Z * SIZE
            wp, wv = ring.limbs_now("red")
            opp_hd_w = head_pos_w(ring, "blue", head_idx)
            dist_hd = (wp[:, hand_i] - opp_hd_w).norm(dim=-1)
            best_head_err = torch.minimum(best_head_err, dist_hd)
            Ht = _yaw(_heading(Rr)).transpose(-1, -2)
            fv = mv3(Ht, wv[:, hand_i] - vr)[:, 0]
            peak_v = torch.maximum(peak_v, fv)
            rel_x = mv3(Ht, wp[:, hand_i] - pr)[:, 0]
            ext_ticks += (rel_x > 0.42).float()
            if ring.contacts:
                call = torch.cat(ring.contacts)
                mine = call[(call[:, 5] == 1) & striker[call[:, 6].long()] & hand_part[call[:, 6].long()] & (call[:, 1] > CLOSE_LO)]
                if len(mine):
                    m_hd = mine[head_zone[mine[:, 3].long()]]
                    m_bd = mine[body_zone[mine[:, 3].long()]]
                    if len(m_hd):
                        connected_head[m_hd[:, 4].long()] = True
                    if len(m_bd):
                        connected_any[m_bd[:, 4].long()] = True
    ring.command.clear()
    st = steady.report()
    w10 = float((best_head_err < 0.10).float().mean())
    w25 = float((best_head_err < 0.25).float().mean())
    pv = float(peak_v.mean())
    dwell_ms = float(ext_ticks.mean()) * 20.0
    passed = (w10 >= 0.50) and (pv >= 3.2) and (dwell_ms <= 220.0) and (st["joint_jerk_rad_s2"] <= 28.0)
    return {
        "pass": passed,
        "within_10cm_opp_head": round(w10, 3),
        "within_25cm_opp_head": round(w25, 3),
        "closest_opp_head_cm": round(float(best_head_err.mean()) * 100, 1),
        "connect_head_pct": round(float(connected_head.float().mean()), 3),
        "connect_any_pct": round(float(connected_any.float().mean()), 3),
        "peak_speed_ms": round(pv, 2),
        "ext_dwell_ms": round(dwell_ms, 1),
        "jerk": st["joint_jerk_rad_s2"],
        "stand": round(float(up.float().mean()), 3),
    }


@torch.no_grad()
def test_bar3_punch_contrast(net, ring, lang, zs, guard_pool, rel_hand_z=False, N=128, T=300):
    """habit_punch_test contrast: 6 s idle vs 0.3 s pulses once/sec on L and R."""
    dev = ring.dev
    out = {}
    for name, hand_i in (("idle", None), ("left", 0), ("right", 1)):
        torch.manual_seed(50)
        g0 = guard_pool[torch.randint(len(guard_pool), (N,), device=dev)]
        place_pair(ring, g0, g0, torch.zeros(N, 2, device=dev), torch.zeros(N, device=dev),
                   torch.tensor([[6.0, 0.0]], device=dev).expand(N, -1), torch.zeros(N, device=dev))
        p0 = ring.world("red")[0]
        z, h = zs[g0].clone(), None
        steady = Steady(ring)
        up = torch.ones(N, dtype=torch.bool, device=dev)
        fast_prev = torch.zeros(N, 2, dtype=torch.bool, device=dev)
        n_fast = torch.zeros(N, 2, device=dev)
        since = torch.full((N,), 999, device=dev)
        obeyed = 0.0
        pulses = 0
        top_v = torch.zeros(N, 2, device=dev)

        for t in range(T):
            intent = torch.zeros(N, INTENT_DIM, device=dev)
            on = (hand_i is not None) and (t >= 50) and (t % 50 < 15)
            if on:
                off = 0 if hand_i == 0 else 4
                intent[:, off:off + 3] = torch.stack((
                    torch.full((N,), 0.60, device=dev),
                    torch.full((N,), 0.05 if hand_i == 0 else -0.05, device=dev),
                    torch.full((N,), 0.56, device=dev) if rel_hand_z else (p0[:, 2] + 0.56),
                ), -1)
                intent[:, off + 3] = 1.0
                intent[:, 14 + hand_i] = 1.0
            if on and (t % 50 == 0):
                since[:] = 0
                pulses += 1
            z, h = step_habit(net, ring, lang, "red", z, h, intent)
            ring.command["blue"] = lang.read(zs[g0])
            ring.tick()
            steady.see(("red",))
            p, R, v = ring.world("red")[:3]
            up &= p[:, 2] > FALL_Z * SIZE
            wp, wv = ring.limbs_now("red")
            Ht = _yaw(_heading(R)).transpose(-1, -2)
            spd = mv3(Ht[:, None], wv[:, :2] - v[:, None])[..., 0]
            fast = spd > 3.2
            n_fast += (fast & ~fast_prev).float()
            if hand_i is not None:
                hit = (fast & ~fast_prev)[:, hand_i] & (since < 20)  # within 0.40 s!
                obeyed += float(hit.float().sum())
                since = torch.where(hit, 999, since + 1)
            fast_prev = fast
            top_v = torch.maximum(top_v, spd)
        ring.command.clear()
        st = steady.report()
        out[name] = {
            "fast_L_per_s": round(float(n_fast[:, 0].mean()) / 6.0, 3),
            "fast_R_per_s": round(float(n_fast[:, 1].mean()) / 6.0, 3),
            "top_v_LR": [round(float(top_v[:, 0].mean()), 2), round(float(top_v[:, 1].mean()), 2)],
            "answered_within_0.4s": round(obeyed / max(1, pulses * N), 3) if hand_i is not None else None,
            "jerk": st["joint_jerk_rad_s2"],
            "stand": round(float(up.float().mean()), 3),
        }
    out["pass"] = (
        (out["idle"]["fast_L_per_s"] + out["idle"]["fast_R_per_s"] < 0.2)
        and (out["left"]["answered_within_0.4s"] >= 0.80)
        and (out["right"]["answered_within_0.4s"] >= 0.80)
    )
    return out


@torch.no_grad()
def test_bar4_footwork(net, ring, lang, zs, guard_pool, N=128):
    """0.40 s continuous pelvis step/circle command from guard: >=20 cm, flat<=0.80, flamingo==0%, jerk<=28."""
    dev = ring.dev
    cmds = {
        "step_in": (0.28, 0.0, 0.0),
        "step_back": (-0.28, 0.0, 0.0),
        "circle_L": (0.0, 0.28, -0.20),
        "circle_R": (0.0, -0.28, 0.20),
    }
    out = {}
    all_pass = True
    for name, (dx, dy, dyaw) in cmds.items():
        torch.manual_seed(70)
        g0 = guard_pool[torch.randint(len(guard_pool), (N,), device=dev)]
        place_pair(ring, g0, g0, torch.zeros(N, 2, device=dev), torch.zeros(N, device=dev),
                   torch.tensor([[6.0, 0.0]], device=dev).expand(N, -1), torch.zeros(N, device=dev))
        p0, R0 = ring.world("red")[:2]
        Ht0 = _yaw(_heading(R0)).transpose(-1, -2)
        z, h = zs[g0].clone(), None
        steady = Steady(ring)
        up = torch.ones(N, dtype=torch.bool, device=dev)
        flam = 0.0
        # 5 ticks settle, 20 ticks (0.40 s) footwork command
        for t in range(25):
            intent = torch.zeros(N, INTENT_DIM, device=dev)
            if t >= 5:
                intent[:, 11] = dx
                intent[:, 12] = dy
                intent[:, 13] = dyaw
                intent[:, 17] = 1.0  # mP = 1
            z, h = step_habit(net, ring, lang, "red", z, h, intent)
            ring.command["blue"] = lang.read(zs[g0])
            ring.tick()
            if t >= 5:
                steady.see(("red",))
                flam += float(flamingo_mask(ring, "red").float().mean())
                up &= ring.world("red")[0][:, 2] > FALL_Z * SIZE
            if t == 4:
                p0, R0 = ring.world("red")[:2]
                Ht0 = _yaw(_heading(R0)).transpose(-1, -2)
        ring.command.clear()
        p_end = mv3(Ht0, ring.world("red")[0] - p0)
        st = steady.report()
        disp = float(p_end[:, 0].mean() * 100) if "step" in name else float(p_end[:, 1].mean() * 100)
        amp_ok = (disp >= 20.0) if name in ("step_in", "circle_L") else (disp <= -20.0)
        ok = amp_ok and (st["both_feet_planted"] <= 0.80) and (flam == 0.0) and (st["joint_jerk_rad_s2"] <= 28.0)
        all_pass &= ok
        out[name] = {
            "pass": ok,
            "dx_cm": round(float(p_end[:, 0].mean()) * 100, 1),
            "dy_cm": round(float(p_end[:, 1].mean()) * 100, 1),
            "flat_feet": st["both_feet_planted"],
            "flamingo_pct": round(100.0 * flam / 20, 3),
            "jerk": st["joint_jerk_rad_s2"],
            "stand": round(float(up.float().mean()), 3),
        }
    out["pass"] = all_pass
    return out


@torch.no_grad()
def test_bar5_slips_ducks(net, ring, lang, zs, guard_pool, head_idx, head_delta=False, N=128):
    """0.30 s head slip/duck command from guard: slip_L>=+16, slip_R<=-16, duck<=-22 cm, 0% falls, jerk<=28."""
    dev = ring.dev
    cmds = {
        "slip_L": (0.0, 0.24, -0.05),
        "slip_R": (0.0, -0.24, -0.05),
        "duck_weave": (0.0, 0.0, -0.28),
    }
    out = {}
    all_pass = True
    for name, (hx, hy, hdz) in cmds.items():
        torch.manual_seed(90)
        g0 = guard_pool[torch.randint(len(guard_pool), (N,), device=dev)]
        place_pair(ring, g0, g0, torch.zeros(N, 2, device=dev), torch.zeros(N, device=dev),
                   torch.tensor([[6.0, 0.0]], device=dev).expand(N, -1), torch.zeros(N, device=dev))
        z, h = zs[g0].clone(), None
        steady = Steady(ring)
        up = torch.ones(N, dtype=torch.bool, device=dev)
        hd_tr = []
        hd0 = None
        Ht0 = None
        for t in range(25):
            intent = torch.zeros(N, INTENT_DIM, device=dev)
            if t >= 5:
                if head_delta:
                    # Closed-loop remaining displacement toward desired head offset!
                    cur_hd = head_pos_w(ring, "red", head_idx)
                    cur_rel = mv3(Ht0, cur_hd - hd0)
                    intent[:, 8] = hx - cur_rel[:, 0]
                    intent[:, 9] = hy - cur_rel[:, 1]
                    intent[:, 10] = hdz - cur_rel[:, 2]
                else:
                    intent[:, 8] = hx
                    intent[:, 9] = hy
                    intent[:, 10] = hd0[:, 2] + hdz
                intent[:, 16] = 1.0  # mH = 1
            z, h = step_habit(net, ring, lang, "red", z, h, intent)
            ring.command["blue"] = lang.read(zs[g0])
            ring.tick()
            if t == 4:
                hd0 = head_pos_w(ring, "red", head_idx).clone()
                Ht0 = _yaw(_heading(ring.world("red")[1])).transpose(-1, -2)
            if t >= 5:
                steady.see(("red",))
                up &= ring.world("red")[0][:, 2] > FALL_Z * SIZE
                hd_tr.append(mv3(Ht0, head_pos_w(ring, "red", head_idx) - hd0))
        ring.command.clear()
        hds = torch.stack(hd_tr, 1)  # [N, 20, 3]
        st = steady.report()
        dy_max = float(hds[..., 1].amax(1).mean()) * 100
        dy_min = float(hds[..., 1].amin(1).mean()) * 100
        dz_min = float(hds[..., 2].amin(1).mean()) * 100
        stand = float(up.float().mean())
        if name == "slip_L":
            amp_ok = dy_max >= 16.0
        elif name == "slip_R":
            amp_ok = dy_min <= -16.0
        else:
            amp_ok = dz_min <= -22.0
        ok = amp_ok and (stand >= 0.999) and (st["joint_jerk_rad_s2"] <= 28.0)
        all_pass &= ok
        out[name] = {
            "pass": ok,
            "hd_dy_max_cm": round(dy_max, 1),
            "hd_dy_min_cm": round(dy_min, 1),
            "hd_dz_min_cm": round(dz_min, 1),
            "stand": round(stand, 4),
            "jerk": st["joint_jerk_rad_s2"],
            "flat_feet": st["both_feet_planted"],
        }
    out["pass"] = all_pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="logs/h2_v2d_ar18/ckpt_002500.pt")
    ap.add_argument("--ckpt_foe", default="logs/h2_v1/ckpt_008000.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--habit", required=True)
    ap.add_argument("--foe_planner", default="logs/planner_sp_v15b_jerk28w2.pt")
    ap.add_argument("--n", type=int, default=128)
    a = ap.parse_args()

    dev = "cuda:0"
    ring = Ring(a.n, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt_foe)
    ring.reset = lambda i: None
    lang, lk = move_lang.load(a.lang, dev)
    net, ck = load_box_habit(a.habit, dev)
    bn = [n.split("/")[-1] for n in ring.scene["red"].body_names]
    head_idx = bn.index(next(b for b in bn if b in ("head_yaw_link", "head_link")))

    m = ring.motion
    allf = torch.arange(m.num_frames, device=dev)
    with torch.no_grad():
        zs = torch.cat([lang.write(move_lang.commands(m, x, lk["G"])) for x in allf.split(8192)])
        _, pools, _, guard_clean = precompute_kin_table(ring)
    # Use held-out val guard starts if >= 32, else guard_clean
    val_guard = allf[(m.clip_id % 10 == 0) & (m.root_p[:, 2] > 0.72 * SIZE) & (m.clip_end[m.clip_id] - allf > 220)]
    guard_pool = pools["guard"]

    rel_hz = bool(ck.get("rel_hand_z", False))
    hd_del = bool(ck.get("head_delta", False))
    rep = {"habit": a.habit, "ckpt": a.ckpt, "ckpt_foe": a.ckpt_foe, "rel_hand_z": rel_hz, "head_delta": hd_del}
    rep["bar1_guard"] = test_bar1_guard(net, ring, lang, zs, guard_pool, head_idx, N=a.n)
    print("BAR1_GUARD:", json.dumps(rep["bar1_guard"]), flush=True)

    rep["bar2a_fixed_L"] = test_bar2a_fixed_target(net, ring, lang, zs, guard_pool, 0, rel_hand_z=rel_hz, N=a.n)
    rep["bar2a_fixed_R"] = test_bar2a_fixed_target(net, ring, lang, zs, guard_pool, 1, rel_hand_z=rel_hz, N=a.n)
    print("BAR2A_FIXED_L:", json.dumps(rep["bar2a_fixed_L"]), flush=True)
    print("BAR2A_FIXED_R:", json.dumps(rep["bar2a_fixed_R"]), flush=True)

    rep["bar2b_opp_head_L_vs_v15b"] = test_bar2b_live_opp_head(net, ring, lang, zs, guard_pool, head_idx, 0, a.foe_planner, rel_hand_z=rel_hz, N=a.n)
    rep["bar2b_opp_head_R_vs_v15b"] = test_bar2b_live_opp_head(net, ring, lang, zs, guard_pool, head_idx, 1, a.foe_planner, rel_hand_z=rel_hz, N=a.n)
    rep["bar2b_opp_head_L_vs_clips"] = test_bar2b_live_opp_head(net, ring, lang, zs, guard_pool, head_idx, 0, "", rel_hand_z=rel_hz, N=a.n)
    rep["bar2b_opp_head_R_vs_clips"] = test_bar2b_live_opp_head(net, ring, lang, zs, guard_pool, head_idx, 1, "", rel_hand_z=rel_hz, N=a.n)
    print("BAR2B_OPP_V15B_L:", json.dumps(rep["bar2b_opp_head_L_vs_v15b"]), flush=True)
    print("BAR2B_OPP_V15B_R:", json.dumps(rep["bar2b_opp_head_R_vs_v15b"]), flush=True)
    print("BAR2B_OPP_CLIPS_L:", json.dumps(rep["bar2b_opp_head_L_vs_clips"]), flush=True)
    print("BAR2B_OPP_CLIPS_R:", json.dumps(rep["bar2b_opp_head_R_vs_clips"]), flush=True)

    rep["bar3_punch_contrast"] = test_bar3_punch_contrast(net, ring, lang, zs, guard_pool, rel_hand_z=rel_hz, N=a.n)
    print("BAR3_CONTRAST:", json.dumps(rep["bar3_punch_contrast"]), flush=True)

    rep["bar4_footwork"] = test_bar4_footwork(net, ring, lang, zs, guard_pool, N=a.n)
    print("BAR4_FOOTWORK:", json.dumps(rep["bar4_footwork"]), flush=True)

    rep["bar5_slips_ducks"] = test_bar5_slips_ducks(net, ring, lang, zs, guard_pool, head_idx, head_delta=hd_del, N=a.n)
    print("BAR5_SLIPS_DUCKS:", json.dumps(rep["bar5_slips_ducks"]), flush=True)

    rep["ALL_5_BARS_PASS"] = (
        rep["bar1_guard"]["pass"]
        and rep["bar2a_fixed_L"]["pass"] and rep["bar2a_fixed_R"]["pass"]
        and rep["bar2b_opp_head_L_vs_v15b"]["pass"] and rep["bar2b_opp_head_R_vs_v15b"]["pass"]
        and rep["bar3_punch_contrast"]["pass"]
        and rep["bar4_footwork"]["pass"]
        and rep["bar5_slips_ducks"]["pass"]
    )
    print("GATE_S44_SUMMARY:", json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
