"""Session 40 Stage 0A Forensics (~2.5 min on the training machine):
Directly answers Mediator's two core questions before any RL:
  0A-1. Why does "avoid damage" (v37b evade_path, v38a preinit, v39b taken=0.50) resolve to
        bounce_guard in place (planted 0.87-0.92) instead of slips, ducks, or steps?
        Decompose per-move: time%, taken_Ns/s (head vs body), arm_block_Ns/s, planted%,
        lean_deg, jerk, dist_cm, AND exact planner_train.py reward terms (arm_range_pot+face,
        light_feet, guard_w, lean, jerk, taken, kl_ref to planner_pre_v2) across sp_v31a_s0,
        sp_v38b_int_mh2, sp_v39b_int_mh2_t50 vs v15b_h2v1 & circle.
  0A-2. Same-State Counterfactual Physics Test under live incoming head punches from v15b_h2v1
        & circle: from identical threat states (v_in > 2.0 m/s, dist < 1.3 m), force each of
        7 responses (bounce_guard, slip_left, slip_right, duck_weave, circle_left, circle_right,
        step_back) for hold2 (200 ms) and hold3 (300 ms) on skill_v4.pt + h2_v2d_ar18 and measure:
        clean whiff rate (0 head/body AND 0 arm block), head taken, body taken, arm-blocked impulse,
        head_dy/dz, pelvis orbit_deg & dist_delta, planted, lean, jerk, falls!
"""
import argparse
import json
import math
import re

import numpy as np
import torch
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Driver, Pilot, Steady, feel, hint_of, load_brain
from diag_s38_stage0 import setup_mix
from label_moves import MOVE_ID, PUNCH_IDS
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from ring import CLOSE_LO, FALL_Z, SIZE, STRIKE_V, STRIKER, Ring, _heading, _wrap, _yaw
from skill_vocab import EXEC, load_skill_vocab


@torch.no_grad()
def audit_guard_vs_moves(ring, lang, lk, ref_net, name, ppath, foe_net, foe_kind, foe_ck, foe_sk, foe_sck, foe_name):
    N, dev = ring.N, ring.dev
    m = ring.motion
    pnet, pck = load_planner(ppath, dev)
    sk, sck = load_skill_vocab(pck["skill"], dev)
    am = list(sck["active_moves"])
    V = len(am)
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    head_p = torch.tensor([bool(re.search("head|d435|mid360", x)) for x in parts], device=dev)
    body_p = torch.tensor([bool(re.search("torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    arm_p = torch.tensor([bool(re.search("shoulder|elbow|wrist|hand|arm", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    bn_r = [x.split("/")[-1] for x in ring.scene["red"].body_names]
    head_r_idx = bn_r.index(next(b for b in bn_r if b in ("head_yaw_link", "head_link")))
    is_dodge = torch.tensor([nm in ("slip_left", "slip_right", "duck_weave", "pull_back") for nm in am], device=dev)

    g = setup_mix(ring, N, dev)
    z_red = lang.write(move_lang.commands(m, g["red"], lk["G"]))
    z_blue = lang.write(move_lang.commands(m, g["blue"], lk["G"]))
    red = PlannerDriver(pnet, pck, sk, sck, ring, "red", lang, z_red, delay=1, tau=0.85, u_clip=1.8, sample=True)
    if foe_kind == "planner":
        blue = PlannerDriver(foe_net, foe_ck, foe_sk, foe_sck, ring, "blue", lang, z_blue, delay=1, tau=0.85, u_clip=1.8, sample=True)
    else:
        blue = Driver(foe_net, ring, "blue", lang, z_blue,
                      hint_of(m, ring.graph["track"], g["blue"], foe_net.k) if isinstance(foe_net, Pilot) else None,
                      delay=5, sample=False)

    # Track per-move accumulators across 90 10-Hz steps (450 50-Hz ticks)
    cnt_k = torch.zeros(V, device=dev)
    head_tok = torch.zeros(V, device=dev)
    body_tok = torch.zeros(V, device=dev)
    arm_blk = torch.zeros(V, device=dev)
    land_k = torch.zeros(V, device=dev)
    plant_sum = torch.zeros(V, device=dev)
    lean_sum = torch.zeros(V, device=dev)
    jerk_sum = torch.zeros(V, device=dev)
    dist_sum = torch.zeros(V, device=dev)
    ddist_sum = torch.zeros(V, device=dev)
    orbit_sum = torch.zeros(V, device=dev)
    # Exact reward component sums (per 0.1s decision step, using standard sp_v31a/v38b weights!)
    r_range_sum = torch.zeros(V, device=dev)
    r_light_sum = torch.zeros(V, device=dev)
    r_guard_sum = torch.zeros(V, device=dev)
    r_lean_sum = torch.zeros(V, device=dev)
    r_jerk_sum = torch.zeros(V, device=dev)
    r_kl_pref_sum = torch.zeros(V, device=dev)  # log p_ref(m | x)

    st = Steady(ring)
    drawn = None
    d_prev = None
    th_prev = None
    for k in range(90):
        # Measure ref log_prob at decision step
        if len(red.S) > 0:
            sl = slice(max(0, len(red.S) - red.W), None)
            St, Ot, Zt, MPt = (torch.stack(h[sl], 1) for h in (red.S, red.O, red.Z, red.MP))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                xr = ref_net.encode(St, Ot, Zt, MPt)
                lr = ref_net.head_m(xr[:, -1]).float()
            logp_ref = F.log_softmax(lr, dim=-1)
        else:
            logp_ref = None

        hd_t = torch.zeros(N, device=dev)
        bd_t = torch.zeros(N, device=dev)
        ab_t = torch.zeros(N, device=dev)
        ld_t = torch.zeros(N, device=dev)
        jk_t = torch.zeros(N, device=dev)
        thr_k = torch.zeros(N, dtype=torch.bool, device=dev)
        for sub in range(EXEC):
            t_abs = k * EXEC + sub
            red.step()
            if foe_kind == "pilot":
                if t_abs % 100 == 0:
                    kk = torch.randint(5, (N,), device=dev)
                    drawn = torch.stack(((kk == 1) | (kk == 2), kk >= 3, kk < 0, kk < 0), -1).float()
                blue.cmd = drawn
            blue.step()
            ring.contacts = []
            ring.tick()
            rst = st.see(("red",))
            if "joint_jerk_rad_s2" in rst:
                jk_t = jk_t + rst["joint_jerk_rad_s2"] / EXEC
            pw_g = ring.world("red")[0]
            pb_g = ring.world("blue")[0]
            bp_g, bv_g = ring.limbs_now("blue")
            dist_g = (pb_g[:, :2] - pw_g[:, :2]).norm(dim=-1)
            hr_g = ring.scene["red"].data.body_link_pos_w[:, head_r_idx]
            to_me = hr_g[:, None] - bp_g[:, :2]
            u_me = to_me / to_me.norm(dim=-1, keepdim=True).clamp(min=1e-3)
            v_in = (bv_g[:, :2] * u_me).sum(-1).amax(-1)
            thr_k |= (dist_g < 1.40 * SIZE) & (v_in > 2.0)
            if ring.contacts:
                c = torch.cat(ring.contacts)
                c = c[striker[c[:, 6].long()]]
                if len(c):
                    sc = ((c[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * c[:, 0]
                    ei = c[:, 4].long()
                    zi = c[:, 3].long()
                    m_hit = (c[:, 5] == 1) & (head_p[zi] | body_p[zi])
                    if m_hit.any():
                        ld_t.index_add_(0, ei[m_hit], sc[m_hit])
                    m_hd = (c[:, 5] == 0) & head_p[zi]
                    if m_hd.any():
                        hd_t.index_add_(0, ei[m_hd], sc[m_hd])
                    m_bd = (c[:, 5] == 0) & body_p[zi]
                    if m_bd.any():
                        bd_t.index_add_(0, ei[m_bd], sc[m_bd])
                    m_ab = (c[:, 5] == 0) & arm_p[zi]
                    if m_ab.any():
                        ab_t.index_add_(0, ei[m_ab], sc[m_ab])

        mc = red.m_prev
        pw, Rw = ring.world("red")[:2]
        pb = ring.world("blue")[0]
        wp, wv = ring.limbs_now("red")
        dxy = pb[:, :2] - pw[:, :2]
        dist = dxy.norm(dim=-1)
        bear = _wrap(torch.atan2(dxy[:, 1], dxy[:, 0]) - _heading(Rw))
        cos_b = torch.cos(bear)
        th = torch.atan2(pw[:, 1] - pb[:, 1], pw[:, 0] - pb[:, 0])
        d_orb = _wrap(th - th_prev).abs() if th_prev is not None else torch.zeros(N, device=dev)
        ddist = (dist - d_prev) if d_prev is not None else torch.zeros(N, device=dev)
        # arm_range potential + face penalty (standard a.face=0.05)
        r_rng = (1.5 * (d_prev.clamp(min=0.62 * SIZE) - dist.clamp(min=0.62 * SIZE)) if d_prev is not None else 0.0) \
                - 0.05 * ((cos_b < 0.75).float() + (dist - 0.72 * SIZE).clamp(min=0.0))
        d_prev, th_prev = dist.clone(), th.clone()

        feet_p, feet_v = wp[:, 2:], wv[:, 2:]
        sw = (feet_p[:, 0, :2] - feet_p[:, 1, :2]).norm(dim=-1)
        planted = (feet_p[..., 2] < 0.11 * SIZE).all(-1).float()
        flat = feet_p[..., 2] < 0.055 * SIZE
        slide = (feet_v[..., :2].norm(dim=-1) * flat).sum(-1) / flat.sum(-1).clamp(min=1)
        # standard a.light_feet=0.08
        r_lf = -0.08 * (sw - 0.66).clamp(min=0.0) + 0.35 * 0.08 * (1.0 - planted) * (slide < 0.30).float()

        lean_deg = torch.rad2deg(torch.acos(Rw[:, 2, 2].clamp(-1, 1)))
        r_ln = -0.05 * (lean_deg - 12.0).clamp(min=0.0) / 10.0
        # standard jerk_w=0.05, jerk_thr=22
        r_jk = -0.05 * (jk_t - 22.0).clamp(min=0.0) / 10.0

        hz = wp[:, :2, 2] - pw[:, 2:3]
        non_p = (wv[:, :2].norm(dim=-1) < 1.8).float()
        low_pen = ((0.36 * SIZE - hz).clamp(min=0.0) / (0.20 * SIZE) * non_p).mean(-1)
        clean_def = (thr_k & ((hd_t + bd_t) == 0) & ((hz.amax(-1) >= 0.36 * SIZE) | is_dodge[mc])).float()
        # standard guard_w=0.10
        r_gd = -0.10 * low_pen + 0.05 * clean_def

        ones = torch.ones(N, device=dev)
        cnt_k.index_add_(0, mc, ones)
        head_tok.index_add_(0, mc, hd_t)
        body_tok.index_add_(0, mc, bd_t)
        arm_blk.index_add_(0, mc, ab_t)
        land_k.index_add_(0, mc, ld_t)
        plant_sum.index_add_(0, mc, planted)
        lean_sum.index_add_(0, mc, lean_deg)
        jerk_sum.index_add_(0, mc, jk_t)
        dist_sum.index_add_(0, mc, dist * 100.0)
        ddist_sum.index_add_(0, mc, ddist * 100.0)
        orbit_sum.index_add_(0, mc, torch.rad2deg(d_orb))
        r_range_sum.index_add_(0, mc, r_rng)
        r_light_sum.index_add_(0, mc, r_lf)
        r_guard_sum.index_add_(0, mc, r_gd)
        r_lean_sum.index_add_(0, mc, r_ln)
        r_jerk_sum.index_add_(0, mc, r_jk)
        if logp_ref is not None:
            r_kl_pref_sum.index_add_(0, mc, logp_ref[torch.arange(N, device=dev), mc])

    ring.command.clear()
    tot_c = float(cnt_k.sum().item())
    per_move = {}
    for mi, nm in enumerate(am):
        c = float(cnt_k[mi].item())
        if c < 10:
            continue
        sec = c * 0.1
        per_move[nm] = {
            "pct": round(c / tot_c * 100.0, 2),
            "hd_tok_s": round(float(head_tok[mi].item()) / sec, 2),
            "bd_tok_s": round(float(body_tok[mi].item()) / sec, 2),
            "arm_blk_s": round(float(arm_blk[mi].item()) / sec, 2),
            "land_s": round(float(land_k[mi].item()) / sec, 2),
            "planted": round(float(plant_sum[mi].item()) / c, 3),
            "lean": round(float(lean_sum[mi].item()) / c, 1),
            "jerk": round(float(jerk_sum[mi].item()) / c, 1),
            "dist_cm": round(float(dist_sum[mi].item()) / c, 1),
            "ddist_cm": round(float(ddist_sum[mi].item()) / c, 2),
            "orb_deg_s": round(float(orbit_sum[mi].item()) / sec, 1),
            "r_rng": round(float(r_range_sum[mi].item()) / c, 4),
            "r_lf": round(float(r_light_sum[mi].item()) / c, 4),
            "r_gd": round(float(r_guard_sum[mi].item()) / c, 4),
            "r_ln": round(float(r_lean_sum[mi].item()) / c, 4),
            "r_jk": round(float(r_jerk_sum[mi].item()) / c, 4),
            "logp_ref": round(float(r_kl_pref_sum[mi].item()) / c, 2),
        }
    return {"fighter": name, "foe": foe_name, "moves": per_move}


@torch.no_grad()
def counterfactual_evasion(ring, lang, lk, ppath, foe_net, foe_kind, foe_ck, foe_sk, foe_sck, foe_name, hold_ticks: int = 10):
    """Run live bouts until incoming punch threats occur; snapshot exact MuJoCo state + planner state,
    then replay the next 20 ticks (0.4 s) forcing each of 7 defensive/footwork responses from the
    EXACT SAME threat snapshots!"""
    N, dev = ring.N, ring.dev
    m = ring.motion
    pnet, pck = load_planner(ppath, dev)
    sk, sck = load_skill_vocab(pck["skill"], dev)
    am = list(sck["active_moves"])
    guard_id = am.index("bounce_guard")
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    head_p = torch.tensor([bool(re.search("head|d435|mid360", x)) for x in parts], device=dev)
    body_p = torch.tensor([bool(re.search("torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    arm_p = torch.tensor([bool(re.search("shoulder|elbow|wrist|hand|arm", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    bn_r = [x.split("/")[-1] for x in ring.scene["red"].body_names]
    head_r_idx = bn_r.index(next(b for b in bn_r if b in ("head_yaw_link", "head_link")))

    # Step 1: Collect N threat snapshots (first time each env sees a fast incoming punch v_in > 2.2 m/s, dist < 1.25 m)
    g = setup_mix(ring, N, dev)
    z_red = lang.write(move_lang.commands(m, g["red"], lk["G"]))
    z_blue = lang.write(move_lang.commands(m, g["blue"], lk["G"]))
    red = PlannerDriver(pnet, pck, sk, sck, ring, "red", lang, z_red, delay=1, tau=0.85, u_clip=1.8, sample=True)
    if foe_kind == "planner":
        blue = PlannerDriver(foe_net, foe_ck, foe_sk, foe_sck, ring, "blue", lang, z_blue, delay=1, tau=0.85, u_clip=1.8, sample=True)
    else:
        blue = Driver(foe_net, ring, "blue", lang, z_blue,
                      hint_of(m, ring.graph["track"], g["blue"], foe_net.k) if isinstance(foe_net, Pilot) else None,
                      delay=5, sample=False)

    # Save snapshots per env
    got = torch.zeros(N, dtype=torch.bool, device=dev)
    snap_pose_r = torch.zeros(N, 7, device=dev)
    snap_vel_r = torch.zeros(N, 6, device=dev)
    snap_q_r = torch.zeros(N, ring.J, device=dev)
    snap_qd_r = torch.zeros(N, ring.J, device=dev)
    snap_pose_b = torch.zeros(N, 7, device=dev)
    snap_vel_b = torch.zeros(N, 6, device=dev)
    snap_q_b = torch.zeros(N, ring.J, device=dev)
    snap_qd_b = torch.zeros(N, ring.J, device=dev)
    snap_on_r = torch.zeros_like(z_red)
    snap_ap_r = torch.zeros_like(ring.a_prev["red"])
    snap_ap_b = torch.zeros_like(ring.a_prev["blue"])
    # Also record Blue's exact 25-tick future command sequence (g_cmd, t_cmd) from each snapshot!
    fut_len = 25
    rec_g_b = []
    rec_t_b = []
    rec_states = []  # store light snapshots only when newly triggered

    drawn = None
    # Collect full 260-tick trajectory of blue commands + threat triggers
    T_col = 260
    trig_t = torch.full((N,), -1, dtype=torch.long, device=dev)
    b_g_all, b_t_all = [], []
    # To save exact state without gigabytes, store per-env as soon as triggered!
    for t in range(T_col):
        red.step()
        if foe_kind == "pilot":
            if t % 100 == 0:
                kk = torch.randint(5, (N,), device=dev)
                drawn = torch.stack(((kk == 1) | (kk == 2), kk >= 3, kk < 0, kk < 0), -1).float()
            blue.cmd = drawn
        blue.step()
        gb_now, tb_now = ring.command["blue"]
        b_g_all.append(gb_now.clone())
        b_t_all.append(tb_now.clone())

        # Check threat BEFORE stepping tick so the response reacts to the incoming punch
        if t >= 30 and t < T_col - fut_len:
            pw_g = ring.world("red")[0]
            pb_g = ring.world("blue")[0]
            bp_g, bv_g = ring.limbs_now("blue")
            dist_g = (pb_g[:, :2] - pw_g[:, :2]).norm(dim=-1)
            hr_g = ring.scene["red"].data.body_link_pos_w[:, head_r_idx]
            to_me = hr_g[:, None] - bp_g[:, :2]
            u_me = to_me / to_me.norm(dim=-1, keepdim=True).clamp(min=1e-3)
            v_in = (bv_g[:, :2] * u_me).sum(-1).amax(-1)
            new_tr = (~got) & (dist_g < 1.15 * SIZE) & (dist_g > 0.55 * SIZE) & (v_in > 2.2) & (pw_g[:, 2] > 0.60 * SIZE)
            if new_tr.any():
                er, eb = ring.scene["red"], ring.scene["blue"]
                snap_pose_r[new_tr] = er.data.root_link_pose_w[new_tr]
                snap_vel_r[new_tr] = er.data.root_link_vel_w[new_tr]
                snap_q_r[new_tr] = er.data.joint_pos[new_tr]
                snap_qd_r[new_tr] = er.data.joint_vel[new_tr]
                snap_pose_b[new_tr] = eb.data.root_link_pose_w[new_tr]
                snap_vel_b[new_tr] = eb.data.root_link_vel_w[new_tr]
                snap_q_b[new_tr] = eb.data.joint_pos[new_tr]
                snap_qd_b[new_tr] = eb.data.joint_vel[new_tr]
                snap_on_r[new_tr] = red.on[new_tr]
                snap_ap_r[new_tr] = ring.a_prev["red"][new_tr]
                snap_ap_b[new_tr] = ring.a_prev["blue"][new_tr]
                trig_t[new_tr] = t
                got |= new_tr
        ring.tick()
    ring.command.clear()

    n_valid = int(got.sum().item())
    if n_valid < 16:
        return {"foe": foe_name, "hold_ticks": hold_ticks, "n_valid": n_valid, "responses": {}}
    # Assemble exact Blue commands for ticks [trig_t[i] .. trig_t[i] + fut_len - 1]
    b_g_stack = torch.stack(b_g_all, 0)  # [T, N, ...]
    b_t_stack = torch.stack(b_t_all, 0)
    ids = torch.arange(N, device=dev)
    t_safe = trig_t.clamp(min=0, max=T_col - fut_len)

    resp_moves = ("bounce_guard", "slip_left", "slip_right", "duck_weave", "circle_left", "circle_right", "step_back")
    res = {}
    for nm in resp_moves:
        mi = am.index(nm)
        er, eb = ring.scene["red"], ring.scene["blue"]
        er.write_root_link_pose_to_sim(snap_pose_r)
        er.write_root_link_velocity_to_sim(snap_vel_r)
        er.write_joint_position_to_sim(snap_q_r)
        er.write_joint_velocity_to_sim(snap_qd_r)
        er.set_joint_position_target(snap_q_r)
        eb.write_root_link_pose_to_sim(snap_pose_b)
        eb.write_root_link_velocity_to_sim(snap_vel_b)
        eb.write_joint_position_to_sim(snap_q_b)
        eb.write_joint_velocity_to_sim(snap_qd_b)
        eb.set_joint_position_target(snap_q_b)
        ring.a_prev["red"][:] = snap_ap_r
        ring.a_prev["blue"][:] = snap_ap_b
        ring.seen.clear(); ring.sim.forward(); ring.fresh[:] = True

        on_r = snap_on_r.clone()
        mc = torch.full((N,), mi, dtype=torch.long, device=dev)
        gm = torch.full((N,), guard_id, dtype=torch.long, device=dev)
        mp_m, _ = sk.p(on_r, mc)
        pl_m = sk.chunk(on_r, mc, mp_m)
        pl_ret = None

        pw0, Rw0 = ring.world("red")[:2]
        pb0 = ring.world("blue")[0]
        hw0 = ring.scene["red"].data.body_link_pos_w[:, head_r_idx].clone()
        Ht0 = _yaw(_heading(Rw0)).transpose(-1, -2)
        th0 = torch.atan2(pw0[:, 1] - pb0[:, 1], pw0[:, 0] - pb0[:, 0])
        d0 = (pb0[:, :2] - pw0[:, :2]).norm(dim=-1)

        hd_tot = torch.zeros(N, device=dev)
        bd_tot = torch.zeros(N, device=dev)
        ab_tot = torch.zeros(N, device=dev)
        up = torch.ones(N, dtype=torch.bool, device=dev)
        h_dy_l, h_dz_l, pl_l = [], [], []
        st = Steady(ring)

        for dt in range(fut_len):
            if dt < hold_ticks:
                on_r = pl_m[:, min(dt, pl_m.shape[1] - 1)]
            else:
                if pl_ret is None:
                    mp_g, _ = sk.p(on_r, gm)
                    pl_ret = sk.chunk(on_r, gm, mp_g)
                on_r = pl_ret[:, min(dt - hold_ticks, pl_ret.shape[1] - 1)]
            ring.command["red"] = lang.read(on_r)
            tt = t_safe + dt
            ring.command["blue"] = (b_g_stack[tt, ids], b_t_stack[tt, ids])
            ring.contacts = []
            ring.tick()
            st.see(("red",))
            pw, Rw = ring.world("red")[:2]
            hw = ring.scene["red"].data.body_link_pos_w[:, head_r_idx]
            hr = mv3(Ht0, hw - hw0)
            h_dy_l.append(hr[:, 1])
            h_dz_l.append(hr[:, 2])
            wp, _ = ring.limbs_now("red")
            pl_l.append((wp[:, 2:, 2] < 0.11 * SIZE).all(-1).float())
            up &= pw[:, 2] > FALL_Z * SIZE
            if ring.contacts:
                c = torch.cat(ring.contacts)
                c = c[striker[c[:, 6].long()] & (c[:, 5] == 0)]
                if len(c):
                    sc = ((c[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * c[:, 0]
                    ei = c[:, 4].long()
                    zi = c[:, 3].long()
                    if head_p[zi].any():
                        hd_tot.index_add_(0, ei[head_p[zi]], sc[head_p[zi]])
                    if body_p[zi].any():
                        bd_tot.index_add_(0, ei[body_p[zi]], sc[body_p[zi]])
                    if arm_p[zi].any():
                        ab_tot.index_add_(0, ei[arm_p[zi]], sc[arm_p[zi]])
        ring.command.clear()

        pw_e = ring.world("red")[0]
        pb_e = ring.world("blue")[0]
        th_e = torch.atan2(pw_e[:, 1] - pb_e[:, 1], pw_e[:, 0] - pb_e[:, 0])
        d_orb = torch.rad2deg(_wrap(th_e - th0).abs())
        dd_cm = ((pb_e[:, :2] - pw_e[:, :2]).norm(dim=-1) - d0) * 100.0

        hd_v, bd_v, ab_v = hd_tot[got], bd_tot[got], ab_tot[got]
        h_dy_t = torch.stack(h_dy_l, 1)[got] * 100.0
        h_dz_t = torch.stack(h_dz_l, 1)[got] * 100.0
        pl_v = torch.stack(pl_l, 1)[got].mean()
        sr = st.report()
        whiff_clean = ((hd_v == 0) & (bd_v == 0) & (ab_v == 0)).float().mean().item() * 100.0
        no_dmg = ((hd_v == 0) & (bd_v == 0)).float().mean().item() * 100.0
        res[nm] = {
            "no_dmg_pct": round(no_dmg, 1),
            "whiff_clean_pct": round(whiff_clean, 1),
            "head_tok": round(float(hd_v.mean().item()), 2),
            "body_tok": round(float(bd_v.mean().item()), 2),
            "arm_blk": round(float(ab_v.mean().item()), 2),
            "head_dy_abs_cm": round(float(h_dy_t.abs().amax(1).median().item()), 1),
            "head_dz_min_cm": round(float(h_dz_t.amin(1).median().item()), 1),
            "orbit_deg": round(float(d_orb[got].median().item()), 1),
            "ddist_cm": round(float(dd_cm[got].median().item()), 1),
            "planted": round(float(pl_v.item()), 3),
            "lean": round(sr["lean_deg"], 1),
            "jerk": round(sr["joint_jerk_rad_s2"], 1),
            "stand": round(float(up[got].float().mean().item()), 3),
        }
    return {"foe": foe_name, "hold_ticks": hold_ticks, "n_valid": n_valid, "responses": res}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="logs/h2_v2d_ar18/ckpt_002500.pt")
    ap.add_argument("--ckpt_foe", default="logs/h2_v1/ckpt_008000.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--envs", type=int, default=128)
    a = ap.parse_args()

    dev = "cuda:0"
    ring = Ring(a.envs, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt_foe)
    lang, lk = move_lang.load(a.lang, dev)
    ring.reset = lambda i: None

    ref_net, _ = load_planner("logs/planner_pre_v2.pt", dev)
    v15b_net, v15b_ck = load_planner("logs/planner_sp_v15b_jerk28w2.pt", dev)
    v15b_sk, v15b_sck = load_skill_vocab(v15b_ck["skill"], dev)
    circ_net, _ = load_brain("logs/circle/pilot_0060.pt", dev)
    circ_net.eval().requires_grad_(False)

    # PART 0A-1: Per-move damage + reward breakdown explaining why avoid-damage -> bounce_guard
    for fname, fpath in [
        ("sp_v31a_s0", "logs/planner_sp_v31a_h2v2d_v15b.pt"),
        ("sp_v38b_int_mh2", "logs/planner_sp_v38b_int_mh2.pt"),
        ("sp_v39b_int_mh2_t50", "logs/planner_sp_v39b_int_mh2_t50.pt"),
    ]:
        r_v15 = audit_guard_vs_moves(ring, lang, lk, ref_net, fname, fpath, v15b_net, "planner", v15b_ck, v15b_sk, v15b_sck, "v15b_h2v1")
        print("PART0A1_V15B:", json.dumps(r_v15), flush=True)
        r_cir = audit_guard_vs_moves(ring, lang, lk, ref_net, fname, fpath, circ_net, "pilot", None, None, None, "circle")
        print("PART0A1_CIRCLE:", json.dumps(r_cir), flush=True)

    # PART 0A-2: Exact same-state 7-move counterfactual evasion physics under live threats
    for ht in (10, 15):
        cf_v15 = counterfactual_evasion(ring, lang, lk, "logs/planner_sp_v38b_int_mh2.pt", v15b_net, "planner", v15b_ck, v15b_sk, v15b_sck, "v15b_h2v1", hold_ticks=ht)
        print("PART0A2_CF_V15B:", json.dumps(cf_v15), flush=True)
        cf_cir = counterfactual_evasion(ring, lang, lk, "logs/planner_sp_v38b_int_mh2.pt", circ_net, "pilot", None, None, None, "circle", hold_ticks=ht)
        print("PART0A2_CF_CIRCLE:", json.dumps(cf_cir), flush=True)

    print("READY_S40_STAGE0A", flush=True)
