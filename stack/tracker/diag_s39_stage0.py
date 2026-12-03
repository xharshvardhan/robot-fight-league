"""Session 39 Stage 0 Forensics (~3 min on the training machine):
  0A-1. Circle -43.7 forensic anatomy: compare sp_v38b_int_mh2 vs sp_v31a_s0 vs sp_v30b_orbit against
        logs/circle/pilot_0060.pt (bearing error when hit, damage taken by White's active move,
        move mix vs circle, strike_interrupt rate).
  0A-2. Per-move stability_9s attribution & TRUE impact-peak height (z_at_peak_cm, z_min_cm) across
        skill_v4, skill_v11_clean, skill_v12_punchft, skill_v13_punchft, skill_v14_punchft
        (fixing skill_flow.py:252's amax-over-guard bug and isolating which moves cause falls/jerk!).
  0A-3. Zero-RL live compatibility probe of skill_v13_punchft vs skill_v4 on sp_v31a_s0 & sp_v38b_int_mh2
        against v15b_h2v1 (real live jerk, flat_feet, down, net, L_brow/R_head wave rate).
"""
import argparse
import json
import math
import os
import re

import numpy as np
import torch
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Driver, Pilot, Steady, hint_of, load_brain
from diag_s38_stage0 import setup_mix
from label_moves import H, MOVE_ID, PUNCH_IDS, label_motion_lib
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from ring import CLOSE_LO, FALL_Z, SIZE, STRIKE_V, STRIKER, Ring, _heading, _wrap, _yaw
from skill_vocab import EXEC, load_skill_vocab


@torch.no_grad()
def audit_circle(ring, lang, lk, name, ppath, circ_net):
    N, dev = ring.N, ring.dev
    m = ring.motion
    pnet, pck = load_planner(ppath, dev)
    sk, sck = load_skill_vocab(pck["skill"], dev)
    am = list(sck["active_moves"])
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone = torch.tensor([bool(re.search("head|d435|mid360|torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)

    g = setup_mix(ring, N, dev)
    z_red = lang.write(move_lang.commands(m, g["red"], lk["G"]))
    z_blue = lang.write(move_lang.commands(m, g["blue"], lk["G"]))
    red = PlannerDriver(pnet, pck, sk, sck, ring, "red", lang, z_red, delay=1, tau=0.85, u_clip=1.8, sample=True)
    blue = Driver(circ_net, ring, "blue", lang, z_blue,
                  hint_of(m, ring.graph["track"], g["blue"], circ_net.k) if isinstance(circ_net, Pilot) else None,
                  delay=5, sample=False)

    T = 450
    M_h = torch.zeros(N, T, dtype=torch.long, device=dev)
    BEAR_h = torch.zeros(N, T, device=dev)
    DIST_h = torch.zeros(N, T, device=dev)
    HIT_R = torch.zeros(N, T, device=dev)
    TOK_R = torch.zeros(N, T, device=dev)
    drawn = None
    for t in range(T):
        red.step()
        if t % 100 == 0:
            k = torch.randint(5, (N,), device=dev)
            drawn = torch.stack(((k == 1) | (k == 2), k >= 3, k < 0, k < 0), -1).float()
        blue.cmd = drawn
        blue.step()
        ring.contacts = []
        ring.tick()
        pw, Rw = ring.world("red")[:2]
        pb = ring.world("blue")[0]
        dxy = pb[:, :2] - pw[:, :2]
        dist = dxy.norm(dim=-1)
        bear = _wrap(torch.atan2(dxy[:, 1], dxy[:, 0]) - _heading(Rw)).abs()
        M_h[:, t] = red.m_prev
        BEAR_h[:, t] = torch.rad2deg(bear)
        DIST_h[:, t] = dist
        if ring.contacts:
            c = torch.cat(ring.contacts)
            c = c[striker[c[:, 6].long()] & zone[c[:, 3].long()]]
            if len(c):
                sc = ((c[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * c[:, 0]
                hr = c[:, 5] == 1
                if hr.any():
                    HIT_R[:, t].index_add_(0, c[hr, 4].long(), sc[hr])
                hb = c[:, 5] == 0
                if hb.any():
                    TOK_R[:, t].index_add_(0, c[hb, 4].long(), sc[hb])
    ring.command.clear()

    hit_mask = TOK_R > 0.5
    bear_on_hit = BEAR_h[hit_mask]
    # Breakdown of taken N.s and time share by move group
    groups = {
        "guard": {"bounce_guard"},
        "strikes": {nm for nm in am if MOVE_ID.get(nm, -1) in PUNCH_IDS},
        "slips": {"slip_left", "slip_right", "duck_weave"},
        "circle": {"circle_left", "circle_right"},
        "steps": {"step_in", "step_back"},
    }
    g_stats = {}
    tot_tok = float(TOK_R.sum().item())
    for gnm, sset in groups.items():
        gids = torch.tensor([nm in sset for nm in am], device=dev)
        gm = gids[M_h]
        sec = float(gm.float().sum().item()) * 0.02
        tok_g = float((TOK_R * gm.float()).sum().item())
        hit_g = float((HIT_R * gm.float()).sum().item())
        g_stats[gnm] = {
            "time_pct": round(float(gm.float().mean().item() * 100), 1),
            "taken_share_pct": round(tok_g / max(1e-4, tot_tok) * 100, 1),
            "taken_Ns_per_s": round(tok_g / max(1e-3, sec), 2),
            "landed_Ns_per_s": round(hit_g / max(1e-3, sec), 2),
        }
    return {
        "fighter": name,
        "landed": round(float(HIT_R.sum(1).mean()), 1),
        "taken": round(float(TOK_R.sum(1).mean()), 1),
        "net": round(float((HIT_R - TOK_R).sum(1).mean()), 1),
        "dist_med_cm": round(float(DIST_h.median().item() * 100), 1),
        "bear_all_med_deg": round(float(BEAR_h.median().item()), 1),
        "bear_gt40_pct": round(float((BEAR_h > 40.0).float().mean().item() * 100), 1),
        "bear_gt60_pct": round(float((BEAR_h > 60.0).float().mean().item() * 100), 1),
        "bear_on_hit_med_deg": round(float(bear_on_hit.median().item()), 1) if len(bear_on_hit) else 0.0,
        "bear_on_hit_gt40_pct": round(float((bear_on_hit > 40.0).float().mean().item() * 100), 1) if len(bear_on_hit) else 0.0,
        "groups": g_stats,
    }


@torch.no_grad()
def audit_skill_book(ring, lang, zs, g_guard, head_idx, name, path):
    N, dev = ring.N, ring.dev
    sk, sck = load_skill_vocab(path, dev)
    am = list(sck["active_moves"])
    V = len(am)
    guard_id = am.index("bounce_guard")
    ids = torch.arange(N, device=dev)
    m = ring.motion

    def place_red(g_idx):
        ring._anchor("red", ids, g_idx, torch.tensor([[-4.0, 0.0]], device=dev).expand(N, -1), torch.zeros(N, device=dev))
        ring._anchor("blue", ids, g_idx, torch.tensor([[4.0, 0.0]], device=dev).expand(N, -1), torch.zeros(N, device=dev))
        for s in ("red", "blue"):
            p, R, v, w, q, qd = m.ref_state(g_idx)
            e = ring.scene[s]
            e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
            e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
            e.write_joint_position_to_sim(q)
            e.write_joint_velocity_to_sim(qd)
            e.set_joint_position_target(q)
            ring.a_prev[s][:] = 0.0
        ring.seen.clear(); ring.sim.forward(); ring.fresh[:] = True

    # 1. True punch height AT PEAK EXTENSION (fixing skill_flow.py:252 amax-over-guard bug!)
    punches_true = {}
    for nm in ("jab_head", "jab_body", "cross_head", "cross_body", "lead_hook", "rear_hook", "lead_uppercut", "rear_uppercut"):
        if nm not in am:
            continue
        ai = am.index(nm)
        hi = 0 if nm.startswith(("jab", "lead")) else 1
        place_red(g_guard)
        on = zs[g_guard].clone()
        plan, po = None, 0
        rp_l, rR_l, wp_l, lz_h, rz_h = [], [], [], [], []
        for t in range(30):
            if t % EXEC == 0:
                if t == 0:
                    mc = torch.full((N,), ai, dtype=torch.long, device=dev)
                    mp, _ = sk.p(on, mc)
                    plan, po = sk.chunk(on, mc, mp), 0
                elif t >= 10:
                    mc = torch.full((N,), guard_id, dtype=torch.long, device=dev)
                    mp, _ = sk.p(on, mc)
                    plan, po = sk.chunk(on, mc, mp), 0
                else:
                    po += EXEC
            on = plan[:, min(po + (t % EXEC), H - 1)]
            ring.command["red"] = lang.read(on)
            ring.command["blue"] = lang.read(zs[g_guard])
            ring.tick()
            p, R = ring.world("red")[:2]
            wp = ring.limbs_now("red")[0][:, :2]
            hp = ring.scene["red"].data.body_link_pos_w[:, head_idx]
            rp_l.append(p.clone()); rR_l.append(R.clone()); wp_l.append(wp.clone())
            lz_h.append((wp[:, 0, 2] - hp[:, 2]).clone())
            rz_h.append((wp[:, 1, 2] - hp[:, 2]).clone())
        ring.command.clear()
        rp, rR, wp = torch.stack(rp_l, 1), torch.stack(rR_l, 1), torch.stack(wp_l, 1)
        lz, rz = torch.stack(lz_h, 1), torch.stack(rz_h, 1)
        Ht = _yaw(_heading(rR[:, 0])).transpose(-1, -2)
        hl = mv3(Ht[:, None, None], wp - rp[:, :, None])[:, :, hi]
        x_ext = hl[:, :, 0]
        x_max, tp = x_ext.max(1)
        z_at_pk = hl[ids, tp, 2] * 100.0
        z_start = hl[:, 0, 2] * 100.0
        z_min = hl[:, :20, 2].amin(1) * 100.0
        z_max = hl[:, :20, 2].amax(1) * 100.0
        spd = ((hl[:, 1:] - hl[:, :-1]) * 50.0).norm(dim=-1).amax(1)
        punches_true[nm] = {
            "z_start_cm": round(float(z_start.median()), 1),
            "z_at_peak_cm": round(float(z_at_pk.median()), 1),
            "z_min_cm": round(float(z_min.median()), 1),
            "z_max_cm": round(float(z_max.median()), 1),
            "t_pk_ms": round(float(tp.float().median() * 20), 0),
            "spd": round(float(spd.median()), 2),
            "L_brow_pct": round(float((lz > -0.08).float().mean() * 100), 1),
            "R_head_pct": round(float((rz > 0.0).float().mean() * 100), 1),
        }

    # 2. Per-move stability_9s attribution (falls AND jerk per move at u_sd=0.0!)
    place_red(g_guard)
    on = zs[g_guard].clone()
    up = torch.ones(N, dtype=torch.bool, device=dev)
    st = Steady(ring)
    gen = torch.Generator(device=dev); gen.manual_seed(999)
    hold_left = torch.zeros(N, dtype=torch.long, device=dev)
    plan, po = None, torch.zeros(N, dtype=torch.long, device=dev)
    is_str = torch.tensor([MOVE_ID.get(nm, -1) in PUNCH_IDS for nm in am], device=dev)
    m_cur = torch.full((N,), guard_id, dtype=torch.long, device=dev)
    m_prev_dec = m_cur.clone()
    jerk_sum = torch.zeros(V, device=dev)
    jerk_cnt = torch.zeros(V, device=dev)
    fall_cur = torch.zeros(V, device=dev)
    fall_prev = torch.zeros(V, device=dev)
    for k in range(90):
        dec = hold_left == 0
        if dec.any() or plan is None:
            mc = torch.randint(0, V, (N,), generator=gen, device=dev)
            mp, _ = sk.p(on, mc)
            p_new = sk.chunk(on, mc, mp)
            plan = p_new if plan is None else torch.where(dec[:, None, None], p_new, plan)
            po = torch.where(dec, torch.zeros_like(po), po + EXEC)
            dur = torch.where(is_str[mc], torch.full_like(hold_left, 2), torch.ones_like(hold_left))
            hold_left = torch.where(dec, dur, hold_left)
            m_prev_dec = torch.where(dec, m_cur, m_prev_dec)
            m_cur = torch.where(dec, mc, m_cur)
        else:
            po = po + EXEC
        hold_left = (hold_left - 1).clamp(min=0)
        for sub in range(EXEC):
            on = plan[ids, (po + sub).clamp(max=H - 1)]
            ring.command["red"] = lang.read(on)
            ring.command["blue"] = lang.read(zs[g_guard])
            ring.tick()
            row = st.see(("red",))
            if "joint_jerk_rad_s2" in row:
                jk = row["joint_jerk_rad_s2"]
                alive_f = up.float()
                jerk_sum.index_add_(0, m_cur, jk * alive_f)
                jerk_cnt.index_add_(0, m_cur, alive_f)
            fell_now = up & (ring.world("red")[0][:, 2] <= FALL_Z * SIZE)
            if fell_now.any():
                fall_cur.index_add_(0, m_cur[fell_now], torch.ones(int(fell_now.sum()), device=dev))
                fall_prev.index_add_(0, m_prev_dec[fell_now], torch.ones(int(fell_now.sum()), device=dev))
                up &= ~fell_now
    ring.command.clear()
    rep = st.report()
    per_move_stab = {
        am[i]: {
            "jerk": round(float(jerk_sum[i] / jerk_cnt[i].clamp(min=1)), 1),
            "falls_cur": int(fall_cur[i].item()),
            "falls_prev": int(fall_prev[i].item()),
        }
        for i in range(V)
    }
    return {
        "book": name,
        "stab9_stand": round(float(up.float().mean()), 3),
        "stab9_jerk": round(rep["joint_jerk_rad_s2"], 2),
        "punches_true": punches_true,
        "per_move_stab": per_move_stab,
    }


@torch.no_grad()
def live_zero_rl_book(ring, lang, lk, ppath, sk_path, v15_obj, head_idx, tag):
    N, dev = ring.N, ring.dev
    m = ring.motion
    pnet, pck = load_planner(ppath, dev)
    sk, sck = load_skill_vocab(sk_path, dev)
    fnet, fck, fsk, fsck = v15_obj
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone = torch.tensor([bool(re.search("head|d435|mid360|torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    left_p = torch.tensor(["left" in x for x in parts], device=dev)

    g = setup_mix(ring, N, dev)
    red = PlannerDriver(pnet, pck, sk, sck, ring, "red", lang, lang.write(move_lang.commands(m, g["red"], lk["G"])), delay=1, tau=0.85, u_clip=1.8, sample=True)
    blue = PlannerDriver(fnet, fck, fsk, fsck, ring, "blue", lang, lang.write(move_lang.commands(m, g["blue"], lk["G"])), delay=1, tau=0.85, u_clip=1.8, sample=True)
    st = Steady(ring)
    land, land_l, taken = torch.zeros(N, device=dev), torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    down = torch.zeros(N, dtype=torch.bool, device=dev)
    lbrow_cnt, rhead_cnt, tot_ticks = 0.0, 0.0, 0
    for _ in range(450):
        red.step(); blue.step()
        ring.contacts = []
        ring.tick()
        st.see(("red",))
        pw = ring.world("red")[0]
        down |= pw[:, 2] < FALL_Z * SIZE
        wp = ring.limbs_now("red")[0][:, :2]
        hp = ring.scene["red"].data.body_link_pos_w[:, head_idx]
        lbrow_cnt += float((wp[:, 0, 2] - hp[:, 2] > -0.08).float().sum().item())
        rhead_cnt += float((wp[:, 1, 2] - hp[:, 2] > 0.0).float().sum().item())
        tot_ticks += N
        if ring.contacts:
            c = torch.cat(ring.contacts)
            c = c[striker[c[:, 6].long()] & zone[c[:, 3].long()]]
            if len(c):
                sc = ((c[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * c[:, 0]
                hr = c[:, 5] == 1
                if hr.any():
                    land.index_add_(0, c[hr, 4].long(), sc[hr])
                    hl = hr & left_p[c[:, 6].long()]
                    if hl.any():
                        land_l.index_add_(0, c[hl, 4].long(), sc[hl])
                hb = c[:, 5] == 0
                if hb.any():
                    taken.index_add_(0, c[hb, 4].long(), sc[hb])
    ring.command.clear()
    rep = st.report()
    return {
        "tag": tag, "landed": round(float(land.mean()), 2), "taken": round(float(taken.mean()), 2),
        "net": round(float((land - taken).mean()), 2),
        "left_share": round(float(land_l.sum() / land.sum().clamp(min=1e-4)), 3),
        "down": round(float(down.float().mean()), 3),
        "jerk": round(rep["joint_jerk_rad_s2"], 2), "flat": round(rep["both_feet_planted"], 3),
        "lean": round(rep["lean_deg"], 2),
        "live_L_brow_pct": round(lbrow_cnt / tot_ticks * 100, 2),
        "live_R_head_pct": round(rhead_cnt / tot_ticks * 100, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="logs/h2_v2d_ar18/ckpt_002500.pt")
    ap.add_argument("--ckpt_foe", default="logs/h2_v1/ckpt_008000.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--n", type=int, default=128)
    a = ap.parse_args()

    dev, N = "cuda:0", a.n
    ring = Ring(N, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt_foe)
    lang, lk = move_lang.load(a.lang, dev)
    ring.reset = lambda i: None
    bn = [x.split("/")[-1] for x in ring.scene["red"].body_names]
    head_idx = bn.index(next(b for b in bn if b in ("head_yaw_link", "head_link")))

    # PART 0A-1: Circle -43.7 anatomy
    circ_net, _ = load_brain("logs/circle/pilot_0060.pt", dev)
    circ_net.eval()
    for fnm, fp in [
        ("sp_v31a_s0", "logs/planner_sp_v31a_h2v2d_v15b.pt"),
        ("sp_v30b_orbit", "logs/planner_sp_v30b_h2v2e_orbit.pt"),
        ("sp_v38b_int_mh2", "logs/planner_sp_v38b_int_mh2.pt"),
    ]:
        if os.path.exists(fp):
            print("PART0A1_CIRCLE:", json.dumps(audit_circle(ring, lang, lk, fnm, fp, circ_net)), flush=True)

    # PART 0A-2: Per-move stability_9s & true peak height across all skill books
    m = ring.motion
    allf = torch.arange(m.root_p.shape[0], device=dev)
    zs = torch.cat([lang.write(move_lang.commands(m, x, lk["G"])) for x in allf.split(8192)])
    raw_labels = label_motion_lib(m, ring.limbs, h=H, extended=False)
    left = m.clip_end[m.clip_id] - allf
    held = m.clip_id % 10 == 0
    g_pool = allf[(left > H + 1) & held & (raw_labels == MOVE_ID["bounce_guard"])]
    torch.manual_seed(0)
    g_guard = g_pool[torch.randint(len(g_pool), (N,), device=dev)]

    for bnm, bp in [
        ("skill_v4", "logs/skill_v4.pt"),
        ("skill_v11_clean", "logs/skill_v11_clean.pt"),
        ("skill_v12_punchft", "logs/skill_v12_punchft.pt"),
        ("skill_v13_punchft", "logs/skill_v13_punchft.pt"),
        ("skill_v14_punchft", "logs/skill_v14_punchft.pt"),
    ]:
        if os.path.exists(bp):
            print("PART0A2_BOOK:", json.dumps(audit_skill_book(ring, lang, zs, g_guard, head_idx, bnm, bp)), flush=True)

    # PART 0A-3: Zero-RL live test of skill_v13_punchft vs skill_v4 on sp_v31a_s0 & sp_v38b_int_mh2
    v15_net, v15_ck = load_planner("logs/planner_sp_v15b_jerk28w2.pt", dev)
    v15_sk, v15_sck = load_skill_vocab(v15_ck["skill"], dev)
    v15_obj = (v15_net, v15_ck, v15_sk, v15_sck)
    for tag, pp, skp in [
        ("s0_on_v4", "logs/planner_sp_v31a_h2v2d_v15b.pt", "logs/skill_v4.pt"),
        ("s0_on_v13", "logs/planner_sp_v31a_h2v2d_v15b.pt", "logs/skill_v13_punchft.pt"),
        ("v38b_on_v4", "logs/planner_sp_v38b_int_mh2.pt", "logs/skill_v4.pt"),
        ("v38b_on_v13", "logs/planner_sp_v38b_int_mh2.pt", "logs/skill_v13_punchft.pt"),
    ]:
        if os.path.exists(pp) and os.path.exists(skp):
            print("PART0A3_LIVE:", json.dumps(live_zero_rl_book(ring, lang, lk, pp, skp, v15_obj, head_idx, tag)), flush=True)
    print("READY_S39_STAGE0A", flush=True)


if __name__ == "__main__":
    main()
