"""Session 27 Stage 0: Apples-to-apples Move-Book audit (skill_v4 vs skill_v10_22m vs skill_v9_16m_peak).

Tests identical starts (ring.starts, random bounce_guard, matched real_guard g_rg) at BOTH
replan=5 (10 Hz live planner rate) and replan=20 (0.4 s chunk hold), plus punch timing/reach.
"""
import json
import math
import torch

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Steady
from label_moves import MOVE_ID_22, label_motion_lib
from ring import Ring, SIZE, _heading, _wrap, _yaw
from skill_vocab import H, load_skill_vocab

dev, N = "cuda:0", 128
ring = Ring(N, "logs/h2_v1/ckpt_008000.pt", "data/box_h2", dev)
lang, lk = move_lang.load("logs/move_v1.pt", dev)
m = ring.motion
ids = torch.arange(N, device=dev)
ring.reset = lambda i: None

with torch.no_grad():
    allf = torch.arange(m.root_p.shape[0], device=dev)
    raw22 = label_motion_lib(m, ring.limbs, h=H, extended=True)
    left = m.clip_end[m.clip_id] - allf
    cstart = m.clip_start[m.clip_id]
    prev5 = torch.maximum(allf - 5, cstart)
    valid = (left > 65) & (raw22 >= 0)
    gid22 = MOVE_ID_22["bounce_guard"]
    g_pool = allf[valid & (raw22 == gid22)]

torch.manual_seed(0)
f_ring = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
f_guard = g_pool[torch.randint(len(g_pool), (N,), device=dev)]


def init_at(f0):
    xy_r = torch.zeros(N, 2, device=dev)
    hd_r = torch.zeros(N, device=dev)
    xy_b = torch.tensor([3.0, 0.0], device=dev).expand(N, 2)
    hd_b = torch.full((N,), math.pi, device=dev)
    for s, f, xy, hd in (("red", f0, xy_r, hd_r), ("blue", f0, xy_b, hd_b)):
        ring._anchor(s, ids, f, xy, hd)
        p, R, v, w, q, qd = m.ref_state(f)
        e = ring.scene[s]
        e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
        e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
        e.write_joint_position_to_sim(q)
        e.write_joint_velocity_to_sim(qd)
        e.set_joint_position_target(q)
    ring.seen.clear()
    ring.sim.forward()
    ring.fresh[:] = True


def eval_move(sk, sck, mname, f0, replan=5, n_ticks=60):
    am = sck["active_moves"]
    if mname not in am:
        return None
    mid = am.index(mname)
    m_t = torch.full((N,), mid, dtype=torch.long, device=dev)
    init_at(f0)
    on_r = lang.write(move_lang.commands(m, f0, lk["G"]))
    on_b = on_r.clone()
    p0, R0 = ring.world("red")[:2]
    p0 = p0.clone()
    hd0 = _heading(R0).clone()
    Ht0 = _yaw(hd0).transpose(-1, -2)
    pl11, stand_ok = [], torch.ones(N, dtype=torch.bool, device=dev)
    d04 = None
    steady = Steady(ring)
    plan_r = None
    for t in range(n_ticks):
        if t % replan == 0:
            mp, _ = sk.p(on_r, m_t)
            plan_r = sk.chunk(on_r, m_t, mp)
        on_r = plan_r[:, t % replan]
        ring.command["red"] = lang.read(on_r)
        ring.command["blue"] = lang.read(on_b)
        ring.contacts = []
        ring.tick()
        steady.see(("red",))
        pw, Rw = ring.world("red")[:2]
        wp, _ = ring.limbs_now("red")
        stand_ok &= (pw[:, 2] >= 0.4 * SIZE)
        pl11.append((wp[:, 2:, 2] < 0.11 * SIZE).all(-1).float())
        if t == 19:
            dp = mv3(Ht0, pw - p0)
            d04 = [round(dp[:, 0].median().item() * 100, 1), round(dp[:, 1].median().item() * 100, 1), round(dp[:, :2].norm(dim=-1).median().item() * 100, 1)]
    pw, Rw = ring.world("red")[:2]
    dp = mv3(Ht0, pw - p0)
    dyaw = torch.rad2deg(_wrap(_heading(Rw) - hd0)).median().item()
    rep = steady.report()
    return {
        "d04_xy_n": d04,
        "d12_xy_n": [round(dp[:, 0].median().item() * 100, 1), round(dp[:, 1].median().item() * 100, 1), round(dp[:, :2].norm(dim=-1).median().item() * 100, 1)],
        "dyaw12": round(dyaw, 1),
        "flat_feet": rep.get("both_feet_planted"),
        "slide": rep.get("foot_slide_m_s"),
        "stand": round(stand_ok.float().mean().item(), 3),
    }


def eval_punch(sk, sck, mname, f0, skip=0):
    am = sck["active_moves"]
    if mname not in am:
        return None
    mid = am.index(mname)
    hi = 0 if mname.startswith(("jab", "lead")) else 1
    m_t = torch.full((N,), mid, dtype=torch.long, device=dev)
    init_at(f0)
    on_r = lang.write(move_lang.commands(m, f0, lk["G"]))
    on_b = on_r.clone()
    mp, _ = sk.p(on_r, m_t)
    plan_r = sk.chunk(on_r, m_t, mp)
    hx_10, spd_10, hx_15, spd_15 = [], [], [], []
    for t in range(15):
        idx = min(skip + t, plan_r.shape[1] - 1)
        on_r = plan_r[:, idx]
        ring.command["red"] = lang.read(on_r)
        ring.command["blue"] = lang.read(on_b)
        ring.contacts = []
        ring.tick()
        pw, Rw = ring.world("red")[:2]
        wp, wv = ring.limbs_now("red")
        Ht = _yaw(_heading(Rw)).transpose(-1, -2)
        hx = mv3(Ht, wp[:, hi] - pw)[:, 0]
        sp = wv[:, hi].norm(dim=-1)
        if t < 10:
            hx_10.append(hx)
            spd_10.append(sp)
        hx_15.append(hx)
        spd_15.append(sp)
    return {
        "hx_02s_cm": round(torch.stack(hx_10, 1).amax(1).median().item() * 100, 1),
        "spd_02s": round(torch.stack(spd_10, 1).amax(1).median().item(), 2),
        "hx_03s_cm": round(torch.stack(hx_15, 1).amax(1).median().item() * 100, 1),
        "spd_03s": round(torch.stack(spd_15, 1).amax(1).median().item(), 2),
    }


books = [
    ("skill_v4_16m", "logs/skill_v4.pt"),
    ("skill_v10_22m", "logs/skill_v10_22m_gmm1.pt"),
    ("skill_v9_16m_peak", "logs/skill_v9_16m_peak.pt"),
]
foot_moves = ["step_in", "step_back", "circle_left", "circle_right", "pivot_left", "pivot_right", "pull_back"]
out = {"footwork": {}, "punches": {}, "g_rg_matched": {}}

with torch.no_grad():
    for bname, bpath in books:
        sk, sck = load_skill_vocab(bpath, dev)
        out["footwork"][bname] = {}
        for sname, f0 in [("ring_starts", f_ring), ("g_guard", f_guard)]:
            for rep in (5, 20):
                key = f"{sname}_rep{rep}"
                out["footwork"][bname][key] = {}
                for mv in foot_moves:
                    res = eval_move(sk, sck, mv, f0, replan=rep, n_ticks=60)
                    if res is not None:
                        out["footwork"][bname][key][mv] = res
        out["punches"][bname] = {
            "jab_head_skip0": eval_punch(sk, sck, "jab_head", f_ring, skip=0),
            "jab_head_skip5": eval_punch(sk, sck, "jab_head", f_ring, skip=5),
            "cross_head_skip0": eval_punch(sk, sck, "cross_head", f_ring, skip=0),
            "lead_hook_skip0": eval_punch(sk, sck, "lead_hook", f_ring, skip=0),
        }

    for mv in ["step_in", "step_back", "circle_left", "circle_right"]:
        mid22 = MOVE_ID_22[mv]
        rg_pool = allf[valid & (raw22 == mid22) & (raw22[prev5] == gid22)]
        f_rg = rg_pool[torch.randint(len(rg_pool), (N,), device=dev)]
        out["g_rg_matched"][mv] = {}
        for bname, bpath in books[:2]:
            sk, sck = load_skill_vocab(bpath, dev)
            out["g_rg_matched"][mv][f"{bname}_rep20"] = eval_move(sk, sck, mv, f_rg, replan=20, n_ticks=60)
            out["g_rg_matched"][mv][f"{bname}_rep5"] = eval_move(sk, sck, mv, f_rg, replan=5, n_ticks=60)

print(json.dumps(out, indent=2))
