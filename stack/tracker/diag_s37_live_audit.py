"""Session 37 Live Blueprint Audit: full per-move & per-hand mix + slip/duck/circle amplitudes vs frozen v15b_h2v1."""
import argparse
import json
import math
import re

import numpy as np
import torch
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Steady
from label_moves import MOVE_ID, PUNCH_IDS
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from ring import CLOSE_LO, FALL_Z, SIZE, STRIKE_V, STRIKER, Ring, _heading, _wrap, _yaw
from skill_vocab import load_skill_vocab


@torch.no_grad()
def audit_one(ring, lang, lk, name, planner_path, foe_net, foe_ck, foe_sk, foe_sck, head_idx):
    N, dev = ring.N, ring.dev
    m = ring.motion
    pnet, pck = load_planner(planner_path, dev)
    sk, sck = load_skill_vocab(pck["skill"], dev)
    am = list(sck["active_moves"])
    if pck.get("real_clip", ""):
        from real_clip_book import HybridRealSkill, RealClipBook, parse_rcb_spec
        sk = HybridRealSkill(sk, RealClipBook(ring, lk, am, **parse_rcb_spec(pck["real_clip"])))
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone = torch.tensor([bool(re.search("head|d435|mid360|torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    left_p = torch.tensor(["left" in x for x in parts], device=dev)
    ids = torch.arange(N, device=dev)

    # Exact planner_panel.py --mix starts (seed=0)
    torch.manual_seed(0)
    g = {s: ring.starts[torch.randint(len(ring.starts), (N,), device=dev)] for s in ("red", "blue")}
    r = SIZE * (0.8 + 0.9 * torch.rand(N, device=dev))
    th = math.radians(40.0) * (2 * torch.rand(N, device=dev) - 1)
    wild = torch.rand(N, device=dev) < 0.25
    r = torch.where(wild, SIZE * (0.6 + 0.4 * torch.rand(N, device=dev)), r)
    turn = lambda: torch.where(wild, math.radians(130), math.radians(30)) * (2 * torch.rand(N, device=dev) - 1)
    hd_r = turn() * wild
    xy_b, hd_b = torch.stack((r * torch.cos(th), r * torch.sin(th)), -1), th + math.pi + turn()
    xy_r = torch.zeros(N, 2, device=dev)
    odd = (ids % 2 == 1)
    xy_r, xy_b = torch.where(odd[:, None], xy_b, xy_r), torch.where(odd[:, None], xy_r, xy_b)
    hd_r, hd_b = torch.where(odd, hd_b, hd_r), torch.where(odd, hd_r, hd_b)
    for s, xy, hd in (("red", xy_r, hd_r), ("blue", xy_b, hd_b)):
        ring._anchor(s, ids, g[s], xy, hd)
        p, R, v, w, q, qd = m.ref_state(g[s])
        e = ring.scene[s]
        e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
        e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
        e.write_joint_position_to_sim(q)
        e.write_joint_velocity_to_sim(qd)
        e.set_joint_position_target(q)
    ring.seen.clear(); ring.sim.forward(); ring.fresh[:] = True

    z_red = lang.write(move_lang.commands(m, g["red"], lk["G"]))
    z_blue = lang.write(move_lang.commands(m, g["blue"], lk["G"]))
    red = PlannerDriver(pnet, pck, sk, sck, ring, "red", lang, z_red, delay=1, tau=0.85, u_clip=1.8, sample=True)
    blue = PlannerDriver(foe_net, foe_ck, foe_sk, foe_sck, ring, "blue", lang, z_blue, delay=1, tau=0.85, u_clip=1.8, sample=True)

    steady = Steady(ring)
    land_r, land_l, taken_r = torch.zeros(N, device=dev), torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    down_r = torch.zeros(N, dtype=torch.bool, device=dev)
    M_l, H_l, P_l, R_l, PB_l = [], [], [], [], []
    for _ in range(450):
        red.step(); blue.step()
        ring.contacts = []
        ring.tick()
        steady.see(("red",))
        p, R = ring.world("red")[:2]
        pb = ring.world("blue")[0]
        down_r |= p[:, 2] < FALL_Z * SIZE
        M_l.append(red.m_prev.clone())
        H_l.append(ring.scene["red"].data.body_link_pos_w[:, head_idx].clone())
        P_l.append(p.clone()); R_l.append(R.clone()); PB_l.append(pb.clone())
        if ring.contacts:
            c = torch.cat(ring.contacts)
            c = c[striker[c[:, 6].long()] & zone[c[:, 3].long()]]
            if len(c):
                sc = ((c[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * c[:, 0]
                hr = c[:, 5] == 1
                if hr.any():
                    land_r.index_add_(0, c[hr, 4].long(), sc[hr])
                    hl = hr & left_p[c[:, 6].long()]
                    if hl.any():
                        land_l.index_add_(0, c[hl, 4].long(), sc[hl])
                hb = c[:, 5] == 0
                if hb.any():
                    taken_r.index_add_(0, c[hb, 4].long(), sc[hb])
    ring.command.clear()
    st = steady.report()
    mix_t = (red.move_cnt / red.move_cnt.sum().clamp(min=1)).cpu().tolist()
    full_mix = {am[i]: round(mix_t[i], 4) for i in range(len(am))}
    strike_tot = sum(mix_t[i] for i, nm in enumerate(am) if MOVE_ID.get(nm, -1) in PUNCH_IDS)
    left_st = sum(mix_t[i] for i, nm in enumerate(am) if nm.startswith(("jab", "lead")) and MOVE_ID.get(nm, -1) in PUNCH_IDS)
    body_st = sum(mix_t[i] for i, nm in enumerate(am) if nm.endswith("_body"))
    hook_st = sum(mix_t[i] for i, nm in enumerate(am) if nm.endswith("_hook"))
    upper_st = sum(mix_t[i] for i, nm in enumerate(am) if nm.endswith("_uppercut"))

    M_t, H_t, P_t, R_t, PB_t = torch.stack(M_l, 1), torch.stack(H_l, 1), torch.stack(P_l, 1), torch.stack(R_l, 1), torch.stack(PB_l, 1)
    ang = torch.atan2(P_t[:, :, 1] - PB_t[:, :, 1], P_t[:, :, 0] - PB_t[:, :, 0])
    d_ang_net = torch.rad2deg(_wrap(ang[:, -1] - ang[:, 0]).abs()).median().item()

    res = {
        "name": name, "skill": pck["skill"],
        "strike_hold": pck.get("strike_hold", 1), "jab_hold": pck.get("jab_hold", pck.get("strike_hold", 1)),
        "move_hold": pck.get("move_hold", 1),
        "landed": round(float(land_r.mean()), 2), "taken": round(float(taken_r.mean()), 2),
        "net": round(float((land_r - taken_r).mean()), 2),
        "left_arm_share": round(float(land_l.sum() / land_r.sum().clamp(min=1e-4)), 3),
        "left_strike_call_share": round(left_st / max(1e-6, strike_tot), 3),
        "variety_strike_share": round((body_st + hook_st + upper_st) / max(1e-6, strike_tot), 3),
        "body_pct": round(body_st, 4), "hook_pct": round(hook_st, 4), "upper_pct": round(upper_st, 4),
        "down": round(float(down_r.float().mean()), 3),
        "jerk": round(st["joint_jerk_rad_s2"], 2), "flat": round(st["both_feet_planted"], 3),
        "lean": round(st["lean_deg"], 2), "orbit_net_deg": round(float(d_ang_net), 1),
        "move_mix": full_mix,
    }
    for nm in ("slip_left", "slip_right", "duck_weave", "circle_left", "circle_right"):
        if nm not in am:
            continue
        ai = am.index(nm)
        is_m = M_t == ai
        starts = is_m & torch.cat((torch.ones(N, 1, dtype=torch.bool, device=dev), ~is_m[:, :-1]), 1)
        vals, durs = [], []
        for bi in range(N):
            for ts in starts[bi].nonzero(as_tuple=False).squeeze(-1).tolist():
                if ts + 20 >= 450:
                    continue
                te = ts
                while te < 450 and M_t[bi, te].item() == ai:
                    te += 1
                durs.append((te - ts) * 20.0)
                if nm == "duck_weave":
                    dz = H_t[bi, ts:min(ts + 20, 450), 2] - H_t[bi, ts, 2]
                    vals.append(float(dz.min().item() * 100))
                else:
                    Ht = _yaw(_heading(R_t[bi, ts:ts + 1])).transpose(-1, -2)
                    if nm.startswith("circle"):
                        pr = mv3(Ht, P_t[bi, ts:min(ts + 20, 450)] - P_t[bi, ts:ts + 1])
                        vals.append(float(pr[:, 1].max().item() * 100) if nm == "circle_left" else float(pr[:, 1].min().item() * 100))
                    else:
                        hr = mv3(Ht, H_t[bi, ts:min(ts + 20, 450)] - H_t[bi, ts:ts + 1])
                        vals.append(float(hr[:, 1].max().item() * 100) if nm == "slip_left" else float(hr[:, 1].min().item() * 100))
        k_val = "dz_cm" if nm == "duck_weave" else "dy_cm"
        res[nm] = {"ep": len(vals), "dur_ms": round(float(np.median(durs)), 0) if durs else 0.0, k_val: round(float(np.median(vals)), 1) if vals else 0.0}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="logs/h2_v2d_ar18/ckpt_002500.pt")
    ap.add_argument("--ckpt_foe", default="logs/h2_v1/ckpt_008000.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--foe", default="logs/planner_sp_v15b_jerk28w2.pt")
    ap.add_argument("--planners", required=True, help="comma-separated name:path pairs")
    ap.add_argument("--n", type=int, default=128)
    a = ap.parse_args()

    dev = "cuda:0"
    ring = Ring(a.n, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt_foe)
    lang, lk = move_lang.load(a.lang, dev)
    ring.reset = lambda i: None
    bn = [x.split("/")[-1] for x in ring.scene["red"].body_names]
    head_idx = bn.index(next(b for b in bn if b in ("head_yaw_link", "head_link")))
    foe_net, foe_ck = load_planner(a.foe, dev)
    foe_sk, foe_sck = load_skill_vocab(foe_ck["skill"], dev)

    for item in [x.strip() for x in a.planners.split(",") if x.strip()]:
        nm, path = item.split(":", 1)
        out = audit_one(ring, lang, lk, nm, path, foe_net, foe_ck, foe_sk, foe_sck, head_idx)
        print(f"AUDIT_{nm}: {json.dumps(out)}", flush=True)


if __name__ == "__main__":
    main()
