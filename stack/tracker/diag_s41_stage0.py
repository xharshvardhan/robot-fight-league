"""Session 41 Stage 0 Locked-Gate Benchmark for RealClipBook (diag_s41_stage0.py, ~4 min on the training machine).

Tests non-averaging RealClipBook modes (fw_b5, fw_b6, fwd_b5, fwd_b6, all_b5) against skill_v4.pt
under our STRICT LOCKED Stage 0 Gate (NEVER RELAXED):
  1. stab9_jerk <= 39.5 (u=0, strictly <= skill_v4.pt's ~39.9!)
  2. stab9_stand >= 0.990 (u=0) AND >= 0.980 (u=0.3)
  3. Zero-RL live jerk <= 33.5 AND white_down == 0.0% on sp_v31a_s0 & sp_v38b_int_mh2 vs v15b_h2v1
  4. Footwork improvement: step_back <= -15 cm, circle_right <= -15 cm, circle_left >= +18 cm,
     footwork planted <= 0.86; plus safe duck_weave in [-24, -15] cm if dodges enabled!
"""
import argparse
import json

import torch

import move_lang
from diag_s39_stage0 import live_zero_rl_book
from label_moves import H, MOVE_ID, label_motion_lib
from planner_pretrain import load_planner
from real_clip_book import HybridRealSkill, RealClipBook, parse_rcb_spec
from ring import SIZE, Ring
from skill_flow import benchmark_book
from skill_vocab import load_skill_vocab


def live_probe_hybrid(ring, lang, lk, planner_path, sk_obj, sck, foe_obj, head_idx, tag):
    """Same exact live zero-RL probe as diag_s39_stage0, plus live footwork/duck amplitudes & orbit."""
    import math, re
    import numpy as np
    from blinkmimic.rotations import mat_to_quat, mv3
    from brain import Steady
    from diag_s38_stage0 import setup_mix
    from planner_panel import PlannerDriver
    from ring import CLOSE_LO, FALL_Z, STRIKE_V, STRIKER, _heading, _wrap, _yaw

    N, dev = ring.N, ring.dev
    m = ring.motion
    pnet, pck = load_planner(planner_path, dev)
    am = list(sck["active_moves"])
    fnet, fck, fsk, fsck = foe_obj
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone = torch.tensor([bool(re.search("head|d435|mid360|torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    left_p = torch.tensor(["left" in x for x in parts], device=dev)

    g = setup_mix(ring, N, dev)
    red = PlannerDriver(pnet, pck, sk_obj, sck, ring, "red", lang, lang.write(move_lang.commands(m, g["red"], lk["G"])), delay=1, tau=0.85, u_clip=1.8, sample=True)
    blue = PlannerDriver(fnet, fck, fsk, fsck, ring, "blue", lang, lang.write(move_lang.commands(m, g["blue"], lk["G"])), delay=1, tau=0.85, u_clip=1.8, sample=True)
    st = Steady(ring)
    land, land_l, taken = torch.zeros(N, device=dev), torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    down = torch.zeros(N, dtype=torch.bool, device=dev)
    M_l, H_l, P_l, R_l, PB_l = [], [], [], [], []
    for _ in range(450):
        red.step(); blue.step()
        ring.contacts = []
        ring.tick()
        st.see(("red",))
        pw, Rw = ring.world("red")[:2]
        pb = ring.world("blue")[0]
        down |= pw[:, 2] < FALL_Z * SIZE
        M_l.append(red.m_prev.clone())
        H_l.append(ring.scene["red"].data.body_link_pos_w[:, head_idx].clone())
        P_l.append(pw.clone()); R_l.append(Rw.clone()); PB_l.append(pb.clone())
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
    M_t, H_t, P_t, R_t, PB_t = torch.stack(M_l, 1), torch.stack(H_l, 1), torch.stack(P_l, 1), torch.stack(R_l, 1), torch.stack(PB_l, 1)
    ang = torch.atan2(P_t[:, :, 1] - PB_t[:, :, 1], P_t[:, :, 0] - PB_t[:, :, 0])
    d_orb = float(torch.rad2deg(_wrap(ang[:, -1] - ang[:, 0]).abs()).median().item())

    amp_out = {}
    for nm in ("circle_left", "circle_right", "step_back", "slip_left", "slip_right", "duck_weave"):
        ai = am.index(nm)
        is_m = M_t == ai
        starts = is_m & torch.cat((torch.ones(N, 1, dtype=torch.bool, device=dev), ~is_m[:, :-1]), 1)
        vals = []
        for bi in range(N):
            for ts in starts[bi].nonzero(as_tuple=False).squeeze(-1).tolist():
                if ts + 15 >= 450:
                    continue
                if nm == "duck_weave":
                    vals.append(float((H_t[bi, ts:ts + 15, 2] - H_t[bi, ts, 2]).min().item() * 100.0))
                else:
                    Ht = _yaw(_heading(R_t[bi, ts:ts + 1])).transpose(-1, -2)
                    if nm in ("circle_left", "circle_right", "step_back"):
                        pr = mv3(Ht, P_t[bi, ts:ts + 15] - P_t[bi, ts:ts + 1])
                        if nm == "circle_left":
                            vals.append(float(pr[:, 1].max().item() * 100.0))
                        elif nm == "circle_right":
                            vals.append(float(pr[:, 1].min().item() * 100.0))
                        else:
                            vals.append(float(pr[:, 0].min().item() * 100.0))
                    else:
                        hr = mv3(Ht, H_t[bi, ts:ts + 15] - H_t[bi, ts:ts + 1])
                        vals.append(float(hr[:, 1].max().item() * 100.0) if nm == "slip_left" else float(hr[:, 1].min().item() * 100.0))
        amp_out[nm] = {"ep": len(vals), "med_cm": round(float(np.median(vals)), 1) if vals else 0.0}

    return {
        "tag": tag, "landed": round(float(land.mean()), 2), "taken": round(float(taken.mean()), 2),
        "net": round(float((land - taken).mean()), 2),
        "left_share": round(float(land_l.sum() / land.sum().clamp(min=1e-4)), 3),
        "down": round(float(down.float().mean()), 3),
        "jerk": round(rep["joint_jerk_rad_s2"], 2), "flat": round(rep["both_feet_planted"], 3),
        "lean": round(rep["lean_deg"], 2), "orbit_net_deg": round(d_orb, 1),
        "amps": amp_out,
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

    sk_v4, sck_v4 = load_skill_vocab("logs/skill_v4.pt", dev)
    am = list(sck_v4["active_moves"])
    m = ring.motion
    allf = torch.arange(m.root_p.shape[0], device=dev)
    zs = torch.cat([lang.write(move_lang.commands(m, x, lk["G"])) for x in allf.split(8192)])
    raw_labels = label_motion_lib(m, ring.limbs, h=H, extended=False)
    left = m.clip_end[m.clip_id] - allf
    held = m.clip_id % 10 == 0
    g_pool = allf[(left > H + 1) & held & (raw_labels == MOVE_ID["bounce_guard"])]
    torch.manual_seed(0)
    g_eval = g_pool[torch.randint(len(g_pool), (N,), device=dev)]

    v15_net, v15_ck = load_planner("logs/planner_sp_v15b_jerk28w2.pt", dev)
    v15_sk, v15_sck = load_skill_vocab(v15_ck["skill"], dev)
    v15_obj = (v15_net, v15_ck, v15_sk, v15_sck)

    # Baseline skill_v4
    b_v4 = benchmark_book(ring, lang, zs, sk_v4, am, g_eval, head_idx, eps_mode="prior")
    print("BENCH_skill_v4:", json.dumps(b_v4), flush=True)
    for tag, pp in [
        ("v4_on_s0", "logs/planner_sp_v31a_h2v2d_v15b.pt"),
        ("v4_on_v38b", "logs/planner_sp_v38b_int_mh2.pt"),
        ("v4_on_v40a", "logs/planner_sp_v40a_foot_angle.pt"),
    ]:
        print("LIVE_PROBE:", json.dumps(live_probe_hybrid(ring, lang, lk, pp, sk_v4, sck_v4, v15_obj, head_idx, tag)), flush=True)

    # Test RealClipBook modes against STRICT LOCKED Gate (stab9_jerk <= 39.5, stab9_stand >= 0.990/0.980, live jerk <= 33.5)
    for spec in ("fw_b5", "fw_b6", "fwd_b5", "fwd_b6", "all_b5"):
        cfg = parse_rcb_spec(spec)
        rcb = RealClipBook(ring, lk, am, **cfg)
        hsk = HybridRealSkill(sk_v4, rcb)
        b_cur = benchmark_book(ring, lang, zs, hsk, am, g_eval, head_idx, eps_mode="prior")
        print(f"BENCH_{spec}:", json.dumps({"counts": rcb.counts, "bench": b_cur}), flush=True)
        # Live zero-RL probe on frozen planners
        for ptag, pp in [
            ("s0", "logs/planner_sp_v31a_h2v2d_v15b.pt"),
            ("v38b", "logs/planner_sp_v38b_int_mh2.pt"),
            ("v40a", "logs/planner_sp_v40a_foot_angle.pt"),
        ]:
            print("LIVE_PROBE:", json.dumps(live_probe_hybrid(ring, lang, lk, pp, hsk, sck_v4, v15_obj, head_idx, f"{spec}_on_{ptag}")), flush=True)

    print("READY_S41_STAGE0", flush=True)


if __name__ == "__main__":
    main()
