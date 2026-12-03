"""Session 42 Stage 0 Locked-Gate Benchmark (diag_s42_stage0.py, ~4 min on the training machine).

Runs BOTH Stage 0 gates strictly before any RL GPU spend:
  1. 2-min zero-RL companion check: --u_punches_only (u=0 on non-punches, inherited u on punches)
     on frozen sp_v41a_kl0 & sp_v38b_int_mh2 vs v15b_h2v1.
  2. Full locked Stage 0 gate on skill_ar_v1.pt (at proto_blend = 1.0 and 0.65) vs skill_v4.pt:
     - LOCKED BAR (FIXED): stab9_jerk <= 39.5 (u=0), stab9_stand >= 0.990/0.980,
       step_back <= -15 cm, circle_L >= +18 cm, circle_R <= -15 cm, footwork planted <= 0.86,
       slip_L/R >= 14 cm, duck_weave in [-24, -18] cm (0% falls), zero-RL live jerk <= 33.5 & down 0.0%.
"""
import argparse
import json

import numpy as np
import torch

import move_lang
from blinkmimic.rotations import mv3
from brain import Steady
from diag_s38_stage0 import setup_mix
from label_moves import H, MOVE_ID, label_motion_lib
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from ring import CLOSE_LO, FALL_Z, SIZE, STRIKE_V, STRIKER, Ring, _heading, _wrap, _yaw
from skill_flow import benchmark_book
from skill_vocab import load_skill_vocab


@torch.no_grad()
def live_probe(ring, lang, lk, planner_path, sk_obj, sck, foe_obj, head_idx, tag, u_punches_only=None, zero_all_u=False):
    import re
    N, dev = ring.N, ring.dev
    m = ring.motion
    pnet, pck = load_planner(planner_path, dev)
    if zero_all_u:
        pck = dict(pck)
        # Clone weights with head_u zeroed for clean cross-book zero-RL live stability probe
        import copy
        pnet = copy.deepcopy(pnet)
        torch.nn.init.zeros_(pnet.head_u[-1].weight)
        torch.nn.init.zeros_(pnet.head_u[-1].bias)
    am = list(sck["active_moves"])
    fnet, fck, fsk, fsck = foe_obj
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone = torch.tensor([bool(re.search("head|d435|mid360|torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    left_p = torch.tensor(["left" in x for x in parts], device=dev)

    g = setup_mix(ring, N, dev)
    red = PlannerDriver(
        pnet, pck, sk_obj, sck, ring, "red", lang,
        lang.write(move_lang.commands(m, g["red"], lk["G"])),
        delay=1, tau=0.85, u_clip=1.8, sample=True,
        u_punches_only=u_punches_only,
    )
    blue = PlannerDriver(
        fnet, fck, fsk, fsck, ring, "blue", lang,
        lang.write(move_lang.commands(m, g["blue"], lk["G"])),
        delay=1, tau=0.85, u_clip=1.8, sample=True,
    )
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
    ap.add_argument("--ar_skill", default="logs/skill_ar_v1.pt")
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

    # 1. Companion 2-min zero-RL check: --u_punches_only on frozen sp_v41a_kl0 & sp_v38b_int_mh2
    for tag, pp, upo in [
        ("v41a_base", "logs/planner_sp_v41a_kl0.pt", False),
        ("v41a_u_punches_only", "logs/planner_sp_v41a_kl0.pt", True),
        ("v38b_base", "logs/planner_sp_v38b_int_mh2.pt", False),
        ("v38b_u_punches_only", "logs/planner_sp_v38b_int_mh2.pt", True),
    ]:
        print("UPO_CHECK:", json.dumps(live_probe(ring, lang, lk, pp, sk_v4, sck_v4, v15_obj, head_idx, tag, u_punches_only=upo)), flush=True)

    # 2. Locked Stage 0 gate on skill_ar_v1 (proto_blend = 1.0 and 0.65)
    sk_ar, sck_ar = load_skill_vocab(a.ar_skill, dev)
    for pb in (1.0, 0.65):
        sk_ar.proto_blend = pb
        b_ar = benchmark_book(ring, lang, zs, sk_ar, am, g_eval, head_idx, eps_mode="prior")
        print(f"BENCH_skill_ar_pb{int(pb * 100)}:", json.dumps(b_ar), flush=True)
        # Zero-RL live probes with u=0 (cross-book clean transfer check!)
        for ptag, pp in [
            ("v41a_u0", "logs/planner_sp_v41a_kl0.pt"),
            ("v38b_u0", "logs/planner_sp_v38b_int_mh2.pt"),
        ]:
            print("AR_LIVE:", json.dumps(live_probe(ring, lang, lk, pp, sk_ar, sck_ar, v15_obj, head_idx, f"ar_pb{int(pb * 100)}_{ptag}", zero_all_u=True)), flush=True)

    print("READY_S42_STAGE0", flush=True)


if __name__ == "__main__":
    main()
