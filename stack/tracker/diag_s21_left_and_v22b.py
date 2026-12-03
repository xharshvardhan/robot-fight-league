"""Session 21 Stage 0 Diagnostic:
1. Why did --left_w 3.0 (v22b_left3) leave left_arm at 0.7-7.6% yet jump <25 cm 11.2->17.0% & punch_quality 4->5?
2. Exact left-hand failure decomposition (jab_head / lead_hook reach, min_d to head, closing speed, and --strike_thr contact survival).
3. Distance / toe-lock geometry across v15b, v20a, v21a, v22b (explaining Coach distance 8 -> 7 -> 6).
"""
import json
import math
import re
from collections import defaultdict

import numpy as np
import torch

import move_lang
from diag_punch_aiming import get_target_body_ids, reset_pair
from label_moves import MOVE_ID, PUNCH_IDS
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from ring import CLOSE_LO, SIZE, STRIKE_V, STRIKER, Ring
from skill_vocab import load_skill_vocab


@torch.no_grad()
def inspect_fighter(ring, lang, lk, fighter_path, foe_path, seconds=9.0, seed=0):
    dev, N = ring.dev, ring.N
    torch.manual_seed(seed)
    net, ck = load_planner(fighter_path, dev)
    sk, sck = load_skill_vocab(ck["skill"], dev)
    fnet, fck = load_planner(foe_path, dev)
    fsk, fsck = load_skill_vocab(fck["skill"], dev)
    active_moves = sck["active_moves"]
    is_strike = torch.tensor([MOVE_ID.get(nm, -1) in PUNCH_IDS for nm in active_moves], dtype=torch.bool, device=dev)
    is_left_move = torch.tensor([nm.startswith(("jab", "lead")) for nm in active_moves], dtype=torch.bool, device=dev)
    m = ring.motion

    g = {s: ring.starts[torch.randint(len(ring.starts), (N,), device=dev)] for s in ("red", "blue")}
    r_d = SIZE * (0.8 + 0.9 * torch.rand(N, device=dev))
    th = math.radians(40.0) * (2 * torch.rand(N, device=dev) - 1)
    wild = torch.rand(N, device=dev) < 0.25
    r_d = torch.where(wild, SIZE * (0.6 + 0.4 * torch.rand(N, device=dev)), r_d)
    turn = lambda: torch.where(wild, math.radians(130), math.radians(30)) * (2 * torch.rand(N, device=dev) - 1)  # noqa: E731
    hd_r = turn() * wild
    xy_b, hd_b = torch.stack((r_d * torch.cos(th), r_d * torch.sin(th)), -1), th + math.pi + turn()
    xy_r = torch.zeros(N, 2, device=dev)
    ids = torch.arange(N, device=dev)
    odd = (ids % 2 == 1)
    xy_r, xy_b = torch.where(odd[:, None], xy_b, xy_r), torch.where(odd[:, None], xy_r, xy_b)
    hd_r, hd_b = torch.where(odd, hd_b, hd_r), torch.where(odd, hd_r, hd_b)
    reset_pair(ring, g["red"], g["blue"], xy_r, hd_r, xy_b, hd_b)

    zr = lang.write(move_lang.commands(m, g["red"], lk["G"]))
    zb = lang.write(move_lang.commands(m, g["blue"], lk["G"]))
    red = PlannerDriver(net, ck, sk, sck, ring, "red", lang, zr, delay=1, tau=0.85, u_clip=1.8, sample=True)
    blue = PlannerDriver(fnet, fck, fsk, fsck, ring, "blue", lang, zb, delay=1, tau=0.85, u_clip=1.8, sample=True)

    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone_w = torch.tensor([1.5 if re.search("head|d435|mid360", x) else 1.0 if re.search("torso|logo|waist|pelvis", x) else 0.0 for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    left_part = torch.tensor(["left" in x for x in parts], device=dev)
    head_b_idx, _ = get_target_body_ids(ring, "blue")

    T = int(seconds * 50)
    # Track per-contact stats split by left vs right striker
    c_stats = {
        "left": {"rel": [], "s": [], "j": [], "mv": []},
        "right": {"rel": [], "s": [], "j": [], "mv": []},
    }
    # Track every active punch window (every 10 ticks = 0.2s hold when a strike move starts)
    prev_m = torch.full((N,), -1, dtype=torch.long, device=dev)
    active_p = torch.zeros(N, dtype=torch.bool, device=dev)
    p_move = torch.zeros(N, dtype=torch.long, device=dev)
    p_hand = torch.zeros(N, dtype=torch.long, device=dev)
    p_age = torch.zeros(N, dtype=torch.long, device=dev)
    p_min_d = torch.full((N,), 9.9, device=dev)
    p_lat_y = torch.full((N,), 9.9, device=dev)
    p_x_sh = torch.full((N,), 9.9, device=dev)
    p_rng = torch.zeros(N, device=dev)
    p_max_vc = torch.full((N,), -9.9, device=dev)
    p_max_ext = torch.zeros(N, device=dev)

    by_mv_punches = defaultdict(lambda: {"min_d": [], "lat_y": [], "x_sh": [], "rng": [], "vc": [], "ext": []})
    pel_dists, foot_gaps = [], []

    def flush(mask):
        if not mask.any():
            return
        idx = mask.nonzero(as_tuple=False).squeeze(-1)
        for ii in idx.tolist():
            nm = active_moves[int(p_move[ii].item())]
            rec = by_mv_punches[nm]
            rec["min_d"].append(float(p_min_d[ii].item()))
            rec["lat_y"].append(float(p_lat_y[ii].item()))
            rec["x_sh"].append(float(p_x_sh[ii].item()))
            rec["rng"].append(float(p_rng[ii].item()))
            rec["vc"].append(float(p_max_vc[ii].item()))
            rec["ext"].append(float(p_max_ext[ii].item()))
        active_p[idx] = False

    for t in range(T):
        red.step()
        blue.step()
        ring.contacts = []
        ring.tick()

        pw, Rw = ring.world("red")[:2]
        pb, _, vb = ring.world("blue")[:3]
        wp, wv = ring.limbs_now("red")
        bp_l = ring.limbs_now("blue")[0]
        dist = (pb[:, :2] - pw[:, :2]).norm(dim=-1)
        if t >= 100 and t % 5 == 0:
            pel_dists.append((dist * 100.0).cpu().numpy())
            fg = torch.cdist(wp[:, 2:, :2], bp_l[:, 2:, :2]).amin((1, 2)) * 100.0
            foot_gaps.append(fg.cpu().numpy())

        m_cur = red.m_prev
        if t % 5 == 0:
            # Start new punch episode on strike move onset
            started = is_strike[m_cur] & ((~active_p) | (m_cur != p_move) | (p_age >= 12))
            if started.any():
                flush(started & active_p)
                active_p[started] = True
                p_move[started] = m_cur[started]
                p_hand[started] = torch.where(is_left_move[m_cur[started]], 0, 1)
                p_age[started] = 0
                p_min_d[started] = 9.9
                p_lat_y[started] = 9.9
                p_x_sh[started] = 9.9
                p_rng[started] = dist[started]
                p_max_vc[started] = -9.9
                p_max_ext[started] = 0.0
            prev_m = m_cur.clone()

        if active_p.any():
            p_age[active_p] += 1
            head_b = ring.scene["blue"].data.body_link_pos_w[:, head_b_idx]
            fp = wp[ids, p_hand]
            fv = wv[ids, p_hand]
            vec = head_b - fp
            d_h = vec.norm(dim=-1)
            vc = ((fv - vb) * (vec / d_h.clamp(min=1e-3)[:, None])).sum(-1)
            # Red local frame: x = forward toward blue, y = left
            fwd = (pb[:, :2] - pw[:, :2]) / dist.clamp(min=1e-3)[:, None]
            lft = torch.stack((-fwd[:, 1], fwd[:, 0]), -1)
            rel_xy = fp[:, :2] - pw[:, :2]
            ext_x = (rel_xy * fwd).sum(-1)
            err_xy = head_b[:, :2] - fp[:, :2]
            x_sh = (err_xy * fwd).sum(-1)
            lat_y = (err_xy * lft).sum(-1).abs()

            better = active_p & (d_h < p_min_d)
            p_min_d = torch.where(better, d_h, p_min_d)
            p_lat_y = torch.where(better, lat_y, p_lat_y)
            p_x_sh = torch.where(better, x_sh, p_x_sh)
            p_max_vc = torch.where(active_p, torch.maximum(p_max_vc, vc), p_max_vc)
            p_max_ext = torch.where(active_p, torch.maximum(p_max_ext, ext_x), p_max_ext)
            flush(active_p & (p_age >= 15))

        if ring.contacts:
            call = torch.cat(ring.contacts)
            c_hit = call[(call[:, 5] == 1) & striker[call[:, 6].long()] & (zone_w[call[:, 3].long()] > 0)]
            if len(c_hit):
                rel = c_hit[:, 1]
                raw_j = c_hit[:, 0]
                sc = ((rel - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * raw_j
                lf = left_part[c_hit[:, 6].long()]
                ei = c_hit[:, 4].long()
                for k_i in range(len(c_hit)):
                    side = "left" if bool(lf[k_i].item()) else "right"
                    c_stats[side]["rel"].append(float(rel[k_i].item()))
                    c_stats[side]["s"].append(float(sc[k_i].item()))
                    c_stats[side]["j"].append(float(raw_j[k_i].item()))
                    c_stats[side]["mv"].append(active_moves[int(m_cur[ei[k_i]].item())])
    flush(active_p)
    ring.command.clear()

    def sum_contacts(d):
        n = len(d["rel"])
        if n == 0:
            return {"raw_n": 0}
        rel = np.array(d["rel"])
        s = np.array(d["s"])
        mv_cnt = defaultdict(int)
        for nm in d["mv"]:
            mv_cnt[nm] += 1
        return {
            "raw_n": n,
            "panel_gt1ms_n": int((rel > 1.0).sum()),
            "thr_rel_ok_n": int((rel >= 1.6).sum()),
            "thr_both_ok_n": int(((rel >= 1.6) & (s >= 2.0)).sum()),
            "thr_rel_ok_s_1to2_n": int(((rel >= 1.6) & (s >= 1.0) & (s < 2.0)).sum()),
            "thr_rel_ok_s_lt1_n": int(((rel >= 1.6) & (s < 1.0)).sum()),
            "rel_med": round(float(np.median(rel)), 2),
            "rel_p75": round(float(np.percentile(rel, 75)), 2),
            "s_pos_med": round(float(np.median(s[s > 0])) if (s > 0).any() else 0.0, 2),
            "s_tot": round(float(s.sum()), 1),
            "top_moves": sorted(mv_cnt.items(), key=lambda kv: -kv[1])[:4],
        }

    mv_out = {}
    for nm, rec in sorted(by_mv_punches.items()):
        md = np.array(rec["min_d"])
        ly = np.array(rec["lat_y"])
        xs = np.array(rec["x_sh"])
        rg = np.array(rec["rng"])
        vc = np.array(rec["vc"])
        ex = np.array(rec["ext"])
        in70 = rg <= 0.70
        mv_out[nm] = {
            "n": int(len(md)),
            "pct_rng_le70": round(float(in70.mean()), 3),
            "pct_lt25cm": round(float((md < 0.25).mean()), 3),
            "pct_lt25cm_in70": round(float((md[in70] < 0.25).mean()) if in70.any() else 0.0, 3),
            "min_d_med_cm": round(float(np.median(md) * 100), 1),
            "lat_y_med_cm": round(float(np.median(ly) * 100), 1),
            "x_sh_med_cm": round(float(np.median(xs) * 100), 1),
            "ext_med_cm": round(float(np.median(ex) * 100), 1),
            "vc_med_ms": round(float(np.median(vc)), 2),
        }

    pd_all = np.concatenate(pel_dists)
    fg_all = np.concatenate(foot_gaps)
    return {
        "contacts": {"left": sum_contacts(c_stats["left"]), "right": sum_contacts(c_stats["right"])},
        "by_punch_move": mv_out,
        "spacing": {
            "pel_p10_cm": round(float(np.percentile(pd_all, 10)), 1),
            "pel_p25_cm": round(float(np.percentile(pd_all, 25)), 1),
            "pel_p50_cm": round(float(np.percentile(pd_all, 50)), 1),
            "pel_p75_cm": round(float(np.percentile(pd_all, 75)), 1),
            "pct_pel_lt_75.6cm": round(float((pd_all < 75.6).mean()), 3),
            "pct_pel_lt_64.8cm": round(float((pd_all < 64.8).mean()), 3),
            "foot_gap_p25_cm": round(float(np.percentile(fg_all, 25)), 1),
            "foot_gap_p50_cm": round(float(np.percentile(fg_all, 50)), 1),
            "pct_foot_lt_20cm": round(float((fg_all < 20.0).mean()), 3),
        },
    }


def main():
    dev, N = "cuda:0", 128
    ring = Ring(N, "logs/h2_v1/ckpt_008000.pt", "data/box_h2", dev)
    lang, lk = move_lang.load("logs/move_v1.pt", dev)
    ring.reset = lambda i: None
    foe = "logs/planner_sp_v15b_jerk28w2.pt"
    out = {}
    for tag, p in [
        ("v15b", "logs/planner_sp_v15b_jerk28w2.pt"),
        ("v20a", "logs/planner_sp_v20a_thr_t45.pt"),
        ("v21a", "logs/planner_sp_v21a_thr_aim.pt"),
        ("v22b", "logs/planner_sp_v22b_left3.pt"),
    ]:
        out[tag] = inspect_fighter(ring, lang, lk, p, foe, seconds=9.0, seed=0)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
