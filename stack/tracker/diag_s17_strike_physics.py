"""Session 17 Stage 0 Strike, Dwell, and Reward-Budget Physics Diagnostic.

Directly measures (zero RL, ~60 s on A100):
  1. Comparing v15b, v6b_punch, v7b_stepfeet, v8b_pocket, and v9_nostep vs sp_v15b_jerk28w2 (128 bouts):
     - Contact closing speed (rel) & raw impulse (J) & scaled s_hit distributions:
       slow touches (rel <= 1.0 -> visible on video, 0 N.s on panel!), grazes (rel > 1.0, s_hit < 2.0),
       solid hits (rel > 1.0, s_hit >= 2.0), and fast hits (rel >= 2.0 m/s).
     - Which active move (m_cur) produces left vs right contacts (explains rear_hook vs left_arm_share).
     - Arm-dwell physics (Coach Fault 1): fraction extended > 0.35 m, median/p90 extension run length (s),
       and fist speed while parked within 0.35 m of opponent head.
     - Exact per-bout reward budget decomposition under planner_train.py (--taken 0.25 --point 1.0 --aim_w 1.0 --reach 0.30).
  2. Exact 8-bout film seed=0 audit of sp_22m_v9_nostep vs sp_v15b_jerk28w2 (matching show_22m_v9_vs_v15b.mp4)
     to reconcile Coach's 9 vs 7 clean punches with panel's -8.3 N.s.
"""
import argparse
import json
import math
import re
from collections import defaultdict

import torch

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Steady
from diag_punch_aiming import get_target_body_ids, reset_pair
from label_moves import MOVE_ID, PUNCH_IDS
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from ring import CLOSE_LO, SIZE, STRIKE_V, STRIKER, Ring, _heading, _wrap
from skill_vocab import EXEC, load_skill_vocab


@torch.no_grad()
def analyze_fighter(ring, lang, lk, fighter_path, foe_path, seconds=9.0, seed=0, pocket=True):
    dev, N = ring.dev, ring.N
    torch.manual_seed(seed)
    net, ck = load_planner(fighter_path, dev)
    sk, sck = load_skill_vocab(ck["skill"], dev)
    fnet, fck = load_planner(foe_path, dev)
    fsk, fsck = load_skill_vocab(fck["skill"], dev)
    active_moves = sck["active_moves"]
    is_strike = torch.tensor([MOVE_ID.get(nm, -1) in PUNCH_IDS for nm in active_moves], dtype=torch.bool, device=dev)
    is_left_strike = torch.tensor([nm.startswith(("jab", "lead")) for nm in active_moves], dtype=torch.bool, device=dev)
    is_body_strike = torch.tensor([nm.endswith("_body") for nm in active_moves], dtype=torch.bool, device=dev)
    m = ring.motion

    # Exact planner_panel.py --mix start distribution (seed=0)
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
    steady = Steady(ring)

    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone_w = torch.tensor([1.5 if re.search("head|d435|mid360", x) else 1.0 if re.search("torso|logo|waist|pelvis", x) else 0.0 for x in parts], device=dev)
    head_part = torch.tensor([bool(re.search("head|d435|mid360", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    left_part = torch.tensor(["left" in x for x in parts], device=dev)
    head_b_idx, torso_b_idx = get_target_body_ids(ring, "blue")

    T = int(seconds * 50)
    # Contact accumulators (white landing on blue, and blue landing on white)
    w_all_rel, w_all_j, w_all_s, w_all_hd, w_all_lf, w_all_mv = [], [], [], [], [], []
    b_all_rel, b_all_j, b_all_s = [], [], []
    # Arm dwell tracking
    ext_run = torch.zeros(N, 2, dtype=torch.long, device=dev)
    ext_runs_done = [[], []]  # left, right
    ext_ticks = torch.zeros(2, device=dev)
    near_spd_sum = torch.zeros(2, device=dev)
    near_cnt = torch.zeros(2, device=dev)
    # Reward budget accumulators (mean per bout)
    rew_imp = torch.zeros(N, device=dev)
    rew_point = torch.zeros(N, device=dev)
    rew_aim_prox = torch.zeros(N, device=dev)
    rew_aim_hit = torch.zeros(N, device=dev)
    rew_reach = torch.zeros(N, device=dev)
    rew_taken_025 = torch.zeros(N, device=dev)
    rew_jerk = torch.zeros(N, device=dev)

    # Per-bout details for first 8 bouts (film audit)
    b8_w_raw = torch.zeros(min(N, 8), device=dev)
    b8_w_s = torch.zeros(min(N, 8), device=dev)
    b8_w_slow = torch.zeros(min(N, 8), dtype=torch.long, device=dev)
    b8_w_fast = torch.zeros(min(N, 8), dtype=torch.long, device=dev)
    b8_w_v2 = torch.zeros(min(N, 8), dtype=torch.long, device=dev)
    b8_w_maxv = torch.zeros(min(N, 8), device=dev)
    b8_b_raw = torch.zeros(min(N, 8), device=dev)
    b8_b_s = torch.zeros(min(N, 8), device=dev)
    b8_b_slow = torch.zeros(min(N, 8), dtype=torch.long, device=dev)
    b8_b_fast = torch.zeros(min(N, 8), dtype=torch.long, device=dev)
    b8_b_v2 = torch.zeros(min(N, 8), dtype=torch.long, device=dev)
    b8_b_maxv = torch.zeros(min(N, 8), device=dev)

    for t in range(T):
        red.step()
        blue.step()
        ring.contacts = []
        ring.tick()
        row_st = steady.see(("red",))
        if "joint_jerk_rad_s2" in row_st:
            rew_jerk -= (0.02 / EXEC) * (row_st["joint_jerk_rad_s2"] - 28.0).clamp(min=0.0) / 10.0

        pw, Rw = ring.world("red")[:2]
        pb, Rb, vb = ring.world("blue")[:3]
        wp, wv = ring.limbs_now("red")
        bp_b = ring.scene["blue"].data.body_link_pos_w
        tgt_h = bp_b[:, head_b_idx]
        tgt_c = bp_b[:, torso_b_idx] + 0.15 * Rb[:, :, 2]

        # Arm extension & dwell in red heading frame
        hy = _heading(Rw)
        c, sn = torch.cos(hy), torch.sin(hy)
        dx = wp[:, :2, 0] - pw[:, 0:1]
        dy = wp[:, :2, 1] - pw[:, 1:2]
        fx = c[:, None] * dx + sn[:, None] * dy
        is_ext = fx > 0.35
        ext_ticks += is_ext.float().mean(0)
        ended = (~is_ext) & (ext_run > 0)
        if ended.any():
            for hi in (0, 1):
                vals = ext_run[ended[:, hi], hi]
                if len(vals):
                    ext_runs_done[hi].append(vals.cpu())
        ext_run = torch.where(is_ext, ext_run + 1, torch.zeros_like(ext_run))
        # Speed when within 0.35 m of opp head
        d_f_h = (tgt_h[:, None] - wp[:, :2]).norm(dim=-1)
        spd_f = wv[:, :2].norm(dim=-1)
        near_h = d_f_h < 0.35
        near_spd_sum += (spd_f * near_h.float()).sum(0)
        near_cnt += near_h.float().sum(0)

        # Mirror planner_train.py reach & aim_w reward computation
        dist_s = (pb[:, :2] - pw[:, :2]).norm(dim=-1)
        max_r = 0.76 if pocket else 1.35
        in_r = (dist_s > 0.45 * SIZE) & (dist_s < max_r * SIZE)
        best_c = torch.zeros(N, device=dev)
        for tgt in (tgt_h, tgt_c):
            d_t = tgt[:, None] - wp[:, :2]
            dd_t = d_t.norm(dim=-1).clamp(min=1e-3)
            u_t = d_t / dd_t[..., None]
            vc = ((wv[:, :2] - vb[:, None]) * u_t).sum(-1)
            prox = torch.exp(-dd_t / (0.25 * SIZE))
            score_h = ((vc - 1.0).clamp(min=0.0) / 2.5).clamp(max=1.5) * prox
            best_c = torch.maximum(best_c, score_h.amax(-1))
        rew_reach += (0.30 / EXEC) * best_c * in_r.float()

        m_cur = red.m_prev
        in_a = is_strike[m_cur] & (dist_s > 0.42 * SIZE) & (dist_s < max_r * SIZE)
        if in_a.any():
            h_idx = torch.where(is_left_strike[m_cur], 0, 1)
            fist_p = wp[ids, h_idx]
            fist_v = wv[ids, h_idx]
            tgt_a = torch.where(is_body_strike[m_cur][:, None], tgt_c, tgt_h)
            vec_a = tgt_a - fist_p
            d_a = vec_a.norm(dim=-1).clamp(min=1e-3)
            vc_a = ((fist_v - vb) * (vec_a / d_a[:, None])).sum(-1)
            prec = torch.exp(-0.5 * (d_a / (0.16 * SIZE)).square())
            fast_ok = ((vc_a - 0.8).clamp(min=0.0) / 2.0).clamp(max=1.5)
            rew_aim_prox += (1.0 / EXEC) * prec * fast_ok * in_a.float()

        if ring.contacts:
            call = torch.cat(ring.contacts)
            call = call[striker[call[:, 6].long()] & (zone_w[call[:, 3].long()] > 0)]
            if len(call):
                j_raw = call[:, 0]
                rel_v = call[:, 1]
                s_sc = ((rel_v - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * j_raw
                wz = zone_w[call[:, 3].long()]
                # White hit Blue (hit_side == 1)
                mh = call[:, 5] == 1
                if mh.any():
                    ch = call[mh]
                    ei = ch[:, 4].long()
                    jh, rh, sh, wh = j_raw[mh], rel_v[mh], s_sc[mh], wz[mh]
                    hd = head_part[ch[:, 3].long()]
                    lf = left_part[ch[:, 6].long()]
                    mv = m_cur[ei]
                    w_all_rel.append(rh.cpu())
                    w_all_j.append(jh.cpu())
                    w_all_s.append(sh.cpu())
                    w_all_hd.append(hd.cpu())
                    w_all_lf.append(lf.cpu())
                    w_all_mv.append(mv.cpu())
                    rew_imp.index_add_(0, ei, 0.5 * sh * wh)
                    rew_point.index_add_(0, ei, 1.0 * (sh > 0).float() * wh)
                    rew_aim_hit.index_add_(0, ei, 0.4 * sh * hd.float())
                    m8 = ei < 8
                    if m8.any():
                        e8, j8, r8, s8 = ei[m8], jh[m8], rh[m8], sh[m8]
                        b8_w_raw.index_add_(0, e8, j8)
                        b8_w_s.index_add_(0, e8, s8)
                        b8_w_slow.index_add_(0, e8, (r8 <= CLOSE_LO).long())
                        b8_w_fast.index_add_(0, e8, (r8 > CLOSE_LO).long())
                        b8_w_v2.index_add_(0, e8, (r8 >= 2.0).long())
                        for k_i in range(len(e8)):
                            b8_w_maxv[e8[k_i]] = torch.maximum(b8_w_maxv[e8[k_i]], r8[k_i])
                # Blue hit White (hit_side == 0)
                mt = call[:, 5] == 0
                if mt.any():
                    ct = call[mt]
                    ei = ct[:, 4].long()
                    jt, rt, st_, wt = j_raw[mt], rel_v[mt], s_sc[mt], wz[mt]
                    b_all_rel.append(rt.cpu())
                    b_all_j.append(jt.cpu())
                    b_all_s.append(st_.cpu())
                    rew_taken_025.index_add_(0, ei, -0.5 * 0.25 * st_ * wt)
                    m8 = ei < 8
                    if m8.any():
                        e8, j8, r8, s8 = ei[m8], jt[m8], rt[m8], st_[m8]
                        b8_b_raw.index_add_(0, e8, j8)
                        b8_b_s.index_add_(0, e8, s8)
                        b8_b_slow.index_add_(0, e8, (r8 <= CLOSE_LO).long())
                        b8_b_fast.index_add_(0, e8, (r8 > CLOSE_LO).long())
                        b8_b_v2.index_add_(0, e8, (r8 >= 2.0).long())
                        for k_i in range(len(e8)):
                            b8_b_maxv[e8[k_i]] = torch.maximum(b8_b_maxv[e8[k_i]], r8[k_i])

    # Flush any still-extended runs
    for hi in (0, 1):
        vals = ext_run[ext_run[:, hi] > 0, hi]
        if len(vals):
            ext_runs_done[hi].append(vals.cpu())
    ring.command.clear()

    def qstats(t):
        if len(t) == 0:
            return {"n": 0}
        return {
            "n": int(len(t)),
            "mean": round(float(t.mean()), 2),
            "q25": round(float(torch.quantile(t, 0.25)), 2),
            "q50": round(float(torch.quantile(t, 0.50)), 2),
            "q75": round(float(torch.quantile(t, 0.75)), 2),
            "q90": round(float(torch.quantile(t, 0.90)), 2),
        }

    wr = torch.cat(w_all_rel) if w_all_rel else torch.zeros(0)
    wj = torch.cat(w_all_j) if w_all_j else torch.zeros(0)
    ws = torch.cat(w_all_s) if w_all_s else torch.zeros(0)
    whd = torch.cat(w_all_hd) if w_all_hd else torch.zeros(0, dtype=torch.bool)
    wlf = torch.cat(w_all_lf) if w_all_lf else torch.zeros(0, dtype=torch.bool)
    wmv = torch.cat(w_all_mv) if w_all_mv else torch.zeros(0, dtype=torch.long)

    br = torch.cat(b_all_rel) if b_all_rel else torch.zeros(0)
    bs = torch.cat(b_all_s) if b_all_s else torch.zeros(0)

    # Per-move contact & hand breakdown
    mv_stats = {}
    if len(wmv):
        for mi in range(len(active_moves)):
            mm = wmv == mi
            if mm.sum() >= 3:
                ms = ws[mm]
                mr = wr[mm]
                ml = wlf[mm]
                mv_stats[active_moves[mi]] = {
                    "all_c": int(mm.sum()),
                    "fast_c": int((mr > CLOSE_LO).sum()),
                    "s_Ns_tot": round(float(ms.sum()), 1),
                    "s_Ns_per_fast": round(float(ms[mr > CLOSE_LO].mean()), 2) if (mr > CLOSE_LO).any() else 0.0,
                    "rel_med": round(float(mr.median()), 2),
                    "left_share_s": round(float(ms[ml].sum() / ms.sum().clamp(min=1e-6)), 3),
                }

    dwell = {}
    for hi, nm in ((0, "left"), (1, "right")):
        runs = torch.cat(ext_runs_done[hi]).float() * 0.02 if ext_runs_done[hi] else torch.zeros(1)
        dwell[nm] = {
            "ext_frac": round(float(ext_ticks[hi] / T), 3),
            "run_s_q50": round(float(torch.quantile(runs, 0.50)), 3),
            "run_s_q90": round(float(torch.quantile(runs, 0.90)), 3),
            "run_s_max": round(float(runs.max()), 3),
            "spd_near_head_m_s": round(float(near_spd_sum[hi] / near_cnt[hi].clamp(min=1)), 2),
        }

    f_mask = wr > CLOSE_LO
    bf_mask = br > CLOSE_LO
    return {
        "N": N,
        "white_landed_Ns_bout": round(float(ws.sum() / N), 2),
        "blue_landed_Ns_bout": round(float(bs.sum() / N), 2),
        "white_contacts_per_bout": {
            "all_raw": round(len(wr) / N, 2),
            "slow_le_1ms_zero_panel": round(float((wr <= CLOSE_LO).sum()) / N, 2),
            "fast_gt_1ms": round(float(f_mask.sum()) / N, 2),
            "graze_s_lt_1Ns": round(float((f_mask & (ws < 1.0)).sum()) / N, 2),
            "mid_s_1_to_2Ns": round(float((f_mask & (ws >= 1.0) & (ws < 2.0)).sum()) / N, 2),
            "solid_s_ge_2Ns": round(float((f_mask & (ws >= 2.0)).sum()) / N, 2),
            "fast_v_ge_2ms": round(float((wr >= 2.0).sum()) / N, 2),
        },
        "white_fast_rel_m_s": qstats(wr[f_mask]),
        "white_fast_raw_J": qstats(wj[f_mask]),
        "white_fast_scaled_s": qstats(ws[f_mask]),
        "blue_fast_rel_m_s": qstats(br[bf_mask]),
        "blue_fast_scaled_s": qstats(bs[bf_mask]),
        "white_head_share_of_s": round(float(ws[whd].sum() / ws.sum().clamp(min=1e-6)), 3),
        "white_left_share_of_s": round(float(ws[wlf].sum() / ws.sum().clamp(min=1e-6)), 3),
        "arm_dwell": dwell,
        "reward_budget_per_bout": {
            "imp_0.5s": round(float(rew_imp.mean()), 2),
            "point_1.0": round(float(rew_point.mean()), 2),
            "aim_prox_1.0": round(float(rew_aim_prox.mean()), 2),
            "aim_hit_0.4": round(float(rew_aim_hit.mean()), 2),
            "reach_0.3": round(float(rew_reach.mean()), 2),
            "taken_0.25": round(float(rew_taken_025.mean()), 2),
            "jerk_0.02_t28": round(float(rew_jerk.mean()), 2),
        },
        "by_move": mv_stats,
        "bouts_0_7": [
            {
                "bout": i + 1,
                "w_raw_J": round(float(b8_w_raw[i]), 1), "w_s_Ns": round(float(b8_w_s[i]), 1),
                "w_slow": int(b8_w_slow[i]), "w_fast": int(b8_w_fast[i]), "w_v2": int(b8_w_v2[i]), "w_maxv": round(float(b8_w_maxv[i]), 2),
                "b_raw_J": round(float(b8_b_raw[i]), 1), "b_s_Ns": round(float(b8_b_s[i]), 1),
                "b_slow": int(b8_b_slow[i]), "b_fast": int(b8_b_fast[i]), "b_v2": int(b8_b_v2[i]), "b_maxv": round(float(b8_b_maxv[i]), 2),
            }
            for i in range(min(N, 8))
        ] if N <= 16 else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--motion_dir", required=True)
    ap.add_argument("--lang", required=True)
    a = ap.parse_args()
    dev = "cuda:0"
    foe = "logs/planner_sp_v15b_jerk28w2.pt"

    ring = Ring(128, a.ckpt, a.motion_dir, dev)
    ring.reset = lambda i: None
    lang, lk = move_lang.load(a.lang, dev)

    fighters = [
        ("v15b_16m", "logs/planner_sp_v15b_jerk28w2.pt", False),
        ("v6b_punch", "logs/planner_sp_22m_v6b_punch.pt", False),
        ("v7b_stepfeet", "logs/planner_sp_22m_v7b_stepfeet.pt", False),
        ("v8b_pocket", "logs/planner_sp_22m_v8b_pocket.pt", True),
        ("v9_nostep", "logs/planner_sp_22m_v9_nostep.pt", True),
    ]
    out = {}
    for name, path, pock in fighters:
        out[name] = analyze_fighter(ring, lang, lk, path, foe, seconds=9.0, seed=0, pocket=pock)

    # Exact 8-bout film audit matching show_22m_v9_vs_v15b.mp4 (N=8, seed=0)
    del ring
    torch.cuda.empty_cache()
    ring8 = Ring(8, a.ckpt, a.motion_dir, dev)
    ring8.reset = lambda i: None
    out["film8_v9_vs_v15b"] = analyze_fighter(ring8, lang, lk, "logs/planner_sp_22m_v9_nostep.pt", foe, seconds=9.0, seed=0, pocket=True)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
