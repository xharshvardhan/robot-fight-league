"""Session 38 Stage 0 Forensics (~2.5 min on the training machine):
  0A-1. Jab-hold exchange anatomy (sp_v31a_s0 vs sp_v36a_mh3 vs sp_v37a_jabhold3 on v15b_h2v1 & brawler):
        range at jab onset, fist peak reach, hits landed in 0-200ms vs 200-300ms, damage taken rate
        during jab (0-300ms) vs post-jab (300-500ms) vs non-jab, and rear guard height during jab.
  0A-2. sp_v37b_evade_path passivity check: dist_med, pct_far (>1.0m), punches/bout, evade_path reward
        by move, and planner_pre_v2 vs sp_v15b initial move probabilities (checking logit collapse).
  0A-3. Curated punch pool counts in data/box_h2 under strict wave-free (z<=54/55 cm) & low-body (<=39 cm) filters.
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
from label_moves import H, MOVE_ID, PUNCH_IDS, label_motion_lib
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from ring import CLOSE_LO, SIZE, STRIKE_V, STRIKER, Ring, _heading, _yaw
from skill_vocab import load_skill_vocab


def setup_mix(ring, N, dev):
    m = ring.motion
    ids = torch.arange(N, device=dev)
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
    return g


@torch.no_grad()
def analyze_fighter(ring, lang, lk, name, ppath, foe_kind, foe_obj, foe_name, head_r_idx):
    N, dev = ring.N, ring.dev
    m = ring.motion
    pnet, pck = load_planner(ppath, dev)
    sk, sck = load_skill_vocab(pck["skill"], dev)
    am = list(sck["active_moves"])
    jab_id = am.index("jab_head")
    is_left_m = torch.tensor([nm.startswith(("jab", "lead")) and MOVE_ID.get(nm, -1) in PUNCH_IDS for nm in am], device=dev)
    is_right_m = torch.tensor([not nm.startswith(("jab", "lead")) and MOVE_ID.get(nm, -1) in PUNCH_IDS for nm in am], device=dev)

    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone = torch.tensor([bool(re.search("head|d435|mid360|torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    left_p = torch.tensor(["left" in x for x in parts], device=dev)

    g = setup_mix(ring, N, dev)
    z_red = lang.write(move_lang.commands(m, g["red"], lk["G"]))
    red = PlannerDriver(pnet, pck, sk, sck, ring, "red", lang, z_red, delay=1, tau=0.85, u_clip=1.8, sample=True)
    if foe_kind == "planner":
        fnet, fck, fsk, fsck = foe_obj
        z_blue = lang.write(move_lang.commands(m, g["blue"], lk["G"]))
        blue = PlannerDriver(fnet, fck, fsk, fsck, ring, "blue", lang, z_blue, delay=1, tau=0.85, u_clip=1.8, sample=True)
    else:
        fnet = foe_obj
        z_blue = lang.write(move_lang.commands(m, g["blue"], lk["G"]))
        blue = Driver(fnet, ring, "blue", lang, z_blue,
                      hint_of(m, ring.graph["track"], g["blue"], fnet.k) if isinstance(fnet, Pilot) else None,
                      delay=5, sample=False)

    T = 450
    M_h = torch.zeros(N, T, dtype=torch.long, device=dev)
    D_h = torch.zeros(N, T, device=dev)
    LX_h = torch.zeros(N, T, device=dev)
    RZ_h = torch.zeros(N, T, device=dev)
    LZ_h = torch.zeros(N, T, device=dev)
    HIT_R = torch.zeros(N, T, device=dev)
    HIT_L = torch.zeros(N, T, device=dev)
    TOK_R = torch.zeros(N, T, device=dev)
    drawn = None
    for t in range(T):
        red.step()
        if foe_kind == "planner":
            blue.step()
        else:
            if t % 100 == 0:
                k = torch.randint(5, (N,), device=dev)
                drawn = torch.stack(((k == 1) | (k == 2), k >= 3, k < 0, k < 0), -1).float()
            blue.cmd = drawn
            blue.step()
        ring.contacts = []
        ring.tick()
        pw, Rw = ring.world("red")[:2]
        pb = ring.world("blue")[0]
        wp = ring.limbs_now("red")[0]
        dist = (pb[:, :2] - pw[:, :2]).norm(dim=-1)
        Ht = _yaw(_heading(Rw)).transpose(-1, -2)
        wr_loc = mv3(Ht[:, None], wp[:, :2] - pw[:, None])
        M_h[:, t] = red.m_prev
        D_h[:, t] = dist
        LX_h[:, t] = wr_loc[:, 0, 0]
        LZ_h[:, t] = wr_loc[:, 0, 2]
        RZ_h[:, t] = wr_loc[:, 1, 2]
        if ring.contacts:
            c = torch.cat(ring.contacts)
            c = c[striker[c[:, 6].long()] & zone[c[:, 3].long()]]
            if len(c):
                sc = ((c[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * c[:, 0]
                hr = c[:, 5] == 1
                if hr.any():
                    HIT_R[:, t].index_add_(0, c[hr, 4].long(), sc[hr])
                    hl = hr & left_p[c[:, 6].long()]
                    if hl.any():
                        HIT_L[:, t].index_add_(0, c[hl, 4].long(), sc[hl])
                hb = c[:, 5] == 0
                if hb.any():
                    TOK_R[:, t].index_add_(0, c[hb, 4].long(), sc[hb])
    ring.command.clear()

    is_jab = M_h == jab_id
    jab_starts = is_jab & torch.cat((torch.ones(N, 1, dtype=torch.bool, device=dev), ~is_jab[:, :-1]), 1)
    jab_r0, jab_lxpk, jab_rz_min, jab_durs = [], [], [], []
    hit_0_10, hit_10_15, tok_dur, tok_post = 0.0, 0.0, 0.0, 0.0
    ticks_dur, ticks_post = 0, 0
    for bi in range(N):
        for ts in jab_starts[bi].nonzero(as_tuple=False).squeeze(-1).tolist():
            if ts + 25 >= T:
                continue
            te = ts
            while te < T and M_h[bi, te].item() == jab_id:
                te += 1
            dur = te - ts
            jab_durs.append(dur * 20.0)
            jab_r0.append(float(D_h[bi, ts].item() * 100))
            jab_lxpk.append(float(LX_h[bi, ts:min(ts + 16, T)].max().item() * 100))
            jab_rz_min.append(float(RZ_h[bi, ts:te].min().item() * 100))
            hit_0_10 += float(HIT_L[bi, ts:min(ts + 10, te)].sum().item())
            if te > ts + 10:
                hit_10_15 += float(HIT_L[bi, ts + 10:min(ts + 15, te)].sum().item())
            tok_dur += float(TOK_R[bi, ts:te].sum().item())
            ticks_dur += dur
            pe = min(T, te + 10)
            tok_post += float(TOK_R[bi, te:pe].sum().item())
            ticks_post += (pe - te)

    # Damage taken per second by state category
    lm_mask = is_left_m[M_h]
    rm_mask = is_right_m[M_h]
    np_mask = ~(lm_mask | rm_mask)
    def rate(val_t, mask):
        sec = float(mask.float().sum().item()) * 0.02
        return round(float((val_t * mask.float()).sum().item()) / max(1e-3, sec), 3)

    return {
        "fighter": name, "foe": foe_name, "jab_hold": pck.get("jab_hold", pck.get("strike_hold", 1)),
        "landed": round(float(HIT_R.sum(1).mean()), 2), "taken": round(float(TOK_R.sum(1).mean()), 2),
        "net": round(float((HIT_R - TOK_R).sum(1).mean()), 2),
        "left_share": round(float(HIT_L.sum() / HIT_R.sum().clamp(min=1e-4)), 3),
        "dist_med_cm": round(float(D_h.median().item() * 100), 1),
        "pct_far_gt1m": round(float((D_h > 1.0).float().mean().item()), 3),
        "pct_close_lt75": round(float((D_h < 0.75).float().mean().item()), 3),
        "jab_eps": len(jab_durs),
        "jab_dur_ms": round(float(np.median(jab_durs)), 0) if jab_durs else 0.0,
        "jab_onset_dist_cm": round(float(np.median(jab_r0)), 1) if jab_r0 else 0.0,
        "jab_fist_x_cm": round(float(np.median(jab_lxpk)), 1) if jab_lxpk else 0.0,
        "jab_rear_guard_z_min_cm": round(float(np.median(jab_rz_min)), 1) if jab_rz_min else 0.0,
        "non_jab_rear_guard_z_med_cm": round(float(RZ_h[np_mask].median().item() * 100), 1),
        "jab_hit_L_0_200ms_Ns": round(hit_0_10 / max(1, N), 3),
        "jab_hit_L_200_300ms_Ns": round(hit_10_15 / max(1, N), 3),
        "taken_Ns_per_s_during_jab": round(tok_dur / max(1e-3, ticks_dur * 0.02), 3),
        "taken_Ns_per_s_post_jab_200ms": round(tok_post / max(1e-3, ticks_post * 0.02), 3),
        "taken_Ns_per_s_left_strike": rate(TOK_R, lm_mask),
        "taken_Ns_per_s_right_strike": rate(TOK_R, rm_mask),
        "taken_Ns_per_s_non_strike": rate(TOK_R, np_mask),
        "landed_Ns_per_s_left_strike": rate(HIT_R, lm_mask),
        "landed_Ns_per_s_right_strike": rate(HIT_R, rm_mask),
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
    head_r_idx = bn.index(next(b for b in bn if b in ("head_yaw_link", "head_link")))

    v15_net, v15_ck = load_planner("logs/planner_sp_v15b_jerk28w2.pt", dev)
    v15_sk, v15_sck = load_skill_vocab(v15_ck["skill"], dev)
    braw_net, _ = load_brain("logs/view1/pilot_0150.pt", dev)
    braw_net.eval()

    fighters = [
        ("sp_v31a_s0", "logs/planner_sp_v31a_h2v2d_v15b.pt"),
        ("sp_v36a_mh3", "logs/planner_sp_v36a_mh3.pt"),
        ("sp_v37a_jabhold3", "logs/planner_sp_v37a_jabhold3.pt"),
        ("sp_v37b_evade_path", "logs/planner_sp_v37b_evade_path.pt"),
    ]
    for fnm, fpath in fighters:
        r_v15 = analyze_fighter(ring, lang, lk, fnm, fpath, "planner", (v15_net, v15_ck, v15_sk, v15_sck), "v15b_h2v1", head_r_idx)
        print("PART0A1_V15:", json.dumps(r_v15), flush=True)
        r_br = analyze_fighter(ring, lang, lk, fnm, fpath, "pilot", braw_net, "brawler", head_r_idx)
        print("PART0A1_BRAW:", json.dumps(r_br), flush=True)

    # PART 0A-2: Compare planner_pre_v2 vs sp_v15b initial move distribution over live fighting states
    with torch.no_grad():
        pre_net, pre_ck = load_planner("logs/planner_pre_v2.pt", dev)
        am = list(v15_sck["active_moves"])
        g = setup_mix(ring, N, dev)
        z_r = lang.write(move_lang.commands(ring.motion, g["red"], lk["G"]))
        sf, of = feel(ring, "red")
        mp = torch.full((N,), am.index("bounce_guard"), dtype=torch.long, device=dev)
        for tag, net in (("planner_pre_v2", pre_net), ("sp_v15b", v15_net)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = net.encode(sf[:, None], of[:, None], z_r[:, None], mp[:, None])
                lm = net.head_m(x[:, -1]).float()
            pr = F.softmax(lm, dim=-1).mean(0).cpu().tolist()
            print(f"PART0A2_INIT_DIST_{tag}:", json.dumps({am[i]: round(pr[i], 4) for i in range(len(am))}), flush=True)

        # PART 0A-3: Check exact curated punch counts under strict brow-free & low-body filters in data/box_h2
        m = ring.motion
        allf = torch.arange(m.root_p.shape[0], device=dev)
        raw_labels = label_motion_lib(m, ring.limbs, h=H, extended=False)
        left = m.clip_end[m.clip_id] - allf
        cstart = m.clip_start[m.clip_id]
        held = m.clip_id % 10 == 0
        valid = (left > H + 1) & (raw_labels >= 0)
        prev5 = torch.maximum(allf - 5, cstart)
        is_onset = (raw_labels >= 0) & (raw_labels != raw_labels[prev5])
        ar_p = torch.arange(H + 1, device=dev)
        curation = {}
        for nm in ("jab_head", "jab_body", "cross_head", "cross_body", "lead_hook", "rear_hook", "lead_uppercut", "rear_uppercut"):
            rid = MOVE_ID[nm]
            pool = allf[valid & ~held & (raw_labels == rid) & is_onset]
            win_c = pool[:, None] + ar_p[None, :]
            rp_c, rR_c = m.root_p[win_c], m.root_R[win_c]
            lp_c = m.body_p[win_c][:, :, ring.limbs]
            Ht_c = _yaw(_heading(rR_c[:, 0])).transpose(-1, -2)
            hp_c = mv3(Ht_c[:, None, None], lp_c[:, :, :2] - rp_c[:, :, None])
            hv_c = (hp_c[:, 1:] - hp_c[:, :-1]) * 50.0
            hz_c = rp_c[:, :, 2] + 0.635
            wr_h = lp_c[:, :, :2, 2] - hz_c[:, :, None]
            hi = 0 if nm.startswith(("jab", "lead")) else 1
            gi = 1 - hi
            spd_c = hv_c[:, :, hi].norm(dim=-1).amax(1)
            ext_c = hp_c[:, :, hi, 0].amax(1) - hp_c[:, 0, hi, 0]
            tp_c = hp_c[:, :, hi, 0].argmax(1)
            ret_c = (hp_c[:, :, hi, 0].amax(1) - hp_c[:, -1, hi, 0]) >= 0.35 * ext_c.clamp(min=0.10)
            nw_strict = (wr_h[:, :, hi].amax(1) <= -0.09) & (wr_h[:, :, gi].amax(1) <= -0.10)
            if nm.endswith("_body"):
                nw_strict = nw_strict & (hp_c[:, :, hi, 2].amax(1) <= 0.39)
            curation[nm] = {
                "total_onsets": int(len(pool)),
                "nw_strict": int(nw_strict.sum()),
                "nw_strict_ret35": int((nw_strict & ret_c).sum()),
                "nw_strict_fast_peak14": int((nw_strict & (tp_c <= 14)).sum()),
                "med_z_hi_cm": round(float(hp_c[nw_strict, :, hi, 2].amax(1).median().item() * 100), 1) if nw_strict.any() else 0.0,
                "med_tp_ms": round(float(tp_c[nw_strict].float().median().item() * 20), 0) if nw_strict.any() else 0.0,
                "med_spd": round(float(spd_c[nw_strict].median().item()), 2) if nw_strict.any() else 0.0,
            }
        print("PART0A3_CURATION:", json.dumps(curation), flush=True)
    print("READY_S38_STAGE0A", flush=True)


if __name__ == "__main__":
    main()
