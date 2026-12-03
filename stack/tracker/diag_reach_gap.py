"""Direct physical measurement of the 26 cm live-fight punch reach shortfall (Session 11).

Measures THREE concrete physical quantities on the training machine in ~2 min:
  1. Move-Book true arm reach curve fist_x(t) across ticks t=0..19 (0.00..0.40 s) for every head punch
     in skill_v4.pt -> shows exact peak tick, reach at t=9 (strike_hold=2 = 0.20 s) vs t=14 (0.30 s)
     vs t=19 (0.40 s), and maximum physical reach (p50 & p95 over u) from pelvis!
  2. Live-fight range-at-throw audit for sp_v7a_guard, sp_v10a_aim, and sp_v11b_realaim:
     At every thrown punch, measures pelvis-to-pelvis distance, opponent real head_yaw_link x,
     peak fist_x achieved, x_shortfall = head_x - fist_x, peak tick offset from onset, and
     % of punches thrown when opponent's head is actually INSIDE vs OUTSIDE physical reach!
  3. Zero-training strike_hold sweep (strike_hold = 2 vs 3 vs 4) on sp_v11b_realaim ->
     tests immediately whether cutting off punches at 0.20 s causes the 26 cm shortfall!

Run:
  PYTHONPATH=src:tools_s ROBOT=h2 SEE=1 VIEW=140 MUJOCO_GL=egl python tools_s/diag_reach_gap.py \
      --ckpt logs/h2_v1/ckpt_008000.pt --motion_dir data/box_h2 --lang logs/move_v1.pt
"""
import argparse
import json
import math
import re

import torch

import move_lang
from blinkmimic.rotations import mv3
from diag_punch_aiming import get_target_body_ids, reset_pair
from label_moves import H
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from ring import CLOSE_LO, SIZE, STRIKE_V, STRIKER, Ring, _heading, _yaw
from skill_vocab import load_skill_vocab


@torch.no_grad()
def measure_move_reach_curves(ring, lang, lk, skill_path, bouts=128):
    dev = ring.dev
    N = bouts
    m = ring.motion
    sk, sck = load_skill_vocab(skill_path, dev)
    active = sck["active_moves"]
    torch.manual_seed(7)
    g0 = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    out = {}
    for mv_name in ("jab_head", "cross_head", "lead_hook", "rear_hook", "rear_uppercut"):
        if mv_name not in active:
            continue
        mid = active.index(mv_name)
        hand_i = 0 if mv_name.startswith(("jab", "lead")) else 1
        xy_r = torch.zeros(N, 2, device=dev)
        xy_b = torch.stack((torch.full((N,), 4.0, device=dev), torch.zeros(N, device=dev)), -1)
        reset_pair(ring, g0, g0, xy_r, torch.zeros(N, device=dev), xy_b, torch.full((N,), math.pi, device=dev))
        z0 = lang.write(move_lang.commands(m, g0, lk["G"]))
        mc = torch.full((N,), mid, dtype=torch.long, device=dev)
        mp, lp = sk.p(z0, mc)
        u_eps = (torch.randn_like(mp) * 1.2).clamp(-1.8, 1.8)
        u_eps[:16] = 0.0
        plan = sk.chunk(z0, mc, mp + lp.exp() * u_eps)
        p_s, R_s = ring.world("red")[:2]
        Ht0 = _yaw(_heading(R_s)).transpose(-1, -2)
        fx_curve, fz_curve, pel_dx = [], [], []
        for t in range(H):
            ring.command["red"] = lang.read(plan[:, t])
            ring.tick()
            pr_t = ring.world("red")[0]
            wp_t = ring.limbs_now("red")[0][:, hand_i]
            loc_cur = mv3(Ht0, wp_t - pr_t)       # fist relative to CURRENT pelvis
            loc_start = mv3(Ht0, wp_t - p_s)      # fist relative to START pelvis (includes lunge/step!)
            fx_curve.append(loc_cur[:, 0])
            fz_curve.append(loc_cur[:, 2])
            pel_dx.append(loc_start[:, 0])
        ring.command.clear()
        fx = torch.stack(fx_curve, 1)    # [N, 20]
        pdx = torch.stack(pel_dx, 1)     # [N, 20]
        max_h2 = fx[:, :10].amax(1)      # strike_hold=2 (0.20 s)
        max_h3 = fx[:, :15].amax(1)      # strike_hold=3 (0.30 s)
        max_h4 = fx[:, :20].amax(1)      # strike_hold=4 (0.40 s)
        tot_h2 = pdx[:, :10].amax(1)
        tot_h4 = pdx[:, :20].amax(1)
        tp = fx.argmax(1).float()
        out[mv_name] = {
            "peak_tick_med": round(tp.median().item(), 1),
            "peak_tick_mean": round(tp.mean().item(), 1),
            "arm_x_h2_0.2s_med_p95": [round(max_h2.median().item(), 3), round(max_h2.quantile(0.95).item(), 3)],
            "arm_x_h3_0.3s_med_p95": [round(max_h3.median().item(), 3), round(max_h3.quantile(0.95).item(), 3)],
            "arm_x_h4_0.4s_med_p95": [round(max_h4.median().item(), 3), round(max_h4.quantile(0.95).item(), 3)],
            "total_reach_with_step_h2_vs_h4_med": [round(tot_h2.median().item(), 3), round(tot_h4.median().item(), 3)],
            "curve_arm_x_every2ticks": [round(fx[:, t].median().item(), 3) for t in range(0, H, 2)],
        }
    return out


@torch.no_grad()
def measure_live_reach(ring, lang, lk, planner_path, foe_path, strike_hold_override=None, bouts=128, seconds=9.0):
    dev = ring.dev
    N, T = bouts, int(seconds * 50)
    m = ring.motion
    head_idx, _ = get_target_body_ids(ring, "blue")
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone = torch.tensor([bool(re.search("head|d435|mid360|torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    head_zone = torch.tensor([bool(re.search("head|d435|mid360", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)

    torch.manual_seed(0)
    g_r = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    g_b = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    r = SIZE * (0.8 + 0.9 * torch.rand(N, device=dev))
    th = math.radians(30.0) * (2 * torch.rand(N, device=dev) - 1)
    xy_r = torch.zeros(N, 2, device=dev)
    xy_b = torch.stack((r * torch.cos(th), r * torch.sin(th)), -1)
    reset_pair(ring, g_r, g_b, xy_r, torch.zeros(N, device=dev), xy_b, th + math.pi)

    net, ck = load_planner(planner_path, dev)
    if strike_hold_override is not None:
        ck = dict(ck)
        ck["strike_hold"] = strike_hold_override
    sk, sck = load_skill_vocab(ck["skill"], dev)
    fnet, fck = load_planner(foe_path, dev)
    fsk, fsck = load_skill_vocab(fck["skill"], dev)

    zr = lang.write(move_lang.commands(m, g_r, lk["G"]))
    zb = lang.write(move_lang.commands(m, g_b, lk["G"]))
    red = PlannerDriver(net, ck, sk, sck, ring, "red", lang, zr, delay=1, tau=0.85, u_clip=1.8, sample=True)
    blue = PlannerDriver(fnet, fck, fsk, fsck, ring, "blue", lang, zb, delay=1, tau=0.85, u_clip=1.8, sample=True)

    wp_all, th_all, pel_d_all, ext_all, spd_all, hit_all, hhit_all = [], [], [], [], [], [], []
    for t in range(T):
        red.step()
        blue.step()
        ring.contacts = []
        ring.tick()
        pr, Rr = ring.world("red")[:2]
        pb = ring.world("blue")[0]
        wp, wv = ring.limbs_now("red")
        Ht = _yaw(_heading(Rr)).transpose(-1, -2)
        hp_loc = mv3(Ht[:, None], wp[:, :2] - pr[:, None])
        hv_loc = mv3(Ht[:, None], wv[:, :2])
        tgt_h = ring.scene["blue"].data.body_link_pos_w[:, head_idx]
        ht_loc = mv3(Ht, tgt_h - pr)
        pdist = (pb[:, :2] - pr[:, :2]).norm(dim=-1)
        hit_t = torch.zeros(N, device=dev)
        hhit_t = torch.zeros(N, device=dev)
        if ring.contacts:
            call = torch.cat(ring.contacts)
            c1 = call[(call[:, 5] == 1) & striker[call[:, 6].long()] & zone[call[:, 3].long()]]
            if len(c1):
                sc = ((c1[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * c1[:, 0]
                hit_t.index_add_(0, c1[:, 4].long(), sc)
                hhit_t.index_add_(0, c1[:, 4].long(), sc * head_zone[c1[:, 3].long()].float())
        wp_all.append(hp_loc)
        th_all.append(ht_loc)
        pel_d_all.append(pdist)
        ext_all.append(hp_loc[..., 0])
        spd_all.append(hv_loc[..., 0])
        hit_all.append(hit_t)
        hhit_all.append(hhit_t)
    ring.command.clear()

    wp_t = torch.stack(wp_all, 0)
    th_t = torch.stack(th_all, 0)
    pd_t = torch.stack(pel_d_all, 0)
    ext_t = torch.stack(ext_all, 0)
    spd_t = torch.stack(spd_all, 0)
    hit_t = torch.stack(hit_all, 0)
    hhit_t = torch.stack(hhit_all, 0)

    pdist_throw, headx_throw, headx_peak, fistx_peak, x_short, d3_h, lat_y, z_err, dt_peak, landed_p = ([] for _ in range(10))
    for n in range(N):
        for h in range(2):
            v = spd_t[:, n, h]
            cross = ((v[1:] > 1.8) & (v[:-1] <= 1.8)).nonzero(as_tuple=False).squeeze(-1) + 1
            last_t = -20
            for t0 in cross.tolist():
                if t0 - last_t < 15 or t0 + 18 >= T:
                    continue
                last_t = t0
                off = int(ext_t[t0:t0 + 18, n, h].argmax().item())
                tp = t0 + off
                fp = wp_t[tp, n, h]
                hp = th_t[tp, n]
                pdist_throw.append(pd_t[t0, n].item())
                headx_throw.append(th_t[t0, n, 0].item())
                headx_peak.append(hp[0].item())
                fistx_peak.append(fp[0].item())
                x_short.append((hp[0] - fp[0]).item())
                d3_h.append((fp - hp).norm().item())
                lat_y.append(abs((fp[1] - hp[1]).item()))
                z_err.append((fp[2] - hp[2]).item())
                dt_peak.append(off)
                landed_p.append(1.0 if hit_t[max(0, t0 - 2):min(T, t0 + 18), n].sum().item() > 0.05 else 0.0)

    def q(xs):
        t = torch.tensor(xs, dtype=torch.float32)
        return {"p25": round(t.quantile(0.25).item(), 3), "med": round(t.median().item(), 3), "p75": round(t.quantile(0.75).item(), 3), "mean": round(t.mean().item(), 3)}

    hx = torch.tensor(headx_peak)
    fx = torch.tensor(fistx_peak)
    d3 = torch.tensor(d3_h)
    # Physical arm reach reference: 0.65 m (p95 cross/jab reach + 0.08 m head radius ~ 0.73 m max reachable head_x)
    in_reach_70 = (hx <= 0.70).float().mean().item()
    in_reach_60 = (hx <= 0.60).float().mean().item()
    in_reach_hit = (d3[hx <= 0.70] < 0.25).float().mean().item() if (hx <= 0.70).any() else 0.0
    out_reach_hit = (d3[hx > 0.70] < 0.25).float().mean().item() if (hx > 0.70).any() else 0.0

    return {
        "strike_hold": ck.get("strike_hold", 1),
        "punches": len(d3_h),
        "p_per_bout": round(len(d3_h) / N, 2),
        "connect_pct": round(sum(landed_p) / max(1, len(landed_p)), 3),
        "within_25cm_head": round((d3 < 0.25).float().mean().item(), 3),
        "landed_Ns_total": round(hit_t.sum(0).mean().item(), 2),
        "head_landed_Ns": round(hhit_t.sum(0).mean().item(), 2),
        "pelvis_dist_at_throw_m": q(pdist_throw),
        "head_x_at_throw_m": q(headx_throw),
        "head_x_at_peak_m": q(headx_peak),
        "fist_x_at_peak_m": q(fistx_peak),
        "x_shortfall_m": q(x_short),
        "dt_peak_ticks": q(dt_peak),
        "pct_throws_headx_le_0.70m": round(in_reach_70, 3),
        "pct_throws_headx_le_0.60m": round(in_reach_60, 3),
        "within_25cm_when_headx_le_0.70m": round(in_reach_hit, 3),
        "within_25cm_when_headx_gt_0.70m": round(out_reach_hit, 3),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--motion_dir", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--fighters", default="", help="optional comma-separated name=ckpt_path list")
    a = ap.parse_args()

    dev = "cuda:0"
    ring = Ring(128, a.ckpt, a.motion_dir, dev)
    lang, lk = move_lang.load(a.lang, dev)
    ring.reset = lambda i: None

    foe = "logs/planner_sp_v7a_guard.pt"
    rep = {
        "SIZE_m": SIZE,
        "close_range_band_m": [round(0.72 * SIZE, 3), round(0.85 * SIZE, 3)],
        "pocket_band_m": [round(0.54 * SIZE, 3), round(0.62 * SIZE, 3)],
        "tangle_band_m": round(0.48 * SIZE, 3),
    }
    if a.fighters:
        for item in [x.strip() for x in a.fighters.split(",") if x.strip()]:
            nm, path = item.split("=", 1)
            rep[f"live_{nm}"] = measure_live_reach(ring, lang, lk, path, foe)
    else:
        rep["move_book_reach_curves_skill_v4"] = measure_move_reach_curves(ring, lang, lk, "logs/skill_v4.pt")
        rep["live_sp_v7a_guard_h2"] = measure_live_reach(ring, lang, lk, "logs/planner_sp_v7a_guard.pt", foe)
        rep["live_sp_v10a_aim_h2"] = measure_live_reach(ring, lang, lk, "logs/planner_sp_v10a_aim.pt", foe)
        rep["live_sp_v11b_realaim_h2"] = measure_live_reach(ring, lang, lk, "logs/planner_sp_v11b_realaim.pt", foe, strike_hold_override=2)
        rep["live_sp_v11b_realaim_h3"] = measure_live_reach(ring, lang, lk, "logs/planner_sp_v11b_realaim.pt", foe, strike_hold_override=3)
        rep["live_sp_v11b_realaim_h4"] = measure_live_reach(ring, lang, lk, "logs/planner_sp_v11b_realaim.pt", foe, strike_hold_override=4)
    print(json.dumps(rep, indent=2), flush=True)
