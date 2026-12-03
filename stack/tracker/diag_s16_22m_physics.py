"""Session 16 Stage 0 Physics Diagnostic on sp_22m_v7b_stepfeet vs sp_v15b_jerk28w2.

Measures directly (zero RL):
  1. Footwork & dodging mechanics: flat_feet, stance_width, max_ankle_z quantiles,
     real lateral orbit angle change around opponent (deg/bout), foot relocation (m/bout),
     and lateral head slip displacement (cm), comparing v15b vs v7b at move_hold in {1, 2, 3}.
  2. Throwing range & punch reach breakdown on v7b (pct inside 70 cm, <25cm inside vs outside 70 cm).
  3. Move-book aiming cone span of skill_v10_22m_gmm1.pt on jab_head, cross_head, rear_hook.
"""
import argparse
import json
import math

import torch
import torch.nn.functional as F

import move_lang
from brain import Steady, feel
from diag_punch_aiming import get_target_body_ids, reset_pair, test_move_book_cone
from label_moves import MOVE_ID, PUNCH_IDS
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from ring import SIZE, Ring, _heading, _wrap
from skill_vocab import EXEC, load_skill_vocab


@torch.no_grad()
def eval_mechanics(ring, lang, lk, fighter_path, foe_path, move_hold=1, seconds=9.0, seed=0):
    dev, N = ring.dev, ring.N
    torch.manual_seed(seed)
    net, ck = load_planner(fighter_path, dev)
    sk, sck = load_skill_vocab(ck["skill"], dev)
    fnet, fck = load_planner(foe_path, dev)
    fsk, fsck = load_skill_vocab(fck["skill"], dev)
    m = ring.motion

    gr = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    gb = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    r_d = SIZE * (0.75 + 0.55 * torch.rand(N, device=dev))
    th = math.radians(30.0) * (2 * torch.rand(N, device=dev) - 1)
    xy_b = torch.stack((r_d * torch.cos(th), r_d * torch.sin(th)), -1)
    hd_b = th + math.pi + math.radians(20.0) * (2 * torch.rand(N, device=dev) - 1)
    reset_pair(ring, gr, gb, torch.zeros(N, 2, device=dev), torch.zeros(N, device=dev), xy_b, hd_b)

    zr = lang.write(move_lang.commands(m, gr, lk["G"]))
    zb = lang.write(move_lang.commands(m, gb, lk["G"]))
    red = PlannerDriver(net, ck, sk, sck, ring, "red", lang, zr, delay=1, tau=0.85, u_clip=1.8, sample=True, move_hold=move_hold)
    blue = PlannerDriver(fnet, fck, fsk, fsck, ring, "blue", lang, zb, delay=1, tau=0.85, u_clip=1.8, sample=True)
    steady = Steady(ring)

    bn_r = [x.split("/")[-1] for x in ring.scene["red"].body_names]
    head_r_idx = bn_r.index(next(b for b in bn_r if b in ("head_yaw_link", "head_link")))
    head_b_idx, _ = get_target_body_ids(ring, "blue")

    T = int(seconds * 50)
    prev_theta = None
    cum_abs_dtheta = torch.zeros(N, device=dev)
    net_dtheta = torch.zeros(N, device=dev)
    prev_feet = None
    foot_travel = torch.zeros(N, device=dev)
    max_lat_head = torch.zeros(N, device=dev)
    ankle_zs = []
    planted_sum = 0.0
    sw_sum = 0.0
    alive = torch.ones(N, dtype=torch.bool, device=dev)

    # Punch range tracking
    in_p = torch.zeros(N, dtype=torch.bool, device=dev)
    p_hand = torch.zeros(N, dtype=torch.long, device=dev)
    p_min_d = torch.full((N,), 9.9, device=dev)
    p_hx_at_min = torch.zeros(N, device=dev)
    p_fx_at_min = torch.zeros(N, device=dev)
    p_d_list, p_hx_list, p_fx_list = [], [], []
    ids = torch.arange(N, device=dev)

    for t in range(T):
        red.step()
        blue.step()
        ring.contacts = []
        ring.tick()
        steady.see(("red",))
        pw, Rw = ring.world("red")[:2]
        pb, Rb = ring.world("blue")[:2]
        wp, wv = ring.limbs_now("red")
        alive &= (pw[:, 2] >= 0.4 * SIZE)

        # Orbit angle of red around blue
        rel = pw[:, :2] - pb[:, :2]
        theta = torch.atan2(rel[:, 1], rel[:, 0])
        if prev_theta is not None:
            dth = _wrap(theta - prev_theta)
            cum_abs_dtheta += dth.abs() * alive.float()
            net_dtheta += dth * alive.float()
        prev_theta = theta

        # Foot relocation & ankle heights
        feet = wp[:, 2:]
        if prev_feet is not None:
            foot_travel += (feet[:, :, :2] - prev_feet[:, :, :2]).norm(dim=-1).mean(-1) * alive.float()
        prev_feet = feet.clone()
        max_az = feet[..., 2].amax(-1)
        ankle_zs.append(max_az.cpu())
        planted_sum += (feet[..., 2] < 0.11 * SIZE).all(-1).float().mean().item()
        sw_sum += (feet[:, 0, :2] - feet[:, 1, :2]).norm(dim=-1).mean().item()

        # Lateral head slip relative to pelvis yaw frame
        hr_rel = ring.scene["red"].data.body_link_pos_w[:, head_r_idx] - pw
        hy = _heading(Rw)
        lat_h = (-torch.sin(hy) * hr_rel[:, 0] + torch.cos(hy) * hr_rel[:, 1]).abs()
        max_lat_head = torch.maximum(max_lat_head, lat_h * alive.float())

        # Track fast punches vs real opponent head_yaw_link
        hb = ring.scene["blue"].data.body_link_pos_w[:, head_b_idx]
        spd = wv[:, :2].norm(dim=-1)
        max_spd, fast_h = spd.max(-1)
        start_p = (~in_p) & (max_spd > 2.2) & alive
        if start_p.any():
            in_p |= start_p
            p_hand = torch.where(start_p, fast_h, p_hand)
            p_min_d = torch.where(start_p, torch.full_like(p_min_d, 9.9), p_min_d)
        if in_p.any():
            fp = wp[ids, p_hand]
            d_h = (hb - fp).norm(dim=-1)
            better = in_p & (d_h < p_min_d)
            if better.any():
                c, sn = torch.cos(hy), torch.sin(hy)
                dx_h = hb[:, 0] - pw[:, 0]
                dy_h = hb[:, 1] - pw[:, 1]
                hx_loc = c * dx_h + sn * dy_h
                dx_f = fp[:, 0] - pw[:, 0]
                dy_f = fp[:, 1] - pw[:, 1]
                fx_loc = c * dx_f + sn * dy_f
                p_min_d = torch.where(better, d_h, p_min_d)
                p_hx_at_min = torch.where(better, hx_loc, p_hx_at_min)
                p_fx_at_min = torch.where(better, fx_loc, p_fx_at_min)
            end_p = in_p & ((max_spd < 1.3) | (t == T - 1))
            if end_p.any():
                p_d_list.append(p_min_d[end_p].cpu())
                p_hx_list.append(p_hx_at_min[end_p].cpu())
                p_fx_list.append(p_fx_at_min[end_p].cpu())
                in_p &= ~end_p

    ring.command.clear()
    st = steady.report()
    az = torch.cat(ankle_zs)
    pd = torch.cat(p_d_list) if p_d_list else torch.zeros(1)
    phx = torch.cat(p_hx_list) if p_hx_list else torch.zeros(1)
    pfx = torch.cat(p_fx_list) if p_fx_list else torch.zeros(1)
    in70 = phx <= 0.70
    return {
        "stand": round(alive.float().mean().item(), 3),
        "lean_deg": round(st.get("lean_deg", 0.0), 2),
        "jerk": round(st.get("joint_jerk_rad_s2", 0.0), 2),
        "flat_feet": round(planted_sum / T, 3),
        "stance_width_m": round(sw_sum / T, 3),
        "max_ankle_z_q50_q75_q90_q95_cm": [round(float(torch.quantile(az, q)) * 100, 1) for q in (0.50, 0.75, 0.90, 0.95)],
        "cum_orbit_deg_med": round(float(torch.rad2deg(cum_abs_dtheta).median()), 1),
        "net_orbit_deg_med": round(float(torch.rad2deg(net_dtheta.abs()).median()), 1),
        "pct_bouts_orbit_gt30deg": round(float((torch.rad2deg(net_dtheta.abs()) > 30.0).float().mean()), 3),
        "foot_travel_m_med": round(float(foot_travel.median()), 2),
        "max_lat_head_slip_cm_med": round(float(max_lat_head.median()) * 100, 1),
        "punches_n": int(len(pd)) if p_d_list else 0,
        "head_x_med_cm": round(float(phx.median()) * 100, 1),
        "fist_x_pk_med_cm": round(float(pfx.median()) * 100, 1),
        "pct_throws_le_70cm": round(float(in70.float().mean()), 3),
        "lt25cm_all": round(float((pd < 0.25).float().mean()), 3),
        "lt25cm_in70": round(float((pd[in70] < 0.25).float().mean()), 3) if in70.any() else 0.0,
        "lt25cm_out70": round(float((pd[~in70] < 0.25).float().mean()), 3) if (~in70).any() else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--motion_dir", required=True)
    ap.add_argument("--lang", required=True)
    a = ap.parse_args()
    dev = "cuda:0"
    ring = Ring(128, a.ckpt, a.motion_dir, dev)
    ring.reset = lambda i: None
    lang, lk = move_lang.load(a.lang, dev)

    foe = "logs/planner_sp_v15b_jerk28w2.pt"
    out = {
        "v15b_mh1": eval_mechanics(ring, lang, lk, "logs/planner_sp_v15b_jerk28w2.pt", foe, move_hold=1),
        "v7b_mh1": eval_mechanics(ring, lang, lk, "logs/planner_sp_22m_v7b_stepfeet.pt", foe, move_hold=1),
        "v7b_mh2": eval_mechanics(ring, lang, lk, "logs/planner_sp_22m_v7b_stepfeet.pt", foe, move_hold=2),
        "v7b_mh3": eval_mechanics(ring, lang, lk, "logs/planner_sp_22m_v7b_stepfeet.pt", foe, move_hold=3),
        "skill_v10_cone": test_move_book_cone(ring, lang, lk, "logs/skill_v10_22m_gmm1.pt", bouts=128),
    }
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
