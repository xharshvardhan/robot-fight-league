"""Session 31 Stage 0: Root-Cause Diagnosis of Aiming Drop (24.1% on h2_v2c -> 14.2% on h2_v2e).

Separates four hypotheses across existing trackers (h2_v1, h2_v2c, h2_v2d_ar18, h2_v2e_ar26):
  1. Impact-moment wrist accuracy & phase lag on raw data/box_h2 punch clips (peak extension vs clip avg).
  2. Foe-tracker confound in diag_punch_aiming.py (fixed frozen h2_v1 foe vs matched-tracker foe).
  3. Live-fight geometric decomposition at punch peak: fist_reach_x, opp_range, bearing_deg, fist_y, head_y,
     speed at peak, and whole-bout mean spacing / bearing / jerk / flat_feet (same frozen v15b planner).
  4. Causal target-shift peak fist position & within-move gain under identical fixed target.
"""
import argparse
import json
import math
import re

import torch

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Steady
from diag_punch_aiming import get_target_body_ids, reset_pair
from label_moves import H, MOVE_ID_22, label_motion_lib
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from ring import CLOSE_LO, SIZE, STRIKE_V, STRIKER, Ring, _heading, _wrap, _yaw
from skill_vocab import load_skill_vocab


@torch.no_grad()
def raw_punch_impact_probe(ring, seed=0):
    dev, N = ring.dev, ring.N
    m = ring.motion
    ids = torch.arange(N, device=dev)
    allf = torch.arange(m.root_p.shape[0], device=dev)
    raw22 = label_motion_lib(m, ring.limbs, h=H, extended=True)
    left = m.clip_end[m.clip_id] - allf
    valid = (left > 110) & (raw22 >= 0) & (m.root_p[:, 2] > 0.65 * SIZE)

    out = {}
    for mv in ("jab_head", "cross_head", "rear_hook", "rear_uppercut"):
        torch.manual_seed(seed + 100 + MOVE_ID_22[mv])
        hi = 0 if mv.startswith(("jab", "lead")) else 1
        pool = allf[valid & (raw22 == MOVE_ID_22[mv])]
        f0 = pool[torch.randint(len(pool), (N,), device=dev)]
        xy_r = torch.zeros(N, 2, device=dev)
        xy_b = torch.tensor([3.5, 0.0], device=dev).expand(N, 2)
        ring.command.clear()
        for s, f, xy, hd in (("red", f0, xy_r, torch.zeros(N, device=dev)), ("blue", f0, xy_b, torch.full((N,), math.pi, device=dev))):
            ring._anchor(s, ids, f, xy, hd)
            p, R, v, w, q, qd = m.ref_state(f)
            e = ring.scene[s]
            e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
            e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
            e.write_joint_position_to_sim(q)
            e.write_joint_velocity_to_sim(qd)
            e.set_joint_position_target(q)
            ring.a_prev[s][:] = 0.0
        ring.seen.clear()
        ring.sim.forward()
        ring.fresh[:] = True

        Y_r, o_r = ring.Y["red"].clone(), ring.o["red"].clone()
        sim_loc, ref_loc, sim_v, ref_v, hd_err, root_xy_err = [], [], [], [], [], []
        prev_ref_w = None
        for t in range(30):
            ft = torch.minimum(f0 + t, m.clip_end[m.clip_id[f0]] - 1)
            ring.contacts = []
            ring.tick()
            pw, Rw = ring.world("red")[:2]
            wp, wv = ring.limbs_now("red")
            ref_p = mv3(Y_r, m.root_p[ft]) + o_r
            ref_R = Y_r @ m.root_R[ft]
            ref_w = mv3(Y_r, m.body_p[ft][:, ring.limbs[hi]]) + o_r
            Ht_s = _yaw(_heading(Rw)).transpose(-1, -2)
            Ht_r = _yaw(_heading(ref_R)).transpose(-1, -2)
            sim_loc.append(mv3(Ht_s, wp[:, hi] - pw))
            ref_loc.append(mv3(Ht_r, ref_w - ref_p))
            sim_v.append(wv[:, hi].norm(dim=-1))
            if prev_ref_w is not None:
                ref_v.append(((ref_w - prev_ref_w) * 50.0).norm(dim=-1))
            else:
                ref_v.append(torch.zeros(N, device=dev))
            prev_ref_w = ref_w
            hd_err.append(_wrap(_heading(Rw) - _heading(ref_R)).abs() * (180.0 / math.pi))
            root_xy_err.append((pw[:, :2] - ref_p[:, :2]).norm(dim=-1))

        sim_t = torch.stack(sim_loc, 1)    # [N, 30, 3]
        ref_t = torch.stack(ref_loc, 1)    # [N, 30, 3]
        sv_t = torch.stack(sim_v, 1)       # [N, 30]
        rv_t = torch.stack(ref_v, 1)       # [N, 30]
        hd_t = torch.stack(hd_err, 1)      # [N, 30]
        rx_t = torch.stack(root_xy_err, 1) # [N, 30]

        tr_pk = ref_t[..., 0].argmax(1)    # [N] ref peak extension tick
        ts_pk = sim_t[..., 0].argmax(1)    # [N] sim peak extension tick
        ar = torch.arange(N, device=dev)

        sim_at_rpk = sim_t[ar, tr_pk]
        ref_at_rpk = ref_t[ar, tr_pk]
        sim_at_spk = sim_t[ar, ts_pk]

        err_clip = (sim_t - ref_t).norm(dim=-1).mean().item() * 100
        err_at_rpk = (sim_at_rpk - ref_at_rpk).norm(dim=-1).mean().item() * 100
        err_spatial_pk = (sim_at_spk - ref_at_rpk).norm(dim=-1).mean().item() * 100
        lag_ms = (ts_pk - tr_pk).float().mean().item() * 20.0
        x_short_pk = (ref_at_rpk[:, 0] - sim_at_spk[:, 0]).mean().item() * 100
        y_abs_pk = (sim_at_spk[:, 1] - ref_at_rpk[:, 1]).abs().mean().item() * 100
        z_err_pk = (sim_at_spk[:, 2] - ref_at_rpk[:, 2]).mean().item() * 100
        sv_at_rpk = sv_t[ar, tr_pk].median().item()
        rv_at_rpk = rv_t[ar, tr_pk].median().item()
        hd_at_rpk = hd_t[ar, tr_pk].mean().item()
        rxy_at_rpk = rx_t[ar, tr_pk].mean().item() * 100

        out[mv] = {
            "clip_mae_cm": round(err_clip, 2),
            "err_at_ref_peak_cm": round(err_at_rpk, 2),
            "err_spatial_peak_cm": round(err_spatial_pk, 2),
            "peak_lag_ms": round(lag_ms, 1),
            "x_short_peak_cm": round(x_short_pk, 2),
            "y_abs_peak_cm": round(y_abs_pk, 2),
            "z_err_peak_cm": round(z_err_pk, 2),
            "sim_v_peak_m_s": round(sv_t.amax(1).median().item(), 2),
            "sim_v_at_ref_pk": round(sv_at_rpk, 2),
            "ref_v_at_ref_pk": round(rv_at_rpk, 2),
            "heading_err_deg_pk": round(hd_at_rpk, 2),
            "root_xy_err_cm_pk": round(rxy_at_rpk, 2),
        }
    return out


@torch.no_grad()
def live_aim_decomp(ring, lang, lk, planner_path, foe_path, bouts=128, seconds=9.0):
    dev = ring.dev
    N, T = bouts, int(seconds * 50)
    m = ring.motion
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone = torch.tensor([bool(re.search("head|d435|mid360|torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)

    torch.manual_seed(0)
    g_r = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    g_b = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    r = SIZE * (0.8 + 0.9 * torch.rand(N, device=dev))
    th = math.radians(30.0) * (2 * torch.rand(N, device=dev) - 1)
    xy_r = torch.zeros(N, 2, device=dev)
    xy_b = torch.stack((r * torch.cos(th), r * torch.sin(th)), -1)
    reset_pair(ring, g_r, g_b, xy_r, torch.zeros(N, device=dev), xy_b, th + math.pi)

    net_r, ck_r = load_planner(planner_path, dev)
    sk_r, sck_r = load_skill_vocab(ck_r["skill"], dev)
    red = PlannerDriver(net_r, ck_r, sk_r, sck_r, ring, "red", lang, lang.write(move_lang.commands(m, g_r, lk["G"])), delay=1, tau=0.85, u_clip=1.8, sample=True)

    net_b, ck_b = load_planner(foe_path, dev)
    sk_b, sck_b = load_skill_vocab(ck_b["skill"], dev)
    blue = PlannerDriver(net_b, ck_b, sk_b, sck_b, ring, "blue", lang, lang.write(move_lang.commands(m, g_b, lk["G"])), delay=1, tau=0.85, u_clip=1.8, sample=True)

    head_idx, _ = get_target_body_ids(ring, "blue")
    steady = Steady(ring)

    wp_all, tgt_h_all, ext_all, spd_all, vnorm_all, hit_all = [], [], [], [], [], []
    bout_rng, bout_bear = [], []
    for _ in range(T):
        red.step()
        blue.step()
        ring.contacts = []
        ring.tick()
        steady.see(("red",))
        pr, Rr = ring.world("red")[:2]
        pb = ring.world("blue")[0]
        wp, wv = ring.limbs_now("red")
        hd_r = _heading(Rr)
        Ht = _yaw(hd_r).transpose(-1, -2)
        hp_loc = mv3(Ht[:, None], wp[:, :2] - pr[:, None])
        hv_loc = mv3(Ht[:, None], wv[:, :2])
        tgt_h = ring.scene["blue"].data.body_link_pos_w[:, head_idx]
        ht_loc = mv3(Ht, tgt_h - pr)

        dxy = pb[:, :2] - pr[:, :2]
        bout_rng.append(dxy.norm(dim=-1))
        bout_bear.append(_wrap(torch.atan2(dxy[:, 1], dxy[:, 0]) - hd_r).abs() * (180.0 / math.pi))

        hit_tick = torch.zeros(N, device=dev)
        if ring.contacts:
            call = torch.cat(ring.contacts)
            call = call[(call[:, 5] == 1) & striker[call[:, 6].long()] & zone[call[:, 3].long()]]
            if len(call):
                sc = ((call[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * call[:, 0]
                hit_tick.index_add_(0, call[:, 4].long(), sc)
        wp_all.append(hp_loc)
        tgt_h_all.append(ht_loc)
        ext_all.append(hp_loc[..., 0])
        spd_all.append(hv_loc[..., 0])
        vnorm_all.append(wv[:, :2].norm(dim=-1))
        hit_all.append(hit_tick)
    ring.command.clear()

    wp_t = torch.stack(wp_all, 0)
    th_t = torch.stack(tgt_h_all, 0)
    ext_t = torch.stack(ext_all, 0)
    spd_t = torch.stack(spd_all, 0)
    vn_t = torch.stack(vnorm_all, 0)
    hit_t = torch.stack(hit_all, 0)

    d3_h, dy_h, dz_h, dx_sh, rng_h, reach_x, bear_h, hy_abs, fy_abs, vpk_h, landed = [], [], [], [], [], [], [], [], [], [], []
    for n in range(N):
        for h in range(2):
            v = spd_t[:, n, h]
            cross = ((v[1:] > 1.8) & (v[:-1] <= 1.8)).nonzero(as_tuple=False).squeeze(-1) + 1
            last_t = -20
            for t0 in cross.tolist():
                if t0 - last_t < 15 or t0 + 15 >= T:
                    continue
                last_t = t0
                tp = t0 + int(ext_t[t0:t0 + 15, n, h].argmax().item())
                fp = wp_t[tp, n, h]
                hp = th_t[tp, n]
                d3_h.append((fp - hp).norm().item())
                dy_h.append(abs((fp[1] - hp[1]).item()))
                dz_h.append((fp[2] - hp[2]).item())
                dx_sh.append((hp[0] - fp[0]).item())
                rng_h.append(hp[0].item())
                reach_x.append(fp[0].item())
                hy_abs.append(abs(hp[1].item()))
                fy_abs.append(abs(fp[1].item()))
                bear_h.append(abs(math.degrees(math.atan2(hp[1].item(), max(0.05, hp[0].item())))))
                vpk_h.append(vn_t[t0:t0 + 15, n, h].amax().item())
                landed.append(1.0 if hit_t[max(0, t0 - 2):min(T, t0 + 18), n].sum().item() > 0.05 else 0.0)

    def med(xs):
        return round(torch.tensor(xs).median().item(), 3) if xs else 0.0

    rep = steady.report()
    return {
        "punches_per_bout": round(len(d3_h) / N, 2),
        "within_25cm_pct": round(sum(1 for x in d3_h if x < 0.25) / max(1, len(d3_h)), 3),
        "connect_pct": round(sum(landed) / max(1, len(landed)), 3),
        "dist_med_cm": round(med(d3_h) * 100, 1),
        "dist_p25_cm": round(torch.tensor(d3_h).quantile(0.25).item() * 100, 1) if d3_h else 0.0,
        "lat_y_err_med_cm": round(med(dy_h) * 100, 1),
        "x_short_med_cm": round(med(dx_sh) * 100, 1),
        "z_err_med_cm": round(med(dz_h) * 100, 1),
        "opp_range_at_punch_med_cm": round(med(rng_h) * 100, 1),
        "fist_reach_x_med_cm": round(med(reach_x) * 100, 1),
        "head_abs_y_at_punch_med_cm": round(med(hy_abs) * 100, 1),
        "fist_abs_y_at_punch_med_cm": round(med(fy_abs) * 100, 1),
        "head_bearing_deg_at_punch_med": round(med(bear_h), 1),
        "punch_peak_speed_med_m_s": round(med(vpk_h), 2),
        "bout_range_med_cm": round(torch.stack(bout_rng).median().item() * 100, 1),
        "bout_bearing_med_deg": round(torch.stack(bout_bear).median().item(), 1),
        "flat_feet": rep["both_feet_planted"],
        "jerk": rep["joint_jerk_rad_s2"],
        "lean_deg": rep["lean_deg"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--planner", default="logs/planner_sp_v15b_jerk28w2.pt")
    ap.add_argument("--foe_v7a", default="logs/planner_sp_v7a_guard.pt")
    ap.add_argument("--foe_v15b", default="logs/planner_sp_v15b_jerk28w2.pt")
    ap.add_argument("--trackers", required=True, help="comma-separated name=ckpt_path")
    ap.add_argument("--frozen_foe_ckpt", default="logs/h2_v1/ckpt_008000.pt")
    a = ap.parse_args()

    dev = "cuda:0"
    lang, lk = move_lang.load(a.lang, dev)
    report = {}
    for item in [x.strip() for x in a.trackers.split(",") if x.strip()]:
        nm, ckpt = item.split("=", 1)
        print(f"=== Diagnosing {nm} ({ckpt}) ===", flush=True)
        # 1. Matched-tracker ring (raw punch impact + matched-foe live aim)
        ring_m = Ring(128, ckpt, a.motion_dir, dev)
        ring_m.reset = lambda i: None
        raw_imp = raw_punch_impact_probe(ring_m, seed=0)
        live_v7a_matched = live_aim_decomp(ring_m, lang, lk, a.planner, a.foe_v7a)
        del ring_m
        torch.cuda.empty_cache()

        # 2. Fair fixed-h2_v1-foe ring (eliminates foe-tracker confound!)
        ring_f = Ring(128, ckpt, a.motion_dir, dev, ckpt_blue=a.frozen_foe_ckpt)
        ring_f.reset = lambda i: None
        live_v7a_h2v1 = live_aim_decomp(ring_f, lang, lk, a.planner, a.foe_v7a)
        live_v15b_h2v1 = live_aim_decomp(ring_f, lang, lk, a.planner, a.foe_v15b)
        del ring_f
        torch.cuda.empty_cache()

        report[nm] = {
            "ckpt": ckpt,
            "raw_punch_impact": raw_imp,
            "live_v7a_matched_foe": live_v7a_matched,
            "live_v7a_frozen_h2v1_foe": live_v7a_h2v1,
            "live_v15b_frozen_h2v1_foe": live_v15b_h2v1,
        }
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
