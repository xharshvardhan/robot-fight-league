"""Session 44 Stage 0A Audit:
1. Re-measure existing Nov 26 50 Hz Pilot checkpoints on the training machine under TODAY'S exact flags
   (VIEW=140 SEE=1 ROCK=0, BM_CONTACT_Z=0.065, --ckpt_foe h2_v1, on h2_v1 and h2_v2d_ar18),
   including flamingo_pct and full steadiness/impulse metrics.
2. Audit move_v1.pt roundtrip decode fidelity vs RAW data/box_h2 clips on h2_v2d_ar18 across
   all 6 curated boxing categories (guard_clean, left_punch, right_punch, slip_L, slip_R,
   duck, step_in, step_back, circle_L, circle_R), reporting train/val counts (clip_id % 10 != 0),
   per-tick sphere step ||z_{t+1} - z_t|| quantiles, and raw vs move_v1 physics accuracy.
"""
import argparse
import glob
import json
import math
import os
import re

import torch
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Driver, Pilot, Steady, hint_of, load_brain
from ring import CLOSE_LO, FALL_Z, SIZE, STAND, STRIKE_V, STRIKER, Ring, _heading, _wrap, _yaw


def flamingo_mask(ring, side):
    """True when one ankle is raised > 0.19*SIZE while pelvis planar speed < 0.15 m/s OR lean > 18 deg."""
    p, R, v = ring.world(side)[:3]
    lp = ring.limbs_now(side)[0]
    ank_z = lp[:, 2:, 2]  # [N, 2]
    one_high = (ank_z.amax(-1) > 0.19 * SIZE) & (ank_z.amin(-1) < 0.11 * SIZE)
    slow = v[:, :2].norm(dim=-1) < 0.15
    lean = torch.rad2deg(torch.acos(R[:, 2, 2].clamp(-1, 1)))
    return one_high & (slow | (lean > 18.0))


def head_pos_world(ring, side, head_idx):
    if head_idx is not None:
        return ring.scene[side].data.body_link_pos_w[:, head_idx]
    p, R = ring.world(side)[:2]
    return p + 0.635 * R[:, :, 2]


def place_pair(ring, g_r, g_b, xy_r, hd_r, xy_b, hd_b):
    m = ring.motion
    ids = torch.arange(ring.N, device=ring.dev)
    for s, g, xy, hd in (("red", g_r, xy_r, hd_r), ("blue", g_b, xy_b, hd_b)):
        ring._anchor(s, ids, g, xy, hd)
        p, R, v, w, q, qd = m.ref_state(g)
        e = ring.scene[s]
        e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
        e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
        e.write_joint_position_to_sim(q)
        e.write_joint_velocity_to_sim(qd)
        e.set_joint_position_target(q)
    ring.sim.forward()
    ring.fresh[:] = True
    ring.seen.clear()
    ring.in_view.clear()


@torch.no_grad()
def eval_pilot_match(ring, lang, lk, net, foe_net, bouts=256, seconds=9.0, delay=5, seed=0):
    dev = ring.dev
    N, T = bouts, int(seconds * 50)
    assert ring.N == N
    torch.manual_seed(seed)
    m = ring.motion
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone = torch.tensor([bool(re.search("head|d435|mid360|torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    left_mask = torch.tensor(["left" in x for x in parts], device=dev)

    g = {s: ring.starts[torch.randint(len(ring.starts), (N,), device=dev)] for s in ("red", "blue")}
    r = SIZE * (0.8 + 0.9 * torch.rand(N, device=dev))
    th = math.radians(40.0) * (2 * torch.rand(N, device=dev) - 1)
    wild = torch.rand(N, device=dev) < 0.25
    r = torch.where(wild, SIZE * (0.6 + 0.4 * torch.rand(N, device=dev)), r)
    turn = lambda: torch.where(wild, math.radians(130), math.radians(30)) * (2 * torch.rand(N, device=dev) - 1)
    hd_r = turn() * wild
    xy_b = torch.stack((r * torch.cos(th), r * torch.sin(th)), -1)
    hd_b = th + math.pi + turn()
    xy_r = torch.zeros(N, 2, device=dev)
    odd = (torch.arange(N, device=dev) % 2 == 1)
    xy_r, xy_b = torch.where(odd[:, None], xy_b, xy_r), torch.where(odd[:, None], xy_r, xy_b)
    hd_r, hd_b = torch.where(odd, hd_b, hd_r), torch.where(odd, hd_r, hd_b)
    place_pair(ring, g["red"], g["blue"], xy_r, hd_r, xy_b, hd_b)

    mk = lambda model, s: Driver(
        model, ring, s, lang, lang.write(move_lang.commands(m, g[s], lk["G"])),
        hint_of(m, ring.graph["track"], g[s], model.k) if isinstance(model, Pilot) else None,
        delay=delay, sample=False, learn=False
    )
    red = mk(net, "red")
    blue = mk(foe_net, "blue") if foe_net is not None else None
    steady = Steady(ring)
    tot_w = torch.zeros(N, device=dev)
    tot_b = torch.zeros(N, device=dev)
    own = torch.zeros(len(parts), device=dev)
    ever = torch.zeros(N, 2, dtype=torch.bool, device=dev)
    floor = torch.zeros(N, 2, device=dev)
    tangled = torch.zeros(N, device=dev)
    flam = 0.0
    drawn = {}

    def told(who, t):
        if t % 100 == 0:
            k = torch.randint(5, (N,), device=dev)
            drawn[who] = torch.stack(((k == 1) | (k == 2), k >= 3, k < 0, k < 0), -1).float()
        return drawn[who]

    for t in range(T):
        red.cmd = told(0, t)
        red.step()
        if blue is not None:
            blue.cmd = told(1, t)
            blue.step()
        ring.contacts = []
        ring.tick()
        steady.see(("red",))
        flam += float(flamingo_mask(ring, "red").float().mean())
        if ring.contacts:
            call = torch.cat(ring.contacts)
            call = call[striker[call[:, 6].long()] & zone[call[:, 3].long()]]
            mine = call[call[:, 5] == 1]
            own.index_add_(0, mine[:, 6].long(), ((mine[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * mine[:, 0])
            for tot, hit_side in ((tot_w, 1), (tot_b, 0)):
                c = call[call[:, 5] == hit_side]
                tot.index_add_(0, c[:, 4].long(), ((c[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * c[:, 0])
        pw, pb = ring.world("red")[0], ring.world("blue")[0]
        dn = torch.stack((pw[:, 2] < 0.4 * SIZE, pb[:, 2] < 0.4 * SIZE), -1)
        ever |= dn
        floor += dn.float()
        tangled += ((pw[:, :2] - pb[:, :2]).norm(dim=-1) < 0.45 * SIZE).float()
    ring.command.clear()
    st = steady.report()
    return {
        "landed": round(float(tot_w.mean()), 1),
        "taken": round(float(tot_b.mean()), 1),
        "net": round(float((tot_w - tot_b).mean()), 1),
        "win_rate": round(float((tot_w > tot_b).float().mean()), 3),
        "left_arm": round(float(own[left_mask].sum() / own.sum().clamp(min=1e-6)), 3),
        "jerk": st["joint_jerk_rad_s2"],
        "flat_feet": st["both_feet_planted"],
        "white_down": round(float(ever[:, 0].float().mean()), 3),
        "tangled": round(float(tangled.mean() / T), 3),
        "lean_deg": st["lean_deg"],
        "flamingo_pct": round(100.0 * flam / T, 3),
    }


@torch.no_grad()
def classify_box_h2_curated(ring):
    """Kinematically classify data/box_h2 frames into curated high-guard boxing buckets."""
    m = ring.motion
    dev = ring.dev
    F_tot = m.num_frames
    allf = torch.arange(F_tot, device=dev)
    rem = m.clip_end[m.clip_id] - allf
    ok_clip = rem > 30

    # Per-frame kinematics in current heading frame
    rp = m.root_p
    rR = m.root_R
    lp = m.body_p[:, ring.limbs]  # [F, 4, 3]: L_hand, R_hand, L_foot, R_foot
    Ht = _yaw(_heading(rR)).transpose(-1, -2)
    hand_rel = mv3(Ht[:, None], lp[:, :2] - rp[:, None])  # [F, 2, 3]
    ank_z = lp[:, 2:, 2]  # [F, 2]
    stance_w = (lp[:, 2, :2] - lp[:, 3, :2]).norm(dim=-1)
    lean = torch.rad2deg(torch.acos(rR[:, 2, 2].clamp(-1, 1)))
    head_p = rp + 0.635 * rR[:, :, 2]  # [F, 3]

    # Forward wrist velocity relative to pelvis (finite diff within clip)
    nxt1 = torch.minimum(allf + 1, m.clip_end[m.clip_id] - 1)
    same1 = (m.clip_id[nxt1] == m.clip_id) & (nxt1 != allf)
    hand_v_w = torch.where(same1[:, None, None], (lp[nxt1, :2] - lp[:, :2]) * 50.0, torch.zeros_like(lp[:, :2]))
    root_v_w = torch.where(same1[:, None], (rp[nxt1] - rp) * 50.0, torch.zeros_like(rp))
    hand_v_loc = mv3(Ht[:, None], hand_v_w - root_v_w[:, None])  # [F, 2, 3]
    fwd_v = hand_v_loc[..., 0]  # [F, 2]

    # Compute window lookaheads (12 ticks = 0.24 s for punches/slips/ducks, 20 ticks = 0.40 s for footwork)
    ar12 = torch.arange(1, 13, device=dev)
    ar20 = torch.arange(1, 21, device=dev)
    max_fv = torch.zeros(F_tot, 2, device=dev)
    max_dx_h = torch.zeros(F_tot, 2, device=dev)
    head_dy_12 = torch.zeros(F_tot, device=dev)
    head_dz_12 = torch.zeros(F_tot, device=dev)
    pel_dx_20 = torch.zeros(F_tot, device=dev)
    pel_dy_20 = torch.zeros(F_tot, device=dev)
    win_bad = torch.zeros(F_tot, dtype=torch.bool, device=dev)

    for s in range(0, F_tot, 8192):
        idx = allf[s:s + 8192]
        end = m.clip_end[m.clip_id[idx]] - 1
        w12 = torch.minimum(idx[:, None] + ar12[None, :], end[:, None])  # [B, 12]
        w20 = torch.minimum(idx[:, None] + ar20[None, :], end[:, None])  # [B, 20]
        Hti = Ht[idx]
        # Peak hand forward speed & extension over next 0.24 s
        max_fv[idx] = fwd_v[w12].amax(1)
        h_w12 = mv3(Hti[:, None, None], lp[w12, :2] - rp[w12, None])  # [B, 12, 2, 3]
        max_dx_h[idx] = h_w12[..., 0].amax(1) - hand_rel[idx, :, 0]
        # Head slip/duck over next 0.24 s in start heading frame
        hd_rel = mv3(Hti[:, None], head_p[w12] - head_p[idx][:, None])  # [B, 12, 3]
        dy_min, dy_max = hd_rel[..., 1].amin(1), hd_rel[..., 1].amax(1)
        head_dy_12[idx] = torch.where(dy_max.abs() >= dy_min.abs(), dy_max, dy_min)
        head_dz_12[idx] = hd_rel[..., 2].amin(1)
        # Pelvis step/circle over next 0.40 s
        p_end = mv3(Hti, rp[w20[:, -1]] - rp[idx])
        pel_dx_20[idx] = p_end[:, 0]
        pel_dy_20[idx] = p_end[:, 1]
        # Bad frames in window: fall or extreme flamingo
        az_w = ank_z[w20]
        flam_w = ((az_w.amax(-1) > 0.23 * SIZE) & (az_w.amin(-1) < 0.11 * SIZE)).any(1)
        fall_w = (rp[w20, 2] < 0.56 * SIZE).any(1) | (lean[w20] > 32.0).any(1)
        win_bad[idx] = flam_w | fall_w

    clean = ok_clip & ~win_bad & (rp[:, 2] > 0.62 * SIZE) & (lean < 26.0)
    is_val = (m.clip_id % 10 == 0)
    is_tr = ~is_val

    # Curated buckets
    guard_clean = (
        clean
        & (rp[:, 2] > 0.72 * SIZE)
        & (lean < 12.0)
        & (ank_z.amax(-1) < 0.16 * SIZE)
        & (stance_w > 0.25) & (stance_w < 0.75)
        & (hand_rel[:, 0, 2] > 0.22 * SIZE) & (hand_rel[:, 1, 2] > 0.22 * SIZE)
        & (hand_rel[:, 0, 0] > 0.05 * SIZE) & (hand_rel[:, 1, 0] > 0.05 * SIZE)
        & (max_fv.amax(-1) < 1.8)
        & (pel_dx_20.abs() < 0.12) & (pel_dy_20.abs() < 0.12)
    )
    left_punch = clean & (max_fv[:, 0] >= 2.8) & (max_dx_h[:, 0] >= 0.14 * SIZE)
    right_punch = clean & (max_fv[:, 1] >= 2.8) & (max_dx_h[:, 1] >= 0.14 * SIZE)
    slip_L = clean & (head_dy_12 >= 0.14) & (head_dz_12 > -0.18)
    slip_R = clean & (head_dy_12 <= -0.14) & (head_dz_12 > -0.18)
    duck = clean & (head_dz_12 <= -0.18)
    step_in = clean & (pel_dx_20 >= 0.18) & (pel_dy_20.abs() < 0.18)
    step_back = clean & (pel_dx_20 <= -0.18) & (pel_dy_20.abs() < 0.18)
    circle_L = clean & (pel_dy_20 >= 0.18)
    circle_R = clean & (pel_dy_20 <= -0.18)

    buckets = {
        "guard_clean": guard_clean,
        "left_punch": left_punch,
        "right_punch": right_punch,
        "slip_L": slip_L,
        "slip_R": slip_R,
        "duck": duck,
        "step_in": step_in,
        "step_back": step_back,
        "circle_L": circle_L,
        "circle_R": circle_R,
    }
    counts = {k: {"total": int(v.sum()), "train": int((v & is_tr).sum()), "val": int((v & is_val).sum())} for k, v in buckets.items()}
    return buckets, counts, is_tr, is_val


@torch.no_grad()
def audit_move_v1_fidelity(ring, lang, lk, buckets, is_val, head_idx, N=128):
    """Compare RAW data/box_h2 replay vs move_v1 roundtrip (lang.read(lang.write(cmd))) on h2_v2d_ar18."""
    m = ring.motion
    dev = ring.dev
    allf = torch.arange(m.num_frames, device=dev)
    zs = torch.cat([lang.write(move_lang.commands(m, x, lk["G"])) for x in allf.split(8192)])
    same = (allf[:-1] + 1 < m.clip_end[m.clip_id[:-1]])
    dz = (zs[1:] - zs[:-1]).norm(dim=-1)[same]
    dz_stats = {
        "p50": round(float(dz.quantile(0.50)), 4),
        "p90": round(float(dz.quantile(0.90)), 4),
        "p99": round(float(dz.quantile(0.99)), 4),
        "max": round(float(dz.max()), 4),
    }

    res = {"sphere_dz_all": dz_stats, "categories": {}}
    horizons = {
        "guard_clean": 30, "left_punch": 16, "right_punch": 16,
        "slip_L": 14, "slip_R": 14, "duck": 16,
        "step_in": 20, "step_back": 20, "circle_L": 20, "circle_R": 20,
    }

    for name, mask in buckets.items():
        # Prefer held-out val clips when >= 32 available, else full pool
        pool = allf[mask & is_val]
        split_used = "val"
        if len(pool) < 32:
            pool = allf[mask]
            split_used = "all"
        if len(pool) == 0:
            res["categories"][name] = {"split": split_used, "n_pool": 0}
            continue
        torch.manual_seed(0)
        g0 = pool[torch.randint(len(pool), (N,), device=dev)]
        H = horizons[name]
        # Per-category sphere dz
        end_c = m.clip_end[m.clip_id[g0]] - 1
        dz_cat = torch.stack([(zs[torch.minimum(g0 + t + 1, end_c)] - zs[torch.minimum(g0 + t, end_c)]).norm(dim=-1) for t in range(H)], 1)

        cat_rep = {"split": split_used, "n_pool": int(len(pool)), "dz_p90": round(float(dz_cat.quantile(0.90)), 4), "dz_p99": round(float(dz_cat.quantile(0.99)), 4)}
        for mode in ("raw", "move_v1"):
            xy_r = torch.zeros(N, 2, device=dev)
            xy_b = torch.tensor([[6.0, 0.0]], device=dev).expand(N, -1)
            hd_z = torch.zeros(N, device=dev)
            place_pair(ring, g0, g0, xy_r, hd_z, xy_b, hd_z)
            p0, R0 = ring.world("red")[:2]
            Ht0 = _yaw(_heading(R0)).transpose(-1, -2)
            hd0 = head_pos_world(ring, "red", head_idx)
            steady = Steady(ring)
            up = torch.ones(N, dtype=torch.bool, device=dev)
            flam = 0.0
            max_vL = torch.zeros(N, device=dev)
            max_vR = torch.zeros(N, device=dev)
            wL_tr, wR_tr, hd_tr = [], [], []
            for t in range(H):
                ft = torch.minimum(g0 + t, end_c)
                if mode == "raw":
                    ring.command["red"] = move_lang.commands(m, ft, lk["G"])
                    ring.command["red"] = (ring.command["red"][..., :-6], move_lang.six_to_mat(ring.command["red"][..., -6:]))
                else:
                    ring.command["red"] = lang.read(zs[ft])
                ring.command["blue"] = lang.read(zs[g0])
                ring.tick()
                steady.see(("red",))
                flam += float(flamingo_mask(ring, "red").float().mean())
                p, R, v = ring.world("red")[:3]
                up &= p[:, 2] > FALL_Z * SIZE
                wp, wv = ring.limbs_now("red")
                Ht = _yaw(_heading(R)).transpose(-1, -2)
                hv = mv3(Ht[:, None], wv[:, :2] - v[:, None])
                max_vL = torch.maximum(max_vL, hv[:, 0, 0])
                max_vR = torch.maximum(max_vR, hv[:, 1, 0])
                wL_tr.append(mv3(Ht0, wp[:, 0] - p0))
                wR_tr.append(mv3(Ht0, wp[:, 1] - p0))
                hd_tr.append(mv3(Ht0, head_pos_world(ring, "red", head_idx) - hd0))
            ring.command.clear()
            p_end = mv3(Ht0, ring.world("red")[0] - p0)
            hd_stack = torch.stack(hd_tr, 1)  # [N, H, 3]
            st = steady.report()
            entry = {
                "stand": round(float(up.float().mean()), 3),
                "jerk": st["joint_jerk_rad_s2"],
                "flat_feet": st["both_feet_planted"],
                "lean_deg": st["lean_deg"],
                "flamingo_pct": round(100.0 * flam / H, 3),
                "vL_ms": round(float(max_vL.mean()), 2),
                "vR_ms": round(float(max_vR.mean()), 2),
                "pel_dx_cm": round(float(p_end[:, 0].mean()) * 100, 1),
                "pel_dy_cm": round(float(p_end[:, 1].mean()) * 100, 1),
                "hd_dy_max_cm": round(float(hd_stack[..., 1].amax(1).mean()) * 100, 1),
                "hd_dy_min_cm": round(float(hd_stack[..., 1].amin(1).mean()) * 100, 1),
                "hd_dz_min_cm": round(float(hd_stack[..., 2].amin(1).mean()) * 100, 1),
            }
            cat_rep[mode] = entry
            if mode == "raw":
                raw_wL, raw_wR = torch.stack(wL_tr, 1), torch.stack(wR_tr, 1)
            else:
                mv_wL, mv_wR = torch.stack(wL_tr, 1), torch.stack(wR_tr, 1)
                cat_rep["wrist_L_mae_cm"] = round(float((mv_wL - raw_wL).norm(dim=-1).mean()) * 100, 2)
                cat_rep["wrist_R_mae_cm"] = round(float((mv_wR - raw_wR).norm(dim=-1).mean()) * 100, 2)
        res["categories"][name] = cat_rep
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_v1", default="logs/h2_v1/ckpt_008000.pt")
    ap.add_argument("--ckpt_v2", default="logs/h2_v2d_ar18/ckpt_002500.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--bouts", type=int, default=256)
    ap.add_argument("--pilots", default="", help="comma-separated name=path list of historical 50 Hz Pilot checkpoints")
    a = ap.parse_args()

    dev = "cuda:0"
    lang, lk = move_lang.load(a.lang, dev)

    # Part 1: Re-measure historical 50 Hz Pilots under TODAY'S exact flags (VIEW=140 SEE=1 ROCK=0, BM_CONTACT_Z=0.065)
    out = {
        "env": {
            "VIEW": os.environ.get("VIEW", ""),
            "SEE": os.environ.get("SEE", ""),
            "ROCK": os.environ.get("ROCK", ""),
            "BM_CONTACT_Z": os.environ.get("BM_CONTACT_Z", ""),
            "ROBOT": os.environ.get("ROBOT", ""),
        },
        "pilot_remeasure": {},
    }

    pilot_list = []
    if a.pilots:
        for item in [x.strip() for x in a.pilots.split(",") if x.strip()]:
            nm, path = item.split("=", 1)
            if os.path.exists(path):
                pilot_list.append((nm, path))
    else:
        for nm, pat in [
            ("view3", "logs/view3/pilot_0150.pt"),
            ("circle", "logs/circle/pilot_0060.pt"),
            ("circle2", "logs/circle2/pilot_0060.pt"),
            ("habit_060", "logs/habit/pilot_0060.pt"),
            ("formB_060", "logs/formB/pilot_0060.pt"),
            ("cost3_060", "logs/cost3/pilot_0060.pt"),
        ]:
            if os.path.exists(pat):
                pilot_list.append((nm, pat))

    if pilot_list:
        foes = {}
        for fn, fp in [("brawler", "logs/view1/pilot_0150.pt"), ("best", "logs/view3/pilot_0150.pt")]:
            if os.path.exists(fp):
                foes[fn] = load_brain(fp, dev)[0]
        foes["clips"] = None

        for trk_name, ckpt_w in [("h2_v1", a.ckpt_v1), ("h2_v2d_ar18", a.ckpt_v2)]:
            ring = Ring(a.bouts, ckpt_w, a.motion_dir, dev, ckpt_blue=a.ckpt_v1)
            ring.reset = lambda i: None
            out["pilot_remeasure"][trk_name] = {}
            for nm, path in pilot_list:
                net, _ = load_brain(path, dev)
                rows = {}
                for fn, fnet in list(foes.items()) + [("self", net)]:
                    rows[fn] = eval_pilot_match(ring, lang, lk, net, fnet, bouts=a.bouts, seconds=9.0, delay=5, seed=0)
                    print(f"PILOT [{trk_name}] {nm} vs {fn}: {json.dumps(rows[fn])}", flush=True)
                out["pilot_remeasure"][trk_name][nm] = rows
            del ring
            torch.cuda.empty_cache()

    # Part 2: Curated box_h2 dataset counts & move_v1 roundtrip decode fidelity on h2_v2d_ar18
    ring2 = Ring(128, a.ckpt_v2, a.motion_dir, dev, ckpt_blue=a.ckpt_v2)
    ring2.reset = lambda i: None
    bn = [n.split("/")[-1] for n in ring2.scene["red"].body_names]
    head_idx = bn.index(next(b for b in bn if b in ("head_yaw_link", "head_link")))
    out["tracked_bodies"] = list(ring2.robot.tracked_bodies)
    out["head_body_name"] = bn[head_idx]
    buckets, counts, is_tr, is_val = classify_box_h2_curated(ring2)
    out["curated_counts"] = counts
    print("CURATED_COUNTS:", json.dumps(counts), flush=True)
    out["move_v1_fidelity"] = audit_move_v1_fidelity(ring2, lang, lk, buckets, is_val, head_idx, N=128)
    print("MOVE_V1_FIDELITY_DONE", flush=True)
    print("AUDIT_S44_JSON:", json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
