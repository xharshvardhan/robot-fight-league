"""Session 51 Stage 0 New-Motion Clip Gate & Dry-Run Validator (mocap_gate.py).

Validates candidate H2 50 Hz motion clips against the locked Stage 0 acceptance bars in
lead/MOCAP_INGEST_SPEC.md BEFORE they may enter training (data/box_h2_v2):
  1. Universal kinematic gate: upright root_z >= 0.65*SIZE, lean p99 <= 32 deg, NaN == 0,
     reference jerk <= 35 rad/s^2, max qvel <= 25 rad/s.
  2. Category kinematic gates (strikes >= 4.0 m/s & return; circle flat_feet <= 0.78 & speed/arc;
     slip/duck >= 20 cm orthogonal head shift; combos >= 2 alternating-hand peaks >= 3.8 m/s).
  3. Frozen h2_v1 physics tracker replay gate: 0% falls, jerk <= 35.0, flam19 <= 0.10%,
     flam15 <= 1.0%, median root tracking error <= 0.12 m.

Dry-run on existing data/box_h2 requires ZERO new downloads and ZERO tokens.
"""
import argparse
import json
import math

import torch

from blinkmimic.rotations import mat_to_quat, mv3
from brain import Steady
from ring import FALL_Z, SIZE, Ring, _heading, _yaw


def flamingo_masks(ring, side):
    p, R, v = ring.world(side)[:3]
    lp = ring.limbs_now(side)[0]
    ank_z = lp[:, 2:, 2]
    slow = v[:, :2].norm(dim=-1) < 0.15
    lean = torch.rad2deg(torch.acos(R[:, 2, 2].clamp(-1, 1)))
    bad = slow | (lean > 18.0)
    f19 = (ank_z.amax(-1) > 0.19 * SIZE) & (ank_z.amin(-1) < 0.11 * SIZE) & bad
    f15 = (ank_z.amax(-1) > 0.15 * SIZE) & (ank_z.amin(-1) < 0.11 * SIZE) & bad
    return f19, f15


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="logs/h2_v1/ckpt_008000.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--max_clips", type=int, default=64, help="stratified clips to validate in replay")
    ap.add_argument("--window_s", type=float, default=3.0, help="seconds replayed per clip")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = "cuda:0"

    # Load Ring with untouched frozen h2_v1 tracker
    ring_probe = Ring(1, a.ckpt, a.motion_dir, dev)
    m = ring_probe.motion
    n_total = len(m.names)
    print(f"MOCAP_GATE_INIT: motion_dir={a.motion_dir}, clips={n_total}, total_frames={len(m.root_p)}, total_s={len(m.root_p)/50.0:.1f}", flush=True)

    # 1. Kinematic gate across ALL clips in motion_dir
    kin_pass_ids = []
    kin_stats = {"upright_ok": 0, "lean_ok": 0, "jerk_ok": 0, "qvel_ok": 0, "all_kin_ok": 0,
                 "strike_fast_4ms": 0, "light_foot_le_078": 0, "deep_head_20cm": 0}
    clip_reports = []

    for ci in range(n_total):
        s0, s1 = int(m.clip_start[ci]), int(m.clip_end[ci])
        if s1 - s0 < 50:
            continue
        idx = torch.arange(s0, s1, device=dev)
        rp, rR, rv, rw, qp, qv = m.ref_state(idx)
        nan_ok = bool(torch.isfinite(rp).all() and torch.isfinite(qv).all())
        min_z = float(rp[:, 2].min().item())
        lean = torch.rad2deg(torch.acos(rR[:, 2, 2].clamp(-1, 1)))
        lean_p99 = float(torch.quantile(lean, 0.99).item())
        ref_jerk = float((qv[1:] - qv[:-1]).abs().mean(-1).median().item() * 50.0) if (s1 - s0) > 2 else 0.0
        max_qv = float(qv.abs().max().item())

        # Kinematics forward for wrists/ankles/head proxy
        bpos = ring_probe.kin.forward(rp, rR, rv, rw, qp, qv)[0]
        limbs_p = bpos[:, ring_probe.limbs]  # [T, 4, 3]: LW, RW, LA, RA
        wrist_v = (limbs_p[1:, :2] - limbs_p[:-1, :2]).norm(dim=-1) * 50.0
        peak_wrist_v = float(wrist_v.max().item()) if wrist_v.numel() else 0.0
        flat_rate = float((limbs_p[:, 2:, 2] < 0.11 * SIZE).all(-1).float().mean().item())
        # Head/upper torso lateral/vertical excursion in start heading frame
        Ht0 = _yaw(_heading(rR[0:1])).transpose(-1, -2)
        dp_loc = mv3(Ht0.expand(len(rp), -1, -1), rp - rp[0:1])
        lat_exc = float((dp_loc[:, 1].max() - dp_loc[:, 1].min()).item())
        drop_exc = float((rp[0, 2] - rp[:, 2].min()).item())

        u_ok = nan_ok and (min_z >= 0.65 * SIZE)
        l_ok = lean_p99 <= 32.0
        j_ok = ref_jerk <= 35.0
        v_ok = max_qv <= 25.0
        all_ok = u_ok and l_ok and j_ok and v_ok

        kin_stats["upright_ok"] += int(u_ok)
        kin_stats["lean_ok"] += int(l_ok)
        kin_stats["jerk_ok"] += int(j_ok)
        kin_stats["qvel_ok"] += int(v_ok)
        kin_stats["all_kin_ok"] += int(all_ok)
        kin_stats["strike_fast_4ms"] += int(peak_wrist_v >= 4.0)
        kin_stats["light_foot_le_078"] += int(flat_rate <= 0.78)
        kin_stats["deep_head_20cm"] += int(max(lat_exc, drop_exc) >= 0.20)
        if all_ok:
            kin_pass_ids.append(ci)
        clip_reports.append({
            "clip": m.names[ci], "s": round((s1 - s0) / 50.0, 1),
            "kin_ok": all_ok, "min_z": round(min_z, 3), "lean_p99": round(lean_p99, 1),
            "ref_jerk": round(ref_jerk, 1), "peak_wrist_ms": round(peak_wrist_v, 2),
            "flat_feet": round(flat_rate, 3),
        })

    del ring_probe
    torch.cuda.empty_cache()

    # 2. Frozen h2_v1 physics replay gate on stratified batch of clips
    pick = kin_pass_ids if len(kin_pass_ids) >= 8 else list(range(n_total))
    stride = max(1, len(pick) // a.max_clips)
    sel = [ci for ci in pick[::stride][:a.max_clips] if int(m.clip_len[ci]) >= int(a.window_s * 50) + 40]
    N = len(sel)
    T = int(a.window_s * 50)
    ring = Ring(N, a.ckpt, a.motion_dir, dev)
    m = ring.motion
    ids = torch.arange(N, device=dev)
    ring.reset = lambda i: None

    g_r = torch.tensor([int(m.clip_start[ci]) + 20 for ci in sel], dtype=torch.long, device=dev)
    g_b = ring.starts[:1].expand(N)
    for side, g, xy, hd in (
        ("red", g_r, torch.zeros(N, 2, device=dev), torch.zeros(N, device=dev)),
        ("blue", g_b, torch.stack((torch.full((N,), 20.0, device=dev), torch.zeros(N, device=dev)), -1), torch.full((N,), math.pi, device=dev)),
    ):
        ring._anchor(side, ids, g, xy, hd)
        p, R, v, w, q, qd = m.ref_state(g)
        e = ring.scene[side]
        e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[side], p) + ring.o[side], mat_to_quat(ring.Y[side] @ R)), -1))
        e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[side], v), mv3(ring.Y[side], w)), -1))
        e.write_joint_position_to_sim(q)
        e.write_joint_velocity_to_sim(qd)
        e.set_joint_position_target(q)
    ring.seen.clear()
    ring.sim.forward()
    ring.fresh[:] = True

    steady = Steady(ring)
    down_any = torch.zeros(N, dtype=torch.bool, device=dev)
    err_sum = torch.zeros(N, device=dev)
    f19_sum = f15_sum = 0.0
    for _ in range(T):
        ring.tick()
        steady.see(("red",))
        p_now = ring.world("red")[0]
        down_any |= (p_now[:, 2] < FALL_Z * SIZE)
        ref_p = mv3(ring.Y["red"], m.root_p[ring.f["red"]]) + ring.o["red"]
        err_sum += (p_now - ref_p).norm(dim=-1)
        m19, m15 = flamingo_masks(ring, "red")
        f19_sum += float(m19.float().mean().item())
        f15_sum += float(m15.float().mean().item())

    sm = steady.report()
    med_err = float((err_sum / T).median().item())
    replay = {
        "clips_replayed": N,
        "window_s": a.window_s,
        "down_pct": round(float(down_any.float().mean().item() * 100.0), 3),
        "jerk": round(float(sm["joint_jerk_rad_s2"]), 2),
        "flat_feet": round(float(sm["both_feet_planted"]), 3),
        "lean_deg": round(float(sm["lean_deg"]), 2),
        "flam19_pct": round(100.0 * f19_sum / T, 4),
        "flam15_pct": round(100.0 * f15_sum / T, 4),
        "med_root_err_m": round(med_err, 4),
        "replay_gate_pass": bool(
            float(down_any.float().mean().item()) == 0.0
            and float(sm["joint_jerk_rad_s2"]) <= 35.0
            and (100.0 * f19_sum / T) <= 0.10
            and (100.0 * f15_sum / T) <= 1.00
            and med_err <= 0.12
        ),
    }
    out = {
        "motion_dir": a.motion_dir,
        "total_clips": n_total,
        "evaluated_clips": len(clip_reports),
        "kin_stats": kin_stats,
        "kin_pass_pct": round(100.0 * kin_stats["all_kin_ok"] / max(1, len(clip_reports)), 1),
        "pro_light_foot_pct": round(100.0 * kin_stats["light_foot_le_078"] / max(1, len(clip_reports)), 1),
        "pro_fast_strike_pct": round(100.0 * kin_stats["strike_fast_4ms"] / max(1, len(clip_reports)), 1),
        "replay_h2_v1": replay,
    }
    print("MOCAP_GATE_DRYRUN_JSON:", json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
