"""Session 19 Stage 0: Pinpoint the exact bottleneck behind the 2-11 cm / 0.5 s footwork cap.

Measures 0.40 s (H=20) & 0.50 s (25-tick) horizontal root displacement (dx, dy, dist_xy, dyaw, both_feet_planted)
across 4 links in the exact chain for all 6 footwork moves (step_in, step_back, circle_left, circle_right,
pivot_left, pivot_right):
  1. Ground-truth data/box_h2 mocap clips (kinematic, no sim)
  2. Low-level tracker h2_v1 tracking RAW mocap commands directly (no move_v1, no skill_vocab)
  3. move_v1 round-trip: lang.read(lang.write(raw_cmd)) -> h2_v1 (no skill_vocab)
  4. skill_v10_22m_gmm1.pt & skill_v4.pt:
       - posterior q(z, m, fut) on real clips
       - prior_mean p(z_guard, m) at replan=H (20 ticks) vs replan=EXEC (5 ticks)
       - best-of-32 random u ~ N(0, 1.2) clamped to 1.8 from guard (true u-cone capacity!)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from label_moves import H, MOVE_ID_22, MOVES_22, label_motion_lib
from ring import FALL_Z, SIZE, Ring, _heading, _wrap, _yaw
from skill_vocab import EXEC, load_skill_vocab

TARGET_MOVES = ("step_in", "step_back", "circle_left", "circle_right", "pivot_left", "pivot_right")


def place_red(ring, m, g, x=-4.0):
    N = len(g)
    dev = g.device
    ids = torch.arange(N, device=dev)
    ring._anchor("red", ids, g, torch.tensor([[x, 0.0]], device=dev).expand(N, -1), torch.zeros(N, device=dev))
    ring._anchor("blue", ids, g, torch.tensor([[4.0, 0.0]], device=dev).expand(N, -1), torch.zeros(N, device=dev))
    for s in ("red", "blue"):
        p, R, v, w, q, qd = m.ref_state(g)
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


def summarize_disp(p0, R0, p1, R1, planted_frac, up):
    Ht = _yaw(_heading(R0)).transpose(-1, -2)
    dp = mv3(Ht, p1 - p0)
    dx = (dp[:, 0] * 100.0).cpu().numpy()
    dy = (dp[:, 1] * 100.0).cpu().numpy()
    dxy = (dp[:, :2].norm(dim=-1) * 100.0).cpu().numpy()
    dyaw = np.degrees(_wrap(_heading(R1) - _heading(R0)).cpu().numpy())
    pl = planted_frac.cpu().numpy()
    return {
        "dx_med_cm": round(float(np.median(dx)), 1),
        "dy_med_cm": round(float(np.median(dy)), 1),
        "dist_med_cm": round(float(np.median(dxy)), 1),
        "dist_p90_cm": round(float(np.percentile(dxy, 90)), 1),
        "dyaw_med_deg": round(float(np.median(dyaw)), 1),
        "planted": round(float(np.mean(pl)), 3),
        "stand": round(float(up.float().mean().item()), 3),
    }


@torch.no_grad()
def eval_raw_and_lang(ring, m, lang, G, g_start, use_lang: bool, steps: int = 20):
    place_red(ring, m, g_start)
    p0, R0 = ring.world("red")[:2]
    dev = g_start.device
    N = len(g_start)
    up = torch.ones(N, dtype=torch.bool, device=dev)
    pl_sum = torch.zeros(N, device=dev)
    for t in range(1, steps + 1):
        f_t = torch.minimum(g_start + t, m.clip_end[m.clip_id[g_start]] - 1)
        cmd_raw = move_lang.commands(m, f_t, G)
        if use_lang:
            z_t = lang.write(cmd_raw)
            ring.command["red"] = lang.read(z_t)
        else:
            ring.command["red"] = (cmd_raw[..., :-6], move_lang.six_to_mat(cmd_raw[..., -6:]))
        ring.tick()
        p, R = ring.world("red")[:2]
        wp = ring.limbs_now("red")[0]
        pl_sum += (wp[:, 2:, 2] < 0.11 * SIZE).all(-1).float()
        up &= p[:, 2] > FALL_Z * SIZE
    p1, R1 = ring.world("red")[:2]
    ring.command.clear()
    return summarize_disp(p0, R0, p1, R1, pl_sum / steps, up)


@torch.no_grad()
def eval_skill_posterior(ring, m, lang, G, sk, mid, g_start, steps: int = 20):
    place_red(ring, m, g_start)
    p0, R0 = ring.world("red")[:2]
    dev = g_start.device
    N = len(g_start)
    ar = torch.arange(1, H + 1, device=dev)
    z0 = lang.write(move_lang.commands(m, g_start, G))
    fut_f = torch.minimum(g_start[:, None] + ar[None, :], m.clip_end[m.clip_id[g_start]][:, None] - 1)
    fut_z = lang.write(move_lang.commands(m, fut_f.reshape(-1), G)).view(N, H, -1)
    mc = torch.full((N,), mid, dtype=torch.long, device=dev)
    mq, _ = sk.q(z0, mc, fut_z)
    plan = sk.chunk(z0, mc, mq)
    up = torch.ones(N, dtype=torch.bool, device=dev)
    pl_sum = torch.zeros(N, device=dev)
    for t in range(steps):
        ring.command["red"] = lang.read(plan[:, t])
        ring.tick()
        p, R = ring.world("red")[:2]
        wp = ring.limbs_now("red")[0]
        pl_sum += (wp[:, 2:, 2] < 0.11 * SIZE).all(-1).float()
        up &= p[:, 2] > FALL_Z * SIZE
    p1, R1 = ring.world("red")[:2]
    ring.command.clear()
    return summarize_disp(p0, R0, p1, R1, pl_sum / steps, up)


@torch.no_grad()
def eval_skill_from_guard(ring, m, lang, G, sk, mid, g_guard, steps: int = 20, replan: int = 20, u_scale: float = 0.0, seed: int = 0):
    torch.manual_seed(seed)
    place_red(ring, m, g_guard)
    # 10 ticks settle in guard? No, start right from guard frame g_guard
    p0, R0 = ring.world("red")[:2]
    dev = g_guard.device
    N = len(g_guard)
    on = lang.write(move_lang.commands(m, g_guard, G))
    mc = torch.full((N,), mid, dtype=torch.long, device=dev)
    up = torch.ones(N, dtype=torch.bool, device=dev)
    pl_sum = torch.zeros(N, device=dev)
    plan, t0 = None, 0
    for t in range(steps):
        if t == 0 or (t - t0) >= replan:
            t0 = t
            mu, ls = sk.p(on, mc)
            if u_scale > 0:
                u_nudge = (torch.randn_like(mu) * u_scale).clamp(-1.8, 1.8)
                u = mu + ls.exp() * u_nudge
            else:
                u = mu
            plan = sk.chunk(on, mc, u)
        on = plan[:, t - t0]
        ring.command["red"] = lang.read(on)
        ring.tick()
        p, R = ring.world("red")[:2]
        wp = ring.limbs_now("red")[0]
        pl_sum += (wp[:, 2:, 2] < 0.11 * SIZE).all(-1).float()
        up &= p[:, 2] > FALL_Z * SIZE
    p1, R1 = ring.world("red")[:2]
    ring.command.clear()
    return summarize_disp(p0, R0, p1, R1, pl_sum / steps, up), p0, R0, p1, R1, up


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="logs/h2_v1/ckpt_008000.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--skill22", default="logs/skill_v10_22m_gmm1.pt")
    ap.add_argument("--skill16", default="logs/skill_v4.pt")
    ap.add_argument("--envs", type=int, default=128)
    a = ap.parse_args()

    dev, N = "cuda:0", a.envs
    ring = Ring(N, a.ckpt, a.motion_dir, dev)
    lang, lk = move_lang.load(a.lang, dev)
    G = lk["G"]
    m = ring.motion
    ring.reset = lambda i: None

    raw_labels = label_motion_lib(m, ring.limbs, h=H, extended=True)
    allf = torch.arange(m.root_p.shape[0], device=dev)
    left = m.clip_end[m.clip_id] - allf
    valid = (left > H + 5) & (raw_labels >= 0)

    sk22, ck22 = load_skill_vocab(a.skill22, dev)
    sk16, ck16 = load_skill_vocab(a.skill16, dev)
    am22 = ck22["active_moves"]
    am16 = ck16["active_moves"]

    torch.manual_seed(0)
    guard_pool = allf[valid & (raw_labels == MOVE_ID_22["bounce_guard"])]
    g_guard = guard_pool[torch.randint(len(guard_pool), (N,), device=dev)]

    report = {"H_ticks": H, "H_sec": H * 0.02, "N": N, "moves": {}}

    for nm in TARGET_MOVES:
        rid = MOVE_ID_22[nm]
        pool = allf[valid & (raw_labels == rid)]
        # Also test onset-only pool (exact pool used by skill_vocab --nn_guard!)
        cstart = m.clip_start[m.clip_id]
        prev5 = torch.maximum(allf - 5, cstart)
        onset_pool = allf[valid & (raw_labels == rid) & (raw_labels != raw_labels[prev5])]
        real_grd_pool = allf[valid & (raw_labels == rid) & (raw_labels[prev5] == MOVE_ID_22["bounce_guard"])]

        torch.manual_seed(42)
        g_m = pool[torch.randint(len(pool), (N,), device=dev)]
        g_on = onset_pool[torch.randint(len(onset_pool), (N,), device=dev)]

        # Link 1: Ground truth kinematic displacement in data/box_h2 over H=20 ticks (0.40s)
        def kin_stats(gs):
            p0, R0 = m.root_p[gs], m.root_R[gs]
            p1, R1 = m.root_p[gs + H], m.root_R[gs + H]
            ar = torch.arange(1, H + 1, device=dev)
            az = m.body_p[gs[:, None] + ar[None, :]][:, :, ring.limbs[2:], 2]
            pl = (az < 0.11 * SIZE).all(-1).float().mean(-1)
            return summarize_disp(p0, R0, p1, R1, pl, torch.ones(len(gs), dtype=torch.bool, device=dev))

        row = {
            "count_all": int(len(pool)),
            "count_onset": int(len(onset_pool)),
            "count_real_guard_launch": int(len(real_grd_pool)),
            "1_kin_box_h2_all": kin_stats(g_m),
            "1b_kin_box_h2_onset": kin_stats(g_on),
            "2_tracker_raw_mocap": eval_raw_and_lang(ring, m, lang, G, g_m, use_lang=False, steps=H),
            "3_tracker_move_v1_roundtrip": eval_raw_and_lang(ring, m, lang, G, g_m, use_lang=True, steps=H),
        }

        if nm in am22:
            m22 = am22.index(nm)
            row["4a_sk22_posterior_on_real"] = eval_skill_posterior(ring, m, lang, G, sk22, m22, g_m, steps=H)
            row["4b_sk22_prior_guard_replan20"], _, _, _, _, _ = eval_skill_from_guard(ring, m, lang, G, sk22, m22, g_guard, steps=H, replan=H, u_scale=0.0)
            row["4c_sk22_prior_guard_replan5"], _, _, _, _, _ = eval_skill_from_guard(ring, m, lang, G, sk22, m22, g_guard, steps=H, replan=EXEC, u_scale=0.0)
            # True u-cone capacity: 16 random u draws from guard, measure best directional progress per start
            best_dir = torch.full((N,), -1e9, device=dev)
            best_dxy = torch.zeros(N, device=dev)
            best_dyaw = torch.zeros(N, device=dev)
            for si in range(16):
                _, p0, R0, p1, R1, up = eval_skill_from_guard(ring, m, lang, G, sk22, m22, g_guard, steps=H, replan=H, u_scale=1.2, seed=100 + si)
                Ht = _yaw(_heading(R0)).transpose(-1, -2)
                dp = mv3(Ht, p1 - p0) * 100.0
                dyaw = torch.rad2deg(_wrap(_heading(R1) - _heading(R0)))
                if nm == "step_in":
                    sc = dp[:, 0]
                elif nm == "step_back":
                    sc = -dp[:, 0]
                elif nm == "circle_left":
                    sc = dp[:, 1]
                elif nm == "circle_right":
                    sc = -dp[:, 1]
                elif nm == "pivot_left":
                    sc = dyaw
                else:
                    sc = -dyaw
                sc = torch.where(up, sc, torch.full_like(sc, -1e9))
                better = sc > best_dir
                best_dir = torch.where(better, sc, best_dir)
                best_dxy = torch.where(better, dp[:, :2].norm(dim=-1), best_dxy)
                best_dyaw = torch.where(better, dyaw.abs(), best_dyaw)
            row["4d_sk22_u_cone_best16_replan20"] = {
                "best_target_med": round(float(np.median(best_dir.cpu().numpy())), 1),
                "best_target_p90": round(float(np.percentile(best_dir.cpu().numpy(), 90)), 1),
                "best_dxy_med_cm": round(float(np.median(best_dxy.cpu().numpy())), 1),
                "best_dyaw_med_deg": round(float(np.median(best_dyaw.cpu().numpy())), 1),
            }

        if nm in am16:
            m16 = am16.index(nm)
            row["5a_sk16_prior_guard_replan20"], _, _, _, _, _ = eval_skill_from_guard(ring, m, lang, G, sk16, m16, g_guard, steps=H, replan=H, u_scale=0.0)
            row["5b_sk16_prior_guard_replan5"], _, _, _, _, _ = eval_skill_from_guard(ring, m, lang, G, sk16, m16, g_guard, steps=H, replan=EXEC, u_scale=0.0)

        report["moves"][nm] = row

    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
