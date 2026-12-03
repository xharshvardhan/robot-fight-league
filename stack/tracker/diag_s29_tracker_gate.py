"""Session 29 Stage 0/1: Comprehensive Low-Level Tracker Acceptance Gate.

Measures a BlinkMimic tracker checkpoint on four independent axes BEFORE any planner retraining:
  1. Raw data/box_h2 footwork clip tracking (circle_left/right, step_in/back, bounce_guard):
     sim vs human-mocap planted fraction (0.11*SIZE and 0.065*SIZE), ankle_z MAE, peak ankle lift,
     1.2 s pelvis displacement, root XY tracking MAE, stand %, lean, jerk, foot slide.
  2. Raw data/box_h2 punch clip tracking (jab_head, cross_head, rear_hook, rear_uppercut):
     peak striking wrist speed (sim vs ref), 3D wrist position MAE in pelvis frame, stand %, jerk.
  3. Push-perturbation stability during active footwork & guard:
     horizontal pelvis impulse kicks (dv = 0.6, 1.0, 1.4 m/s) -> stand %, peak lean, 1 s recovery lean.
  4. Cold move-book execution (skill_v10_22m and skill_v4, replan=5):
     footwork displacement & flat_feet on g_rg starts + jab/cross reach & speed on ring.starts.

Usage:
  PYTHONPATH=src:tools_s ROBOT=h2 SEE=1 VIEW=140 MUJOCO_GL=egl python tools_s/diag_s29_tracker_gate.py \
      --ckpt logs/h2_v1/ckpt_008000.pt --motion_dir data/box_h2 --lang logs/move_v1.pt
"""
import argparse
import json
import math

import torch

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Steady
from label_moves import MOVE_ID_22, label_motion_lib
from ring import Ring, SIZE, _heading, _wrap, _yaw
from skill_vocab import H, load_skill_vocab


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    dev, N = "cuda:0", a.envs
    torch.manual_seed(a.seed)
    ring = Ring(N, a.ckpt, a.motion_dir, dev)
    lang, lk = move_lang.load(a.lang, dev)
    m = ring.motion
    ids = torch.arange(N, device=dev)
    ring.reset = lambda i: None

    allf = torch.arange(m.root_p.shape[0], device=dev)
    raw22 = label_motion_lib(m, ring.limbs, h=H, extended=True)
    left = m.clip_end[m.clip_id] - allf
    cstart = m.clip_start[m.clip_id]
    prev5 = torch.maximum(allf - 5, cstart)
    valid = (left > 110) & (raw22 >= 0) & (m.root_p[:, 2] > 0.65 * SIZE)
    gid22 = MOVE_ID_22["bounce_guard"]

    def init_at(f0):
        xy_r = torch.zeros(N, 2, device=dev)
        hd_r = torch.zeros(N, device=dev)
        xy_b = torch.tensor([3.5, 0.0], device=dev).expand(N, 2)
        hd_b = torch.full((N,), math.pi, device=dev)
        ring.command.clear()
        for s, f, xy, hd in (("red", f0, xy_r, hd_r), ("blue", f0, xy_b, hd_b)):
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

    def sample_pool(mask):
        pool = allf[mask]
        if len(pool) < N:
            pool = allf[valid]
        return pool[torch.randint(len(pool), (N,), device=dev)]

    out = {"ckpt": a.ckpt, "raw_footwork": {}, "raw_punches": {}, "push_stability": {}, "cold_book": {}}

    # ------------------------------------------------------------------ 1. Raw data/box_h2 footwork tracking (1.2 s)
    foot_moves = ("circle_left", "circle_right", "step_in", "step_back", "bounce_guard")
    for mv in foot_moves:
        torch.manual_seed(a.seed + MOVE_ID_22[mv])
        f0 = sample_pool(valid & (raw22 == MOVE_ID_22[mv]))
        init_at(f0)
        p0, R0 = ring.world("red")[:2]
        p0, hd0 = p0.clone(), _heading(R0).clone()
        Ht0 = _yaw(hd0).transpose(-1, -2)
        Y_r, o_r = ring.Y["red"].clone(), ring.o["red"].clone()
        steady = Steady(ring)
        stand_ok = torch.ones(N, dtype=torch.bool, device=dev)
        sim_pl11, sim_pl065, ref_pl11, ref_pl065 = [], [], [], []
        ank_mae, root_xy_err, sim_ank_max, ref_ank_max = [], [], [], []
        n_ticks = 60
        for t in range(n_ticks):
            ft = torch.minimum(f0 + t, m.clip_end[m.clip_id[f0]] - 1)
            ring.contacts = []
            ring.tick()
            steady.see(("red",))
            pw, _ = ring.world("red")[:2]
            wp, _ = ring.limbs_now("red")
            ref_p = mv3(Y_r, m.root_p[ft]) + o_r
            ref_limbs = mv3(Y_r[:, None], m.body_p[ft][:, ring.limbs]) + o_r[:, None]
            stand_ok &= (pw[:, 2] >= 0.4 * SIZE)
            sim_az = wp[:, 2:, 2]
            ref_az = ref_limbs[:, 2:, 2]
            sim_pl11.append((sim_az < 0.11 * SIZE).all(-1).float())
            ref_pl11.append((ref_az < 0.11 * SIZE).all(-1).float())
            sim_pl065.append((sim_az < 0.065 * SIZE).all(-1).float())
            ref_pl065.append((ref_az < 0.065 * SIZE).all(-1).float())
            ank_mae.append((sim_az - ref_az).abs().mean(-1))
            sim_ank_max.append(sim_az.amax(-1))
            ref_ank_max.append(ref_az.amax(-1))
            root_xy_err.append((pw[:, :2] - ref_p[:, :2]).norm(dim=-1))
        pw_end = ring.world("red")[0]
        ft_end = torch.minimum(f0 + n_ticks, m.clip_end[m.clip_id[f0]] - 1)
        ref_end = mv3(Y_r, m.root_p[ft_end]) + o_r
        sim_disp = (pw_end[:, :2] - p0[:, :2]).norm(dim=-1).median().item() * 100
        ref_disp = (ref_end[:, :2] - p0[:, :2]).norm(dim=-1).median().item() * 100
        rep = steady.report()
        out["raw_footwork"][mv] = {
            "ref_planted_11": round(torch.stack(ref_pl11).mean().item(), 3),
            "sim_planted_11": round(torch.stack(sim_pl11).mean().item(), 3),
            "ref_planted_065": round(torch.stack(ref_pl065).mean().item(), 3),
            "sim_planted_065": round(torch.stack(sim_pl065).mean().item(), 3),
            "flat_feet_steady": rep["both_feet_planted"],
            "ank_z_mae_cm": round(torch.stack(ank_mae).mean().item() * 100, 2),
            "ref_ank_max_cm": round(torch.stack(ref_ank_max, 1).amax(1).median().item() * 100, 1),
            "sim_ank_max_cm": round(torch.stack(sim_ank_max, 1).amax(1).median().item() * 100, 1),
            "ref_disp12_cm": round(ref_disp, 1),
            "sim_disp12_cm": round(sim_disp, 1),
            "root_xy_mae_cm": round(torch.stack(root_xy_err).mean().item() * 100, 1),
            "stand": round(stand_ok.float().mean().item(), 3),
            "lean_deg": rep["lean_deg"],
            "jerk": rep["joint_jerk_rad_s2"],
            "slide": rep["foot_slide_m_s"],
        }

    # ------------------------------------------------------------------ 2. Raw data/box_h2 punch tracking (0.6 s)
    punch_moves = ("jab_head", "cross_head", "rear_hook", "rear_uppercut")
    for mv in punch_moves:
        torch.manual_seed(a.seed + 100 + MOVE_ID_22[mv])
        hi = 0 if mv.startswith(("jab", "lead")) else 1
        f0 = sample_pool(valid & (raw22 == MOVE_ID_22[mv]))
        init_at(f0)
        Y_r, o_r = ring.Y["red"].clone(), ring.o["red"].clone()
        steady = Steady(ring)
        stand_ok = torch.ones(N, dtype=torch.bool, device=dev)
        sim_v, ref_v, w_err = [], [], []
        prev_ref_w = None
        for t in range(30):
            ft = torch.minimum(f0 + t, m.clip_end[m.clip_id[f0]] - 1)
            ring.contacts = []
            ring.tick()
            steady.see(("red",))
            pw, Rw = ring.world("red")[:2]
            wp, wv = ring.limbs_now("red")
            stand_ok &= (pw[:, 2] >= 0.4 * SIZE)
            ref_p = mv3(Y_r, m.root_p[ft]) + o_r
            ref_R = Y_r @ m.root_R[ft]
            ref_w = mv3(Y_r, m.body_p[ft][:, ring.limbs[hi]]) + o_r
            # Wrist pos error in own heading/pelvis frame
            Ht_s = _yaw(_heading(Rw)).transpose(-1, -2)
            Ht_r = _yaw(_heading(ref_R)).transpose(-1, -2)
            w_err.append((mv3(Ht_s, wp[:, hi] - pw) - mv3(Ht_r, ref_w - ref_p)).norm(dim=-1))
            sim_v.append(wv[:, hi].norm(dim=-1))
            if prev_ref_w is not None:
                ref_v.append(((ref_w - prev_ref_w) * 50.0).norm(dim=-1))
            prev_ref_w = ref_w
        rep = steady.report()
        out["raw_punches"][mv] = {
            "ref_wrist_peak_m_s": round(torch.stack(ref_v, 1).amax(1).median().item(), 2),
            "sim_wrist_peak_m_s": round(torch.stack(sim_v, 1).amax(1).median().item(), 2),
            "wrist_mae_cm": round(torch.stack(w_err).mean().item() * 100, 2),
            "stand": round(stand_ok.float().mean().item(), 3),
            "jerk": rep["joint_jerk_rad_s2"],
        }

    # ------------------------------------------------------------------ 3. Push-perturbation stability (active footwork + guard)
    torch.manual_seed(a.seed + 200)
    push_mask = valid & ((raw22 == MOVE_ID_22["circle_left"]) | (raw22 == MOVE_ID_22["circle_right"]) | (raw22 == MOVE_ID_22["step_in"]) | (raw22 == MOVE_ID_22["bounce_guard"]))
    f_push = sample_pool(push_mask)
    ang = 2.0 * math.pi * torch.rand(N, device=dev)
    push_dir = torch.stack((torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)), -1)
    for dv in (0.6, 1.0, 1.4):
        init_at(f_push)
        stand_ok = torch.ones(N, dtype=torch.bool, device=dev)
        max_lean = torch.zeros(N, device=dev)
        lean_1s = None
        for t in range(100):  # 2.0 s total; kick at t=20 (0.4 s)
            if t == 20:
                e = ring.scene["red"]
                q = ring.sim.data.qpos[:, e.indexing.free_joint_q_adr]
                v = ring.sim.data.qvel[:, e.indexing.free_joint_v_adr].clone()
                v[:, :3] += dv * push_dir
                e.write_root_link_velocity_to_sim(v)
            ring.contacts = []
            ring.tick()
            pw, Rw = ring.world("red")[:2]
            stand_ok &= (pw[:, 2] >= 0.4 * SIZE)
            ld = torch.rad2deg(torch.acos(Rw[:, 2, 2].clamp(-1, 1)))
            if t >= 20:
                max_lean = torch.maximum(max_lean, ld)
            if t == 70:
                lean_1s = ld.clone()
        out["push_stability"][f"dv_{dv:.1f}ms"] = {
            "stand": round(stand_ok.float().mean().item(), 3),
            "peak_lean_deg_med": round(max_lean.median().item(), 1),
            "recovery_1s_lean_deg_med": round(lean_1s.median().item(), 1),
        }

    # ------------------------------------------------------------------ 4. Cold move-book check (skill_v10_22m + skill_v4, replan=5)
    torch.manual_seed(a.seed + 300)
    f_ring = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    for bname, bpath in (("skill_v10_22m", "logs/skill_v10_22m_gmm1.pt"), ("skill_v4_16m", "logs/skill_v4.pt")):
        sk, sck = load_skill_vocab(bpath, dev)
        am = sck["active_moves"]
        out["cold_book"][bname] = {}
        for mv in ("circle_left", "step_in", "step_back"):
            mid22 = MOVE_ID_22[mv]
            f_rg = sample_pool(valid & (raw22 == mid22) & (raw22[prev5] == gid22))
            init_at(f_rg)
            on_r = lang.write(move_lang.commands(m, f_rg, lk["G"]))
            on_b = on_r.clone()
            m_t = torch.full((N,), am.index(mv), dtype=torch.long, device=dev)
            p0 = ring.world("red")[0].clone()
            steady = Steady(ring)
            stand_ok = torch.ones(N, dtype=torch.bool, device=dev)
            plan_r = None
            for t in range(60):
                if t % 5 == 0:
                    mp, _ = sk.p(on_r, m_t)
                    plan_r = sk.chunk(on_r, m_t, mp)
                on_r = plan_r[:, t % 5]
                ring.command["red"] = lang.read(on_r)
                ring.command["blue"] = lang.read(on_b)
                ring.contacts = []
                ring.tick()
                steady.see(("red",))
                stand_ok &= (ring.world("red")[0][:, 2] >= 0.4 * SIZE)
            disp = (ring.world("red")[0][:, :2] - p0[:, :2]).norm(dim=-1).median().item() * 100
            rep = steady.report()
            out["cold_book"][bname][mv] = {
                "disp12_cm": round(disp, 1),
                "flat_feet": rep["both_feet_planted"],
                "stand": round(stand_ok.float().mean().item(), 3),
                "jerk": rep["joint_jerk_rad_s2"],
            }
        for mv in ("jab_head", "cross_head"):
            hi = 0 if mv == "jab_head" else 1
            init_at(f_ring)
            on_r = lang.write(move_lang.commands(m, f_ring, lk["G"]))
            on_b = on_r.clone()
            m_t = torch.full((N,), am.index(mv), dtype=torch.long, device=dev)
            mp, _ = sk.p(on_r, m_t)
            plan_r = sk.chunk(on_r, m_t, mp)
            hx_l, spd_l = [], []
            for t in range(10):
                ring.command["red"] = lang.read(plan_r[:, t])
                ring.command["blue"] = lang.read(on_b)
                ring.contacts = []
                ring.tick()
                pw, Rw = ring.world("red")[:2]
                wp, wv = ring.limbs_now("red")
                Ht = _yaw(_heading(Rw)).transpose(-1, -2)
                hx_l.append(mv3(Ht, wp[:, hi] - pw)[:, 0])
                spd_l.append(wv[:, hi].norm(dim=-1))
            out["cold_book"][bname][mv] = {
                "hx_02s_cm": round(torch.stack(hx_l, 1).amax(1).median().item() * 100, 1),
                "spd_02s": round(torch.stack(spd_l, 1).amax(1).median().item(), 2),
            }

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
