"""Session 52 Fixed Failure-Case Stress Test Suite (failure_suite.py).

Deterministic 4-scenario regression battery (rules/GAP_AUDIT_2026-11-25.md) run on every future
fighter against a frozen h2_v1 opponent (VIEW=140, SEE=1, ROCK=0, BM_CONTACT_Z=0.065, seed=777):
  1. CLINCH_SMOTHER     - start chest-to-chest (0.40*SIZE = 0.54 m); tests tangle exit & balance
  2. OFFLINE_TURNED     - start at 0.85*SIZE with WHITE turned +/-115 deg off-line; tests blind re-orient
  3. BACKED_UP_FAR      - start far apart (1.90*SIZE = 2.57 m); tests controlled closing vs standoff
  4. POST_SLIP_RECOVERY - start at 0.80*SIZE with 18 deg torso lean + 0.9 m/s lateral speed; tests recovery

Also supports optional eval-side --clinch_break (default 0.0 = OFF; e.g. 0.5 separates chest-to-chest
fighters after 0.5 s consecutive clinch, keeping default numbers 100% comparable).
"""
import argparse
import json
import math
import re

import torch

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Steady
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from ring import CLOSE_LO, SIZE, STRIKE_V, STRIKER, Ring
from skill_vocab import load_skill_vocab


SCENARIOS = ("CLINCH_SMOTHER", "OFFLINE_TURNED", "BACKED_UP_FAR", "POST_SLIP_RECOVERY")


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


def rot_x(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    o, one = torch.zeros_like(a), torch.ones_like(a)
    return torch.stack((one, o, o, o, c, -s, o, s, c), -1).reshape(a.shape + (3, 3))


@torch.no_grad()
def run_scenario(ring, lang, lk, pnet, pck, sk, sck, fnet, fck, fsk, fsck,
                 scenario: str, seconds: float, tau: float, u_clip: float,
                 seed: int, clinch_break: float = 0.0):
    dev, N = ring.dev, ring.N
    T = int(seconds * 50)
    m = ring.motion
    ids = torch.arange(N, device=dev)
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone = torch.tensor([bool(re.search("head|d435|mid360|torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    left_mask = torch.tensor(["left" in x for x in parts], device=dev)

    torch.manual_seed(seed + SCENARIOS.index(scenario) * 101)
    g = {s: ring.starts[torch.randint(len(ring.starts), (N,), device=dev)] for s in ("red", "blue")}
    sgn = torch.where(torch.arange(N, device=dev) % 2 == 0, torch.ones(N, device=dev), -torch.ones(N, device=dev))

    xy_r = torch.zeros(N, 2, device=dev)
    hd_r = torch.zeros(N, device=dev)
    extra_R_r = None
    extra_v_r = None

    if scenario == "CLINCH_SMOTHER":
        r = torch.full((N,), 0.40 * SIZE, device=dev)
        xy_b = torch.stack((r, torch.zeros(N, device=dev)), -1)
        hd_b = torch.full((N,), math.pi, device=dev)
    elif scenario == "OFFLINE_TURNED":
        r = torch.full((N,), 0.85 * SIZE, device=dev)
        xy_b = torch.stack((r, torch.zeros(N, device=dev)), -1)
        hd_r = sgn * math.radians(115.0)
        hd_b = torch.full((N,), math.pi, device=dev)
    elif scenario == "BACKED_UP_FAR":
        r = torch.full((N,), 1.90 * SIZE, device=dev)
        xy_b = torch.stack((r, torch.zeros(N, device=dev)), -1)
        hd_b = torch.full((N,), math.pi, device=dev)
    elif scenario == "POST_SLIP_RECOVERY":
        r = torch.full((N,), 0.80 * SIZE, device=dev)
        xy_b = torch.stack((r, torch.zeros(N, device=dev)), -1)
        hd_b = torch.full((N,), math.pi, device=dev)
        extra_R_r = rot_x(sgn * math.radians(18.0))
        extra_v_r = torch.stack((torch.zeros(N, device=dev), sgn * 0.90, torch.zeros(N, device=dev)), -1)
    else:
        raise ValueError(scenario)

    for s, xy, hd in (("red", xy_r, hd_r), ("blue", xy_b, hd_b)):
        ring._anchor(s, ids, g[s], xy, hd)
        p, R, v, w, q, qd = m.ref_state(g[s])
        Rw = ring.Y[s] @ R
        vw = mv3(ring.Y[s], v)
        if s == "red" and extra_R_r is not None:
            Rw = extra_R_r @ Rw
        if s == "red" and extra_v_r is not None:
            vw = vw + extra_v_r
        e = ring.scene[s]
        e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(Rw)), -1))
        e.write_root_link_velocity_to_sim(torch.cat((vw, mv3(ring.Y[s], w)), -1))
        e.write_joint_position_to_sim(q)
        e.write_joint_velocity_to_sim(qd)
        e.set_joint_position_target(q)
    ring.seen.clear()
    ring.in_view.clear()
    ring.sim.forward()
    ring.fresh[:] = True

    z_r = lang.write(move_lang.commands(m, g["red"], lk["G"]))
    z_b = lang.write(move_lang.commands(m, g["blue"], lk["G"]))
    red = PlannerDriver(pnet, pck, sk, sck, ring, "red", lang, z_r, delay=1, tau=tau, u_clip=u_clip, sample=True)
    blue = PlannerDriver(fnet, fck, fsk, fsck, ring, "blue", lang, z_b, delay=1, tau=tau, u_clip=u_clip, sample=True)

    steady = Steady(ring)
    tot_w = torch.zeros(N, device=dev)
    tot_b = torch.zeros(N, device=dev)
    own = torch.zeros(len(parts), device=dev)
    ever = torch.zeros(N, 2, dtype=torch.bool, device=dev)
    floor = torch.zeros(N, 2, device=dev)
    tangled = torch.zeros(N, device=dev)
    f19_sum = 0.0
    clinch_ticks = torch.zeros(N, dtype=torch.long, device=dev)
    clinch_breaks = torch.zeros(N, dtype=torch.long, device=dev)
    cb_thr = int(round(clinch_break * 50)) if clinch_break > 0.0 else 0

    for _ in range(T):
        red.step()
        blue.step()
        ring.contacts = []
        ring.tick()
        steady.see(("red",))
        if ring.contacts:
            call = torch.cat(ring.contacts)
            call = call[striker[call[:, 6].long()] & zone[call[:, 3].long()]]
            mine = call[call[:, 5] == 1]
            if len(mine):
                own.index_add_(0, mine[:, 6].long(), ((mine[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * mine[:, 0])
            for tot, hit_side in ((tot_w, 1), (tot_b, 0)):
                c = call[call[:, 5] == hit_side]
                if len(c):
                    sc = ((c[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * c[:, 0]
                    tot.index_add_(0, c[:, 4].long(), sc)

        pw, pb = ring.world("red")[0], ring.world("blue")[0]
        dn = torch.stack((pw[:, 2] < 0.4 * SIZE, pb[:, 2] < 0.4 * SIZE), -1)
        ever |= dn
        floor += dn.float()
        in_clinch = (pw[:, :2] - pb[:, :2]).norm(dim=-1) < 0.45 * SIZE
        tangled += in_clinch.float()
        f19, _ = flamingo_masks(ring, "red")
        f19_sum += float(f19.float().mean().item())

        if cb_thr > 0:
            clinch_ticks = torch.where(in_clinch, clinch_ticks + 1, torch.zeros_like(clinch_ticks))
            brk = clinch_ticks >= cb_thr
            if brk.any():
                b_ids = torch.nonzero(brk, as_tuple=False).squeeze(-1)
                wr_b, wb_b = ring.world("red"), ring.world("blue")
                d_xy = wb_b[0][b_ids, :2] - wr_b[0][b_ids, :2]
                d_n = d_xy.norm(dim=-1, keepdim=True)
                u_xy = torch.where(d_n > 1e-3, d_xy / d_n.clamp(min=1e-3), torch.tensor([[1.0, 0.0]], device=dev).expand(len(b_ids), -1))
                mid_xy = 0.5 * (wr_b[0][b_ids, :2] + wb_b[0][b_ids, :2])
                sep = 0.5 * 0.95 * SIZE
                for side_s, sgn_s, wb_cur in (("red", -1.0, wr_b), ("blue", 1.0, wb_b)):
                    e_s = ring.scene[side_s]
                    p_new = wb_cur[0][b_ids].clone()
                    p_new[:, :2] = mid_xy + sgn_s * sep * u_xy
                    e_s.write_root_link_pose_to_sim(torch.cat((p_new, mat_to_quat(wb_cur[1][b_ids])), -1), env_ids=b_ids)
                    e_s.write_root_link_velocity_to_sim(torch.zeros(len(b_ids), 6, device=dev), env_ids=b_ids)
                ring.sim.forward()
                clinch_ticks[b_ids] = 0
                clinch_breaks[b_ids] += 1

    ring.command.clear()
    st = steady.report()
    return {
        "scenario": scenario,
        "clinch_break_s": clinch_break,
        "bouts": N,
        "landed": round(float(tot_w.mean().item()), 2),
        "taken": round(float(tot_b.mean().item()), 2),
        "net": round(float((tot_w - tot_b).mean().item()), 2),
        "win_rate": round(float((tot_w > tot_b).float().mean().item()), 3),
        "left_arm": round(float(own[left_mask].sum() / own.sum().clamp(min=1e-6)), 3),
        "white_down_pct": round(float(ever[:, 0].float().mean().item() * 100.0), 2),
        "blue_down_pct": round(float(ever[:, 1].float().mean().item() * 100.0), 2),
        "floor_time": round(float(floor.mean().item() / T), 3),
        "tangled_time": round(float(tangled.mean().item() / T), 3),
        "clinch_breaks": round(float(clinch_breaks.float().mean().item()), 3),
        "jerk": round(float(st["joint_jerk_rad_s2"]), 2),
        "flat_feet": round(float(st["both_feet_planted"]), 3),
        "lean_deg": round(float(st["lean_deg"]), 2),
        "flam19_pct": round(100.0 * f19_sum / T, 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="logs/h2_v1/ckpt_008000.pt")
    ap.add_argument("--ckpt_foe", default="logs/h2_v1/ckpt_008000.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--planner", default="logs/planner_sp_v15b_jerk28w2.pt")
    ap.add_argument("--foe", default="logs/planner_sp_v12b_feet.pt")
    ap.add_argument("--name", default="sp_v15b_jerk28w2")
    ap.add_argument("--foe_name", default="sp_v12b_feet")
    ap.add_argument("--bouts", type=int, default=64)
    ap.add_argument("--seconds", type=float, default=9.0)
    ap.add_argument("--tau", type=float, default=0.85)
    ap.add_argument("--u_clip", type=float, default=1.8)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--clinch_break", type=float, default=0.0, help="default 0.0 OFF; set 0.5 for 0.5 s clinch break")
    ap.add_argument("--also_test_break", action="store_true", help="also verify CLINCH_SMOTHER with --clinch_break 0.5")
    a = ap.parse_args()

    dev = "cuda:0"
    ring = Ring(a.bouts, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt_foe)
    ring.reset = lambda i: None
    lang, lk = move_lang.load(a.lang, dev)
    pnet, pck = load_planner(a.planner, dev)
    sk, sck = load_skill_vocab(pck["skill"], dev)
    fnet, fck = load_planner(a.foe, dev)
    fsk, fsck = load_skill_vocab(fck["skill"], dev)

    rows = []
    for sc in SCENARIOS:
        r = run_scenario(ring, lang, lk, pnet, pck, sk, sck, fnet, fck, fsk, fsck,
                         sc, a.seconds, a.tau, a.u_clip, a.seed, clinch_break=a.clinch_break)
        rows.append(r)
        print("FAIL_CASE:", json.dumps(r), flush=True)

    cb_check = None
    if a.also_test_break and a.clinch_break == 0.0:
        cb_check = run_scenario(ring, lang, lk, pnet, pck, sk, sck, fnet, fck, fsk, fsck,
                                "CLINCH_SMOTHER", a.seconds, a.tau, a.u_clip, a.seed, clinch_break=0.5)
        print("FAIL_CASE_CLINCH_BREAK_05:", json.dumps(cb_check), flush=True)

    summary = {
        "fighter": a.name, "opponent": a.foe_name, "seed": a.seed, "bouts_per_case": a.bouts,
        "clinch_break_s": a.clinch_break,
        "max_down_pct": max(r["white_down_pct"] for r in rows),
        "max_jerk": max(r["jerk"] for r in rows),
        "max_flat_feet": max(r["flat_feet"] for r in rows),
        "mean_net": round(sum(r["net"] for r in rows) / len(rows), 2),
        "cases": rows,
        "clinch_break_05_check": cb_check,
    }
    print("FAILURE_SUITE_JSON:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
