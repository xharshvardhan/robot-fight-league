"""Session 33 Stage 0 Diagnostic:
  (0) Verify analytical GPU MuJoCo Jacobian in StrikeIKHook matches mujoco.mj_jacBody to <1e-4!
  (1) Audit existing skill_v10_22m_gmm1.pt & skill_v9_16m_peak.pt vs skill_v4.pt on punch speed/snap/dwell.
  (2) Check 0A (Zero-RL SharpPunchBook on frozen sp_v31a_h2v2d_s2): un-blurred move_v1 punch retrieval.
  (3) Check 0B (Zero-RL StrikeIKHook on frozen sp_v31a_h2v2d_s2): analytical Jacobian-IK aiming + chin snap-back
      across 3 clean settings (soft, med, strong), measuring causal gain_y/z, live <25cm, punch quality,
      jerk, flat_feet, falls, and 128-bout H2H vs frozen v15b_h2v1!
  (4) Bonus Check 0C: SharpPunch + best Jacobian-IK together (preview of incremental synergy).

Run (~5-7 min on A100):
  PYTHONPATH=src:tools_s ROBOT=h2 SEE=1 VIEW=140 MUJOCO_GL=egl python tools_s/diag_s33_stage0.py
"""
import json
import math
import os
import re

import mujoco
import numpy as np
import torch

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Steady
from diag_punch_aiming import get_target_body_ids, reset_pair, test_causal_target_shift, test_live_fight_aiming
from diag_s32_punch_stack import PUNCH_MOVES, run_layer_clip_audit
from ik_aim import StrikeIKHook, parse_ik_cfg
from label_moves import H, MOVE_ID_22, label_motion_lib
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from ring import CLOSE_LO, SIZE, STRIKE_V, STRIKER, Ring, _heading, _wrap, _yaw
from sharp_punch import SharpPunchBook
from skill_vocab import load_skill_vocab


@torch.no_grad()
def verify_jacobian_vs_mujoco(ring, ik_hook):
    """Cross-check StrikeIKHook.compute_jacobian() on env 0 against CPU mujoco.mj_jacBody!"""
    mj = ring.sim.mj_model
    d_cpu = mujoco.MjData(mj)
    d_cpu.qpos[:] = ring.sim.data.qpos[0].cpu().numpy()
    mujoco.mj_forward(mj, d_cpu)
    wp, _ = ring.limbs_now("red")
    errs = {}
    for hi, nm in ((0, "left_wrist"), (1, "right_wrist")):
        J_gpu = ik_hook.compute_jacobian(hi, wp[:, hi])[0].cpu().numpy()  # [3, K]
        bname = ring.scene["red"].body_names[ring.limb_ids[hi]]
        bid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid < 0:
            bid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_BODY, f"red/{bname.split('/')[-1]}")
        jacp = np.zeros((3, mj.nv))
        mujoco.mj_jacBody(mj, d_cpu, jacp, None, bid)
        cols = []
        for j_idx in ik_hook.chain_j[hi].tolist():
            jid = ik_hook.mj_jids[j_idx]
            dof = int(mj.jnt_dofadr[jid])
            cols.append(jacp[:, dof])
        J_cpu = np.stack(cols, axis=1)
        errs[nm] = {
            "chain": ik_hook.chain_names[hi],
            "max_abs_err": round(float(np.abs(J_gpu - J_cpu).max()), 6),
            "mean_abs_err": round(float(np.abs(J_gpu - J_cpu).mean()), 6),
        }
    return errs


@torch.no_grad()
def eval_live_h2h_and_pq(ring, lang, lk, planner_path, foe_path, sharp_book=None, ik_cfg_str="", bouts=128, seconds=9.0):
    """Run 128-bout fair H2H + punch quality + steadiness + aiming vs frozen foe on h2_v1."""
    dev, N, T = ring.dev, bouts, int(seconds * 50)
    m = ring.motion
    bn = [x.split("/")[-1] for x in ring.scene["red"].body_names]
    torso_idx = bn.index("torso_link")
    head_b_idx, _ = get_target_body_ids(ring, "blue")
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone = torch.tensor([bool(re.search("head|d435|mid360|torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)

    torch.manual_seed(0)
    g_r = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    g_b = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    r = SIZE * (0.8 + 0.9 * torch.rand(N, device=dev))
    th = math.radians(40.0) * (2 * torch.rand(N, device=dev) - 1)
    wild = torch.rand(N, device=dev) < 0.25
    r = torch.where(wild, SIZE * (0.6 + 0.4 * torch.rand(N, device=dev)), r)
    turn = lambda: torch.where(wild, math.radians(130), math.radians(30)) * (2 * torch.rand(N, device=dev) - 1)
    hd_r = turn() * wild
    xy_b, hd_b = torch.stack((r * torch.cos(th), r * torch.sin(th)), -1), th + math.pi + turn()
    xy_r = torch.zeros(N, 2, device=dev)
    odd = (torch.arange(N, device=dev) % 2 == 1)
    xy_r, xy_b = torch.where(odd[:, None], xy_b, xy_r), torch.where(odd[:, None], xy_r, xy_b)
    hd_r, hd_b = torch.where(odd, hd_b, hd_r), torch.where(odd, hd_r, hd_b)
    reset_pair(ring, g_r, g_b, xy_r, hd_r, xy_b, hd_b)

    net_r, ck_r = load_planner(planner_path, dev)
    sk_r, sck_r = load_skill_vocab(ck_r["skill"], dev)
    ik_hook = None
    ring.residual.clear()
    if ik_cfg_str:
        ik_hook = StrikeIKHook(ring, "red", sck_r["active_moves"], **parse_ik_cfg(ik_cfg_str))
        ring.residual["red"] = ik_hook
    red = PlannerDriver(
        net_r, ck_r, sk_r, sck_r, ring, "red", lang,
        lang.write(move_lang.commands(m, g_r, lk["G"])),
        delay=1, tau=0.8, u_clip=1.5, sample=True,
        strike_aim=ik_hook, sharp_book=sharp_book,
    )

    net_b, ck_b = load_planner(foe_path, dev)
    sk_b, sck_b = load_skill_vocab(ck_b["skill"], dev)
    blue = PlannerDriver(
        net_b, ck_b, sk_b, sck_b, ring, "blue", lang,
        lang.write(move_lang.commands(m, g_b, lk["G"])),
        delay=1, tau=0.8, u_clip=1.5, sample=True,
    )

    steady = Steady(ring)
    total_r, total_b = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    ever_r = torch.zeros(N, dtype=torch.bool, device=dev)
    hp_l, hv_l, th_l, mv_l = [], [], [], []
    am = sck_r["active_moves"]
    for _ in range(T):
        red.step()
        blue.step()
        ring.contacts = []
        ring.tick()
        steady.see(("red",))
        if ring.contacts:
            call = torch.cat(ring.contacts)
            call = call[striker[call[:, 6].long()] & zone[call[:, 3].long()]]
            for tot, hs in ((total_r, 1), (total_b, 0)):
                c = call[call[:, 5] == hs]
                if len(c):
                    sc = ((c[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * c[:, 0]
                    tot.index_add_(0, c[:, 4].long(), sc)
                    if hs == 1 and ik_hook is not None:
                        ik_hook.mark_hit(c[sc > 0.5, 4].long())
        pr, Rr = ring.world("red")[:2]
        ever_r |= (pr[:, 2] < 0.4 * SIZE)
        wp, wv = ring.limbs_now("red")
        Ht = _yaw(_heading(Rr)).transpose(-1, -2)
        hp_l.append(mv3(Ht[:, None], wp[:, :2] - pr[:, None]))
        hv_l.append(mv3(Ht[:, None], wv[:, :2]))
        tgt_h = ring.scene["blue"].data.body_link_pos_w[:, head_b_idx]
        th_l.append(mv3(Ht, tgt_h - pr))
        mv_l.append(red.m_prev.clone())
    ring.command.clear()
    ring.residual.clear()

    hp_t = torch.stack(hp_l, 0)
    hv_t = torch.stack(hv_l, 0)
    th_t = torch.stack(th_l, 0)
    spd_pk, ret_ms, ret_ok, dwell_ms, d_head = [], [], [], [], []
    left_p, right_p = 0, 0
    for n in range(N):
        for h in range(2):
            v = hv_t[:, n, h, 0]
            cross = ((v[1:] > 1.8) & (v[:-1] <= 1.8)).nonzero(as_tuple=False).squeeze(-1) + 1
            last_t = -20
            for t0 in cross.tolist():
                if t0 - last_t < 15 or t0 + 25 >= T:
                    continue
                last_t = t0
                tp = t0 + int(hp_t[t0:t0 + 15, n, h, 0].argmax().item())
                if h == 0:
                    left_p += 1
                else:
                    right_p += 1
                spd_pk.append(float(hv_t[t0:t0 + 15, n, h].norm(dim=-1).max().item()))
                d_head.append(float((hp_t[tp, n, h] - th_t[tp, n]).norm().item()))
                x_base = float(hp_t[max(0, t0 - 2), n, h, 0].item())
                x_pk = float(hp_t[tp, n, h, 0].item())
                dx = max(0.10, x_pk - x_base)
                post = hp_t[tp:min(T, tp + 18), n, h, 0]
                hit = (post <= x_base + 0.50 * dx).nonzero(as_tuple=False)
                if len(hit):
                    ret_ms.append(int(hit[0].item()) * 20.0)
                    ret_ok.append(1.0)
                else:
                    ret_ms.append(360.0)
                    ret_ok.append(0.0)
                w_ext = hp_t[max(0, t0):min(T, tp + 20), n, h, 0]
                dwell_ms.append(int((w_ext >= 0.35).sum().item()) * 20.0)

    med = lambda xs: round(float(torch.tensor(xs, dtype=torch.float32).median().item()), 2) if xs else 0.0
    st = steady.report()
    return {
        "landed": round(float(total_r.mean().item()), 1),
        "taken": round(float(total_b.mean().item()), 1),
        "net": round(float((total_r - total_b).mean().item()), 1),
        "win_rate": round(float((total_r > total_b).float().mean().item()), 3),
        "white_down": round(float(ever_r.float().mean().item()), 3),
        "jerk": st["joint_jerk_rad_s2"],
        "flat_feet": st["both_feet_planted"],
        "lean_deg": st["lean_deg"],
        "punches_per_bout": round((left_p + right_p) / N, 2),
        "left_share": round(left_p / max(1, left_p + right_p), 3),
        "within_25cm_vs_v15b": round(sum(1 for x in d_head if x < 0.25) / max(1, len(d_head)), 3),
        "med_d_head_cm": round(med(d_head) * 100, 1),
        "spd_peak_m_s": med(spd_pk),
        "ext_dwell_ms": med(dwell_ms),
        "retract_ms": med(ret_ms),
        "retract_pct": round(sum(ret_ok) / max(1, len(ret_ok)), 3),
    }


def main():
    dev, N = "cuda:0", 128
    lang, lk = move_lang.load("logs/move_v1.pt", dev)
    ring = Ring(N, "logs/h2_v2d_ar18/ckpt_002500.pt", "data/box_h2", dev, ckpt_blue="logs/h2_v1/ckpt_008000.pt")
    ring.reset = lambda i: None
    m = ring.motion
    allf = torch.arange(m.root_p.shape[0], device=dev)
    raw22 = label_motion_lib(m, ring.limbs, h=H, extended=True)
    left = m.clip_end[m.clip_id] - allf
    cstart = m.clip_start[m.clip_id]
    prev5 = torch.maximum(allf - 5, cstart)
    valid = (left > 45) & (raw22 >= 0) & (m.root_p[:, 2] > 0.65 * SIZE)
    is_onset = (raw22 >= 0) & (raw22 != raw22[prev5])
    pools = {}
    for mv in PUNCH_MOVES:
        op = allf[valid & (raw22 == MOVE_ID_22[mv]) & is_onset]
        pools[mv] = op if len(op) >= 32 else allf[valid & (raw22 == MOVE_ID_22[mv])]
    guard_pool = allf[valid & (raw22 == MOVE_ID_22["bounce_guard"])]

    rep = {}

    # (0) Verify GPU analytical Jacobian against CPU mujoco.mj_jacBody
    sk4, sck4 = load_skill_vocab("logs/skill_v4.pt", dev)
    ik_test = StrikeIKHook(ring, "red", sck4["active_moves"], **parse_ik_cfg("med"))
    rep["step0_jacobian_verify"] = verify_jacobian_vs_mujoco(ring, ik_test)
    print("STEP0_JAC:", json.dumps(rep["step0_jacobian_verify"]), flush=True)

    # (1) Audit existing skill books (skill_v10_22m_gmm1, skill_v9_16m_peak) vs skill_v4
    rep["step1_existing_books"] = {}
    for bpath in ("logs/skill_v4.pt", "logs/skill_v9_16m_peak.pt", "logs/skill_v10_22m_gmm1.pt"):
        if os.path.exists(bpath):
            skb, sckb = load_skill_vocab(bpath, dev)
            rep["step1_existing_books"][os.path.basename(bpath)] = run_layer_clip_audit(
                ring, lang, lk, skb, sckb, pools, guard_pool, mode="skill_hold_to_guard", hold_ticks=10
            )
    print("STEP1_BOOKS:", json.dumps(rep["step1_existing_books"]), flush=True)

    base_p = "logs/planner_sp_v31a_h2v2d_s2.pt"
    foe_v15 = "logs/planner_sp_v15b_jerk28w2.pt"
    foe_v7a = {"kind": "planner", "path": "logs/planner_sp_v7a_guard.pt"}

    # Baseline frozen sp_v31a_h2v2d_s2
    rep["base_v31a_s2_h2h"] = eval_live_h2h_and_pq(ring, lang, lk, base_p, foe_v15)
    print("BASE_S2:", json.dumps(rep["base_v31a_s2_h2h"]), flush=True)

    # (2) Check 0A: SharpPunchBook (un-blurred move_v1 punches ONLY) on frozen sp_v31a_h2v2d_s2
    rep["check0A_sharp_punch"] = {}
    for tag, pa, bt in (("raw_onset_b3", False, 3), ("peak8_b3", True, 3), ("peak8_b2", True, 2)):
        sb = SharpPunchBook(ring, lk, sck4["active_moves"], blend_ticks=bt, peak_align=pa, target_peak_tick=8)
        r_h2h = eval_live_h2h_and_pq(ring, lang, lk, base_p, foe_v15, sharp_book=sb)
        rep["check0A_sharp_punch"][tag] = {"counts": sb.counts, "h2h": r_h2h}
        print(f"CHECK0A_{tag}:", json.dumps(r_h2h), flush=True)

    # (3) Check 0B: Analytical MuJoCo Jacobian-IK Aiming + Chin Snap-Back on frozen sp_v31a_h2v2d_s2
    rep["check0B_ik_aim"] = {}
    for preset in ("soft", "med", "strong"):
        r_h2h = eval_live_h2h_and_pq(ring, lang, lk, base_p, foe_v15, ik_cfg_str=preset)
        r_aim = test_live_fight_aiming(ring, lang, lk, {"kind": "planner", "path": base_p, "u_clip": 1.8, "ik_aim": preset}, foe_v7a, bouts=128)
        r_caus = test_causal_target_shift(ring, lang, lk, base_p, bouts=128, ik_aim_spec=preset)
        gains = {mv: (r_caus[mv]["within_move_gain_y"], r_caus[mv]["within_move_gain_z"]) for mv in r_caus}
        rep["check0B_ik_aim"][preset] = {"h2h": r_h2h, "live_v7a_25cm": r_aim["within_25cm_head_pct"], "live_v7a_conn": r_aim["connect_pct"], "live_v7a_med_d": r_aim["dist_to_head_m"]["med"], "causal_gains_yz": gains}
        print(f"CHECK0B_{preset}:", json.dumps(rep["check0B_ik_aim"][preset]), flush=True)

    # (4) Preview Check 0C: SharpPunch (peak8_b3) + Jacobian-IK (med) together
    sb_best = SharpPunchBook(ring, lk, sck4["active_moves"], blend_ticks=3, peak_align=True, target_peak_tick=8)
    r_combo_h2h = eval_live_h2h_and_pq(ring, lang, lk, base_p, foe_v15, sharp_book=sb_best, ik_cfg_str="med")
    r_combo_aim = test_live_fight_aiming(ring, lang, lk, {"kind": "planner", "path": base_p, "u_clip": 1.8, "ik_aim": "med", "sharp_punch": "peak8_b3"}, foe_v7a, bouts=128)
    rep["check0C_sharp_plus_ik_med"] = {"h2h": r_combo_h2h, "live_v7a_25cm": r_combo_aim["within_25cm_head_pct"], "live_v7a_conn": r_combo_aim["connect_pct"]}
    print("CHECK0C_COMBO:", json.dumps(rep["check0C_sharp_plus_ik_med"]), flush=True)

    print("FULL_S33_STAGE0_JSON_START", flush=True)
    print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
