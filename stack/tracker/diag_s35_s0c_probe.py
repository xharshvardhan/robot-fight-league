"""Session 35 Stage 0C: Fast Verification of Hardened Wave-Free IK (clean_q12/q15) & Fair Guard-Aware Move Routing.

Tests strictly zero-RL on frozen sp_v31a_s2 (flat 0.72-0.77, jerk 30.4-34.8) and sp_v31a_s0 (jerk 26-34):
  1. clean_q12 (Fix 1 ALONE: hardened integral guard tuck + overhead ceiling + reach gate 1.05m + retract_start=10)
  2. clean_q15 (slightly stronger drive)
  3. clean_q12 + guard_route=body_hook (Fix 2: fair VIEW=140 + 0.10s delayed high-guard -> real skill_v4 cross_body / rear_hook)
  4. clean_q15 + guard_route=body_hook

Checks v15b_h2v1, circle, best + exact 128-bout causal target shift!
Run (~4 min on A100):
  PYTHONPATH=src:tools_s ROBOT=h2 SEE=1 VIEW=140 ROCK=0 BM_CONTACT_Z=0.065 MUJOCO_GL=egl \
    python tools_s/diag_s35_s0c_probe.py
"""
import json
import math
import re

import numpy as np
import torch

import move_lang
from blinkmimic.rotations import mv3
from brain import Driver, Pilot, Steady, hint_of, load_brain
from diag_punch_aiming import reset_pair, test_causal_target_shift
from ik_aim import StrikeIKHook, parse_ik_cfg
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from ring import CLOSE_LO, SIZE, STRIKE_V, STRIKER, Ring, _heading, _yaw
from skill_vocab import load_skill_vocab


@torch.no_grad()
def eval_variant(ring, lang, lk, planner_path, ik_spec, guard_route, foe_path, foe_kind, bouts=128, seconds=9.0):
    dev, N, T = ring.dev, bouts, int(seconds * 50)
    m = ring.motion
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    head_mask = torch.tensor([bool(re.search("head|d435|mid360", x)) for x in parts], device=dev)
    body_mask = torch.tensor([bool(re.search("torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    arm_mask = torch.tensor([bool(re.search("shoulder|elbow|wrist|hand|arm", x)) for x in parts], device=dev)
    zone = head_mask | body_mask
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)

    bn_r = [x.split("/")[-1] for x in ring.scene["red"].body_names]
    head_r_idx = bn_r.index(next(b for b in bn_r if b in ("head_yaw_link", "head_link")))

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
    moves = list(sck_r["active_moves"])
    ring.residual.clear()
    ik_hook = None
    if ik_spec:
        ik_hook = StrikeIKHook(ring, "red", moves, **parse_ik_cfg(ik_spec))
        ring.residual["red"] = ik_hook
    red = PlannerDriver(
        net_r, ck_r, sk_r, sck_r, ring, "red", lang,
        lang.write(move_lang.commands(m, g_r, lk["G"])),
        delay=1, tau=0.8, u_clip=1.5, sample=True,
        strike_aim=ik_hook, guard_route=guard_route,
    )
    z_b = lang.write(move_lang.commands(m, g_b, lk["G"]))
    if foe_kind == "planner":
        net_b, ck_b = load_planner(foe_path, dev)
        sk_b, sck_b = load_skill_vocab(ck_b["skill"], dev)
        blue = PlannerDriver(net_b, ck_b, sk_b, sck_b, ring, "blue", lang, z_b, delay=1, tau=0.8, u_clip=1.5, sample=True)
    else:
        fnet, _ = load_brain(foe_path, dev)
        fnet.eval()
        blue = Driver(fnet, ring, "blue", lang, z_b, hint_of(m, ring.graph["track"], g_b, fnet.k) if isinstance(fnet, Pilot) else None, delay=5, sample=False)

    steady = Steady(ring)
    tot_r, tot_b = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    ever_r = torch.zeros(N, dtype=torch.bool, device=dev)
    head_s = body_s = arm_s = 0.0
    head_n = body_n = arm_n = 0.0
    l_head = l_brow = r_head = 0.0
    drawn = None
    ext_hist = torch.zeros(T, N, 2, device=dev)
    spd_hist = torch.zeros(T, N, 2, device=dev)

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
        steady.see(("red",))

        pw_r, Rw_r = ring.world("red")[:2]
        ever_r |= (pw_r[:, 2] < 0.4 * SIZE)
        wp_r, wv_r = ring.limbs_now("red")
        head_r_w = ring.scene["red"].data.body_link_pos_w[:, head_r_idx]
        l_head += float((wp_r[:, 0, 2] > head_r_w[:, 2]).sum().item())
        l_brow += float((wp_r[:, 0, 2] > head_r_w[:, 2] - 0.05).sum().item())
        r_head += float((wp_r[:, 1, 2] > head_r_w[:, 2]).sum().item())

        Ht = _yaw(_heading(Rw_r)).transpose(-1, -2)
        f_rel = mv3(Ht[:, None], wp_r[:, :2] - pw_r[:, None, :])
        ext_hist[t] = f_rel[:, :, 0]
        spd_hist[t] = wv_r[:, :2].norm(dim=-1)

        if ring.contacts:
            call = torch.cat(ring.contacts)
            cw = call[(call[:, 5] == 1) & striker[call[:, 6].long()]]
            if len(cw):
                sc = ((cw[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * cw[:, 0]
                zi = cw[:, 3].long()
                mh, mb, ma = head_mask[zi], body_mask[zi], arm_mask[zi]
                head_s += float(sc[mh].sum().item())
                body_s += float(sc[mb].sum().item())
                arm_s += float(sc[ma].sum().item())
                head_n += float((mh & (cw[:, 0] > 0.5)).sum().item())
                body_n += float((mb & (cw[:, 0] > 0.5)).sum().item())
                arm_n += float((ma & (cw[:, 0] > 0.5)).sum().item())
                tot_r.index_add_(0, cw[zone[zi], 4].long(), sc[zone[zi]])
                if ik_hook is not None:
                    ik_hook.mark_hit(cw[zone[zi] & (sc > 0.5), 4].long())
            cb = call[(call[:, 5] == 0) & striker[call[:, 6].long()] & zone[call[:, 3].long()]]
            if len(cb):
                scb = ((cb[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * cb[:, 0]
                tot_b.index_add_(0, cb[:, 4].long(), scb)

    ring.command.clear()
    ring.residual.clear()
    st = steady.report()
    spds, dwells, rets = [], [], []
    eh, sh = ext_hist.cpu().numpy(), spd_hist.cpu().numpy()
    for bi in range(N):
        for hi in range(2):
            e, s = eh[:, bi, hi], sh[:, bi, hi]
            t = 5
            while t < T - 20:
                if e[t] > 0.40 and e[t] >= e[t - 1] and e[t] >= e[t + 1]:
                    w0, w1 = max(0, t - 12), min(T, t + 25)
                    spds.append(float(s[w0:t + 3].max()))
                    a = t
                    while a > w0 and e[a] > 0.36:
                        a -= 1
                    b = t
                    while b < w1 - 1 and e[b] > 0.36:
                        b += 1
                    dwells.append((b - a) * 20.0)
                    c = t
                    while c < w1 and e[c] >= 0.30:
                        c += 1
                    if c < w1:
                        rets.append((c - t) * 20.0)
                    t += 15
                else:
                    t += 1

    mc = red.move_cnt.cpu().numpy()
    mc_tot = max(1.0, float(mc.sum()))
    top_p = {moves[i]: round(float(mc[i] / mc_tot), 3) for i in range(len(moves)) if moves[i] in ("jab_head", "cross_head", "cross_body", "rear_hook", "lead_hook", "rear_uppercut")}
    tot_t = float(N * T)
    tot_c = max(1.0, head_n + body_n + arm_n)
    return {
        "net": round(float((tot_r - tot_b).mean().item()), 1),
        "landed": round(float(tot_r.mean().item()), 1),
        "taken": round(float(tot_b.mean().item()), 1),
        "win": round(float((tot_r > tot_b).float().mean().item()), 3),
        "down": round(float(ever_r.float().mean().item()), 3),
        "jerk": st["joint_jerk_rad_s2"],
        "flat": st["both_feet_planted"],
        "lean": st["lean_deg"],
        "L_head_pct": round(100.0 * l_head / tot_t, 2),
        "L_brow_pct": round(100.0 * l_brow / tot_t, 2),
        "R_head_pct": round(100.0 * r_head / tot_t, 2),
        "head_Ns": round(head_s / N, 2),
        "body_Ns": round(body_s / N, 2),
        "arm_blk_pct": round(100.0 * arm_n / tot_c, 1),
        "spd_med": round(float(np.median(spds)), 2) if spds else 0.0,
        "dwell_ms": round(float(np.median(dwells)), 0) if dwells else 0.0,
        "ret_ms": round(float(np.median(rets)), 0) if rets else 0.0,
        "punches": top_p,
    }


def main():
    dev = "cuda:0"
    lang, lk = move_lang.load("logs/move_v1.pt", dev)
    ring = Ring(128, "logs/h2_v2d_ar18/ckpt_002500.pt", "data/box_h2", dev, ckpt_blue="logs/h2_v1/ckpt_008000.pt")
    ring.reset = lambda i: None

    cases = [
        ("s2_clean_q12",      "logs/planner_sp_v31a_h2v2d_s2.pt",   "clean_q12", ""),
        ("s2_clean_q15",      "logs/planner_sp_v31a_h2v2d_s2.pt",   "clean_q15", ""),
        ("s2_q12_bodyhook",   "logs/planner_sp_v31a_h2v2d_s2.pt",   "clean_q12", "body_hook"),
        ("s2_q15_bodyhook",   "logs/planner_sp_v31a_h2v2d_s2.pt",   "clean_q15", "body_hook"),
        ("s0_clean_q15",      "logs/planner_sp_v31a_h2v2d_v15b.pt", "clean_q15", ""),
        ("s0_q15_bodyhook",   "logs/planner_sp_v31a_h2v2d_v15b.pt", "clean_q15", "body_hook"),
    ]
    foes = [
        ("v15b",   "logs/planner_sp_v15b_jerk28w2.pt", "planner"),
        ("circle", "logs/circle/pilot_0060.pt",        "pilot"),
        ("best",   "logs/view3/pilot_0150.pt",         "pilot"),
    ]
    for tag, bp, ik, gr in cases:
        row = {fnm: eval_variant(ring, lang, lk, bp, ik, gr, fp, fk, bouts=128) for fnm, fp, fk in foes}
        print(f"S0C_{tag}:", json.dumps(row), flush=True)

    for tag, bp, ik in (("s2_clean_q12", "logs/planner_sp_v31a_h2v2d_s2.pt", "clean_q12"),
                        ("s2_clean_q15", "logs/planner_sp_v31a_h2v2d_s2.pt", "clean_q15"),
                        ("s0_clean_q15", "logs/planner_sp_v31a_h2v2d_v15b.pt", "clean_q15")):
        cs = test_causal_target_shift(ring, lang, lk, bp, bouts=128, ik_aim_spec=ik)
        summ = {m: {"gy": cs[m]["within_move_gain_y"], "gz": cs[m]["within_move_gain_z"], "fz": cs[m]["center"]["fist_peak_xyz"][2], "hz": cs[m]["center"]["target_head_xyz"][2]} for m in cs}
        print(f"CAUSAL_{tag}:", json.dumps(summ), flush=True)
    print("READY_S35_S0C", flush=True)


if __name__ == "__main__":
    main()
