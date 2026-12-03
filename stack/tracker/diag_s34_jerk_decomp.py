"""Session 34 Stage 0: Exact Jerk Decomposition Audit (where does sp_v33a_ik's extra jerk live?).

Decomposes joint_jerk_rad_s2 = mean_j(|qd[t] - qd[t-1]| * 50) across:
  1. Joint groups: legs (12), waist_yaw (1), waist_pr (2), left_arm (4), right_arm (4), wrists (6),
     plus active_ik_joints (waist_yaw + active striking arm) vs non_ik_joints.
  2. Strike phase: strike_ticks (IK window t_in < strike_ticks) vs non_strike_ticks (IK inactive).
Evaluates on BOTH held-out 'circle' (where sp_v33a_ik hit 39.75 vs sp_v31a_s2 34.15) and
'vs v15b_h2v1' (where sp_v33a_ik hit 36.54 vs sp_v31a_s2 ~33.5), comparing:
  - sp_v31a_s2 (base, no IK)
  - sp_v33a_ik + sync_w20 (trained IK preset)
  - sp_v33a_ik + sync_soft (frozen quieter IK preset, zero RL)
  - sp_v33a_ik + NO IK (ablation: how much jerk is baked into RL policy itself vs IK hook!)
  - sp_v31a_s0 (base) vs zrl_s33_ik_s0 (sync_w20)

Run (~4 min on A100):
  PYTHONPATH=src:tools_s ROBOT=h2 SEE=1 VIEW=140 ROCK=0 BM_CONTACT_Z=0.065 MUJOCO_GL=egl \
    python tools_s/diag_s34_jerk_decomp.py
"""
import json
import math
import re

import torch

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Driver, Pilot, Steady, hint_of, load_brain
from diag_punch_aiming import reset_pair
from ik_aim import StrikeIKHook, parse_ik_cfg
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from ring import CLOSE_LO, SIZE, STRIKE_V, STRIKER, Ring
from skill_vocab import load_skill_vocab


def joint_group_masks(jnames, dev):
    groups = {
        "legs_12":      [i for i, j in enumerate(jnames) if re.search(r"hip|knee|ankle", j)],
        "waist_yaw_1":  [i for i, j in enumerate(jnames) if j == "waist_yaw_joint"],
        "waist_pr_2":   [i for i, j in enumerate(jnames) if re.search(r"waist_(pitch|roll)", j)],
        "left_arm_4":   [i for i, j in enumerate(jnames) if re.search(r"left_(shoulder|elbow)", j)],
        "right_arm_4":  [i for i, j in enumerate(jnames) if re.search(r"right_(shoulder|elbow)", j)],
        "wrists_6":     [i for i, j in enumerate(jnames) if "wrist" in j],
    }
    return {k: torch.tensor(v, dtype=torch.long, device=dev) for k, v in groups.items()}


@torch.no_grad()
def run_jerk_decomp(ring, lang, lk, planner_path, ik_spec, foe_path, foe_kind, foe_ckpt_same=False, bouts=128, seconds=9.0):
    dev, N, T = ring.dev, bouts, int(seconds * 50)
    m = ring.motion
    jnames = list(ring.robot.joint_names)
    gmasks = joint_group_masks(jnames, dev)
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
    ring.residual.clear()
    ik_hook = None
    # Also track strike window even when ik_spec == "" so strike vs non-strike split is apples-to-apples!
    shadow_ik = StrikeIKHook(ring, "red", sck_r["active_moves"], **parse_ik_cfg(ik_spec or "sync_w20"))
    if ik_spec:
        ik_hook = shadow_ik
        ring.residual["red"] = ik_hook
    red = PlannerDriver(
        net_r, ck_r, sk_r, sck_r, ring, "red", lang,
        lang.write(move_lang.commands(m, g_r, lk["G"])),
        delay=1, tau=0.85, u_clip=1.8, sample=True,
        strike_aim=shadow_ik,
    )

    z_b = lang.write(move_lang.commands(m, g_b, lk["G"]))
    if foe_kind == "planner":
        net_b, ck_b = load_planner(foe_path, dev)
        sk_b, sck_b = load_skill_vocab(ck_b["skill"], dev)
        blue = PlannerDriver(net_b, ck_b, sk_b, sck_b, ring, "blue", lang, z_b, delay=1, tau=0.85, u_clip=1.8, sample=True)
    else:
        fnet, _ = load_brain(foe_path, dev)
        fnet.eval()
        blue = Driver(fnet, ring, "blue", lang, z_b, hint_of(m, ring.graph["track"], g_b, fnet.k) if isinstance(fnet, Pilot) else None, delay=5, sample=False)

    steady = Steady(ring)
    total_r, total_b = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    ever_r = torch.zeros(N, dtype=torch.bool, device=dev)

    prev_qd = None
    sum_all = torch.zeros(ring.J, device=dev)
    sum_str = torch.zeros(ring.J, device=dev)
    sum_non = torch.zeros(ring.J, device=dev)
    cnt_all, cnt_str, cnt_non = 0.0, 0.0, 0.0
    drawn = None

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
        in_str_now = (shadow_ik.t_in < shadow_ik.strike_ticks).float()  # [N]
        if ik_hook is None:
            shadow_ik.t_in = (shadow_ik.t_in + 1).clamp(max=shadow_ik.strike_ticks)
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
                    if hs == 1:
                        shadow_ik.mark_hit(c[sc > 0.5, 4].long())
        pw, _, _, _, _, qd = ring.world("red")
        ever_r |= (pw[:, 2] < 0.4 * SIZE)
        if prev_qd is not None:
            j_per_j = (qd - prev_qd).abs() * 50.0  # [N, J]
            sum_all += j_per_j.sum(0)
            sum_str += (j_per_j * in_str_now[:, None]).sum(0)
            sum_non += (j_per_j * (1.0 - in_str_now[:, None])).sum(0)
            cnt_all += float(N)
            cnt_str += float(in_str_now.sum().item())
            cnt_non += float((1.0 - in_str_now).sum().item())
        prev_qd = qd.clone()
    ring.command.clear()
    ring.residual.clear()

    mean_all = sum_all / max(1.0, cnt_all)
    mean_str = sum_str / max(1.0, cnt_str)
    mean_non = sum_non / max(1.0, cnt_non)
    st = steady.report()

    # Exact additive contribution of each group to the 29-joint average jerk (sums to total jerk!)
    J = float(ring.J)
    contrib = {k: round(float(mean_all[idx].sum().item() / J), 2) for k, idx in gmasks.items()}
    grp_mean = {k: round(float(mean_all[idx].mean().item()), 2) for k, idx in gmasks.items()}
    grp_str = {k: round(float(mean_str[idx].mean().item()), 2) for k, idx in gmasks.items()}
    grp_non = {k: round(float(mean_non[idx].mean().item()), 2) for k, idx in gmasks.items()}
    ik_all_idx = torch.cat((gmasks["waist_yaw_1"], gmasks["left_arm_4"], gmasks["right_arm_4"]))
    non_ik_idx = torch.cat((gmasks["legs_12"], gmasks["waist_pr_2"], gmasks["wrists_6"]))

    return {
        "net": round(float((total_r - total_b).mean().item()), 1),
        "landed": round(float(total_r.mean().item()), 1),
        "taken": round(float(total_b.mean().item()), 1),
        "white_down": round(float(ever_r.float().mean().item()), 3),
        "flat_feet": st["both_feet_planted"],
        "lean_deg": st["lean_deg"],
        "jerk_total": st["joint_jerk_rad_s2"],
        "strike_tick_frac": round(cnt_str / max(1.0, cnt_all), 3),
        "jerk_during_strike": round(float(mean_str.mean().item()), 2),
        "jerk_outside_strike": round(float(mean_non.mean().item()), 2),
        "contrib_ik_9j": round(float(mean_all[ik_all_idx].sum().item() / J), 2),
        "contrib_non_ik_20j": round(float(mean_all[non_ik_idx].sum().item() / J), 2),
        "contrib_by_group": contrib,
        "mean_by_group": grp_mean,
        "strike_mean_by_group": grp_str,
        "non_strike_mean_by_group": grp_non,
    }


def main():
    dev, N = "cuda:0", 128
    lang, lk = move_lang.load("logs/move_v1.pt", dev)
    ring = Ring(N, "logs/h2_v2d_ar18/ckpt_002500.pt", "data/box_h2", dev, ckpt_blue="logs/h2_v1/ckpt_008000.pt")
    ring.reset = lambda i: None

    cases = [
        ("v31a_s2_base",        "logs/planner_sp_v31a_h2v2d_s2.pt",   ""),
        ("v33a_ik_sync_w20",    "logs/planner_sp_v33a_ik_h2v2d.pt",   "sync_w20"),
        ("v33a_ik_sync_soft",   "logs/planner_sp_v33a_ik_h2v2d.pt",   "sync_soft"),
        ("v33a_policy_NO_IK",   "logs/planner_sp_v33a_ik_h2v2d.pt",   ""),
        ("v31a_s0_base",        "logs/planner_sp_v31a_h2v2d_v15b.pt", ""),
        ("zrl_s33_ik_s0",       "logs/planner_sp_v31a_h2v2d_v15b.pt", "sync_w20"),
    ]
    foes = [
        ("v15b_h2v1", "logs/planner_sp_v15b_jerk28w2.pt", "planner"),
        ("circle",    "logs/circle/pilot_0060.pt",        "pilot"),
    ]

    rep = {}
    for fnm, fpath, fkind in foes:
        rep[fnm] = {}
        for nm, ppath, ik in cases:
            row = run_jerk_decomp(ring, lang, lk, ppath, ik, fpath, fkind, bouts=N)
            rep[fnm][nm] = row
            print(f"JERK_{fnm}_{nm}:", json.dumps(row), flush=True)
    print("READY_S34_JERK_DECOMP", flush=True)


if __name__ == "__main__":
    main()
