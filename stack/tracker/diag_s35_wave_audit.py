"""Session 35 Stage 0A: Forensic Audit of Overhead Lead-Hand Wave & High-Guard Blocking.

Measures on frozen v15b_h2v1 (VIEW=140 SEE=1 ROCK=0 BM_CONTACT_Z=0.065):
  1. Overhead lead/right hand wave rate across NO_IK vs sync_w20 vs RL+IK:
     - L_above_head: left wrist z > own head_yaw_link z
     - L_above_brow: left wrist z > own head_yaw_link z - 0.05
     - Breakdown by active move m_cur, pelvis distance (<0.90 m vs >=0.90 m),
       and IK state (in_drive, in_retract, off).
  2. Opponent high-guard coverage & contact breakdown:
     - blue_head_covered_pct: % of White strike ticks where Blue's wrists sit near Blue's head
     - White fist contact split: head vs torso/body vs blue_arms/gloves (BLOCKED!)
     - Blue body exposure when high guard is up.
  3. Exact 8-bout film trace (seed=0) at Coach-flagged timestamps to identify exact move & IK state.

Run (~2 min on A100):
  PYTHONPATH=src:tools_s ROBOT=h2 SEE=1 VIEW=140 ROCK=0 BM_CONTACT_Z=0.065 MUJOCO_GL=egl \
    python tools_s/diag_s35_wave_audit.py
"""
import json
import math
import re

import torch

import move_lang
from diag_punch_aiming import reset_pair
from ik_aim import StrikeIKHook, parse_ik_cfg
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from ring import CLOSE_LO, SIZE, STRIKE_V, STRIKER, Ring
from skill_vocab import load_skill_vocab


@torch.no_grad()
def audit_case(ring, lang, lk, planner_path, ik_spec, foe_path, bouts=128, seconds=9.0, seed=0, trace_times=None):
    dev, N, T = ring.dev, bouts, int(seconds * 50)
    m = ring.motion
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    head_mask = torch.tensor([bool(re.search("head|d435|mid360", x)) for x in parts], device=dev)
    body_mask = torch.tensor([bool(re.search("torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    arm_mask = torch.tensor([bool(re.search("shoulder|elbow|wrist|hand|arm", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)

    bn_r = [x.split("/")[-1] for x in ring.scene["red"].body_names]
    bn_b = [x.split("/")[-1] for x in ring.scene["blue"].body_names]
    head_r_idx = bn_r.index(next(b for b in bn_r if b in ("head_yaw_link", "head_link")))
    head_b_idx = bn_b.index(next(b for b in bn_b if b in ("head_yaw_link", "head_link")))
    torso_b_idx = bn_b.index("torso_link")

    torch.manual_seed(seed)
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
    V = len(moves)
    ring.residual.clear()
    shadow_ik = StrikeIKHook(ring, "red", moves, **parse_ik_cfg(ik_spec or "sync_w20"))
    if ik_spec:
        ring.residual["red"] = shadow_ik

    red = PlannerDriver(
        net_r, ck_r, sk_r, sck_r, ring, "red", lang,
        lang.write(move_lang.commands(m, g_r, lk["G"])),
        delay=1, tau=0.8, u_clip=1.5, sample=True,
        strike_aim=shadow_ik,
    )
    net_b, ck_b = load_planner(foe_path, dev)
    sk_b, sck_b = load_skill_vocab(ck_b["skill"], dev)
    blue = PlannerDriver(
        net_b, ck_b, sk_b, sck_b, ring, "blue", lang,
        lang.write(move_lang.commands(m, g_b, lk["G"])),
        delay=1, tau=0.8, u_clip=1.5, sample=True,
    )

    l_head_cnt = 0.0
    l_brow_cnt = 0.0
    r_head_cnt = 0.0
    l_brow_far = 0.0
    l_brow_close = 0.0
    l_brow_ik_drv = 0.0
    l_brow_ik_ret = 0.0
    l_brow_ik_off = 0.0
    l_brow_by_m = torch.zeros(V, device=dev)
    l_head_by_m = torch.zeros(V, device=dev)
    ticks_by_m = torch.zeros(V, device=dev)

    strike_ticks = 0.0
    blue_cov_ticks = 0.0
    blue_body_open_when_cov = 0.0

    c_head_n = c_body_n = c_arm_n = c_oth_n = 0.0
    c_head_s = c_body_s = c_arm_s = 0.0

    traces = []
    trace_map = {}
    if trace_times:
        for b_idx, sec in trace_times:
            trace_map.setdefault(int(round(sec * 50)), []).append(b_idx)

    for t in range(T):
        red.step()
        blue.step()
        if not ik_spec:
            shadow_ik.t_in = (shadow_ik.t_in + 1).clamp(max=shadow_ik.strike_ticks)
        ring.contacts = []
        ring.tick()

        m_now = red.m_prev
        pw_r = ring.world("red")[0]
        pw_b, Rb_b = ring.world("blue")[:2]
        dist_xy = (pw_b[:, :2] - pw_r[:, :2]).norm(dim=-1)
        wp_r, _ = ring.limbs_now("red")
        wp_b, _ = ring.limbs_now("blue")
        head_r_w = ring.scene["red"].data.body_link_pos_w[:, head_r_idx]
        head_b_w = ring.scene["blue"].data.body_link_pos_w[:, head_b_idx]
        chest_b_w = ring.scene["blue"].data.body_link_pos_w[:, torso_b_idx] + 0.05 * Rb_b[:, :, 2]

        lz_rel = wp_r[:, 0, 2] - head_r_w[:, 2]
        rz_rel = wp_r[:, 1, 2] - head_r_w[:, 2]
        l_ab_head = lz_rel > 0.0
        l_ab_brow = lz_rel > -0.05
        r_ab_head = rz_rel > 0.0

        in_drv = (shadow_ik.t_in >= shadow_ik.drive_start) & (shadow_ik.t_in < shadow_ik.retract_start) & (~shadow_ik.hit_done)
        in_ret = (shadow_ik.t_in < shadow_ik.strike_ticks) & ((shadow_ik.t_in >= shadow_ik.retract_start) | shadow_ik.hit_done)
        ik_off = ~(in_drv | in_ret)

        l_head_cnt += float(l_ab_head.sum().item())
        l_brow_cnt += float(l_ab_brow.sum().item())
        r_head_cnt += float(r_ab_head.sum().item())
        l_brow_far += float((l_ab_brow & (dist_xy >= 0.90)).sum().item())
        l_brow_close += float((l_ab_brow & (dist_xy < 0.90)).sum().item())
        l_brow_ik_drv += float((l_ab_brow & in_drv).sum().item())
        l_brow_ik_ret += float((l_ab_brow & in_ret).sum().item())
        l_brow_ik_off += float((l_ab_brow & ik_off).sum().item())

        l_brow_by_m.index_add_(0, m_now, l_ab_brow.float())
        l_head_by_m.index_add_(0, m_now, l_ab_head.float())
        ticks_by_m.index_add_(0, m_now, torch.ones(N, device=dev))

        # High-guard coverage check on White strike ticks
        is_str = shadow_ik.t_in < shadow_ik.strike_ticks
        if is_str.any():
            d_bh = (wp_b[:, :2] - head_b_w[:, None, :]).norm(dim=-1).amin(-1)
            mean_bhz = wp_b[:, :2, 2].mean(-1)
            cov = (d_bh < 0.30) & (mean_bhz > head_b_w[:, 2] - 0.22)
            d_bc = (wp_b[:, :2] - chest_b_w[:, None, :]).norm(dim=-1).amin(-1)
            body_open = d_bc > 0.26
            strike_ticks += float(is_str.sum().item())
            blue_cov_ticks += float((is_str & cov).sum().item())
            blue_body_open_when_cov += float((is_str & cov & body_open).sum().item())

        if ring.contacts:
            call = torch.cat(ring.contacts)
            # White hitting Blue (hit_side == 1), striker hand
            cw = call[(call[:, 5] == 1) & striker[call[:, 6].long()]]
            if len(cw):
                sc = ((cw[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * cw[:, 0]
                zi = cw[:, 3].long()
                mh = head_mask[zi]
                mb = body_mask[zi]
                ma = arm_mask[zi]
                c_head_n += float((mh & (cw[:, 0] > 0.5)).sum().item())
                c_body_n += float((mb & (cw[:, 0] > 0.5)).sum().item())
                c_arm_n += float((ma & (cw[:, 0] > 0.5)).sum().item())
                c_oth_n += float((~(mh | mb | ma) & (cw[:, 0] > 0.5)).sum().item())
                c_head_s += float(sc[mh].sum().item())
                c_body_s += float(sc[mb].sum().item())
                c_arm_s += float(sc[ma].sum().item())
                shadow_ik.mark_hit(cw[(mh | mb) & (sc > 0.5), 4].long())

        if t in trace_map:
            for bi in trace_map[t]:
                if bi < N:
                    sh_w = ring.arms_now("red")[bi, 0]
                    d_sh = float((head_b_w[bi] - sh_w).norm().item())
                    traces.append({
                        "bout": bi + 1, "t_s": round(t / 50.0, 2),
                        "move": moves[int(m_now[bi].item())],
                        "t_in": int(shadow_ik.t_in[bi].item()),
                        "ik_m": moves[int(shadow_ik.active_m[bi].item())],
                        "dist_xy": round(float(dist_xy[bi].item()), 2),
                        "dist_sh": round(d_sh, 2),
                        "lz_minus_head": round(float(lz_rel[bi].item()), 3),
                        "rz_minus_head": round(float(rz_rel[bi].item()), 3),
                        "dq_abs_max": round(float(shadow_ik.dq_prev[bi].abs().max().item()), 3),
                    })

    ring.command.clear()
    ring.residual.clear()

    tot_t = float(N * T)
    by_m = {}
    for i, nm in enumerate(moves):
        cnt = float(ticks_by_m[i].item())
        bh = float(l_brow_by_m[i].item())
        ah = float(l_head_by_m[i].item())
        if bh > 0 or ah > 0:
            by_m[nm] = {
                "share_of_brow": round(bh / max(1.0, l_brow_cnt), 3),
                "brow_rate_in_move": round(bh / max(1.0, cnt), 3),
                "above_head_rate": round(ah / max(1.0, cnt), 3),
                "move_pct": round(cnt / tot_t, 3),
            }
    # Sort by share_of_brow desc
    by_m = dict(sorted(by_m.items(), key=lambda kv: kv[1]["share_of_brow"], reverse=True)[:8])
    tot_c = max(1.0, c_head_n + c_body_n + c_arm_n + c_oth_n)

    out = {
        "L_above_head_pct": round(100.0 * l_head_cnt / tot_t, 2),
        "L_above_brow_pct": round(100.0 * l_brow_cnt / tot_t, 2),
        "R_above_head_pct": round(100.0 * r_head_cnt / tot_t, 2),
        "L_brow_split": {
            "far_ge90cm": round(l_brow_far / max(1.0, l_brow_cnt), 3),
            "close_lt90cm": round(l_brow_close / max(1.0, l_brow_cnt), 3),
            "ik_drive": round(l_brow_ik_drv / max(1.0, l_brow_cnt), 3),
            "ik_retract": round(l_brow_ik_ret / max(1.0, l_brow_cnt), 3),
            "ik_off": round(l_brow_ik_off / max(1.0, l_brow_cnt), 3),
        },
        "L_brow_top_moves": by_m,
        "blue_head_covered_pct": round(100.0 * blue_cov_ticks / max(1.0, strike_ticks), 1),
        "blue_body_open_when_cov_pct": round(100.0 * blue_body_open_when_cov / max(1.0, blue_cov_ticks), 1),
        "white_contacts_pct": {
            "head": round(100.0 * c_head_n / tot_c, 1),
            "body": round(100.0 * c_body_n / tot_c, 1),
            "blue_arms_blocked": round(100.0 * c_arm_n / tot_c, 1),
            "other": round(100.0 * c_oth_n / tot_c, 1),
        },
        "white_scaled_Ns_per_bout": {
            "head": round(c_head_s / N, 2),
            "body": round(c_body_s / N, 2),
            "blue_arms": round(c_arm_s / N, 2),
        },
    }
    if traces:
        out["film_traces"] = traces
    return out


def main():
    dev = "cuda:0"
    lang, lk = move_lang.load("logs/move_v1.pt", dev)
    foe = "logs/planner_sp_v15b_jerk28w2.pt"

    # 1. 128-bout statistical audit
    ring = Ring(128, "logs/h2_v2d_ar18/ckpt_002500.pt", "data/box_h2", dev, ckpt_blue="logs/h2_v1/ckpt_008000.pt")
    ring.reset = lambda i: None
    cases = [
        ("v31a_s0_NO_IK", "logs/planner_sp_v31a_h2v2d_v15b.pt", ""),
        ("zrl_s33_ik_s0", "logs/planner_sp_v31a_h2v2d_v15b.pt", "sync_w20"),
        ("v31a_s2_NO_IK", "logs/planner_sp_v31a_h2v2d_s2.pt",   ""),
        ("zrl_s33_ik_s2", "logs/planner_sp_v31a_h2v2d_s2.pt",   "sync_w20"),
        ("sp_v34a_ik_s0", "logs/planner_sp_v34a_ik_s0.pt",      "sync_w20"),
    ]
    for nm, pp, ik in cases:
        res = audit_case(ring, lang, lk, pp, ik, foe, bouts=128)
        print(f"AUDIT_{nm}:", json.dumps(res), flush=True)

    # 2. Exact 8-bout film-timestamp trace (seed=0)
    del ring
    torch.cuda.empty_cache()
    ring8 = Ring(8, "logs/h2_v2d_ar18/ckpt_002500.pt", "data/box_h2", dev, ckpt_blue="logs/h2_v1/ckpt_008000.pt")
    ring8.reset = lambda i: None
    trace_specs = [
        ("trace_v34a_ik_s0", "logs/planner_sp_v34a_ik_s0.pt", "sync_w20", [(0, 2.4), (0, 2.5), (0, 2.6), (2, 7.9), (4, 3.3), (4, 3.4), (7, 1.2)]),
        ("trace_zrl_s33_s0", "logs/planner_sp_v31a_h2v2d_v15b.pt", "sync_w20", [(0, 6.4), (0, 6.5), (3, 5.8), (4, 8.4), (5, 3.2), (7, 8.3)]),
        ("trace_v31a_s2_noik", "logs/planner_sp_v31a_h2v2d_s2.pt", "", [(0, 5.8), (0, 5.9), (3, 4.6), (4, 1.6), (4, 2.7)]),
    ]
    for nm, pp, ik, tt in trace_specs:
        res = audit_case(ring8, lang, lk, pp, ik, foe, bouts=8, seed=0, trace_times=tt)
        print(f"{nm}:", json.dumps(res["film_traces"]), flush=True)
    print("READY_S35_WAVE_AUDIT", flush=True)


if __name__ == "__main__":
    main()
