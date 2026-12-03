"""Diagnostic for Owner Question 2: Are planner punches genuinely aimed at the opponent's head/body,
or replaying canned animations that connect by fluke?

Measures THREE hard physical facts in ~2 minutes on the training machine:
  1. Live-fight punch endpoint accuracy (256 bouts): for every thrown punch, distance from peak fist
     extension to opponent's head & chest (3D, lateral y-error, height z-error, x-shortfall) and hit %,
     comparing full planner (mu_u ON) vs canned replay ablation (mu_u = 0) vs old 50 Hz 'best' (view3).
  2. Controlled causal target-shift test (128 held starts): hold red fighter's exact starting pose fixed
     and displace a stationary opponent across 5 controlled offsets:
       center (0, 0), left (+0.25m), right (-0.25m), low (-0.22m crouch), far (+0.20m).
     Measures:
       (a) Total tracking gain d(fist_y)/d(head_y) and d(fist_z)/d(head_z) (move selection + u-steering)
       (b) Within-move continuous aiming gain (holding discrete move m fixed, does mu_u steer the fist?)
  3. Move Book (SkillVocab) raw reachable aiming cone: sample 64 style codes u ~ N(mp, 1.5*sigma)
     for jab_head, cross_head, lead_hook, rear_hook, rear_uppercut -> measures how wide a (dy, dz)
     spread the Move Book itself can physically reach!

Run:
  PYTHONPATH=src:tools_s ROBOT=h2 SEE=1 VIEW=140 MUJOCO_GL=egl python tools_s/diag_punch_aiming.py \
      --ckpt logs/h2_v1/ckpt_008000.pt --motion_dir data/box_h2 --lang logs/move_v1.pt
"""
import argparse
import json
import math
import re

import torch
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Driver, Pilot, feel, hint_of, load_brain
from ik_aim import StrikeIKHook, parse_ik_cfg
from label_moves import H, MOVE_ID, PUNCH_IDS
from planner_panel import PlannerDriver, build_sharp_book
from planner_pretrain import load_planner
from ring import CLOSE_LO, SIZE, STRIKE_V, STRIKER, Ring, _heading, _yaw
from skill_vocab import EXEC, load_skill_vocab
from strike_aim import StrikeAimHook, load_strike_aim


def get_target_body_ids(ring, side="blue"):
    bn = [n.split("/")[-1] for n in ring.scene[side].body_names]
    head_idx = bn.index(next(b for b in bn if b in ("head_yaw_link", "head_link")))
    torso_idx = bn.index("torso_link")
    return head_idx, torso_idx


def reset_pair(ring, g_r, g_b, xy_r, hd_r, xy_b, hd_b):
    m = ring.motion
    ids = torch.arange(len(g_r), device=ring.dev)
    for s, g, xy, hd in (("red", g_r, xy_r, hd_r), ("blue", g_b, xy_b, hd_b)):
        ring._anchor(s, ids, g, xy, hd)
        p, R, v, w, q, qd = m.ref_state(g)
        e = ring.scene[s]
        e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
        e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
        e.write_joint_position_to_sim(q)
        e.write_joint_velocity_to_sim(qd)
        e.set_joint_position_target(q)
    ring.seen.clear()
    ring.sim.forward()
    ring.fresh[:] = True


@torch.no_grad()
def test_live_fight_aiming(ring, lang, lk, fighter_spec, foe_spec, bouts=128, seconds=9.0):
    """Run live bouts and measure fist-to-head/chest error at peak extension of every thrown punch."""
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
    hd_r = torch.zeros(N, device=dev)
    hd_b = th + math.pi
    reset_pair(ring, g_r, g_b, xy_r, hd_r, xy_b, hd_b)

    def make_driver(spec, side, g_s):
        z0 = lang.write(move_lang.commands(m, g_s, lk["G"]))
        if spec["kind"] == "planner":
            net, ck = load_planner(spec["path"], dev)
            sk, sck = load_skill_vocab(ck["skill"], dev)
            if ck.get("real_clip", ""):
                from real_clip_book import HybridRealSkill, RealClipBook, parse_rcb_spec
                sk = HybridRealSkill(sk, RealClipBook(ring, lk, sck["active_moves"], **parse_rcb_spec(ck["real_clip"])))
            sa_hook = None
            if spec.get("ik_aim"):
                sa_hook = StrikeIKHook(ring, side, sck["active_moves"], **parse_ik_cfg(spec["ik_aim"]))
                ring.residual[side] = sa_hook
            elif spec.get("strike_aim"):
                sa_net, sa_ck = load_strike_aim(spec["strike_aim"], dev)
                sa_hook = StrikeAimHook(
                    ring, side, sck["active_moves"], net=sa_net,
                    delay_50=sa_ck.get("delay_50", 5),
                    leg_scale=sa_ck.get("leg_scale", 0.0),
                    smooth_alpha=sa_ck.get("smooth_alpha", 0.45),
                    strike_ticks=sa_ck.get("strike_ticks", 20),
                    sample=False,
                )
                ring.residual[side] = sa_hook
            sharp_b = build_sharp_book(spec.get("sharp_punch", ""), ring, lk, sck["active_moves"]) if spec.get("sharp_punch") else None
            drv = PlannerDriver(net, ck, sk, sck, ring, side, lang, z0, delay=1, tau=0.85, u_clip=spec.get("u_clip", 1.8), sample=True, strike_aim=sa_hook, sharp_book=sharp_b)
            return drv, "planner"
        else:
            fnet, _ = load_brain(spec["path"], dev)
            fnet.eval()
            drv = Driver(fnet, ring, side, lang, z0, hint_of(m, ring.graph["track"], g_s, fnet.k) if isinstance(fnet, Pilot) else None, delay=5, sample=False)
            return drv, "pilot"

    red, rk = make_driver(fighter_spec, "red", g_r)
    blue, bk = make_driver(foe_spec, "blue", g_b)
    head_idx, torso_idx = get_target_body_ids(ring, "blue")

    # Track per-tick fist positions (world), real MuJoCo head/chest targets (world), forward extension, and contact
    wp_all, tgt_h_all, tgt_c_all, ext_all, spd_all, hit_all = [], [], [], [], [], []
    p0_all, R0_all = [], []
    drawn = None
    for t in range(T):
        if rk == "pilot":
            if t % 100 == 0:
                k = torch.randint(5, (N,), device=dev)
                drawn = torch.stack(((k == 1) | (k == 2), k >= 3, k < 0, k < 0), -1).float()
            red.cmd = drawn
        red.step()
        if bk == "pilot":
            if t % 100 == 0:
                k = torch.randint(5, (N,), device=dev)
                blue.cmd = torch.stack(((k == 1) | (k == 2), k >= 3, k < 0, k < 0), -1).float()
        blue.step()
        ring.contacts = []
        ring.tick()
        pr, Rr = ring.world("red")[:2]
        pb, Rb = ring.world("blue")[:2]
        wp, wv = ring.limbs_now("red")
        Ht = _yaw(_heading(Rr)).transpose(-1, -2)
        hp_loc = mv3(Ht[:, None], wp[:, :2] - pr[:, None])  # [N, 2, 3]
        hv_loc = mv3(Ht[:, None], wv[:, :2])
        bp_w = ring.scene["blue"].data.body_link_pos_w
        tgt_h = bp_w[:, head_idx]                          # real MuJoCo head_yaw_link / head_link
        tgt_c = bp_w[:, torso_idx] + 0.15 * Rb[:, :, 2]    # real chest/sternum center
        ht_loc = mv3(Ht, tgt_h - pr)
        ct_loc = mv3(Ht, tgt_c - pr)
        hit_tick = torch.zeros(N, device=dev)
        if ring.contacts:
            call = torch.cat(ring.contacts)
            call = call[(call[:, 5] == 1) & striker[call[:, 6].long()] & zone[call[:, 3].long()]]
            if len(call):
                sc = ((call[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * call[:, 0]
                hit_tick.index_add_(0, call[:, 4].long(), sc)
        wp_all.append(hp_loc)
        tgt_h_all.append(ht_loc)
        tgt_c_all.append(ct_loc)
        ext_all.append(hp_loc[..., 0])
        spd_all.append(hv_loc[..., 0])
        hit_all.append(hit_tick)
    ring.command.clear()
    ring.residual.clear()

    wp_t = torch.stack(wp_all, 0)      # [T, N, 2, 3]
    th_t = torch.stack(tgt_h_all, 0)   # [T, N, 3]
    tc_t = torch.stack(tgt_c_all, 0)   # [T, N, 3]
    ext_t = torch.stack(ext_all, 0)    # [T, N, 2]
    spd_t = torch.stack(spd_all, 0)    # [T, N, 2]
    hit_t = torch.stack(hit_all, 0)    # [T, N]

    # Detect punch onsets: forward hand speed crosses > 1.8 m/s (with >= 12 tick refractory per hand)
    d3_h, d3_min, dy_h, dz_h, dx_short, rng_t, landed_p = [], [], [], [], [], [], []
    head_y_at_p, fist_y_at_p, head_z_at_p, fist_z_at_p = [], [], [], []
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
                cp = tc_t[tp, n]
                dh = (fp - hp).norm().item()
                dc = (fp - cp).norm().item()
                d3_h.append(dh)
                d3_min.append(min(dh, dc))
                dy_h.append((fp[1] - hp[1]).item())
                dz_h.append((fp[2] - hp[2]).item())
                dx_short.append((hp[0] - fp[0]).item())  # >0 means fist stopped short of head x-plane
                rng_t.append(hp[0].item())
                head_y_at_p.append(hp[1].item())
                fist_y_at_p.append(fp[1].item())
                head_z_at_p.append(hp[2].item())
                fist_z_at_p.append(fp[2].item())
                landed_p.append(1.0 if hit_t[max(0, t0 - 2):min(T, t0 + 18), n].sum().item() > 0.05 else 0.0)

    def stats(xs):
        if not xs:
            return {"n": 0}
        t = torch.tensor(xs)
        return {"mean": round(t.mean().item(), 3), "med": round(t.median().item(), 3), "p25": round(t.quantile(0.25).item(), 3), "p75": round(t.quantile(0.75).item(), 3)}

    def corr(a, b):
        if len(a) < 10:
            return 0.0
        ta, tb = torch.tensor(a), torch.tensor(b)
        ta, tb = ta - ta.mean(), tb - tb.mean()
        return round((ta * tb).sum().item() / (ta.norm().item() * tb.norm().item() + 1e-6), 3)

    return {
        "punches_detected": len(d3_h),
        "punches_per_bout": round(len(d3_h) / N, 2),
        "connect_pct": round(sum(landed_p) / max(1, len(landed_p)), 3),
        "within_10cm_head_pct": round(sum(1 for x in d3_h if x < 0.10) / max(1, len(d3_h)), 3),
        "within_18cm_head_pct": round(sum(1 for x in d3_h if x < 0.18) / max(1, len(d3_h)), 3),
        "within_25cm_head_pct": round(sum(1 for x in d3_h if x < 0.25) / max(1, len(d3_h)), 3),
        "within_25cm_head_or_chest_pct": round(sum(1 for x in d3_min if x < 0.25) / max(1, len(d3_min)), 3),
        "dist_to_head_m": stats(d3_h),
        "dist_to_nearest_zone_m": stats(d3_min),
        "abs_lat_y_err_m": stats([abs(x) for x in dy_h]),
        "height_z_err_m": stats(dz_h),
        "x_shortfall_m": stats(dx_short),
        "opp_range_at_punch_m": stats(rng_t),
        "corr_fist_y_vs_head_y": corr(fist_y_at_p, head_y_at_p),
        "corr_fist_z_vs_head_z": corr(fist_z_at_p, head_z_at_p),
    }


@torch.no_grad()
def test_causal_target_shift(ring, lang, lk, planner_path, bouts=128, strike_aim_path="", ik_aim_spec="", sharp_punch_spec=""):
    """Hold red's exact start pose fixed and displace stationary blue across 5 target positions.
    Measures BOTH (a) full-policy steering and (b) within-move u-head aiming (+ optional 50 Hz StrikeAim/IK residual)!
    """
    dev = ring.dev
    N = bouts
    m = ring.motion
    net, ck = load_planner(planner_path, dev)
    sk, sck = load_skill_vocab(ck["skill"], dev)
    active = sck["active_moves"]
    if ck.get("real_clip", ""):
        from real_clip_book import HybridRealSkill, RealClipBook, parse_rcb_spec
        sk = HybridRealSkill(sk, RealClipBook(ring, lk, active, **parse_rcb_spec(ck["real_clip"])))
    sa_net, sa_ck = load_strike_aim(strike_aim_path, dev) if strike_aim_path else (None, None)
    sharp_b = build_sharp_book(sharp_punch_spec, ring, lk, active) if sharp_punch_spec else None
    torch.manual_seed(42)
    g_r = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    g_b = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    # Find real crouched frames in data/box_h2 for the 'low' target condition!
    z_pel = m.root_p[:, 2]
    low_pool = ((z_pel > 0.55 * SIZE) & (z_pel < 0.78 * SIZE) & (m.clip_end[m.clip_id] - torch.arange(len(z_pel), device=dev) > 30)).nonzero(as_tuple=False).squeeze(-1)
    g_b_low = low_pool[torch.randint(len(low_pool), (N,), device=dev)] if len(low_pool) >= 16 else g_b

    conds = [
        ("center", 0.78 * SIZE, 0.0, g_b),
        ("left_25cm", 0.78 * SIZE, 0.25, g_b),
        ("right_25cm", 0.78 * SIZE, -0.25, g_b),
        ("low_crouch", 0.78 * SIZE, 0.0, g_b_low),
        ("far_95", 0.95 * SIZE, 0.0, g_b),
    ]

    # Part 2A: Within-move continuous aiming (fix move m in {jab_head, cross_head, rear_uppercut}, measure if mu_u moves fist!)
    within = {}
    for mv_name in ("jab_head", "cross_head", "rear_uppercut"):
        if mv_name not in active:
            continue
        mid = active.index(mv_name)
        hand_i = 0 if mv_name.startswith("jab") else 1
        mv_res = {}
        for cname, bx, by, gb_c in conds:
            xy_r = torch.zeros(N, 2, device=dev)
            xy_b = torch.stack((torch.full((N,), bx, device=dev), torch.full((N,), by, device=dev)), -1)
            reset_pair(ring, g_r, gb_c, xy_r, torch.zeros(N, device=dev), xy_b, torch.full((N,), math.pi, device=dev))
            z_r = lang.write(move_lang.commands(m, g_r, lk["G"]))
            z_b = lang.write(move_lang.commands(m, gb_c, lk["G"]))
            cmd_b = lang.read(z_b)
            sa_hook = None
            ring.residual.clear()
            if ik_aim_spec:
                sa_hook = StrikeIKHook(ring, "red", active, **parse_ik_cfg(ik_aim_spec))
                ring.residual["red"] = sa_hook
            elif sa_net is not None:
                sa_hook = StrikeAimHook(
                    ring, "red", active, net=sa_net,
                    delay_50=sa_ck.get("delay_50", 5),
                    leg_scale=sa_ck.get("leg_scale", 0.0),
                    smooth_alpha=sa_ck.get("smooth_alpha", 0.45),
                    strike_ticks=sa_ck.get("strike_ticks", 20),
                    sample=False,
                )
                ring.residual["red"] = sa_hook
            # Warm 3 planner ticks (0.3 s) observing the shifted opponent in guard so transformer & StrikeAim delay queue see target!
            S_h, O_h, Z_h, MP_h = [], [], [], []
            on = z_r.clone()
            mp_prev = torch.zeros(N, dtype=torch.long, device=dev)
            for _ in range(3):
                sf, of = feel(ring, "red")
                S_h.append(sf); O_h.append(of); Z_h.append(on); MP_h.append(mp_prev)
                mp0, _ = sk.p(on, mp_prev)
                ch0 = sk.chunk(on, mp_prev, mp0)
                for sub in range(EXEC):
                    on = ch0[:, sub]
                    ring.command["red"] = lang.read(on)
                    ring.command["blue"] = cmd_b
                    ring.tick()
            # Now ask planner for mu_u given the FIXED move mid!
            sf, of = feel(ring, "red")
            S_h.append(sf); O_h.append(of); Z_h.append(on); MP_h.append(mp_prev)
            St, Ot, Zt, MPt = (torch.stack(h, 1) for h in (S_h, O_h, Z_h, MP_h))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = net.encode(St, Ot, Zt, MPt)[:, -1]
                lm = net.head_m(x).float()
                mc = torch.full((N,), mid, dtype=torch.long, device=dev)
                mu_u = net.predict_u(x, mc).float().clamp(-1.8, 1.8)
            mp_s, lp_s = sk.p(on, mc)
            plan = sk.chunk(on, mc, mp_s + lp_s.exp() * mu_u)
            if sharp_b is not None:
                plan = sharp_b.replace_punches(on, mc, plan)
            if sa_hook is not None:
                sa_hook.notify_decision(mc, torch.ones(N, dtype=torch.bool, device=dev))
            p_start, R_start = ring.world("red")[:2]
            Ht0 = _yaw(_heading(R_start)).transpose(-1, -2)
            head_idx, _ = get_target_body_ids(ring, "blue")
            head_b_loc = mv3(Ht0, ring.scene["blue"].data.body_link_pos_w[:, head_idx] - p_start)

            fp_tr = []
            for t in range(H):
                ring.command["red"] = lang.read(plan[:, t])
                ring.command["blue"] = cmd_b
                ring.tick()
                wp_n = ring.limbs_now("red")[0][:, hand_i]
                fp_tr.append(mv3(Ht0, wp_n - p_start))
            ring.command.clear()
            ring.residual.clear()
            fp_t = torch.stack(fp_tr, 1)  # [N, H, 3]
            tp = fp_t[..., 0].argmax(1)
            fp_peak = fp_t[torch.arange(N, device=dev), tp]
            probs = F.softmax(lm / 0.85, dim=-1)
            mv_res[cname] = {
                "target_head_xyz": [round(head_b_loc[:, j].mean().item(), 3) for j in range(3)],
                "fist_peak_xyz": [round(fp_peak[:, j].mean().item(), 3) for j in range(3)],
                "mu_u_norm": round(mu_u.norm(dim=-1).mean().item(), 3),
                "p_this_move": round(probs[:, mid].mean().item(), 3),
                "p_any_punch": round(probs[:, [i for i, nm in enumerate(active) if MOVE_ID.get(nm, -1) in PUNCH_IDS]].sum(-1).mean().item(), 3),
                "p_left_punch": round(probs[:, [i for i, nm in enumerate(active) if nm.startswith(("jab", "lead"))]].sum(-1).mean().item(), 3),
            }
        # Compute within-move causal gains!
        d_hy = mv_res["left_25cm"]["target_head_xyz"][1] - mv_res["right_25cm"]["target_head_xyz"][1]
        d_fy = mv_res["left_25cm"]["fist_peak_xyz"][1] - mv_res["right_25cm"]["fist_peak_xyz"][1]
        d_hz = mv_res["center"]["target_head_xyz"][2] - mv_res["low_crouch"]["target_head_xyz"][2]
        d_fz = mv_res["center"]["fist_peak_xyz"][2] - mv_res["low_crouch"]["fist_peak_xyz"][2]
        mv_res["within_move_gain_y"] = round(d_fy / (d_hy + 1e-6), 3)
        mv_res["within_move_gain_z"] = round(d_fz / (d_hz + 1e-6), 3)
        within[mv_name] = mv_res
    return within


@torch.no_grad()
def test_move_book_cone(ring, lang, lk, skill_path, bouts=64):
    """Measure raw reachable (fx, fy, fz) endpoint spread of SkillVocab when sampling u ~ N(mp, 1.5*sigma) from ONE fixed guard start."""
    dev = ring.dev
    N = bouts
    m = ring.motion
    sk, sck = load_skill_vocab(skill_path, dev)
    active = sck["active_moves"]
    torch.manual_seed(7)
    g0 = ring.starts[0].expand(N)
    out = {}
    for mv_name in ("jab_head", "cross_head", "lead_hook", "rear_hook", "rear_uppercut"):
        if mv_name not in active:
            continue
        mid = active.index(mv_name)
        hand_i = 0 if mv_name.startswith(("jab", "lead")) else 1
        xy_r = torch.zeros(N, 2, device=dev)
        xy_b = torch.stack((torch.full((N,), 4.0, device=dev), torch.zeros(N, device=dev)), -1)
        reset_pair(ring, g0, g0, xy_r, torch.zeros(N, device=dev), xy_b, torch.full((N,), math.pi, device=dev))
        z0 = lang.write(move_lang.commands(m, g0, lk["G"]))
        mc = torch.full((N,), mid, dtype=torch.long, device=dev)
        mp, lp = sk.p(z0, mc)
        # First env = prior mean (u=0), remaining N-1 envs = random u ~ N(0, 1.5)
        u_eps = torch.randn_like(mp) * 1.5
        u_eps[0] = 0.0
        plan = sk.chunk(z0, mc, mp + lp.exp() * u_eps.clamp(-1.8, 1.8))
        p_s, R_s = ring.world("red")[:2]
        Ht0 = _yaw(_heading(R_s)).transpose(-1, -2)
        fp_tr = []
        for t in range(H):
            ring.command["red"] = lang.read(plan[:, t])
            ring.tick()
            fp_tr.append(mv3(Ht0, ring.limbs_now("red")[0][:, hand_i] - p_s))
        ring.command.clear()
        ring.residual.clear()
        fp_t = torch.stack(fp_tr, 1)
        tp = fp_t[..., 0].argmax(1)
        fp = fp_t[torch.arange(N, device=dev), tp]
        out[mv_name] = {
            "mean_xyz": [round(fp[:, j].mean().item(), 3) for j in range(3)],
            "std_xyz": [round(fp[:, j].std().item(), 3) for j in range(3)],
            "p95_minus_p05_xyz": [round((fp[:, j].quantile(0.95) - fp[:, j].quantile(0.05)).item(), 3) for j in range(3)],
        }
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ckpt_foe", default="", help="optional frozen tracker checkpoint for blue opponent (fair cross-tracker eval)")
    ap.add_argument("--motion_dir", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--fighters", default="", help="comma-separated name=ckpt_path pairs to evaluate with real head link")
    ap.add_argument("--foe", default="logs/planner_sp_v7a_guard.pt")
    ap.add_argument("--no_cone", action="store_true")
    a = ap.parse_args()

    dev = "cuda:0"
    ring = Ring(128, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt_foe)
    lang, lk = move_lang.load(a.lang, dev)
    ring.reset = lambda i: None

    rep = {"head_target_mode": "real_head_yaw_link", "live_fight_aiming": {}, "causal_target_shift": {}, "move_book_cone": {}}
    foe_v7a = {"kind": "planner", "path": a.foe}

    if a.fighters:
        for item in [x.strip() for x in a.fighters.split(",") if x.strip()]:
            nm, rhs = item.split("=", 1)
            parts = rhs.split("|")
            path = parts[0]
            sa_path, ik_spec, sp_spec = "", "", ""
            for tok in parts[1:]:
                if tok.startswith("ik:"):
                    ik_spec = tok[3:]
                elif tok.startswith("sharp:"):
                    sp_spec = tok[6:]
                elif tok:
                    sa_path = tok
            rep["live_fight_aiming"][f"{nm}_vs_foe"] = test_live_fight_aiming(ring, lang, lk, {"kind": "planner", "path": path, "u_clip": 1.8, "strike_aim": sa_path, "ik_aim": ik_spec, "sharp_punch": sp_spec}, foe_v7a)
            rep["causal_target_shift"][nm] = test_causal_target_shift(ring, lang, lk, path, strike_aim_path=sa_path, ik_aim_spec=ik_spec, sharp_punch_spec=sp_spec)
    else:
        foe_best = {"kind": "pilot", "path": "logs/view3/pilot_0150.pt"}
        rep["live_fight_aiming"]["sp_v7a_guard_vs_v7a_uON"] = test_live_fight_aiming(ring, lang, lk, {"kind": "planner", "path": "logs/planner_sp_v7a_guard.pt", "u_clip": 1.8}, foe_v7a)
        rep["live_fight_aiming"]["sp_v10a_aim_vs_v7a_uON"] = test_live_fight_aiming(ring, lang, lk, {"kind": "planner", "path": "logs/planner_sp_v10a_aim.pt", "u_clip": 1.8}, foe_v7a)
        rep["live_fight_aiming"]["sp_v7a_guard_vs_v7a_uZERO_canned"] = test_live_fight_aiming(ring, lang, lk, {"kind": "planner", "path": "logs/planner_sp_v7a_guard.pt", "u_clip": 0.0}, foe_v7a)
        rep["live_fight_aiming"]["sp_v7a_guard_vs_best_uON"] = test_live_fight_aiming(ring, lang, lk, {"kind": "planner", "path": "logs/planner_sp_v7a_guard.pt", "u_clip": 1.8}, foe_best)
        rep["live_fight_aiming"]["old_best_view3_vs_v7a"] = test_live_fight_aiming(ring, lang, lk, foe_best, foe_v7a)
        rep["causal_target_shift"]["sp_v7a_guard"] = test_causal_target_shift(ring, lang, lk, "logs/planner_sp_v7a_guard.pt")
        rep["causal_target_shift"]["sp_v10a_aim"] = test_causal_target_shift(ring, lang, lk, "logs/planner_sp_v10a_aim.pt")
        if not a.no_cone:
            rep["move_book_cone"]["skill_v4"] = test_move_book_cone(ring, lang, lk, "logs/skill_v4.pt", bouts=128)

    print(json.dumps(rep, indent=2), flush=True)
