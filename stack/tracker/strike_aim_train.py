"""50 Hz PPO Trainer for the Target-Conditioned Strike Aiming, Hip-Snap & Retraction Residual.

Keeps the motion tracker (e.g. h2_v2d_ar18 or h2_v1), move_lang, skill_vocab, and 10 Hz Planner
100% FROZEN. Trains ONLY the lightweight 50 Hz StrikeAimNet residual on waist/torso/arm joints
(legs masked to 0 by default) active ONLY during 0.40 s strike windows.

Fairness & anti-leakage:
  - VIEW=140 SEE=1 ROCK=0, 0.10 s (5-tick) delayed world-fixed FOV-gated opponent target.
  - Opponents are strictly DISJOINT from panel3 (view1/view3/circle) and from H2H leader v15b:
    uses anchors (view2/windup/cost3) + frozen self + reference clips + shifted-target sparring drills.
  - Every 20-tick (0.40 s) strike window is a clean sub-episode for ultra-low-variance GAE.
"""
import argparse
import json
import math
import os
import random
import re
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Driver, Pilot, Steady, hint_of, load_brain
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from ring import CLOSE_LO, SIZE, STRIKE_V, STRIKER, Ring, _heading, _wrap, _yaw
from skill_vocab import EXEC, load_skill_vocab
from strike_aim import STRIKE_TICKS, StrikeAimHook, StrikeAimNet, load_strike_aim


class _SliceRing:
    def __init__(self, ring, sl: slice):
        self._r, self._sl = ring, sl
        self.mdp = ring.mdp
        self.seen, self.in_view, self.command = {}, {}, {}

    def world(self, side):
        return tuple(x[self._sl] for x in self._r.world(side))

    def _in_ref(self, side):
        return tuple(x[self._sl] for x in self._r._in_ref(side))

    def limbs_now(self, side):
        p, v = self._r.limbs_now(side)
        return p[self._sl], v[self._sl]

    def arms_now(self, side):
        return self._r.arms_now(side)[self._sl]

    @property
    def a_prev(self):
        return {s: self._r.a_prev[s][self._sl] for s in ("red", "blue")}

    @property
    def f(self):
        return {s: self._r.f[s][self._sl] for s in ("red", "blue")}

    @property
    def xi(self):
        return self._r.xi[self._sl]


def _shoulder_yaw(arms_w):
    v = arms_w[:, 0, :2] - arms_w[:, 1, :2]
    return torch.atan2(-v[:, 0], v[:, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ckpt_foe", default="logs/h2_v1/ckpt_008000.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--planner", required=True, help="frozen 10 Hz Planner checkpoint")
    ap.add_argument("--anchors", default="logs/view2/pilot_0150.pt,logs/windup/pilot_0060.pt,logs/cost3/pilot_0060.pt")
    ap.add_argument("--init", default="", help="optional StrikeAimNet checkpoint to resume from")
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--seconds", type=float, default=9.0)
    ap.add_argument("--warm", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--max_amp", type=float, default=0.65)
    ap.add_argument("--leg_scale", type=float, default=0.0)
    ap.add_argument("--smooth_alpha", type=float, default=0.45)
    ap.add_argument("--std", type=float, default=0.14)
    ap.add_argument("--std_floor", type=float, default=0.05)
    ap.add_argument("--delay_50", type=int, default=5)
    ap.add_argument("--strike_hold_override", type=int, default=0)
    ap.add_argument("--drill_share", type=float, default=0.25, help="share of envs using shifted-target/crouched opponent drills")
    ap.add_argument("--aim_w", type=float, default=2.5)
    ap.add_argument("--hit_w", type=float, default=1.5)
    ap.add_argument("--rot_w", type=float, default=0.35)
    ap.add_argument("--retract_w", type=float, default=1.2)
    ap.add_argument("--guard_w", type=float, default=0.20)
    ap.add_argument("--act_w", type=float, default=0.15)
    ap.add_argument("--rate_w", type=float, default=0.45)
    ap.add_argument("--jerk_w", type=float, default=0.04)
    ap.add_argument("--jerk_thr", type=float, default=28.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev, N, T = "cuda:0", a.envs, int(a.seconds * 50)
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    ring = Ring(N, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt_foe)
    lang, lk = move_lang.load(a.lang, dev)
    pnet, pck = load_planner(a.planner, dev)
    for mod in pnet.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = 0.0
    pnet.eval().requires_grad_(False)
    sk, sck = load_skill_vocab(pck["skill"], dev)
    active_moves = sck["active_moves"]
    m = ring.motion
    ring.reset = lambda i: None
    ids = torch.arange(N, device=dev)

    anchors = []
    if a.anchors:
        for path in [x.strip() for x in a.anchors.split(",") if x.strip()]:
            if os.path.exists(path):
                fnet, _ = load_brain(path, dev)
                fnet.eval().requires_grad_(False)
                anchors.append((os.path.basename(os.path.dirname(path)), fnet))

    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    head_part = torch.tensor([bool(re.search("head|d435|mid360", x)) for x in parts], device=dev)
    body_part = torch.tensor([bool(re.search("torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    zone = head_part | body_part
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    bn_b = [x.split("/")[-1] for x in ring.scene["blue"].body_names]
    head_b_idx = bn_b.index(next(b for b in bn_b if b in ("head_yaw_link", "head_link")))
    torso_b_idx = bn_b.index("torso_link")

    # Crouched pool for drill starts so vertical aiming (z) gets strong supervision
    z_pel = m.root_p[:, 2]
    left_rem = m.clip_end[m.clip_id] - torch.arange(len(z_pel), device=dev)
    crouch_pool = ((z_pel > 0.55 * SIZE) & (z_pel < 0.78 * SIZE) & (left_rem > 120)).nonzero(as_tuple=False).squeeze(-1)
    if len(crouch_pool) < 16:
        crouch_pool = ring.starts

    # Probe exact feature dim using a dummy hook before instantiating StrikeAimNet
    hook = StrikeAimHook(
        ring, "red", active_moves, net=None, delay_50=a.delay_50,
        leg_scale=a.leg_scale, smooth_alpha=a.smooth_alpha, strike_ticks=STRIKE_TICKS, sample=True,
    )
    o_probe = ring.mdp.obs(ring._in_ref("red"), ring.a_prev["red"], ring.xi, ring.f["red"])
    d_in = hook.build_features(o_probe, torch.zeros(N, ring.J, device=dev)).shape[-1]
    hook.reset_state()

    if a.init and os.path.exists(a.init):
        net, _ = load_strike_aim(a.init, dev)
        net.train()
    else:
        net = StrikeAimNet(d_in, ring.J, hidden=a.hidden, max_amp=a.max_amp).to(dev)
    net.log_std.data.fill_(math.log(a.std))
    hook.net = net
    ring.residual["red"] = hook

    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    sh_hold = a.strike_hold_override if a.strike_hold_override > 0 else None
    print(json.dumps({
        "planner": a.planner, "ckpt": a.ckpt, "ckpt_foe": a.ckpt_foe, "d_in": d_in, "J": ring.J,
        "active_joints": int(hook.active_j.sum().item()), "max_amp": a.max_amp, "leg_scale": a.leg_scale,
        "smooth_alpha": a.smooth_alpha, "anchors": [x[0] for x in anchors],
    }), flush=True)

    t0 = time.time()
    for it in range(a.iters):
        with torch.no_grad():
            net.eval()
            g_r = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
            g_b = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]

            # Stratified layout: anchors (~30%), self (~30%), clips (~15%), shifted-target drills (drill_share)
            n_drill = int(round(N * a.drill_share))
            n_cl = int(round(N * 0.15))
            n_anc_tot = int(round(N * 0.30)) if anchors else 0
            per_a = (n_anc_tot // len(anchors)) if anchors else 0
            n_anc_tot = per_a * len(anchors)
            n_self = N - n_anc_tot - n_cl - n_drill

            r_d = SIZE * (0.75 + 0.85 * torch.rand(N, device=dev))
            th = math.radians(40.0) * (2 * torch.rand(N, device=dev) - 1)
            wild = torch.rand(N, device=dev) < 0.20
            r_d = torch.where(wild, SIZE * (0.60 + 0.35 * torch.rand(N, device=dev)), r_d)
            turn = lambda: torch.where(wild, math.radians(110), math.radians(25)) * (2 * torch.rand(N, device=dev) - 1)  # noqa: E731
            hd_r = turn() * wild
            xy_b = torch.stack((r_d * torch.cos(th), r_d * torch.sin(th)), -1)
            hd_b = th + math.pi + turn()
            xy_r = torch.zeros(N, 2, device=dev)

            # Drill slice (last n_drill envs): close-to-mid range with wide lateral offsets (+/- 35 cm) & 35% crouch
            sl_dr = slice(N - n_drill, N)
            if n_drill > 0:
                bx_d = SIZE * (0.58 + 0.32 * torch.rand(n_drill, device=dev))
                by_d = 0.35 * (2 * torch.rand(n_drill, device=dev) - 1)
                xy_b[sl_dr] = torch.stack((bx_d, by_d), -1)
                xy_r[sl_dr] = 0.0
                hd_r[sl_dr] = 0.0
                hd_b[sl_dr] = math.pi + math.radians(20.0) * (2 * torch.rand(n_drill, device=dev) - 1)
                use_cr = torch.rand(n_drill, device=dev) < 0.35
                g_b[sl_dr] = torch.where(use_cr, crouch_pool[torch.randint(len(crouch_pool), (n_drill,), device=dev)], g_b[sl_dr])

            for s, g_s, xy, hd in (("red", g_r, xy_r, hd_r), ("blue", g_b, xy_b, hd_b)):
                ring._anchor(s, ids, g_s, xy, hd)
                p, R, v, w, q, qd = m.ref_state(g_s)
                e = ring.scene[s]
                e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
                e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
                e.write_joint_position_to_sim(q)
                e.write_joint_velocity_to_sim(qd)
                e.set_joint_position_target(q)
                ring.a_prev[s][:] = 0.0
            ring.seen.clear()
            ring.in_view.clear()
            ring.sim.forward()
            ring.fresh[:] = True

            hook.reset_state()
            hook.sample = True
            z_red = lang.write(move_lang.commands(m, g_r, lk["G"]))
            red = PlannerDriver(
                pnet, pck, sk, sck, ring, "red", lang, z_red,
                delay=1, tau=0.85, u_clip=1.8, sample=True, strike_hold=sh_hold, strike_aim=hook,
            )

            strat_slices = []
            cur_i = 0
            for anm, anet in anchors:
                sl_a = slice(cur_i, cur_i + per_a)
                prx = _SliceRing(ring, sl_a)
                z_ba = lang.write(move_lang.commands(m, g_b[sl_a], lk["G"]))
                drv_a = Driver(anet, prx, "blue", lang, z_ba,
                               hint_of(m, ring.graph["track"], g_b[sl_a], anet.k) if isinstance(anet, Pilot) else None,
                               delay=5, sample=False)
                strat_slices.append(("pilot", anm, sl_a, prx, drv_a))
                cur_i += per_a
            if n_self > 0:
                sl_s = slice(cur_i, cur_i + n_self)
                prx_s = _SliceRing(ring, sl_s)
                z_bs = lang.write(move_lang.commands(m, g_b[sl_s], lk["G"]))
                drv_s = PlannerDriver(pnet, pck, sk, sck, prx_s, "blue", lang, z_bs, delay=1, tau=0.85, u_clip=1.8, sample=True)
                strat_slices.append(("self", "self", sl_s, prx_s, drv_s))
                cur_i += n_self
            if n_cl > 0:
                sl_c = slice(cur_i, cur_i + n_cl)
                strat_slices.append(("clips", "clips", sl_c, None, None))
                cur_i += n_cl
            if n_drill > 0:
                strat_slices.append(("clips", "drill", sl_dr, None, None))

            X_l, A_l, LP_l, V_l, R_l, M_l, TIN_l = [], [], [], [], [], [], []
            alive = torch.ones(N, dtype=torch.bool, device=dev)
            steady = Steady(ring)
            tot_r = torch.zeros(N, device=dev)
            tot_b = torch.zeros(N, device=dev)
            min_d_hits = []
            prev_sh_yaw = _shoulder_yaw(ring.arms_now("red"))
            prev_d_step = torch.zeros(N, ring.J, device=dev)

            for t in range(T):
                red.step()
                gs_b, ts_b = [], []
                for skind, _, sl_x, prx_x, drv_x in strat_slices:
                    if skind == "pilot":
                        if t % 100 == 0:
                            m_x = sl_x.stop - sl_x.start
                            kk = torch.randint(5, (m_x,), device=dev)
                            drv_x.cmd = torch.stack(((kk == 1) | (kk == 2), kk >= 3, kk < 0, kk < 0), -1).float()
                        drv_x.step()
                        g_x, t_x = prx_x.command["blue"]
                    elif skind == "self":
                        drv_x.step()
                        g_x, t_x = prx_x.command["blue"]
                    else:
                        z_cl = lang.write(move_lang.commands(m, ring.f["blue"][sl_x], lk["G"]))
                        g_x, t_x = lang.read(z_cl)
                    gs_b.append(g_x)
                    ts_b.append(t_x)
                ring.command["blue"] = (torch.cat(gs_b, 0), torch.cat(ts_b, 0))

                t_in_pre = hook.t_in.clone()
                hit_done_pre = hook.hit_done.clone()
                ring.contacts = []
                ring.tick()
                row_st = steady.see(("red",))

                gate = hook.last_gate
                active_s = alive & (gate > 0.0)

                pw, Rw, vw = ring.world("red")[:3]
                pb, Rb, vb = ring.world("blue")[:3]
                wp, wv = ring.limbs_now("red")
                Ht = _yaw(_heading(Rw)).transpose(-1, -2)
                sh_yaw = _shoulder_yaw(ring.arms_now("red"))
                d_sh_yaw = _wrap(sh_yaw - prev_sh_yaw) / 0.02  # rad/s (+ = right shoulder driving forward!)
                prev_sh_yaw = sh_yaw

                r_t = torch.zeros(N, device=dev)
                is_l = hook.is_left[hook.active_m]
                is_b = hook.is_body[hook.active_m]
                hi = torch.where(is_l, 0, 1)
                oh = 1 - hi
                fist_w = wp[ids, hi]
                fist_v = wv[ids, hi]
                guard_w = wp[ids, oh]
                fist_loc = mv3(Ht, fist_w - pw)
                fist_v_loc = mv3(Ht, fist_v - vw)

                bp_b = ring.scene["blue"].data.body_link_pos_w
                tgt_w = torch.where(is_b[:, None], bp_b[:, torso_b_idx] + 0.15 * Rb[:, :, 2], bp_b[:, head_b_idx])
                vec = tgt_w - fist_w
                d_tgt = vec.norm(dim=-1).clamp(min=1e-3)
                vc = ((fist_v - vb) * (vec / d_tgt[:, None])).sum(-1)
                dist_xy = (pb[:, :2] - pw[:, :2]).norm(dim=-1)
                lean_deg = torch.rad2deg(torch.acos(Rw[:, 2, 2].clamp(-1.0, 1.0)))
                upright = (lean_deg < 16.0).float()

                # Phase 1: Drive & Aim into real target (t_in = 1..10 before contact)
                in_drive = active_s & (t_in_pre >= 1) & (t_in_pre <= 10) & (~hit_done_pre)
                if in_drive.any():
                    # Strong non-zero gradient from 80 cm -> 0 cm (linear + wide + tight Gaussian + direct closing speed!)
                    in_rng = (dist_xy < 1.35 * SIZE).float()
                    lin_aim = (1.0 - d_tgt / 0.80).clamp(0.0, 1.0)
                    prec_mid = torch.exp(-0.5 * (d_tgt / 0.25).square())
                    prec_fine = torch.exp(-0.5 * (d_tgt / 0.12).square())
                    vc_pos = vc.clamp(0.0, 5.0) / 3.0
                    r_t = r_t + in_drive.float() * in_rng * upright * a.aim_w * (
                        0.45 * lin_aim + 0.55 * prec_mid + 0.90 * prec_fine + 0.35 * vc_pos * (0.35 + prec_mid)
                    )
                    # Hip/shoulder kinetic chain: right punch turns CCW (+d_sh_yaw), left punch turns CW (-d_sh_yaw)
                    rot_sign = torch.where(is_l, -1.0, 1.0)
                    rot_good = (d_sh_yaw * rot_sign).clamp(0.0, 7.0) / 4.0
                    r_t = r_t + in_drive.float() * upright * a.rot_w * rot_good
                    if (t_in_pre == 8).any():
                        min_d_hits.append(d_tgt[in_drive & (t_in_pre == 8)].cpu())

                # Clean impacts on intended target zone (head for head punches, body for body punches)
                if ring.contacts:
                    call = torch.cat(ring.contacts)
                    call_z = call[striker[call[:, 6].long()] & zone[call[:, 3].long()]]
                    if len(call_z):
                        sc = ((call_z[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * call_z[:, 0]
                        c_hit = call_z[call_z[:, 5] == 1]
                        if len(c_hit):
                            s_hit = sc[call_z[:, 5] == 1]
                            ei = c_hit[:, 4].long()
                            rel_v = c_hit[:, 1]
                            want_part = torch.where(is_b[ei], body_part[c_hit[:, 3].long()], head_part[c_hit[:, 3].long()])
                            crisp = (rel_v >= 1.6).float() * want_part.float() * (s_hit >= 1.5).float()
                            r_t.index_add_(0, ei, active_s[ei].float() * a.hit_w * crisp * (0.4 * s_hit.clamp(max=12.0) + 1.0))
                            tot_r.index_add_(0, ei, s_hit)
                            hook.mark_hit(ei[(s_hit > 0.5) & want_part])
                        c_tok = call_z[call_z[:, 5] == 0]
                        if len(c_tok):
                            tot_b.index_add_(0, c_tok[:, 4].long(), sc[call_z[:, 5] == 0])

                # Phase 2: Crisp Snap-Back Retraction to chin/guard (t_in >= 11 or right after landing!)
                in_retract = active_s & ((t_in_pre >= 11) | hook.hit_done)
                if in_retract.any():
                    # Reward pulling fist back inside x <= 0.26 m & up near chin z >= 0.34*SIZE, plus fast pullback -vx
                    back_x = ((0.42 - fist_loc[:, 0]) / 0.20).clamp(0.0, 1.0)
                    chin_z = ((fist_loc[:, 2] - 0.24 * SIZE) / (0.16 * SIZE)).clamp(0.0, 1.0)
                    pull_v = (-fist_v_loc[:, 0] - 0.5).clamp(0.0, 3.0) / 2.5
                    r_t = r_t + in_retract.float() * upright * a.retract_w * (0.45 * back_x * chin_z + 0.55 * pull_v * (fist_loc[:, 0] > 0.26).float())

                # Non-punching guard hand stays up near chin + smoothness/jerk/fall discipline
                if active_s.any():
                    gz = guard_w[:, 2] - pw[:, 2]
                    guard_ok = ((gz - 0.28 * SIZE) / (0.12 * SIZE)).clamp(0.0, 1.0)
                    d_now = hook.last_d
                    act_pen = a.act_w * (d_now.square().sum(-1) / hook.active_j.sum().clamp(min=1.0))
                    rate_pen = a.rate_w * ((d_now - prev_d_step).square().sum(-1) / hook.active_j.sum().clamp(min=1.0))
                    jerk_pen = a.jerk_w * (row_st.get("joint_jerk_rad_s2", torch.zeros(N, device=dev)) - a.jerk_thr).clamp(min=0.0) / 10.0
                    lean_pen = 0.05 * (lean_deg - 15.0).clamp(min=0.0) / 10.0
                    r_t = r_t + active_s.float() * (a.guard_w * guard_ok - act_pen - rate_pen - jerk_pen - lean_pen)
                prev_d_step = hook.last_d.clone()

                fell = alive & (pw[:, 2] < 0.4 * SIZE)
                r_t = torch.where(fell, r_t - 10.0, r_t) * active_s.float()
                alive = alive & ~fell

                X_l.append(hook.last_x)
                A_l.append(hook.last_raw)
                LP_l.append(hook.last_lp)
                V_l.append(hook.last_val * active_s.float())
                R_l.append(r_t)
                M_l.append(active_s)
                TIN_l.append(t_in_pre)
            ring.command.clear()

            # Sub-episode GAE strictly within each 20-tick strike window!
            X_s = torch.stack(X_l, 0)       # [T, N, D]
            A_s = torch.stack(A_l, 0)       # [T, N, J]
            LP_s = torch.stack(LP_l, 0)     # [T, N]
            V_s = torch.stack(V_l, 0)       # [T, N]
            R_s = torch.stack(R_l, 0)       # [T, N]
            M_s = torch.stack(M_l, 0)       # [T, N]
            TIN_s = torch.stack(TIN_l, 0)   # [T, N]

            adv = torch.zeros_like(R_s)
            last = torch.zeros(N, device=dev)
            gamma, lam = 0.96, 0.92
            for t in reversed(range(T)):
                if t + 1 < T:
                    cont = (M_s[t + 1] & (TIN_s[t + 1] > TIN_s[t])).float()
                    nv = V_s[t + 1] * cont
                else:
                    cont = torch.zeros(N, device=dev)
                    nv = torch.zeros(N, device=dev)
                delta = R_s[t] + gamma * nv - V_s[t]
                last = delta + gamma * lam * cont * last
                adv[t] = last * M_s[t].float()
            ret = adv + V_s

            keep = M_s.flatten()
            n_keep = int(keep.sum().item())
            if n_keep < 256:
                continue
            xf = X_s.flatten(0, 1)[keep]
            af = A_s.flatten(0, 1)[keep]
            lpf = LP_s.flatten()[keep]
            advf = adv.flatten()[keep]
            retf = ret.flatten()[keep]
            advf = (advf - advf.mean()) / (advf.std() + 1e-6)
            # Freeze running input norm after first 2 warm-up iters so rollout lpf == PPO new_lp!
            if it < 2:
                net.see(xf)
                # Recompute exact old log_prob under updated norm so iter 0..1 stays consistent
                dist0, _ = net(xf)
                lpf = (dist0.log_prob(af) * hook.active_j[None, :]).sum(-1)

        net.train()
        pg_w = 0.0 if it < a.warm else 1.0
        bs = max(512, n_keep // 8)
        stop = False
        kl_last = 0.0
        for _ in range(4):
            for bi in torch.randperm(n_keep, device=dev).split(bs):
                if len(bi) < 64:
                    continue
                dist, val = net(xf[bi])
                new_lp = (dist.log_prob(af[bi]) * hook.active_j[None, :]).sum(-1)
                approx_kl = (lpf[bi] - new_lp).mean().item()
                kl_last = approx_kl
                if pg_w > 0 and abs(approx_kl) > 0.12:
                    stop = True
                    break
                ratio = (new_lp - lpf[bi]).clamp(-10.0, 10.0).exp()
                pg = -torch.minimum(ratio * advf[bi], ratio.clamp(0.8, 1.2) * advf[bi]).mean()
                vf = 0.5 * (val - retf[bi]).square().mean()
                ent = (dist.entropy() * hook.active_j[None, :]).sum(-1).mean()
                loss = pg_w * (pg - 0.0005 * ent) + vf
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                net.log_std.data.clamp_(math.log(a.std_floor), math.log(0.40))
            if stop:
                break

        if it % 5 == 0 or it == a.iters - 1:
            st = steady.report()
            d_med = round(float(torch.cat(min_d_hits).median().item()) * 100, 1) if min_d_hits else 0.0
            d25 = round(float((torch.cat(min_d_hits) < 0.25).float().mean().item()), 3) if min_d_hits else 0.0
            with torch.no_grad():
                mu_check = net.act_mean(xf[:min(4096, len(xf))])
                mu_abs = round(float((mu_check.abs() * hook.active_j[None, :]).sum(-1).mean().item() / hook.active_j.sum().item()), 3)
            print(json.dumps({
                "it": it, "min": round((time.time() - t0) / 60, 1),
                "strike_ticks": n_keep, "landed": round(tot_r.mean().item(), 2), "taken": round(tot_b.mean().item(), 2),
                "stand": round(alive.float().mean().item(), 3),
                "d_t8_cm": d_med, "d_t8_lt25": d25,
                "rew_per_tick": round(float(R_s[M_s].mean().item()), 3),
                "mu_abs": mu_abs, "kl": round(kl_last, 4), "std": round(float((net.log_std.exp() * hook.active_j).sum().item() / hook.active_j.sum().item()), 3),
                "jerk": st.get("joint_jerk_rad_s2"), "flat": st.get("both_feet_planted"), "lean": st.get("lean_deg"),
            }), flush=True)

        if (it + 1) % 20 == 0 or it == a.iters - 1:
            torch.save({
                "net": net.state_dict(), "d_in": d_in, "j_dim": ring.J, "hidden": a.hidden,
                "max_amp": a.max_amp, "leg_scale": a.leg_scale, "smooth_alpha": a.smooth_alpha,
                "delay_50": a.delay_50, "strike_ticks": STRIKE_TICKS,
                "planner": a.planner, "ckpt": a.ckpt, "it": it + 1,
            }, a.out)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
