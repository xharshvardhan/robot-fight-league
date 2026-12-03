"""50 Hz BoxPilot RL Trainer — Pilot(--push) over frozen BoxHabit v2 prior + optional curated AMP discriminator.

Key properties:
  - Frozen prior: BoxHabitNet (e.g. logs/box_habit_v2.pt, jerk=7.6, 95.1% tight high guard at intent=0).
  - Trainable policy: fast O(1)-per-tick 2-layer d=384 Causal GRU observing (own body s_t, VIEW=140/SEE=1 opp o_t, z_t),
    outputting 32-D sphere residual push act_t, value v_t, and AHEAD-tick opponent prediction.
  - z_{t+1} = normalize(z_t + step_scale * (h_prior(s_t, z_t, intent=0) + act_t)) on move_v1.pt.
  - Strict held-out opponent hygiene: trains against self-play pool + disjoint anchors (view2/view4/view6/clips) on
    frozen h2_v1, keeping panel anchors (brawler=view1, best=view3, circle) and planner leaders (v15b_h2v1, sp_v31a_s0)
    100% HELD OUT!
  - Optional --amp_ckpt + --amp_w adds smooth 5-tick live MuJoCo AMP style reward (default 0.0 for clean baseline).
"""
import argparse
import copy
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
from box_amp import FEAT_1F, extract_frame_feat_sim_clean, load_box_amp
from box_habit import INTENT_DIM, load_box_habit
from brain import AHEAD, XO, Driver, Norm, Pilot, Steady, feel, hint_of, load_brain, mates
from ring import CLOSE_LO, FALL_Z, SIZE, STRIKE_V, STRIKER, Ring, _heading, _yaw


class BoxPilotPolicy(nn.Module):
    """50 Hz recurrent residual push policy over frozen BoxHabit prior."""

    def __init__(self, ds, do, dz=32, d=384, layers=2, init_std=0.14):
        super().__init__()
        self.ds, self.do, self.dz, self.d, self.layers = ds, do, dz, d, layers
        self.ns = Norm(ds)
        self.no = Norm(do)
        self.in_proj = nn.Sequential(
            nn.Linear(ds + do + dz, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.gru = nn.GRU(d, d, num_layers=layers, batch_first=True)
        self.out_ln = nn.LayerNorm(d)
        self.move = nn.Linear(d, dz)
        self.value = nn.Linear(d, 1)
        self.guess = nn.Linear(d, do)
        self.clockv = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 1))
        nn.init.zeros_(self.move.weight)
        nn.init.zeros_(self.move.bias)
        nn.init.zeros_(self.clockv[2].weight)
        nn.init.zeros_(self.clockv[2].bias)
        self.log_std = nn.Parameter(torch.full((dz,), math.log(init_std)))

    def forward(self, s, o, z, h=None, clock=None):
        x = self.in_proj(torch.cat((self.ns(s), self.no(o), z), dim=-1))
        y, h_next = self.gru(x, h)
        y = self.out_ln(y)
        mu = self.move(y)
        v = self.value(y).squeeze(-1)
        if clock is not None:
            v = v + self.clockv(clock.float()).squeeze(-1).to(v.dtype)
        return mu, v, self.guess(y), h_next


class BoxPilotDriver:
    """Runs BoxPilotPolicy + frozen BoxHabitNet at 50 Hz inside Ring."""

    def __init__(self, policy, habit, ring, side, lang, z0, delay=5, sample=False, learn=False, act_clip=2.5):
        self.policy, self.habit = policy, habit
        self.ring, self.side, self.lang = ring, side, lang
        self.z = z0.clone()
        self.delay, self.sample, self.learn, self.act_clip = delay, sample, learn, act_clip
        self.h_pol = None
        self.h_hab = None
        self.seen = []
        self.S, self.O, self.Z, self.K = [], [], [], []
        self.clock = None
        self.zero_intent = torch.zeros(len(z0), INTENT_DIM, device=z0.device)

    def step(self, force=None):
        s, o = feel(self.ring, self.side)
        self.seen.append(o)
        o_del = self.seen[max(0, len(self.seen) - 1 - self.delay)]
        if self.sample and self.learn:
            self.policy.ns.see(s)
            self.policy.no.see(o_del)
        self.S.append(s)
        self.O.append(o_del)
        self.Z.append(self.z)
        clk = self.clock if self.clock is not None else torch.zeros(len(s), 2, device=s.device)
        self.K.append(clk)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            mu, v, _, self.h_pol = self.policy(s[:, None], o_del[:, None], self.z[:, None], self.h_pol, clk[:, None])
            h_base, self.h_hab = self.habit(s[:, None], self.z[:, None], self.zero_intent[:, None], self.h_hab)
        mu = mu[:, 0].float()
        v = v[:, 0].float()
        h_base = h_base[:, 0].float()
        std = self.policy.log_std.exp()
        act = mu + std * torch.randn_like(mu) if self.sample else mu
        logp = torch.distributions.Normal(mu, std).log_prob(act).sum(-1)
        if force is not None:
            f_mask, z_tgt = force
            a_demo = ((z_tgt - self.z) / self.habit.step_scale - h_base).clamp(-self.act_clip, self.act_clip)
            act = torch.where(f_mask[:, None], a_demo, act)
        act_exec = act.clamp(-self.act_clip, self.act_clip)
        self.z = self.habit.next_z(self.z, h_base + act_exec)
        self.ring.command[self.side] = self.lang.read(self.z)
        return act, logp, v


def load_box_pilot(path, dev="cuda:0"):
    ck = torch.load(path, map_location=dev)
    hab, hck = load_box_habit(ck["habit_path"], dev)
    pol = BoxPilotPolicy(ck["ds"], ck["do"], dz=ck.get("dz", 32), d=ck.get("d", 384), layers=ck.get("layers", 2)).to(dev)
    pol.load_state_dict(ck["net"])
    return pol.eval(), hab.eval(), ck


def place_pair(ring, g_r, g_b, xy_r, hd_r, xy_b, hd_b):
    m = ring.motion
    ids = torch.arange(ring.N, device=ring.dev)
    for s, g, xy, hd in (("red", g_r, xy_r, hd_r), ("blue", g_b, xy_b, hd_b)):
        ring._anchor(s, ids, g, xy, hd)
        p, R, v, w, q, qd = m.ref_state(g)
        e = ring.scene[s]
        e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
        e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
        e.write_joint_position_to_sim(q)
        e.write_joint_velocity_to_sim(qd)
        e.set_joint_position_target(q)
    ring.sim.forward()
    ring.fresh[:] = True
    ring.seen.clear()
    ring.in_view.clear()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="logs/h2_v2d_ar18/ckpt_002500.pt")
    ap.add_argument("--ckpt_foe", default="logs/h2_v1/ckpt_008000.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--habit", default="logs/box_habit_v2.pt")
    ap.add_argument("--amp_ckpt", default="")
    ap.add_argument("--amp_w", type=float, default=0.0)
    ap.add_argument("--anchors", default="logs/view2/pilot_0150.pt,logs/view4/pilot_0100.pt,logs/view6/pilot_0150.pt")
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--iters", type=int, default=90)
    ap.add_argument("--ticks", type=int, default=225, help="4.5 s per rollout at 50 Hz")
    ap.add_argument("--delay", type=int, default=5)
    ap.add_argument("--head", type=float, default=3.0)
    ap.add_argument("--low", type=float, default=0.5)
    ap.add_argument("--taken", type=float, default=0.65)
    ap.add_argument("--left_w", type=float, default=1.45, help="boost left hand impacts to counter right-hand bias")
    ap.add_argument("--vary", type=float, default=0.55)
    ap.add_argument("--point", type=float, default=0.35)
    ap.add_argument("--head_aim_w", type=float, default=0.14, help="fast-closing (>1.2 m/s) fist-to-head reward (no slow arm hold!)")
    ap.add_argument("--guard", type=float, default=0.0, help="0.0 default: BoxHabit v2 already holds 95% guard; avoids idle freeze!")
    ap.add_argument("--windup", type=float, default=0.025)
    ap.add_argument("--dwell_pen", type=float, default=0.025, help="penalty for holding fist extended >0.20s at low speed")
    ap.add_argument("--circle", type=float, default=0.06)
    ap.add_argument("--slip", type=float, default=1.5)
    ap.add_argument("--steady", type=float, default=0.04)
    ap.add_argument("--flam_pen", type=float, default=0.25)
    ap.add_argument("--stay", type=float, default=0.06)
    ap.add_argument("--force", type=float, default=0.20, help="share of bouts bootstrapped with real DuoBox L/R punch demos + copy_loss")
    ap.add_argument("--init_std", type=float, default=0.22)
    ap.add_argument("--win", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--gamma", type=float, default=0.992)
    ap.add_argument("--kl", type=float, default=0.025)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dev = "cuda:0"
    N, T = a.envs, a.ticks
    ring = Ring(N, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt_foe)
    ring.reset = lambda i: None
    lang, lk = move_lang.load(a.lang, dev)
    habit, hck = load_box_habit(a.habit, dev)
    m = ring.motion

    disc = None
    if a.amp_ckpt and a.amp_w > 0.0:
        disc, _ = load_box_amp(a.amp_ckpt, dev)
        print(f"Loaded AMP discriminator {a.amp_ckpt} with amp_w={a.amp_w}", flush=True)

    # Probe exact (ds, do) under current VIEW/SEE
    s0, o0 = feel(ring, "red")
    ds, do = s0.shape[-1], o0.shape[-1]
    pol = BoxPilotPolicy(ds, do, dz=move_lang.Z, d=384, layers=2, init_std=a.init_std).to(dev)
    pol.ns.load_state_dict(habit.ns.state_dict())
    if a.resume:
        rck = torch.load(a.resume, map_location=dev)
        pol.load_state_dict(rck["net"])
    opt = torch.optim.AdamW(pol.parameters(), lr=a.lr, weight_decay=1e-4)

    # Precompute real DuoBox L/R punch demos (strictly train split clip_id % 10 != 0) for --force offense ignition!
    mate = mates(m)
    LEAD, HOLD = 20, 40
    reach = mv3(_yaw(-_heading(m.root_R))[:, None], m.body_p[:, ring.limbs[:2]] - m.root_p[:, None])[..., 0]
    peak = torch.arange(len(mate), device=dev)
    near = (m.root_p[mate.clamp(min=0)] - m.root_p)[:, :2].norm(dim=-1) < 1.35 * SIZE
    is_tr = (m.clip_id % 10 != 0)
    room = is_tr & (mate >= 0) & near & (peak - LEAD >= m.clip_start[m.clip_id]) & (m.clip_end[m.clip_id] - peak > 120)
    demos = [peak[room & (reach[:, k] > reach[mate >= 0, k].quantile(0.96))] - LEAD for k in (0, 1)] if a.force > 0 else None
    if demos is not None:
        print(f"Real DuoBox punch demos (train split): {len(demos[0])} left, {len(demos[1])} right", flush=True)

    # Load disjoint fixed anchors (NEVER panel3 anchors view1/view3/circle or planner leaders!)
    fixed_anchors = []
    for p in filter(None, a.anchors.split(",")):
        if os.path.exists(p):
            an, _ = load_brain(p, dev)
            fixed_anchors.append((os.path.basename(os.path.dirname(p)), an.eval()))
    print(f"BoxPilot train: ds={ds}, do={do}, anchors={[x[0] for x in fixed_anchors]} + clips + selfplay", flush=True)

    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone_w = torch.tensor([a.head if re.search("head|d435|mid360", x) else 1.0 if re.search("torso|logo", x) else a.low if re.search("waist|pelvis", x) else 0.0 for x in parts], device=dev)
    combo_of = torch.tensor([[3 * ("left" in h) + (0 if re.search("head|d435|mid360", x) else 1 if re.search("torso|logo", x) else 2) for x in parts] for h in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    left_part = torch.tensor(["left" in x for x in parts], device=dev)
    bn = [x.split("/")[-1] for x in ring.scene["red"].body_names]
    head_idx = bn.index(next(b for b in bn if b in ("head_yaw_link", "head_link")))
    torso_idx = bn.index("torso_link")
    wrists_idx = [bn.index(b) for b in bn if "wrist_yaw_link" in b]  # [L_wrist, R_wrist]
    if "right" in bn[wrists_idx[0]]:
        wrists_idx = wrists_idx[::-1]

    self_pool = [copy.deepcopy(pol.state_dict())]
    foe_self = copy.deepcopy(pol).eval()

    # Pre-split N envs into 4 opponent groups each iter: 0=newest_self, 1=past_self, 2=fixed_anchor, 3=clips
    grp = torch.arange(N, device=dev) % 4
    t0 = time.time()

    for it in range(a.iters):
        with torch.no_grad():
            pol.eval()
            g = {s: ring.starts[torch.randint(len(ring.starts), (N,), device=dev)] for s in ("red", "blue")}
            r0 = SIZE * (0.70 + 0.70 * torch.rand(N, device=dev))
            th = math.radians(30.0) * (2 * torch.rand(N, device=dev) - 1)
            wild = torch.rand(N, device=dev) < 0.15
            r0 = torch.where(wild, SIZE * (0.6 + 0.35 * torch.rand(N, device=dev)), r0)
            turn = lambda: torch.where(wild, math.radians(110), math.radians(20)) * (2 * torch.rand(N, device=dev) - 1)
            hd_r = turn() * wild
            xy_b = torch.stack((r0 * torch.cos(th), r0 * torch.sin(th)), -1)
            hd_b = th + math.pi + turn()

            # Real DuoBox L/R punch bootstrap on --force share of bouts (fades cleanly after half training!)
            f_prob = a.force * max(0.25, 1.0 - it / max(1, int(a.iters * 0.75))) if a.force > 0 else 0.0
            forced = (torch.rand(N, device=dev) < f_prob) if (demos is not None and len(demos[0]) > 0 and len(demos[1]) > 0) else torch.zeros(N, dtype=torch.bool, device=dev)
            if forced.any():
                hand_f = torch.randint(2, (N,), device=dev)
                for k in (0, 1):
                    g["red"] = torch.where(forced & (hand_f == k), demos[k][torch.randint(len(demos[k]), (N,), device=dev)], g["red"])
                g["blue"] = torch.where(forced, mate[g["red"]], g["blue"])
                rot = -_heading(m.root_R[g["red"]])
                c, sn, df = torch.cos(rot), torch.sin(rot), (m.root_p[g["blue"]] - m.root_p[g["red"]])[:, :2]
                xy_b = torch.where(forced[:, None], torch.stack((c * df[:, 0] - sn * df[:, 1], sn * df[:, 0] + c * df[:, 1]), -1), xy_b)
                hd_r = torch.where(forced, torch.zeros_like(hd_r), hd_r)
                hd_b = torch.where(forced, _heading(m.root_R[g["blue"]]) + rot, hd_b)
            place_pair(ring, g["red"], g["blue"], torch.zeros(N, 2, device=dev), hd_r, xy_b, hd_b)

            z0_r = lang.write(move_lang.commands(m, g["red"], lk["G"]))
            z0_b = lang.write(move_lang.commands(m, g["blue"], lk["G"]))
            red = BoxPilotDriver(pol, habit, ring, "red", lang, z0_r, delay=a.delay, sample=True, learn=True)

            # Blue squad: self (newest & past) + one fixed anchor + clips
            foe_self.load_state_dict(self_pool[random.randrange(len(self_pool))])
            blue_new = BoxPilotDriver(pol, habit, ring, "blue", lang, z0_b, delay=a.delay, sample=True, learn=False)
            blue_old = BoxPilotDriver(foe_self, habit, ring, "blue", lang, z0_b, delay=a.delay, sample=True, learn=False)
            anc_net = fixed_anchors[it % len(fixed_anchors)][1] if fixed_anchors else None
            blue_anc = Driver(anc_net, ring, "blue", lang, z0_b, hint_of(m, ring.graph["track"], g["blue"], anc_net.k) if isinstance(anc_net, Pilot) else None, delay=a.delay, sample=False, learn=False) if anc_net is not None else None

            A, LP, V, Rw, AL, FO = [], [], [], [], [], []
            alive = torch.ones(N, dtype=torch.bool, device=dev)
            down = torch.zeros(N, dtype=torch.bool, device=dev)
            hit_at = torch.full((N,), -999, device=dev)
            delivered = torch.zeros(N, device=dev)
            taken = torch.zeros(N, device=dev)
            lefts = torch.zeros(N, device=dev)
            last_combo = torch.full((N,), -1, device=dev)
            punch_at = torch.full((N,), -999, device=dev)
            pay_mult = torch.ones(N, device=dev)
            ext_run = torch.zeros(N, 2, device=dev)
            threat = torch.zeros(N, 2, dtype=torch.long, device=dev)
            cool = torch.zeros(N, 2, dtype=torch.long, device=dev)
            near = torch.zeros(N, 2, device=dev)
            hp0 = torch.zeros(N, 2, 3, device=dev)
            d0 = torch.zeros(N, 2, device=dev)
            hurt = torch.zeros(N, 2, dtype=torch.bool, device=dev)
            def_at = torch.full((N,), -999, device=dev)
            slips_n = torch.zeros(N, device=dev)
            held = torch.zeros(N, dtype=torch.long, device=dev)
            steady = Steady(ring)
            d_prev = None
            amp_buf = []
            amp_sum = 0.0
            amp_cnt = 0
            flam15_sum = 0.0
            anc_cmd = torch.zeros(N, 4, device=dev)

            for t in range(T):
                red.clock = torch.stack((torch.full((N,), t / T, device=dev), (delivered - taken) / 50.0), -1)
                now_f = forced & (t < HOLD)
                fr = ring.f["red"]
                z_nxt_f = lang.write(move_lang.commands(m, torch.minimum(fr + 1, m.clip_end[m.clip_id[fr]] - 1), lk["G"])) if now_f.any() else None
                act, logp, v = red.step((now_f, z_nxt_f) if now_f.any() else None)
                FO.append(now_f)

                # Step blue squad cleanly
                blue_new.step()
                blue_old.step()
                if blue_anc is not None:
                    if t % 100 == 0:
                        k_c = torch.randint(5, (N,), device=dev)
                        anc_cmd = torch.stack(((k_c == 1) | (k_c == 2), k_c >= 3, k_c < 0, k_c < 0), -1).float()
                    blue_anc.cmd = anc_cmd
                    blue_anc.step()
                # Merge blue commands per group (grp 3 uses clip commands!)
                z_clip_b = lang.write(move_lang.commands(m, ring.f["blue"], lk["G"]))
                z_b = torch.where((grp == 0)[:, None], blue_new.z,
                      torch.where((grp == 1)[:, None], blue_old.z,
                      torch.where((grp == 2)[:, None], blue_anc.z if blue_anc is not None else blue_old.z, z_clip_b)))
                blue_new.z = z_b
                blue_old.z = z_b
                if blue_anc is not None:
                    blue_anc.z = z_b
                ring.command["blue"] = lang.read(z_b)

                ring.contacts = []
                ring.tick()
                row = steady.see(("red",))
                r = torch.zeros(N, device=dev)
                hit_now = torch.zeros(N, dtype=torch.bool, device=dev)
                landed_now = torch.zeros(N, dtype=torch.bool, device=dev)

                if ring.contacts:
                    call = torch.cat(ring.contacts)
                    call = call[striker[call[:, 6].long()]]
                    val = zone_w[call[:, 3].long()] * ((call[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * call[:, 0]
                    e, on_blue = call[:, 4].long(), call[:, 5] == 1
                    true = val.clone()
                    if d_prev is not None:
                        val = torch.where(on_blue & (d_prev[e] < 0.45 * SIZE), 0.0, val)
                    lf = left_part[call[:, 6].long()]
                    val = torch.where(on_blue & lf, val * a.left_w, val)
                    if a.vary or a.point:
                        combo = combo_of[call[:, 6].long(), call[:, 3].long()]
                        where = zone_w[call[:, 3].long()]
                        new_p = on_blue & (where > 0) & (call[:, 1] > CLOSE_LO + 0.3 * (STRIKE_V - CLOSE_LO)) & (t - punch_at[e] > 15)
                        if a.vary and new_p.any():
                            pay_mult[e[new_p]] = torch.where(
                                last_combo[e[new_p]] < 0, 1.0,
                                torch.where(combo[new_p] == last_combo[e[new_p]], 1.0 - 0.6 * a.vary, 1.0 + 0.5 * a.vary)
                            )
                        if a.point and new_p.any():
                            pt = torch.zeros(N, device=dev)
                            pt[e[new_p]] = a.point * where[new_p] * pay_mult[e[new_p]] * torch.where(lf[new_p], a.left_w, 1.0)
                            r += pt
                        if new_p.any():
                            last_combo[e[new_p]] = combo[new_p]
                            punch_at[e[new_p]] = t
                        val = torch.where(on_blue, val * pay_mult[e], val)
                    r.index_add_(0, e[on_blue], val[on_blue] / 10.0)
                    delivered.index_add_(0, e[on_blue], true[on_blue])
                    lefts.index_add_(0, e[on_blue], (true * lf)[on_blue])
                    hit_at[e[on_blue & (true > 5)]] = t
                    landed_now[e[on_blue & (true > 5)]] = True
                    hit_now[e[~on_blue & (true > 0)]] = True
                    taken.index_add_(0, e[~on_blue], true[~on_blue])
                    r.index_add_(0, e[~on_blue], -a.taken * true[~on_blue] / 10.0)

                me, op = ring.world("red"), ring.world("blue")
                rd, bd = ring.scene["red"].data, ring.scene["blue"].data
                d = (op[0][:, :2] - me[0][:, :2]).norm(dim=-1)
                if d_prev is not None:
                    r = r + 1.5 * (d_prev.clamp(min=0.68 * SIZE) - d.clamp(min=0.68 * SIZE))
                d_prev = d

                # Fast-closing head-aim reward (ONLY when fist closes > 1.2 m/s directly toward real head_yaw_link!)
                wp, wv = ring.limbs_now("red")
                if a.head_aim_w > 0:
                    opp_hd = bd.body_link_pos_w[:, head_idx]
                    opp_hd_v = bd.body_link_lin_vel_w[:, head_idx]
                    gap_h = opp_hd[:, None] - wp[:, :2]  # [N, 2, 3]
                    dd_h = gap_h.norm(dim=-1).clamp(min=1e-3)
                    vc_h = ((wv[:, :2] - opp_hd_v[:, None]) * gap_h).sum(-1) / dd_h
                    fast_aim = (vc_h - 1.2).clamp(0.0, 6.0) * torch.exp(-dd_h / (0.28 * SIZE))
                    fast_aim = fast_aim * torch.tensor([1.15, 1.0], device=dev)[None, :]
                    r = r + a.head_aim_w * fast_aim.amax(-1) * (d < 1.20 * SIZE)

                # Guard return & anti-windup & anti-lingering-dwell
                Ht = _yaw(_heading(me[1])).transpose(-1, -2)
                h_loc = mv3(Ht[:, None], wp[:, :2] - me[0][:, None])
                hv_loc = mv3(Ht[:, None], wv[:, :2] - me[2][:, None])
                idle_h = hv_loc[..., 0] < 1.0
                if a.guard > 0:
                    home = (rd.body_link_pos_w[:, head_idx][:, None] - wp[:, :2]).norm(dim=-1) < 0.30 * SIZE
                    out_h = (rd.body_link_pos_w[:, torso_idx][:, None] - wp[:, :2]).norm(dim=-1) > 0.48 * SIZE
                    r = r + a.guard * ((idle_h & home).float().sum(-1) - (idle_h & out_h).float().sum(-1)) * (d < 1.3 * SIZE)
                if a.windup > 0:
                    r = r - a.windup * (h_loc[..., 0] < -0.06 * SIZE).float().sum(-1)
                if a.dwell_pen > 0:
                    slow_ext = (h_loc[..., 0] > 0.42) & (hv_loc[..., 0].abs() < 1.2)
                    ext_run = torch.where(slow_ext, ext_run + 1, torch.zeros_like(ext_run))
                    r = r - a.dwell_pen * (ext_run > 10).float().sum(-1)

                # Clinch & facing (charge for turning away / standing too far out of range; NO free idle bonus!)
                held = torch.where(d < 0.45 * SIZE, held + 1, 0)
                r = r - 0.04 * (held > 20).float() - 0.03 * (d < 0.45 * SIZE).float()
                fwd = F.normalize(me[1][:, :2, 0], dim=-1)
                cos_face = (fwd * (op[0][:, :2] - me[0][:, :2])).sum(-1) / d.clamp(min=1e-3)
                r = r - 0.03 * (0.7 - cos_face).clamp(min=0.0) - 0.03 * (d / SIZE - 0.95).clamp(min=0.0)

                # Ali low-step lateral circling (NO flamingo lift!)
                ank_z = wp[:, 2:, 2]
                lean_deg = row["lean_deg"]
                flam15 = (ank_z.amax(-1) > 0.15 * SIZE) & (ank_z.amin(-1) < 0.11 * SIZE) & ((me[2][:, :2].norm(dim=-1) < 0.18) | (lean_deg > 14.0))
                flam15_sum += float(flam15.float().mean())
                r = r - a.flam_pen * flam15.float()
                if a.circle > 0:
                    out_v = F.normalize(me[0][:, :2] - op[0][:, :2], dim=-1)
                    side_v = (me[2][:, 0] * -out_v[:, 1] + me[2][:, 1] * out_v[:, 0]).abs().clamp(0, 1.2)
                    low_step = (1.0 - row["both_feet_planted"]) * (ank_z.amax(-1) < 0.18 * SIZE).float()
                    r = r + a.circle * side_v * low_step * (row["foot_slide_m_s"] < 0.30).float() * ((d > 0.55 * SIZE) & (d < 1.45 * SIZE)).float()

                # Ali slips & Leonard ducks + counter bonus
                if a.slip > 0:
                    bp, bv = ring.limbs_now("blue")
                    hp, hv = rd.body_link_pos_w[:, head_idx], rd.body_link_lin_vel_w[:, head_idx]
                    gap = hp[:, None] - bp[:, :2]
                    dist = gap.norm(dim=-1).clamp(min=1e-3)
                    vc = ((bv[:, :2] - hv[:, None]) * gap).sum(-1) / dist
                    arm = (vc > 1.8) & (dist < 0.45 * SIZE) & (d[:, None] < 1.15 * SIZE) & (threat == 0) & (cool == 0)
                    threat = torch.where(arm, 12, threat)
                    near = torch.where(arm, dist, torch.minimum(near, dist))
                    hp0 = torch.where(arm[..., None], hp[:, None], hp0)
                    d0 = torch.where(arm, d[:, None], d0)
                    hurt = torch.where(arm, False, hurt | hit_now[:, None])
                    shift = hp[:, None] - hp0
                    out_u = F.normalize(me[0][:, :2] - op[0][:, :2], dim=-1)[:, None]
                    sideways = (shift[..., :2] - (shift[..., :2] * out_u).sum(-1, keepdim=True) * out_u).norm(dim=-1)
                    made = (threat > 0) & (vc <= 0) & (near < 0.30 * SIZE) & ~hurt & (d[:, None] < 1.25 * SIZE) & (d[:, None] - d0 < 0.20 * SIZE) & ((sideways > 0.10 * SIZE) | (shift[..., 2] < -0.08 * SIZE))
                    r = r + a.slip * made.any(-1).float()
                    slips_n += made.sum(-1)
                    def_at = torch.where(made.any(-1), t, def_at)
                    cool = torch.where(made | ((threat == 1) & ~made), 20, (cool - 1).clamp(min=0))
                    threat = torch.where(made, 0, (threat - 1).clamp(min=0))
                    counter = landed_now & (t - def_at <= 35)
                    r = r + 2.0 * a.slip * counter.float()
                    def_at = torch.where(counter, -999, def_at)

                # Optional AMP style reward
                if disc is not None:
                    amp_buf.append(extract_frame_feat_sim_clean(ring, "red", head_idx))
                    if len(amp_buf) >= 5:
                        snip = torch.cat((amp_buf[-5], amp_buf[-3], amp_buf[-1]), dim=-1)
                        d_rew = disc.amp_reward(snip)
                        r = r + a.amp_w * d_rew
                        amp_sum += float(d_rew.mean())
                        amp_cnt += 1

                # Steadiness, lean, knockdown, falls, sphere push regularization
                kd = (op[0][:, 2] < FALL_Z * SIZE) & ~down & (t - hit_at < 50)
                down |= op[0][:, 2] < FALL_Z * SIZE
                fell = (me[0][:, 2] < FALL_Z * SIZE) & alive
                r = r - a.steady * ((row["foot_slide_m_s"] - 0.22).clamp(min=0) + ((row["joint_jerk_rad_s2"] - 25.0).clamp(min=0) / 50.0 if "joint_jerk_rad_s2" in row else 0.0))
                r = r + 5.0 * kd.float() - 5.0 * fell.float() - 0.12 * (1.0 - me[1][:, 2, 2]) - a.stay * act.square().mean(-1)
                if a.win > 0:
                    r = r + a.win * torch.tanh((delivered - taken) / 40.0) * (fell | (t == T - 1)).float()

                A.append(act)
                LP.append(logp)
                V.append(v)
                Rw.append(r * alive.float())
                AL.append(alive.clone())
                alive &= ~fell
            ring.command.clear()

            B = {
                "s": torch.stack(red.S, 1), "o": torch.stack(red.O, 1), "z": torch.stack(red.Z, 1),
                "k": torch.stack(red.K, 1), "a": torch.stack(A, 1), "lp": torch.stack(LP, 1),
                "v": torch.stack(V, 1), "r": torch.stack(Rw, 1), "alive": torch.stack(AL, 1),
                "f": torch.stack(FO, 1),
            }
            live = B["alive"].float()
            nxt = torch.cat((live[:, 1:], torch.zeros(N, 1, device=dev)), 1)
            adv, gae = torch.zeros_like(B["r"]), 0.0
            for t in range(T - 1, -1, -1):
                nv = B["v"][:, t + 1] if t + 1 < T else B["v"][:, t]
                delta = B["r"][:, t] + a.gamma * nxt[:, t] * nv - B["v"][:, t]
                gae = delta + a.gamma * 0.95 * nxt[:, t] * gae
                adv[:, t] = gae
            ret = adv + B["v"]
            adv = (adv - adv[live.bool()].mean()) / (adv[live.bool()].std() + 1e-6)
            ahead = pol.no(B["o"])[:, AHEAD:]

        pol.train()
        moved = 0.0
        copy_val = 0.0
        for _ in range(4):
            if a.kl and moved > a.kl:
                break
            for idx_mb in torch.randperm(N, device=dev).chunk(4):
                if a.kl and moved > a.kl:
                    break
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mu, v, guess, _ = pol(B["s"][idx_mb], B["o"][idx_mb], B["z"][idx_mb], None, B["k"][idx_mb])
                w = live[idx_mb]
                fo = B["f"][idx_mb].float()
                std = pol.log_std.exp()
                copy_loss = ((mu.float() - B["a"][idx_mb]).square().mean(-1) * fo * w).sum() / (fo * w).sum().clamp(min=1.0)
                lp_now = torch.distributions.Normal(mu.float(), std).log_prob(B["a"][idx_mb]).sum(-1)
                ratio = (lp_now - B["lp"][idx_mb]).exp()
                pg = -(torch.min(ratio * adv[idx_mb], ratio.clamp(0.8, 1.2) * adv[idx_mb]) * w * (1.0 - fo)).sum() / (w * (1.0 - fo)).sum().clamp(min=1.0)
                moved = float(((ratio - 1.0 - ratio.log()) * w * (1.0 - fo)).sum().detach() / (w * (1.0 - fo)).sum().clamp(min=1.0))
                vl = ((v.float() - ret[idx_mb]).square() * w).sum() / w.sum().clamp(min=1.0)
                gl = ((guess.float()[:, :-AHEAD] - ahead[idx_mb]).square().mean(-1) * w[:, AHEAD:]).sum() / w[:, AHEAD:].sum().clamp(min=1.0)
                opt.zero_grad()
                (pg + 0.5 * vl + 0.4 * gl + 1.5 * copy_loss).backward()
                nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
                opt.step()
                pol.log_std.data.clamp_(min=math.log(0.08), max=math.log(0.28))
                copy_val = float(copy_loss.detach())

        if (it + 1) % 15 == 0:
            self_pool.append(copy.deepcopy(pol.state_dict()))
            if len(self_pool) > 8:
                self_pool.pop(0)

        if (it + 1) % 5 == 0 or it == a.iters - 1:
            st = steady.report()
            print(json.dumps({
                "it": it + 1, "min": round((time.time() - t0) / 60, 1),
                "rew": round(B["r"].sum(1).mean().item(), 2),
                "landed": round(delivered.mean().item(), 2),
                "taken": round(taken.mean().item(), 2),
                "net": round((delivered - taken).mean().item(), 2),
                "left_sh": round((lefts.sum() / delivered.sum().clamp(min=1e-6)).item(), 3),
                "fell": round((~alive).float().mean().item(), 4),
                "slips": round(slips_n.mean().item(), 3),
                "flam15_pct": round(100.0 * flam15_sum / T, 3),
                "amp_D": round(amp_sum / max(1, amp_cnt), 3) if disc is not None else None,
                "act_abs": round(B["a"].abs().mean().item(), 3),
                "kl": round(moved, 4),
            } | st), flush=True)

        if (it + 1) % 30 == 0 or it == a.iters - 1:
            torch.save({
                "net": pol.state_dict(), "ds": ds, "do": do, "dz": move_lang.Z, "d": 384, "layers": 2,
                "habit_path": a.habit, "amp_ckpt": a.amp_ckpt, "amp_w": a.amp_w,
                "ckpt": a.ckpt, "lang": a.lang, "it": it + 1, "box_pilot": True,
                "args": vars(a),
            }, a.out)
    print(f"SAVED {a.out} in {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
