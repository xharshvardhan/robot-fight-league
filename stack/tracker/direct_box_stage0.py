"""Session 47 Stage 0 — DirectBoxTracker 50 Hz PPO + box_amp_v3 Gate (direct_box_stage0.py).

Keeps frozen h2_v2d_ar18 as the low-level standing/locomotion tracker (0% falls from iter 0),
removes CMU habit_k2, MSE BoxHabit, and discrete 16-move skill_v4, and trains a compact 50 Hz
RL policy controlling BOTH:
  1. Continuous dz on the verified move_v1.pt (data/box_h2) boxing manifold S^31 (with soft
     geodesic tether to curated clip_z frames so z never wanders into latent holes).
  2. Smooth-filtered bounded upper-body joint aiming residual delta_a_upper (waist + L/R arms;
     ALL 12 leg joints strictly 0.0) via Ring.residual["red"].
Shaped by the verified DuoBox AMP style discriminator logs/box_amp_v3.pt (on the training machine).

Stage 0 Drill (5 x 1.0 s = 5.0 s episodes, randomized order every reset):
  0: STRIKE_LEFT  - snap left fist to moving 3D head target (<10 cm, >=4 m/s), retract to guard
  1: STRIKE_RIGHT - snap right fist to moving 3D head target (<10 cm, >=4 m/s), retract to guard
  2: CIRCLE_LEFT  - orbit left >=30 deg around virtual opponent keeping range, guard, facing
  3: CIRCLE_RIGHT - orbit right >=30 deg around virtual opponent keeping range, guard, facing
  4: SLIP_DUCK    - slip/duck head >=18 cm off incoming virtual punch line (no straight-back lean)

LOCKED Stage 0 Gate (evaluated on held-out seed 999, N=256 bouts = 1280 trials, sample=False):
  - Standing & kills (all ticks): down == 0.0% (stand >= 0.990), jerk <= 35.0, flat_feet <= 0.85,
    flam19_pct <= 0.10%, flam15_pct <= 1.0%, amp_D >= 0.55.
  - Skill bars: within_10cm_target >= 30.0%, corr_y >= 0.60, corr_z >= 0.50,
    left_share in [0.25, 0.75], peak_speed >= 4.0 m/s, angle_shift >= 30.0 deg, slip_disp >= 18.0 cm.
Hard wall-clock budget cap: --max_min (default 36 min; total Stage 0 <= 0.80 GPU hrs).
"""
import argparse
import json
import math
import os
import re
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from box_amp import extract_frame_feat_sim_clean, load_box_amp
from brain import Norm, Steady
from ring import FALL_Z, SIZE, Ring, _heading, _wrap, _yaw
from strike_aim import upper_body_mask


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


def pearson_r(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() < 5:
        return 0.0
    a0 = a.float() - a.float().mean()
    b0 = b.float() - b.float().mean()
    den = (a0.square().sum() * b0.square().sum()).sqrt().clamp(min=1e-8)
    return float((a0 * b0).sum().div(den).item())


class DirectBoxNet(nn.Module):
    """Compact 50 Hz policy outputting [dz (32), delta_a_upper (J_u)] directly over frozen h2_v2d_ar18."""

    def __init__(self, d_obs: int, d_act: int, hidden: int = 384, init_std: float = 0.25):
        super().__init__()
        self.d_obs, self.d_act, self.hidden = d_obs, d_act, hidden
        self.norm = Norm(d_obs)
        self.pi = nn.Sequential(
            nn.Linear(d_obs, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, d_act),
        )
        self.v = nn.Sequential(
            nn.Linear(d_obs, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.normal_(self.pi[-1].weight, std=1e-3)
        nn.init.zeros_(self.pi[-1].bias)
        nn.init.zeros_(self.v[-1].weight)
        nn.init.zeros_(self.v[-1].bias)
        self.log_std = nn.Parameter(torch.full((d_act,), math.log(init_std)))

    def forward(self, x: torch.Tensor):
        z = self.norm(x)
        mu = torch.tanh(self.pi(z))
        std = self.log_std.clamp(math.log(0.04), math.log(0.55)).exp()
        return torch.distributions.Normal(mu, std), self.v(z).squeeze(-1)

    def act_mean(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.pi(self.norm(x)))


def build_curated_z_bank(m, lk, dev):
    """Curated upright boxing manifold vectors on move_v1.pt S^31 (subsample every 2nd frame for fast kNN)."""
    clip_z = lk["clip_z"].to(dev)
    clip_id = lk["clip_id"].to(dev)
    upright = m.root_p[:, 2] > 0.65 * SIZE
    good = torch.zeros_like(upright)
    for i, nm in enumerate(m.names):
        if any(k in nm.lower() for k in ("box", "guard", "punch", "jab", "cross", "hook", "upper", "slip", "duck", "weave", "foot", "step", "circle")):
            good |= (clip_id == i)
    if good.sum() < 500:
        good = torch.ones_like(upright)
    idx = torch.nonzero(good & upright, as_tuple=False).squeeze(-1)
    stride = max(1, len(idx) // 4096)
    idx = idx[::stride][:4096]
    return F.normalize(clip_z[idx], dim=-1)


class Stage0Env:
    """50 Hz Moving-Target 3D Head-Aiming, Circling, and Slip/Duck Drill in Ring (h2_v2d_ar18 frozen)."""

    SEG_TICKS = 50
    N_SEGS = 5
    EP_TICKS = SEG_TICKS * N_SEGS  # 250 ticks = 5.0 s

    def __init__(self, ring, lang, lk, disc, amp_w=0.22, step_z=0.22, max_res=0.85, res_alpha=0.45, tether=0.08,
                 cos_floor=0.0, motion_amp=False, v3_shape=False):
        self.ring, self.lang, self.lk, self.disc = ring, lang, lk, disc
        self.dev, self.N, self.J = ring.dev, ring.N, ring.J
        self.amp_w = amp_w
        self.step_z = step_z
        self.max_res = max_res
        self.res_alpha = res_alpha
        self.tether = tether
        self.cos_floor = cos_floor
        self.motion_amp = motion_amp
        self.v3_shape = v3_shape

        self.jmask = upper_body_mask(ring.robot.joint_names, leg_scale=0.0, dev=self.dev)
        self.u_idx = torch.nonzero(self.jmask > 0, as_tuple=False).squeeze(-1)
        self.J_u = int(self.u_idx.numel())
        self.d_act = 32 + self.J_u

        bn = [x.split("/")[-1] for x in ring.scene["red"].body_names]
        self.head_idx = bn.index(next(b for b in bn if b in ("head_yaw_link", "head_link")))
        self.z_bank = build_curated_z_bank(ring.motion, lk, self.dev)
        self.z_guard = lang.write(move_lang.commands(ring.motion, ring.starts[:1], lk["G"]))[0]
        with torch.no_grad():
            g_b, t_b = lang.read(self.z_guard.expand(self.N, -1))
            self.blue_cmd = (g_b.detach(), t_b.detach())
        self.ids = torch.arange(self.N, device=self.dev)
        self.reset_ring = ring.reset

        # Persistent buffers
        self.z = torch.zeros(self.N, 32, device=self.dev)
        self.a_res_u = torch.zeros(self.N, self.J_u, device=self.dev)
        self.a_res_full = torch.zeros(self.N, self.J, device=self.dev)
        self.amp_buf = []
        self.own_head_z0 = torch.full((self.N,), 1.55, device=self.dev)

        # Segment state
        self.mode_seq = torch.zeros(self.N, self.N_SEGS, dtype=torch.long, device=self.dev)
        self.mode = torch.zeros(self.N, dtype=torch.long, device=self.dev)
        self.seg_t = torch.zeros(self.N, dtype=torch.long, device=self.dev)
        self.opp_xy = torch.zeros(self.N, 2, device=self.dev)
        self.seg_p0 = torch.zeros(self.N, 3, device=self.dev)
        self.seg_hd0 = torch.zeros(self.N, device=self.dev)
        self.seg_h0 = torch.zeros(self.N, 3, device=self.dev)
        self.y0 = torch.zeros(self.N, device=self.dev)
        self.y_amp = torch.zeros(self.N, device=self.dev)
        self.y_frq = torch.zeros(self.N, device=self.dev)
        self.y_phi = torch.zeros(self.N, device=self.dev)
        self.z0 = torch.zeros(self.N, device=self.dev)
        self.z_amp = torch.zeros(self.N, device=self.dev)
        self.z_frq = torch.zeros(self.N, device=self.dev)
        self.z_phi = torch.zeros(self.N, device=self.dev)
        self.x0 = torch.zeros(self.N, device=self.dev)
        self.x_amp = torch.zeros(self.N, device=self.dev)
        self.x_phi = torch.zeros(self.N, device=self.dev)
        self.struck = torch.zeros(self.N, dtype=torch.bool, device=self.dev)
        self.prev_theta = torch.zeros(self.N, device=self.dev)
        self.init_theta = torch.zeros(self.N, device=self.dev)
        self.evade_done = torch.zeros(self.N, dtype=torch.bool, device=self.dev)
        self.prev_qd = torch.zeros(self.N, self.J, device=self.dev)
        self.prev_qdd = torch.zeros(self.N, self.J, device=self.dev)

        # Probe observation dim once
        self.reset_all(seed=0)
        self.d_obs = int(self.get_obs().shape[-1])

    def _place_side(self, side, g, xy, hd):
        m = self.ring.motion
        self.ring._anchor(side, self.ids, g, xy, hd)
        p, R, v, w, q, qd = m.ref_state(g)
        e = self.ring.scene[side]
        e.write_root_link_pose_to_sim(torch.cat((mv3(self.ring.Y[side], p) + self.ring.o[side], mat_to_quat(self.ring.Y[side] @ R)), -1))
        e.write_root_link_velocity_to_sim(torch.cat((mv3(self.ring.Y[side], v), mv3(self.ring.Y[side], w)), -1))
        e.write_joint_position_to_sim(q)
        e.write_joint_velocity_to_sim(qd)
        e.set_joint_position_target(q)

    def reset_all(self, seed=None):
        if seed is not None:
            torch.manual_seed(seed)
        ring, m, N, dev = self.ring, self.ring.motion, self.N, self.dev
        ring.reset = self.reset_ring
        ring.reset(self.ids)
        ring.reset = lambda i: None

        g_r = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
        g_b = ring.starts[:1].expand(N)
        hd_r = math.radians(20.0) * (2.0 * torch.rand(N, device=dev) - 1.0)
        self._place_side("red", g_r, torch.zeros(N, 2, device=dev), hd_r)
        # Park blue 20 m away so zero collision interference while keeping exact Ring physics
        xy_b = torch.stack((torch.full((N,), 20.0, device=dev), torch.zeros(N, device=dev)), -1)
        self._place_side("blue", g_b, xy_b, torch.full((N,), math.pi, device=dev))
        ring.sim.forward()
        ring.fresh[:] = True
        ring.seen.clear()
        ring.in_view.clear()
        ring.residual.clear()

        self.z = self.lang.write(move_lang.commands(m, g_r, self.lk["G"]))
        self.a_res_u.zero_()
        self.a_res_full.zero_()
        self.own_head_z0 = ring.scene["red"].data.body_link_pos_w[:, self.head_idx, 2].clone().clamp(1.35, 1.75)
        self.prev_qd = ring.world("red")[5].clone()
        self.prev_qdd.zero_()

        f0 = extract_frame_feat_sim_clean(ring, "red", self.head_idx)
        self.amp_buf = [f0.clone() for _ in range(5)]

        # Random permutation of the 5 modes per episode so every episode trains all 5 skills equally
        self.mode_seq = torch.argsort(torch.rand(N, self.N_SEGS, device=dev), dim=-1)
        self.start_segment(0)

    def start_segment(self, seg_idx: int):
        N, dev = self.N, self.dev
        self.mode = self.mode_seq[:, seg_idx]
        self.seg_t.zero_()
        p, R = self.ring.world("red")[:2]
        hd = _heading(R)
        self.seg_p0 = p.clone()
        self.seg_hd0 = hd.clone()
        self.seg_h0 = self.ring.scene["red"].data.body_link_pos_w[:, self.head_idx].clone()

        # Virtual opponent center along current heading
        r_opp = torch.where((self.mode == 2) | (self.mode == 3),
                            torch.full((N,), 1.05, device=dev),
                            0.84 + 0.20 * torch.rand(N, device=dev))
        self.opp_xy = p[:, :2] + r_opp[:, None] * torch.stack((torch.cos(hd), torch.sin(hd)), -1)

        # Smoothly moving 3D head target parameters (in segment-start heading frame)
        self.x0 = 0.62 + 0.24 * torch.rand(N, device=dev)         # [0.62, 0.86] m reach depth
        self.x_amp = 0.03 + 0.04 * torch.rand(N, device=dev)
        self.x_phi = 2.0 * math.pi * torch.rand(N, device=dev)
        self.y0 = -0.20 + 0.40 * torch.rand(N, device=dev)        # [-0.20, +0.20] m base lateral
        self.y_amp = 0.06 + 0.07 * torch.rand(N, device=dev)      # +/- 0.06..0.13 m lateral oscillation
        self.y_frq = 0.6 + 0.7 * torch.rand(N, device=dev)
        self.y_phi = 2.0 * math.pi * torch.rand(N, device=dev)
        self.z0 = -0.22 + 0.30 * torch.rand(N, device=dev)        # [-0.22, +0.08] m rel own head_z
        self.z_amp = 0.04 + 0.05 * torch.rand(N, device=dev)
        self.z_frq = 0.5 + 0.6 * torch.rand(N, device=dev)
        self.z_phi = 2.0 * math.pi * torch.rand(N, device=dev)

        self.struck.zero_()
        self.evade_done.zero_()
        th0 = torch.atan2(p[:, 1] - self.opp_xy[:, 1], p[:, 0] - self.opp_xy[:, 0])
        self.init_theta = th0.clone()
        self.prev_theta = th0.clone()

    def _target_and_threat_world(self):
        """Return (tgt_head_w, tgt_head_vw, tgt_chest_w, inc_fist_w, inc_fist_vw) in world frame."""
        t_s = self.seg_t.float() * 0.02
        c0, s0 = torch.cos(self.seg_hd0), torch.sin(self.seg_hd0)

        # Moving 3D head target in segment-start frame -> world frame
        lx = self.x0 + self.x_amp * torch.sin(2.0 * math.pi * 0.6 * t_s + self.x_phi)
        lvx = self.x_amp * (2.0 * math.pi * 0.6) * torch.cos(2.0 * math.pi * 0.6 * t_s + self.x_phi)
        ly = self.y0 + self.y_amp * torch.sin(2.0 * math.pi * self.y_frq * t_s + self.y_phi)
        lvy = self.y_amp * (2.0 * math.pi * self.y_frq) * torch.cos(2.0 * math.pi * self.y_frq * t_s + self.y_phi)
        lz = self.own_head_z0 + self.z0 + self.z_amp * torch.sin(2.0 * math.pi * self.z_frq * t_s + self.z_phi)
        lvz = self.z_amp * (2.0 * math.pi * self.z_frq) * torch.cos(2.0 * math.pi * self.z_frq * t_s + self.z_phi)

        # For circle/slip modes, anchor virtual opponent head above opp_xy
        is_strike = (self.mode == 0) | (self.mode == 1)
        wx_s = self.seg_p0[:, 0] + c0 * lx - s0 * ly
        wy_s = self.seg_p0[:, 1] + s0 * lx + c0 * ly
        wvx_s = c0 * lvx - s0 * lvy
        wvy_s = s0 * lvx + c0 * lvy

        tgt_head_w = torch.stack((
            torch.where(is_strike, wx_s, self.opp_xy[:, 0]),
            torch.where(is_strike, wy_s, self.opp_xy[:, 1]),
            torch.where(is_strike, lz, self.own_head_z0),
        ), -1)
        tgt_head_vw = torch.stack((
            torch.where(is_strike, wvx_s, torch.zeros_like(wvx_s)),
            torch.where(is_strike, wvy_s, torch.zeros_like(wvy_s)),
            torch.where(is_strike, lvz, torch.zeros_like(lvz)),
        ), -1)
        tgt_chest_w = tgt_head_w.clone()
        tgt_chest_w[:, 2] -= 0.35 * SIZE

        # Virtual incoming punch during mode 4 (SLIP_DUCK): launches at t=4, peaks through seg_h0 at t=22, retracts t=38
        guard_w = torch.stack((self.opp_xy[:, 0], self.opp_xy[:, 1], self.own_head_z0 - 0.12), -1)
        ray = self.seg_h0 - guard_w
        # Smooth triangular/bell extension alpha in [0, 1.15] peaking at tick 22
        u_fwd = ((self.seg_t.float() - 4.0) / 18.0).clamp(0.0, 1.0)
        u_ret = ((38.0 - self.seg_t.float()) / 14.0).clamp(0.0, 1.0)
        ext = torch.where(self.mode == 4, torch.minimum(u_fwd, u_ret) * 1.10, torch.zeros_like(u_fwd))
        d_ext = torch.where((self.mode == 4) & (self.seg_t >= 4) & (self.seg_t <= 22),
                            torch.full_like(u_fwd, 1.10 / (18.0 * 0.02)),
                            torch.where((self.mode == 4) & (self.seg_t > 22) & (self.seg_t <= 38),
                                        torch.full_like(u_fwd, -1.10 / (14.0 * 0.02)),
                                        torch.zeros_like(u_fwd)))
        inc_fist_w = guard_w + ext[:, None] * ray
        inc_fist_vw = d_ext[:, None] * ray
        return tgt_head_w, tgt_head_vw, tgt_chest_w, inc_fist_w, inc_fist_vw

    def get_obs(self) -> torch.Tensor:
        ring = self.ring
        p, R, v, w = ring.world("red")[:4]
        Ht = _yaw(_heading(R)).transpose(-1, -2)
        o = ring.mdp.obs(ring._in_ref("red"), ring.a_prev["red"], ring.xi, ring.f["red"])[:, :-6]
        lp, lv = ring.limbs_now("red")
        lp_loc = mv3(Ht[:, None], lp - p[:, None]).flatten(1)
        lv_loc = mv3(Ht[:, None], lv - v[:, None]).flatten(1)
        hd_w = ring.scene["red"].data.body_link_pos_w[:, self.head_idx]
        hd_loc = mv3(Ht, hd_w - p)
        up_loc = mv3(Ht, R[:, :, 2])

        th_w, th_v, tc_w, if_w, if_v = self._target_and_threat_world()
        th_loc = mv3(Ht, th_w - p)
        th_vloc = mv3(Ht, th_v - v)
        tc_loc = mv3(Ht, tc_w - p)
        if_loc = mv3(Ht, if_w - p)
        if_vloc = mv3(Ht, if_v - v)

        # Direct fist-to-target error vectors in heading frame (crystal-clear closed-loop feedback!)
        lw_err = mv3(Ht, th_w - lp[:, 0])
        rw_err = mv3(Ht, th_w - lp[:, 1])

        m_oh = F.one_hot(self.mode, num_classes=5).float()
        phase = torch.stack((
            self.seg_t.float() / float(self.SEG_TICKS),
            self.struck.float(),
        ), -1)
        return torch.cat((
            o, lp_loc, lv_loc, hd_loc, up_loc, p[:, 2:3], mv3(Ht, v),
            self.z, self.a_res_u,
            th_loc, th_vloc, tc_loc, if_loc, if_vloc, lw_err, rw_err,
            m_oh, phase,
        ), -1)

    @torch.no_grad()
    def step(self, raw_act: torch.Tensor):
        """Apply [dz (32), raw_u (J_u)], step Ring 1 tick (0.02 s), compute reward & metrics."""
        ring, N, dev = self.ring, self.N, self.dev
        dz = raw_act[:, :32]
        du = raw_act[:, 32:]

        # 1. Smooth geodesic step on move_v1.pt S^31 with optional deadzone manifold cap (zero drag inside cos>=cos_floor!)
        z_raw = F.normalize(self.z + self.step_z * dz, dim=-1)
        cos_all = z_raw @ self.z_bank.T
        max_cos, nn_idx = cos_all.max(dim=-1)
        z_near = self.z_bank[nn_idx]
        if self.cos_floor > 0.0:
            dot = max_cos.clamp(-1.0, 1.0).unsqueeze(-1)
            perp = z_raw - dot * z_near
            perp_n = perp.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            z_cap = self.cos_floor * z_near + math.sqrt(max(0.0, 1.0 - self.cos_floor ** 2)) * (perp / perp_n)
            self.z = torch.where((max_cos < self.cos_floor).unsqueeze(-1), F.normalize(z_cap, dim=-1), z_raw)
            max_cos = torch.maximum(max_cos, torch.full_like(max_cos, self.cos_floor))
        else:
            self.z = F.normalize((1.0 - self.tether) * z_raw + self.tether * z_near, dim=-1)

        # 2. Smooth low-pass filtered upper-body residual (legs strictly 0.0!)
        a_prev_u = self.a_res_u.clone()
        self.a_res_u = (1.0 - self.res_alpha) * self.a_res_u + self.res_alpha * (self.max_res * du)
        self.a_res_full.zero_()
        self.a_res_full[:, self.u_idx] = self.a_res_u

        # 3. Command frozen h2_v2d_ar18 low-level tracker + residual and tick simulator
        ring.command["red"] = self.lang.read(self.z)
        ring.command["blue"] = self.blue_cmd
        ring.residual["red"] = lambda o, act: act + self.a_res_full
        ring.tick()

        # 4. Read exact post-step kinematics
        p, R, v, w, q, qd = ring.world("red")
        Ht = _yaw(_heading(R)).transpose(-1, -2)
        lp, lv = ring.limbs_now("red")  # [N, 4, 3]: LW, RW, LA, RA
        hd_w = ring.scene["red"].data.body_link_pos_w[:, self.head_idx]
        th_w, th_v, tc_w, if_w, if_v = self._target_and_threat_world()

        # Exact tick jerk (matches Steady.see formula in brain.py!)
        jerk_tick = (qd - self.prev_qd).abs().mean(-1) * 50.0
        self.prev_qd = qd.clone()

        # Verified box_amp_v3 style reward
        feat = extract_frame_feat_sim_clean(ring, "red", self.head_idx)
        self.amp_buf.append(feat)
        if len(self.amp_buf) > 5:
            self.amp_buf.pop(0)
        snip = torch.cat((self.amp_buf[-5], self.amp_buf[-3], self.amp_buf[-1]), dim=-1)
        amp_d = self.disc.amp_reward(snip)

        # Cheekbone guard targets in world frame (left cheek & right cheek ahead of own head)
        fwd_w = R[:, :, 0]
        lft_w = R[:, :, 1]
        up_w = R[:, :, 2]
        cheek_l = hd_w + 0.16 * fwd_w + 0.12 * lft_w - 0.10 * up_w
        cheek_r = hd_w + 0.16 * fwd_w - 0.12 * lft_w - 0.10 * up_w
        d_l_chk = (lp[:, 0] - cheek_l).norm(dim=-1)
        d_r_chk = (lp[:, 1] - cheek_r).norm(dim=-1)

        # ----- Mode-specific rewards -----
        r = torch.zeros(N, device=dev)

        # Modes 0 & 1: STRIKE_LEFT / STRIKE_RIGHT
        is_sl = (self.mode == 0)
        is_sr = (self.mode == 1)
        is_st = is_sl | is_sr
        cmd_p = torch.where(is_sl[:, None], lp[:, 0], lp[:, 1])
        cmd_v = torch.where(is_sl[:, None], lv[:, 0], lv[:, 1])
        oth_chk = torch.where(is_sl, d_r_chk, d_l_chk)
        cmd_chk = torch.where(is_sl, d_l_chk, d_r_chk)

        gap = th_w - cmd_p
        d_tgt = gap.norm(dim=-1)
        u_gap = gap / d_tgt.clamp(min=1e-4)[:, None]
        v_close = (cmd_v * u_gap).sum(-1).clamp(min=0.0)
        cmd_spd = cmd_v.norm(dim=-1)

        launch = is_st & (~self.struck) & (self.seg_t <= 32)
        retract = is_st & (self.struck | (self.seg_t > 32))

        hit_now = launch & (d_tgt < 0.10) & (cmd_spd >= 3.0)
        self.struck |= hit_now
        cmd_x = mv3(Ht, cmd_p - p)[:, 0]

        if self.v3_shape:
            r_st = (
                launch.float() * (
                    0.35 * torch.exp(-4.0 * d_tgt) * (cmd_spd >= 1.8).float()
                    + 0.85 * torch.exp(-10.0 * d_tgt) * (cmd_spd >= 2.5).float()
                    + 0.40 * v_close.clamp(0.0, 7.0) * (d_tgt < 0.85).float()
                    + 0.12 * torch.exp(-4.0 * oth_chk)
                )
                + hit_now.float() * (14.0 + 1.0 * (cmd_spd - 3.0).clamp(0.0, 3.0))
                + retract.float() * (
                    0.65 * torch.exp(-5.0 * cmd_chk)
                    + 0.12 * torch.exp(-4.0 * oth_chk)
                    - 0.35 * (cmd_x - 0.40).clamp(min=0.0)
                )
            )
        else:
            r_st = (
                launch.float() * (
                    0.15 * torch.exp(-3.5 * d_tgt) * (cmd_spd >= 1.5).float()
                    + 0.55 * v_close.clamp(0.0, 8.0) * (d_tgt < 0.85).float()
                    + 0.12 * torch.exp(-4.0 * oth_chk)
                )
                + hit_now.float() * (12.0 + 1.5 * (cmd_spd - 3.0).clamp(0.0, 4.0))
                + retract.float() * (
                    0.45 * torch.exp(-4.5 * cmd_chk)
                    + 0.12 * torch.exp(-4.0 * oth_chk)
                )
            )
        # Keep facing virtual target during strikes
        to_opp = self.opp_xy - p[:, :2]
        bear_opp = torch.atan2(to_opp[:, 1], to_opp[:, 0])
        cos_face = torch.cos(_wrap(bear_opp - _heading(R)))
        r_st += is_st.float() * 0.08 * cos_face.clamp(min=0.0)
        r += r_st

        # Modes 2 & 3: CIRCLE_LEFT / CIRCLE_RIGHT (from opp center, stepping robot-left decreases theta)
        is_cl = (self.mode == 2)
        is_cr = (self.mode == 3)
        is_ci = is_cl | is_cr
        sgn_c = torch.where(is_cl, -torch.ones(N, device=dev), torch.ones(N, device=dev))
        theta = torch.atan2(p[:, 1] - self.opp_xy[:, 1], p[:, 0] - self.opp_xy[:, 0])
        d_th = _wrap(theta - self.prev_theta)
        self.prev_theta = theta
        dist_xy = (p[:, :2] - self.opp_xy).norm(dim=-1)
        both_flat = (lp[:, 2:, 2] < 0.11 * SIZE).all(-1).float()
        c_gain = 16.0 if self.v3_shape else 14.0
        c_flat = 0.18 if self.v3_shape else 0.12
        r_ci = is_ci.float() * (
            c_gain * (sgn_c * d_th).clamp(-0.04, 0.10)
            + 0.18 * torch.exp(-4.0 * (dist_xy - 1.05).square())
            + 0.18 * cos_face.clamp(min=0.0)
            + 0.12 * torch.exp(-3.5 * 0.5 * (d_l_chk + d_r_chk))
            - c_flat * both_flat
        )
        r += r_ci

        # Mode 4: SLIP_DUCK incoming virtual punch
        is_ev = (self.mode == 4)
        guard_w = torch.stack((self.opp_xy[:, 0], self.opp_xy[:, 1], self.own_head_z0 - 0.12), -1)
        u_att = self.seg_h0 - guard_w
        u_att = u_att / u_att.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        # Orthogonal lateral + vertical duck clearance off the punch ray (excluding straight-back retreat!)
        dh = hd_w - self.seg_h0
        retreat = (dh * u_att).sum(-1)                          # >0 means backed straight away along punch line
        perp_v = dh - retreat[:, None] * u_att
        # Keep lateral slip + downward duck (do not reward jumping upward)
        perp_lat_xy = perp_v[:, :2].norm(dim=-1)
        drop_z = (self.seg_h0[:, 2] - hd_w[:, 2]).clamp(min=0.0)
        clear = torch.sqrt(perp_lat_xy.square() + drop_z.square() + 1e-8)

        in_win = is_ev & (self.seg_t >= 12) & (self.seg_t <= 28)
        lean_deg = torch.rad2deg(torch.acos(R[:, 2, 2].clamp(-1, 1)))
        clean_slip = is_ev & (self.seg_t == 22) & (clear >= 0.18) & (retreat < 0.25) & (lean_deg < 34.0) & (~self.evade_done)
        self.evade_done |= clean_slip
        r_ev = (
            in_win.float() * (
                0.55 * (clear / 0.22).clamp(0.0, 1.35)
                - 0.28 * (retreat - 0.14).clamp(min=0.0)
                + 0.12 * torch.exp(-3.5 * 0.5 * (d_l_chk + d_r_chk))
            )
            + clean_slip.float() * 6.0
            + (is_ev & ~in_win).float() * (0.12 * torch.exp(-3.5 * 0.5 * (d_l_chk + d_r_chk)) + 0.08 * cos_face.clamp(min=0.0))
        )
        r += r_ev

        # ----- Global AMP Style, Smoothness & Safety -----
        m19, m15 = flamingo_masks(ring, "red")
        down = p[:, 2] < FALL_Z * SIZE
        if self.motion_amp:
            amp_gate = torch.ones(N, device=dev)
            amp_gate = torch.where(launch, (cmd_spd >= 2.2).float(), amp_gate)
            amp_gate = torch.where(is_ci, ((both_flat < 0.5) | (sgn_c * d_th > 0.008)).float(), amp_gate)
            amp_gate = torch.where(in_win, ((clear >= 0.10) & (retreat < 0.25)).float(), amp_gate)
            r += self.amp_w * amp_d * amp_gate
        else:
            r += self.amp_w * amp_d
        if self.v3_shape:
            r -= 0.04 * both_flat * (~(m15 | m19)).float()
            r -= 0.08 * (lean_deg - 24.0).clamp(min=0.0)
            r -= 0.06 * (self.a_res_u - a_prev_u).square().mean(-1)
            r -= 0.008 * self.a_res_u.square().mean(-1)
            r -= 0.35 * m15.float() + 1.00 * m19.float()
            r -= 8.0 * down.float()
        else:
            r -= 0.04 * (1.0 - max_cos).clamp(min=0.08)
            r -= 0.015 * (self.a_res_u - a_prev_u).square().mean(-1)
            r -= 0.005 * self.a_res_u.square().mean(-1)
            r -= 0.30 * m15.float() + 0.80 * m19.float()
            r -= 6.0 * down.float()

        self.seg_t += 1
        info = {
            "amp_d": amp_d,
            "m19": m19,
            "m15": m15,
            "down": down,
            "d_tgt": d_tgt,
            "cmd_spd": cmd_spd,
            "cmd_p": cmd_p,
            "th_w": th_w,
            "clear": clear,
            "retreat": retreat,
            "theta": theta,
            "max_cos": max_cos,
            "lp": lp,
            "p": p,
            "R": R,
        }
        return r, down, info


@torch.no_grad()
def evaluate_stage0(env: Stage0Env, net: DirectBoxNet, seed: int = 999):
    """Held-out deterministic Stage 0 audit measuring EVERY locked standing, kill, aiming, angle, and slip bar."""
    net.eval()
    env.reset_all(seed=seed)
    N, dev = env.N, env.dev
    steady = Steady(env.ring)

    down_any = torch.zeros(N, dtype=torch.bool, device=dev)
    amp_sum = f19_sum = f15_sum = cos_sum = 0.0
    ticks = 0

    # Per-strike-trial collectors (for modes 0 & 1)
    st_min_d = []
    st_peak_v = []
    st_is_left = []
    st_fist_y = []
    st_tgt_y = []
    st_fist_z = []
    st_tgt_z = []
    st_dwell_ticks = []

    # Per-circle & per-slip collectors
    ang_shifts = []
    slip_clears = []

    for seg in range(env.N_SEGS):
        if seg > 0:
            env.start_segment(seg)
        mode = env.mode.clone()
        is_sl = (mode == 0)
        is_sr = (mode == 1)
        is_st = is_sl | is_sr
        is_cl = (mode == 2)
        is_cr = (mode == 3)
        is_ci = is_cl | is_cr
        is_ev = (mode == 4)

        Ht0 = _yaw(env.seg_hd0).transpose(-1, -2)
        p0 = env.seg_p0.clone()

        best_d = torch.full((N,), 99.0, device=dev)
        best_fy = torch.zeros(N, device=dev)
        best_ty = torch.zeros(N, device=dev)
        best_fz = torch.zeros(N, device=dev)
        best_tz = torch.zeros(N, device=dev)
        peak_v = torch.zeros(N, device=dev)
        dwell = torch.zeros(N, device=dev)
        best_clear = torch.zeros(N, device=dev)
        cum_ang = torch.zeros(N, device=dev)
        prev_th = env.init_theta.clone()

        for t in range(env.SEG_TICKS):
            obs = env.get_obs()
            act = net.act_mean(obs)
            _, down, info = env.step(act)
            steady.see(("red",))
            down_any |= down
            amp_sum += float(info["amp_d"].mean())
            f19_sum += float(info["m19"].float().mean())
            f15_sum += float(info["m15"].float().mean())
            cos_sum += float(info["max_cos"].mean())
            ticks += 1

            # Strike metrics during ticks 2..36
            if 2 <= t <= 36:
                d_now = info["d_tgt"]
                better = is_st & (d_now < best_d)
                fp_loc = mv3(Ht0, info["cmd_p"] - p0)
                tp_loc = mv3(Ht0, info["th_w"] - p0)
                best_d = torch.where(better, d_now, best_d)
                best_fy = torch.where(better, fp_loc[:, 1], best_fy)
                best_ty = torch.where(better, tp_loc[:, 1], best_ty)
                best_fz = torch.where(better, info["cmd_p"][:, 2], best_fz)
                best_tz = torch.where(better, info["th_w"][:, 2], best_tz)
                peak_v = torch.maximum(peak_v, info["cmd_spd"])
            # Extended dwell: ticks where commanded fist is > 0.48 m forward of own pelvis
            Ht_cur = _yaw(_heading(info["R"])).transpose(-1, -2)
            cmd_x = mv3(Ht_cur, info["cmd_p"] - info["p"])[:, 0]
            dwell += (is_st & (cmd_x > 0.48)).float()

            # Circle cumulative signed angle (robot-left decreases theta from opp center)
            d_th = _wrap(info["theta"] - prev_th)
            prev_th = info["theta"]
            sgn_c = torch.where(is_cl, -torch.ones(N, device=dev), torch.ones(N, device=dev))
            cum_ang += torch.where(is_ci, sgn_c * d_th, torch.zeros_like(d_th))

            # Slip/duck orthogonal clearance at punch arrival window [18..26]
            if 18 <= t <= 26:
                ok_c = is_ev & (info["retreat"] < 0.25)
                best_clear = torch.where(ok_c, torch.maximum(best_clear, info["clear"]), best_clear)

        idx_st = torch.nonzero(is_st, as_tuple=False).squeeze(-1)
        if idx_st.numel():
            st_min_d.append(best_d[idx_st])
            st_peak_v.append(peak_v[idx_st])
            st_is_left.append(is_sl[idx_st])
            st_fist_y.append(best_fy[idx_st])
            st_tgt_y.append(best_ty[idx_st])
            st_fist_z.append(best_fz[idx_st])
            st_tgt_z.append(best_tz[idx_st])
            st_dwell_ticks.append(dwell[idx_st])
        idx_ci = torch.nonzero(is_ci, as_tuple=False).squeeze(-1)
        if idx_ci.numel():
            ang_shifts.append(torch.rad2deg(cum_ang[idx_ci]))
        idx_ev = torch.nonzero(is_ev, as_tuple=False).squeeze(-1)
        if idx_ev.numel():
            slip_clears.append(best_clear[idx_ev] * 100.0)

    sm = steady.report()
    d_all = torch.cat(st_min_d)
    v_all = torch.cat(st_peak_v)
    l_all = torch.cat(st_is_left)
    fy_all = torch.cat(st_fist_y)
    ty_all = torch.cat(st_tgt_y)
    fz_all = torch.cat(st_fist_z)
    tz_all = torch.cat(st_tgt_z)
    dw_all = torch.cat(st_dwell_ticks) * 20.0
    ang_all = torch.cat(ang_shifts)
    slp_all = torch.cat(slip_clears)

    fast = v_all >= 3.0
    w10 = float(((d_all <= 0.10) & fast).float().mean().item() * 100.0)
    w18 = float(((d_all <= 0.18) & fast).float().mean().item() * 100.0)
    w25 = float(((d_all <= 0.25) & fast).float().mean().item() * 100.0)
    w10_l = float(((d_all[l_all] <= 0.10) & fast[l_all]).float().mean().item() * 100.0)
    w10_r = float(((d_all[~l_all] <= 0.10) & fast[~l_all]).float().mean().item() * 100.0)
    hits_18 = (d_all <= 0.18) & fast
    left_share = float(l_all[hits_18].float().mean().item()) if hits_18.any() else float(l_all[fast].float().mean().item()) if fast.any() else 0.0

    down_pct = float(down_any.float().mean().item() * 100.0)
    stand_rate = float(1.0 - down_any.float().mean().item())
    res = {
        "bouts": N,
        "strike_trials": int(d_all.numel()),
        "down_pct": round(down_pct, 3),
        "stand_rate": round(stand_rate, 4),
        "jerk": round(float(sm["joint_jerk_rad_s2"]), 3),
        "flat_feet": round(float(sm["both_feet_planted"]), 3),
        "lean_deg": round(float(sm["lean_deg"]), 3),
        "flam19_pct": round(100.0 * f19_sum / ticks, 4),
        "flam15_pct": round(100.0 * f15_sum / ticks, 4),
        "amp_D": round(amp_sum / ticks, 4),
        "z_cos": round(cos_sum / ticks, 4),
        "within_10cm_target_pct": round(w10, 2),
        "within_10cm_left_pct": round(w10_l, 2),
        "within_10cm_right_pct": round(w10_r, 2),
        "within_18cm_target_pct": round(w18, 2),
        "within_25cm_target_pct": round(w25, 2),
        "mean_dist_cm": round(float(d_all.mean().item() * 100.0), 2),
        "corr_y": round(pearson_r(fy_all, ty_all), 3),
        "corr_z": round(pearson_r(fz_all, tz_all), 3),
        "left_share": round(left_share, 3),
        "peak_speed_ms": round(float(v_all.mean().item()), 3),
        "ext_dwell_ms": round(float(dw_all.mean().item()), 1),
        "angle_shift_deg": round(float(ang_all.mean().item()), 2),
        "slip_disp_cm": round(float(slp_all.mean().item()), 2),
    }

    checks = {
        "down_0": res["down_pct"] == 0.0 and res["stand_rate"] >= 0.990,
        "jerk_le_35": res["jerk"] <= 35.0,
        "flat_le_085": res["flat_feet"] <= 0.85,
        "flam19_le_010": res["flam19_pct"] <= 0.10,
        "flam15_le_100": res["flam15_pct"] <= 1.00,
        "amp_ge_055": res["amp_D"] >= 0.55,
        "w10_ge_30": res["within_10cm_target_pct"] >= 30.0,
        "corr_y_ge_060": res["corr_y"] >= 0.60,
        "corr_z_ge_050": res["corr_z"] >= 0.50,
        "left_25_75": 0.25 <= res["left_share"] <= 0.75,
        "speed_ge_40": res["peak_speed_ms"] >= 4.0,
        "angle_ge_30": res["angle_shift_deg"] >= 30.0,
        "slip_ge_18": res["slip_disp_cm"] >= 18.0,
    }
    res["checks"] = checks
    res["STAGE0_PASS"] = all(checks.values())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="logs/h2_v2d_ar18/ckpt_002500.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--amp_ckpt", default="logs/box_amp_v3.pt")
    ap.add_argument("--amp_w", type=float, default=0.22)
    ap.add_argument("--step_z", type=float, default=0.22)
    ap.add_argument("--max_res", type=float, default=0.85)
    ap.add_argument("--res_alpha", type=float, default=0.45)
    ap.add_argument("--tether", type=float, default=0.08)
    ap.add_argument("--cos_floor", type=float, default=0.0, help="deadzone manifold cap: 0 drag while max_cos>=cos_floor, exact cap projection below")
    ap.add_argument("--motion_amp", action="store_true", help="gate AMP credit on active task motion (kills STATIC_CRITIC_FREEZE)")
    ap.add_argument("--v3_shape", action="store_true", help="sharp multi-scale 3D aiming funnel + retract dwell + lean/flat guards")
    ap.add_argument("--init_std", type=float, default=0.25)
    ap.add_argument("--smooth_u_w", type=float, default=0.0, help="deterministic policy-mean temporal smoothness loss weight on upper residual")
    ap.add_argument("--smooth_z_w", type=float, default=0.0, help="deterministic policy-mean temporal smoothness loss weight on latent dz")
    ap.add_argument("--eval_every", type=int, default=30)
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--iters", type=int, default=120)
    ap.add_argument("--max_min", type=float, default=36.0, help="hard wall-clock cap in minutes (keeps Stage 0 <= 0.80 h)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--hidden", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="logs/direct_box_s0.pt")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.manual_seed(a.seed)
    dev = "cuda:0"
    GAMMA, LAM, CLIP, EPOCHS, MINIBATCHES = 0.99, 0.95, 0.2, 4, 8

    ring = Ring(a.envs, a.ckpt, a.motion_dir, dev)
    lang, lk = move_lang.load(a.lang, dev)
    disc, _ = load_box_amp(a.amp_ckpt, dev)
    env = Stage0Env(ring, lang, lk, disc, amp_w=a.amp_w, step_z=a.step_z, max_res=a.max_res, res_alpha=a.res_alpha,
                    tether=a.tether, cos_floor=a.cos_floor, motion_amp=a.motion_amp, v3_shape=a.v3_shape)
    net = DirectBoxNet(env.d_obs, env.d_act, hidden=a.hidden, init_std=a.init_std).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)

    print(f"DirectBoxTracker Stage 0: d_obs={env.d_obs}, d_act={env.d_act} (32 z + {env.J_u} upper_res, legs=0), envs={a.envs}, iters={a.iters}, max_min={a.max_min}, cos_floor={a.cos_floor}, motion_amp={a.motion_amp}, v3_shape={a.v3_shape}, smooth=({a.smooth_u_w},{a.smooth_z_w})", flush=True)

    N, T = a.envs, env.EP_TICKS
    t0 = time.time()
    best_pass = False

    for it in range(1, a.iters + 1):
        elapsed_min = (time.time() - t0) / 60.0
        if elapsed_min >= a.max_min:
            print(f"HARD_CAP_REACHED at it={it} ({elapsed_min:.1f} min >= {a.max_min} min)", flush=True)
            break

        with torch.no_grad():
            net.eval()
            env.reset_all()
            steady = Steady(ring)
            OBS = torch.empty(T, N, env.d_obs, device=dev)
            ACT = torch.empty(T, N, env.d_act, device=dev)
            LP = torch.empty(T, N, device=dev)
            VAL = torch.empty(T, N, device=dev)
            REW = torch.empty(T, N, device=dev)
            ALIVE = torch.empty(T, N, device=dev)

            alive = torch.ones(N, dtype=torch.bool, device=dev)
            down_any = torch.zeros(N, dtype=torch.bool, device=dev)
            amp_sum = f19_sum = f15_sum = cos_sum = 0.0
            hits_tot = 0

            for t in range(T):
                if t > 0 and t % env.SEG_TICKS == 0:
                    env.start_segment(t // env.SEG_TICKS)
                obs = env.get_obs()
                if it <= 60:
                    net.norm.see(obs)
                dist, v = net(obs)
                act = dist.sample()
                lp = dist.log_prob(act).sum(-1)

                r, down, info = env.step(act.clamp(-1.0, 1.0))
                steady.see(("red",))
                OBS[t] = obs
                ACT[t] = act
                LP[t] = lp
                VAL[t] = v
                REW[t] = r * alive.float()
                ALIVE[t] = alive.float()
                down_any |= down
                alive &= ~down

                amp_sum += float(info["amp_d"].mean())
                f19_sum += float(info["m19"].float().mean())
                f15_sum += float(info["m15"].float().mean())
                cos_sum += float(info["max_cos"].mean())
                hits_tot += int((info["d_tgt"] < 0.10).logical_and((env.mode == 0) | (env.mode == 1)).sum().item())

            # GAE
            ADV = torch.zeros_like(REW)
            gae = torch.zeros(N, device=dev)
            nxt_v = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                delta = REW[t] + GAMMA * nxt_v * ALIVE[t] - VAL[t]
                gae = (delta + GAMMA * LAM * gae) * ALIVE[t]
                ADV[t] = gae
                nxt_v = VAL[t]
            RET = ADV + VAL

        # PPO update
        net.train()
        B = T * N
        obs_f = OBS.reshape(B, env.d_obs)
        act_f = ACT.reshape(B, env.d_act)
        lp_f = LP.reshape(B)
        adv_f = ADV.reshape(B)
        ret_f = RET.reshape(B)
        adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-6)

        mb = B // MINIBATCHES
        pair_flat = None
        if a.smooth_u_w > 0.0 or a.smooth_z_w > 0.0:
            t_in_seg = (torch.arange(T - 1, device=dev) % env.SEG_TICKS) != (env.SEG_TICKS - 1)
            pair_ok = t_in_seg[:, None] & (ALIVE[:-1] > 0.5) & (ALIVE[1:] > 0.5)
            pair_flat = torch.nonzero(pair_ok.reshape(-1), as_tuple=False).squeeze(-1)
        for _ in range(EPOCHS):
            perm = torch.randperm(B, device=dev)
            for s in range(0, B, mb):
                idx = perm[s:s + mb]
                dist, v = net(obs_f[idx])
                lp_new = dist.log_prob(act_f[idx]).sum(-1)
                ratio = (lp_new - lp_f[idx]).exp()
                p_loss = -torch.minimum(ratio * adv_f[idx], ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * adv_f[idx]).mean()
                v_loss = 0.5 * (v - ret_f[idx]).square().mean()
                ent = dist.entropy().sum(-1).mean()
                loss = p_loss + 0.5 * v_loss - 0.002 * ent
                if pair_flat is not None and pair_flat.numel() > 0:
                    p_sel = pair_flat[torch.randint(pair_flat.numel(), (min(4096, pair_flat.numel()),), device=dev)]
                    mu0 = net.act_mean(obs_f[p_sel])
                    mu1 = net.act_mean(obs_f[p_sel + N])
                    loss = loss + a.smooth_u_w * (mu1[:, 32:] - mu0[:, 32:]).square().mean() + a.smooth_z_w * (mu1[:, :32] - mu0[:, :32]).square().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

        if it == 1 or it % 5 == 0 or it == a.iters:
            sm = steady.report()
            row = {
                "it": it,
                "min": round((time.time() - t0) / 60.0, 2),
                "rew": round(float(REW.sum(0).mean().item()), 2),
                "down_pct": round(float(down_any.float().mean().item() * 100.0), 2),
                "amp_D": round(amp_sum / T, 4),
                "z_cos": round(cos_sum / T, 4),
                "jerk": round(float(sm["joint_jerk_rad_s2"]), 2),
                "flat": round(float(sm["both_feet_planted"]), 3),
                "flam19_pct": round(100.0 * f19_sum / T, 4),
                "flam15_pct": round(100.0 * f15_sum / T, 4),
                "std": round(float(net.log_std.exp().mean().item()), 3),
                "hits_tick": hits_tot,
            }
            print(json.dumps(row), flush=True)

        if it % a.eval_every == 0 or it == a.iters:
            ev = evaluate_stage0(env, net, seed=999)
            print(f"EVAL_IT_{it}: {json.dumps(ev)}", flush=True)
            if ev["STAGE0_PASS"]:
                best_pass = True
                torch.save({"net": net.state_dict(), "d_obs": env.d_obs, "d_act": env.d_act, "hidden": a.hidden,
                            "args": vars(a), "eval": ev, "u_idx": env.u_idx.cpu()}, a.out)
                print(f"STAGE0_PASSED_EARLY at it={it} -> saved {a.out}", flush=True)
                break

    # Final held-out eval + save
    final_ev = evaluate_stage0(env, net, seed=999)
    torch.save({"net": net.state_dict(), "d_obs": env.d_obs, "d_act": env.d_act, "hidden": a.hidden,
                "args": vars(a), "eval": final_ev, "u_idx": env.u_idx.cpu()}, a.out)
    print(f"FINAL_STAGE0_EVAL: {json.dumps(final_ev)}", flush=True)
    print(f"STAGE0_PASS: {final_ev['STAGE0_PASS']} ({(time.time() - t0) / 60.0:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
