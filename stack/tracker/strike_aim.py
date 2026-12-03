"""50 Hz Target-Conditioned Strike Aiming, Hip-Snap & Retraction Residual (strike_aim.py).

Sits on top of any frozen tracker (e.g. h2_v2d_ar18 or h2_v1) via Ring.residual[side],
active ONLY during active strike windows (0.00-0.40 s) with smooth cosine ramp-in/out
and 100% zero residual on legs (and zero residual outside punches) so balance, light feet,
and non-punch footwork are completely untouched.

Strictly fair under VIEW=140 SEE=1 ROCK=0:
  - Uses 5-tick (0.10 s) delayed opponent head/chest position & velocity, gated by
    ring.in_view[side] (world-fixed last-seen memory when out of FOV).
  - Never touches h2_v1 or planner weights.
"""
import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from blinkmimic.rotations import mv3
from label_moves import MOVE_ID, PUNCH_IDS
from ring import OTHER, SIZE, _heading, _wrap, _yaw


STRIKE_TICKS = 20  # 0.40 s at 50 Hz (ticks 0..10 drive & aim, ticks 11..19 snap-back retract)


def upper_body_mask(joint_names, leg_scale: float = 0.0, dev: str = "cuda:0") -> torch.Tensor:
    """Return per-joint amplitude mask [J]: 1.0 on waist/torso/arms, leg_scale on legs."""
    mask = []
    for jn in joint_names:
        if re.search(r"waist|torso|shoulder|elbow|wrist", jn):
            mask.append(1.0)
        else:
            mask.append(float(leg_scale))
    return torch.tensor(mask, dtype=torch.float32, device=dev)


class StrikeAimNet(nn.Module):
    """Compact 50 Hz target-conditioned strike residual MLP with running input norm."""

    def __init__(self, d_in: int, j_dim: int, hidden: int = 256, max_amp: float = 0.65):
        super().__init__()
        self.d_in, self.j_dim, self.hidden, self.max_amp = d_in, j_dim, hidden, max_amp
        self.register_buffer("mean", torch.zeros(d_in))
        self.register_buffer("var", torch.ones(d_in))
        self.register_buffer("count", torch.full((d_in,), 1e-4))
        self.pi = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ELU(),
            nn.Linear(hidden, hidden), nn.ELU(),
            nn.Linear(hidden, j_dim),
        )
        self.v = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ELU(),
            nn.Linear(hidden, hidden), nn.ELU(),
            nn.Linear(hidden, 1),
        )
        nn.init.normal_(self.pi[-1].weight, std=1e-3)
        nn.init.zeros_(self.pi[-1].bias)
        nn.init.zeros_(self.v[-1].weight)
        nn.init.zeros_(self.v[-1].bias)
        self.log_std = nn.Parameter(torch.full((j_dim,), math.log(0.25)))

    def see(self, x: torch.Tensor):
        if len(x) == 0:
            return
        n = x.shape[0]
        tot = self.count + n
        d = x.mean(0) - self.mean
        self.var.copy_((self.var * self.count + x.var(0, unbiased=False) * n + d.square() * self.count * n / tot) / tot)
        self.mean.add_(d * n / tot)
        self.count.copy_(tot)

    def norm_x(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / (self.var.sqrt() + 1e-5)).clamp(-8.0, 8.0)

    def forward(self, x: torch.Tensor):
        z = self.norm_x(x)
        mu = self.max_amp * torch.tanh(self.pi(z))
        return torch.distributions.Normal(mu, self.log_std.exp()), self.v(z).squeeze(-1)

    def act_mean(self, x: torch.Tensor) -> torch.Tensor:
        return self.max_amp * torch.tanh(self.pi(self.norm_x(x)))


def load_strike_aim(path: str, dev: str):
    ck = torch.load(path, map_location=dev)
    net = StrikeAimNet(ck["d_in"], ck["j_dim"], hidden=ck.get("hidden", 256), max_amp=ck.get("max_amp", 0.65)).to(dev)
    net.load_state_dict(ck["net"])
    net.eval()
    return net, ck


class StrikeAimHook:
    """Attaches to Ring.residual[side] and tracks 50 Hz strike envelope + VIEW=140 delayed target."""

    def __init__(
        self,
        ring,
        side: str,
        active_moves,
        net: StrikeAimNet = None,
        delay_50: int = 5,
        leg_scale: float = 0.0,
        smooth_alpha: float = 0.45,
        strike_ticks: int = STRIKE_TICKS,
        sample: bool = False,
    ):
        self.ring, self.side, self.other = ring, side, OTHER[side]
        self.dev, self.N, self.J = ring.dev, ring.N, ring.J
        self.net = net
        self.delay_50 = delay_50
        self.smooth_alpha = smooth_alpha
        self.strike_ticks = strike_ticks
        self.sample = sample
        self.jmask = upper_body_mask(ring.robot.joint_names, leg_scale=leg_scale, dev=self.dev)
        self.active_j = (self.jmask > 0).float()

        self.active_moves = list(active_moves)
        self.is_strike = torch.tensor([MOVE_ID.get(nm, -1) in PUNCH_IDS for nm in active_moves], dtype=torch.bool, device=self.dev)
        self.is_left = torch.tensor([nm.startswith(("jab", "lead")) for nm in active_moves], dtype=torch.bool, device=self.dev)
        self.is_body = torch.tensor([nm.endswith("_body") for nm in active_moves], dtype=torch.bool, device=self.dev)
        self.is_hook = torch.tensor(["hook" in nm for nm in active_moves], dtype=torch.bool, device=self.dev)
        self.is_upper = torch.tensor(["uppercut" in nm for nm in active_moves], dtype=torch.bool, device=self.dev)

        bn_o = [x.split("/")[-1] for x in ring.scene[self.other].body_names]
        self.head_o_idx = bn_o.index(next(b for b in bn_o if b in ("head_yaw_link", "head_link")))
        self.torso_o_idx = bn_o.index("torso_link")
        self.reset_state()

    def reset_state(self):
        N, dev = self.N, self.dev
        self.t_in = torch.full((N,), self.strike_ticks, dtype=torch.long, device=dev)
        self.active_m = torch.zeros(N, dtype=torch.long, device=dev)
        self.hit_done = torch.zeros(N, dtype=torch.bool, device=dev)
        self.d_prev = torch.zeros(N, self.J, device=dev)
        self.tgt_q = []  # FIFO queue of (head_w, chest_w, head_v_w, chest_v_w) gated by VIEW=140
        self.last_seen_tgt = None
        self.last_gate = torch.zeros(N, device=dev)
        self.last_x = None
        self.last_raw = None
        self.last_lp = None
        self.last_val = None
        self.last_d = torch.zeros(N, self.J, device=dev)

    def observe_target_50hz(self):
        """Record world-space opponent head/chest pos & vel gated by ring.in_view[side] (VIEW=140)."""
        d_o = self.ring.scene[self.other].data
        op_R = self.ring.world(self.other)[1]
        head_w = d_o.body_link_pos_w[:, self.head_o_idx].clone()
        chest_w = d_o.body_link_pos_w[:, self.torso_o_idx] + 0.15 * op_R[:, :, 2]
        head_v = d_o.body_link_lin_vel_w[:, self.head_o_idx].clone()
        chest_v = d_o.body_link_lin_vel_w[:, self.torso_o_idx].clone()
        cur = (head_w, chest_w, head_v, chest_v)
        in_v = self.ring.in_view.get(self.side)
        if in_v is not None and self.last_seen_tgt is not None:
            m = (~in_v)[:, None]
            cur = tuple(torch.where(m, old, new) for old, new in zip(self.last_seen_tgt, cur))
        self.last_seen_tgt = cur
        self.tgt_q.append(cur)
        if len(self.tgt_q) > self.delay_50 + 4:
            self.tgt_q.pop(0)

    def notify_decision(self, m_cur: torch.Tensor, decide: torch.Tensor):
        """Called at 10 Hz when PlannerDriver makes a decision; starts a 20-tick strike window on punches."""
        start_s = decide & self.is_strike[m_cur]
        self.t_in = torch.where(start_s, torch.zeros_like(self.t_in), self.t_in)
        self.active_m = torch.where(start_s, m_cur, self.active_m)
        self.hit_done = torch.where(start_s, torch.zeros_like(self.hit_done), self.hit_done)

    def mark_hit(self, env_ids: torch.Tensor):
        if len(env_ids):
            self.hit_done[env_ids] = True

    def _gate(self) -> torch.Tensor:
        t = self.t_in.float()
        T = float(self.strike_ticks)
        on = self.t_in < self.strike_ticks
        ramp_in = ((t + 1.0) / 3.0).clamp(0.0, 1.0)
        ramp_out = ((T - t) / 4.0).clamp(0.0, 1.0)
        return torch.where(on, torch.minimum(ramp_in, ramp_out), torch.zeros_like(t))

    def build_features(self, o: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Build 50 Hz target-conditioned strike observation in fighter's heading frame."""
        self.observe_target_50hz()
        idx_d = max(0, len(self.tgt_q) - 1 - self.delay_50)
        head_w, chest_w, head_v, chest_v = self.tgt_q[idx_d]

        me_p, me_R, me_v = self.ring.world(self.side)[:3]
        Ht = _yaw(_heading(me_R)).transpose(-1, -2)
        wp, wv = self.ring.limbs_now(self.side)  # [N, 4, 3]: LW, RW, LA, RA
        arms = self.ring.arms_now(self.side)     # [N, 4, 3]: L_sh, R_sh, L_el, R_el

        is_l = self.is_left[self.active_m]
        is_b = self.is_body[self.active_m]
        is_h = self.is_hook[self.active_m]
        is_u = self.is_upper[self.active_m]

        tgt_w = torch.where(is_b[:, None], chest_w, head_w)
        tgt_vw = torch.where(is_b[:, None], chest_v, head_v)
        hi = torch.where(is_l, 0, 1)
        ar = torch.arange(self.N, device=self.dev)
        fist_w = wp[ar, hi]
        fist_vw = wv[ar, hi]

        # Key geometric aiming vectors in my heading frame
        tgt_rel_pel = mv3(Ht, tgt_w - me_p)              # [N, 3]
        tgt_rel_fist = mv3(Ht, tgt_w - fist_w)           # [N, 3] direct 3D vector fist -> real target!
        tgt_vel_rel = mv3(Ht, tgt_vw - me_v)             # [N, 3]
        fist_vel_loc = mv3(Ht, fist_vw - me_v)           # [N, 3]
        hands_loc = mv3(Ht[:, None], wp[:, :2] - me_p[:, None]).flatten(1)  # [N, 6]
        sh_vec = mv3(Ht, arms[:, 0] - arms[:, 1])        # [N, 3] shoulder-line orientation (captures torso yaw!)

        phi = (self.t_in.float() / float(self.strike_ticks)).clamp(0.0, 1.0)[:, None]
        retract_flag = ((self.t_in >= 11) | self.hit_done).float()[:, None]
        pflags = torch.stack((
            is_l.float(), (~is_l).float(), is_b.float(), is_h.float(), is_u.float(),
            (~is_h & ~is_u).float(),
        ), -1)  # [N, 6]

        # Compact, high-signal feature vector (~o[:-6] + act + d_prev + aiming geometry + phase/type)
        return torch.cat((
            o[:, :-6], act, self.d_prev,
            tgt_rel_pel, tgt_rel_fist, tgt_vel_rel, fist_vel_loc, hands_loc, sh_vec,
            phi, retract_flag, pflags,
        ), -1)

    def __call__(self, o: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        gate = self._gate()
        self.last_gate = gate
        x = self.build_features(o, act)
        self.last_x = x
        active_any = gate > 0.0
        if self.net is None or not active_any.any():
            self.d_prev = self.d_prev * (1.0 - self.smooth_alpha)
            self.last_raw = torch.zeros_like(act)
            self.last_lp = torch.zeros(self.N, device=self.dev)
            self.last_val = torch.zeros(self.N, device=self.dev)
            self.last_d = self.d_prev.clone()
            self.t_in = (self.t_in + 1).clamp(max=self.strike_ticks)
            return act

        if self.sample:
            dist, val = self.net(x)
            raw = dist.sample()
            lp = (dist.log_prob(raw) * self.active_j[None, :]).sum(-1)
            self.last_raw = raw
            self.last_lp = lp
            self.last_val = val
        else:
            raw = self.net.act_mean(x)
            self.last_raw = raw
            self.last_lp = None
            self.last_val = None

        d_cmd = raw.clamp(-self.net.max_amp, self.net.max_amp) * self.jmask[None, :] * gate[:, None]
        d_sm = (1.0 - self.smooth_alpha) * self.d_prev + self.smooth_alpha * d_cmd
        self.d_prev = d_sm
        self.last_d = d_sm
        self.t_in = (self.t_in + 1).clamp(max=self.strike_ticks)
        return act + d_sm
