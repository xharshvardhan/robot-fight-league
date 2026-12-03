"""Analytical 50 Hz Closed-Loop MuJoCo Jacobian-IK Target Aiming & Chin Snap-Back (ik_aim.py v5).

Backward-compatible with all Session 33/34 presets (sync_arm, sync_w20, sync_w30, sync_soft).
Session 35 additions (default OFF on old presets):
  - Tighter striking-reach gate (rng_hi=1.05, rng_band=0.15): zero out-of-range reaching/waving.
  - Non-striking guard-arm cheekbone tuck (guard_k > 0): keeps lead hand tucked at cheek during
    right punches (kills rear_uppercut's 23.5% overhead left-hand flare & protects chin).
  - Overhead target cap (z_cap=True): clamps strike target z <= own head_z - 0.03 (no high arcs).
  - Earlier snap-back (retract_start=12, retract_k=1.65, chin_z=0.37): cuts extended-arm dwell.
  - Fair delayed guard-aware targeting (guard_mode in {'body', 'temple'}): strictly under
    VIEW=140 + delay_50=5 (0.10 s), inspects delayed opponent glove positions; when gloves cover
    the face (high guard), routes selected punches to the open solar plexus or around the gloves
    to the temple instead of banging straight into parked forearms.
"""
import re

import mujoco
import numpy as np
import torch

from blinkmimic.rotations import mv3, quat_to_mat
from label_moves import MOVE_ID, PUNCH_IDS
from ring import OTHER, _heading, _yaw


STRIKE_TICKS = 23  # 0.46 s at 50 Hz


def parse_ik_cfg(spec: str) -> dict:
    """Parse preset name or 'preset,k=v,...' into StrikeIKHook kwargs."""
    presets = {
        # Frozen Session 33/34 presets (bit-identical behavior)
        "sync_arm":  dict(kp=1.05, ki=0.50, leak=0.92, waist_w=0.00, retract_k=1.35, lam=0.11, max_slew=0.16, smooth_alpha=0.58, dq_max=0.95, waist_max=0.00, punch_through=0.05, drive_start=3, retract_start=15),
        "sync_w20":  dict(kp=1.15, ki=0.55, leak=0.92, waist_w=0.20, retract_k=1.40, lam=0.11, max_slew=0.18, smooth_alpha=0.60, dq_max=1.00, waist_max=0.35, punch_through=0.05, drive_start=3, retract_start=15),
        "sync_w30":  dict(kp=1.35, ki=0.70, leak=0.93, waist_w=0.30, retract_k=1.50, lam=0.10, max_slew=0.20, smooth_alpha=0.62, dq_max=1.15, waist_max=0.42, punch_through=0.06, drive_start=3, retract_start=15),
        "sync_soft": dict(kp=0.80, ki=0.35, leak=0.90, waist_w=0.15, retract_k=1.25, lam=0.12, max_slew=0.14, smooth_alpha=0.55, dq_max=0.75, waist_max=0.28, punch_through=0.04, drive_start=3, retract_start=15),
        "default":   dict(kp=1.15, ki=0.55, leak=0.92, waist_w=0.20, retract_k=1.40, lam=0.11, max_slew=0.18, smooth_alpha=0.60, dq_max=1.00, waist_max=0.35, punch_through=0.05, drive_start=3, retract_start=15),
        # Session 35 presets: wave-fix + reach gate + fast snap-back (+ optional guard-aware target choice)
        "clean_w15": dict(
            kp=1.00, ki=0.45, leak=0.90, waist_w=0.15, retract_k=1.65, lam=0.12,
            max_slew=0.15, smooth_alpha=0.56, dq_max=0.90, waist_max=0.28,
            punch_through=0.05, drive_start=3, retract_start=12, strike_ticks=21,
            rng_hi=1.05, rng_band=0.15, chin_z=0.37, guard_k=0.90, z_cap=True, guard_mode="",
        ),
        "clean_w20": dict(
            kp=1.15, ki=0.55, leak=0.91, waist_w=0.20, retract_k=1.65, lam=0.11,
            max_slew=0.17, smooth_alpha=0.58, dq_max=0.98, waist_max=0.33,
            punch_through=0.05, drive_start=3, retract_start=12, strike_ticks=21,
            rng_hi=1.05, rng_band=0.15, chin_z=0.37, guard_k=0.90, z_cap=True, guard_mode="",
        ),
        "guard_body": dict(
            kp=1.00, ki=0.45, leak=0.90, waist_w=0.15, retract_k=1.65, lam=0.12,
            max_slew=0.15, smooth_alpha=0.56, dq_max=0.90, waist_max=0.28,
            punch_through=0.05, drive_start=3, retract_start=12, strike_ticks=21,
            rng_hi=1.05, rng_band=0.15, chin_z=0.37, guard_k=0.90, z_cap=True, guard_mode="body",
        ),
        "guard_temple": dict(
            kp=1.00, ki=0.45, leak=0.90, waist_w=0.15, retract_k=1.65, lam=0.12,
            max_slew=0.15, smooth_alpha=0.56, dq_max=0.90, waist_max=0.28,
            punch_through=0.05, drive_start=3, retract_start=12, strike_ticks=21,
            rng_hi=1.05, rng_band=0.15, chin_z=0.37, guard_k=0.90, z_cap=True, guard_mode="temple",
        ),
        # v5b: Hardened wave suppression (integral cheek tuck + overhead ceiling on BOTH hands),
        # crisp snap-back (retract_start=10, retract_k=2.0), and jerk-safe gains for sp_v31a_s2 (<=35 all rows).
        "clean_q12": dict(
            kp=0.82, ki=0.34, leak=0.88, waist_w=0.10, retract_k=2.00, lam=0.13,
            max_slew=0.12, smooth_alpha=0.52, dq_max=0.85, waist_max=0.22,
            punch_through=0.05, drive_start=2, retract_start=10, strike_ticks=20,
            rng_hi=1.05, rng_band=0.15, chin_z=0.35, guard_k=1.55, guard_ki=0.65, z_cap=True, guard_mode="",
        ),
        "clean_q15": dict(
            kp=0.95, ki=0.42, leak=0.89, waist_w=0.14, retract_k=2.00, lam=0.12,
            max_slew=0.14, smooth_alpha=0.54, dq_max=0.90, waist_max=0.26,
            punch_through=0.05, drive_start=2, retract_start=10, strike_ticks=20,
            rng_hi=1.05, rng_band=0.15, chin_z=0.35, guard_k=1.55, guard_ki=0.65, z_cap=True, guard_mode="",
        ),
        # v5c: Stage 1 finalist — restores full 0.90m-range lateral causal gain (rng_hi=1.22, retract_start=13)
        # while retaining v5b's integral guard tuck + global overhead ceiling + eyebrow z_cap.
        "clean_v5": dict(
            kp=1.05, ki=0.48, leak=0.90, waist_w=0.16, retract_k=1.80, lam=0.12,
            max_slew=0.15, smooth_alpha=0.55, dq_max=0.92, waist_max=0.28,
            punch_through=0.05, drive_start=2, retract_start=13, strike_ticks=21,
            rng_hi=1.22, rng_band=0.15, chin_z=0.35, guard_k=1.55, guard_ki=0.65, z_cap=True, guard_mode="",
        ),
    }
    if not spec or spec in ("none", "off", "0"):
        return {}
    if spec in presets:
        return dict(presets[spec])
    cfg = dict(presets["default"])
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok in presets:
            cfg.update(presets[tok])
            continue
        k, v = tok.split("=", 1)
        k = k.strip()
        if k in ("drive_start", "retract_start", "delay_50", "strike_ticks"):
            cfg[k] = int(v)
        elif k == "z_cap":
            cfg[k] = v.lower() in ("1", "true", "yes")
        elif k == "guard_mode":
            cfg[k] = v
        else:
            cfg[k] = float(v)
    return cfg


class StrikeIKHook:
    """Phase-synchronized additive 50 Hz MuJoCo Jacobian-IK aiming, guard tuck, & cheekbone snap-back."""

    def __init__(
        self,
        ring,
        side: str,
        active_moves,
        kp: float = 1.15,
        ki: float = 0.55,
        leak: float = 0.92,
        waist_w: float = 0.20,
        retract_k: float = 1.40,
        lam: float = 0.11,
        max_slew: float = 0.18,
        smooth_alpha: float = 0.60,
        dq_max: float = 1.00,
        waist_max: float = 0.35,
        e_max: float = 0.35,
        punch_through: float = 0.05,
        lead_s: float = 0.0,
        drive_start: int = 3,
        retract_start: int = 15,
        delay_50: int = 5,
        strike_ticks: int = STRIKE_TICKS,
        rng_hi: float = 1.65,
        rng_band: float = 0.30,
        chin_z: float = 0.44,
        guard_k: float = 0.0,
        guard_ki: float = 0.0,
        z_cap: bool = False,
        guard_mode: str = "",
    ):
        self.ring, self.side, self.other = ring, side, OTHER[side]
        self.dev, self.N, self.J = ring.dev, ring.N, ring.J
        self.kp, self.ki, self.leak = float(kp), float(ki), float(leak)
        self.waist_w, self.retract_k = float(waist_w), float(retract_k)
        self.lam, self.max_slew, self.smooth_alpha = float(lam), float(max_slew), float(smooth_alpha)
        self.dq_max, self.waist_max, self.e_max = float(dq_max), float(waist_max), float(e_max)
        self.punch_through, self.lead_s = float(punch_through), float(lead_s)
        self.drive_start, self.retract_start = int(drive_start), int(retract_start)
        self.delay_50, self.strike_ticks = int(delay_50), int(strike_ticks)
        self.rng_hi, self.rng_band = float(rng_hi), float(rng_band)
        self.chin_z, self.guard_k, self.guard_ki = float(chin_z), float(guard_k), float(guard_ki)
        self.z_cap, self.guard_mode = bool(z_cap), str(guard_mode)

        self.active_moves = list(active_moves)
        self.is_strike = torch.tensor([MOVE_ID.get(nm, -1) in PUNCH_IDS for nm in active_moves], dtype=torch.bool, device=self.dev)
        self.is_left = torch.tensor([nm.startswith(("jab", "lead")) for nm in active_moves], dtype=torch.bool, device=self.dev)
        self.is_body = torch.tensor([nm.endswith("_body") for nm in active_moves], dtype=torch.bool, device=self.dev)
        self.is_hook = torch.tensor(["hook" in nm for nm in active_moves], dtype=torch.bool, device=self.dev)
        self.is_upper = torch.tensor(["uppercut" in nm for nm in active_moves], dtype=torch.bool, device=self.dev)
        self.is_cross = torch.tensor([nm == "cross_head" for nm in active_moves], dtype=torch.bool, device=self.dev)

        bn_me = [x.split("/")[-1] for x in ring.scene[self.side].body_names]
        bn_o = [x.split("/")[-1] for x in ring.scene[self.other].body_names]
        self.head_me_idx = bn_me.index(next(b for b in bn_me if b in ("head_yaw_link", "head_link")))
        self.head_o_idx = bn_o.index(next(b for b in bn_o if b in ("head_yaw_link", "head_link")))
        self.torso_o_idx = bn_o.index("torso_link")

        self._build_kinematic_chains()
        self.reset_state()

    def _build_kinematic_chains(self):
        mj = self.ring.sim.mj_model
        e = self.ring.scene[self.side]
        bn = [x.split("/")[-1] for x in e.body_names]
        jnames = list(self.ring.robot.joint_names)

        mj_jmap = {}
        for jid in range(mj.njnt):
            full = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if not full:
                continue
            mj_jmap[full] = jid
            if full.startswith(f"{self.side}/"):
                mj_jmap[full.split("/", 1)[1]] = jid

        mj_bmap = {}
        for bid in range(mj.nbody):
            full = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_BODY, bid)
            if not full:
                continue
            if full.startswith(f"{self.side}/"):
                mj_bmap[full.split("/", 1)[1]] = bid
            elif full not in mj_bmap:
                mj_bmap[full] = bid

        b_local, j_pos, j_axis, jid_of_j = [], [], [], []
        for jn in jnames:
            jid = mj_jmap.get(f"{self.side}/{jn}", mj_jmap.get(jn))
            assert jid is not None, f"Could not find joint {jn} for side {self.side} in mj_model"
            jid_of_j.append(jid)
            bid_mj = int(mj.jnt_bodyid[jid])
            bname = mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_BODY, bid_mj).split("/")[-1]
            b_local.append(bn.index(bname))
            j_pos.append(mj.jnt_pos[jid].copy())
            j_axis.append(mj.jnt_axis[jid].copy())

        self.j_body_local = torch.tensor(b_local, dtype=torch.long, device=self.dev)
        self.j_pos_local = torch.tensor(np.asarray(j_pos, dtype=np.float32), device=self.dev)
        self.j_axis_local = torch.tensor(np.asarray(j_axis, dtype=np.float32), device=self.dev)
        self.mj_jids = jid_of_j

        wrist_bnames = [bn[self.ring.limb_ids[0]], bn[self.ring.limb_ids[1]]]
        self.chain_j, self.chain_w_drive, self.chain_w_ret, self.chain_dq_lim, self.chain_names = [], [], [], [], []
        for wb in wrist_bnames:
            cur_b = mj_bmap[wb]
            anc_bodies = set()
            while cur_b > 0:
                anc_bodies.add(cur_b)
                cur_b = int(mj.body_parentid[cur_b])
            cj, wd, wr, ql, cn = [], [], [], [], []
            for j_idx, jn in enumerate(jnames):
                bid_mj = int(mj.jnt_bodyid[jid_of_j[j_idx]])
                if bid_mj not in anc_bodies:
                    continue
                if re.search(r"waist_yaw", jn):
                    cj.append(j_idx)
                    wd.append(self.waist_w)
                    wr.append(0.0)
                    ql.append(self.waist_max)
                    cn.append(jn)
                elif re.search(r"shoulder|elbow", jn):
                    cj.append(j_idx)
                    wd.append(1.0)
                    wr.append(1.0)
                    ql.append(self.dq_max)
                    cn.append(jn)
            self.chain_j.append(torch.tensor(cj, dtype=torch.long, device=self.dev))
            self.chain_w_drive.append(torch.tensor(wd, dtype=torch.float32, device=self.dev))
            self.chain_w_ret.append(torch.tensor(wr, dtype=torch.float32, device=self.dev))
            self.chain_dq_lim.append(torch.tensor(ql, dtype=torch.float32, device=self.dev))
            self.chain_names.append(cn)

    def compute_jacobian(self, hi: int, fist_w: torch.Tensor) -> torch.Tensor:
        """Exact 3D positional Jacobian J [N, 3, K] for arm hi (0=left, 1=right) in world frame."""
        cj = self.chain_j[hi]
        bl = self.j_body_local[cj]
        d = self.ring.scene[self.side].data
        bp = d.body_link_pos_w[:, bl]
        bR = quat_to_mat(d.body_link_quat_w[:, bl])
        p_j = bp + mv3(bR, self.j_pos_local[cj][None])
        a_j = mv3(bR, self.j_axis_local[cj][None])
        r_j = fist_w[:, None, :] - p_j
        return torch.cross(a_j, r_j, dim=-1).transpose(-1, -2)

    def reset_state(self):
        N, dev = self.N, self.dev
        self.t_in = torch.full((N,), self.strike_ticks, dtype=torch.long, device=dev)
        self.active_m = torch.zeros(N, dtype=torch.long, device=dev)
        self.hit_done = torch.zeros(N, dtype=torch.bool, device=dev)
        self.tgt_locked = torch.zeros(N, dtype=torch.bool, device=dev)
        self.tgt_mode = torch.zeros(N, dtype=torch.long, device=dev)  # 0=default, 1=body, 2=temple_L, 3=temple_R
        self.dq_acc = torch.zeros(N, self.J, device=dev)
        self.g_acc = torch.zeros(N, self.J, device=dev)
        self.dq_prev = torch.zeros(N, self.J, device=dev)
        self.tgt_q = []
        self.last_seen_tgt = None

    def observe_target_50hz(self):
        """Record world-space opponent head/chest/solar-plexus/wrists gated by ring.in_view[side] (VIEW=140)."""
        d_o = self.ring.scene[self.other].data
        op_R = self.ring.world(self.other)[1]
        head_w = d_o.body_link_pos_w[:, self.head_o_idx].clone()
        chest_w = d_o.body_link_pos_w[:, self.torso_o_idx] + 0.15 * op_R[:, :, 2]
        body_w = d_o.body_link_pos_w[:, self.torso_o_idx] + 0.05 * op_R[:, :, 2]
        head_v = d_o.body_link_lin_vel_w[:, self.head_o_idx].clone()
        chest_v = d_o.body_link_lin_vel_w[:, self.torso_o_idx].clone()
        opp_wp = self.ring.limbs_now(self.other)[0][:, :2].clone()  # [N, 2, 3] delayed wrists
        cur = (head_w, chest_w, body_w, head_v, chest_v, opp_wp)
        in_v = self.ring.in_view.get(self.side)
        if in_v is not None and self.last_seen_tgt is not None:
            cur = tuple(
                torch.where((~in_v)[:, None, None] if new.ndim == 3 else (~in_v)[:, None], old, new)
                for old, new in zip(self.last_seen_tgt, cur)
            )
        self.last_seen_tgt = cur
        self.tgt_q.append(cur)
        if len(self.tgt_q) > self.delay_50 + 4:
            self.tgt_q.pop(0)

    def notify_decision(self, m_cur: torch.Tensor, decide: torch.Tensor):
        start_s = decide & self.is_strike[m_cur]
        if start_s.any():
            self.t_in = torch.where(start_s, torch.zeros_like(self.t_in), self.t_in)
            self.active_m = torch.where(start_s, m_cur, self.active_m)
            self.hit_done = torch.where(start_s, torch.zeros_like(self.hit_done), self.hit_done)
            self.tgt_locked = torch.where(start_s, torch.zeros_like(self.tgt_locked), self.tgt_locked)
            self.tgt_mode = torch.where(start_s, torch.zeros_like(self.tgt_mode), self.tgt_mode)
            self.g_acc = torch.where(start_s[:, None], torch.zeros_like(self.g_acc), self.g_acc)
            self.dq_acc = torch.where(start_s[:, None], torch.zeros_like(self.dq_acc), self.dq_acc)

    def mark_hit(self, env_ids: torch.Tensor):
        if len(env_ids):
            self.hit_done[env_ids] = True

    def _solve_dls(self, J: torch.Tensor, W_diag: torch.Tensor, err: torch.Tensor) -> torch.Tensor:
        JW = J * W_diag[None, None, :]
        A = torch.bmm(JW, J.transpose(-1, -2))
        eye = torch.eye(3, device=J.device, dtype=J.dtype)[None]
        y = torch.linalg.solve(A + (self.lam ** 2) * eye, err[..., None])
        return torch.bmm(JW.transpose(-1, -2), y).squeeze(-1)

    def delayed_head_covered(self) -> torch.Tensor:
        """Strictly fair VIEW=140 + 0.10s delayed check: are opponent's gloves covering head while body is open?"""
        if not self.tgt_q:
            return torch.zeros(self.N, dtype=torch.bool, device=self.dev)
        idx_d = max(0, len(self.tgt_q) - 1 - self.delay_50)
        head_w, _, body_w, _, _, opp_wp = self.tgt_q[idx_d]
        d_bh = (opp_wp - head_w[:, None, :]).norm(dim=-1).amin(-1)
        cov = (d_bh < 0.30) & (opp_wp[:, :, 2].mean(-1) > head_w[:, 2] - 0.22)
        d_bc = (opp_wp - body_w[:, None, :]).norm(dim=-1).amin(-1)
        body_open = d_bc > 0.24
        me_p = self.ring.world(self.side)[0]
        dist_xy = (head_w[:, :2] - me_p[:, :2]).norm(dim=-1)
        return cov & body_open & (dist_xy < 0.95)

    @torch.no_grad()
    def __call__(self, o: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        self.observe_target_50hz()
        on = self.t_in < self.strike_ticks
        if not on.any() and self.dq_prev.abs().max().item() < 1e-4:
            if self.guard_ki <= 0.0:
                self.t_in = (self.t_in + 1).clamp(max=self.strike_ticks)
                return act
            wp_chk, _ = self.ring.limbs_now(self.side)
            hz_chk = self.ring.scene[self.side].data.body_link_pos_w[:, self.head_me_idx, 2]
            if not (wp_chk[:, :2, 2] > (hz_chk[:, None] - 0.08)).any():
                self.t_in = (self.t_in + 1).clamp(max=self.strike_ticks)
                return act

        idx_d = max(0, len(self.tgt_q) - 1 - self.delay_50)
        head_w, chest_w, body_w, head_v, chest_v, opp_wp = self.tgt_q[idx_d]

        me_p, me_R = self.ring.world(self.side)[:2]
        my_head_z = self.ring.scene[self.side].data.body_link_pos_w[:, self.head_me_idx, 2]
        H_mat = _yaw(_heading(me_R))
        Ht = H_mat.transpose(-1, -2)
        wp, _ = self.ring.limbs_now(self.side)
        arms = self.ring.arms_now(self.side)

        is_l = self.is_left[self.active_m]
        is_b = self.is_body[self.active_m]
        is_h = self.is_hook[self.active_m]
        is_u = self.is_upper[self.active_m]
        is_c = self.is_cross[self.active_m]

        # Fair delayed guard-aware target lock once per punch (at drive_start)
        if self.guard_mode:
            need_lock = on & (self.t_in >= self.drive_start) & (~self.tgt_locked)
            if need_lock.any():
                d_bh = (opp_wp - head_w[:, None, :]).norm(dim=-1).amin(-1)
                cov = (d_bh < 0.30) & (opp_wp[:, :, 2].mean(-1) > head_w[:, 2] - 0.22)
                d_bc = (opp_wp - body_w[:, None, :]).norm(dim=-1).amin(-1)
                body_open = d_bc > 0.24
                mode_new = torch.zeros_like(self.tgt_mode)
                if self.guard_mode == "body":
                    # High guard up + body open -> drive right uppercut & cross under the guard to solar plexus
                    to_body = cov & body_open & (is_u | is_c)
                    mode_new = torch.where(to_body, torch.ones_like(mode_new), mode_new)
                    # Hooks wrap wide around covering gloves toward the temple on the striking side
                    hook_wrap = cov & is_h
                    mode_new = torch.where(hook_wrap, torch.where(is_l, torch.full_like(mode_new, 2), torch.full_like(mode_new, 3)), mode_new)
                elif self.guard_mode == "temple":
                    # High guard up -> uppercut to open solar plexus; cross & hooks around the open side of gloves
                    to_body = cov & body_open & is_u
                    mode_new = torch.where(to_body, torch.ones_like(mode_new), mode_new)
                    # Determine which lateral side (+y or -y in my heading frame) of opp head has less glove coverage
                    opp_wp_rel = mv3(Ht[:, None], opp_wp - head_w[:, None, :])  # [N, 2, 3]
                    mean_gy = opp_wp_rel[:, :, 1].mean(-1)
                    # If opp gloves lean +y (my left), aim -y (temple_R=3), else +y (temple_L=2)
                    open_side = torch.where(mean_gy >= 0.0, torch.full_like(mode_new, 3), torch.full_like(mode_new, 2))
                    to_temple = cov & (is_c | is_h)
                    mode_new = torch.where(to_temple, open_side, mode_new)
                self.tgt_mode = torch.where(need_lock, mode_new, self.tgt_mode)
                self.tgt_locked = self.tgt_locked | need_lock

        tgt_w = torch.where(is_b[:, None], chest_w, head_w)
        if self.guard_mode:
            use_body = self.tgt_mode == 1
            tgt_w = torch.where(use_body[:, None], body_w, tgt_w)
            # Temple offset (+/- 0.11 m along my lateral axis) to slip around covering forearms
            y_lat = H_mat[:, :, 1]
            t_off = torch.where(
                (self.tgt_mode == 2)[:, None],
                0.11 * y_lat,
                torch.where((self.tgt_mode == 3)[:, None], -0.11 * y_lat, torch.zeros_like(tgt_w)),
            )
            tgt_w = tgt_w + t_off

        if self.lead_s > 0.0:
            tgt_v = torch.where((is_b | (self.tgt_mode == 1))[:, None], chest_v, head_v).clamp(-1.5, 1.5)
            tgt_w = tgt_w + self.lead_s * tgt_v

        t_f = self.t_in.float()
        T_f = float(self.strike_ticks)
        drive_ramp = ((t_f - float(self.drive_start) + 1.0) / 3.0).clamp(0.0, 1.0)
        ramp_out = ((T_f - t_f) / 4.0).clamp(0.0, 1.0)

        in_drive = on & (self.t_in >= self.drive_start) & (self.t_in < self.retract_start) & (~self.hit_done)
        in_retract = on & ((self.t_in >= self.retract_start) | self.hit_done)

        dq_des = torch.zeros(self.N, self.J, device=self.dev)

        for hi, arm_sel in ((0, is_l), (1, ~is_l)):
            m_arm = on & arm_sel
            if not m_arm.any():
                continue
            cj = self.chain_j[hi]
            lim = self.chain_dq_lim[hi]
            fist_w = wp[:, hi]
            sh_w = arms[:, hi]

            d_sh = tgt_w - sh_w
            dist_sh = d_sh.norm(dim=-1, keepdim=True).clamp(min=1e-4)
            u_sh = d_sh / dist_sh
            in_rng = ((self.rng_hi - dist_sh.squeeze(-1)) / self.rng_band).clamp(0.0, 1.0)
            in_front = (mv3(Ht, d_sh)[:, 0] > 0.15).float()
            drive_g = (in_rng * in_front * drive_ramp)[:, None]
            drive_ok = in_drive.float() * in_rng * in_front * drive_ramp

            r_des = (dist_sh + self.punch_through).clamp(max=0.72)
            p_drive = sh_w + u_sh * r_des

            early = ((self.t_in >= self.drive_start) & (self.t_in <= self.drive_start + 3)).float()[:, None]
            y_dir = H_mat[:, :, 1] * (1.0 if hi == 0 else -1.0)
            z_dir = H_mat[:, :, 2]
            hook_arc = 0.15 if (self.guard_mode and self.z_cap) else 0.10
            # For body-routed uppercut, skip extra downward dip (target is already solar plexus)
            u_dip = is_u & (self.tgt_mode != 1)
            p_drive = p_drive + (early * is_h.float()[:, None] * hook_arc) * y_dir - (early * u_dip.float()[:, None] * 0.10) * z_dir

            if self.z_cap:
                # Never drive any strike fist above own eyebrow/head level (cures overhead jab/uppercut arcs)
                p_drive = torch.stack((
                    p_drive[:, 0],
                    p_drive[:, 1],
                    torch.minimum(p_drive[:, 2], my_head_z - 0.03).clamp(min=me_p[:, 2] + 0.05),
                ), dim=-1)

            chin_loc = torch.tensor([0.15, 0.17 if hi == 0 else -0.17, self.chin_z], device=self.dev).expand(self.N, 3)
            p_chin = me_p + mv3(H_mat, chin_loc)

            e_drive = p_drive - fist_w
            en_d = e_drive.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            e_drive = e_drive * (en_d.clamp(max=self.e_max) / en_d)

            e_ret = p_chin - fist_w
            en_r = e_ret.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            e_ret = e_ret * (en_r.clamp(max=self.e_max) / en_r)

            J_arm = self.compute_jacobian(hi, fist_w)
            dq_step_d = self._solve_dls(J_arm, self.chain_w_drive[hi], e_drive)
            dq_step_r = self._solve_dls(J_arm, self.chain_w_ret[hi], e_ret)

            acc_cur = self.dq_acc[:, cj]
            acc_drive = (self.leak * acc_cur + (self.ki * drive_g) * dq_step_d).clamp(-lim[None], lim[None])
            acc_next = torch.where(
                (m_arm & in_drive)[:, None],
                acc_drive,
                torch.where((m_arm & in_retract)[:, None], torch.zeros_like(acc_cur), acc_cur),
            )
            self.dq_acc[:, cj] = acc_next

            dq_d = (acc_drive + self.kp * dq_step_d).clamp(-lim[None], lim[None]) * drive_ok[:, None]
            dq_r = (self.retract_k * dq_step_r).clamp(-lim[None], lim[None]) * (ramp_out * in_retract.float())[:, None]
            dq_arm = torch.where(in_drive[:, None], dq_d, dq_r) * m_arm.float()[:, None]
            dq_des[:, cj] = dq_des[:, cj] + dq_arm

            # Non-striking guard-arm cheekbone tuck with integral (kills rear_uppercut overhead lead-hand wave!)
            if self.guard_k > 0.0:
                gi = 1 - hi
                g_cj = self.chain_j[gi]
                g_lim = self.chain_dq_lim[gi]
                g_fist = wp[:, gi]
                g_chin_loc = torch.tensor([0.14, 0.16 if gi == 0 else -0.16, self.chin_z], device=self.dev).expand(self.N, 3)
                p_gchin = me_p + mv3(H_mat, g_chin_loc)
                # Engage from t_in >= 0 whenever non-striking hand rises above chin or during uppercut/cross/hook
                excess_z = ((g_fist[:, 2] - (my_head_z - 0.18)) / 0.08).clamp(0.0, 1.0)
                g_gate = torch.maximum(excess_z, torch.where(is_u, 0.85, 0.35)) * ramp_out * m_arm.float()
                e_g = p_gchin - g_fist
                en_g = e_g.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                e_g = e_g * (en_g.clamp(max=self.e_max) / en_g)
                J_g = self.compute_jacobian(gi, g_fist)
                dq_step_g = self._solve_dls(J_g, self.chain_w_ret[gi], e_g)
                if self.guard_ki > 0.0:
                    ga_cur = self.g_acc[:, g_cj]
                    ga_next = (0.88 * ga_cur + (self.guard_ki * g_gate[:, None]) * dq_step_g).clamp(-g_lim[None], g_lim[None])
                    self.g_acc[:, g_cj] = torch.where(m_arm[:, None], ga_next, ga_cur)
                    dq_g = (ga_next + self.guard_k * dq_step_g).clamp(-g_lim[None], g_lim[None]) * g_gate[:, None]
                else:
                    dq_g = (self.guard_k * dq_step_g).clamp(-g_lim[None], g_lim[None]) * g_gate[:, None]
                dq_des[:, g_cj] = dq_des[:, g_cj] + dq_g

        # Global overhead-wave guard ceiling (even during non-strike / carry-over ticks when guard_ki > 0!)
        if self.guard_ki > 0.0:
            for gi in (0, 1):
                g_fist = wp[:, gi]
                over = ((g_fist[:, 2] - (my_head_z - 0.08)) / 0.06).clamp(0.0, 1.0)
                # Apply ceiling on any hand rising above brow height (excluding active striking hand in drive)
                is_active_drv = in_drive & ((gi == 0) == is_l)
                ceil_g = over * (~is_active_drv).float()
                if (ceil_g > 0.01).any():
                    g_cj = self.chain_j[gi]
                    g_lim = self.chain_dq_lim[gi]
                    g_chin_loc = torch.tensor([0.14, 0.16 if gi == 0 else -0.16, self.chin_z], device=self.dev).expand(self.N, 3)
                    p_gchin = me_p + mv3(H_mat, g_chin_loc)
                    e_c = p_gchin - g_fist
                    en_c = e_c.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    e_c = e_c * (en_c.clamp(max=self.e_max) / en_c)
                    J_c = self.compute_jacobian(gi, g_fist)
                    dq_c = (1.6 * self._solve_dls(J_c, self.chain_w_ret[gi], e_c)).clamp(-g_lim[None], g_lim[None])
                    dq_des[:, g_cj] = dq_des[:, g_cj] + dq_c * ceil_g[:, None]
            self.g_acc = torch.where(on[:, None], self.g_acc, 0.70 * self.g_acc)

        self.dq_acc = torch.where(on[:, None], self.dq_acc, 0.65 * self.dq_acc)

        delta = (dq_des - self.dq_prev).clamp(-self.max_slew, self.max_slew)
        dq_cmd = (1.0 - self.smooth_alpha) * self.dq_prev + self.smooth_alpha * (self.dq_prev + delta)
        self.dq_prev = dq_cmd

        # Apply ONLY on arm/waist joints (NEVER touch or clamp legs or wrists!)
        d_act = dq_cmd / self.ring.alpha.clamp(min=0.08)
        self.t_in = (self.t_in + 1).clamp(max=self.strike_ticks)
        return act + d_act
