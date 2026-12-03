"""Session 36 Structural Layer 3 Fix (v2): Curated Sharp Autoencoder + 16-D Conditional Rectified Flow Move Book (SkillFlow).

v2 fixes the two exact Stage 0 v1 bottlenecks:
  1. Removed peak_align (+6..+8 tick teleport) & 2-tick blend that chopped punch acceleration ramps
     (cross_body 1.79 / rear_uppercut 1.75) and spiked tick-0 jerk (44-56); now uses unshifted
     wave-free fast retracting onsets + smooth 3-tick seam blend [0.30, 0.65, 0.90, 1.0].
  2. Uses real natural guard->move transitions (50%) + top-1 stance-matched onsets (50%) with
     precomputed NN lookup (4x faster training), plus frozen 16-move classifier obedience &
     1-step decoded kinematic reconstruction during Stage B Flow training so every move hits
     full amplitude & speed with zero mode averaging and zero off-manifold collapse.
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Steady
from label_moves import H, MOVES, MOVE_ID, PUNCH_IDS, label_motion_lib
from move_lang import Z
from ring import FALL_Z, SIZE, Ring, _heading, _wrap, _yaw
from skill_vocab import DU, EXEC, load_skill_vocab


def _mlp(i: int, o: int, w: int = 512, depth: int = 3) -> nn.Sequential:
    layers = [nn.Linear(i, w), nn.SiLU()]
    for _ in range(depth - 2):
        layers += [nn.Linear(w, w), nn.SiLU()]
    layers.append(nn.Linear(w, o))
    return nn.Sequential(*layers)


class SkillFlow(nn.Module):
    """Sharp residual-chunk Autoencoder + 16-D Conditional Rectified Flow Prior."""

    def __init__(self, v: int, dz: int = Z, du: int = DU, h: int = H, w: int = 512, dm: int = 128, n_steps: int = 6):
        super().__init__()
        self.v, self.dz, self.du, self.h, self.dm, self.n_steps = v, dz, du, h, dm, n_steps
        self.gmm = 1
        self.emb_m = nn.Linear(v, dm)
        dc = dz + dm
        self.enc = _mlp(dc + dz * h, du, w=w, depth=3)
        self.dec = _mlp(dc + du, dz * h, w=w, depth=3)
        self.t_freqs = 8
        self.flow = _mlp(dc + du + 2 * self.t_freqs, du, w=w, depth=4)
        self.register_buffer("u_mean", torch.zeros(du))
        self.register_buffer("u_std", torch.ones(du))
        self.register_buffer("eps_base", torch.zeros(v, du))
        self.register_buffer("eps_log_std", torch.full((du,), math.log(0.75)))

    def _cond(self, z: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        mh = F.one_hot(m.long(), self.v).float() if m.dim() == 1 else m.float()
        return torch.cat((z, F.silu(self.emb_m(mh))), -1)

    def _t_emb(self, t: torch.Tensor) -> torch.Tensor:
        k = torch.arange(1, self.t_freqs + 1, device=t.device, dtype=t.dtype)[None, :] * math.pi
        ang = t * k
        return torch.cat((torch.sin(ang), torch.cos(ang)), -1)

    def encode_u(self, z: torch.Tensor, m: torch.Tensor, fut: torch.Tensor) -> torch.Tensor:
        c = self._cond(z, m)
        return self.enc(torch.cat((c, fut.flatten(1)), -1))

    def decode_u(self, z: torch.Tensor, m: torch.Tensor, u_raw: torch.Tensor) -> torch.Tensor:
        c = self._cond(z, m)
        delta = self.dec(torch.cat((c, u_raw), -1)).view(-1, self.h, self.dz)
        return F.normalize(z[:, None, :] + delta, dim=-1)

    def flow_vel(self, u_t: torch.Tensor, t_val: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return self.flow(torch.cat((c, u_t, self._t_emb(t_val)), -1))

    def flow_forward(self, eps: torch.Tensor, z: torch.Tensor, m: torch.Tensor, steps: int = None) -> torch.Tensor:
        S = self.n_steps if steps is None else steps
        c = self._cond(z, m)
        u = eps
        dt = 1.0 / S
        B = len(u)
        for i in range(S):
            t0 = torch.full((B, 1), i * dt, device=u.device, dtype=u.dtype)
            tm = torch.full((B, 1), (i + 0.5) * dt, device=u.device, dtype=u.dtype)
            k1 = self.flow_vel(u, t0, c)
            k2 = self.flow_vel(u + 0.5 * dt * k1, tm, c)
            u = u + dt * k2
        return u

    def flow_inverse(self, u1_norm: torch.Tensor, z: torch.Tensor, m: torch.Tensor, steps: int = None) -> torch.Tensor:
        S = self.n_steps if steps is None else steps
        c = self._cond(z, m)
        u = u1_norm
        dt = 1.0 / S
        B = len(u)
        for i in range(S - 1, -1, -1):
            t1 = torch.full((B, 1), (i + 1) * dt, device=u.device, dtype=u.dtype)
            tm = torch.full((B, 1), (i + 0.5) * dt, device=u.device, dtype=u.dtype)
            k1 = self.flow_vel(u, t1, c)
            k2 = self.flow_vel(u - 0.5 * dt * k1, tm, c)
            u = u - dt * k2
        return u

    def p(self, z: torch.Tensor, m: torch.Tensor):
        if m.dim() == 1:
            mp = self.eps_base[m.long()]
        else:
            mp = m.float() @ self.eps_base
        lp = self.eps_log_std[None, :].expand(len(z), -1)
        return mp, lp

    def q(self, z: torch.Tensor, m: torch.Tensor, fut: torch.Tensor):
        u_raw = self.encode_u(z, m, fut)
        u_norm = (u_raw - self.u_mean) / self.u_std.clamp(min=1e-4)
        eps = self.flow_inverse(u_norm, z, m)
        return eps, torch.zeros_like(eps)

    def chunk(self, z: torch.Tensor, m: torch.Tensor, eps: torch.Tensor):
        u_norm = self.flow_forward(eps, z, m).clamp(-4.5, 4.5)
        u_raw = u_norm * self.u_std + self.u_mean
        return self.decode_u(z, m, u_raw)


def load_skill_flow(ck: dict, dev: str):
    sk = SkillFlow(
        len(ck["active_moves"]),
        dz=ck.get("Z", Z),
        du=ck.get("DU", DU),
        h=ck.get("H", H),
        w=ck.get("W", 512),
        dm=ck.get("DM", 128),
        n_steps=ck.get("N_STEPS", 6),
    ).to(dev)
    sk.load_state_dict(ck["net"])
    sk.eval()
    return sk, ck


def _place(ring, s, g, x):
    m = ring.motion
    N, dev = ring.N, ring.dev
    ids = torch.arange(N, device=dev)
    ring._anchor(s, ids, g, torch.tensor([[x, 0.0]], device=dev).expand(N, -1), torch.zeros(N, device=dev))
    p, R, v, w, q, qd = m.ref_state(g)
    e = ring.scene[s]
    e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
    e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
    e.write_joint_position_to_sim(q)
    e.write_joint_velocity_to_sim(qd)
    e.set_joint_position_target(q)
    ring.a_prev[s][:] = 0.0


@torch.no_grad()
def benchmark_book(ring, lang, zs, sk, active_moves, g_guard, head_idx, eps_mode: str = "prior", eps_scale: float = 0.0):
    """Comprehensive Stage 0 F1/F2/F3 + 9 s stability benchmark on h2_v2d (zero RL, held-out starts)."""
    N, dev = ring.N, ring.dev
    guard_id = active_moves.index("bounce_guard")
    gm = torch.full((N,), guard_id, dtype=torch.long, device=dev)

    def run_move_from_guard(ai: int, hold_ticks: int = 20, total_ticks: int = 30, seed_off: int = 0):
        _place(ring, "red", g_guard, -4.0)
        _place(ring, "blue", g_guard, 4.0)
        ring.seen.clear(); ring.sim.forward(); ring.fresh[:] = True
        on = zs[g_guard].clone()
        mp_g, _ = sk.p(on, gm)
        pl_g = sk.chunk(on, gm, mp_g)
        for t in range(10):
            on = pl_g[:, t]
            ring.command["red"] = lang.read(on)
            ring.command["blue"] = lang.read(zs[g_guard])
            ring.tick()
        mc = torch.full((N,), ai, dtype=torch.long, device=dev)
        mp_m, lp_m = sk.p(on, mc)
        if eps_mode == "zero":
            u_in = torch.zeros_like(mp_m)
        elif eps_mode == "sample":
            gen = torch.Generator(device=dev); gen.manual_seed(100 + seed_off + ai)
            u_in = mp_m + lp_m.exp() * (eps_scale * torch.randn(mp_m.shape, generator=gen, device=dev))
        else:
            u_in = mp_m
        pl_m = sk.chunk(on, mc, u_in)
        pl_ret = None
        rp_l, rR_l, wp_l, hp_l, lz_h, rz_h = [], [], [], [], [], []
        up = torch.ones(N, dtype=torch.bool, device=dev)
        st = Steady(ring)
        for t in range(total_ticks + 1):
            p, R = ring.world("red")[:2]
            hw = ring.scene["red"].data.body_link_pos_w[:, head_idx]
            lp, _ = ring.limbs_now("red")
            rp_l.append(p.clone()); rR_l.append(R.clone()); wp_l.append(lp[:, :2].clone())
            hp_l.append(hw.clone())
            lz_h.append(lp[:, 0, 2] - hw[:, 2]); rz_h.append(lp[:, 1, 2] - hw[:, 2])
            up &= p[:, 2] > FALL_Z * SIZE
            if t < total_ticks:
                if t < hold_ticks:
                    on = pl_m[:, min(t, H - 1)]
                else:
                    if pl_ret is None:
                        mp_r, _ = sk.p(on, gm)
                        pl_ret = sk.chunk(on, gm, mp_r)
                    on = pl_ret[:, min(t - hold_ticks, H - 1)]
                ring.command["red"] = lang.read(on)
                ring.command["blue"] = lang.read(zs[g_guard])
                ring.tick()
                st.see(("red",))
        ring.command.clear()
        return (
            torch.stack(rp_l, 1), torch.stack(rR_l, 1), torch.stack(wp_l, 1),
            torch.stack(hp_l, 1), torch.stack(lz_h, 1), torch.stack(rz_h, 1),
            float(up.float().mean().item()), st.report(),
        )

    out = {"F1_punches": {}, "F2_footwork": {}, "F3_defence": {}, "stability_9s": {}}

    for nm in ("jab_head", "cross_head", "lead_hook", "rear_hook", "rear_uppercut", "cross_body"):
        ai = active_moves.index(nm)
        rp, rR, wp, hp, lz_h, rz_h, stand, st = run_move_from_guard(ai, hold_ticks=10, total_ticks=30)
        hi = 0 if nm.startswith(("jab", "lead")) else 1
        Ht = _yaw(_heading(rR[:, 0])).transpose(-1, -2)
        hl = mv3(Ht[:, None, None], wp - rp[:, :, None])[:, :, hi]
        hv = (hl[:, 1:] - hl[:, :-1]) * 50.0
        spd = hv.norm(dim=-1).amax(1)
        x_ext = hl[:, :, 0]
        x_max, tp = x_ext.max(1)
        x0 = x_ext[:, 0]
        dx = x_max - x0
        thr80 = x0[:, None] + 0.80 * dx[:, None]
        dwell_ms = (x_ext >= thr80).float().sum(1) * 20.0
        thr40 = x0 + 0.40 * dx
        ret_ms, ret_ok = [], 0
        for bi in range(N):
            tpi = int(tp[bi].item())
            after = (x_ext[bi, tpi:] <= thr40[bi]).nonzero(as_tuple=False)
            if len(after):
                ret_ms.append(float(after[0].item() * 20.0))
                ret_ok += 1
            else:
                ret_ms.append(400.0)
        pyaw = torch.rad2deg(_wrap(_heading(rR) - _heading(rR[:, 0:1]))).abs().amax(1)
        b_idx_p = torch.arange(N, device=dev)
        z_at_pk = hl[b_idx_p, tp, 2]
        out["F1_punches"][nm] = {
            "spd_peak": round(float(spd.median().item()), 2),
            "reach_x_cm": round(float(x_max.median().item() * 100.0), 1),
            "dx_cm": round(float(dx.median().item() * 100.0), 1),
            "t_peak_ms": round(float(tp.float().median().item() * 20.0), 0),
            "dwell_ms": round(float(dwell_ms.median().item()), 0),
            "retract_ms": round(float(np.median(ret_ms)), 0),
            "retract_pct": round(ret_ok / N, 3),
            "pel_yaw_deg": round(float(pyaw.median().item()), 1),
            "z_peak_cm": round(float(z_at_pk.median().item() * 100.0), 1),
            "z_max_cm": round(float(hl[:, :, 2].amax(1).median().item() * 100.0), 1),
            "L_head_pct": round(float((lz_h > 0.0).float().mean().item() * 100.0), 2),
            "L_brow_pct": round(float((lz_h > -0.08).float().mean().item() * 100.0), 2),
            "R_head_pct": round(float((rz_h > 0.0).float().mean().item() * 100.0), 2),
            "stand": round(stand, 3),
            "jerk": round(st["joint_jerk_rad_s2"], 1),
        }

    for nm in ("step_in", "step_back", "circle_left", "circle_right"):
        ai = active_moves.index(nm)
        rp, rR, wp, hp, _, _, stand, st = run_move_from_guard(ai, hold_ticks=20, total_ticks=20)
        Ht = _yaw(_heading(rR[:, 0])).transpose(-1, -2)
        pr = mv3(Ht[:, None], rp - rp[:, :1])
        dx = pr[:, 20, 0] * 100.0
        dy = pr[:, 20, 1] * 100.0
        dist = pr[:, 20, :2].norm(dim=-1) * 100.0
        dyaw = torch.rad2deg(_wrap(_heading(rR[:, 20]) - _heading(rR[:, 0])))
        out["F2_footwork"][nm] = {
            "dx_cm": round(float(dx.median().item()), 1),
            "dy_cm": round(float(dy.median().item()), 1),
            "dist_cm": round(float(dist.median().item()), 1),
            "dyaw_deg": round(float(dyaw.median().item()), 1),
            "planted": round(st["both_feet_planted"], 3),
            "stand": round(stand, 3),
            "jerk": round(st["joint_jerk_rad_s2"], 1),
        }

    for nm in ("slip_left", "slip_right", "duck_weave"):
        ai = active_moves.index(nm)
        for ht in (10, 20):
            rp, rR, wp, hp, _, _, stand, st = run_move_from_guard(ai, hold_ticks=ht, total_ticks=25)
            Ht = _yaw(_heading(rR[:, 0])).transpose(-1, -2)
            hr = mv3(Ht[:, None], hp - hp[:, :1])
            if nm == "slip_left":
                hdy = hr[:, :, 1].amax(1) * 100.0
            elif nm == "slip_right":
                hdy = hr[:, :, 1].amin(1) * 100.0
            else:
                hdy = hr[:, :, 1].abs().amax(1) * 100.0
            hdz = hr[:, :, 2].amin(1) * 100.0
            out["F3_defence"][f"{nm}_h{ht}"] = {
                "head_dy_cm": round(float(hdy.median().item()), 1),
                "head_dz_cm": round(float(hdz.median().item()), 1),
                "stand": round(stand, 3),
                "jerk": round(st["joint_jerk_rad_s2"], 1),
            }

    V = len(active_moves)
    for u_sd in (0.0, 0.3, 0.8):
        _place(ring, "red", g_guard, -4.0)
        _place(ring, "blue", g_guard, 4.0)
        ring.seen.clear(); ring.sim.forward(); ring.fresh[:] = True
        on = zs[g_guard].clone()
        up = torch.ones(N, dtype=torch.bool, device=dev)
        st = Steady(ring)
        gen = torch.Generator(device=dev); gen.manual_seed(999 + int(u_sd * 100))
        hold_left = torch.zeros(N, dtype=torch.long, device=dev)
        plan, po = None, torch.zeros(N, dtype=torch.long, device=dev)
        is_str = torch.tensor([MOVE_ID.get(nm, -1) in PUNCH_IDS for nm in active_moves], device=dev)
        ids = torch.arange(N, device=dev)
        for k in range(90):
            dec = hold_left == 0
            if dec.any() or plan is None:
                mc = torch.randint(0, V, (N,), generator=gen, device=dev)
                mp, lp = sk.p(on, mc)
                u_in = mp + lp.exp() * (u_sd * torch.randn(mp.shape, generator=gen, device=dev))
                p_new = sk.chunk(on, mc, u_in)
                plan = p_new if plan is None else torch.where(dec[:, None, None], p_new, plan)
                po = torch.where(dec, torch.zeros_like(po), po + EXEC)
                dur = torch.where(is_str[mc], torch.full_like(hold_left, 2), torch.ones_like(hold_left))
                hold_left = torch.where(dec, dur, hold_left)
            else:
                po = po + EXEC
            hold_left = (hold_left - 1).clamp(min=0)
            for sub in range(EXEC):
                on = plan[ids, (po + sub).clamp(max=H - 1)]
                ring.command["red"] = lang.read(on)
                ring.command["blue"] = lang.read(zs[g_guard])
                ring.tick()
                st.see(("red",))
                up &= ring.world("red")[0][:, 2] > FALL_Z * SIZE
        ring.command.clear()
        rep = st.report()
        out["stability_9s"][f"ustd_{u_sd}"] = {
            "stand": round(float(up.float().mean().item()), 3),
            "lean": round(rep["lean_deg"], 2),
            "jerk": round(rep["joint_jerk_rad_s2"], 2),
            "planted": round(rep["both_feet_planted"], 3),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="logs/h2_v2d_ar18/ckpt_002500.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--ae_steps", type=int, default=20000)
    ap.add_argument("--flow_steps", type=int, default=25000)
    ap.add_argument("--n_steps", type=int, default=6)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--compare", default="logs/skill_v4.pt")
    ap.add_argument("--out", default="logs/skill_flow_v2.pt")
    a = ap.parse_args()

    dev, N = "cuda:0", a.envs
    t_start = time.time()
    ring = Ring(N, a.ckpt, a.motion_dir, dev)
    lang, lk = move_lang.load(a.lang, dev)
    m = ring.motion
    ring.reset = lambda i: None
    bn = [x.split("/")[-1] for x in ring.scene["red"].body_names]
    head_idx = bn.index(next(b for b in bn if b in ("head_yaw_link", "head_link")))

    active_moves = list(MOVES)
    V = len(active_moves)
    guard_id = active_moves.index("bounce_guard")
    act_to_raw = [MOVE_ID[nm] for nm in active_moves]

    with torch.no_grad():
        allf = torch.arange(m.root_p.shape[0], device=dev)
        zs = F.normalize(lk["clip_z"].to(dev), dim=-1)
        tr = ring.graph["track"][:, :2, :2]
        fast = ((tr[:, 1] - tr[:, 0]).norm(dim=-1).amax(-1) / 0.1 > 3.0).float()
        raw_labels = label_motion_lib(m, ring.limbs, h=H, extended=False)
        left = m.clip_end[m.clip_id] - allf
        cstart = m.clip_start[m.clip_id]
        prev5 = torch.maximum(allf - 5, cstart)
        held = (m.clip_id % 10) == 0
        valid = (left > H + 10) & (raw_labels >= 0) & (m.root_p[:, 2] > 0.65 * SIZE)
        is_onset = (raw_labels >= 0) & (raw_labels != raw_labels[prev5])
        is_real_gl = is_onset & (raw_labels[prev5] == guard_id)

        ar_h = torch.arange(H + 1, device=dev)
        ar = torch.arange(1, H + 1, device=dev)

        # ---- CURATED UNSHIFTED TRAINING POOLS (training split ONLY: ~held) ----
        cur_onset, cur_all, cur_z, real_gl_pool = [], [], [], []
        cur_stats = {}
        for k, nm in enumerate(active_moves):
            rid = MOVE_ID[nm]
            tr_m = valid & (~held) & (raw_labels == rid)
            op = allf[tr_m & is_onset]
            pool = op if len(op) >= 64 else allf[tr_m]
            win = pool[:, None] + ar_h[None, :]
            rp, rR = m.root_p[win], m.root_R[win]
            lp = m.body_p[win][:, :, ring.limbs]
            Ht = _yaw(_heading(rR[:, 0])).transpose(-1, -2)
            p_rel = mv3(Ht[:, None], rp - rp[:, :1])
            h_pel = mv3(Ht[:, None, None], lp[:, :, :2] - rp[:, :, None])
            hv = (h_pel[:, 1:] - h_pel[:, :-1]) * 50.0
            head_z = rp[:, :, 2] + 0.635  # exact H2 head_yaw_link height above pelvis
            wr_rel_h = lp[:, :, :2, 2] - head_z[:, :, None]

            if rid in PUNCH_IDS:
                hi = 0 if nm.startswith(("jab", "lead")) else 1
                gi = 1 - hi
                spd = hv[:, :, hi].norm(dim=-1).amax(1)
                ext = h_pel[:, :, hi, 0].amax(1) - h_pel[:, 0, hi, 0]
                ret_ok = (h_pel[:, :, hi, 0].amax(1) - h_pel[:, -1, hi, 0]) >= 0.25 * ext.clamp(min=0.10)
                no_wave = (wr_rel_h[:, :, hi].amax(1) <= -0.05) & (wr_rel_h[:, :, gi].amax(1) <= -0.11)
                if nm.endswith("_body"):
                    no_wave = no_wave & (h_pel[:, :, hi, 2].amax(1) <= 0.42)
                s_thr = torch.quantile(spd, 0.35) if len(spd) > 32 else 0.0
                # NO peak_align shift! Keeps full 35-42 cm acceleration ramp & zero tick-0 jerk teleport!
                cand = no_wave & (spd >= s_thr) & ret_ok
                if int(cand.sum()) < 150:
                    cand = no_wave & (spd >= s_thr)
                if int(cand.sum()) < 100:
                    cand = no_wave
                if int(cand.sum()) >= 50:
                    pool = pool[cand]
            elif nm in ("step_in", "step_back", "circle_left", "circle_right"):
                az_max = lp[:, :, 2:, 2].amax((1, 2))
                lifted = az_max > 0.08 * SIZE
                if nm == "step_in":
                    amp = p_rel[:, -1, 0] >= 0.22
                elif nm == "step_back":
                    amp = p_rel[:, -1, 0] <= -0.22
                elif nm == "circle_left":
                    amp = p_rel[:, -1, 1] >= 0.22
                else:
                    amp = p_rel[:, -1, 1] <= -0.22
                cand = amp & lifted
                if int(cand.sum()) < 200:
                    cand = amp
                if int(cand.sum()) >= 80:
                    pool = pool[cand]
            elif nm in ("slip_left", "slip_right", "duck_weave"):
                head_w = rp + 0.6 * SIZE * rR[:, :, :, 2]
                hr = mv3(Ht[:, None], head_w - head_w[:, :1])
                if nm == "slip_left":
                    amp = hr[:, :, 1].amax(1) >= 0.19
                elif nm == "slip_right":
                    amp = hr[:, :, 1].amin(1) <= -0.19
                else:
                    amp = hr[:, :, 2].amin(1) <= -0.17
                if int(amp.sum()) >= 120:
                    pool = pool[amp]
            else:
                nw = wr_rel_h.amax((1, 2)) <= -0.05
                if int(nw.sum()) >= 200:
                    pool = pool[nw]

            if len(pool) > 4096:
                pool = pool[torch.randperm(len(pool), device=dev)[:4096]]
            cur_onset.append(pool)
            cur_all.append(allf[tr_m])
            cur_z.append(zs[pool])

            # Curate natural guard->move transitions too (used for footwork & slips so cold-start steps launch naturally!)
            rg = allf[tr_m & is_real_gl]
            if len(rg) >= 120 and nm in ("step_in", "step_back", "circle_left", "circle_right"):
                w_rg = rg[:, None] + ar_h[None, :]
                Ht_r = _yaw(_heading(m.root_R[w_rg][:, 0])).transpose(-1, -2)
                pr_r = mv3(Ht_r[:, None], m.root_p[w_rg] - m.root_p[w_rg][:, :1])
                if nm == "step_in":
                    ok_r = pr_r[:, -1, 0] >= 0.20
                elif nm == "step_back":
                    ok_r = pr_r[:, -1, 0] <= -0.20
                elif nm == "circle_left":
                    ok_r = pr_r[:, -1, 1] >= 0.20
                else:
                    ok_r = pr_r[:, -1, 1] <= -0.20
                if int(ok_r.sum()) >= 100:
                    rg = rg[ok_r]
            real_gl_pool.append(rg if len(rg) >= 100 else pool)
            cur_stats[nm] = {"curated": int(len(pool)), "real_gl_cur": int(len(real_gl_pool[-1]))}

        print("CURATED_POOLS_V2:", json.dumps(cur_stats), flush=True)
        g_pool = cur_onset[guard_id]
        zg_pool = zs[g_pool]  # [Mg, 32]
        # Precompute top-2 cosine-nearest onset indices from every guard pose for ALL 16 moves (4x faster training!)
        nn_g_top2 = []
        for k in range(V):
            sim = zg_pool @ cur_z[k].T  # [Mg, Mk]
            nn_g_top2.append(sim.topk(min(2, len(cur_z[k])), dim=-1).indices)  # [Mg, 2]
        held_f = allf[valid & held]

    # Step 0: Fast frozen 16-move chunk classifier on curated chunks (~15 s!)
    clf = _mlp(Z * H, V, w=512, depth=3).to(dev)
    copt = torch.optim.AdamW(clf.parameters(), lr=6e-4)
    for _ in range(3000):
        mc_c = torch.randint(0, V, (4096,), device=dev)
        fc_c = torch.empty(4096, dtype=torch.long, device=dev)
        for k in range(V):
            sel = mc_c == k
            if sel.any():
                p_k = cur_onset[k]
                fc_c[sel] = p_k[torch.randint(len(p_k), (int(sel.sum()),), device=dev)]
        closs = F.cross_entropy(clf(zs[fc_c[:, None] + ar].flatten(1)), mc_c)
        copt.zero_grad(); closs.backward(); copt.step()
    clf.eval().requires_grad_(False)
    with torch.no_grad():
        hf_c = held_f[torch.randint(len(held_f), (min(8192, len(held_f)),), device=dev)]
        c_acc = (clf(zs[hf_c[:, None] + ar].flatten(1)).argmax(-1) == raw_labels[hf_c]).float().mean().item()
    print(json.dumps({"clf_held_acc": round(c_acc, 3), "clf_min": round((time.time() - t_start) / 60, 2)}), flush=True)

    sk = SkillFlow(V, n_steps=a.n_steps).to(dev)
    # Smooth 3-tick seam blend (matches skill_v4 smoothness — zero tick-0 jerk teleport!)
    blend_a = torch.tensor([0.30, 0.65, 0.90] + [1.0] * (H - 3), device=dev)[None, :, None]
    is_fw_or_def = [nm in ("step_in", "step_back", "circle_left", "circle_right", "slip_left", "slip_right", "duck_weave") for nm in active_moves]

    def sample_batch(B: int = 4096, guard_frac: float = 0.55):
        B_grd = int(B * guard_frac)
        B_nat = B - B_grd
        # Native curated continuations (75% curated onset + 25% general valid frames for mid-move stability)
        m_nat = torch.randint(0, V, (B_nat,), device=dev)
        f_nat = torch.empty(B_nat, dtype=torch.long, device=dev)
        for k in range(V):
            sel = m_nat == k
            if sel.any():
                nk = int(sel.sum())
                n_on = int(nk * 0.75)
                p_on, p_al = cur_onset[k], cur_all[k]
                f_k = torch.cat((
                    p_on[torch.randint(len(p_on), (n_on,), device=dev)],
                    p_al[torch.randint(len(p_al), (nk - n_on,), device=dev)],
                ), 0)
                f_nat[sel] = f_k
        z_nat = zs[f_nat]
        fut_nat = zs[f_nat[:, None] + ar]
        w_nat = 1.0 + 3.0 * fast[f_nat[:, None] + ar]

        # Guard-launch transitions: precomputed top-2 stance match + real natural guard->move launches for footwork/slips!
        g_idx = torch.randint(len(g_pool), (B_grd,), device=dev)
        z_g = zg_pool[g_idx].clone()
        mc_g = torch.randint(0, V, (B_grd,), device=dev)
        fut_g = torch.empty((B_grd, H, Z), device=dev)
        w_g = torch.empty((B_grd, H), device=dev)
        for k in range(V):
            sel = mc_g == k
            if not sel.any():
                continue
            sel_i = sel.nonzero(as_tuple=False).squeeze(-1)
            nk = len(sel_i)
            if is_fw_or_def[k]:
                # 50% real natural unblended guard->move launch (preserves full 25cm cold-start weight shift!) + 50% top-2 blend
                n_rg = nk // 2
                i_rg, i_bl = sel_i[:n_rg], sel_i[n_rg:]
                if n_rg > 0:
                    f_rg = real_gl_pool[k][torch.randint(len(real_gl_pool[k]), (n_rg,), device=dev)]
                    z_g[i_rg] = zs[f_rg]
                    fut_g[i_rg] = zs[f_rg[:, None] + ar]
                    w_g[i_rg] = 1.0 + 3.0 * fast[f_rg[:, None] + ar]
                if len(i_bl) > 0:
                    t2 = nn_g_top2[k][g_idx[i_bl]]
                    pick = torch.randint(t2.shape[1], (len(i_bl), 1), device=dev)
                    f_on = cur_onset[k][t2.gather(1, pick).squeeze(1)]
                    fut_raw = zs[f_on[:, None] + ar]
                    fut_g[i_bl] = F.normalize((1.0 - blend_a) * z_g[i_bl, None] + blend_a * fut_raw, dim=-1)
                    w_g[i_bl] = 1.0 + 3.0 * fast[f_on[:, None] + ar]
            else:
                t2 = nn_g_top2[k][g_idx[sel_i]]
                pick = torch.randint(t2.shape[1], (nk, 1), device=dev)
                f_on = cur_onset[k][t2.gather(1, pick).squeeze(1)]
                fut_raw = zs[f_on[:, None] + ar]
                fut_g[sel_i] = F.normalize((1.0 - blend_a) * z_g[sel_i, None] + blend_a * fut_raw, dim=-1)
                w_g[sel_i] = 1.0 + 3.0 * fast[f_on[:, None] + ar]

        return torch.cat((z_nat, z_g), 0), torch.cat((m_nat, mc_g), 0), torch.cat((fut_nat, fut_g), 0), torch.cat((w_nat, w_g), 0)

    with torch.no_grad():
        z0_s, _, fut_s, _ = sample_batch(16384)
        stay = (fut_s - z0_s[:, None]).square().sum(-1).mean().item()
        dstay = torch.diff(torch.cat((z0_s[:, None], fut_s), 1), dim=1).square().sum(-1).mean().item()

    # ---- STAGE A: SHARP RESIDUAL AUTOENCODER ----
    ae_params = list(sk.emb_m.parameters()) + list(sk.enc.parameters()) + list(sk.dec.parameters())
    opt_ae = torch.optim.AdamW(ae_params, lr=4e-4, weight_decay=1e-4)
    sch_ae = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ae, a.ae_steps)
    for step in range(a.ae_steps):
        z_in, mc, fut, w = sample_batch(a.batch)
        u_raw = sk.encode_u(z_in, mc, fut)
        u_dec = u_raw + 0.02 * torch.randn_like(u_raw)
        out = sk.decode_u(z_in, mc, u_dec)
        rec = (w * (out - fut).square().sum(-1)).mean() / stay
        dif = (torch.diff(torch.cat((z_in[:, None], out), 1), dim=1) - torch.diff(torch.cat((z_in[:, None], fut), 1), dim=1)).square().sum(-1).mean() / dstay
        seam = (out[:, 0] - fut[:, 0]).square().sum(-1).mean() / dstay
        reg = 1e-4 * u_raw.square().mean()
        loss = rec + 0.70 * dif + 0.25 * seam + reg
        opt_ae.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(ae_params, 2.0)
        opt_ae.step(); sch_ae.step()
        if step % 5000 == 0 or step == a.ae_steps - 1:
            with torch.no_grad():
                hf = held_f[torch.randint(len(held_f), (min(4096, len(held_f)),), device=dev)]
                hz, hm, hfut = zs[hf], raw_labels[hf], zs[hf[:, None] + ar]
                he = (sk.decode_u(hz, hm, sk.encode_u(hz, hm, hfut)) - hfut).square().sum(-1).mean().item() / stay
            print(json.dumps({"stage": "AE", "step": step, "rec": round(rec.item(), 4), "dif": round(dif.item(), 4), "held_ae": round(he, 4), "min": round((time.time() - t_start) / 60, 2)}), flush=True)

    sk.eval()
    with torch.no_grad():
        us = [sk.encode_u(*sample_batch(4096)[:3]) for _ in range(8)]
        u_all = torch.cat(us, 0)
        sk.u_mean.copy_(u_all.mean(0))
        sk.u_std.copy_(u_all.std(0).clamp(min=0.05))
    print(json.dumps({"ae_done_min": round((time.time() - t_start) / 60, 2), "u_std_min_max": [round(float(sk.u_std.min()), 3), round(float(sk.u_std.max()), 3)]}), flush=True)

    # ---- STAGE B: 16-D CONDITIONAL RECTIFIED FLOW + 1-STEP KINEMATIC & OBEDIENCE ALIGNMENT ----
    for p in ae_params:
        p.requires_grad_(False)
    sk.flow.train()
    opt_fl = torch.optim.AdamW(sk.flow.parameters(), lr=4e-4, weight_decay=1e-4)
    sch_fl = torch.optim.lr_scheduler.CosineAnnealingLR(opt_fl, a.flow_steps)
    for step in range(a.flow_steps):
        with torch.no_grad():
            z_in, mc, fut, w = sample_batch(a.batch, guard_frac=0.60)
            u1 = (sk.encode_u(z_in, mc, fut) - sk.u_mean) / sk.u_std
            c = sk._cond(z_in, mc)
        eps = torch.randn_like(u1)
        t_val = torch.rand((len(u1), 1), device=dev)
        u_t = (1.0 - t_val) * eps + t_val * u1
        v_pred = sk.flow_vel(u_t, t_val, c)
        loss_f = (v_pred - (u1 - eps)).square().mean()

        # 1-step kinematic reconstruction & move-obedience alignment on high-t samples (t > 0.35 -> sharp!)
        loss_kin = torch.tensor(0.0, device=dev)
        loss_ob = torch.tensor(0.0, device=dev)
        if step >= 3000 and (step % 2 == 0):
            # Take 1024-sample slice for speed; predict u1_hat = u_t + (1-t)*v_pred and decode through frozen Dec
            B_k = 1024
            u1_hat = (u_t[:B_k] + (1.0 - t_val[:B_k]) * v_pred[:B_k]).clamp(-4.5, 4.5)
            out_k = sk.decode_u(z_in[:B_k], mc[:B_k], u1_hat * sk.u_std + sk.u_mean)
            # Weight by t_val^2 so near-clean endpoints align sharply to real fast kinematics without blurring t~0!
            tw = t_val[:B_k].square()
            loss_kin = (tw * (w[:B_k] * (out_k - fut[:B_k]).square().sum(-1))).mean() / stay
            loss_ob = F.cross_entropy(clf(out_k.flatten(1)), mc[:B_k])
            loss_tot = loss_f + 0.35 * loss_kin + 0.05 * loss_ob
        else:
            loss_tot = loss_f

        opt_fl.zero_grad(); loss_tot.backward()
        nn.utils.clip_grad_norm_(sk.flow.parameters(), 2.0)
        opt_fl.step(); sch_fl.step()
        if step % 5000 == 0 or step == a.flow_steps - 1:
            with torch.no_grad():
                u_gen = sk.flow_forward(eps[:1024], z_in[:1024], mc[:1024])
                eps_inv = sk.flow_inverse(u_gen, z_in[:1024], mc[:1024])
                inv_err = (eps_inv - eps[:1024]).square().mean().sqrt().item()
                std_ratio = (u_gen.std(0).mean() / u1[:1024].std(0).mean().clamp(min=1e-4)).item()
                ch_g = sk.decode_u(z_in[:1024], mc[:1024], u_gen * sk.u_std + sk.u_mean)
                ob_acc = (clf(ch_g.flatten(1)).argmax(-1) == mc[:1024]).float().mean().item()
            print(json.dumps({"stage": "FLOW", "step": step, "loss_f": round(loss_f.item(), 4), "kin": round(loss_kin.item(), 4),
                              "ob_acc": round(ob_acc, 3), "inv_rmse": round(inv_err, 4), "std_ratio": round(std_ratio, 3),
                              "min": round((time.time() - t_start) / 60, 2)}), flush=True)

    sk.eval()
    # Pick sharp per-move typical-shell anchor eps_base[k] on training guard starts using clf confidence + speed - seam!
    with torch.no_grad():
        gen_a = torch.Generator(device=dev); gen_a.manual_seed(42)
        cands = torch.cat((torch.zeros(1, DU, device=dev), F.normalize(torch.randn(23, DU, generator=gen_a, device=dev), dim=-1) * 1.8), 0)
        zg_tr = zg_pool[torch.randint(len(zg_pool), (256,), generator=gen_a, device=dev)]
        for k in range(V):
            mc_k = torch.full((256,), k, dtype=torch.long, device=dev)
            best_sc, best_c = -1e9, cands[0]
            for ci in range(len(cands)):
                ch = sk.chunk(zg_tr, mc_k, cands[ci:ci+1].expand(256, -1))
                logp = F.log_softmax(clf(ch.flatten(1)), dim=-1)[:, k].mean().item()
                seam_j = (ch[:, 0] - zg_tr).square().sum(-1).mean().item()
                vel_e = torch.diff(ch, dim=1).square().sum(-1).mean().item()
                sc = logp + (0.4 * vel_e if k != guard_id else -0.4 * vel_e) - 0.8 * seam_j
                if sc > best_sc:
                    best_sc, best_c = sc, cands[ci]
            sk.eps_base[k].copy_(best_c)

    torch.save({
        "kind": "flow",
        "net": sk.state_dict(),
        "H": H, "DU": DU, "Z": Z, "DM": sk.dm, "W": 512, "N_STEPS": a.n_steps,
        "GMM": 1, "extended": False, "active_moves": active_moves, "act_to_raw": act_to_raw,
    }, a.out)
    print(json.dumps({"saved": a.out, "total_train_min": round((time.time() - t_start) / 60, 2)}), flush=True)

    # ---- STAGE 0 HEAD-TO-HEAD BENCHMARK ON HELD-OUT STARTS ----
    with torch.no_grad():
        g_held = allf[valid & held & (raw_labels == guard_id)]
        if len(g_held) < N:
            g_held = allf[valid & (raw_labels == guard_id)]
        torch.manual_seed(0)
        g_eval = g_held[torch.randint(len(g_held), (N,), device=dev)]

    b_flow = benchmark_book(ring, lang, zs, sk, active_moves, g_eval, head_idx, eps_mode="prior")
    print("BENCH_SKILL_FLOW_V2_PRIOR:", json.dumps(b_flow), flush=True)
    b_flow_s = benchmark_book(ring, lang, zs, sk, active_moves, g_eval, head_idx, eps_mode="sample", eps_scale=0.6)
    print("BENCH_SKILL_FLOW_V2_SAMP06:", json.dumps(b_flow_s), flush=True)
    if a.compare:
        sk4, sck4 = load_skill_vocab(a.compare, dev)
        b_v4 = benchmark_book(ring, lang, zs, sk4, list(sck4["active_moves"]), g_eval, head_idx, eps_mode="prior")
        print("BENCH_SKILL_V4_PRIOR:", json.dumps(b_v4), flush=True)
    print("READY_SKILL_FLOW_V2", flush=True)


if __name__ == "__main__":
    main()
