"""Session 42-43 Layer 3 Replacement: Smooth Continuous-Command Autoregressive Transition Model (SkillAR v1 & v2).

Replaces both unimodal CVAE chunk lookup (skill_v4/v11..v15, which averages wide steps down to 4-8 cm
and jumps discontinuously across random move switches) and real-clip splicing (SharpPunchBook /
RealClipBook, which breaks stab9_jerk <= 39.5 via cross-clip seam mismatch).

v2 upgrades over v1 (which already broke the 13-book stab9_jerk <= 39.5 wall at 35.16-36.83, stand 1.00):
  1. 50% smooth-geodesic launch batch (72% real guard + 28% active pose -> top-3 cosine-matched
     curated onset chunk) with smoothstep loss ramp on ticks 0..4 and ZERO synthetic linear splicing,
     solving why v1's z_guard overrode c on ticks 0..10.
  2. FiLM command gating inside every autoregressive GRU tick so continuous command c steers the
     full rollout cleanly from any starting pose.
  3. Frozen auxiliary Latent2Kin regressor K(pred_prior) -> c_target (trained strictly on train_f,
     clip_id % 10 != 0) directly supervising prior-mean rollouts from z_guard to achieve full
     step/circle/slip/duck/punch amplitudes without shrinking motion.
  4. h10-responsive curated onset pools (duck <= -14 cm by tick 12 & in [-24, -17] cm overall;
     slip >= 13 cm by tick 12; lifted-ankle footwork; fast punch peak <= tick 13) + lighter smooth_w.
"""
import argparse
import json
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mv3
from label_moves import H, MOVES, MOVE_ID, PUNCH_IDS, label_motion_lib
from move_lang import Z
from ring import SIZE, Ring, _heading, _wrap, _yaw
from skill_vocab import DU

DC = 11       # explicit continuous kinematic command dimensions
DS = DU - DC  # 5-D stance/phase residual style latent


def _mlp(i: int, o: int, w: int = 384, depth: int = 3) -> nn.Sequential:
    layers = [nn.Linear(i, w), nn.SiLU()]
    for _ in range(depth - 2):
        layers += [nn.Linear(w, w), nn.SiLU()]
    layers.append(nn.Linear(w, o))
    return nn.Sequential(*layers)


class Latent2Kin(nn.Module):
    """Differentiable auxiliary mapping from 20-tick move_v1 trajectory -> 11-D standardized kinematics."""

    def __init__(self, dz: int = Z, h: int = H, dc: int = DC, w: int = 512):
        super().__init__()
        self.net = _mlp(dz * h, dc, w=w, depth=3)

    def forward(self, fut: torch.Tensor) -> torch.Tensor:
        return self.net(fut.flatten(1))


class SkillAR(nn.Module):
    """Smooth Continuous-Command Autoregressive Latent Transition Model on S^31 (DU=16 drop-in)."""

    def __init__(
        self,
        v: int,
        dz: int = Z,
        du: int = DU,
        h: int = H,
        w: int = 384,
        dm: int = 64,
        dc: int = DC,
        max_step: float = 0.28,
        use_film: bool = False,
    ):
        super().__init__()
        self.v, self.dz, self.du, self.h, self.w, self.dm, self.dc = v, dz, du, h, w, dm, dc
        self.ds = du - dc
        self.gmm = 1
        self.max_step = float(max_step)
        self.use_film = bool(use_film)
        self.proto_blend = 1.0  # runtime blend between move mean (0.0) and curated crisp target (1.0)

        self.emb_m = nn.Linear(v, dm)
        self.emb_t = nn.Embedding(h, 16)
        cond_d = dz + dm + dc

        # Bottlenecked 5-D stance/phase CVAE conditioned on (z_now, m, c_norm)
        self.post_s = _mlp(cond_d + dz * h, 2 * self.ds, w=w, depth=3)
        self.prior_s = _mlp(cond_d, 2 * self.ds, w=w, depth=3)

        # Autoregressive closed-loop transition GRU on S^31
        self.h_init = _mlp(cond_d + self.ds, w, w=w, depth=2)
        self.gru = nn.GRUCell(dz + dz + 16 + dm + dc + self.ds, w)
        if self.use_film:
            self.film = _mlp(dm + dc + self.ds, 2 * w, w=w // 2, depth=2)
        self.step_head = nn.Sequential(nn.Linear(w, w // 2), nn.SiLU(), nn.Linear(w // 2, dz))

        # Dataset standardization & safe kinematic bounds (saved in checkpoint)
        self.register_buffer("c_mean", torch.zeros(dc))
        self.register_buffer("c_std", torch.ones(dc))
        self.register_buffer("c_norm_lo", torch.full((dc,), -3.0))
        self.register_buffer("c_norm_hi", torch.full((dc,), 3.0))
        self.register_buffer("proto_c_norm", torch.zeros(v, dc))
        self.register_buffer("mean_c_norm", torch.zeros(v, dc))
        self.register_buffer("cmd_log_std", torch.full((dc,), math.log(0.32)))

    def _m_emb(self, m: torch.Tensor, drop_mask: torch.Tensor = None) -> torch.Tensor:
        mh = F.one_hot(m.long(), self.v).float() if m.dim() == 1 else m.float()
        if drop_mask is not None:
            mh = mh * (~drop_mask).float()[:, None]
        return F.silu(self.emb_m(mh))

    def _target_c(self, m: torch.Tensor) -> torch.Tensor:
        b = float(self.proto_blend)
        tgt = (1.0 - b) * self.mean_c_norm + b * self.proto_c_norm
        return tgt[m.long()] if m.dim() == 1 else m.float() @ tgt

    def q_style(self, z: torch.Tensor, m: torch.Tensor, c_norm: torch.Tensor, fut: torch.Tensor, drop_m: torch.Tensor = None):
        me = self._m_emb(m, drop_m)
        raw = self.post_s(torch.cat((z, me, c_norm, fut.flatten(1)), -1))
        mu, ls = raw.chunk(2, -1)
        return mu, ls.clamp(math.log(0.08), math.log(1.5))

    def p_style(self, z: torch.Tensor, m: torch.Tensor, c_norm: torch.Tensor, drop_m: torch.Tensor = None):
        me = self._m_emb(m, drop_m)
        raw = self.prior_s(torch.cat((z, me, c_norm), -1))
        mu, ls = raw.chunk(2, -1)
        return mu, ls.clamp(math.log(0.10), math.log(0.60))

    def p(self, z: torch.Tensor, m: torch.Tensor):
        z_u = F.normalize(z, dim=-1)
        c_tgt = self._target_c(m)
        ms, ls_s = self.p_style(z_u, m, c_tgt)
        mp = torch.cat((c_tgt, ms), -1)
        lp = torch.cat((self.cmd_log_std[None, :].expand(len(z), -1), ls_s), -1)
        return mp, lp

    def q(self, z: torch.Tensor, m: torch.Tensor, fut: torch.Tensor):
        z_u = F.normalize(z, dim=-1)
        c_tgt = self._target_c(m)
        ms, ls_s = self.q_style(z_u, m, c_tgt, fut)
        mu = torch.cat((c_tgt, ms), -1)
        ls = torch.cat((self.cmd_log_std[None, :].expand(len(z), -1), ls_s), -1)
        return mu, ls

    def rollout(self, z_now: torch.Tensor, m: torch.Tensor, c_norm: torch.Tensor, u_style: torch.Tensor, drop_m: torch.Tensor = None) -> torch.Tensor:
        z_cur = F.normalize(z_now.float(), dim=-1)
        c_safe = c_norm.float().clamp(self.c_norm_lo, self.c_norm_hi)
        u_s = u_style.float().clamp(-3.0, 3.0)
        me = self._m_emb(m, drop_m)
        dt = me.dtype
        ctx = torch.cat((me, c_safe.to(dt), u_s.to(dt)), -1)
        h = self.h_init(torch.cat((z_cur.to(dt), ctx), -1))
        dt = h.dtype
        ctx = ctx.to(dt)
        if self.use_film:
            f_raw = self.film(ctx)
            f_gam, f_bet = f_raw.chunk(2, -1)
            f_scale = 1.0 + 0.5 * torch.tanh(f_gam)
        else:
            f_scale = f_bet = None
        dz_prev = torch.zeros(len(z_cur), self.dz, device=z_cur.device, dtype=dt)
        t_embs = self.emb_t.weight.to(dt)  # [H, 16]
        B = len(z_cur)
        ms = self.max_step
        seq = []
        for t in range(self.h):
            te = t_embs[t][None, :].expand(B, -1)
            h = self.gru(torch.cat((z_cur.to(dt), dz_prev, te, ctx), -1), h)
            h_out = (h * f_scale + f_bet) if self.use_film else h
            dz_raw = self.step_head(h_out).float()
            # Smoothly bound per-tick latent velocity to real human p98 step norm (differentiable C1 cap)
            dn = dz_raw.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            scale = (ms * torch.tanh(dn / ms)) / dn
            dz = dz_raw * scale
            z_next = F.normalize(z_cur + dz, dim=-1)
            dz_prev = (z_next - z_cur).to(dt)
            z_cur = z_next
            seq.append(z_cur)
        return torch.stack(seq, 1)

    def chunk(self, z: torch.Tensor, m: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        return self.rollout(z, m, u[:, :self.dc], u[:, self.dc:])


def load_skill_ar(ck: dict, dev: str):
    sk = SkillAR(
        len(ck["active_moves"]),
        dz=ck.get("Z", Z),
        du=ck.get("DU", DU),
        h=ck.get("H", H),
        w=ck.get("W", 384),
        dm=ck.get("DM", 64),
        dc=ck.get("DC", DC),
        max_step=ck.get("max_step", 0.28),
        use_film=bool(ck.get("use_film", False)),
    ).to(dev)
    sk.load_state_dict(ck["net"])
    sk.proto_blend = float(ck.get("proto_blend", 1.0))
    sk.eval()
    return sk, ck


@torch.no_grad()
def extract_kinematics(m, limbs, frames: torch.Tensor, dev: str):
    """Extract 11-D continuous kinematic target vector + h10 responsiveness & quality flags."""
    ar_p = torch.arange(H + 1, device=dev)
    c_chunks, lean_chunks, nw_chunks = [], [], []
    hdy12_chunks, hdz12_chunks, tp_chunks, ret_chunks = [], [], [], []
    for f_b in frames.split(16384):
        win = f_b[:, None] + ar_p[None, :]
        rp = m.root_p[win]
        rR = m.root_R[win]
        lp = m.body_p[win][:, :, limbs]
        Ht = _yaw(_heading(rR[:, 0])).transpose(-1, -2)

        pr = mv3(Ht[:, None], rp - rp[:, :1])
        dx = pr[:, -1, 0].clamp(-0.45, 0.45)
        dy = pr[:, -1, 1].clamp(-0.45, 0.45)
        dyaw = _wrap(_heading(rR[:, -1]) - _heading(rR[:, 0])).clamp(-0.90, 0.90)

        hw = rp + 0.6 * SIZE * rR[:, :, :, 2]
        hr = mv3(Ht[:, None], hw - hw[:, :1])
        hdy_pos = hr[:, :, 1].amax(1)
        hdy_neg = hr[:, :, 1].amin(1)
        hdy = torch.where(hdy_pos.abs() >= hdy_neg.abs(), hdy_pos, hdy_neg).clamp(-0.35, 0.35)
        hdy12_p = hr[:, :13, 1].amax(1)
        hdy12_n = hr[:, :13, 1].amin(1)
        hdy12 = torch.where(hdy12_p.abs() >= hdy12_n.abs(), hdy12_p, hdy12_n).clamp(-0.35, 0.35)
        hdz = hr[:, :, 2].amin(1).clamp(-0.26, 0.0)
        hdz12 = hr[:, :13, 2].amin(1).clamp(-0.26, 0.0)

        hp = mv3(Ht[:, None, None], lp[:, :, :2] - rp[:, :, None])
        hv = (hp[:, 1:] - hp[:, :-1]) * 50.0
        l_ext = (hp[:, :, 0, 0].amax(1) - hp[:, 0, 0, 0]).clamp(0.0, 0.55)
        r_ext = (hp[:, :, 1, 0].amax(1) - hp[:, 0, 1, 0]).clamp(0.0, 0.55)
        l_spd = (hv[:, :, 0].norm(dim=-1).amax(1) / 5.0).clamp(0.0, 1.40)
        r_spd = (hv[:, :, 1].norm(dim=-1).amax(1) / 5.0).clamp(0.0, 1.40)

        b_i = torch.arange(len(f_b), device=dev)
        tp_l = hp[:, :, 0, 0].argmax(1)
        tp_r = hp[:, :, 1, 0].argmax(1)
        z_l = hp[b_i, tp_l, 0, 2]
        z_r = hp[b_i, tp_r, 1, 2]
        ret_l = (hp[:, :, 0, 0].amax(1) - hp[:, -1, 0, 0]) >= 0.30 * l_ext.clamp(min=0.10)
        ret_r = (hp[:, :, 1, 0].amax(1) - hp[:, -1, 1, 0]) >= 0.30 * r_ext.clamp(min=0.10)
        use_l = l_ext >= r_ext
        active_ext = torch.where(use_l, l_ext, r_ext)
        active_z = torch.where(use_l, z_l, z_r)
        active_tp = torch.where(use_l, tp_l, tp_r)
        active_ret = torch.where(use_l, ret_l, ret_r)
        strike_z = torch.where(active_ext > 0.14, (active_z - 0.45).clamp(-0.30, 0.30), torch.zeros_like(active_z))

        max_az = lp[:, :, 2:, 2].amax((1, 2)).clamp(0.0, 0.25)

        lean_max = torch.rad2deg(torch.acos(rR[:, :, 2, 2].clamp(-1, 1))).amax(1)
        hz = rp[:, :, 2] + 0.635
        wr_h = lp[:, :, :2, 2] - hz[:, :, None]
        no_wave = (wr_h.amax((1, 2)) <= -0.06)

        c_b = torch.stack((dx, dy, dyaw, hdy, hdz, l_ext, l_spd, r_ext, r_spd, strike_z, max_az), -1)
        c_chunks.append(c_b)
        lean_chunks.append(lean_max)
        nw_chunks.append(no_wave)
        hdy12_chunks.append(hdy12)
        hdz12_chunks.append(hdz12)
        tp_chunks.append(active_tp)
        ret_chunks.append(active_ret)
    return (
        torch.cat(c_chunks, 0),
        torch.cat(lean_chunks, 0),
        torch.cat(nw_chunks, 0),
        torch.cat(hdy12_chunks, 0),
        torch.cat(hdz12_chunks, 0),
        torch.cat(tp_chunks, 0),
        torch.cat(ret_chunks, 0),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="logs/h2_v2d_ar18/ckpt_002500.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--ref_skill", default="logs/skill_v4.pt", help="reference skill_v4 for active_moves ordering")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--kin_steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.4e-3)
    ap.add_argument("--w", type=int, default=384)
    ap.add_argument("--beta", type=float, default=0.015)
    ap.add_argument("--acc_w", type=float, default=1.5, help="2nd-order latent acceleration matching weight")
    ap.add_argument("--smooth_w", type=float, default=0.08, help="absolute C1 latent acceleration smoothness weight")
    ap.add_argument("--prior_w", type=float, default=0.35, help="prior-mean rollout consistency weight")
    ap.add_argument("--kin_w", type=float, default=0.25, help="frozen Latent2Kin kinematic obedience weight on prior rollouts")
    ap.add_argument("--launch_frac", type=float, default=0.50, help="fraction of batch using smooth-geodesic guard/active -> curated-onset transitions")
    ap.add_argument("--perturb_p", type=float, default=0.25, help="prob of on-sphere z_now perturbation on natural batch")
    ap.add_argument("--m_drop", type=float, default=0.25, help="prob of dropping discrete m so GRU obeys continuous c")
    ap.add_argument("--use_film", action="store_true", help="enable FiLM continuous-command gating inside GRU rollout")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="logs/skill_ar_v2.pt")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = "cuda:0"
    ring = Ring(16, a.ckpt, a.motion_dir, dev)
    lang, lk = move_lang.load(a.lang, dev)
    m = ring.motion
    ref_ck = torch.load(a.ref_skill, map_location=dev)
    active_moves = list(ref_ck["active_moves"])
    V = len(active_moves)
    guard_id = active_moves.index("bounce_guard")

    t0 = time.time()
    with torch.no_grad():
        allf = torch.arange(m.root_p.shape[0], device=dev)
        zs = F.normalize(torch.cat([lang.write(move_lang.commands(m, x, lk["G"])) for x in allf.split(8192)]), dim=-1)
        raw_labels = label_motion_lib(m, ring.limbs, h=H, extended=False)
        left = m.clip_end[m.clip_id] - allf
        cstart = m.clip_start[m.clip_id]
        held = m.clip_id % 10 == 0  # strictly held out, NEVER trained on!
        raw_to_act = torch.full((len(MOVES),), -1, dtype=torch.long, device=dev)
        for ai, nm in enumerate(active_moves):
            raw_to_act[MOVE_ID[nm]] = ai
        act_labels = torch.where(raw_labels >= 0, raw_to_act[raw_labels.clamp(min=0)], torch.full_like(raw_labels, -1))
        valid_tr = (left > H + 1) & (~held) & (act_labels >= 0) & (m.root_p[:, 2] > 0.58 * SIZE)
        valid_he = (left > H + 1) & held & (act_labels >= 0) & (m.root_p[:, 2] > 0.58 * SIZE)
        train_f = allf[valid_tr]
        held_f = allf[valid_he]
        prev5 = torch.maximum(allf - 5, cstart)
        is_onset_all = (act_labels >= 0) & (act_labels != act_labels[prev5])

        c_raw, lean_max, no_wave, hdy12, hdz12, tp_act, ret_act = extract_kinematics(m, ring.limbs, train_f, dev)
        c_mean = c_raw.mean(0)
        c_std = c_raw.std(0).clamp(min=0.02)
        c_norm = (c_raw - c_mean) / c_std

        c_he_raw = extract_kinematics(m, ring.limbs, held_f, dev)[0]
        c_he_norm = (c_he_raw - c_mean) / c_std

        # Safe dataset kinematic bounds ([p01, p99], with head_dz strictly >= -0.24 m!)
        c_lo_raw = torch.quantile(c_raw, 0.01, dim=0)
        c_hi_raw = torch.quantile(c_raw, 0.99, dim=0)
        c_lo_raw[4] = max(float(c_lo_raw[4].item()), -0.24)
        c_hi_raw[4] = 0.0
        c_norm_lo = (c_lo_raw - c_mean) / c_std
        c_norm_hi = (c_hi_raw - c_mean) / c_std

        tr_next_ok = train_f[train_f + 1 < m.clip_end[m.clip_id[train_f]]]
        real_dz = (zs[tr_next_ok + 1] - zs[tr_next_ok]).norm(dim=-1)
        dz_p50 = float(torch.quantile(real_dz, 0.50).item())
        dz_p95 = float(torch.quantile(real_dz, 0.95).item())
        dz_p98 = float(torch.quantile(real_dz, 0.98).item())
        max_step = min(0.30, max(0.22, dz_p98))

        # Per-move index pools & h10-responsive curated onset pools (strictly train_f!)
        train_m = act_labels[train_f]
        train_onset = is_onset_all[train_f]
        by_move, onset_by_move, curated_by_move = [], [], []
        mean_c_norm = torch.zeros(V, DC, device=dev)
        proto_c_norm = torch.zeros(V, DC, device=dev)
        proto_counts = {}
        for k, nm in enumerate(active_moves):
            idx_k = (train_m == k).nonzero(as_tuple=False).squeeze(-1)
            by_move.append(idx_k)
            op_k = ((train_m == k) & train_onset).nonzero(as_tuple=False).squeeze(-1)
            onset_by_move.append(op_k if len(op_k) >= 64 else idx_k)
            mean_c_norm[k] = c_norm[idx_k].median(0).values

            ck_raw = c_raw[idx_k]
            lk_k = lean_max[idx_k]
            nw_k = no_wave[idx_k]
            hdy12_k = hdy12[idx_k]
            hdz12_k = hdz12[idx_k]
            tp_k = tp_act[idx_k]
            ret_k = ret_act[idx_k]

            cand = lk_k <= 18.0
            if nm == "step_in":
                cand = (ck_raw[:, 0] >= 0.22) & (ck_raw[:, 10] >= 0.085 * SIZE) & (lk_k <= 15.0)
            elif nm == "step_back":
                cand = (ck_raw[:, 0] <= -0.22) & (ck_raw[:, 10] >= 0.085 * SIZE) & (lk_k <= 15.0)
            elif nm == "circle_left":
                cand = (ck_raw[:, 1] >= 0.22) & (ck_raw[:, 10] >= 0.085 * SIZE) & (lk_k <= 15.0)
            elif nm == "circle_right":
                cand = (ck_raw[:, 1] <= -0.22) & (ck_raw[:, 10] >= 0.085 * SIZE) & (lk_k <= 15.0)
            elif nm == "slip_left":
                cand = (hdy12_k >= 0.13) & (ck_raw[:, 3] >= 0.17) & (lk_k <= 18.0)
            elif nm == "slip_right":
                cand = (hdy12_k <= -0.13) & (ck_raw[:, 3] <= -0.17) & (lk_k <= 18.0)
            elif nm == "duck_weave":
                cand = (hdz12_k <= -0.14) & (ck_raw[:, 4] <= -0.17) & (ck_raw[:, 4] >= -0.24) & (lk_k <= 19.0)
            elif nm == "bounce_guard":
                cand = nw_k & (lk_k <= 13.0)
            elif MOVE_ID[nm] in PUNCH_IDS:
                is_l = nm.startswith(("jab", "lead"))
                ext_c = ck_raw[:, 5] if is_l else ck_raw[:, 7]
                spd_c = ck_raw[:, 6] if is_l else ck_raw[:, 8]
                s_thr = torch.quantile(spd_c, 0.45) if len(spd_c) > 32 else 0.0
                e_thr = torch.quantile(ext_c, 0.45) if len(ext_c) > 32 else 0.0
                cand = nw_k & (spd_c >= s_thr) & (ext_c >= e_thr) & (tp_k <= 13) & ret_k & (lk_k <= 18.0)
                if nm.endswith("_body"):
                    cand = cand & (ck_raw[:, 9] <= -0.07)
                if int(cand.sum()) < 64:
                    cand = nw_k & (spd_c >= s_thr) & (ext_c >= e_thr) & (lk_k <= 18.0)
            if int(cand.sum()) < 48:
                if nm in ("step_in", "step_back", "circle_left", "circle_right"):
                    col = 0 if nm.startswith("step") else 1
                    sgn = 1.0 if nm in ("step_in", "circle_left") else -1.0
                    cand = (sgn * ck_raw[:, col] >= 0.18) & (lk_k <= 16.0)
                elif nm == "duck_weave":
                    cand = (ck_raw[:, 4] <= -0.16) & (ck_raw[:, 4] >= -0.24) & (lk_k <= 20.0)
                elif nm in ("slip_left", "slip_right"):
                    sgn = 1.0 if nm == "slip_left" else -1.0
                    cand = (sgn * ck_raw[:, 3] >= 0.16) & (lk_k <= 18.0)
                elif MOVE_ID[nm] in PUNCH_IDS:
                    cand = lk_k <= 18.0

            cur_pool = idx_k[cand] if int(cand.sum()) >= 24 else idx_k
            if len(cur_pool) > 4096:
                cur_pool = cur_pool[torch.randperm(len(cur_pool), device=dev)[:4096]]
            curated_by_move.append(cur_pool)
            proto_c_norm[k] = c_norm[cur_pool].median(0).values
            proto_counts[nm] = int(len(cur_pool))

        # Clamp duck_weave prototype head_dz strictly inside [-0.22, -0.19] m
        if "duck_weave" in active_moves:
            dk = active_moves.index("duck_weave")
            p_raw = proto_c_norm[dk] * c_std + c_mean
            p_raw[4] = p_raw[4].clamp(-0.22, -0.19)
            proto_c_norm[dk] = (p_raw - c_mean) / c_std

        # Precompute fast top-3 stance-matched NN launch tables (72% guard + 28% any active upright pose -> curated_by_move[k])
        g_pool = curated_by_move[guard_id]
        if len(g_pool) > 4096:
            g_pool = g_pool[torch.randperm(len(g_pool), device=dev)[:4096]]
        a_pool = torch.randperm(len(train_f), device=dev)[:4096]
        launch_start_idx = torch.cat((g_pool, a_pool), 0)
        launch_start_zs = zs[train_f[launch_start_idx]]
        n_guard_st = int(len(g_pool))
        n_total_st = int(len(launch_start_idx))
        launch_nn_top3 = []
        for k in range(V):
            cz_k = zs[train_f[curated_by_move[k]]]
            sim_k = launch_start_zs @ cz_k.T
            launch_nn_top3.append(sim_k.topk(min(3, len(cz_k)), dim=-1).indices)

    # Stage A: Fast frozen Latent2Kin regressor on real training chunks (~25 s)
    ar_h = torch.arange(1, H + 1, device=dev)
    kin_net = Latent2Kin(dz=Z, h=H, dc=DC, w=512).to(dev)
    kopt = torch.optim.AdamW(kin_net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    ksched = torch.optim.lr_scheduler.CosineAnnealingLR(kopt, T_max=a.kin_steps)
    for kstep in range(1, a.kin_steps + 1):
        ik = torch.randint(len(train_f), (4096,), device=dev)
        fk = train_f[ik]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pk = kin_net(zs[fk[:, None] + ar_h])
            kloss = (pk - c_norm[ik]).square().mean()
        kopt.zero_grad()
        kloss.backward()
        kopt.step()
        ksched.step()
    kin_net.eval().requires_grad_(False)
    with torch.no_grad():
        ih = torch.randperm(len(held_f), device=dev)[:min(16384, len(held_f))]
        fh = held_f[ih]
        ph = kin_net(zs[fh[:, None] + ar_h])
        mse_h = (ph - c_he_norm[ih]).square().mean(0)
        var_h = c_he_norm[ih].var(0).clamp(min=1e-4)
        r2_h = (1.0 - mse_h / var_h).mean().item()

    print(json.dumps({
        "train_frames": int(len(train_f)), "use_film": bool(a.use_film),
        "dz_p50": round(dz_p50, 4), "dz_p95": round(dz_p95, 4), "dz_p98": round(dz_p98, 4),
        "max_step": round(max_step, 4), "kin_held_r2": round(r2_h, 4),
        "proto_counts": proto_counts,
        "proto_preview": {
            nm: [round(float((proto_c_norm[k] * c_std + c_mean)[j].item()), 3) for j in (0, 1, 3, 4, 5, 7, 10)]
            for k, nm in enumerate(active_moves)
        },
        "prep_s": round(time.time() - t0, 1),
    }), flush=True)

    # Stage B: Train SkillAR v2 (closed-loop 20-tick GRU + FiLM + smooth-geodesic launch + Latent2Kin)
    sk = SkillAR(V, dz=Z, du=DU, h=H, w=a.w, dm=64, dc=DC, max_step=max_step, use_film=a.use_film).to(dev)
    sk.c_mean.copy_(c_mean)
    sk.c_std.copy_(c_std)
    sk.c_norm_lo.copy_(c_norm_lo)
    sk.c_norm_hi.copy_(c_norm_hi)
    sk.proto_c_norm.copy_(proto_c_norm)
    sk.mean_c_norm.copy_(mean_c_norm)

    opt = torch.optim.AdamW(sk.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=a.lr * 0.05)
    # Smoothstep loss ramp on launch / perturbed starts: ticks 0..4 curve smoothly C1-continuously onto real fut!
    w_launch = torch.tensor([0.05, 0.15, 0.35, 0.65, 0.90] + [1.0] * (H - 5), device=dev)[None, :]
    w_pert = torch.tensor([0.12, 0.30, 0.58, 0.82] + [1.0] * (H - 4), device=dev)[None, :]
    w_clean = torch.ones((1, H), device=dev)

    t_tr = time.time()
    B_lnc = int(a.batch * a.launch_frac)
    B_nat = a.batch - B_lnc
    b_on = int(B_nat * 0.50)
    b_mv = int(B_nat * 0.25)
    b_un = B_nat - b_on - b_mv
    n_from_g = int(B_lnc * 0.72)

    for step in range(1, a.steps + 1):
        # 1) Natural continuous trajectories (100% same-clip)
        mc1 = torch.randint(0, V, (b_on,), device=dev)
        mc2 = torch.randint(0, V, (b_mv,), device=dev)
        idx_l = []
        for mc_s, src in ((mc1, curated_by_move), (mc2, by_move)):
            out_i = torch.empty_like(mc_s)
            for k in range(V):
                sel = mc_s == k
                if sel.any():
                    pool = src[k]
                    out_i[sel] = pool[torch.randint(len(pool), (int(sel.sum().item()),), device=dev)]
            idx_l.append(out_i)
        idx_l.append(torch.randint(len(train_f), (b_un,), device=dev))
        idx_nat = torch.cat(idx_l, 0)
        f_nat = train_f[idx_nat]
        m_nat = train_m[idx_nat]
        c_nat = c_norm[idx_nat]
        z0_nat = zs[f_nat]
        fut_nat = zs[f_nat[:, None] + ar_h]
        pert = torch.rand(B_nat, device=dev) < a.perturb_p
        sigma = (0.06 + 0.20 * torch.rand(B_nat, 1, device=dev)) * pert.float()[:, None]
        z_in_nat = F.normalize(z0_nat + sigma * torch.randn_like(z0_nat), dim=-1)
        w_t_nat = torch.where(pert[:, None], w_pert, w_clean)

        # 2) Smooth-geodesic launch trajectories (guard/active z_start -> top-3 stance-matched curated onset, ZERO linear splicing!)
        s_idx = torch.cat((
            torch.randint(n_guard_st, (n_from_g,), device=dev),
            torch.randint(n_guard_st, n_total_st, (B_lnc - n_from_g,), device=dev),
        ), 0)
        z_in_lnc = launch_start_zs[s_idx]
        m_lnc = torch.randint(0, V, (B_lnc,), device=dev)
        idx_lnc = torch.empty(B_lnc, dtype=torch.long, device=dev)
        for k in range(V):
            sel = m_lnc == k
            if sel.any():
                t3 = launch_nn_top3[k][s_idx[sel]]
                pk = torch.randint(t3.shape[1], (t3.shape[0], 1), device=dev)
                idx_lnc[sel] = curated_by_move[k][t3.gather(1, pk).squeeze(1)]
        f_lnc = train_f[idx_lnc]
        c_lnc = c_norm[idx_lnc]
        z0_lnc = zs[f_lnc]
        fut_lnc = zs[f_lnc[:, None] + ar_h]
        w_t_lnc = w_launch.expand(B_lnc, -1)

        # Combine natural + launch batches cleanly
        z_in = torch.cat((z_in_nat, z_in_lnc), 0)
        z0_true = torch.cat((z0_nat, z0_lnc), 0)
        m_b = torch.cat((m_nat, m_lnc), 0)
        c_b = torch.cat((c_nat, c_lnc), 0)
        fut_true = torch.cat((fut_nat, fut_lnc), 0)
        w_t = torch.cat((w_t_nat, w_t_lnc), 0)
        drop_m = torch.rand(a.batch, device=dev) < a.m_drop

        with torch.autocast("cuda", dtype=torch.bfloat16):
            mu_q, ls_q = sk.q_style(z_in, m_b, c_b, fut_true, drop_m=drop_m)
            mu_p, ls_p = sk.p_style(z_in, m_b, c_b, drop_m=drop_m)
            u_s = mu_q + ls_q.exp() * torch.randn_like(mu_q)
            pred = sk.rollout(z_in, m_b, c_b, u_s, drop_m=drop_m)

            pos_err = (pred - fut_true).square().sum(-1)
            loss_rec = (pos_err * w_t).mean()

            seq_p = torch.cat((z_in[:, None, :], pred), 1)
            seq_t = torch.cat((z0_true[:, None, :], fut_true), 1)
            v_p = seq_p[:, 1:] - seq_p[:, :-1]
            v_t = seq_t[:, 1:] - seq_t[:, :-1]
            loss_vel = ((v_p - v_t).square().sum(-1) * w_t).mean()

            v_p0 = torch.cat((torch.zeros_like(v_p[:, :1]), v_p), 1)
            v_t0 = torch.cat((torch.zeros_like(v_t[:, :1]), v_t), 1)
            a_p = v_p0[:, 1:] - v_p0[:, :-1]
            a_t = v_t0[:, 1:] - v_t0[:, :-1]
            loss_acc = ((a_p - a_t).square().sum(-1) * w_t).mean()
            loss_sm = a_p.square().sum(-1).mean()

            kl = 0.5 * (2.0 * (ls_p - ls_q) + ((ls_q.exp().square() + (mu_q - mu_p).square()) / ls_p.exp().square().clamp(min=1e-4)) - 1.0).sum(-1).mean()

            # Prior-mean consistency + Latent2Kin kinematic obedience on BOTH natural & launch-from-guard slices!
            sl_n = slice(0, B_nat // 4)
            sl_l = slice(B_nat, B_nat + B_lnc // 4)
            zi_p = torch.cat((z_in[sl_n], z_in[sl_l]), 0)
            mb_p = torch.cat((m_b[sl_n], m_b[sl_l]), 0)
            cb_p = torch.cat((c_b[sl_n], c_b[sl_l]), 0)
            mu_pp = torch.cat((mu_p[sl_n], mu_p[sl_l]), 0).detach()
            dm_p = torch.cat((drop_m[sl_n], drop_m[sl_l]), 0)
            ft_p = torch.cat((fut_true[sl_n], fut_true[sl_l]), 0)
            wt_p = torch.cat((w_t[sl_n], w_t[sl_l]), 0)

            pred_p = sk.rollout(zi_p, mb_p, cb_p, mu_pp, drop_m=dm_p)
            loss_pr = ((pred_p - ft_p).square().sum(-1) * wt_p).mean()
            loss_kin = (kin_net(pred_p) - cb_p).square().mean()

            beta_eff = a.beta * min(1.0, step / 1500.0)
            loss = (
                loss_rec
                + 1.5 * loss_vel
                + a.acc_w * loss_acc
                + a.smooth_w * loss_sm
                + beta_eff * kl
                + a.prior_w * loss_pr
                + a.kin_w * loss_kin
            )

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(sk.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 2000 == 0 or step == a.steps:
            with torch.no_grad():
                cos_q = (pred.float() * fut_true).sum(-1).mean().item()
                cos_p_lnc = (pred_p[B_nat // 4:, 4:].float() * ft_p[B_nat // 4:, 4:]).sum(-1).mean().item()
                step_n = v_p.float().norm(dim=-1).mean().item()
            print(json.dumps({
                "step": step, "min": round((time.time() - t_tr) / 60.0, 2),
                "loss": round(loss.item(), 4), "rec": round(loss_rec.item(), 4),
                "acc": round(loss_acc.item(), 4), "sm": round(loss_sm.item(), 4),
                "kl": round(kl.item(), 3), "pr": round(loss_pr.item(), 4), "kin": round(loss_kin.item(), 4),
                "cos_q": round(cos_q, 4), "cos_p_lnc": round(cos_p_lnc, 4), "mean_dz": round(step_n, 4),
            }), flush=True)

    torch.save({
        "kind": "ar",
        "use_film": bool(a.use_film),
        "net": sk.state_dict(),
        "active_moves": active_moves,
        "Z": Z, "DU": DU, "H": H, "W": a.w, "DM": 64, "DC": DC,
        "max_step": max_step, "proto_blend": 1.0,
        "steps": a.steps, "seed": a.seed,
    }, a.out)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
