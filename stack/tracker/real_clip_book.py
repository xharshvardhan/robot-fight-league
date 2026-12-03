"""Session 41 Non-Averaging Real-Clip Latent Retrieval Book (real_clip_book.py).

Fixes Layer 3 CVAE mode averaging (skill_v4 / skill_v11..v15) where unimodal CVAE collapses
22-25 cm stepping clips down to 4-10 cm flat-footed shuffles and blurs punches.
Research-only: indexes in-memory move_v1 latents from data/box_h2 (training split clip_id % 10 != 0,
held-out 100% unseen) on the cloud VM; never exports or copies clip data.

Key fixes vs Session 33 SharpPunchBook (which fell & spiked jerk):
  1. ZERO peak_align (shift=0): retrieved chunks start at their exact matched onset frame so
     fut[:, 0] is 20 ms after onset_z (no mid-punch acceleration teleport).
  2. Smoothstep S-curve seam blending over 4-5 ticks + per-tick latent delta cap (max_dz) so
     random move transitions stay smooth (targeted to pass locked Stage 0 stab9_jerk <= 39.5).
  3. Targets low-jerk footwork (step_in/step_back/circle_left/circle_right) and S37-safe dodges
     (duck_weave strictly capped at -15..-24 cm head drop, lean <= 20 deg; slips >= 16 cm),
     with optional wave-free unshifted punches (all_active) tested separately at Stage 0.
"""
import math
import torch
import torch.nn.functional as F

from blinkmimic.rotations import mv3
from label_moves import H, MOVE_ID_22, PUNCH_IDS, label_motion_lib
from ring import SIZE, _heading, _yaw

FOOTWORK_NAMES = ("step_in", "step_back", "circle_left", "circle_right")
DODGE_NAMES = ("slip_left", "slip_right", "duck_weave")


def parse_rcb_spec(spec: str):
    """Parse real_clip spec like 'fw_b5_dz22', 'fwd_b5_dz22', 'all_b5_dz24', or k=v string."""
    if not spec or spec in ("none", "off", "0"):
        return None
    presets = {
        "fw_b4": dict(mode="footwork", blend_ticks=4, max_dz=0.24),
        "fw_b5": dict(mode="footwork", blend_ticks=5, max_dz=0.22),
        "fw_b6": dict(mode="footwork", blend_ticks=6, max_dz=0.20),
        "fwd_b4": dict(mode="footwork_dodge", blend_ticks=4, max_dz=0.24),
        "fwd_b5": dict(mode="footwork_dodge", blend_ticks=5, max_dz=0.22),
        "fwd_b6": dict(mode="footwork_dodge", blend_ticks=6, max_dz=0.20),
        "all_b5": dict(mode="all_active", blend_ticks=5, max_dz=0.24),
        "all_b6": dict(mode="all_active", blend_ticks=6, max_dz=0.22),
    }
    if spec in presets:
        return presets[spec]
    cfg = dict(mode="footwork", blend_ticks=5, max_dz=0.22)
    for tok in spec.split(","):
        if "=" in tok:
            k, v = tok.split("=", 1)
            k = k.strip()
            if k == "mode":
                cfg[k] = v.strip()
            elif k in ("blend_ticks", "max_per_move", "topk"):
                cfg[k] = int(v)
            elif k in ("max_dz", "u_blend"):
                cfg[k] = float(v)
    return cfg


class RealClipBook:
    """Fast GPU stance-matched smooth-seam real move_v1 chunk retriever."""

    def __init__(
        self,
        ring,
        lk: dict,
        active_moves,
        mode: str = "footwork",
        blend_ticks: int = 5,
        max_dz: float = 0.22,
        topk: int = 1,
        max_per_move: int = 3072,
        train_only: bool = True,
    ):
        self.dev = ring.dev
        self.active_moves = list(active_moves)
        self.mode = mode
        self.blend_ticks = int(blend_ticks)
        self.max_dz = float(max_dz)
        self.topk = int(topk)
        m = ring.motion
        dev = self.dev

        zs = F.normalize(lk["clip_z"].to(dev), dim=-1)
        allf = torch.arange(m.root_p.shape[0], device=dev)
        use_ext = len(self.active_moves) > 16
        raw_labels = label_motion_lib(m, ring.limbs, h=H, extended=use_ext)
        left = m.clip_end[m.clip_id] - allf
        cstart = m.clip_start[m.clip_id]
        prev5 = torch.maximum(allf - 5, cstart)
        held = (m.clip_id % 10 == 0) if train_only else torch.zeros_like(allf, dtype=torch.bool)
        valid = (left > H + 2) & (~held) & (raw_labels >= 0) & (m.root_p[:, 2] > 0.62 * SIZE)
        is_onset = (raw_labels >= 0) & (raw_labels != raw_labels[prev5])

        ar_h = torch.arange(1, H + 1, device=dev)
        ar_p = torch.arange(H + 1, device=dev)

        enabled = set(FOOTWORK_NAMES)
        if mode in ("footwork_dodge", "all_active"):
            enabled |= set(DODGE_NAMES)
        if mode == "all_active":
            enabled |= {nm for nm in self.active_moves if MOVE_ID_22.get(nm, -1) in PUNCH_IDS}

        self.is_replaced = torch.zeros(len(self.active_moves), dtype=torch.bool, device=dev)
        self.onset_z = {}
        self.onset_fut = {}
        self.counts = {}

        for k, nm in enumerate(self.active_moves):
            if nm not in enabled:
                continue
            rid = MOVE_ID_22.get(nm, -1)
            if rid < 0:
                continue
            op = allf[valid & (raw_labels == rid) & is_onset]
            pool = op if len(op) >= 64 else allf[valid & (raw_labels == rid)]
            if len(pool) == 0:
                continue

            win = pool[:, None] + ar_p[None, :]
            rp, rR = m.root_p[win], m.root_R[win]
            lp = m.body_p[win][:, :, ring.limbs]
            Ht = _yaw(_heading(rR[:, 0])).transpose(-1, -2)
            pr = mv3(Ht[:, None], rp - rp[:, :1])
            hp = mv3(Ht[:, None, None], lp[:, :, :2] - rp[:, :, None])
            lean_max = torch.rad2deg(torch.acos(rR[:, :, 2, 2].clamp(-1, 1))).amax(1)
            # Latent trajectory smoothness score (drop erratic/jerky raw clips)
            z_seq = zs[win]  # [M, H+1, 32]
            dz_max = (z_seq[:, 1:] - z_seq[:, :-1]).norm(dim=-1).amax(1)

            if nm in FOOTWORK_NAMES:
                az = lp[:, :, 2:, 2].amax((1, 2))
                lifted = az > 0.075 * SIZE
                upright = (lean_max <= 15.0) & (rp[:, :, 2].amin(1) > 0.64 * SIZE)
                if nm == "step_in":
                    amp = pr[:, -1, 0] >= 0.21
                elif nm == "step_back":
                    amp = pr[:, -1, 0] <= -0.21
                elif nm == "circle_left":
                    amp = pr[:, -1, 1] >= 0.21
                else:
                    amp = pr[:, -1, 1] <= -0.21
                cand = amp & lifted & upright
                if int(cand.sum()) < 150:
                    cand = amp & upright
                if int(cand.sum()) >= 64:
                    pool, dz_max = pool[cand], dz_max[cand]
            elif nm in DODGE_NAMES:
                hw = rp + 0.6 * SIZE * rR[:, :, :, 2]
                hr = mv3(Ht[:, None], hw - hw[:, :1])
                if nm == "slip_left":
                    amp = (hr[:, :, 1].amax(1) >= 0.16) & (lean_max <= 18.0)
                elif nm == "slip_right":
                    amp = (hr[:, :, 1].amin(1) <= -0.16) & (lean_max <= 18.0)
                else:
                    # Strictly enforce Session 37 safe tracker duck ceiling (<= 24 cm drop, lean <= 20 deg)!
                    hdz = hr[:, :, 2].amin(1)
                    amp = (hdz <= -0.15) & (hdz >= -0.24) & (lean_max <= 20.0) & (rp[:, :, 2].amin(1) > 0.58 * SIZE)
                if int(amp.sum()) >= 64:
                    pool, dz_max = pool[amp], dz_max[amp]
            elif rid in PUNCH_IDS:
                hi = 0 if nm.startswith(("jab", "lead")) else 1
                gi = 1 - hi
                hv = (hp[:, 1:] - hp[:, :-1]) * 50.0
                spd = hv[:, :, hi].norm(dim=-1).amax(1)
                ext = hp[:, :, hi, 0].amax(1) - hp[:, 0, hi, 0]
                tp = hp[:, :, hi, 0].argmax(1)
                b_i = torch.arange(len(pool), device=dev)
                z_pk = hp[b_i, tp, hi, 2]
                ret = (hp[:, :, hi, 0].amax(1) - hp[:, -1, hi, 0]) >= 0.30 * ext.clamp(min=0.10)
                hz = rp[:, :, 2] + 0.635
                wr_h = lp[:, :, :2, 2] - hz[:, :, None]
                nw = (wr_h[:, :, hi].amax(1) <= -0.09) & (wr_h[:, :, gi].amax(1) <= -0.10)
                if nm.endswith("_body"):
                    nw = nw & (z_pk <= 0.36)
                sthr = torch.quantile(spd, 0.35) if len(spd) > 32 else 0.0
                cand = nw & (spd >= sthr) & ret & (tp <= 14) & (lean_max <= 18.0)
                if int(cand.sum()) < 80:
                    cand = nw & (spd >= sthr) & (lean_max <= 18.0)
                if int(cand.sum()) >= 32:
                    pool, dz_max = pool[cand], dz_max[cand]

            # Keep smoothest 85% of curated clips to prevent jerky transitions
            if len(pool) >= 80:
                dz_thr = torch.quantile(dz_max, 0.85)
                sm_ok = dz_max <= dz_thr
                if int(sm_ok.sum()) >= 48:
                    pool = pool[sm_ok]

            if len(pool) > max_per_move:
                g = torch.Generator(device=dev)
                g.manual_seed(4100 + k)
                idx = torch.randperm(len(pool), generator=g, device=dev)[:max_per_move]
                pool = pool[idx]

            self.is_replaced[k] = True
            self.onset_z[k] = zs[pool]
            self.onset_fut[k] = zs[pool[:, None] + ar_h]
            self.counts[nm] = int(len(pool))

        # Cubic smoothstep S-curve entry blend [1, H, 1] (zero velocity shock at tick 0!)
        w = []
        bt = max(1, self.blend_ticks)
        for t in range(H):
            if t < bt:
                s = (t + 1) / float(bt + 1)
                w.append(3 * s * s - 2 * s * s * s)
            else:
                w.append(1.0)
        self.blend_w = torch.tensor(w, dtype=torch.float32, device=dev)[None, :, None]

    @torch.no_grad()
    def replace_moves(self, z_now: torch.Tensor, m_cur: torch.Tensor, plan: torch.Tensor) -> torch.Tensor:
        """Replace enabled move rows in plan [N, H, 32] with smooth-seam real move_v1 chunks."""
        if not self.is_replaced[m_cur].any():
            return plan
        out = plan.clone()
        z_u = F.normalize(z_now, dim=-1)
        for k, oz in self.onset_z.items():
            sel = m_cur == k
            if not sel.any():
                continue
            sim = z_u[sel] @ oz.T
            if self.topk > 1 and oz.shape[0] >= self.topk:
                tk = sim.topk(self.topk, dim=-1).indices
                pk = torch.randint(self.topk, (tk.shape[0], 1), device=self.dev)
                best = tk.gather(1, pk).squeeze(1)
            else:
                best = sim.argmax(-1)
            fut = self.onset_fut[k][best]  # [B_k, H, 32]
            blended = F.normalize((1.0 - self.blend_w) * z_u[sel, None] + self.blend_w * fut, dim=-1)
            if self.max_dz > 0:
                # Enforce smooth per-tick latent step cap starting strictly from z_now
                cur = z_u[sel]
                seq = []
                for t in range(H):
                    delta = blended[:, t] - cur
                    dn = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    scale = (self.max_dz / dn).clamp(max=1.0)
                    cur = F.normalize(cur + delta * scale, dim=-1)
                    seq.append(cur)
                blended = torch.stack(seq, 1)
            out[sel] = blended
        return out


class HybridRealSkill:
    """Drop-in SkillVocab wrapper delegating p() to base sk and replacing enabled chunks via RealClipBook."""

    def __init__(self, base_sk, rcb: RealClipBook):
        self.base_sk = base_sk
        self.rcb = rcb
        self.v = base_sk.v
        self.dz = base_sk.dz
        self.du = base_sk.du
        self.h = base_sk.h

    def eval(self):
        self.base_sk.eval()
        return self

    def p(self, z: torch.Tensor, m: torch.Tensor):
        return self.base_sk.p(z, m)

    def chunk(self, z: torch.Tensor, m: torch.Tensor, u: torch.Tensor):
        base_plan = self.base_sk.chunk(z, m, u)
        return self.rcb.replace_moves(z, m, base_plan)
