"""Sharp Un-Blurred Punch Chunk Retriever (sharp_punch.py).

Fixes Session 32 Stage 0's Layer 3 bottleneck: skill_v4's unimodal CVAE averages out-of-phase
punch clips into slow (-22%..-39%), lingering (+80-140 ms dwell) trajectories, whereas move_v1
itself preserves full 3.7-5.0 m/s boxing speed, 317-408 deg/s shoulder snap, and 100-220 ms
retraction.

Design (strictly ONE structural change on top of any frozen Planner + SkillVocab):
  - Non-punch moves (bounce_guard, step_in/back, circle, slip, duck_weave, etc.) remain 100%
    untouched on skill_v4.
  - When a punch move is selected, replaces ONLY the punch's 20-tick latent chunk with the
    cosine-nearest stance-matched real move_v1 punch onset clip from the training split
    (m.clip_id % 10 != 0, keeping held-out clips 100% unseen), with a smooth 2-3 tick entry
    seam from current z_now to prevent jerk spikes.
"""
import torch
import torch.nn.functional as F

from blinkmimic.rotations import mv3
from label_moves import H, MOVE_ID_22, PUNCH_IDS, label_motion_lib
from ring import SIZE, _heading, _yaw


class SharpPunchBook:
    """Fast GPU nearest-onset move_v1 punch retriever for active punch moves."""

    def __init__(
        self,
        ring,
        lk: dict,
        active_moves,
        blend_ticks: int = 3,
        peak_align: bool = True,
        target_peak_tick: int = 8,
        top_speed_frac: float = 0.55,
        max_per_move: int = 2048,
        train_only: bool = True,
    ):
        self.dev = ring.dev
        self.active_moves = list(active_moves)
        self.blend_ticks = blend_ticks
        self.peak_align = peak_align
        self.target_peak_tick = target_peak_tick
        m = ring.motion
        dev = self.dev

        zs = lk["clip_z"].to(dev)
        zs = F.normalize(zs, dim=-1)
        allf = torch.arange(m.root_p.shape[0], device=dev)
        use_ext = len(self.active_moves) > 16
        raw_labels = label_motion_lib(m, ring.limbs, h=H, extended=use_ext)
        left = m.clip_end[m.clip_id] - allf
        cstart = m.clip_start[m.clip_id]
        prev5 = torch.maximum(allf - 5, cstart)
        held = (m.clip_id % 10 == 0) if train_only else torch.zeros_like(allf, dtype=torch.bool)
        valid = (left > H + 10) & (~held) & (raw_labels >= 0) & (m.root_p[:, 2] > 0.65 * SIZE)
        is_onset = (raw_labels >= 0) & (raw_labels != raw_labels[prev5])

        ar_h = torch.arange(1, H + 1, device=dev)
        ar_p = torch.arange(H + 1, device=dev)

        self.is_punch = torch.zeros(len(self.active_moves), dtype=torch.bool, device=dev)
        self.onset_z = {}
        self.onset_fut = {}
        self.counts = {}

        for k, nm in enumerate(self.active_moves):
            rid = MOVE_ID_22.get(nm, -1)
            if rid not in PUNCH_IDS:
                continue
            op = allf[valid & (raw_labels == rid) & is_onset]
            pool = op if len(op) >= 32 else allf[valid & (raw_labels == rid)]
            if len(pool) == 0:
                continue
            hi = 0 if nm.startswith(("jab", "lead")) else 1

            # Measure each candidate onset's fist peak forward extension tick & peak speed
            win = pool[:, None] + ar_p[None, :]
            rp, rR = m.root_p[win], m.root_R[win]
            hp = m.body_p[win][:, :, ring.limbs[:2]]
            Ht = _yaw(_heading(rR[:, 0])).transpose(-1, -2)
            h_loc = mv3(Ht[:, None, None], hp - rp[:, :, None])[:, :, hi]  # [M, H+1, 3]
            h_spd = ((h_loc[:, 1:] - h_loc[:, :-1]) * 50.0).norm(dim=-1).amax(1)  # [M]
            tp_x = h_loc[:, :, 0].argmax(1)  # [M]

            # Keep crisp, fast human punches (drop slow shadowboxing warm-ups)
            if top_speed_frac < 1.0 and len(pool) >= 48:
                thr = torch.quantile(h_spd, max(0.0, 1.0 - top_speed_frac))
                keep = h_spd >= thr
                if int(keep.sum().item()) >= 24:
                    pool = pool[keep]
                    tp_x = tp_x[keep]

            # Peak-align playback so punch peak lands inside strike_hold=2 (~tick 8 = 0.16s), while matching stance on pre-shift onset_z
            pool_match = pool
            if peak_align:
                shift = (tp_x - target_peak_tick).clamp(min=-2, max=8)
                pool_play = torch.clamp(pool + shift, min=m.clip_start[m.clip_id[pool]], max=m.clip_end[m.clip_id[pool]] - H - 2)
            else:
                pool_play = pool

            if len(pool_play) > max_per_move:
                g = torch.Generator(device=dev)
                g.manual_seed(1000 + k)
                idx = torch.randperm(len(pool_play), generator=g, device=dev)[:max_per_move]
                pool_match = pool_match[idx]
                pool_play = pool_play[idx]

            self.is_punch[k] = True
            self.onset_z[k] = zs[pool_match]                 # [M_k, 32] pre-launch stance key
            self.onset_fut[k] = zs[pool_play[:, None] + ar_h]  # [M_k, H, 32] crisp peak-aligned chunk
            self.counts[nm] = int(len(pool_play))

        # Smooth entry seam weights [1, H, 1] so tick 0-1 never spikes jerk
        if blend_ticks <= 0:
            w = [1.0] * H
        elif blend_ticks == 1:
            w = [0.55] + [1.0] * (H - 1)
        elif blend_ticks == 2:
            w = [0.40, 0.82] + [1.0] * (H - 2)
        else:
            w = [0.35, 0.72, 0.94] + [1.0] * (H - 3)
        self.blend_w = torch.tensor(w[:H], dtype=torch.float32, device=dev)[None, :, None]

    @torch.no_grad()
    def replace_punches(self, z_now: torch.Tensor, m_cur: torch.Tensor, plan: torch.Tensor) -> torch.Tensor:
        """Replace ONLY punch rows in plan [N, H, 32] with stance-matched sharp move_v1 chunks."""
        if not self.is_punch[m_cur].any():
            return plan
        out = plan.clone()
        z_u = F.normalize(z_now, dim=-1)
        for k, oz in self.onset_z.items():
            sel = m_cur == k
            if not sel.any():
                continue
            sim = z_u[sel] @ oz.T  # [B_k, M_k]
            best = sim.argmax(-1)
            fut = self.onset_fut[k][best]  # [B_k, H, 32]
            out[sel] = F.normalize((1.0 - self.blend_w) * z_u[sel, None] + self.blend_w * fut, dim=-1)
        return out
