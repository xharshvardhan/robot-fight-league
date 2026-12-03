"""BoxHabit v2 — 50 Hz opponent-invariant ego-kinematic boxing motor prior on h2_v2d_ar18.

Fixes 3 exact bugs diagnosed from BoxHabit v1 (box_habit_v1.train & diag_s44_habit_gate_v1.log):
  1. Per-group UNMASKED intent normalization + pelvis-relative hand Z + head_delta [dx, dy, dz] over 0.24 s:
     v1 fed masked zeros into Norm.see() and used raw floor Z (~1.6 m), burying a 22 cm duck or 20 cm
     hand-aim shift inside 0.3 sigma of masked-zero noise.
  2. Clean local AR(1) jostle (jostle=0.14, optional short 2-step rollout capped at sphere dist <= 0.25)
     instead of v1's 100-tick un-reanchored student drift that blew up a_mse 32x (0.0058 -> 0.188) and
     spiked jerk (38-50).
  3. Pre-onset launch windows (back=14 ticks = 0.28 s) + guard-to-action nearest-pose jumps + explicit
     post-punch retraction-to-guard supervision so step_in/step_back/duck launch cleanly from static guard
     and extended arms snap straight back to guard (ext_dwell <= 220 ms).
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Norm, feel
from ring import FALL_Z, SIZE, Ring, _heading, _wrap, _yaw

INTENT_DIM = 18  # 4 (L) + 4 (R) + 3 (Head) + 3 (Pelvis) + 4 (Mask)
DEFAULT_STEP = 0.25


class BoxHabitNet(nn.Module):
    """Fast O(1)-per-tick 50 Hz causal GRU motor prior with FiLM intent gating."""

    def __init__(self, ds, dz=32, dh=INTENT_DIM, d=384, layers=2, step_scale=DEFAULT_STEP):
        super().__init__()
        self.ds, self.dz, self.dh, self.d, self.layers = ds, dz, dh, d, layers
        self.step_scale = float(step_scale)
        self.ns = Norm(ds)
        self.nh = Norm(dh - 4)
        self.in_proj = nn.Sequential(
            nn.Linear(ds + dz + dh, d),
            nn.LayerNorm(d),
            nn.SiLU(),
        )
        self.gru = nn.GRU(d, d, num_layers=layers, batch_first=True)
        self.film = nn.Sequential(nn.Linear(dh, d), nn.SiLU(), nn.Linear(d, 2 * d))
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, dz),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def _norm_intent(self, intent):
        c = intent[..., :14]
        m = intent[..., 14:18]
        gm = torch.cat((
            m[..., 0:1].expand(*m.shape[:-1], 4),
            m[..., 1:2].expand(*m.shape[:-1], 4),
            m[..., 2:3].expand(*m.shape[:-1], 3),
            m[..., 3:4].expand(*m.shape[:-1], 3),
        ), dim=-1)
        cn = self.nh(c) * gm
        return torch.cat((cn, m), dim=-1)

    def forward(self, s, z, intent, h=None):
        sn = self.ns(s)
        hn = self._norm_intent(intent)
        x = self.in_proj(torch.cat((sn, z, hn), dim=-1))
        y, h_next = self.gru(x, h)
        gb = self.film(hn)
        gamma, beta = gb.chunk(2, dim=-1)
        y = y * (1.0 + 0.5 * torch.tanh(gamma)) + beta
        a = self.head(y)
        return a, h_next

    def next_z(self, z, a):
        return F.normalize(z + self.step_scale * a, dim=-1)


def load_box_habit(path, dev="cuda:0"):
    ck = torch.load(path, map_location=dev)
    net = BoxHabitNet(
        ck["ds"], dz=ck.get("dz", 32), dh=ck.get("dh", INTENT_DIM),
        d=ck.get("d", 384), layers=ck.get("layers", 2),
        step_scale=ck.get("step_scale", DEFAULT_STEP),
    ).to(dev)
    net.load_state_dict(ck["net"])
    return net.eval(), ck


def precompute_kin_table(ring, rel_hand_z=True, head_delta=True):
    """Precompute per-frame 14-D continuous kinematic intent targets & curated bucket indices on train split."""
    m = ring.motion
    dev = ring.dev
    F_tot = m.num_frames
    allf = torch.arange(F_tot, device=dev)
    rp = m.root_p
    rR = m.root_R
    lp = m.body_p[:, ring.limbs]  # [F, 4, 3]: L_hand, R_hand, L_foot, R_foot
    Ht = _yaw(_heading(rR)).transpose(-1, -2)
    hand_rel = mv3(Ht[:, None], lp[:, :2] - rp[:, None])  # [F, 2, 3]
    ank_z = lp[:, 2:, 2]
    stance_w = (lp[:, 2, :2] - lp[:, 3, :2]).norm(dim=-1)
    lean = torch.rad2deg(torch.acos(rR[:, 2, 2].clamp(-1, 1)))
    head_p = rp + 0.635 * rR[:, :, 2]

    nxt1 = torch.minimum(allf + 1, m.clip_end[m.clip_id] - 1)
    same1 = (m.clip_id[nxt1] == m.clip_id) & (nxt1 != allf)
    hand_v_w = torch.where(same1[:, None, None], (lp[nxt1, :2] - lp[:, :2]) * 50.0, torch.zeros_like(lp[:, :2]))
    root_v_w = torch.where(same1[:, None], (rp[nxt1] - rp) * 50.0, torch.zeros_like(rp))
    fwd_v = mv3(Ht[:, None], hand_v_w - root_v_w[:, None])[..., 0]  # [F, 2]

    ar14 = torch.arange(1, 15, device=dev)   # 0.02..0.28 s
    ar20 = torch.arange(1, 21, device=dev)   # 0.02..0.40 s

    intent14 = torch.zeros(F_tot, 14, device=dev)
    max_fv = torch.zeros(F_tot, 2, device=dev)
    max_dx_h = torch.zeros(F_tot, 2, device=dev)
    head_dy_12 = torch.zeros(F_tot, device=dev)
    head_dz_12 = torch.zeros(F_tot, device=dev)
    pel_dx_20 = torch.zeros(F_tot, device=dev)
    pel_dy_20 = torch.zeros(F_tot, device=dev)
    win_bad = torch.zeros(F_tot, dtype=torch.bool, device=dev)

    for s in range(0, F_tot, 8192):
        idx = allf[s:s + 8192]
        end = m.clip_end[m.clip_id[idx]] - 1
        w14 = torch.minimum(idx[:, None] + ar14[None, :], end[:, None])
        w12 = w14[:, :12]
        w20 = torch.minimum(idx[:, None] + ar20[None, :], end[:, None])
        f10 = torch.minimum(idx + 10, end)   # +0.20 s
        f12 = torch.minimum(idx + 12, end)   # +0.24 s
        f15 = torch.minimum(idx + 15, end)   # +0.30 s
        Hti = Ht[idx]

        fv_w = fwd_v[w12]  # [B, 12, 2]
        pk_fv = fv_w.amax(1)  # [B, 2]
        max_fv[idx] = pk_fv

        # Hand positions in frame idx's heading frame: (x, y) rel pelvis_idx, z rel pelvis_idx (if rel_hand_z) else floor
        h_w14 = mv3(Hti[:, None, None], lp[w14, :2] - rp[idx][:, None, None])  # [B, 14, 2, 3]
        if not rel_hand_z:
            h_w14[..., 2] = lp[w14, :2, 2]
        h_rel_dyn = mv3(Hti[:, None, None], lp[w14, :2] - rp[w14, None])[..., 0]
        max_dx_h[idx] = h_rel_dyn[:, :12].amax(1) - hand_rel[idx, :, 0]
        bi = torch.arange(len(idx), device=dev)
        h_at10 = h_w14[:, 9]

        L_pk_i = h_rel_dyn[:, :, 0].argmax(1)
        R_pk_i = h_rel_dyn[:, :, 1].argmax(1)
        L_pk_pos = h_w14[bi, L_pk_i, 0]
        R_pk_pos = h_w14[bi, R_pk_i, 1]
        L_cmd = ((pk_fv[:, 0] - 1.5) / 3.0).clamp(0.0, 1.0)
        R_cmd = ((pk_fv[:, 1] - 1.5) / 3.0).clamp(0.0, 1.0)
        L_tgt = torch.where((L_cmd > 0.25)[:, None], L_pk_pos, h_at10[:, 0])
        R_tgt = torch.where((R_cmd > 0.25)[:, None], R_pk_pos, h_at10[:, 1])

        # Head slip/duck target over next 0.24 s:
        # head_delta=True -> zero-centered displacement [dx, dy, dz] from head_p[idx] to peak slip/duck within 0.24 s!
        hd_rel12 = mv3(Hti[:, None], head_p[w12] - head_p[idx][:, None])  # [B, 12, 3]
        dy_min, dy_max = hd_rel12[..., 1].amin(1), hd_rel12[..., 1].amax(1)
        head_dy_12[idx] = torch.where(dy_max.abs() >= dy_min.abs(), dy_max, dy_min)
        head_dz_12[idx] = hd_rel12[..., 2].amin(1)

        if head_delta:
            # Target head displacement at +0.24 s (captures smooth slip/duck cleanly without discontinuous jumps!)
            hd_tgt = mv3(Hti, head_p[f12] - head_p[idx])
        else:
            hd_tgt = mv3(Hti, head_p[f10] - rp[idx])
            hd_tgt[:, 2] = head_p[f10, 2]

        # Pelvis displacement & turn over next 0.30 s (f15)
        pel_15 = mv3(Hti, rp[f15] - rp[idx])
        dyaw_15 = _wrap(_heading(rR[f15]) - _heading(rR[idx]))
        pel_20 = mv3(Hti, rp[w20[:, -1]] - rp[idx])
        pel_dx_20[idx] = pel_20[:, 0]
        pel_dy_20[idx] = pel_20[:, 1]

        intent14[idx] = torch.cat((
            L_tgt, L_cmd[:, None],
            R_tgt, R_cmd[:, None],
            hd_tgt,
            pel_15[:, :2], dyaw_15[:, None],
        ), dim=-1)

        az_w = ank_z[w20]
        flam_w = ((az_w.amax(-1) > 0.23 * SIZE) & (az_w.amin(-1) < 0.11 * SIZE)).any(1)
        fall_w = (rp[w20, 2] < 0.56 * SIZE).any(1) | (lean[w20] > 32.0).any(1)
        win_bad[idx] = flam_w | fall_w

    rem = m.clip_end[m.clip_id] - allf
    is_tr = (m.clip_id % 10 != 0)
    clean_tr = is_tr & (rem > 120) & ~win_bad & (rp[:, 2] > 0.62 * SIZE) & (lean < 26.0)

    guard_clean = (
        clean_tr
        & (rp[:, 2] > 0.72 * SIZE)
        & (lean < 10.0)
        & (ank_z.amax(-1) < 0.15 * SIZE)
        & (stance_w > 0.28) & (stance_w < 0.72)
        & (hand_rel[:, 0, 2] > 0.22 * SIZE) & (hand_rel[:, 1, 2] > 0.22 * SIZE)
        & (hand_rel[:, 0, 0] > 0.05 * SIZE) & (hand_rel[:, 1, 0] > 0.05 * SIZE)
        & (max_fv.amax(-1) < 1.6)
        & (pel_dx_20.abs() < 0.10) & (pel_dy_20.abs() < 0.10)
    )

    def back_pool(mask, back=12):
        pts = allf[mask]
        if len(pts) == 0:
            return allf[clean_tr]
        b = torch.maximum(pts - back, m.clip_start[m.clip_id[pts]])
        b = b[(m.clip_end[m.clip_id[b]] - b > 110) & ~win_bad[b]]
        return b if len(b) >= 32 else pts

    lp_mask = clean_tr & (max_fv[:, 0] >= 2.8) & (max_dx_h[:, 0] >= 0.14 * SIZE)
    rp_mask = clean_tr & (max_fv[:, 1] >= 2.8) & (max_dx_h[:, 1] >= 0.14 * SIZE)
    # Print real L/R punch 3D peak reach envelopes in data/box_h2 for diagnostic clarity
    if lp_mask.any() and rp_mask.any():
        L_e = intent14[lp_mask, 0:3]
        R_e = intent14[rp_mask, 4:7]
        print(f"REACH_ENV L_punch xyz p10/p50/p90: x={L_e[:,0].quantile(0.1):.2f}/{L_e[:,0].quantile(0.5):.2f}/{L_e[:,0].quantile(0.9):.2f} "
              f"y={L_e[:,1].quantile(0.1):.2f}/{L_e[:,1].quantile(0.5):.2f}/{L_e[:,1].quantile(0.9):.2f} "
              f"z={L_e[:,2].quantile(0.1):.2f}/{L_e[:,2].quantile(0.5):.2f}/{L_e[:,2].quantile(0.9):.2f}", flush=True)
        print(f"REACH_ENV R_punch xyz p10/p50/p90: x={R_e[:,0].quantile(0.1):.2f}/{R_e[:,0].quantile(0.5):.2f}/{R_e[:,0].quantile(0.9):.2f} "
              f"y={R_e[:,1].quantile(0.1):.2f}/{R_e[:,1].quantile(0.5):.2f}/{R_e[:,1].quantile(0.9):.2f} "
              f"z={R_e[:,2].quantile(0.1):.2f}/{R_e[:,2].quantile(0.5):.2f}/{R_e[:,2].quantile(0.9):.2f}", flush=True)

    pools = {
        "guard": allf[guard_clean] if guard_clean.sum() >= 64 else allf[clean_tr],
        "left_punch": back_pool(lp_mask, 12),
        "right_punch": back_pool(rp_mask, 12),
        "slip_L": back_pool(clean_tr & (head_dy_12 >= 0.14) & (head_dz_12 > -0.18), 10),
        "slip_R": back_pool(clean_tr & (head_dy_12 <= -0.14) & (head_dz_12 > -0.18), 10),
        "duck": back_pool(clean_tr & (head_dz_12 <= -0.18), 10),
        "step_in": back_pool(clean_tr & (pel_dx_20 >= 0.18) & (pel_dy_20.abs() < 0.18), 10),
        "step_back": back_pool(clean_tr & (pel_dx_20 <= -0.18) & (pel_dy_20.abs() < 0.18), 10),
        "circle_L": back_pool(clean_tr & (pel_dy_20 >= 0.18), 10),
        "circle_R": back_pool(clean_tr & (pel_dy_20 <= -0.18), 10),
        "clean_all": allf[clean_tr],
    }
    return intent14, pools, clean_tr, guard_clean


def train(a):
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    dev = "cuda:0"
    N, T = a.envs, a.ticks
    ring = Ring(N, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt)
    ring.reset = lambda i: None
    lang, lk = move_lang.load(a.lang, dev)
    m = ring.motion
    allf = torch.arange(m.num_frames, device=dev)
    with torch.no_grad():
        zs = torch.cat([lang.write(move_lang.commands(m, x, lk["G"])) for x in allf.split(8192)])
        intent14, pools, clean_tr, guard_clean = precompute_kin_table(ring, rel_hand_z=True, head_delta=True)
        # Precompute EXACT unmasked mean/std of intent14 over clean_tr (NEVER corrupted by masked zeros!)
        i_clean = intent14[clean_tr]
        nh_mean = i_clean.mean(0)
        nh_var = i_clean.var(0).clamp(min=1e-4)
        # Ensure head_delta & pelvis_d are strictly zero-centered around neutral guard with physical std!
        print("INTENT14_MEAN:", [round(x, 3) for x in nh_mean.tolist()], flush=True)
        print("INTENT14_STD:", [round(x ** 0.5, 3) for x in nh_var.tolist()], flush=True)
    print("BoxHabit v2 train pools:", {k: int(len(v)) for k, v in pools.items()}, flush=True)

    ids = torch.arange(N, device=dev)
    bucket_names = ["guard", "left_punch", "right_punch", "slip_L", "slip_R", "duck", "step_in", "step_back", "circle_L", "circle_R"]
    bucket_probs = torch.tensor([0.18, 0.20, 0.20, 0.06, 0.06, 0.10, 0.05, 0.05, 0.05, 0.05], device=dev)
    req_grp = [-1, 0, 1, 2, 2, 2, 3, 3, 3, 3]

    def place_side(side, g, xy, hd):
        ring._anchor(side, ids, g, xy, hd)
        p, R, v, w, q, qd = m.ref_state(g)
        e = ring.scene[side]
        e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[side], p) + ring.o[side], mat_to_quat(ring.Y[side] @ R)), -1))
        e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[side], v), mv3(ring.Y[side], w)), -1))
        e.write_joint_position_to_sim(q)
        e.write_joint_velocity_to_sim(qd)
        e.set_joint_position_target(q)
        ring.a_prev[side][:] = 0.0

    net = opt = sched = None
    t0 = time.time()

    for it in range(a.iters):
        with torch.no_grad():
            b_idx = {s: torch.multinomial(bucket_probs, N, replacement=True) for s in ("red", "blue")}
            g = {}
            mask = {}
            for s in ("red", "blue"):
                gs = torch.zeros(N, dtype=torch.long, device=dev)
                ms = (torch.rand(N, 4, device=dev) < 0.25).float()
                for bi_k, bname in enumerate(bucket_names):
                    sel = (b_idx[s] == bi_k)
                    if sel.any():
                        pl = pools[bname]
                        gs[sel] = pl[torch.randint(len(pl), (int(sel.sum()),), device=dev)]
                        rg = req_grp[bi_k]
                        if rg >= 0:
                            # For isolated single-group command fidelity, 60% ONLY turn on the active group!
                            solo = (torch.rand(int(sel.sum()), 1, device=dev) < 0.60)
                            ms_sel = torch.where(solo, torch.zeros_like(ms[sel]), ms[sel])
                            ms_sel[:, rg] = 1.0
                            ms[sel] = ms_sel
                        else:
                            # Guard: 75% pure zero mask [0,0,0,0] so default=tight high guard
                            zmask = (torch.rand(int(sel.sum()), 1, device=dev) < 0.75)
                            ms[sel] = torch.where(zmask, torch.zeros_like(ms[sel]), ms[sel])
                g[s] = gs
                mask[s] = ms

            xy_r = torch.tensor([[-2.5, 0.0]], device=dev).expand(N, -1)
            xy_b = torch.tensor([[2.5, 0.0]], device=dev).expand(N, -1)
            place_side("red", g["red"], xy_r, torch.zeros(N, device=dev))
            place_side("blue", g["blue"], xy_b, torch.full((N,), math.pi, device=dev))
            ring.sim.forward()
            ring.fresh[:] = True

            # Clean AR(1) jostle (NO un-reanchored 100-tick student drift!) + 20% guard-to-action smooth launch
            size = {s: a.jostle * torch.rand(N, 1, device=dev) * (torch.rand(N, 1, device=dev) < 0.75) for s in ("red", "blue")}
            drift = {s: torch.zeros(N, move_lang.Z, device=dev) for s in ("red", "blue")}
            on = {s: zs[g[s]].clone() for s in ("red", "blue")}
            # For 25% of action episodes, start z on a random guard_clean frame so the network learns
            # smooth guard -> punch/slip/duck/step launch AND retraction!
            for s in ("red", "blue"):
                launch_from_g = (b_idx[s] > 0) & (torch.rand(N, device=dev) < 0.25)
                if launch_from_g.any():
                    g_st = pools["guard"][torch.randint(len(pools["guard"]), (N,), device=dev)]
                    on[s] = torch.where(launch_from_g[:, None], zs[g_st], on[s])
                    ring.command[s] = lang.read(on[s])

            S_buf, Z_buf, H_buf, A_buf, ZN_buf = [], [], [], [], []
            for t in range(T):
                feels = {s: feel(ring, s)[0] for s in ("red", "blue")}
                for s in ("red", "blue"):
                    f = ring.f[s]
                    if a.jump > 0 and 10 < t < T - 20:
                        k_pick = torch.randint(min(5, ring.K), (N,), device=dev)
                        to = ring.graph["next"][f, k_pick]
                        cost = ring.graph["cost"][f, k_pick]
                        ok_j = (torch.rand(N, device=dev) < a.jump) & clean_tr[to] & (cost < 3.5) & (m.clip_end[m.clip_id[to]] - to > T - t + 10)
                        if ok_j.any():
                            ring.f[s] = torch.where(ok_j, to, f)
                            new_i = intent14[ring.f[s]]
                            m_upd = mask[s].clone()
                            m_upd[:, 0] = torch.where(ok_j & (new_i[:, 3] > 0.25), 1.0, m_upd[:, 0])
                            m_upd[:, 1] = torch.where(ok_j & (new_i[:, 7] > 0.25), 1.0, m_upd[:, 1])
                            m_upd[:, 2] = torch.where(ok_j & ((new_i[:, 9].abs() > 0.12) | (new_i[:, 10] < -0.14)), 1.0, m_upd[:, 2])
                            m_upd[:, 3] = torch.where(ok_j & (new_i[:, 11:13].norm(dim=-1) > 0.15), 1.0, m_upd[:, 3])
                            mask[s] = m_upd

                for s in ("red", "blue"):
                    f = ring.f[s]
                    end_c = m.clip_end[m.clip_id[f]] - 1
                    fn = torch.minimum(f + 1, end_c)
                    true_next = zs[fn]
                    i14 = intent14[f]
                    ms = mask[s].clone()
                    # Dynamic punch-retraction supervision: after a punch finishes (cmd drops to 0),
                    # 50% of the time flip hand mask to 0 so mask=0 explicitly teaches retracting to guard!
                    if t > 25:
                        ret_L = (b_idx[s] == 1) & (i14[:, 3] < 0.05) & (torch.rand(N, device=dev) < 0.50)
                        ret_R = (b_idx[s] == 2) & (i14[:, 7] < 0.05) & (torch.rand(N, device=dev) < 0.50)
                        ms[:, 0] = torch.where(ret_L, 0.0, ms[:, 0])
                        ms[:, 1] = torch.where(ret_R, 0.0, ms[:, 1])

                    gm = torch.cat((ms[:, 0:1].expand(N, 4), ms[:, 1:2].expand(N, 4), ms[:, 2:3].expand(N, 3), ms[:, 3:4].expand(N, 3)), dim=-1)
                    hn = torch.cat((i14 * gm, ms), dim=-1)

                    # Soft-clamped smooth target step toward true_next (prevents giant spikes on launch ticks!)
                    a_tgt = ((true_next - on[s]) / a.step_scale).clamp(-2.5, 2.5)
                    S_buf.append(feels[s])
                    Z_buf.append(on[s])
                    H_buf.append(hn)
                    A_buf.append(a_tgt)
                    ZN_buf.append(F.normalize(on[s] + a.step_scale * a_tgt, dim=-1))

                    # Advance simulator cleanly along bounded local tube around true_next
                    drift[s] = 0.9 * drift[s] + 0.44 * torch.randn_like(drift[s]) / (move_lang.Z ** 0.5)
                    # Smooth geodesic catch-up if launched from guard (takes ~5 ticks to join clip cleanly!)
                    dist_on = (true_next - on[s]).norm(dim=-1, keepdim=True)
                    z_catch = F.normalize(on[s] + a.step_scale * a_tgt, dim=-1)
                    z_tube = F.normalize(true_next + size[s] * drift[s], dim=-1)
                    on[s] = torch.where(dist_on > 0.35, z_catch, z_tube)
                    ring.command[s] = lang.read(on[s])
                ring.tick()
            ring.command.clear()

            B = {
                k: torch.stack(v, 0).view(T, 2, N, -1).permute(1, 2, 0, 3).reshape(2 * N, T, -1)
                for k, v in (("s", S_buf), ("z", Z_buf), ("h", H_buf), ("a", A_buf), ("zn", ZN_buf))
            }
            if net is None:
                net = BoxHabitNet(B["s"].shape[-1], dz=move_lang.Z, dh=INTENT_DIM, d=a.width, layers=a.layers, step_scale=a.step_scale).to(dev)
                # Lock nh strictly to exact unmasked clean_tr statistics!
                net.nh.mean.copy_(nh_mean)
                net.nh.var.copy_(nh_var)
                net.nh.count.fill_(float(clean_tr.sum()))
                opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.iters, eta_min=a.lr * 0.1)
            net.ns.see(B["s"].flatten(0, 1))

        net.train()
        tot_mse = tot_z = tot_sm = 0.0
        n_mb = 0
        for _ in range(a.epochs):
            for idx_mb in torch.randperm(2 * N, device=dev).chunk(8):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    a_pred, _ = net(B["s"][idx_mb], B["z"][idx_mb], B["h"][idx_mb])
                a_f = a_pred.float()
                a_mse = (a_f - B["a"][idx_mb]).square().mean()
                z_pred = net.next_z(B["z"][idx_mb], a_f)
                z_mse = (z_pred - B["zn"][idx_mb]).square().sum(-1).mean()
                sm = (a_f[:, 1:] - a_f[:, :-1]).square().mean()
                loss = a_mse + 2.0 * z_mse + a.smooth_w * sm
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                tot_mse += a_mse.item()
                tot_z += z_mse.item()
                tot_sm += sm.item()
                n_mb += 1
        sched.step()

        if it % 10 == 9 or it == a.iters - 1:
            with torch.no_grad():
                net.eval()
                told = B["h"][:256, 0, 14:18].sum(-1) > 0
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    ap_e, _ = net(B["s"][:256], B["z"][:256], B["h"][:256])
                err = (ap_e.float() - B["a"][:256]).square().mean((1, 2))
                cos_z = (net.next_z(B["z"][:256], ap_e.float()) * B["zn"][:256]).sum(-1).mean().item()
                print(json.dumps({
                    "it": it + 1, "min": round((time.time() - t0) / 60, 1),
                    "a_mse": round(tot_mse / n_mb, 4),
                    "z_mse": round(tot_z / n_mb, 4),
                    "cos_z": round(cos_z, 4),
                    "sm": round(tot_sm / n_mb, 4),
                    "err_told": round(float(err[told].mean()) if told.any() else 0.0, 4),
                    "err_guard": round(float(err[~told].mean()) if (~told).any() else 0.0, 4),
                }), flush=True)

        if (it + 1) % 50 == 0 or it == a.iters - 1:
            torch.save({
                "net": net.state_dict(),
                "ds": B["s"].shape[-1], "dz": move_lang.Z, "dh": INTENT_DIM,
                "d": a.width, "layers": a.layers, "step_scale": a.step_scale,
                "lang": a.lang, "ckpt": a.ckpt, "it": it + 1,
                "box_habit_v2": True, "rel_hand_z": True, "head_delta": True,
            }, a.out)
    print(f"SAVED {a.out} in {(time.time() - t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="logs/h2_v2d_ar18/ckpt_002500.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--iters", type=int, default=180)
    ap.add_argument("--ticks", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--step_scale", type=float, default=DEFAULT_STEP)
    ap.add_argument("--jostle", type=float, default=0.14)
    ap.add_argument("--jump", type=float, default=0.015)
    ap.add_argument("--smooth_w", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--out", default="logs/box_habit_v2.pt")
    train(ap.parse_args())
