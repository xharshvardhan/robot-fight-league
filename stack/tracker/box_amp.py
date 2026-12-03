"""Session 45 Stage 0B — Curated 50 Hz DuoBox AMP Style Discriminator (D) + Locked Anti-Freeze Gate.

on the training machine (training data & discriminator never copied to laptop).
Input to D: 3-frame ego-kinematic motion snippet [t-4, t-2, t] (0.08 s window, 3 x 37 = 111-D):
  per frame (37-D): pelvis_z (1), torso_up (3), root_v_loc (3), root_w_loc (3),
                    4 limb pos rel pelvis in heading frame (12), 4 limb vel rel pelvis (12),
                    head_rel_pelvis (3).

Positives (data/box_h2, clip_id % 10 != 0 train; clip_id % 10 == 0 held-out val):
  - 85% ACTIVE curated boxing transitions (L/R punches 36%, slips 18%, duck 11%, steps/circles 20%)
  - 15% clean high-guard orthodox stance (guard_clean)

Negatives (live MuJoCo fault mining on h2_v2d_ar18 + synthetic kinematic corruptions):
  1. Live view3 & windup fault rollouts (flamingo >15cm, dropped guard, behind-chest wind-up, slow extended pawing)
  2. Frozen / zero-velocity static poses (directly enforces anti-freeze!)
  3. Off-manifold random move_v1 sphere pushes (catches jittery/stumbling/splayed off-manifold poses)

LOCKED Stage 0B Gate (all graded on held-out val clips & independent test rollouts):
  1. Held-out ROC-AUC >= 0.95 (val curated boxing vs test fault rollouts + random pushes)
  2. Anti-freeze check: mean_D(active_val) >= mean_D(static_guard_val) - 0.02 AND mean_D(frozen_zero_vel) <= 0.35
  3. Fault separation: mean_D(active_val) >= 0.75, mean_D(flamingo) <= 0.25,
                       mean_D(dropped_guard_or_windup) <= 0.25, mean_D(lingering_slow_push) <= 0.35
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
from brain import Driver, Pilot, hint_of, load_brain
from ring import SIZE, Ring, _heading, _yaw

FEAT_1F = 39
SNIP_DIM = 3 * FEAT_1F  # 117 (37 + L/R world ankle z above floor)


def fix_up_vec(R, Ht):
    """Torso up vector expressed in current heading frame (yaw-invariant!)."""
    return mv3(Ht, R[:, :, 2])


def extract_frame_feat_sim_clean(ring, side, head_idx):
    p, R, v, w = ring.world(side)[:4]
    Ht = _yaw(_heading(R)).transpose(-1, -2)
    lp, lv = ring.limbs_now(side)
    lp_loc = mv3(Ht[:, None], lp - p[:, None]).flatten(1)
    lv_loc = mv3(Ht[:, None], lv - v[:, None]).flatten(1)
    hd_w = ring.scene[side].data.body_link_pos_w[:, head_idx]
    hd_loc = mv3(Ht, hd_w - p)
    ank_z_abs = lp[:, 2:, 2]  # [N, 2]: exact L/R ankle height above floor!
    return torch.cat((p[:, 2:3], fix_up_vec(R, Ht), mv3(Ht, v), mv3(Ht, w), lp_loc, lv_loc, hd_loc, ank_z_abs), dim=-1)


@torch.no_grad()
def extract_motionlib_feats(ring):
    """Exact matching 37-D ego-kinematic frame features for all data/box_h2 MotionLib frames."""
    m = ring.motion
    dev = ring.dev
    F_tot = m.num_frames
    allf = torch.arange(F_tot, device=dev)
    rp, rR = m.root_p, m.root_R
    lp = m.body_p[:, ring.limbs]  # [F, 4, 3]
    Ht = _yaw(_heading(rR)).transpose(-1, -2)

    nxt1 = torch.minimum(allf + 1, m.clip_end[m.clip_id] - 1)
    same1 = (m.clip_id[nxt1] == m.clip_id) & (nxt1 != allf)
    rv_w = torch.where(same1[:, None], (rp[nxt1] - rp) * 50.0, torch.zeros_like(rp))
    lv_w = torch.where(same1[:, None, None], (lp[nxt1] - lp) * 50.0, torch.zeros_like(lp))
    # Root angular velocity in heading frame (m.root_w_local is in body frame; rotate via R -> Ht!)
    rw_w = mv3(rR, m.root_w_local)
    hd_p = rp + 0.635 * rR[:, :, 2]

    lp_loc = mv3(Ht[:, None], lp - rp[:, None]).flatten(1)
    lv_loc = mv3(Ht[:, None], lv_w - rv_w[:, None]).flatten(1)
    hd_loc = mv3(Ht, hd_p - rp)
    feat = torch.cat((rp[:, 2:3], fix_up_vec(rR, Ht), mv3(Ht, rv_w), mv3(Ht, rw_w), lp_loc, lv_loc, hd_loc), dim=-1)
    return feat


def make_snippets_from_table(feat, idx):
    """Build [B, 111] snippet [f-4, f-2, f] from a per-frame feature table."""
    return torch.cat((feat[idx - 4], feat[idx - 2], feat[idx]), dim=-1)


class BoxAMPDisc(nn.Module):
    def __init__(self, din=SNIP_DIM, d=256):
        super().__init__()
        self.din, self.d = din, d
        self.register_buffer("mean", torch.zeros(din))
        self.register_buffer("std", torch.ones(din))
        self.net = nn.Sequential(
            nn.Linear(din, d), nn.LayerNorm(d), nn.SiLU(),
            nn.Linear(d, d), nn.LayerNorm(d), nn.SiLU(),
            nn.Linear(d, 1),
        )

    def norm(self, x):
        return ((x - self.mean) / self.std.clamp(min=1e-3)).clamp(-6.0, 6.0)

    def logits(self, x):
        return self.net(self.norm(x)).squeeze(-1)

    def prob(self, x):
        return torch.sigmoid(self.logits(x))

    def amp_reward(self, x):
        """Smooth bounded [0, 1] AMP style reward (LSGAN / logistic style)."""
        return self.prob(x)


def load_box_amp(path, dev="cuda:0"):
    ck = torch.load(path, map_location=dev)
    disc = BoxAMPDisc(ck["din"], ck["d"]).to(dev)
    disc.load_state_dict(ck["net"])
    return disc.eval(), ck


def roc_auc_score_torch(y_true, y_score):
    """Exact ROC-AUC without sklearn dependency."""
    order = torch.argsort(y_score, descending=True)
    y = y_true[order].float()
    pos = y.sum()
    neg = (1.0 - y).sum()
    if pos < 1 or neg < 1:
        return 0.5
    tps = torch.cumsum(y, dim=0)
    fps = torch.cumsum(1.0 - y, dim=0)
    tpr = tps / pos
    fpr = fps / neg
    tpr = torch.cat((torch.zeros(1, device=y.device), tpr))
    fpr = torch.cat((torch.zeros(1, device=y.device), fpr))
    return float(torch.trapz(tpr, fpr).item())


@torch.no_grad()
def collect_sim_rollout_snippets(ring, lang, lk, head_idx, mode, pilot_net=None, N=128, T=150, seed=0):
    """Run live MuJoCo rollouts on h2_v2d_ar18 and return snippets [M, 111] + per-snippet fault tags."""
    dev = ring.dev
    m = ring.motion
    torch.manual_seed(seed)
    ids = torch.arange(N, device=dev)
    g_r = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    g_b = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    r0 = SIZE * (0.8 + 0.7 * torch.rand(N, device=dev))
    th = math.radians(30.0) * (2 * torch.rand(N, device=dev) - 1)
    xy_r = torch.zeros(N, 2, device=dev)
    xy_b = torch.stack((r0 * torch.cos(th), r0 * torch.sin(th)), -1)
    for s, g, xy, hd in (("red", g_r, xy_r, torch.zeros(N, device=dev)), ("blue", g_b, xy_b, th + math.pi)):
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

    z = lang.write(move_lang.commands(m, g_r, lk["G"]))
    drv = None
    if mode == "pilot":
        drv = Driver(pilot_net, ring, "red", lang, z, hint_of(m, ring.graph["track"], g_r, pilot_net.k) if isinstance(pilot_net, Pilot) else None, delay=5, sample=False, learn=False)
    drift = torch.zeros_like(z)

    feats = []
    flam_tags, drop_tags, push_tags = [], [], []
    ext_run = torch.zeros(N, 2, device=dev)

    for t in range(T):
        if mode == "pilot":
            drv.cmd = torch.zeros(N, 4, device=dev)
            drv.step()
        elif mode == "rand_push":
            drift = 0.85 * drift + 0.55 * torch.randn_like(z) / (move_lang.Z ** 0.5)
            z = F.normalize(z + 0.35 * drift, dim=-1)
            ring.command["red"] = lang.read(z)
        elif mode == "clips":
            pass  # ring.tick() advances clip naturally
        ring.tick()
        f_now = extract_frame_feat_sim_clean(ring, "red", head_idx)
        feats.append(f_now)

        # Compute exact fault tags for evaluation & fault mining
        p, R, v = ring.world("red")[:3]
        lp, lv = ring.limbs_now("red")
        Ht = _yaw(_heading(R)).transpose(-1, -2)
        h_loc = mv3(Ht[:, None], lp[:, :2] - p[:, None])
        hv_loc = mv3(Ht[:, None], lv[:, :2] - v[:, None])
        ank_z = lp[:, 2:, 2]
        lean = torch.rad2deg(torch.acos(R[:, 2, 2].clamp(-1, 1)))
        flam = (ank_z.amax(-1) > 0.15 * SIZE) & (ank_z.amin(-1) < 0.11 * SIZE) & ((v[:, :2].norm(dim=-1) < 0.18) | (lean > 14.0))
        # Dropped guard or behind-chest wind-up on non-punching hand
        not_punch = hv_loc[..., 0] < 1.0
        drop_h = ((h_loc[..., 2] < 0.14 * SIZE) | (h_loc[..., 0] < -0.05 * SIZE)) & not_punch
        drop = drop_h.any(-1)
        # Lingering slow extended push (>10 ticks extended x>0.42 m with speed < 1.0 m/s)
        slow_ext = (h_loc[..., 0] > 0.42) & (hv_loc[..., 0].abs() < 1.0)
        ext_run = torch.where(slow_ext, ext_run + 1, torch.zeros_like(ext_run))
        ling = (ext_run >= 10).any(-1)

        flam_tags.append(flam)
        drop_tags.append(drop)
        push_tags.append(ling)

    ring.command.clear()
    F_seq = torch.stack(feats, 1)  # [N, T, FEAT_1F]
    start_t = 25 if mode == "rand_push" else 4  # skip warm-up ticks on rand_push before z leaves manifold
    snips = torch.cat((F_seq[:, start_t - 4:-4], F_seq[:, start_t - 2:-2], F_seq[:, start_t:]), dim=-1).reshape(-1, SNIP_DIM)
    flam_t = torch.stack(flam_tags, 1)[:, start_t:].reshape(-1)
    drop_t = torch.stack(drop_tags, 1)[:, start_t:].reshape(-1)
    push_t = torch.stack(push_tags, 1)[:, start_t:].reshape(-1)
    return snips, flam_t, drop_t, push_t


@torch.no_grad()
def collect_curated_sim_positives(ring, lang, lk, head_idx, buckets, split_mask, per_bucket=64):
    """Replay curated real data/box_h2 clips THROUGH h2_v2d_ar18 physics so positives match live MuJoCo physics exactly!"""
    dev = ring.dev
    m = ring.motion
    allf = torch.arange(m.num_frames, device=dev)
    ids = torch.arange(ring.N, device=dev)
    out = {}
    for name, bmask in buckets.items():
        pool = allf[bmask & split_mask & (m.clip_end[m.clip_id] - allf > 30)]
        if len(pool) < 16:
            continue
        torch.manual_seed(100 + hash(name) % 1000)
        g0 = pool[torch.randint(len(pool), (ring.N,), device=dev)]
        xy_r = torch.zeros(ring.N, 2, device=dev)
        xy_b = torch.tensor([[6.0, 0.0]], device=dev).expand(ring.N, -1)
        for s, xy in (("red", xy_r), ("blue", xy_b)):
            ring._anchor(s, ids, g0, xy, torch.zeros(ring.N, device=dev))
            p, R, v, w, q, qd = m.ref_state(g0)
            e = ring.scene[s]
            e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
            e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
            e.write_joint_position_to_sim(q)
            e.write_joint_velocity_to_sim(qd)
            e.set_joint_position_target(q)
        ring.sim.forward()
        ring.fresh[:] = True
        H = 22
        feats = []
        end_c = m.clip_end[m.clip_id[g0]] - 1
        for t in range(H):
            ft = torch.minimum(g0 + t, end_c)
            cmd = move_lang.commands(m, ft, lk["G"])
            ring.command["red"] = (cmd[..., :-6], move_lang.six_to_mat(cmd[..., -6:]))
            ring.command["blue"] = ring.command["red"]
            ring.tick()
            feats.append(extract_frame_feat_sim_clean(ring, "red", head_idx))
        ring.command.clear()
        F_seq = torch.stack(feats, 1)  # [N, H, 37]
        # Take clean physics-settled snippets from ticks 6..H
        snips = torch.cat((F_seq[:, 4:-4], F_seq[:, 6:-2], F_seq[:, 8:]), dim=-1).reshape(-1, SNIP_DIM)
        out[name] = snips
    return out


def make_frozen_negatives(snips):
    """Synthesize frozen/static zero-velocity negatives directly from real poses (anti-freeze training & test!)."""
    f0 = snips[:, :FEAT_1F].clone()
    # Zero root_v (4:7), root_w (7:10), limb_v (22:34)
    f0[:, 4:10] = 0.0
    f0[:, 22:34] = 0.0
    return torch.cat((f0, f0, f0), dim=-1)


def make_synthetic_faults(snips):
    """Create targeted kinematic corruptions (flamingo, dropped guard/windup, lingering slow push) for robust separation."""
    B = snips.shape[0]
    dev = snips.device
    s = snips.view(B, 3, FEAT_1F).clone()
    # 1) Flamingo: raise one ankle high (both rel-pelvis z and world ankle z!) while slowing root planar vel
    flam = s.clone()
    flam[:, :, 4:6] *= 0.05
    pick_r = (torch.rand(B, device=dev) < 0.5)
    lift = 0.22 + 0.22 * torch.rand(B, 1, device=dev)
    flam[~pick_r, :, 18] += lift[~pick_r]  # L foot z rel pelvis
    flam[pick_r, :, 21] += lift[pick_r]    # R foot z rel pelvis
    flam[~pick_r, :, 37] += lift[~pick_r]  # L world ankle z
    flam[pick_r, :, 38] += lift[pick_r]    # R world ankle z
    # 2) Dropped guard / behind-chest wind-up: drop hands down or pull behind chest (-0.12..-0.30 m)
    drop = s.clone()
    mode_w = torch.rand(B, device=dev) < 0.5
    drop[mode_w, :, 12] = -0.05 - 0.15 * torch.rand(int(mode_w.sum()), 1, device=dev)   # L hand z down
    drop[mode_w, :, 15] = -0.05 - 0.15 * torch.rand(int(mode_w.sum()), 1, device=dev)   # R hand z down
    drop[~mode_w, :, 10] = -0.10 - 0.20 * torch.rand(int((~mode_w).sum()), 1, device=dev) # L hand behind chest
    drop[~mode_w, :, 13] = -0.10 - 0.20 * torch.rand(int((~mode_w).sum()), 1, device=dev) # R hand behind chest
    # 3) Lingering slow extended push: hand stuck at x=0.48..0.65 with near-zero hand velocity across all 3 frames
    ling = s.clone()
    ling[:, :, 13] = 0.48 + 0.16 * torch.rand(B, 1, device=dev)
    ling[:, :, 25:28] *= 0.08  # R hand vel ~ 0
    ling[:, :, 22:25] *= 0.15
    return flam.reshape(B, SNIP_DIM), drop.reshape(B, SNIP_DIM), ling.reshape(B, SNIP_DIM)


def main():
    from diag_s44_audit import classify_box_h2_curated

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="logs/h2_v2d_ar18/ckpt_002500.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--gp_w", type=float, default=5.0)
    ap.add_argument("--out", default="logs/box_amp_v1.pt")
    a = ap.parse_args()

    t0 = time.time()
    dev = "cuda:0"
    N = 128
    ring = Ring(N, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt)
    ring.reset = lambda i: None
    lang, lk = move_lang.load(a.lang, dev)
    bn = [x.split("/")[-1] for x in ring.scene["red"].body_names]
    head_idx = bn.index(next(b for b in bn if b in ("head_yaw_link", "head_link")))

    buckets, counts, is_tr, is_val = classify_box_h2_curated(ring)
    print("AMP: collecting live-physics curated positives on h2_v2d_ar18 (train & val splits)...", flush=True)
    pos_tr_map = collect_curated_sim_positives(ring, lang, lk, head_idx, buckets, is_tr)
    pos_va_map = collect_curated_sim_positives(ring, lang, lk, head_idx, buckets, is_val)

    active_keys = ["left_punch", "right_punch", "slip_L", "slip_R", "duck", "step_in", "step_back", "circle_L", "circle_R"]
    # Balance positives: 85% active boxing, 15% guard_clean
    def sample_balanced(mp, n_tot):
        weights = {
            "guard_clean": 0.15, "left_punch": 0.18, "right_punch": 0.18,
            "slip_L": 0.09, "slip_R": 0.09, "duck": 0.11,
            "step_in": 0.05, "step_back": 0.05, "circle_L": 0.05, "circle_R": 0.05,
        }
        parts = []
        for k, w in weights.items():
            if k in mp and len(mp[k]) > 0:
                c = max(1, int(n_tot * w))
                idx = torch.randint(len(mp[k]), (c,), device=dev)
                parts.append(mp[k][idx])
        return torch.cat(parts, 0)

    pos_tr = sample_balanced(pos_tr_map, 24000)
    pos_va_active = torch.cat([pos_va_map[k] for k in active_keys if k in pos_va_map], 0)
    pos_va_guard = pos_va_map["guard_clean"]
    pos_va_bal = sample_balanced(pos_va_map, 8000)

    print("AMP: mining live fault rollouts (view3, windup, rand_push)...", flush=True)
    v3_net, _ = load_brain("logs/view3/pilot_0150.pt", dev)
    wu_net, _ = load_brain("logs/windup/pilot_0060.pt", dev)

    # Train negatives (seeds 0, 1) vs held-out test negatives (seeds 10, 11)!
    v3_tr, v3_fl_tr, v3_dr_tr, v3_pu_tr = collect_sim_rollout_snippets(ring, lang, lk, head_idx, "pilot", v3_net, N=N, T=220, seed=0)
    wu_tr, wu_fl_tr, wu_dr_tr, wu_pu_tr = collect_sim_rollout_snippets(ring, lang, lk, head_idx, "pilot", wu_net, N=N, T=220, seed=1)
    rp_tr, _, _, _ = collect_sim_rollout_snippets(ring, lang, lk, head_idx, "rand_push", None, N=N, T=150, seed=2)

    v3_te, v3_fl_te, v3_dr_te, v3_pu_te = collect_sim_rollout_snippets(ring, lang, lk, head_idx, "pilot", v3_net, N=N, T=220, seed=10)
    wu_te, wu_fl_te, wu_dr_te, wu_pu_te = collect_sim_rollout_snippets(ring, lang, lk, head_idx, "pilot", wu_net, N=N, T=220, seed=11)
    rp_te, _, _, _ = collect_sim_rollout_snippets(ring, lang, lk, head_idx, "rand_push", None, N=N, T=150, seed=12)

    # Gather tagged live faults on train & test
    live_flam_tr = torch.cat((v3_tr[v3_fl_tr], wu_tr[wu_fl_tr]), 0)
    live_drop_tr = torch.cat((v3_tr[v3_dr_tr], wu_tr[wu_dr_tr]), 0)
    live_push_tr = torch.cat((v3_tr[v3_pu_tr], wu_tr[wu_pu_tr]), 0)

    live_flam_te = torch.cat((v3_te[v3_fl_te], wu_te[wu_fl_te]), 0)
    live_drop_te = torch.cat((v3_te[v3_dr_te], wu_te[wu_dr_te]), 0)
    live_push_te = torch.cat((v3_te[v3_pu_te], wu_te[wu_pu_te]), 0)
    print(f"Live fault counts train: flam={len(live_flam_tr)}, drop={len(live_drop_tr)}, ling_push={len(live_push_tr)} | "
          f"test: flam={len(live_flam_te)}, drop={len(live_drop_te)}, ling_push={len(live_push_te)}", flush=True)

    # Build negative training pools with live_flam_tr given its OWN dedicated 12% share (not diluted by 4000 syn!)
    syn_fl_tr, syn_dr_tr, syn_pu_tr = make_synthetic_faults(pos_tr[:4000])
    frz_tr = make_frozen_negatives(pos_tr[:6000])
    frz_va = make_frozen_negatives(pos_va_bal[:4000])

    neg_pools = [
        rp_tr,
        frz_tr,
        live_flam_tr if len(live_flam_tr) else syn_fl_tr,
        syn_fl_tr,
        torch.cat((live_drop_tr, syn_dr_tr), 0) if len(live_drop_tr) else syn_dr_tr,
        torch.cat((live_push_tr, syn_pu_tr), 0) if len(live_push_tr) else syn_pu_tr,
    ]
    neg_w = [0.22, 0.18, 0.14, 0.10, 0.20, 0.16]

    disc = BoxAMPDisc(SNIP_DIM, 256).to(dev)
    all_stat = torch.cat((pos_tr, rp_tr[:6000]), 0)
    disc.mean.copy_(all_stat.mean(0))
    disc.std.copy_(all_stat.std(0).clamp(min=0.05))
    opt = torch.optim.AdamW(disc.parameters(), lr=3e-4, weight_decay=1e-4)

    B_half = 512
    for step in range(a.steps):
        pi = torch.randint(len(pos_tr), (B_half,), device=dev)
        xp = pos_tr[pi]
        # Draw balanced negatives
        negs = []
        for npool, nw in zip(neg_pools, neg_w):
            c = max(1, int(B_half * nw))
            negs.append(npool[torch.randint(len(npool), (c,), device=dev)])
        xn = torch.cat(negs, 0)[:B_half]

        # R1 gradient penalty on real positives for smooth, RL-friendly gradients
        xp_req = xp.detach().requires_grad_(True)
        lp = disc.logits(xp_req)
        ln = disc.logits(xn)
        bce = F.binary_cross_entropy_with_logits(lp, torch.ones_like(lp)) + F.binary_cross_entropy_with_logits(ln, torch.zeros_like(ln))
        grad_p = torch.autograd.grad(lp.sum(), xp_req, create_graph=True)[0]
        r1 = grad_p.square().sum(-1).mean()
        loss = bce + 0.5 * a.gp_w * r1

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
        opt.step()

        if (step + 1) % 800 == 0 or step == a.steps - 1:
            with torch.no_grad():
                p_act = float(disc.prob(pos_va_active).mean())
                p_grd = float(disc.prob(pos_va_guard).mean())
                p_frz = float(disc.prob(frz_va).mean())
                print(json.dumps({
                    "step": step + 1, "min": round((time.time() - t0) / 60, 1),
                    "bce": round(bce.item(), 4), "r1": round(r1.item(), 4),
                    "D_active_val": round(p_act, 3), "D_guard_val": round(p_grd, 3), "D_frozen": round(p_frz, 3),
                }), flush=True)

    # LOCKED STAGE 0B GATE EVALUATION (strictly held-out val clips & independent test rollouts!)
    disc.eval()
    with torch.no_grad():
        # Combine held-out real faults + off-manifold test pushes for overall AUC
        fault_te_list = [rp_te[:3000]]
        if len(live_flam_te): fault_te_list.append(live_flam_te[:2000])
        if len(live_drop_te): fault_te_list.append(live_drop_te[:2000])
        if len(live_push_te): fault_te_list.append(live_push_te[:2000])
        neg_te_all = torch.cat(fault_te_list, 0)

        s_pos = disc.prob(pos_va_bal)
        s_neg = disc.prob(neg_te_all)
        auc_all = roc_auc_score_torch(
            torch.cat((torch.ones_like(s_pos), torch.zeros_like(s_neg)), 0),
            torch.cat((s_pos, s_neg), 0),
        )
        # Also compute AUC specifically on live real-pilot fault frames ONLY (excluding rand_push)
        live_fault_only = torch.cat([x for x in (live_flam_te, live_drop_te, live_push_te) if len(x)], 0)
        s_lf = disc.prob(live_fault_only) if len(live_fault_only) else s_neg
        auc_live_faults = roc_auc_score_torch(
            torch.cat((torch.ones_like(s_pos), torch.zeros_like(s_lf)), 0),
            torch.cat((s_pos, s_lf), 0),
        )

        d_active = float(disc.prob(pos_va_active).mean())
        d_guard = float(disc.prob(pos_va_guard).mean())
        d_frozen = float(disc.prob(frz_va).mean())
        d_flam = float(disc.prob(live_flam_te).mean()) if len(live_flam_te) else -1.0
        d_drop = float(disc.prob(live_drop_te).mean()) if len(live_drop_te) else -1.0
        d_push = float(disc.prob(live_push_te).mean()) if len(live_push_te) else -1.0
        d_rand = float(disc.prob(rp_te).mean())
        d_v3_all = float(disc.prob(v3_te).mean())
        d_wu_all = float(disc.prob(wu_te).mean())

        per_cat = {k: round(float(disc.prob(v).mean()), 3) for k, v in pos_va_map.items()}

        bar1_auc = (auc_all >= 0.95)
        bar2_antifreeze = (d_active >= d_guard - 0.02) and (d_frozen <= 0.35)
        bar3_fault_sep = (d_active >= 0.75) and (d_flam <= 0.25) and (d_drop <= 0.25) and (d_push <= 0.35)
        all_pass = bar1_auc and bar2_antifreeze and bar3_fault_sep

    rep = {
        "amp_ckpt": a.out,
        "train_min": round((time.time() - t0) / 60, 1),
        "heldout_auc_all": round(auc_all, 4),
        "heldout_auc_live_pilot_faults": round(auc_live_faults, 4),
        "D_active_val": round(d_active, 4),
        "D_guard_val": round(d_guard, 4),
        "D_frozen_zero_vel": round(d_frozen, 4),
        "D_live_flamingo": round(d_flam, 4),
        "D_live_drop_or_windup": round(d_drop, 4),
        "D_live_lingering_push": round(d_push, 4),
        "D_rand_push": round(d_rand, 4),
        "D_view3_all_frames": round(d_v3_all, 4),
        "D_windup_all_frames": round(d_wu_all, 4),
        "per_category_val_D": per_cat,
        "bar1_auc_ge_095": bar1_auc,
        "bar2_antifreeze": bar2_antifreeze,
        "bar3_fault_sep": bar3_fault_sep,
        "AMP_STAGE0_PASS": all_pass,
    }
    torch.save({"net": disc.state_dict(), "din": SNIP_DIM, "d": 256, "report": rep}, a.out)
    print("AMP_GATE_JSON:", json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
