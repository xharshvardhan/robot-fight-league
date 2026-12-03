"""Experiment 2: Named Move Book (move-conditioned 0.4 s Chunk CVAE on data/box_h2).

Auto-labels 0.4 s windows via label_moves.py, keeps active moves with >= min_frames,
trains a real-chunk 16-move classifier (frozen) and a move-conditioned CVAE with:
  - 128-d move embedding + pre-onset z_in shift (so chunks launch moves directly from guard)
  - 50/50 class-balanced / active batch sampling (dropping frozen frames)
  - Guard-start prior-mean obedience loss (prior_mean(z_guard, m) must execute move m cleanly
    with smooth tick-0 seam continuity)
Evaluates zero-RL move execution (u = prior_mean, push = 0) + 3 chained combos on held-out starts,
and writes a showcase film.
"""
import argparse
import json
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Steady
from label_moves import MOVES, MOVES_22, MOVE_ID, MOVE_ID_22, PUNCH_IDS, audit_against_filenames, classify_windows, label_motion_lib
from move_lang import Z
from ring import FALL_Z, SIZE, Ring

H, EXEC, DU = 20, 5, 16


def mlp(i, o, w=512):
    return nn.Sequential(nn.Linear(i, w), nn.ELU(), nn.Linear(w, w), nn.ELU(), nn.Linear(w, o))


class SkillVocab(nn.Module):
    def __init__(self, v: int, dz: int = Z, du: int = DU, h: int = H, w: int = 512, dm: int = 128, gmm: int = 1):
        super().__init__()
        self.v, self.dz, self.du, self.h, self.dm, self.gmm = v, dz, du, h, dm, gmm
        self.emb_m = nn.Linear(v, dm)
        dc = dz + dm
        self.post = mlp(dc + dz * h, 2 * du, w)
        self.prior = mlp(dc, 2 * du if gmm == 1 else gmm * (1 + 2 * du), w)
        self.dec = mlp(dc + du, dz * h, w)

    def _cond(self, z: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        mh = F.one_hot(m.long(), self.v).float() if m.dim() == 1 else m.float()
        return torch.cat((z, F.elu(self.emb_m(mh))), -1)

    def q(self, z: torch.Tensor, m: torch.Tensor, fut: torch.Tensor):
        c = self._cond(z, m)
        return self.post(torch.cat((c, fut.flatten(1)), -1)).chunk(2, -1)

    def p_gmm(self, z: torch.Tensor, m: torch.Tensor):
        raw = self.prior(self._cond(z, m))
        if self.gmm == 1:
            mu, ls = raw.chunk(2, -1)
            return torch.zeros(len(z), 1, device=z.device), mu[:, None], ls.clamp(min=math.log(0.1))[:, None]
        logits = raw[:, :self.gmm]
        mu, ls = raw[:, self.gmm:].view(-1, self.gmm, 2 * self.du).chunk(2, -1)
        return logits, mu, ls.clamp(min=math.log(0.1))

    def p(self, z: torch.Tensor, m: torch.Tensor):
        if self.gmm == 1:
            mu, ls = self.prior(self._cond(z, m)).chunk(2, -1)
            return mu, ls.clamp(min=math.log(0.1))
        logits, mu, ls = self.p_gmm(z, m)
        k = logits.argmax(-1)
        idx = torch.arange(len(z), device=z.device)
        return mu[idx, k], ls[idx, k]

    def chunk(self, z: torch.Tensor, m: torch.Tensor, u: torch.Tensor):
        c = self._cond(z, m)
        return F.normalize(self.dec(torch.cat((c, u), -1)).view(-1, self.h, self.dz), dim=-1)


def load_skill_vocab(path: str, dev: str):
    ck = torch.load(path, map_location=dev)
    if ck.get("kind") == "flow":
        from skill_flow import load_skill_flow
        return load_skill_flow(ck, dev)
    if ck.get("kind") == "ar":
        from skill_ar import load_skill_ar
        return load_skill_ar(ck, dev)
    sk = SkillVocab(len(ck["active_moves"]), dz=ck.get("Z", Z), du=ck.get("DU", DU), h=ck.get("H", H), dm=ck.get("DM", 128), gmm=ck.get("GMM", 1)).to(dev)
    sk.load_state_dict(ck["net"])
    sk.eval()
    return sk, ck


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--motion_dir", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--beta", type=float, default=0.005)
    ap.add_argument("--obey", type=float, default=0.05, help="guard-start prior-mean move obedience loss weight")
    ap.add_argument("--zdrop", type=float, default=0.35, help="prob of pre-onset / noisy z_now during CVAE training")
    ap.add_argument("--nn_guard", action="store_true", help="match each guard z_g to top-3 cosine-nearest stance onsets of move m instead of random pairing")
    ap.add_argument("--real_guard", action="store_true", help="replace synthetic static-guard z-blending with real natural guard->move transitions from data/box_h2")
    ap.add_argument("--hybrid_guard", action="store_true", help="use real natural guard->move transitions for non-punch moves (footwork/dodges) and --nn_guard targets for punches")
    ap.add_argument("--gmm", type=int, default=1, help="number of Gaussian mixture components in prior p(u|z,m) (1=unimodal, 4=multi-choice phase prior)")
    ap.add_argument("--peak_align", action="store_true", help="shift punch onset frames so peak forward extension lands at tick ~8-9 (0.16-0.18s), inside strike_hold=2")
    ap.add_argument("--curated", action="store_true", help="Session 36 wave-free, fast-retracting, low-body & high-amplitude footwork/slip curation + precomputed NN")
    ap.add_argument("--finetune_punches_from", default="", help="Session 37 conservative punch-only fine-tune initialized from existing skill book (locks non-punches to teacher!)")
    ap.add_argument("--finetune_footwork_from", default="", help="Session 40 conservative footwork-only fine-tune initialized from existing skill book (locks guard/punches/dodges to teacher!)")
    ap.add_argument("--bench_compare", default="", help="optional baseline skill book (e.g. logs/skill_v4.pt) for F1/F2/F3 + 9s stability Stage 0 gate")
    ap.add_argument("--extended", action="store_true", help="use expanded 22-move vocabulary (+pivots, pull_back, high_shell, feint_jab, level_feint)")
    ap.add_argument("--min_frames", type=int, default=800)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--out", default="logs/skill_v1.pt")
    ap.add_argument("--film", default="")
    a = ap.parse_args()

    dev, N = "cuda:0", a.envs
    ring = Ring(N, a.ckpt, a.motion_dir, dev)
    lang, lk = move_lang.load(a.lang, dev)
    m = ring.motion
    ring.reset = lambda i: None
    ids = torch.arange(N, device=dev)

    if not a.steps:
        ck0 = torch.load(a.out, map_location=dev)
        use_ext = bool(a.extended or ck0.get("extended", False))
    else:
        ck0 = None
        use_ext = bool(a.extended)
    moves_all = MOVES_22 if use_ext else MOVES
    move_id_all = MOVE_ID_22 if use_ext else MOVE_ID

    with torch.no_grad():
        allf = torch.arange(m.root_p.shape[0], device=dev)
        zs = torch.cat([lang.write(move_lang.commands(m, x, lk["G"])) for x in allf.split(8192)])
        tr = ring.graph["track"][:, :2, :2]
        fast = ((tr[:, 1] - tr[:, 0]).norm(dim=-1).amax(-1) / 0.1 > 3.0).float()
        raw_labels = label_motion_lib(m, ring.limbs, h=H, extended=use_ext)

    audit = audit_against_filenames(m, raw_labels, moves=moves_all)
    if a.steps:
        active_moves = [nm for nm in moves_all if audit["counts"][nm] >= a.min_frames and audit["train_counts"][nm] >= 100]
        if "bounce_guard" not in active_moves and audit["train_counts"]["bounce_guard"] >= 100:
            active_moves.insert(0, "bounce_guard")
    else:
        active_moves = ck0["active_moves"]

    V = len(active_moves)
    guard_id = active_moves.index("bounce_guard") if "bounce_guard" in active_moves else 0
    raw_to_act = torch.full((len(moves_all),), -1, dtype=torch.long, device=dev)
    act_to_raw = [move_id_all[nm] for nm in active_moves]
    for ai, ri in enumerate(act_to_raw):
        raw_to_act[ri] = ai

    act_labels = torch.where(raw_labels >= 0, raw_to_act[raw_labels.clamp(min=0)], torch.full_like(raw_labels, -1))
    left = m.clip_end[m.clip_id] - allf
    cstart = m.clip_start[m.clip_id]
    held = m.clip_id % 10 == 0
    valid = (left > H + 1) & (act_labels >= 0)
    train_f = allf[valid & ~held]
    held_f = allf[valid & held]
    by_move = [allf[valid & ~held & (act_labels == k)] for k in range(V)]
    # Onset frames: first frames entering move k (act_labels[f]==k and act_labels[f-5]!=k)
    prev5 = torch.maximum(allf - 5, cstart)
    is_onset = (act_labels >= 0) & (act_labels != act_labels[prev5])
    is_real_guard_launch = is_onset & (act_labels[prev5] == guard_id)
    onset_by_move = []
    real_guard_by_move = []
    onset_zs = []
    from ring import _heading, _yaw
    ar_p = torch.arange(H + 1, device=dev)
    for k in range(V):
        op = allf[valid & ~held & (act_labels == k) & is_onset]
        pool = op if len(op) >= 50 else by_move[k]
        if a.curated and len(pool) > 0:
            nm = active_moves[k]
            win_c = pool[:, None] + ar_p[None, :]
            rp_c, rR_c = m.root_p[win_c], m.root_R[win_c]
            lp_c = m.body_p[win_c][:, :, ring.limbs]
            Ht_c = _yaw(_heading(rR_c[:, 0])).transpose(-1, -2)
            pr_c = mv3(Ht_c[:, None], rp_c - rp_c[:, :1])
            hp_c = mv3(Ht_c[:, None, None], lp_c[:, :, :2] - rp_c[:, :, None])
            hv_c = (hp_c[:, 1:] - hp_c[:, :-1]) * 50.0
            hz_c = rp_c[:, :, 2] + 0.635  # exact H2 head_yaw_link height above pelvis
            wr_h = lp_c[:, :, :2, 2] - hz_c[:, :, None]
            if act_to_raw[k] in PUNCH_IDS:
                hi = 0 if nm.startswith(("jab", "lead")) else 1
                gi = 1 - hi
                spd_c = hv_c[:, :, hi].norm(dim=-1).amax(1)
                ext_c = hp_c[:, :, hi, 0].amax(1) - hp_c[:, 0, hi, 0]
                tp_c = hp_c[:, :, hi, 0].argmax(1)
                ret_c = (hp_c[:, :, hi, 0].amax(1) - hp_c[:, -1, hi, 0]) >= 0.35 * ext_c.clamp(min=0.10)
                hi_cap = -0.095 if a.finetune_punches_from else -0.05
                gi_cap = -0.10 if a.finetune_punches_from else -0.11
                nw_c = (wr_h[:, :, hi].amax(1) <= hi_cap) & (wr_h[:, :, gi].amax(1) <= gi_cap)
                if nm.endswith("_body"):
                    nw_c = nw_c & (hp_c[:, :, hi, 2].amax(1) <= (0.39 if a.finetune_punches_from else 0.42))
                sthr_c = torch.quantile(spd_c, 0.35) if len(spd_c) > 32 else 0.0
                cand_c = nw_c & (spd_c >= sthr_c) & ret_c & (tp_c <= 14)
                if int(cand_c.sum()) < 100:
                    cand_c = nw_c & (spd_c >= sthr_c) & ret_c
                if int(cand_c.sum()) < 80:
                    cand_c = nw_c & (spd_c >= sthr_c)
                if int(cand_c.sum()) < 50:
                    cand_c = nw_c
                if int(cand_c.sum()) >= 30:
                    pool = pool[cand_c]
            elif nm in ("step_in", "step_back", "circle_left", "circle_right"):
                az_c = lp_c[:, :, 2:, 2].amax((1, 2))
                lft_c = az_c > 0.08 * SIZE
                if nm == "step_in":
                    amp_c = pr_c[:, -1, 0] >= 0.22
                elif nm == "step_back":
                    amp_c = pr_c[:, -1, 0] <= -0.22
                elif nm == "circle_left":
                    amp_c = pr_c[:, -1, 1] >= 0.22
                else:
                    amp_c = pr_c[:, -1, 1] <= -0.22
                cand_c = amp_c & lft_c
                if int(cand_c.sum()) < 200:
                    cand_c = amp_c
                if int(cand_c.sum()) >= 80:
                    pool = pool[cand_c]
            elif nm in ("slip_left", "slip_right", "duck_weave"):
                hw_c = rp_c + 0.6 * SIZE * rR_c[:, :, :, 2]
                hr_c = mv3(Ht_c[:, None], hw_c - hw_c[:, :1])
                if nm == "slip_left":
                    amp_c = hr_c[:, :, 1].amax(1) >= 0.19
                elif nm == "slip_right":
                    amp_c = hr_c[:, :, 1].amin(1) <= -0.19
                else:
                    # Keep clean moderate boxing ducks (-16..-30 cm), exclude extreme collapse crouches!
                    hdz_c = hr_c[:, :, 2].amin(1)
                    amp_c = (hdz_c <= -0.16) & (hdz_c >= -0.32)
                if int(amp_c.sum()) >= 120:
                    pool = pool[amp_c]
            elif nm == "bounce_guard":
                nw_c = wr_h.amax((1, 2)) <= -0.05
                if int(nw_c.sum()) >= 200:
                    pool = pool[nw_c]
        if a.peak_align and act_to_raw[k] in PUNCH_IDS and len(pool) > 0:
            hi = 0 if active_moves[k].startswith(("jab", "lead")) else 1
            win_p = pool[:, None] + ar_p[None, :]
            rp_p, rR_p = m.root_p[win_p], m.root_R[win_p]
            hp_p = m.body_p[win_p][:, :, ring.limbs[:2]]
            Ht_p = _yaw(_heading(rR_p[:, 0])).transpose(-1, -2)
            hx_p = mv3(Ht_p[:, None, None], hp_p - rp_p[:, :, None])[:, :, hi, 0]
            tp_x = hx_p.argmax(1)
            shift = (tp_x - 8).clamp(min=0, max=8)
            pool = torch.minimum(pool + shift, m.clip_end[m.clip_id[pool]] - H - 2)
        if len(pool) > 4096:
            pool = pool[torch.randperm(len(pool), device=dev)[:4096]]
        onset_by_move.append(pool)
        onset_zs.append(zs[pool])
        rg = allf[valid & ~held & (act_labels == k) & is_real_guard_launch]
        real_guard_by_move.append(rg if len(rg) >= 50 else pool)
    # Precompute fast NN tables for --curated (70% guard + 30% any upright fighting pose -> top-2 curated onset!)
    cur_start_zs, cur_nn_top2 = None, None
    if a.curated:
        gp_c = onset_by_move[guard_id]
        ap_c = train_f[torch.randperm(len(train_f), device=dev)[:min(4096, len(train_f))]]
        st_idx = torch.cat((gp_c, ap_c), 0)
        cur_start_zs = zs[st_idx]
        cur_nn_top2 = []
        for k in range(V):
            sim_k = cur_start_zs @ onset_zs[k].T
            cur_nn_top2.append(sim_k.topk(min(2, len(onset_zs[k])), dim=-1).indices)
    print(json.dumps({"active_count": V, "active_moves": active_moves, "train_active_frames": len(train_f), "held_active_frames": len(held_f),
                      "nn_guard": a.nn_guard, "real_guard": a.real_guard, "hybrid_guard": a.hybrid_guard, "gmm": a.gmm, "peak_align": a.peak_align,
                      "onset_counts": {active_moves[k]: len(onset_by_move[k]) for k in range(V)},
                      "real_guard_counts": {active_moves[k]: len(real_guard_by_move[k]) for k in range(V)}, "counts": audit["counts"]}), flush=True)

    sk = SkillVocab(V, gmm=a.gmm if a.steps else ck0.get("GMM", 1)).to(dev)
    ar = torch.arange(1, H + 1, device=dev)
    blend_a = torch.tensor([0.30, 0.65, 0.90] + [1.0] * (H - 3), device=dev)[None, :, None]  # [1, H, 1]

    def sample_frames(B: int = 4096, use_onset: bool = False):
        b_bal = B // 2
        b_uni = B - b_bal
        mc = torch.randint(0, V, (b_bal,), device=dev)
        f_bal = torch.empty(b_bal, dtype=torch.long, device=dev)
        src = onset_by_move if use_onset else by_move
        for k in range(V):
            sel = mc == k
            if sel.any():
                pool = src[k]
                f_bal[sel] = pool[torch.randint(len(pool), (int(sel.sum().item()),), device=dev)]
        f_uni = train_f[torch.randint(len(train_f), (b_uni,), device=dev)]
        return torch.cat((f_bal, f_uni), 0)

    def sample_batch(B: int = 4096):
        # 50% native clip continuation (exact mid-move smoothness + replay_q ceiling)
        # 50% guard-launch transitions: real guard z_g -> smoothly blended full-amplitude onset chunk of move m
        B_nat = B // 2
        B_grd = B - B_nat
        f_nat = sample_frames(B_nat, use_onset=False)
        z_nat = zs[f_nat]
        m_nat = act_labels[f_nat]
        fut_nat = zs[f_nat[:, None] + ar]
        w_nat = 1 + 3 * fast[f_nat[:, None] + ar]

        if a.curated:
            ft_mode = "footwork" if a.finetune_footwork_from else ("punches" if a.finetune_punches_from else "")
            if ft_mode:
                # Strictly curated target-subset onsets only; anchored moves span full by_move for full recovery distillation.
                mc_nat = torch.randint(0, V, (B_nat,), device=dev)
                f_nat = torch.empty(B_nat, dtype=torch.long, device=dev)
                for k in range(V):
                    sel = mc_nat == k
                    if sel.any():
                        is_tgt_k = (active_moves[k] in ("step_in", "step_back", "circle_left", "circle_right")) if ft_mode == "footwork" else (act_to_raw[k] in PUNCH_IDS)
                        pool = onset_by_move[k] if is_tgt_k else by_move[k]
                        f_nat[sel] = pool[torch.randint(len(pool), (int(sel.sum().item()),), device=dev)]
                z_nat = zs[f_nat]
                m_nat = mc_nat
                fut_nat = zs[f_nat[:, None] + ar]
                w_nat = 1 + 1.5 * fast[f_nat[:, None] + ar]
            else:
                # 50% native curated (75% onset + 25% general) + 50% precomputed stance-matched transition from guard/active state
                f_nat = sample_frames(B_nat, use_onset=True)
                z_nat = zs[f_nat]
                m_nat = act_labels[f_nat]
                fut_nat = zs[f_nat[:, None] + ar]
                w_nat = 1 + 3 * fast[f_nat[:, None] + ar]
            n_g_sz = len(onset_by_move[guard_id])
            n_tot_sz = len(cur_start_zs)
            n_from_g = int(B_grd * 0.72)
            s_idx = torch.cat((
                torch.randint(n_g_sz, (n_from_g,), device=dev),
                torch.randint(n_g_sz, n_tot_sz, (B_grd - n_from_g,), device=dev),
            ), 0)
            z_g = cur_start_zs[s_idx]
            mc_g = torch.randint(0, V, (B_grd,), device=dev)
            f_on = torch.empty(B_grd, dtype=torch.long, device=dev)
            for k in range(V):
                sel = mc_g == k
                if sel.any():
                    t2 = cur_nn_top2[k][s_idx[sel]]
                    pk = torch.randint(t2.shape[1], (t2.shape[0], 1), device=dev)
                    f_on[sel] = onset_by_move[k][t2.gather(1, pk).squeeze(1)]
            fut_raw = zs[f_on[:, None] + ar]
            fut_g = F.normalize((1.0 - blend_a) * z_g[:, None] + blend_a * fut_raw, dim=-1)
            w_g = 1 + (1.5 if ft_mode else 3.0) * fast[f_on[:, None] + ar]
        elif a.hybrid_guard:
            # Hybrid: real natural guard->move transitions for non-punch moves (footwork/dodges), --nn_guard for punches
            g_pool = by_move[guard_id]
            z_g = zs[g_pool[torch.randint(len(g_pool), (B_grd,), device=dev)]]
            mc_g = torch.randint(0, V, (B_grd,), device=dev)
            fut_g = torch.empty((B_grd, H, Z), device=dev)
            w_g = torch.empty((B_grd, H), device=dev)
            for k in range(V):
                sel = mc_g == k
                if not sel.any():
                    continue
                if act_to_raw[k] in PUNCH_IDS:
                    pool = onset_by_move[k]
                    sim = z_g[sel] @ onset_zs[k].T
                    topk = sim.topk(min(3, len(pool)), dim=-1).indices
                    pick = torch.randint(topk.shape[1], (topk.shape[0], 1), device=dev)
                    f_on = pool[topk.gather(1, pick).squeeze(1)]
                    fut_raw = zs[f_on[:, None] + ar]
                    fut_g[sel] = F.normalize((1.0 - blend_a) * z_g[sel, None] + blend_a * fut_raw, dim=-1)
                    w_g[sel] = 1 + 3 * fast[f_on[:, None] + ar]
                else:
                    pool = real_guard_by_move[k]
                    f_rg = pool[torch.randint(len(pool), (int(sel.sum().item()),), device=dev)]
                    z_g[sel] = zs[f_rg]
                    fut_g[sel] = zs[f_rg[:, None] + ar]
                    w_g[sel] = 1 + 3 * fast[f_rg[:, None] + ar]
        elif a.real_guard:
            # 50% real un-blended natural guard->move transitions (zero synthetic static-guard z-splice!)
            mc_g = torch.randint(0, V, (B_grd,), device=dev)
            f_rg = torch.empty(B_grd, dtype=torch.long, device=dev)
            for k in range(V):
                sel = mc_g == k
                if sel.any():
                    pool = real_guard_by_move[k]
                    f_rg[sel] = pool[torch.randint(len(pool), (int(sel.sum().item()),), device=dev)]
            z_g = zs[f_rg]
            fut_g = zs[f_rg[:, None] + ar]
            w_g = 1 + 3 * fast[f_rg[:, None] + ar]
        else:
            g_pool = by_move[guard_id]
            z_g = zs[g_pool[torch.randint(len(g_pool), (B_grd,), device=dev)]]
            mc_g = torch.randint(0, V, (B_grd,), device=dev)
            f_on = torch.empty(B_grd, dtype=torch.long, device=dev)
            for k in range(V):
                sel = mc_g == k
                if sel.any():
                    pool = onset_by_move[k]
                    if a.nn_guard:
                        # Stance-matched nearest-neighbor onset: pick randomly among top-3 cosine-closest onsets to z_g
                        sim = z_g[sel] @ onset_zs[k].T  # [B_k, M_k]
                        topk = sim.topk(min(3, len(pool)), dim=-1).indices
                        pick = torch.randint(topk.shape[1], (topk.shape[0], 1), device=dev)
                        f_on[sel] = pool[topk.gather(1, pick).squeeze(1)]
                    else:
                        f_on[sel] = pool[torch.randint(len(pool), (int(sel.sum().item()),), device=dev)]
            fut_raw = zs[f_on[:, None] + ar]
            fut_g = F.normalize((1.0 - blend_a) * z_g[:, None] + blend_a * fut_raw, dim=-1)
            w_g = 1 + 3 * fast[f_on[:, None] + ar]

        z_in = torch.cat((z_nat, z_g), 0)
        mc = torch.cat((m_nat, mc_g), 0)
        fut = torch.cat((fut_nat, fut_g), 0)
        w = torch.cat((w_nat, w_g), 0)
        return z_in, z_in, mc, fut, w

    if a.steps:
        # Step A: Train a fast frozen 16-move chunk classifier on real data/box_h2 chunks
        ft_src_path = a.finetune_footwork_from or a.finetune_punches_from
        ft_is_fw = bool(a.finetune_footwork_from)
        clf = mlp(Z * H, V, 512).to(dev)
        copt = torch.optim.AdamW(clf.parameters(), 5e-4)
        for cstep in range(4000):
            if ft_src_path and a.curated:
                mc_c = torch.randint(0, V, (4096,), device=dev)
                f = torch.empty(4096, dtype=torch.long, device=dev)
                for k in range(V):
                    sel = mc_c == k
                    if sel.any():
                        use_cur = (active_moves[k] in ("step_in", "step_back", "circle_left", "circle_right")) if ft_is_fw else (act_to_raw[k] in PUNCH_IDS)
                        pool = onset_by_move[k] if use_cur else by_move[k]
                        f[sel] = pool[torch.randint(len(pool), (int(sel.sum().item()),), device=dev)]
                closs = F.cross_entropy(clf(zs[f[:, None] + ar].flatten(1)), mc_c)
            else:
                f = sample_frames(4096)
                closs = F.cross_entropy(clf(zs[f[:, None] + ar].flatten(1)), act_labels[f])
            copt.zero_grad()
            closs.backward()
            copt.step()
        clf.eval().requires_grad_(False)
        with torch.no_grad():
            hf_c = held_f[torch.randint(len(held_f), (min(16384, len(held_f)),), device=dev)]
            logits_h = clf(zs[hf_c[:, None] + ar].flatten(1))
            y_h = act_labels[hf_c]
            c_acc1 = (logits_h.argmax(-1) == y_h).float().mean().item()
            c_acc3 = (logits_h.topk(min(3, V), -1).indices == y_h[:, None]).any(-1).float().mean().item()
            per_c = {active_moves[k]: round((logits_h.argmax(-1)[y_h == k] == k).float().mean().item(), 3) for k in range(V) if (y_h == k).any()}
        print(json.dumps({"clf_held_acc1": round(c_acc1, 3), "clf_held_acc3": round(c_acc3, 3), "clf_per_move": per_c}), flush=True)

        # Step B: Train SkillVocab with real-clip CVAE loss + guard-start prior-mean obedience
        import copy
        sk_ref = None
        if ft_is_fw:
            is_ft_act = torch.tensor([nm in ("step_in", "step_back", "circle_left", "circle_right") for nm in active_moves], dtype=torch.bool, device=dev)
        else:
            is_ft_act = torch.tensor([act_to_raw[k] in PUNCH_IDS for k in range(V)], dtype=torch.bool, device=dev)
        if ft_src_path:
            ck_ft = torch.load(ft_src_path, map_location=dev)
            sk.load_state_dict(ck_ft["net"])
            sk_ref = copy.deepcopy(sk).eval().requires_grad_(False)
            opt = torch.optim.AdamW(sk.parameters(), 1e-4)
        else:
            opt = torch.optim.AdamW(sk.parameters(), 3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
        guard_pool = by_move[guard_id]
        with torch.no_grad():
            _, z0, _, fut, _ = sample_batch(32768)
            stay = (fut - z0[:, None]).square().sum(-1).mean().item()
            dstay = torch.diff(torch.cat((z0[:, None], fut), 1), dim=1).square().sum(-1).mean().item()
        for step in range(a.steps):
            z_in, z0, mc, fut, w = sample_batch(4096)
            mq, lq = sk.q(z_in, mc, fut)
            if sk.gmm == 1:
                mp, lp = sk.p(z_in, mc)
                out = sk.chunk(z_in, mc, mq + lq.exp() * torch.randn_like(mq))
                kl_term = (lp - lq + ((2 * lq).exp() + (mq - mp).square()) / (2 * (2 * lp).exp()) - 0.5).mean(0).clamp(min=0.1).sum()
                gmm_ent = 0.0
            else:
                lq_c = lq.clamp(min=math.log(0.05), max=2.0)
                u_q = mq + lq_c.exp() * torch.randn_like(mq)
                out = sk.chunk(z_in, mc, u_q)
                plogits, pmu, pls = sk.p_gmm(z_in, mc)
                log_q = -0.5 * (((u_q - mq) / lq_c.exp()).square() + 2 * lq_c + math.log(2 * math.pi)).sum(-1)
                log_p_k = -0.5 * (((u_q[:, None] - pmu) / pls.exp()).square() + 2 * pls + math.log(2 * math.pi)).sum(-1)
                log_pi = F.log_softmax(plogits, dim=-1)
                log_p = torch.logsumexp(log_pi + log_p_k, dim=-1)
                kl_term = (log_q - log_p).mean().clamp(min=0.1 * DU)
                gmm_ent = float(-(log_pi.exp() * log_pi).sum(-1).mean().item())
            if sk_ref is not None:
                is_p = is_ft_act[mc]
                is_np = ~is_p
                pf = is_p.float()
                npf = is_np.float()
                rec = ((w * (out - fut).square().sum(-1)).mean(-1) * pf).sum() / pf.sum().clamp(min=1.0) / stay
                dif = (((torch.diff(torch.cat((z0[:, None], out), 1), dim=1) - torch.diff(torch.cat((z0[:, None], fut), 1), dim=1)).square().sum(-1)).mean(-1) * pf).sum() / pf.sum().clamp(min=1.0) / dstay
                with torch.no_grad():
                    mp_r, lp_r = sk_ref.p(z_in, mc)
                    mq_r, lq_r = sk_ref.q(z_in, mc, fut)
                    out_pr_r = sk_ref.chunk(z_in, mc, mp_r)
                    out_q_r = sk_ref.chunk(z_in, mc, mq_r)
                out_pr = sk.chunk(z_in, mc, mp)
                out_q_det = sk.chunk(z_in, mc, mq)
                distill_np = (
                    3.0 * (((out_pr - out_pr_r).square().sum(-1).mean(-1) * npf).sum() / npf.sum().clamp(min=1.0) / stay)
                    + 2.0 * (((out_q_det - out_q_r).square().sum(-1).mean(-1) * npf).sum() / npf.sum().clamp(min=1.0) / stay)
                    + 1.0 * ((((mp - mp_r).square() + (lp - lp_r).square()).mean(-1) * npf).sum() / npf.sum().clamp(min=1.0))
                    + 0.5 * ((((mq - mq_r).square() + (lq - lq_r).square()).mean(-1) * npf).sum() / npf.sum().clamp(min=1.0))
                )
                # Direct prior-mean supervision on curated target moves + seam & velocity smoothness cap
                rec_pr = ((w * (out_pr - fut).square().sum(-1)).mean(-1) * pf).sum() / pf.sum().clamp(min=1.0) / stay
                dif_pr = (((torch.diff(torch.cat((z0[:, None], out_pr), 1), dim=1) - torch.diff(torch.cat((z0[:, None], fut), 1), dim=1)).square().sum(-1)).mean(-1) * pf).sum() / pf.sum().clamp(min=1.0) / dstay
                anc_p = (((mp - mp_r).square().mean(-1) * pf).sum() / pf.sum().clamp(min=1.0))
                out_vel_p = torch.diff(torch.cat((z0[:, None], out), 1), dim=1).square().sum(-1).mean(-1) / dstay
                out_vel_pr = torch.diff(torch.cat((z0[:, None], out_pr), 1), dim=1).square().sum(-1).mean(-1) / dstay
                seam_p = (((out_pr[:, 0] - z0).square().sum(-1) / dstay) * pf).sum() / pf.sum().clamp(min=1.0)
                vel_cap = 0.72 if ft_is_fw else 0.78
                sm_w = 0.90 if ft_is_fw else 0.85
                smooth_p = (((out_vel_p - vel_cap).clamp(min=0.0) + (out_vel_pr - vel_cap).clamp(min=0.0)) * pf).sum() / pf.sum().clamp(min=1.0)
                loss = rec + 0.5 * dif + 0.7 * rec_pr + 0.35 * dif_pr + a.beta * kl_term + distill_np + 0.05 * anc_p + 0.30 * seam_p + sm_w * smooth_p
            else:
                rec = (w * (out - fut).square().sum(-1)).mean() / stay
                dif = (torch.diff(torch.cat((z0[:, None], out), 1), dim=1) - torch.diff(torch.cat((z0[:, None], fut), 1), dim=1)).square().sum(-1).mean() / dstay
                loss = rec + 0.5 * dif + a.beta * min(1.0, step / max(1.0, 0.3 * a.steps)) * kl_term

            # Guard-start obedience: starting from any guard z_g, prior_mean(z_g, m) must throw move m smoothly
            obey_val = 0.0
            if a.obey > 0 and (step >= 1500 or sk_ref is not None):
                ramp = 1.0 if sk_ref is not None else min(1.0, (step - 1500) / 4500.0)
                Bg = 1024
                z_g = zs[guard_pool[torch.randint(len(guard_pool), (Bg,), device=dev)]]
                if sk_ref is not None:
                    ft_ids = is_ft_act.nonzero(as_tuple=False).squeeze(-1)
                    mc_g = ft_ids[torch.randint(len(ft_ids), (Bg,), device=dev)]
                else:
                    mc_g = torch.randint(0, V, (Bg,), device=dev)
                mp_g, _ = sk.p(z_g, mc_g)
                out_g = sk.chunk(z_g, mc_g, mp_g)
                obey = F.cross_entropy(clf(out_g.flatten(1)), mc_g)
                seam = (out_g[:, 0] - z_g).square().sum(-1).mean() / dstay
                smooth_g = ((torch.diff(out_g, dim=1).square().sum(-1).mean() / dstay) - (0.85 if ft_is_fw else 1.2)).clamp(min=0.0)
                loss = loss + ramp * (a.obey * obey + 0.15 * seam + 0.25 * smooth_g)
                obey_val = obey.item()

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(sk.parameters(), 2.0)
            opt.step()
            sched.step()
            if step % 3000 == 0 or step == a.steps - 1:
                with torch.no_grad():
                    hf = held_f[torch.randint(len(held_f), (min(8192, len(held_f)),), device=dev)]
                    hz0, hmc, hfut = zs[hf], act_labels[hf], zs[hf[:, None] + ar]
                    e_post = (sk.chunk(hz0, hmc, sk.q(hz0, hmc, hfut)[0]) - hfut).square().sum(-1).mean().item() / stay
                    e_prior = (sk.chunk(hz0, hmc, sk.p(hz0, hmc)[0]) - hfut).square().sum(-1).mean().item() / stay
                    # Guard-start classifier obedience accuracy
                    zg_t = zs[guard_pool[torch.randint(len(guard_pool), (2048,), device=dev)]]
                    mg_t = torch.randint(0, V, (2048,), device=dev)
                    og_t = sk.chunk(zg_t, mg_t, sk.p(zg_t, mg_t)[0])
                    obey_acc = (clf(og_t.flatten(1)).argmax(-1) == mg_t).float().mean().item()
                print(json.dumps({"step": step, "rec": round(rec.item(), 4), "dif": round(dif.item(), 4), "kl_nats": round(kl_term.item(), 2),
                                  "gmm_ent": round(gmm_ent, 3), "held_post": round(e_post, 4), "held_prior": round(e_prior, 4),
                                  "obey_loss": round(obey_val, 3), "guard_obey_acc": round(obey_acc, 3)}), flush=True)
        torch.save({"net": sk.state_dict(), "H": H, "DU": DU, "Z": Z, "DM": sk.dm, "GMM": sk.gmm, "extended": use_ext, "active_moves": active_moves, "act_to_raw": act_to_raw}, a.out)
    else:
        sk.load_state_dict(torch.load(a.out, map_location=dev)["net"])
    sk.eval()

    # ---------------------------------------------------------------- zero-RL body evaluation on held-out starts
    def place(s, g, x):
        ring._anchor(s, ids, g, torch.tensor([[x, 0.0]], device=dev).expand(N, -1), torch.zeros(N, device=dev))
        p, R, v, w, q, qd = m.ref_state(g)
        e = ring.scene[s]
        e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
        e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
        e.write_joint_position_to_sim(q)
        e.write_joint_velocity_to_sim(qd)
        e.set_joint_position_target(q)
        ring.a_prev[s][:] = 0.0

    guard_raw = MOVE_ID["bounce_guard"]
    start_pool = allf[held & (left > 120) & (m.root_p[:, 2] > 0.65 * SIZE) & (act_labels >= 0)]
    if len(start_pool) < N:
        start_pool = allf[held & (left > 120) & (m.root_p[:, 2] > 0.65 * SIZE)]
    torch.manual_seed(0)
    g0 = start_pool[torch.randint(len(start_pool), (N,), device=dev)]

    @torch.no_grad()
    def eval_schedule(schedule, check_slices, record_n: int = 0, replan: int = H):
        """schedule: list of (ticks, act_move_id). check_slices: list of (t_start, expected_raw_id)."""
        place("red", g0, -4.0), place("blue", g0, 4.0)
        ring.seen.clear()
        ring.sim.forward()
        ring.fresh[:] = True
        on = zs[g0]
        steady, up = Steady(ring), torch.ones(N, dtype=torch.bool, device=dev)
        rp_l, rR_l, lp_l, qd_l = [], [], [], []
        off_l, spd_l, film_fr, film_lbl = [], [], [], []
        total_t = sum(t for t, _ in schedule)
        mv_per_t = []
        for dur, mid in schedule:
            mv_per_t.extend([mid] * dur)

        plan, t0 = None, 0
        for t in range(total_t):
            mid = mv_per_t[t]
            if t == 0 or (t - t0) >= replan or mid != mv_per_t[t - 1]:
                t0 = t
                mc = torch.full((N,), mid, dtype=torch.long, device=dev)
                mu, _ = sk.p(on, mc)
                plan = sk.chunk(on, mc, mu)
            on = plan[:, t - t0]
            ring.command["red"] = lang.read(on)
            ring.tick()
            steady.see(("red",))
            p, R, v, w, q, qd = ring.world("red")
            wp, wv = ring.limbs_now("red")
            rp_l.append(p), rR_l.append(R), lp_l.append(wp), qd_l.append(qd.abs().amax(-1))
            fvec = F.normalize(R[:, :2, 0], dim=-1)
            off_l.append(((wp[:, :2, :2] - p[:, None, :2]) * fvec[:, None]).sum(-1))
            spd_l.append(((wv[:, :2, :2] - v[:, None, :2]) * fvec[:, None]).sum(-1))
            up &= p[:, 2] > FALL_Z * SIZE
            if record_n:
                film_fr.append(torch.cat((p, mat_to_quat(R), q), -1)[:record_n].cpu().numpy())
                film_lbl.append(active_moves[mid])
        ring.command.clear()

        rp_t = torch.stack(rp_l, 1)
        rR_t = torch.stack(rR_l, 1)
        lp_t = torch.stack(lp_l, 1)
        qd_t = torch.stack(qd_l, 1)

        from collections import Counter
        preds = []
        for ts, exp_raw in check_slices:
            t_lo = max(0, ts - 1)
            te = t_lo + H + 1
            pred = classify_windows(rp_t[:, t_lo:te], rR_t[:, t_lo:te], lp_t[:, t_lo:te], qd_t[:, t_lo:te].amax(1), extended=use_ext)
            match = (pred == exp_raw).float().mean().item()
            wrong = ((pred >= 0) & (pred != exp_raw) & (pred != guard_raw)).float().mean().item()
            top3 = Counter(moves_all[i] if 0 <= i < len(moves_all) else "none" for i in pred.cpu().tolist()).most_common(3)
            preds.append({"expected": moves_all[exp_raw], "match": round(match, 3), "wrong_active": round(wrong, 3), "top3": top3, "pred": pred})

        off_np = torch.stack(off_l).flatten(1).cpu().numpy()
        spd_np = torch.stack(spd_l).flatten(1).cpu().numpy()
        back, peak = [], []
        for hi in range(off_np.shape[1]):
            fa = spd_np[:, hi] > 2.0 * SIZE
            for s0 in np.flatnonzero(fa[1:] & ~fa[:-1]) + 1:
                peak.append(spd_np[s0:s0 + 15, hi].max())
                tp = s0 + int(off_np[s0:s0 + 25, hi].argmax())
                home = np.flatnonzero(off_np[tp:, hi] < off_np[s0, hi] + 0.3 * (off_np[tp, hi] - off_np[s0, hi]))
                back.append(home[0] * 0.02 if len(home) else 9.0)
        pstats = {"strikes": len(peak), "median_peak_m_s": round(float(np.median(peak)), 2) if peak else 0.0,
                  "back_within_0.4s": round(float((np.array(back) <= 0.4).mean()), 3) if back else 0.0}
        return preds, round(up.float().mean().item(), 3), steady.report(), pstats, film_fr, film_lbl

    per_move = []
    showcase_segs = []
    for ai, nm in enumerate(active_moves):
        raw_id = act_to_raw[ai]
        is_punch = raw_id in PUNCH_IDS
        sched = [(15, guard_id), (20, ai), (20, guard_id)]
        preds, stand, st, pstats, ffr, flbl = eval_schedule(sched, [(15, raw_id)], record_n=4 if a.film else 0, replan=H)
        preds_e5, _, _, _, _, _ = eval_schedule(sched, [(15, raw_id)], record_n=0, replan=EXEC)
        row = {"move": nm, "match": preds[0]["match"], "match_exec5": preds_e5[0]["match"], "wrong_active": preds[0]["wrong_active"], "top3": preds[0]["top3"], "stand": stand} | st
        if is_punch:
            row |= pstats
        per_move.append(row)
        print(json.dumps({"eval_move": row}), flush=True)
        if a.film:
            showcase_segs.append((nm, ffr, flbl))

    non_guard = [r for r in per_move if r["move"] != "bounce_guard"]
    summary = {
        "active_moves": V,
        "mean_match_non_guard": round(float(np.mean([r["match"] for r in non_guard])), 3) if non_guard else 0.0,
        "mean_match_exec5": round(float(np.mean([r["match_exec5"] for r in non_guard])), 3) if non_guard else 0.0,
        "mean_wrong_non_guard": round(float(np.mean([r["wrong_active"] for r in non_guard])), 3) if non_guard else 0.0,
        "min_stand": round(float(min(r["stand"] for r in per_move)), 3),
        "mean_lean_deg": round(float(np.mean([r["lean_deg"] for r in per_move])), 2),
        "mean_jerk_rad_s2": round(float(np.mean([r["joint_jerk_rad_s2"] for r in per_move])), 2),
        "mean_planted": round(float(np.mean([r["both_feet_planted"] for r in per_move])), 3),
        "mean_stance_m": round(float(np.mean([r["stance_width_m"] for r in per_move])), 3),
    }

    def pick_move(*candidates):
        for c in candidates:
            if c in active_moves:
                return c
        return active_moves[-1]

    combos = [
        (pick_move("step_in", "circle_left", "step_back"), pick_move("cross_head", "cross_body", "jab_head")),
        (pick_move("slip_left", "duck_weave", "slip_right", "circle_left"), pick_move("rear_hook", "cross_head", "lead_hook", "jab_head")),
        (pick_move("circle_right", "circle_left", "step_in"), pick_move("jab_head", "jab_body", "cross_head")),
    ]
    if use_ext:
        combos.extend([
            (pick_move("feint_jab", "jab_head"), pick_move("cross_head", "rear_hook")),
            (pick_move("pull_back", "slip_right"), pick_move("cross_head", "rear_hook")),
            (pick_move("pivot_left", "circle_left"), pick_move("rear_hook", "cross_head")),
        ])
    combo_res = []
    for m1, m2 in combos:
        a1, a2 = active_moves.index(m1), active_moves.index(m2)
        r1, r2 = move_id_all[m1], move_id_all[m2]
        sched = [(15, guard_id), (20, a1), (20, a2), (20, guard_id)]
        preds, stand, st, _, ffr, flbl = eval_schedule(sched, [(15, r1), (35, r2)], record_n=4 if a.film else 0, replan=H)
        both = ((preds[0]["pred"] == r1) & (preds[1]["pred"] == r2)).float().mean().item()
        cr = {"combo": f"{m1} -> {m2}", "step1_match": preds[0]["match"], "step2_match": preds[1]["match"], "both_match": round(both, 3), "stand": stand} | st
        combo_res.append(cr)
        print(json.dumps({"eval_combo": cr}), flush=True)
        if a.film:
            showcase_segs.append((f"COMBO: {m1} -> {m2}", ffr, flbl))

    print(json.dumps({"summary": summary, "combos": combo_res}), flush=True)

    if a.bench_compare:
        from skill_flow import benchmark_book
        bn_r = [x.split("/")[-1] for x in ring.scene["red"].body_names]
        head_idx = bn_r.index(next(b for b in bn_r if b in ("head_yaw_link", "head_link")))
        g_held = allf[valid & held & (act_labels == guard_id)]
        if len(g_held) < N:
            g_held = allf[valid & (act_labels == guard_id)]
        torch.manual_seed(0)
        g_eval = g_held[torch.randint(len(g_held), (N,), device=dev)]
        b_new = benchmark_book(ring, lang, zs, sk, active_moves, g_eval, head_idx, eps_mode="prior")
        print("BENCH_NEW_PRIOR:", json.dumps(b_new), flush=True)
        sk_cmp, sck_cmp = load_skill_vocab(a.bench_compare, dev)
        b_cmp = benchmark_book(ring, lang, zs, sk_cmp, list(sck_cmp["active_moves"]), g_eval, head_idx, eps_mode="prior")
        print("BENCH_CMP_PRIOR:", json.dumps(b_cmp), flush=True)
        print("READY_SKILL_BENCH", flush=True)

    if a.film and showcase_segs:
        import subprocess
        import mujoco
        from PIL import Image, ImageDraw, ImageFont
        from render import two_robot_xml

        model = mujoco.MjModel.from_xml_string(two_robot_xml(ring.robot, False, 1.0, False))
        model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = 0.45, 0.55
        data, Wd, Hd = mujoco.MjData(model), 1280, 720
        renderer, cam = mujoco.Renderer(model, Hd, Wd), mujoco.MjvCamera()
        font, big = ImageFont.load_default(size=22), ImageFont.load_default(size=54)
        cam.distance, cam.elevation = 3.6, -10.0
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{Wd}x{Hd}", "-r", "25",
                               "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.film], stdin=subprocess.PIPE)
        nq = 7 + ring.J
        for title, ffr, flbl in showcase_segs:
            for fi in range(2):
                for t in range(0, len(ffr), 2):
                    data.qpos[:nq] = ffr[t][fi]
                    data.qpos[nq:2 * nq] = ffr[t][fi]
                    data.qpos[nq] += 50.0
                    mujoco.mj_kinematics(model, data)
                    q0 = ffr[t][fi]
                    yaw = np.degrees(np.arctan2(2 * (q0[3] * q0[6] + q0[4] * q0[5]), 1 - 2 * (q0[5] ** 2 + q0[6] ** 2)))
                    cam.azimuth, cam.lookat[:] = float(yaw) + 135.0, [q0[0], q0[1], 0.75 * SIZE]
                    renderer.update_scene(data, camera=cam)
                    img = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(img)
                    draw.text((40, 28), f"Zero-RL Move Book ({V} moves, u=prior_mean)   {title}   start {fi + 1}/2   {t * 0.02:3.1f}s", fill=(20, 20, 20), font=font)
                    col = (200, 40, 40) if flbl[t] != "bounce_guard" else (120, 120, 120)
                    draw.text((40, 68), flbl[t].upper(), fill=col, font=big)
                    ff.stdin.write(np.asarray(img).tobytes())
        ff.stdin.close()
        ff.wait()
        print("wrote", a.film, flush=True)
