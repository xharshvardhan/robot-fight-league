"""Direct Physics-Guided Fist-to-Head Aiming Distillation (v2) for the 10 Hz Boxing Planner.

v2 upgrades from v1 (which already jumped cross_head causal gain_y 1.4% -> 13.4%):
  1. Exact full-length x_ref = ref.encode(full_history)[:, -1] (T = 2..65, ZERO T_ctx=8 pos-emb mismatch!).
  2. Smooth unimodal minimum-perturbation u* via top-4 Boltzmann weighted average + ||u - u_ref|| anchor
     (eliminates 16-D one-to-many IK averaging noise that held v1 val_mse_punch at 0.43).
  3. Optional --xfer_from cross-book warm-start (e.g. 15-move sp_v7a_guard -> 22-move skill_v8_22m):
     copies shared encoder/value/move rows, distills BOTH fist-to-head punching u* AND opponent-facing
     footwork/guard u* so 22-move RL starts punching & facing cleanly on iter 0!

Run (~6 min on A100):
  PYTHONPATH=src:tools_s ROBOT=h2 SEE=1 VIEW=140 MUJOCO_GL=egl python tools_s/aim_distill.py \
      --ckpt logs/h2_v1/ckpt_008000.pt --motion_dir data/box_h2 --lang logs/move_v1.pt \
      --init logs/planner_sp_v7a_guard.pt --out logs/planner_sp_v11a_distill_v2.pt --eval_diag
"""
import argparse
import copy
import json
import math
import re
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Steady, feel
from diag_punch_aiming import get_target_body_ids, reset_pair, test_causal_target_shift, test_live_fight_aiming
from label_moves import H, MOVE_ID, PUNCH_IDS
from planner_pretrain import load_planner
from ring import CLOSE_LO, SIZE, STRIKE_V, STRIKER, Ring, _heading, _wrap, _yaw
from skill_vocab import DU, EXEC, load_skill_vocab


def apply_xfer(net, active_moves, xfer_path, dev):
    src_net, src_ck = load_planner(xfer_path, dev)
    src_moves = src_ck["active_moves"]
    with torch.no_grad():
        sd_dst = net.state_dict()
        for k_s, v_s in src_net.state_dict().items():
            if k_s in sd_dst and sd_dst[k_s].shape == v_s.shape and not k_s.startswith(("em.", "head_m.", "head_u.", "head_opp.")):
                sd_dst[k_s].copy_(v_s)
        net.load_state_dict(sd_dst)
        matched_b = []
        for di, nm in enumerate(active_moves):
            if nm in src_moves:
                si = src_moves.index(nm)
                net.em.weight[:, di].copy_(src_net.em.weight[:, si])
                net.head_m.weight[di].copy_(src_net.head_m.weight[si])
                net.head_m.bias[di].copy_(src_net.head_m.bias[si])
                net.head_opp.weight[di].copy_(src_net.head_opp.weight[si])
                net.head_opp.bias[di].copy_(src_net.head_opp.bias[si])
                matched_b.append(src_net.head_m.bias[si].item())
        net.em.bias.copy_(src_net.em.bias)
        mean_b = sum(matched_b) / max(1, len(matched_b))
        for di, nm in enumerate(active_moves):
            if nm not in src_moves:
                net.em.weight[:, di].zero_()
                net.head_m.weight[di].zero_()
                net.head_m.bias[di] = mean_b - 0.5
        nn.init.zeros_(net.head_u[-1].weight)
        nn.init.zeros_(net.head_u[-1].bias)
    return len(matched_b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--motion_dir", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--init", required=True, help="starting Planner checkpoint")
    ap.add_argument("--skill", default="", help="optional override skill_vocab checkpoint (e.g. skill_v9_16m_peak.pt)")
    ap.add_argument("--xfer_from", default="", help="optional source 15-move fighter to copy encoder/head_m onto --init's larger move book")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batches", type=int, default=360, help="batches of G=8 situations x K=32 u-candidates")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--u_clip", type=float, default=1.8)
    ap.add_argument("--live_share", type=float, default=0.45, help="fraction of batches from live moving sparring (T=6..60)")
    ap.add_argument("--eval_ticks", type=int, default=0, help="optional rollout tick horizon (0=H=20; e.g. 14 matches strike_hold=2 live impact window)")
    ap.add_argument("--eval_diag", action="store_true", help="run real-head BEFORE vs AFTER aiming diagnostic at end")
    a = ap.parse_args()

    dev = "cuda:0"
    G, K = 8, 32
    N = G * K  # 256 envs
    torch.manual_seed(0)

    ring = Ring(N, a.ckpt, a.motion_dir, dev)
    lang, lk = move_lang.load(a.lang, dev)
    net, ck = load_planner(a.init, dev)
    for mod in net.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = 0.0
    sk_path = a.skill or ck["skill"]
    sk, sck = load_skill_vocab(sk_path, dev)
    active_moves = sck["active_moves"]
    V, W = len(active_moves), ck["window"]

    is_xfer = bool(a.xfer_from)
    if is_xfer:
        n_m = apply_xfer(net, active_moves, a.xfer_from, dev)
        print(json.dumps({"xfer_from": a.xfer_from, "matched_moves": n_m, "total_V": V}), flush=True)

    ref = copy.deepcopy(net).eval().requires_grad_(False)
    guard_id = active_moves.index("bounce_guard") if "bounce_guard" in active_moves else 0
    punch_ids = [i for i, nm in enumerate(active_moves) if MOVE_ID.get(nm, -1) in PUNCH_IDS]
    head_punch_ids = [i for i in punch_ids if not active_moves[i].endswith("_body")]
    body_punch_ids = [i for i in punch_ids if active_moves[i].endswith("_body")]
    non_punch_ids = [i for i in range(V) if i not in punch_ids]
    is_left_strike = torch.tensor([nm.startswith(("jab", "lead")) for nm in active_moves], dtype=torch.bool, device=dev)
    is_body_strike = torch.tensor([nm.endswith("_body") for nm in active_moves], dtype=torch.bool, device=dev)

    m = ring.motion
    head_b_idx, torso_b_idx = get_target_body_ids(ring, "blue")
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    head_part = torch.tensor([bool(re.search("head|d435|mid360", x)) for x in parts], device=dev)
    body_part = torch.tensor([bool(re.search("torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    ring.reset = lambda i: None
    ids = torch.arange(N, device=dev)

    # For live warmup when transferring from 15->22, use source sparring partner so blue boxes realistically!
    if is_xfer:
        foe_net, foe_ck = load_planner(a.xfer_from, dev)
        foe_sk, _ = load_skill_vocab(foe_ck["skill"], dev)
        foe_V = len(foe_ck["active_moves"])
        foe_guard = foe_ck["active_moves"].index("bounce_guard") if "bounce_guard" in foe_ck["active_moves"] else 0
    else:
        foe_net, foe_sk, foe_V, foe_guard = ref, sk, V, guard_id

    z_pel = m.root_p[:, 2]
    left_rem = m.clip_end[m.clip_id] - torch.arange(len(z_pel), device=dev)
    crouch_pool = ((z_pel > 0.55 * SIZE) & (z_pel < 0.78 * SIZE) & (left_rem > 40)).nonzero(as_tuple=False).squeeze(-1)
    if len(crouch_pool) < 16:
        crouch_pool = ring.starts

    # Store compact exact 256-D encoded state x_ref (ZERO sequence truncation / pos-embedding mismatch!)
    X_buf, M_buf, U_buf, W_buf = [], [], [], []
    base_d_list, best_d_list, hit_gain_list = [], [], []
    t0 = time.time()

    with torch.no_grad():
        for b in range(a.batches):
            is_live = (b / max(1, a.batches)) >= (1.0 - a.live_share)
            # In xfer mode, also optimize non-punch facing/spacing u* on 25% of batches so guard/footwork tracks opponent!
            opt_nonpunch = is_xfer and ((b % 4) == 3)

            gr_g = ring.starts[torch.randint(len(ring.starts), (G,), device=dev)]
            use_crouch = torch.rand(G, device=dev) < 0.30
            gb_up = ring.starts[torch.randint(len(ring.starts), (G,), device=dev)]
            gb_cr = crouch_pool[torch.randint(len(crouch_pool), (G,), device=dev)]
            gb_g = torch.where(use_crouch, gb_cr, gb_up)

            if is_live:
                r_g = SIZE * ((0.54 + 0.36 * torch.rand(G, device=dev)) if is_xfer else (0.62 + 0.55 * torch.rand(G, device=dev)))
                th_g = math.radians(35.0) * (2 * torch.rand(G, device=dev) - 1)
                xy_b_g = torch.stack((r_g * torch.cos(th_g), r_g * torch.sin(th_g)), -1)
                hd_b_g = th_g + math.pi + math.radians(25.0) * (2 * torch.rand(G, device=dev) - 1)
            else:
                bx_g = SIZE * (0.50 + 0.42 * torch.rand(G, device=dev))
                by_g = 0.32 * (2 * torch.rand(G, device=dev) - 1)
                xy_b_g = torch.stack((bx_g, by_g), -1)
                hd_b_g = torch.full((G,), math.pi, device=dev) + math.radians(20.0) * (2 * torch.rand(G, device=dev) - 1)

            xy_r = torch.zeros(N, 2, device=dev)
            hd_r = torch.zeros(N, device=dev)
            gr = gr_g.repeat_interleave(K)
            gb = gb_g.repeat_interleave(K)
            xy_b = xy_b_g.repeat_interleave(K, 0)
            hd_b = hd_b_g.repeat_interleave(K)
            reset_pair(ring, gr, gb, xy_r, hd_r, xy_b, hd_b)

            on_r = lang.write(move_lang.commands(m, gr, lk["G"]))
            on_b = lang.write(move_lang.commands(m, gb, lk["G"]))
            cmd_b_static = lang.read(on_b)
            mp_r = torch.full((N,), guard_id, dtype=torch.long, device=dev)
            mp_b = torch.full((N,), foe_guard, dtype=torch.long, device=dev)

            # Vary warmup T across full live-bout range (6..55 ticks) so head_u covers pos[:T] seamlessly!
            if is_live and is_xfer:
                n_warm = int(torch.randint(3, 18, (1,)).item())
            elif is_live:
                n_warm = int(torch.randint(6, 56, (1,)).item())
            else:
                n_warm = int(torch.randint(2, 10, (1,)).item())
            S_h, O_h, Z_h, MP_h = [], [], [], []
            S_hb, O_hb, Z_hb, MP_hb = [], [], [], []
            o_prev_r = o_prev_b = None
            g0 = torch.arange(0, N, K, device=dev)

            for kw in range(n_warm):
                sfr, ofr = feel(ring, "red")
                oir = ofr if o_prev_r is None else o_prev_r
                o_prev_r = ofr
                S_h.append(sfr); O_h.append(oir); Z_h.append(on_r); MP_h.append(mp_r)
                if is_live:
                    sl = slice(max(0, len(S_h) - W), None)
                    St_g = torch.stack([h[g0] for h in S_h[sl]], 1)
                    Ot_g = torch.stack([h[g0] for h in O_h[sl]], 1)
                    Zt_g = torch.stack([h[g0] for h in Z_h[sl]], 1)
                    MPt_g = torch.stack([h[g0] for h in MP_h[sl]], 1)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        xr_g = ref.encode(St_g, Ot_g, Zt_g, MPt_g)[:, -1]
                        lm_g = ref.head_m(xr_g).float()
                        mr_g = torch.distributions.Categorical(logits=lm_g / 0.85).sample()
                        ur_g = ref.predict_u(xr_g, mr_g).float().clamp(-a.u_clip, a.u_clip)
                    mr = mr_g.repeat_interleave(K)
                    ur = ur_g.repeat_interleave(K, 0)
                    mp_r_p, lp_r_p = sk.p(on_r, mr)
                    ch_r = sk.chunk(on_r, mr, mp_r_p + lp_r_p.exp() * ur)
                    mp_r = mr

                    sfb, ofb = feel(ring, "blue")
                    oib = ofb if o_prev_b is None else o_prev_b
                    o_prev_b = ofb
                    S_hb.append(sfb); O_hb.append(oib); Z_hb.append(on_b); MP_hb.append(mp_b)
                    St_bg = torch.stack([h[g0] for h in S_hb[sl]], 1)
                    Ot_bg = torch.stack([h[g0] for h in O_hb[sl]], 1)
                    Zt_bg = torch.stack([h[g0] for h in Z_hb[sl]], 1)
                    MPt_bg = torch.stack([h[g0] for h in MP_hb[sl]], 1)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        xb_g = foe_net.encode(St_bg, Ot_bg, Zt_bg, MPt_bg)[:, -1]
                        mb_g = torch.distributions.Categorical(logits=foe_net.head_m(xb_g).float() / 0.85).sample()
                        ub_g = foe_net.predict_u(xb_g, mb_g).float().clamp(-a.u_clip, a.u_clip)
                    mb = mb_g.repeat_interleave(K)
                    ub = ub_g.repeat_interleave(K, 0)
                    mp_b_p, lp_b_p = foe_sk.p(on_b, mb)
                    ch_b = foe_sk.chunk(on_b, mb, mp_b_p + lp_b_p.exp() * ub)
                    mp_b = mb
                else:
                    mp0, _ = sk.p(on_r, mp_r)
                    ch_r = sk.chunk(on_r, mp_r, mp0)
                    ch_b = None

                for sub in range(EXEC):
                    on_r = ch_r[:, sub]
                    ring.command["red"] = lang.read(on_r)
                    if ch_b is not None:
                        on_b = ch_b[:, sub]
                        ring.command["blue"] = lang.read(on_b)
                    else:
                        ring.command["blue"] = cmd_b_static
                    ring.tick()

            # Compute EXACT full-history encoding x_ref (T = n_warm + 1, exact match to live PlannerDriver!)
            sfr, ofr = feel(ring, "red")
            oir = ofr if o_prev_r is None else o_prev_r
            S_h.append(sfr); O_h.append(oir); Z_h.append(on_r); MP_h.append(mp_r)
            sl = slice(max(0, len(S_h) - W), None)
            St_full = torch.stack([h[g0] for h in S_h[sl]], 1)
            Ot_full = torch.stack([h[g0] for h in O_h[sl]], 1)
            Zt_full = torch.stack([h[g0] for h in Z_h[sl]], 1)
            MPt_full = torch.stack([h[g0] for h in MP_h[sl]], 1)

            if opt_nonpunch:
                m_g = torch.tensor([non_punch_ids[int(torch.randint(len(non_punch_ids), (1,)).item())] for _ in range(G)], dtype=torch.long, device=dev)
            else:
                # 88% head punches (extra focus on jab_head, cross_head, hooks, uppercuts), 12% body punches
                chosen = []
                for _ in range(G):
                    if body_punch_ids and torch.rand(1).item() < 0.12:
                        chosen.append(body_punch_ids[int(torch.randint(len(body_punch_ids), (1,)).item())])
                    else:
                        chosen.append(head_punch_ids[int(torch.randint(len(head_punch_ids), (1,)).item())])
                m_g = torch.tensor(chosen, dtype=torch.long, device=dev)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                x_ref = ref.encode(St_full, Ot_full, Zt_full, MPt_full)[:, -1].float()
                u_ref_g = ref.predict_u(x_ref, m_g).float().clamp(-a.u_clip, a.u_clip)

            # Candidate u search anchored tightly around u_ref (unimodal local manifold + moderate exploration)
            u_cand = torch.zeros(G, K, DU, device=dev)
            u_cand[:, 0] = u_ref_g
            u_cand[:, 1] = 0.0
            u_cand[:, 2:22] = (u_ref_g[:, None] + 0.70 * torch.randn(G, 20, DU, device=dev)).clamp(-a.u_clip, a.u_clip)
            u_cand[:, 22:] = (u_ref_g[:, None] + 1.25 * torch.randn(G, K - 22, DU, device=dev)).clamp(-a.u_clip, a.u_clip)
            u_flat = u_cand.reshape(N, DU)
            u_ref_flat = u_ref_g.repeat_interleave(K, 0)
            m_flat = m_g.repeat_interleave(K)
            hand_i = torch.where(is_left_strike[m_flat], 0, 1)
            is_body_f = is_body_strike[m_flat]

            mp_s, lp_s = sk.p(on_r, m_flat)
            plan = sk.chunk(on_r, m_flat, mp_s + lp_s.exp() * u_flat)

            mp_bg, _ = foe_sk.p(on_b, torch.full((N,), foe_guard, dtype=torch.long, device=dev))
            ch_b_hold = foe_sk.chunk(on_b, torch.full((N,), foe_guard, dtype=torch.long, device=dev), mp_bg) if is_live else None

            steady = Steady(ring)
            min_d = torch.full((N,), 9.9, device=dev)
            tgt_hit = torch.zeros(N, device=dev)
            fell = torch.zeros(N, dtype=torch.bool, device=dev)
            max_lean = torch.zeros(N, device=dev)
            max_vc = torch.zeros(N, device=dev)
            jerk_sum = torch.zeros(N, device=dev)

            H_run = a.eval_ticks if a.eval_ticks > 0 else H
            for t in range(H_run):
                ring.command["red"] = lang.read(plan[:, t])
                ring.command["blue"] = lang.read(ch_b_hold[:, t]) if ch_b_hold is not None else cmd_b_static
                ring.contacts = []
                ring.tick()
                row_st = steady.see(("red",))
                if "joint_jerk_rad_s2" in row_st:
                    jerk_sum = jerk_sum + row_st["joint_jerk_rad_s2"]
                pw_r, Rw_r = ring.world("red")[:2]
                pb_b, Rb_b, vb_b = ring.world("blue")[:3]
                fell |= (pw_r[:, 2] < 0.50 * SIZE)
                lean_t = torch.rad2deg(torch.acos(Rw_r[:, 2, 2].clamp(-1, 1)))
                max_lean = torch.maximum(max_lean, lean_t)
                if (not opt_nonpunch) and t >= 3:
                    wp_r, wv_r = ring.limbs_now("red")
                    fp = wp_r[ids, hand_i]
                    fv = wv_r[ids, hand_i]
                    bp_w = ring.scene["blue"].data.body_link_pos_w
                    tgt_h = bp_w[:, head_b_idx]
                    tgt_b = bp_w[:, torso_b_idx] + 0.15 * Rb_b[:, :, 2]
                    tgt = torch.where(is_body_f[:, None], tgt_b, tgt_h)
                    vec = tgt - fp
                    d_t = vec.norm(dim=-1)
                    vc_t = ((fv - vb_b) * (vec / d_t.clamp(min=1e-3)[:, None])).sum(-1)
                    max_vc = torch.maximum(max_vc, vc_t)
                    min_d = torch.minimum(min_d, d_t)
                if (not opt_nonpunch) and ring.contacts:
                    call = torch.cat(ring.contacts)
                    want_part = torch.where(is_body_f[call[:, 4].long()], body_part[call[:, 3].long()], head_part[call[:, 3].long()])
                    c_ok = call[(call[:, 5] == 1) & striker[call[:, 6].long()] & want_part]
                    if len(c_ok):
                        sc = ((c_ok[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * c_ok[:, 0]
                        tgt_hit.index_add_(0, c_ok[:, 4].long(), sc)
            ring.command.clear()
            mean_jerk = jerk_sum / H_run
            delta_u = (u_flat - u_ref_flat).norm(dim=-1)

            if opt_nonpunch:
                # Non-punch facing + balanced distance + low jerk (used only in --xfer_from mode)
                pw_f, Rw_f = ring.world("red")[:2]
                pb_f = ring.world("blue")[0]
                dxy_f = pb_f[:, :2] - pw_f[:, :2]
                dist_f = dxy_f.norm(dim=-1)
                bear_f = _wrap(torch.atan2(dxy_f[:, 1], dxy_f[:, 0]) - _heading(Rw_f))
                cost = (
                    (1.0 - torch.cos(bear_f))
                    + 0.45 * (dist_f - 0.62 * SIZE).abs()
                    + 0.06 * delta_u
                    + 2.0 * fell.float()
                    + (max_lean - 14.0).clamp(min=0.0) * 0.02
                    + (mean_jerk - 22.0).clamp(min=0.0) * 0.01
                ).reshape(G, K)
                topv, topi = torch.topk(-cost, k=4, dim=1)
                wt = F.softmax(topv / 0.06, dim=1)
                u_best = (u_cand.gather(1, topi[..., None].expand(-1, -1, DU)) * wt[..., None]).sum(1)
                ok_g = ~fell.reshape(G, K).gather(1, topi[:, :1]).squeeze(1)
                if ok_g.any():
                    X_buf.append(x_ref[ok_g].half().cpu())
                    M_buf.append(m_g[ok_g].to(torch.int16).cpu())
                    U_buf.append(u_best[ok_g].half().cpu())
                    W_buf.append(torch.full((int(ok_g.sum().item()),), 0.7, dtype=torch.float16))
            else:
                slow_pen = (1.2 - max_vc).clamp(min=0.0) * 0.25
                lean_pen = (max_lean - 18.0).clamp(min=0.0) * 0.015
                jerk_pen = (mean_jerk - 24.0).clamp(min=0.0) * 0.008
                cost = (
                    min_d
                    - 0.14 * tgt_hit.clamp(max=3.0)
                    + 0.06 * delta_u
                    + 2.0 * fell.float()
                    + slow_pen
                    + lean_pen
                    + jerk_pen
                ).reshape(G, K)
                min_d_gk = min_d.reshape(G, K)
                hit_gk = tgt_hit.reshape(G, K)
                fell_gk = fell.reshape(G, K)

                # Smooth unimodal top-4 Boltzmann average around the lowest-cost cluster (never averages across distant modes!)
                best_k = cost.argmin(dim=1)
                ar_g = torch.arange(G, device=dev)
                u_win = u_cand[ar_g, best_k]  # [G, DU]
                near_win = (u_cand - u_win[:, None]).norm(dim=-1) < 1.8
                cost_loc = torch.where(near_win, cost, torch.full_like(cost, 1e6))
                topv, topi = torch.topk(-cost_loc, k=4, dim=1)
                wt = F.softmax(topv / 0.03, dim=1)
                u_best = (u_cand.gather(1, topi[..., None].expand(-1, -1, DU)) * wt[..., None]).sum(1)

                d_base = min_d_gk[:, 0]
                d_best = min_d_gk[ar_g, best_k]
                ok_g = (~fell_gk[ar_g, best_k]) & (d_best < 0.45)

                base_d_list.append(d_base[ok_g].cpu())
                best_d_list.append(d_best[ok_g].cpu())
                hit_gain_list.append((hit_gk[ar_g, best_k] - hit_gk[:, 0])[ok_g].cpu())

                if ok_g.any():
                    X_buf.append(x_ref[ok_g].half().cpu())
                    M_buf.append(m_g[ok_g].to(torch.int16).cpu())
                    U_buf.append(u_best[ok_g].half().cpu())
                    W_buf.append(torch.ones(int(ok_g.sum().item()), dtype=torch.float16))

                # Anchor non-punch moves to ref_mu_u (only when NOT transferring from scratch!)
                if not is_xfer:
                    m_non = torch.tensor([non_punch_ids[int(torch.randint(len(non_punch_ids), (1,)).item())] for _ in range(G)], dtype=torch.long, device=dev)
                    u_non = ref.predict_u(x_ref, m_non).float().clamp(-a.u_clip, a.u_clip)
                    X_buf.append(x_ref.half().cpu())
                    M_buf.append(m_non.to(torch.int16).cpu())
                    U_buf.append(u_non.half().cpu())
                    W_buf.append(torch.full((G,), 0.6, dtype=torch.float16))

            if (b + 1) % 90 == 0 or b == a.batches - 1:
                bd = torch.cat(base_d_list).mean().item() if base_d_list else 0.0
                nd = torch.cat(best_d_list).mean().item() if best_d_list else 0.0
                hg = torch.cat(hit_gain_list).mean().item() if hit_gain_list else 0.0
                print(json.dumps({
                    "collect": b + 1, "min": round((time.time() - t0) / 60, 2),
                    "base_dist_m": round(bd, 3), "best_u_dist_m": round(nd, 3),
                    "within_25cm_base": round((torch.cat(base_d_list) < 0.25).float().mean().item(), 3),
                    "within_25cm_best": round((torch.cat(best_d_list) < 0.25).float().mean().item(), 3),
                    "hit_gain_Ns": round(hg, 3),
                }), flush=True)

    X_all = torch.cat(X_buf, 0).to(dev, dtype=torch.float32)
    M_all = torch.cat(M_buf, 0).to(dev, dtype=torch.long)
    U_all = torch.cat(U_buf, 0).to(dev, dtype=torch.float32)
    W_all = torch.cat(W_buf, 0).to(dev, dtype=torch.float32)

    M_tot = len(X_all)
    perm = torch.randperm(M_tot, device=dev)
    n_val = max(128, M_tot // 10)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    print(json.dumps({"dataset_total": M_tot, "train": len(tr_idx), "val": len(val_idx), "is_xfer": is_xfer}), flush=True)

    # Train ONLY head_u (encoder and head_m 100% frozen -> zero policy drift, works across ALL T=1..90!)
    for p in net.parameters():
        p.requires_grad_(False)
    for p in net.head_u.parameters():
        p.requires_grad_(True)
    params = list(net.head_u.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    best_val, best_sd = 1e9, None
    bs = 128

    for ep in range(a.epochs):
        net.train()
        tr_mse, n_b = 0.0, 0
        for bi in tr_idx[torch.randperm(len(tr_idx), device=dev)].split(bs):
            pu = net.predict_u(X_all[bi], M_all[bi])
            mse = ((pu - U_all[bi]).square().mean(-1) * W_all[bi]).sum() / W_all[bi].sum().clamp(min=1)
            opt.zero_grad()
            mse.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            tr_mse += mse.item(); n_b += 1
        sched.step()

        if (ep + 1) % 40 == 0 or ep == a.epochs - 1:
            net.eval()
            with torch.no_grad():
                pu = net.predict_u(X_all[val_idx], M_all[val_idx])
                wb = W_all[val_idx]
                v_mse = ((pu - U_all[val_idx]).square().mean(-1) * wb).sum().item() / wb.sum().item()
                is_p = wb > 0.85
                v_mse_p = (pu[is_p] - U_all[val_idx][is_p]).square().mean().item() if is_p.any() else 0.0
            if v_mse < best_val:
                best_val = v_mse
                best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            print(json.dumps({
                "ep": ep + 1, "tr_mse": round(tr_mse / max(1, n_b), 4),
                "val_mse": round(v_mse, 4), "val_mse_punch": round(v_mse_p, 4),
                "min": round((time.time() - t0) / 60, 2),
            }), flush=True)

    if best_sd is not None:
        net.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    out_ck = dict(ck)
    out_ck["skill"] = sk_path
    out_ck["active_moves"] = active_moves
    out_ck["net"] = net.state_dict()
    torch.save(out_ck, a.out)
    print("saved", a.out, flush=True)

    if a.eval_diag:
        del ring
        torch.cuda.empty_cache()
        ring_e = Ring(128, a.ckpt, a.motion_dir, dev)
        ring_e.reset = lambda i: None
        foe = {"kind": "planner", "path": a.xfer_from if is_xfer else a.init}
        rep = {
            "before_live": test_live_fight_aiming(ring_e, lang, lk, {"kind": "planner", "path": a.xfer_from if is_xfer else a.init, "u_clip": a.u_clip}, foe),
            "after_live": test_live_fight_aiming(ring_e, lang, lk, {"kind": "planner", "path": a.out, "u_clip": a.u_clip}, foe),
            "after_causal": test_causal_target_shift(ring_e, lang, lk, a.out),
        }
        if not is_xfer:
            rep["before_causal"] = test_causal_target_shift(ring_e, lang, lk, a.init)
        print(json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
