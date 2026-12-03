"""90-second diagnostic separating Layer 0 / labels vs guard-launch data target vs CVAE decoder vs prior.

Tests 4 controlled modes on the EXACT same held-out starts for the 16 moves (especially step_in, step_back,
circle_left, circle_right, cross_head, lead_uppercut):
  1. real_native:  replay real data/box_h2 clip from its OWN onset through frozen Layer 0 tracker (tests Layer 0 + labels)
  2. real_guard_t: replay the EXACT blended guard-launch training target fut_g from static guard (tests 0.4 s guard-launch physics)
  3. cvae_post_g:  decode CVAE posterior q(z_g, m, fut_g) from static guard (tests CVAE decoder capacity)
  4. cvae_prior_g: decode CVAE prior p(z_g, m) mode k* from static guard (tests CVAE prior selection)
  5. cvae_prior_2x: run CVAE prior p(z_g, m) for TWO consecutive 0.4 s chunks (0.8 s total) and classify second 0.4 s (tests 0.4 s acceleration lag)

  PYTHONPATH=src:tools_s ROBOT=h2 SEE=1 VIEW=140 MUJOCO_GL=egl python tools_s/diag_vocab_limit.py \
      --ckpt logs/h2_v1/ckpt_008000.pt --motion_dir data/box_h2 --lang logs/move_v1.pt --skill logs/skill_v5.pt
"""
import argparse
import json

import torch
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from label_moves import MOVES, MOVE_ID, classify_windows, label_motion_lib
from ring import SIZE, Ring
from skill_vocab import H, load_skill_vocab

FOCUS = ("step_back", "step_in", "circle_right", "circle_left", "cross_head", "lead_uppercut", "slip_left", "jab_head", "rear_hook")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--motion_dir", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--skill", required=True)
    ap.add_argument("--envs", type=int, default=128)
    a = ap.parse_args()

    dev, N = "cuda:0", a.envs
    ring = Ring(N, a.ckpt, a.motion_dir, dev)
    lang, lk = move_lang.load(a.lang, dev)
    sk, sck = load_skill_vocab(a.skill, dev)
    active_moves = sck["active_moves"]
    m = ring.motion
    ring.reset = lambda i: None
    ids = torch.arange(N, device=dev)

    with torch.no_grad():
        allf = torch.arange(m.root_p.shape[0], device=dev)
        zs = torch.cat([lang.write(move_lang.commands(m, x, lk["G"])) for x in allf.split(8192)])
        raw_labels = label_motion_lib(m, ring.limbs, h=H)
        left = m.clip_end[m.clip_id] - allf
        cstart = m.clip_start[m.clip_id]
        held = m.clip_id % 10 == 0
        valid = (left > H + 25) & (raw_labels >= 0) & (m.root_p[:, 2] > 0.65 * SIZE)
        prev5 = torch.maximum(allf - 5, cstart)
        is_onset = (raw_labels >= 0) & (raw_labels != raw_labels[prev5])
        guard_raw = MOVE_ID["bounce_guard"]
        guard_id = active_moves.index("bounce_guard")
        torch.manual_seed(0)
        g_pool = allf[held & valid & (raw_labels == guard_raw)]
        g0 = g_pool[torch.randint(len(g_pool), (N,), device=dev)]

    ar = torch.arange(1, H + 1, device=dev)
    blend_a = torch.tensor([0.30, 0.65, 0.90] + [1.0] * (H - 3), device=dev)[None, :, None]

    def place(g):
        for s, x in (("red", -4.0), ("blue", 4.0)):
            ring._anchor(s, ids, g, torch.tensor([[x, 0.0]], device=dev).expand(N, -1), torch.zeros(N, device=dev))
            p, R, v, w, q, qd = m.ref_state(g)
            e = ring.scene[s]
            e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
            e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
            e.write_joint_position_to_sim(q)
            e.write_joint_velocity_to_sim(qd)
            e.set_joint_position_target(q)
            ring.a_prev[s][:] = 0.0
        ring.seen.clear()
        ring.sim.forward()
        ring.fresh[:] = True

    @torch.no_grad()
    def run_z_seq(g_start, z_seq, eval_slice_start, exp_raw):
        """Play z_seq [N, T, Z] from g_start through Layer 0 and classify window starting at eval_slice_start."""
        place(g_start)
        rp_l, rR_l, lp_l, qd_l = [], [], [], []
        p, R, _, _, _, qd = ring.world("red")
        wp, _ = ring.limbs_now("red")
        rp_l.append(p), rR_l.append(R), lp_l.append(wp), qd_l.append(qd.abs().amax(-1))
        for t in range(z_seq.shape[1]):
            ring.command["red"] = lang.read(z_seq[:, t])
            ring.tick()
            p, R, _, _, _, qd = ring.world("red")
            wp, _ = ring.limbs_now("red")
            rp_l.append(p), rR_l.append(R), lp_l.append(wp), qd_l.append(qd.abs().amax(-1))
        ring.command.clear()
        rp_t = torch.stack(rp_l, 1)
        rR_t = torch.stack(rR_l, 1)
        lp_t = torch.stack(lp_l, 1)
        qd_t = torch.stack(qd_l, 1)
        te = eval_slice_start + H + 1
        pred = classify_windows(rp_t[:, eval_slice_start:te], rR_t[:, eval_slice_start:te], lp_t[:, eval_slice_start:te], qd_t[:, eval_slice_start:te].amax(1))
        # Also measure actual root displacement in heading frame (to see if tracker moved 0.10 m vs 0.19 m!)
        p0, R0 = rp_t[:, eval_slice_start], rR_t[:, eval_slice_start]
        droot = (rp_t[:, te - 1, :2] - p0[:, :2]).norm(dim=-1).mean().item()
        return round((pred == exp_raw).float().mean().item(), 3), round(droot, 3)

    rows = []
    with torch.no_grad():
        for nm in FOCUS:
            if nm not in active_moves:
                continue
            ri = MOVE_ID[nm]
            ai = active_moves.index(nm)
            # Held-out onset frames of move nm
            op = allf[held & valid & (raw_labels == ri) & is_onset]
            if len(op) < N:
                op = allf[held & valid & (raw_labels == ri)]
            f_m = op[torch.randint(len(op), (N,), device=dev)]

            # 1. Real native clip played from its own onset f_m
            r1, d1 = run_z_seq(f_m, zs[f_m[:, None] + ar], 0, ri)

            # Prepare 15-tick guard settle first to get realistic static-guard z_g
            place(g0)
            z_g = zs[g0]
            mc_g = torch.full((N,), guard_id, dtype=torch.long, device=dev)
            g_plan = sk.chunk(z_g, mc_g, sk.p(z_g, mc_g)[0])[:, :15]
            z_after_g = g_plan[:, -1]

            # Match each z_after_g to top-3 cosine-nearest held-out onsets of move nm (exact --nn_guard target!)
            on_zs = zs[op]
            sim = z_after_g @ on_zs.T
            topk = sim.topk(min(3, len(op)), dim=-1).indices
            f_nn = op[topk[:, 0]]
            fut_raw = zs[f_nn[:, None] + ar]
            fut_g = F.normalize((1.0 - blend_a) * z_after_g[:, None] + blend_a * fut_raw, dim=-1)

            # 2. Blended real guard-launch target (no CVAE at all)
            r2, d2 = run_z_seq(g0, torch.cat((g_plan, fut_g), 1), 15, ri)

            # 3. CVAE posterior q(z_after_g, m, fut_g)
            mc = torch.full((N,), ai, dtype=torch.long, device=dev)
            mq, _ = sk.q(z_after_g, mc, fut_g)
            out_q = sk.chunk(z_after_g, mc, mq)
            r3, d3 = run_z_seq(g0, torch.cat((g_plan, out_q), 1), 15, ri)

            # 4. CVAE prior p(z_after_g, m) mode k* (single 0.4 s chunk)
            mp, _ = sk.p(z_after_g, mc)
            out_p1 = sk.chunk(z_after_g, mc, mp)
            r4, d4 = run_z_seq(g0, torch.cat((g_plan, out_p1), 1), 15, ri)

            # 5. CVAE prior p run for TWO consecutive 0.4 s chunks (0.8 s total), classify second 0.4 s!
            z_mid = out_p1[:, -1]
            mp2, _ = sk.p(z_mid, mc)
            out_p2 = sk.chunk(z_mid, mc, mp2)
            r5, d5 = run_z_seq(g0, torch.cat((g_plan, out_p1, out_p2), 1), 35, ri)

            row = {"move": nm, "real_native": r1, "d_nat": d1, "real_guard_blend": r2, "d_grd": d2,
                   "cvae_post_q": r3, "d_q": d3, "cvae_prior_1x": r4, "d_p1": d4, "cvae_prior_2x": r5, "d_p2": d5}
            rows.append(row)
            print(json.dumps(row), flush=True)
    print("DIAG_DONE", flush=True)
