"""Session 14 Stage 0 Diagnostic (~3 min on A100):
1. Human DuoBox feet calibration: both_feet_planted (<0.11*SIZE=14.9cm) vs both_feet_flat (<0.055*SIZE=7.4cm).
2. Move-book punch onset timing audit: exact t_peak_v and t_peak_x on onset_by_move for all 8 punches in data/box_h2
   (explains why jab_head was 4.2x weaker and 0.06s slower than cross_head at strike_hold=2!).
3. Closed-loop 9s 10 Hz stability test of skill_v4 (16m gmm=1), skill_v5 (16m gmm=4), skill_v8_22m (22m gmm=4)
   at u_std in {0.0, 0.15, 0.30} using sp_v15b_jerk28w2's move mix (plus 22-move mix), testing the gmm=4 hypothesis!
"""
import argparse
import json

import torch

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Steady
from label_moves import H, MOVES, MOVES_22, MOVE_ID, PUNCH_IDS, label_motion_lib
from ring import FALL_Z, SIZE, Ring, _heading, _yaw
from skill_vocab import EXEC, load_skill_vocab


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--motion_dir", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--skills", default="", help="optional comma-separated skill checkpoints to test closed-loop 9s stability only")
    a = ap.parse_args()

    dev, N = "cuda:0", 128
    ring = Ring(N, a.ckpt, a.motion_dir, dev)
    lang, lk = move_lang.load(a.lang, dev)
    m = ring.motion
    ring.reset = lambda i: None
    ids = torch.arange(N, device=dev)

    # --- 1. Human DuoBox feet calibration ---
    ank_z = m.body_p[:, ring.limbs[2:], 2]  # [F, 2]
    up_mask = m.root_p[:, 2] > 0.65 * SIZE
    human_planted_11 = (ank_z[up_mask] < 0.11 * SIZE).all(-1).float().mean().item()
    human_flat_055 = (ank_z[up_mask] < 0.055 * SIZE).all(-1).float().mean().item()
    human_ank_q = torch.quantile(ank_z[up_mask].amax(-1), torch.tensor([0.5, 0.75, 0.85, 0.90, 0.95], device=dev)).cpu().tolist()
    print(json.dumps({
        "human_duobox_feet": {
            "both_planted_lt_0.11SIZE_14.9cm": round(human_planted_11, 3),
            "both_flat_lt_0.055SIZE_7.4cm": round(human_flat_055, 3),
            "max_ankle_z_quantiles_50_75_85_90_95_m": [round(x, 4) for x in human_ank_q],
        }
    }), flush=True)

    # --- 2. Punch onset peak-timing audit in data/box_h2 ---
    raw_labels = label_motion_lib(m, ring.limbs, h=H, extended=False)
    allf = torch.arange(m.root_p.shape[0], device=dev)
    left = m.clip_end[m.clip_id] - allf
    cstart = m.clip_start[m.clip_id]
    held = m.clip_id % 10 == 0
    valid = (left > H + 1) & (raw_labels >= 0) & ~held
    prev5 = torch.maximum(allf - 5, cstart)
    is_onset = (raw_labels >= 0) & (raw_labels != raw_labels[prev5])
    ar = torch.arange(H + 1, device=dev)

    punch_timing = {}
    for pid in sorted(PUNCH_IDS):
        nm = MOVES[pid]
        hi = 0 if nm.startswith(("jab", "lead")) else 1
        op = allf[valid & (raw_labels == pid) & is_onset]
        if len(op) > 2048:
            op = op[torch.randperm(len(op), device=dev)[:2048]]
        if len(op) < 10:
            continue
        win = op[:, None] + ar[None, :]  # [M, H+1]
        rp = m.root_p[win]
        rR = m.root_R[win]
        hp = m.body_p[win][:, :, ring.limbs[:2]]
        Ht = _yaw(_heading(rR[:, 0])).transpose(-1, -2)
        hp_pel = mv3(Ht[:, None, None], hp - rp[:, :, None])  # [M, H+1, 2, 3]
        hx = hp_pel[:, :, hi, 0]
        hv = (hx[:, 1:] - hx[:, :-1]) * 50.0
        tp_x = hx.argmax(1).float()
        tp_v = hv.argmax(1).float()
        dx_t10 = (hx[:, :11].amax(1) - hx[:, 0])
        dx_t20 = (hx.amax(1) - hx[:, 0])
        x_t10 = hx[:, :11].amax(1)
        x_t20 = hx.amax(1)
        punch_timing[nm] = {
            "onset_n": int(len(op)),
            "tp_x_med_ticks": round(float(tp_x.median()), 1),
            "tp_x_p25_p75": [round(float(tp_x.quantile(0.25)), 1), round(float(tp_x.quantile(0.75)), 1)],
            "tp_v_med_ticks": round(float(tp_v.median()), 1),
            "x_peak_by_t10_m": round(float(x_t10.median()), 3),
            "x_peak_by_t20_m": round(float(x_t20.median()), 3),
            "cutoff_loss_cm": round(float((x_t20 - x_t10).median() * 100), 1),
            "dx_by_t10_m": round(float(dx_t10.median()), 3),
            "dx_by_t20_m": round(float(dx_t20.median()), 3),
        }
    print(json.dumps({"punch_onset_timing": punch_timing}, indent=2), flush=True)

    # --- 3. Closed-loop 9s 10 Hz stability test: skill_v4 (gmm=1) vs skill_v5 (gmm=4) vs skill_v8_22m (gmm=4) ---
    g0 = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    base_mix = {
        "bounce_guard": 0.43, "step_in": 0.11, "slip_right": 0.08, "rear_uppercut": 0.07,
        "rear_hook": 0.07, "jab_head": 0.07, "slip_left": 0.04, "circle_right": 0.04,
        "cross_head": 0.03, "step_back": 0.03, "circle_left": 0.03,
    }
    ext_mix = dict(base_mix)
    ext_mix["bounce_guard"] = 0.28
    for nm in ("pivot_left", "pivot_right", "pull_back", "high_shell", "feint_jab", "level_feint"):
        ext_mix[nm] = 0.025

    def test_book(path, tag, use_ext_mix=False):
        sk, sck = load_skill_vocab(path, dev)
        am = sck["active_moves"]
        mix = ext_mix if use_ext_mix else base_mix
        probs = torch.tensor([mix.get(nm, 0.002) for nm in am], device=dev)
        probs = probs / probs.sum()
        res = {}
        for u_std in (0.0, 0.15, 0.30):
            torch.manual_seed(0)
            ring._anchor("red", ids, g0, torch.tensor([[-4.0, 0.0]], device=dev).expand(N, -1), torch.zeros(N, device=dev))
            ring._anchor("blue", ids, g0, torch.tensor([[4.0, 0.0]], device=dev).expand(N, -1), torch.zeros(N, device=dev))
            for s in ("red", "blue"):
                p, R, v, w, q, qd = m.ref_state(g0)
                e = ring.scene[s]
                e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
                e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
                e.write_joint_position_to_sim(q)
                e.write_joint_velocity_to_sim(qd)
                e.set_joint_position_target(q)
                ring.a_prev[s][:] = 0.0
            ring.seen.clear(); ring.sim.forward(); ring.fresh[:] = True
            on = lang.write(move_lang.commands(m, g0, lk["G"]))
            steady = Steady(ring)
            up = torch.ones(N, dtype=torch.bool, device=dev)
            for k in range(90):
                mc = torch.multinomial(probs, N, replacement=True)
                mp, lp = sk.p(on, mc)
                u = mp + lp.exp() * (u_std * torch.randn_like(mp)).clamp(-1.8, 1.8)
                plan = sk.chunk(on, mc, u)
                for sub in range(EXEC):
                    on = plan[:, sub]
                    ring.command["red"] = lang.read(on)
                    ring.tick()
                    steady.see(("red",))
                    up &= ring.world("red")[0][:, 2] > FALL_Z * SIZE
            ring.command.clear()
            st = steady.report()
            res[f"u_std_{u_std:.2f}"] = {"stand": round(up.float().mean().item(), 3), "lean": st["lean_deg"], "jerk": st["joint_jerk_rad_s2"], "planted": st["both_feet_planted"]}
        print(json.dumps({"book": tag, "gmm": sck.get("GMM", 1), "V": len(am), "results": res}), flush=True)

    if a.skills:
        for sp in [x.strip() for x in a.skills.split(",") if x.strip()]:
            tag = sp.split("/")[-1].replace(".pt", "")
            test_book(sp, tag + "_shared16", False)
            _, sck_t = load_skill_vocab(sp, dev)
            if len(sck_t["active_moves"]) > 16:
                test_book(sp, tag + "_all22", True)
        return

    test_book("logs/skill_v4.pt", "skill_v4_16m_gmm1", False)
    test_book("logs/skill_v5.pt", "skill_v5_16m_gmm4", False)
    test_book("logs/skill_v8_22m.pt", "skill_v8_22m_gmm4_shared16", False)
    test_book("logs/skill_v8_22m.pt", "skill_v8_22m_gmm4_all22", True)


if __name__ == "__main__":
    main()
