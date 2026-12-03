"""Fast 2-minute Stage 0D probe: Phase-Synchronized Additive 3D Jacobian-IK (ik_aim v4)!

Tests 4 clean v4 presets on frozen sp_v31a_h2v2d_s2 (and s0) vs frozen v15b_h2v1 & v7a:
  1. s2_sync_soft (waist_w=0.15, kp=0.80, ki=0.35, slew=0.14 -> aims for jerk <= 35.0 on s2!)
  2. s2_sync_arm  (waist_w=0.00, kp=1.05, ki=0.50, slew=0.16)
  3. s2_sync_w20  (waist_w=0.20, kp=1.15, ki=0.55, slew=0.18)
  4. s2_sync_w30  (waist_w=0.30, kp=1.35, ki=0.70, slew=0.20)
  5. s0_sync_w20  (same on s0, where base jerk is 24-31 -> huge jerk headroom!)
  6. s0_sync_w30  (strong on s0!)
"""
import json
import torch
import move_lang
from diag_punch_aiming import test_causal_target_shift, test_live_fight_aiming
from diag_s33_stage0 import eval_live_h2h_and_pq
from ring import Ring


def main():
    dev, N = "cuda:0", 128
    lang, lk = move_lang.load("logs/move_v1.pt", dev)
    ring = Ring(N, "logs/h2_v2d_ar18/ckpt_002500.pt", "data/box_h2", dev, ckpt_blue="logs/h2_v1/ckpt_008000.pt")
    ring.reset = lambda i: None

    base_s2 = "logs/planner_sp_v31a_h2v2d_s2.pt"
    base_s0 = "logs/planner_sp_v31a_h2v2d_v15b.pt"
    foe_v15 = "logs/planner_sp_v15b_jerk28w2.pt"
    foe_v7a = {"kind": "planner", "path": "logs/planner_sp_v7a_guard.pt"}

    configs = [
        ("s2_sync_soft", base_s2, "sync_soft"),
        ("s2_sync_arm",  base_s2, "sync_arm"),
        ("s2_sync_w20",  base_s2, "sync_w20"),
        ("s2_sync_w30",  base_s2, "sync_w30"),
        ("s0_sync_w20",  base_s0, "sync_w20"),
        ("s0_sync_w30",  base_s0, "sync_w30"),
    ]

    for nm, ppath, spec in configs:
        r_h2h = eval_live_h2h_and_pq(ring, lang, lk, ppath, foe_v15, ik_cfg_str=spec)
        r_aim = test_live_fight_aiming(ring, lang, lk, {"kind": "planner", "path": ppath, "u_clip": 1.8, "ik_aim": spec}, foe_v7a, bouts=128)
        r_caus = test_causal_target_shift(ring, lang, lk, ppath, bouts=128, ik_aim_spec=spec)
        gains = {mv: (r_caus[mv]["within_move_gain_y"], r_caus[mv]["within_move_gain_z"]) for mv in r_caus}
        row = {
            "h2h": r_h2h,
            "v7a_25cm": r_aim["within_25cm_head_pct"],
            "v7a_conn": r_aim["connect_pct"],
            "v7a_med_d_cm": round(r_aim["dist_to_head_m"]["med"] * 100, 1),
            "v7a_lat_y_cm": round(r_aim["abs_lat_y_err_m"]["med"] * 100, 1),
            "v7a_z_err_cm": round(r_aim["height_z_err_m"]["med"] * 100, 1),
            "causal_yz": gains,
        }
        print(f"V4_{nm}:", json.dumps(row), flush=True)
    print("READY_S33_SYNC_IK", flush=True)


if __name__ == "__main__":
    main()
