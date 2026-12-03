"""Fast 2-minute Stage 0C probe: Direct 4-DOF Operational-Space Minimum-Jerk Arm-IK (ik_aim v3)!

Tests 5 clean DirectStrikeIKHook settings on frozen sp_v31a_h2v2d_s2 (and s0) vs frozen v15b_h2v1 & v7a:
  1. s2_direct_soft  (blend=0.75, waist=0.00, t_pk=9 -> ultra-smooth low jerk)
  2. s2_direct_med   (blend=0.90, waist=0.00, t_pk=8 -> pure 4-DOF arm snap)
  3. s2_direct_waist (blend=0.90, waist=0.24, t_pk=8 -> 4-DOF arm snap + shoulder-turn waist yaw!)
  4. s2_direct_fast  (blend=0.95, waist=0.28, t_pk=7 -> explosive 140 ms boxing snap!)
  5. s0_direct_waist (same on s0, where base jerk is 24-31 -> huge jerk margin!)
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
        ("s2_direct_soft",  base_s2, "direct_soft"),
        ("s2_direct_med",   base_s2, "direct_med"),
        ("s2_direct_waist", base_s2, "direct_waist"),
        ("s2_direct_fast",  base_s2, "direct_fast"),
        ("s0_direct_waist", base_s0, "direct_waist"),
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
        print(f"V3_{nm}:", json.dumps(row), flush=True)
    print("READY_S33_DIRECT_IK", flush=True)


if __name__ == "__main__":
    main()
