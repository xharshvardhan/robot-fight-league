"""Fast 90-second Stage 0B probe after fixing the leg-joint clamp bug in StrikeIKHook.

Prints H2 action_scale alpha on arm/waist joints, then sweeps 5 clean StrikeIKHook configs
(strictly ONE change on frozen sp_v31a_h2v2d_s2.pt on h2_v2d_ar18 vs frozen v15b_h2v1 & v7a):
  1. base (no IK)
  2. arm_soft  (waist_w=0.0, kp=0.75, ki=0.25, retract_k=0.75, max_slew=0.14, dq_max=0.55)
  3. arm_med   (waist_w=0.0, kp=1.05, ki=0.42, retract_k=0.95, max_slew=0.18, dq_max=0.70)
  4. waist_med (waist_w=0.25, kp=1.00, ki=0.40, retract_k=0.95, max_slew=0.18, dq_max=0.70, waist_max=0.35)
  5. waist_hi  (waist_w=0.35, kp=1.25, ki=0.55, retract_k=1.10, max_slew=0.22, dq_max=0.85, waist_max=0.42)
  6. s0_waist_med: same waist_med on sp_v31a_h2v2d_v15b (s0, jerk 24-31 -> huge jerk headroom!)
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

    alphas = {jn: round(float(ring.alpha[i].item()), 4) for i, jn in enumerate(ring.robot.joint_names)}
    print("H2_ALPHA:", json.dumps(alphas), flush=True)

    base_s2 = "logs/planner_sp_v31a_h2v2d_s2.pt"
    base_s0 = "logs/planner_sp_v31a_h2v2d_v15b.pt"
    foe_v15 = "logs/planner_sp_v15b_jerk28w2.pt"
    foe_v7a = {"kind": "planner", "path": "logs/planner_sp_v7a_guard.pt"}

    configs = [
        ("s2_base", base_s2, ""),
        ("s2_arm_soft", base_s2, "waist_w=0.0,kp=0.75,ki=0.25,retract_k=0.75,lam=0.14,max_slew=0.14,dq_max=0.55,punch_through=0.04"),
        ("s2_arm_med", base_s2, "waist_w=0.0,kp=1.05,ki=0.42,retract_k=0.95,lam=0.12,max_slew=0.18,dq_max=0.70,punch_through=0.05"),
        ("s2_waist_med", base_s2, "waist_w=0.25,kp=1.00,ki=0.40,retract_k=0.95,lam=0.12,max_slew=0.18,dq_max=0.70,waist_max=0.35,punch_through=0.05"),
        ("s2_waist_hi", base_s2, "waist_w=0.35,kp=1.25,ki=0.55,retract_k=1.10,lam=0.11,max_slew=0.22,dq_max=0.85,waist_max=0.42,punch_through=0.06"),
        ("s0_base", base_s0, ""),
        ("s0_waist_med", base_s0, "waist_w=0.25,kp=1.00,ki=0.40,retract_k=0.95,lam=0.12,max_slew=0.18,dq_max=0.70,waist_max=0.35,punch_through=0.05"),
    ]

    rep = {}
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
        rep[nm] = row
        print(f"PROBE_{nm}:", json.dumps(row), flush=True)
    print("READY_S33_IK_PROBE", flush=True)


if __name__ == "__main__":
    main()
