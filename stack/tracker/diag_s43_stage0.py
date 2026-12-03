"""Session 43 Stage 0 Side-by-Side Jerk & Amplitude Gate (diag_s43_stage0.py, ~4 min on the training machine).

Grades skill_ar_v2.pt (at proto_blend = 1.0, 0.85, 0.70) strictly side-by-side against skill_v4.pt
on EVERY locked Stage 0 bar (fixed, NEVER relaxed):
  - stab9_jerk <= 39.5 (u=0), stab9_stand >= 0.990 (u=0) & >= 0.980 (u=0.3)
  - step_back <= -15.0 cm, circle_left >= +18.0 cm, circle_right <= -15.0 cm, footwork planted <= 0.86
  - slip_left_h10 >= +14.0 cm, slip_right_h10 <= -14.0 cm, duck_weave_h10 in [-24.0, -18.0] cm (0% falls)
  - zero-RL live jerk <= 33.5 AND down == 0.0%
Prints explicit per-move jerk & amplitude comparison table vs skill_v4 so smoothness cannot hide small motion.
"""
import argparse
import json

import torch

import move_lang
from diag_s42_stage0 import live_probe
from label_moves import H, MOVE_ID, label_motion_lib
from planner_pretrain import load_planner
from ring import Ring
from skill_flow import benchmark_book
from skill_vocab import load_skill_vocab


def summarize_side_by_side(name, b, b_v4):
    s = b["stability_9s"]
    f2, f3, f1 = b["F2_footwork"], b["F3_defence"], b["F1_punches"]
    v4_s, v4_f2, v4_f3, v4_f1 = b_v4["stability_9s"], b_v4["F2_footwork"], b_v4["F3_defence"], b_v4["F1_punches"]
    checks = {
        "stab9_jerk_le39.5": s["ustd_0.0"]["jerk"] <= 39.5,
        "stab9_stand0_ge99": s["ustd_0.0"]["stand"] >= 0.990,
        "stab9_stand3_ge98": s["ustd_0.3"]["stand"] >= 0.980,
        "step_back_le-15": f2["step_back"]["dx_cm"] <= -15.0,
        "circle_L_ge18": f2["circle_left"]["dy_cm"] >= 18.0,
        "circle_R_le-15": f2["circle_right"]["dy_cm"] <= -15.0,
        "fw_planted_le86": max(f2[k]["planted"] for k in ("step_in", "step_back", "circle_left", "circle_right")) <= 0.86,
        "slip_L_h10_ge14": f3["slip_left_h10"]["head_dy_cm"] >= 14.0,
        "slip_R_h10_le-14": f3["slip_right_h10"]["head_dy_cm"] <= -14.0,
        "duck_h10_in_18_24": (-24.0 <= f3["duck_weave_h10"]["head_dz_cm"] <= -18.0) and (f3["duck_weave_h10"]["stand"] >= 1.0),
    }
    comp = {
        "name": name,
        "pass_all_bench": all(checks.values()),
        "checks": checks,
        "stab9_vs_v4": {
            "jerk_0": [s["ustd_0.0"]["jerk"], v4_s["ustd_0.0"]["jerk"]],
            "stand_0": [s["ustd_0.0"]["stand"], v4_s["ustd_0.0"]["stand"]],
            "stand_3": [s["ustd_0.3"]["stand"], v4_s["ustd_0.3"]["stand"]],
            "stand_8": [s["ustd_0.8"]["stand"], v4_s["ustd_0.8"]["stand"]],
            "lean_0": [s["ustd_0.0"]["lean"], v4_s["ustd_0.0"]["lean"]],
        },
        "footwork_amp_jerk_vs_v4": {
            "step_in": {"dx": [f2["step_in"]["dx_cm"], v4_f2["step_in"]["dx_cm"]], "planted": [f2["step_in"]["planted"], v4_f2["step_in"]["planted"]], "jerk": [f2["step_in"]["jerk"], v4_f2["step_in"]["jerk"]]},
            "step_back": {"dx": [f2["step_back"]["dx_cm"], v4_f2["step_back"]["dx_cm"]], "planted": [f2["step_back"]["planted"], v4_f2["step_back"]["planted"]], "jerk": [f2["step_back"]["jerk"], v4_f2["step_back"]["jerk"]]},
            "circle_left": {"dy": [f2["circle_left"]["dy_cm"], v4_f2["circle_left"]["dy_cm"]], "planted": [f2["circle_left"]["planted"], v4_f2["circle_left"]["planted"]], "jerk": [f2["circle_left"]["jerk"], v4_f2["circle_left"]["jerk"]]},
            "circle_right": {"dy": [f2["circle_right"]["dy_cm"], v4_f2["circle_right"]["dy_cm"]], "planted": [f2["circle_right"]["planted"], v4_f2["circle_right"]["planted"]], "jerk": [f2["circle_right"]["jerk"], v4_f2["circle_right"]["jerk"]]},
        },
        "defence_amp_jerk_vs_v4": {
            "slip_left_h10": {"dy": [f3["slip_left_h10"]["head_dy_cm"], v4_f3["slip_left_h10"]["head_dy_cm"]], "jerk": [f3["slip_left_h10"]["jerk"], v4_f3["slip_left_h10"]["jerk"]]},
            "slip_right_h10": {"dy": [f3["slip_right_h10"]["head_dy_cm"], v4_f3["slip_right_h10"]["head_dy_cm"]], "jerk": [f3["slip_right_h10"]["jerk"], v4_f3["slip_right_h10"]["jerk"]]},
            "duck_weave_h10": {"dz": [f3["duck_weave_h10"]["head_dz_cm"], v4_f3["duck_weave_h10"]["head_dz_cm"]], "stand": [f3["duck_weave_h10"]["stand"], v4_f3["duck_weave_h10"]["stand"]], "jerk": [f3["duck_weave_h10"]["jerk"], v4_f3["duck_weave_h10"]["jerk"]]},
        },
        "punches_spd_reach_jerk_vs_v4": {
            nm: {
                "spd": [f1[nm]["spd_peak"], v4_f1[nm]["spd_peak"]],
                "reach": [f1[nm]["reach_x_cm"], v4_f1[nm]["reach_x_cm"]],
                "dwell": [f1[nm]["dwell_ms"], v4_f1[nm]["dwell_ms"]],
                "jerk": [f1[nm]["jerk"], v4_f1[nm]["jerk"]],
            }
            for nm in ("jab_head", "cross_head", "rear_hook", "rear_uppercut", "cross_body")
        },
    }
    return comp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="logs/h2_v2d_ar18/ckpt_002500.pt")
    ap.add_argument("--ckpt_foe", default="logs/h2_v1/ckpt_008000.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--ar_skill", default="logs/skill_ar_v2.pt")
    ap.add_argument("--n", type=int, default=128)
    a = ap.parse_args()

    dev, N = "cuda:0", a.n
    ring = Ring(N, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt_foe)
    lang, lk = move_lang.load(a.lang, dev)
    ring.reset = lambda i: None
    bn = [x.split("/")[-1] for x in ring.scene["red"].body_names]
    head_idx = bn.index(next(b for b in bn if b in ("head_yaw_link", "head_link")))

    sk_v4, sck_v4 = load_skill_vocab("logs/skill_v4.pt", dev)
    am = list(sck_v4["active_moves"])
    m = ring.motion
    allf = torch.arange(m.root_p.shape[0], device=dev)
    zs = torch.cat([lang.write(move_lang.commands(m, x, lk["G"])) for x in allf.split(8192)])
    raw_labels = label_motion_lib(m, ring.limbs, h=H, extended=False)
    left = m.clip_end[m.clip_id] - allf
    held = m.clip_id % 10 == 0
    g_pool = allf[(left > H + 1) & held & (raw_labels == MOVE_ID["bounce_guard"])]
    torch.manual_seed(0)
    g_eval = g_pool[torch.randint(len(g_pool), (N,), device=dev)]

    v15_net, v15_ck = load_planner("logs/planner_sp_v15b_jerk28w2.pt", dev)
    v15_sk, v15_sck = load_skill_vocab(v15_ck["skill"], dev)
    v15_obj = (v15_net, v15_ck, v15_sk, v15_sck)

    b_v4 = benchmark_book(ring, lang, zs, sk_v4, am, g_eval, head_idx, eps_mode="prior")
    print("BENCH_skill_v4:", json.dumps(b_v4), flush=True)

    sk_ar, sck_ar = load_skill_vocab(a.ar_skill, dev)
    for pb in (1.0, 0.85, 0.70):
        sk_ar.proto_blend = pb
        b_ar = benchmark_book(ring, lang, zs, sk_ar, am, g_eval, head_idx, eps_mode="prior")
        tag = f"skill_ar_v2_pb{int(pb * 100)}"
        print(f"BENCH_{tag}:", json.dumps(b_ar), flush=True)
        print(f"SIDEBYSIDE_{tag}:", json.dumps(summarize_side_by_side(tag, b_ar, b_v4)), flush=True)
        for ptag, pp in [
            ("v41a_u0", "logs/planner_sp_v41a_kl0.pt"),
            ("v38b_u0", "logs/planner_sp_v38b_int_mh2.pt"),
        ]:
            print("AR_LIVE:", json.dumps(live_probe(ring, lang, lk, pp, sk_ar, sck_ar, v15_obj, head_idx, f"{tag}_{ptag}", zero_all_u=True)), flush=True)

    print("READY_S43_STAGE0", flush=True)


if __name__ == "__main__":
    main()
