"""Unified panel, H2H, head-aiming audit, and 72 s film renderer for BoxPilot checkpoints."""
import argparse
import json
import math
import os
import re
import subprocess

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Driver, Pilot, Steady, hint_of, load_brain
from diag_s45_pilot_base import flamingo_masks, make_starts, place_pair
from pilot_box_train import BoxPilotDriver, load_box_pilot
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from render import two_robot_xml
from ring import CLOSE_LO, SIZE, STRIKE_V, STRIKER, Ring, _heading, _yaw
from skill_vocab import load_skill_vocab


@torch.no_grad()
def run_box_pilot_match(ring, lang, lk, red_pol, red_hab, foe_spec, bouts=256, seconds=9.0, seed=0, measure_aim=False, film_out=""):
    dev = ring.dev
    N, T = bouts, int(seconds * 50)
    m = ring.motion
    g, xy_r, hd_r, xy_b, hd_b = make_starts(ring, N, seed=seed)
    place_pair(ring, g["red"], g["blue"], xy_r, hd_r, xy_b, hd_b)

    z0_r = lang.write(move_lang.commands(m, g["red"], lk["G"]))
    z0_b = lang.write(move_lang.commands(m, g["blue"], lk["G"]))
    red = BoxPilotDriver(red_pol, red_hab, ring, "red", lang, z0_r, delay=5, sample=False, learn=False)

    blue = None
    foe_kind = foe_spec["kind"]
    if foe_kind == "box_pilot":
        blue = BoxPilotDriver(foe_spec["pol"], foe_spec["hab"], ring, "blue", lang, z0_b, delay=5, sample=False, learn=False)
    elif foe_kind == "pilot":
        fn = foe_spec["net"]
        blue = Driver(fn, ring, "blue", lang, z0_b, hint_of(m, ring.graph["track"], g["blue"], fn.k) if isinstance(fn, Pilot) else None, delay=5, sample=False, learn=False)
    elif foe_kind == "planner":
        blue = PlannerDriver(foe_spec["net"], foe_spec["ck"], foe_spec["sk"], foe_spec["sck"], ring, "blue", lang, z0_b, delay=1, tau=0.85, u_clip=1.8, sample=False)

    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone = torch.tensor([bool(re.search("head|d435|mid360|torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    head_zone = torch.tensor([bool(re.search("head|d435|mid360", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    left_mask = torch.tensor(["left" in x for x in parts], device=dev)
    bn = [x.split("/")[-1] for x in ring.scene["blue"].body_names]
    head_idx = bn.index(next(b for b in bn if b in ("head_yaw_link", "head_link")))
    torso_idx = bn.index("torso_link")

    steady = Steady(ring)
    tot_w, tot_b = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    own = torch.zeros(len(parts), device=dev)
    ever = torch.zeros(N, 2, dtype=torch.bool, device=dev)
    floor = torch.zeros(N, 2, device=dev)
    tangled = torch.zeros(N, device=dev)
    f19_sum = f15_sum = 0.0
    drawn = {}
    aim_records = []
    if measure_aim:
        in_p = torch.zeros(N, 2, dtype=torch.bool, device=dev)
        p_best_hd = torch.full((N, 2), 9.0, device=dev)
        p_best_zn = torch.full((N, 2), 9.0, device=dev)
        p_peak_v = torch.zeros(N, 2, device=dev)
        p_ext_ticks = torch.zeros(N, 2, device=dev)
        p_hit = torch.zeros(N, 2, dtype=torch.bool, device=dev)
        p_fy = torch.zeros(N, 2, device=dev)
        p_hy = torch.zeros(N, 2, device=dev)
        p_fz = torch.zeros(N, 2, device=dev)
        p_hz = torch.zeros(N, 2, device=dev)
        p_max_x = torch.full((N, 2), -9.0, device=dev)
    frames, hits = [], []

    for t in range(T):
        red.clock = torch.stack((torch.full((N,), t / T, device=dev), (tot_w - tot_b) / 50.0), -1)
        red.step()
        if blue is not None:
            if foe_kind == "pilot":
                if t % 100 == 0:
                    k_c = torch.randint(5, (N,), device=dev)
                    drawn[1] = torch.stack(((k_c == 1) | (k_c == 2), k_c >= 3, k_c < 0, k_c < 0), -1).float()
                blue.cmd = drawn[1]
            elif foe_kind == "box_pilot":
                blue.clock = torch.stack((torch.full((N,), t / T, device=dev), (tot_b - tot_w) / 50.0), -1)
            blue.step()
        ring.contacts = []
        ring.tick()
        steady.see(("red",))
        m19, m15 = flamingo_masks(ring, "red")
        f19_sum += float(m19.float().mean())
        f15_sum += float(m15.float().mean())

        hit_hand_now = torch.zeros(N, 2, dtype=torch.bool, device=dev)
        if ring.contacts:
            call = torch.cat(ring.contacts)
            call = call[striker[call[:, 6].long()] & zone[call[:, 3].long()]]
            mine = call[call[:, 5] == 1]
            imp_m = ((mine[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * mine[:, 0]
            own.index_add_(0, mine[:, 6].long(), imp_m)
            if measure_aim and len(mine):
                for h_i, is_l in ((0, True), (1, False)):
                    sel_h = (left_mask[mine[:, 6].long()] == is_l) & (mine[:, 1] > CLOSE_LO)
                    if sel_h.any():
                        hit_hand_now[mine[sel_h, 4].long(), h_i] = True
            for tot, hit_side in ((tot_w, 1), (tot_b, 0)):
                c = call[call[:, 5] == hit_side]
                tot.index_add_(0, c[:, 4].long(), ((c[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * c[:, 0])

        if measure_aim:
            pr, Rr, vr = ring.world("red")[:3]
            Rb = ring.world("blue")[1]
            wp, wv = ring.limbs_now("red")
            Ht = _yaw(_heading(Rr)).transpose(-1, -2)
            hp_loc = mv3(Ht[:, None], wp[:, :2] - pr[:, None])
            hv_loc = mv3(Ht[:, None], wv[:, :2] - vr[:, None])
            bp_w = ring.scene["blue"].data.body_link_pos_w
            tgt_h = bp_w[:, head_idx]
            tgt_c = bp_w[:, torso_idx] + 0.15 * Rb[:, :, 2]
            ht_loc = mv3(Ht, tgt_h - pr)
            dist_h = (wp[:, :2] - tgt_h[:, None]).norm(dim=-1)
            dist_z = torch.minimum(dist_h, (wp[:, :2] - tgt_c[:, None]).norm(dim=-1))
            fast = (hv_loc[..., 0] > 2.0 * SIZE) | (hp_loc[..., 0] > 0.45)

            started = fast & ~in_p
            if started.any():
                p_best_hd = torch.where(started, dist_h, p_best_hd)
                p_best_zn = torch.where(started, dist_z, p_best_zn)
                p_peak_v = torch.where(started, hv_loc[..., 0], p_peak_v)
                p_ext_ticks = torch.where(started, (hp_loc[..., 0] > 0.42).float(), p_ext_ticks)
                p_hit = torch.where(started, hit_hand_now, p_hit)
                p_max_x = torch.where(started, hp_loc[..., 0], p_max_x)
                p_fy = torch.where(started, hp_loc[..., 1], p_fy)
                p_hy = torch.where(started, ht_loc[:, 1:2].expand(-1, 2), p_hy)
                p_fz = torch.where(started, hp_loc[..., 2], p_fz)
                p_hz = torch.where(started, ht_loc[:, 2:3].expand(-1, 2), p_hz)
            cont = fast & in_p
            if cont.any():
                p_best_hd = torch.where(cont, torch.minimum(p_best_hd, dist_h), p_best_hd)
                p_best_zn = torch.where(cont, torch.minimum(p_best_zn, dist_z), p_best_zn)
                p_peak_v = torch.where(cont, torch.maximum(p_peak_v, hv_loc[..., 0]), p_peak_v)
                p_ext_ticks = torch.where(cont, p_ext_ticks + (hp_loc[..., 0] > 0.42).float(), p_ext_ticks)
                p_hit = torch.where(cont, p_hit | hit_hand_now, p_hit)
                bx = cont & (hp_loc[..., 0] > p_max_x)
                p_max_x = torch.where(bx, hp_loc[..., 0], p_max_x)
                p_fy = torch.where(bx, hp_loc[..., 1], p_fy)
                p_hy = torch.where(bx, ht_loc[:, 1:2].expand(-1, 2), p_hy)
                p_fz = torch.where(bx, hp_loc[..., 2], p_fz)
                p_hz = torch.where(bx, ht_loc[:, 2:3].expand(-1, 2), p_hz)
            ended = ~fast & in_p
            if ended.any():
                bi, hi = ended.nonzero(as_tuple=True)
                keep = p_peak_v[bi, hi] > 2.0 * SIZE
                if keep.any():
                    for b_k, h_k in zip(bi[keep].tolist(), hi[keep].tolist()):
                        aim_records.append((h_k, float(p_best_hd[b_k, h_k]), float(p_best_zn[b_k, h_k]),
                                            float(p_peak_v[b_k, h_k]), float(p_ext_ticks[b_k, h_k]) * 20.0,
                                            int(p_hit[b_k, h_k]), float(p_fy[b_k, h_k]), float(p_hy[b_k, h_k]),
                                            float(p_fz[b_k, h_k]), float(p_hz[b_k, h_k])))
            in_p = fast

        pw, pb = ring.world("red")[0], ring.world("blue")[0]
        dn = torch.stack((pw[:, 2] < 0.4 * SIZE, pb[:, 2] < 0.4 * SIZE), -1)
        ever |= dn
        floor += dn.float()
        tangled += ((pw[:, :2] - pb[:, :2]).norm(dim=-1) < 0.45 * SIZE).float()
        if film_out:
            frames.append([torch.cat((w[0], mat_to_quat(w[1]), w[4]), -1)[:8].cpu().numpy() for w in (ring.world("red"), ring.world("blue"))])
            hits.append((tot_w[:8].cpu().numpy().copy(), tot_b[:8].cpu().numpy().copy()))

    ring.command.clear()
    st = steady.report()
    res = {
        "bouts": N, "landed": round(float(tot_w.mean()), 1), "taken": round(float(tot_b.mean()), 1),
        "net": round(float((tot_w - tot_b).mean()), 1), "win_rate": round(float((tot_w > tot_b).float().mean()), 3),
        "left_arm": round(float(own[left_mask].sum() / own.sum().clamp(min=1e-6)), 3),
        "jerk": st["joint_jerk_rad_s2"], "flat_feet": st["both_feet_planted"],
        "white_down": round(float(ever[:, 0].float().mean()), 3), "blue_down": round(float(ever[:, 1].float().mean()), 3),
        "floor_time": round(float(floor.mean() / T), 3), "tangled": round(float(tangled.mean() / T), 3),
        "lean_deg": st["lean_deg"], "flamingo_19_pct": round(100.0 * f19_sum / T, 3), "flamingo_15_pct": round(100.0 * f15_sum / T, 3),
    }
    if measure_aim and aim_records:
        arr = np.array(aim_records)
        def corr(x, y):
            return 0.0 if (len(x) < 3 or x.std() < 1e-6 or y.std() < 1e-6) else round(float(np.corrcoef(x, y)[0, 1]), 3)
        res["aim"] = {
            "punches_per_bout": round(len(arr) / N, 2),
            "left_punch_share": round(float((arr[:, 0] == 0).mean()), 3),
            "within_10cm_head_pct": round(float((arr[:, 1] < 0.10).mean()), 3),
            "within_25cm_head_pct": round(float((arr[:, 1] < 0.25).mean()), 3),
            "connect_pct": round(float(arr[:, 5].mean()), 3),
            "mean_dist_head_cm": round(float(arr[:, 1].mean()) * 100, 1),
            "mean_peak_speed_ms": round(float(arr[:, 3].mean()), 2),
            "mean_ext_dwell_ms": round(float(arr[:, 4].mean()), 1),
            "corr_y": corr(arr[:, 6], arr[:, 7]), "corr_z": corr(arr[:, 8], arr[:, 9]),
        }
    if film_out:
        model = mujoco.MjModel.from_xml_string(two_robot_xml(ring.robot, False, 1.0, False))
        model.vis.headlight.ambient[:] = 0.45
        model.vis.headlight.diffuse[:] = 0.55
        data = mujoco.MjData(model)
        Wd, Hd = 1280, 720
        renderer = mujoco.Renderer(model, Hd, Wd)
        cam = mujoco.MjvCamera()
        cam.distance, cam.elevation = 4.6, -10.0
        font = ImageFont.load_default(size=22)
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{Wd}x{Hd}", "-r", "25",
                               "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", film_out], stdin=subprocess.PIPE)
        nq = 7 + ring.J
        for i in range(min(N, 8)):
            for t in range(0, T, 2):
                data.qpos[:nq], data.qpos[nq:2 * nq] = frames[t][0][i], frames[t][1][i]
                mujoco.mj_forward(model, data)
                mid = 0.5 * (frames[t][0][i][:3] + frames[t][1][i][:3])
                cam.lookat[:] = [mid[0], mid[1], 0.95]
                dxy = frames[t][1][i][:2] - frames[t][0][i][:2]
                cam.azimuth = math.degrees(math.atan2(dxy[1], dxy[0])) + 90.0
                renderer.update_scene(data, cam)
                img = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(img)
                draw.rectangle([10, 10, 560, 44], fill=(0, 0, 0))
                draw.text((18, 16), f"Bout {i+1}  t={t/50:.1f}s   W:{hits[t][0][i]:.1f}  B:{hits[t][1][i]:.1f}", fill=(255, 255, 255), font=font)
                ff.stdin.write(np.asarray(img).tobytes())
        ff.stdin.close()
        ff.wait()
        print("wrote", film_out, flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt", default="logs/h2_v2d_ar18/ckpt_002500.pt")
    ap.add_argument("--ckpt_foe", default="logs/h2_v1/ckpt_008000.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--bouts", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--film_out", default="")
    ap.add_argument("--tsv_out", required=True)
    a = ap.parse_args()

    dev = "cuda:0"
    lang, lk = move_lang.load(a.lang, dev)
    red_pol, red_hab, rck = load_box_pilot(a.pilot, dev)

    def load_pl(p):
        pn, pck = load_planner(p, dev)
        sk, sck = load_skill_vocab(pck["skill"], dev)
        return {"kind": "planner", "net": pn, "ck": pck, "sk": sk, "sck": sck}

    foes_v1 = [
        ("brawler", {"kind": "pilot", "net": load_brain("logs/view1/pilot_0150.pt", dev)[0]}),
        ("best", {"kind": "pilot", "net": load_brain("logs/view3/pilot_0150.pt", dev)[0]}),
        ("circle", {"kind": "pilot", "net": load_brain("logs/circle/pilot_0060.pt", dev)[0]}),
        ("clips", {"kind": "clips"}),
        ("v15b_h2v1", load_pl("logs/planner_sp_v15b_jerk28w2.pt")),
        ("sp_v31a_s0", load_pl("logs/planner_sp_v31a_h2v2d_v15b.pt")),
        ("sp_v41a_kl0", load_pl("logs/planner_sp_v41a_kl0.pt")),
    ]

    ring = Ring(a.bouts, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt_foe)
    ring.reset = lambda i: None
    rows = []
    report = {"fighter": a.name, "pilot": a.pilot, "ckpt": a.ckpt, "ckpt_foe": a.ckpt_foe, "matches": {}}
    for fn, fspec in foes_v1:
        r = run_box_pilot_match(ring, lang, lk, red_pol, red_hab, fspec, bouts=a.bouts, seconds=9.0, seed=a.seed, measure_aim=(fn == "v15b_h2v1"))
        report["matches"][fn] = r
        rows.append((a.name, fn, r))
        print(f"MATCH {a.name} vs {fn}: {json.dumps(r)}", flush=True)
    del ring
    torch.cuda.empty_cache()

    # Symmetric self-play (both sides on white's tracker!)
    ring_sym = Ring(a.bouts, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt)
    ring_sym.reset = lambda i: None
    r_sym = run_box_pilot_match(ring_sym, lang, lk, red_pol, red_hab, {"kind": "box_pilot", "pol": red_pol, "hab": red_hab}, bouts=a.bouts, seconds=9.0, seed=a.seed)
    report["matches"]["self"] = r_sym
    rows.append((a.name, "self", r_sym))
    print(f"MATCH {a.name} vs self: {json.dumps(r_sym)}", flush=True)
    del ring_sym
    torch.cuda.empty_cache()

    with open(a.tsv_out, "w") as f:
        f.write("fighter\topponent\tlanded\ttaken\tnet\twin_rate\tleft_arm\tjerk\tflat_feet\twhite_down\tblue_down\tfloor_time\ttangled\tlean_deg\tflam19\tflam15\n")
        for nm, fn, r in rows:
            f.write("\t".join(map(str, (
                nm, fn, r["landed"], r["taken"], r["net"], r["win_rate"], r["left_arm"],
                r["jerk"], r["flat_feet"], r["white_down"], r["blue_down"], r["floor_time"],
                r["tangled"], r["lean_deg"], r["flamingo_19_pct"], r["flamingo_15_pct"]
            ))) + "\n")

    if a.film_out:
        ring_f = Ring(8, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt_foe)
        ring_f.reset = lambda i: None
        rf = run_box_pilot_match(ring_f, lang, lk, red_pol, red_hab, dict(foes_v1)["v15b_h2v1"], bouts=8, seconds=9.0, seed=a.seed, measure_aim=True, film_out=a.film_out)
        report["film_v15b"] = rf
        print("FILM_SUMMARY:", json.dumps(rf), flush=True)
        del ring_f

    print("BOX_PILOT_PANEL_JSON:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
