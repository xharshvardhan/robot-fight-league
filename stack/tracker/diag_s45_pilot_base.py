"""Session 45 Stage 0A — Existing 50 Hz Pilot ('windup') 2-Judge Baseline on h2_v2d_ar18.

Evaluates logs/windup/pilot_0060.pt on h2_v2d_ar18 (VIEW=140 SEE=1 ROCK=0, BM_CONTACT_Z=0.065,
opponents on frozen h2_v1, plus symmetric self_sym both on h2_v2d_ar18):
  1. Full panel: brawler, best, circle, clips, self_sym, self_h2v1, plus H2H vs v15b_h2v1, sp_v31a_s0, sp_v41a_kl0.
  2. Live head-aiming & punch mechanics audit vs v15b_h2v1 (<10 cm, <25 cm to real head_yaw_link,
     connect_pct, peak_speed, ext_dwell_ms, corr_y, corr_z, flamingo_19, flamingo_15).
  3. Renders 72.0 s (8 bouts x 9 s, 1280x720, 25 fps, h264) film vs v15b_h2v1 for 10 fps Video Coach!
"""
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
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from render import two_robot_xml
from ring import CLOSE_LO, FALL_Z, SIZE, STRIKE_V, STRIKER, Ring, _heading, _yaw
from skill_vocab import load_skill_vocab


def flamingo_masks(ring, side):
    p, R, v = ring.world(side)[:3]
    lp = ring.limbs_now(side)[0]
    ank_z = lp[:, 2:, 2]
    slow = v[:, :2].norm(dim=-1) < 0.15
    lean = torch.rad2deg(torch.acos(R[:, 2, 2].clamp(-1, 1)))
    bad_posture = slow | (lean > 18.0)
    f19 = (ank_z.amax(-1) > 0.19 * SIZE) & (ank_z.amin(-1) < 0.11 * SIZE) & bad_posture
    f15 = (ank_z.amax(-1) > 0.15 * SIZE) & (ank_z.amin(-1) < 0.11 * SIZE) & bad_posture
    return f19, f15


def place_pair(ring, g_r, g_b, xy_r, hd_r, xy_b, hd_b):
    m = ring.motion
    ids = torch.arange(ring.N, device=ring.dev)
    for s, g, xy, hd in (("red", g_r, xy_r, hd_r), ("blue", g_b, xy_b, hd_b)):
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


def make_starts(ring, N, seed=0):
    dev = ring.dev
    torch.manual_seed(seed)
    g = {s: ring.starts[torch.randint(len(ring.starts), (N,), device=dev)] for s in ("red", "blue")}
    r = SIZE * (0.8 + 0.9 * torch.rand(N, device=dev))
    th = math.radians(40.0) * (2 * torch.rand(N, device=dev) - 1)
    wild = torch.rand(N, device=dev) < 0.25
    r = torch.where(wild, SIZE * (0.6 + 0.4 * torch.rand(N, device=dev)), r)
    turn = lambda: torch.where(wild, math.radians(130), math.radians(30)) * (2 * torch.rand(N, device=dev) - 1)
    hd_r = turn() * wild
    xy_b = torch.stack((r * torch.cos(th), r * torch.sin(th)), -1)
    hd_b = th + math.pi + turn()
    xy_r = torch.zeros(N, 2, device=dev)
    odd = (torch.arange(N, device=dev) % 2 == 1)
    xy_r, xy_b = torch.where(odd[:, None], xy_b, xy_r), torch.where(odd[:, None], xy_r, xy_b)
    hd_r, hd_b = torch.where(odd, hd_b, hd_r), torch.where(odd, hd_r, hd_b)
    return g, xy_r, hd_r, xy_b, hd_b


@torch.no_grad()
def run_match(ring, lang, lk, red_net, foe_spec, bouts=256, seconds=9.0, seed=0, measure_aim=False, film_out=""):
    dev = ring.dev
    N, T = bouts, int(seconds * 50)
    assert ring.N == N
    m = ring.motion
    g, xy_r, hd_r, xy_b, hd_b = make_starts(ring, N, seed=seed)
    place_pair(ring, g["red"], g["blue"], xy_r, hd_r, xy_b, hd_b)

    z0_r = lang.write(move_lang.commands(m, g["red"], lk["G"]))
    z0_b = lang.write(move_lang.commands(m, g["blue"], lk["G"]))
    red = Driver(red_net, ring, "red", lang, z0_r, hint_of(m, ring.graph["track"], g["red"], red_net.k) if isinstance(red_net, Pilot) else None, delay=5, sample=False, learn=False)

    blue = None
    foe_kind = foe_spec["kind"]
    if foe_kind == "pilot":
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
    head_taken = torch.zeros(N, device=dev)
    own = torch.zeros(len(parts), device=dev)
    ever = torch.zeros(N, 2, dtype=torch.bool, device=dev)
    floor = torch.zeros(N, 2, device=dev)
    tangled = torch.zeros(N, device=dev)
    f19_sum = f15_sum = 0.0
    drawn = {}

    # Aiming & dwell trackers (same definition as diag_punch_aiming.py: forward hand speed > 2.0*SIZE = 2.7 m/s)
    aim_records = []
    if measure_aim:
        in_p = torch.zeros(N, 2, dtype=torch.bool, device=dev)
        p_best_hd = torch.full((N, 2), 9.0, device=dev)
        p_best_zn = torch.full((N, 2), 9.0, device=dev)
        p_peak_v = torch.zeros(N, 2, device=dev)
        p_ext_ticks = torch.zeros(N, 2, device=dev)
        p_hit = torch.zeros(N, 2, dtype=torch.bool, device=dev)
        p_fy_at_pk = torch.zeros(N, 2, device=dev)
        p_hy_at_pk = torch.zeros(N, 2, device=dev)
        p_fz_at_pk = torch.zeros(N, 2, device=dev)
        p_hz_at_pk = torch.zeros(N, 2, device=dev)
        p_x_short = torch.zeros(N, 2, device=dev)
        p_max_x = torch.full((N, 2), -9.0, device=dev)

    frames, hits = [], []

    def told(who, t):
        if t % 100 == 0:
            k = torch.randint(5, (N,), device=dev)
            drawn[who] = torch.stack(((k == 1) | (k == 2), k >= 3, k < 0, k < 0), -1).float()
        return drawn[who]

    for t in range(T):
        red.cmd = told(0, t)
        red.step()
        if blue is not None:
            if foe_kind == "pilot":
                blue.cmd = told(1, t)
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
            c_hd = call[(call[:, 5] == 0) & head_zone[call[:, 3].long()]]
            if len(c_hd):
                head_taken.index_add_(0, c_hd[:, 4].long(), ((c_hd[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * c_hd[:, 0])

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
            dist_c = (wp[:, :2] - tgt_c[:, None]).norm(dim=-1)
            dist_z = torch.minimum(dist_h, dist_c)
            fast = (hv_loc[..., 0] > 2.0 * SIZE) | (hp_loc[..., 0] > 0.45)

            started = fast & ~in_p
            if started.any():
                p_best_hd = torch.where(started, dist_h, p_best_hd)
                p_best_zn = torch.where(started, dist_z, p_best_zn)
                p_peak_v = torch.where(started, hv_loc[..., 0], p_peak_v)
                p_ext_ticks = torch.where(started, (hp_loc[..., 0] > 0.42).float(), p_ext_ticks)
                p_hit = torch.where(started, hit_hand_now, p_hit)
                p_max_x = torch.where(started, hp_loc[..., 0], p_max_x)
                p_fy_at_pk = torch.where(started, hp_loc[..., 1], p_fy_at_pk)
                p_hy_at_pk = torch.where(started, ht_loc[:, 1:2].expand(-1, 2), p_hy_at_pk)
                p_fz_at_pk = torch.where(started, hp_loc[..., 2], p_fz_at_pk)
                p_hz_at_pk = torch.where(started, ht_loc[:, 2:3].expand(-1, 2), p_hz_at_pk)
                p_x_short = torch.where(started, ht_loc[:, 0:1].expand(-1, 2) - hp_loc[..., 0], p_x_short)

            cont = fast & in_p
            if cont.any():
                p_best_hd = torch.where(cont, torch.minimum(p_best_hd, dist_h), p_best_hd)
                p_best_zn = torch.where(cont, torch.minimum(p_best_zn, dist_z), p_best_zn)
                p_peak_v = torch.where(cont, torch.maximum(p_peak_v, hv_loc[..., 0]), p_peak_v)
                p_ext_ticks = torch.where(cont, p_ext_ticks + (hp_loc[..., 0] > 0.42).float(), p_ext_ticks)
                p_hit = torch.where(cont, p_hit | hit_hand_now, p_hit)
                better_x = cont & (hp_loc[..., 0] > p_max_x)
                p_max_x = torch.where(better_x, hp_loc[..., 0], p_max_x)
                p_fy_at_pk = torch.where(better_x, hp_loc[..., 1], p_fy_at_pk)
                p_hy_at_pk = torch.where(better_x, ht_loc[:, 1:2].expand(-1, 2), p_hy_at_pk)
                p_fz_at_pk = torch.where(better_x, hp_loc[..., 2], p_fz_at_pk)
                p_hz_at_pk = torch.where(better_x, ht_loc[:, 2:3].expand(-1, 2), p_hz_at_pk)
                p_x_short = torch.where(better_x, ht_loc[:, 0:1].expand(-1, 2) - hp_loc[..., 0], p_x_short)

            ended = ~fast & in_p
            if ended.any():
                bi, hi = ended.nonzero(as_tuple=True)
                keep = p_peak_v[bi, hi] > 2.0 * SIZE
                if keep.any():
                    bi, hi = bi[keep], hi[keep]
                    for b_k, h_k in zip(bi.tolist(), hi.tolist()):
                        aim_records.append((
                            h_k,
                            float(p_best_hd[b_k, h_k]),
                            float(p_best_zn[b_k, h_k]),
                            float(p_peak_v[b_k, h_k]),
                            float(p_ext_ticks[b_k, h_k]) * 20.0,
                            int(p_hit[b_k, h_k]),
                            float(p_fy_at_pk[b_k, h_k]),
                            float(p_hy_at_pk[b_k, h_k]),
                            float(p_fz_at_pk[b_k, h_k]),
                            float(p_hz_at_pk[b_k, h_k]),
                            float(p_x_short[b_k, h_k]),
                        ))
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
        "bouts": N,
        "landed": round(float(tot_w.mean()), 1),
        "taken": round(float(tot_b.mean()), 1),
        "head_taken": round(float(head_taken.mean()), 1),
        "net": round(float((tot_w - tot_b).mean()), 1),
        "win_rate": round(float((tot_w > tot_b).float().mean()), 3),
        "left_arm": round(float(own[left_mask].sum() / own.sum().clamp(min=1e-6)), 3),
        "jerk": st["joint_jerk_rad_s2"],
        "flat_feet": st["both_feet_planted"],
        "white_down": round(float(ever[:, 0].float().mean()), 3),
        "blue_down": round(float(ever[:, 1].float().mean()), 3),
        "floor_time": round(float(floor.mean() / T), 3),
        "tangled": round(float(tangled.mean() / T), 3),
        "lean_deg": st["lean_deg"],
        "flamingo_19_pct": round(100.0 * f19_sum / T, 3),
        "flamingo_15_pct": round(100.0 * f15_sum / T, 3),
    }

    if measure_aim and aim_records:
        arr = np.array(aim_records)
        def corr(a, b):
            if len(a) < 3 or a.std() < 1e-6 or b.std() < 1e-6:
                return 0.0
            return round(float(np.corrcoef(a, b)[0, 1]), 3)
        res["aim"] = {
            "punches_total": int(len(arr)),
            "punches_per_bout": round(len(arr) / N, 2),
            "left_punch_share": round(float((arr[:, 0] == 0).mean()), 3),
            "within_10cm_head_pct": round(float((arr[:, 1] < 0.10).mean()), 3),
            "within_18cm_head_pct": round(float((arr[:, 1] < 0.18).mean()), 3),
            "within_25cm_head_pct": round(float((arr[:, 1] < 0.25).mean()), 3),
            "within_25cm_zone_pct": round(float((arr[:, 2] < 0.25).mean()), 3),
            "connect_pct": round(float(arr[:, 5].mean()), 3),
            "mean_dist_head_cm": round(float(arr[:, 1].mean()) * 100, 1),
            "med_dist_head_cm": round(float(np.median(arr[:, 1])) * 100, 1),
            "mean_x_short_cm": round(float(arr[:, 10].mean()) * 100, 1),
            "mean_peak_speed_ms": round(float(arr[:, 3].mean()), 2),
            "mean_ext_dwell_ms": round(float(arr[:, 4].mean()), 1),
            "corr_fist_y_vs_head_y": corr(arr[:, 6], arr[:, 7]),
            "corr_fist_z_vs_head_z": corr(arr[:, 8], arr[:, 9]),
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
    ap.add_argument("--pilot", default="logs/windup/pilot_0060.pt")
    ap.add_argument("--name", default="pilot_windup_v2d")
    ap.add_argument("--ckpt", default="logs/h2_v2d_ar18/ckpt_002500.pt")
    ap.add_argument("--ckpt_foe", default="logs/h2_v1/ckpt_008000.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--bouts", type=int, default=256)
    ap.add_argument("--film_out", default="~/show_pilot_windup_v2d_vs_v15b_h2v1.mp4")
    ap.add_argument("--tsv_out", default="~/panel_pilot_windup_v2d.tsv")
    a = ap.parse_args()

    dev = "cuda:0"
    lang, lk = move_lang.load(a.lang, dev)
    red_net, _ = load_brain(a.pilot, dev)

    def load_pl(p):
        pn, pck = load_planner(p, dev)
        sk, sck = load_skill_vocab(pck["skill"], dev)
        return {"kind": "planner", "net": pn, "ck": pck, "sk": sk, "sck": sck}

    foes_v1 = [
        ("brawler", {"kind": "pilot", "net": load_brain("logs/view1/pilot_0150.pt", dev)[0]}),
        ("best", {"kind": "pilot", "net": load_brain("logs/view3/pilot_0150.pt", dev)[0]}),
        ("circle", {"kind": "pilot", "net": load_brain("logs/circle/pilot_0060.pt", dev)[0]}),
        ("clips", {"kind": "clips"}),
        ("self_h2v1", {"kind": "pilot", "net": red_net}),
        ("v15b_h2v1", load_pl("logs/planner_sp_v15b_jerk28w2.pt")),
        ("sp_v31a_s0", load_pl("logs/planner_sp_v31a_h2v2d_v15b.pt")),
        ("sp_v41a_kl0", load_pl("logs/planner_sp_v41a_kl0.pt")),
    ]

    ring = Ring(a.bouts, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt_foe)
    ring.reset = lambda i: None

    rows = []
    report = {"fighter": a.name, "pilot": a.pilot, "ckpt": a.ckpt, "ckpt_foe": a.ckpt_foe, "matches": {}}
    for fn, fspec in foes_v1:
        r = run_match(ring, lang, lk, red_net, fspec, bouts=a.bouts, seconds=9.0, seed=0, measure_aim=(fn == "v15b_h2v1"))
        report["matches"][fn] = r
        rows.append((a.name, fn, r))
        print(f"MATCH {a.name} vs {fn}: {json.dumps(r)}", flush=True)
    del ring
    torch.cuda.empty_cache()

    # Symmetric self-play (both sides on a.ckpt)
    ring_sym = Ring(a.bouts, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt)
    ring_sym.reset = lambda i: None
    r_sym = run_match(ring_sym, lang, lk, red_net, {"kind": "pilot", "net": red_net}, bouts=a.bouts, seconds=9.0, seed=0)
    report["matches"]["self_sym"] = r_sym
    rows.append((a.name, "self_sym", r_sym))
    print(f"MATCH {a.name} vs self_sym: {json.dumps(r_sym)}", flush=True)
    del ring_sym
    torch.cuda.empty_cache()

    # Write TSV (flam19_pct and flam15_pct are explicit percentages of ticks, e.g. 0.063 = 0.063%)
    with open(a.tsv_out, "w") as f:
        f.write("fighter\topponent\tlanded\ttaken\tnet\twin_rate\tleft_arm\tjerk\tflat_feet\twhite_down\tblue_down\tfloor_time\ttangled\tlean_deg\tflam19_pct\tflam15_pct\n")
        for nm, fn, r in rows:
            f.write("\t".join(map(str, (
                nm, fn, r["landed"], r["taken"], r["net"], r["win_rate"], r["left_arm"],
                r["jerk"], r["flat_feet"], r["white_down"], r["blue_down"], r["floor_time"],
                r["tangled"], r["lean_deg"], r["flamingo_19_pct"], r["flamingo_15_pct"]
            ))) + "\n")

    # Render 72 s film (8 bouts x 9 s) vs v15b_h2v1 on frozen h2_v1
    if a.film_out:
        ring_f = Ring(8, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt_foe)
        ring_f.reset = lambda i: None
        v15b_spec = dict(foes_v1)["v15b_h2v1"]
        rf = run_match(ring_f, lang, lk, red_net, v15b_spec, bouts=8, seconds=9.0, seed=0, measure_aim=True, film_out=a.film_out)
        report["film_v15b"] = rf
        print("FILM_SUMMARY:", json.dumps(rf), flush=True)
        del ring_f

    print("PILOT_BASE_JSON:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
