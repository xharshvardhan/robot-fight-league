"""Presentation Showcase Renderer (Session 51 — Visual-Only Ring, Gloves, Multi-Camera, Real-Simulator HUD).

Renders the current leader (e.g. sp_v15b_jerk28w2) vs a frozen opponent (e.g. sp_v12b_feet) on untouched
frozen h2_v1 with ZERO physics or policy changes:
  - Visual-only square boxing ring (6.2 m x 6.2 m canvas, apron, 4 corner posts, 3 colored ropes; contype=0)
  - Visual-only red/blue boxing gloves attached to wrist_yaw links (contype=0)
  - 3 rotating broadcast camera angles per bout (CAM 1 RINGSIDE SIDE, CAM 2 3/4 CORNER, CAM 3 HIGH OVERHEAD)
  - 100% real simulator HUD overlays:
      * HEALTH (HP): 100% * max(0, 1 - taken_clean_Ns / HP_CAP), HP_CAP = 25.0 N.s speed-gated striker->zone impulse
      * POWER (PWR): Real peak-hold recent clean landed impact impulse (N.s, 0..10 N.s scale, 0.8 s decay + bout max)
      * STRENGTH / SPEED (STR / SPD): Real mean normalized joint effort |a_prev| (%) & live peak fist velocity (m/s)

NOTE: Presentation-only. Not a fighter change; no "better" call derives from visual overlays.
"""
import argparse
import json
import math
import os
import re
import subprocess
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Steady
from planner_panel import PlannerDriver
from planner_pretrain import load_planner
from render import two_robot_xml
from ring import CLOSE_LO, SIZE, STRIKE_V, STRIKER, Ring
from skill_vocab import load_skill_vocab


HP_CAP_NS = 25.0       # Clean speed-gated impulse (N.s) corresponding to 100% HP depletion in a 9 s showcase bout
PWR_SCALE_NS = 10.0    # Single-impact impulse scale (N.s) for full 100% POWER bar
SPD_SCALE_MS = 6.0     # Fist speed scale (m/s) for full 100% SPEED bar
RING_HALF = 3.1        # 6.2 m x 6.2 m square boxing ring (approx 20 ft pro ring)


def inject_ring_and_gloves_xml(base_xml: str) -> str:
    """Add purely visual (contype=0 conaffinity=0) square boxing ring, ropes, corner posts, and boxing gloves."""
    root = ET.fromstring(base_xml)
    wb = root.find("worldbody")
    assert wb is not None, "Missing <worldbody> in two_robot_xml"

    ring_body = ET.SubElement(wb, "body", {"name": "boxing_ring_visual", "pos": "0 0 0"})

    def add_geom(parent, **attrs):
        attrs.setdefault("contype", "0")
        attrs.setdefault("conaffinity", "0")
        attrs.setdefault("group", "0")
        ET.SubElement(parent, "geom", attrs)

    # Outer dark apron & championship canvas mat (slightly above z=0 plane to prevent z-fighting)
    add_geom(ring_body, name="ring_apron", type="box", pos="0 0 0.001",
             size=f"{RING_HALF + 0.55} {RING_HALF + 0.55} 0.001", rgba="0.14 0.16 0.22 1")
    add_geom(ring_body, name="ring_canvas", type="box", pos="0 0 0.003",
             size=f"{RING_HALF} {RING_HALF} 0.002", rgba="0.88 0.86 0.82 1")
    # Crisp inner fighting square border lines on canvas
    b_in = RING_HALF - 0.18
    for idx, (x0, y0, x1, y1) in enumerate((
        (-b_in, -b_in, b_in, -b_in), (b_in, -b_in, b_in, b_in),
        (b_in, b_in, -b_in, b_in), (-b_in, b_in, -b_in, -b_in),
    )):
        add_geom(ring_body, name=f"ring_line_{idx}", type="capsule",
                 fromto=f"{x0} {y0} 0.006 {x1} {y1} 0.006", size="0.015", rgba="0.20 0.24 0.34 1")
    # Subtle center ring circle mark
    add_geom(ring_body, name="ring_center_mark", type="cylinder",
             pos="0 0 0.0055", size="0.55 0.001", rgba="0.78 0.76 0.72 1")

    # 4 corner posts (Red/White corner, Blue corner, 2 neutral white/silver corners)
    corners = [
        (-RING_HALF, -RING_HALF, "0.80 0.14 0.14 1", "corner_red"),
        (RING_HALF, RING_HALF, "0.14 0.36 0.82 1", "corner_blue"),
        (-RING_HALF, RING_HALF, "0.92 0.92 0.94 1", "corner_n1"),
        (RING_HALF, -RING_HALF, "0.92 0.92 0.94 1", "corner_n2"),
    ]
    for cx, cy, rgba, nm in corners:
        add_geom(ring_body, name=f"{nm}_post", type="cylinder",
                 pos=f"{cx} {cy} 0.78", size="0.075 0.78", rgba="0.18 0.18 0.20 1")
        add_geom(ring_body, name=f"{nm}_pad", type="cylinder",
                 pos=f"{cx * 0.97:.3f} {cy * 0.97:.3f} 0.90", size="0.095 0.56", rgba=rgba)

    # 3 horizontal ropes on all 4 sides (bottom blue, middle white, top red)
    rope_specs = [
        (0.55, "0.16 0.38 0.82 1", "bot"),
        (0.95, "0.96 0.96 0.96 1", "mid"),
        (1.35, "0.82 0.16 0.16 1", "top"),
    ]
    sides_xy = [
        (-RING_HALF, -RING_HALF, RING_HALF, -RING_HALF, "s"),
        (RING_HALF, -RING_HALF, RING_HALF, RING_HALF, "e"),
        (RING_HALF, RING_HALF, -RING_HALF, RING_HALF, "n"),
        (-RING_HALF, RING_HALF, -RING_HALF, -RING_HALF, "w"),
    ]
    for z_r, rgba, rnm in rope_specs:
        for x0, y0, x1, y1, snm in sides_xy:
            add_geom(ring_body, name=f"rope_{rnm}_{snm}", type="capsule",
                     fromto=f"{x0} {y0} {z_r} {x1} {y1} {z_r}", size="0.018", rgba=rgba)

    # Attach visual boxing gloves to every wrist_yaw body (first 2 = WHITE fighter -> crimson gloves; next 2 = BLUE -> royal blue gloves)
    wrist_bodies = [b for b in root.iter("body") if "wrist_yaw" in b.attrib.get("name", "")]
    for idx, b in enumerate(wrist_bodies):
        is_white_fighter = idx < (len(wrist_bodies) // 2)
        glove_rgba = "0.82 0.12 0.12 1" if is_white_fighter else "0.10 0.34 0.86 1"
        cuff_rgba = "0.95 0.95 0.95 1" if is_white_fighter else "0.10 0.16 0.32 1"
        add_geom(b, name=f"glove_pad_{idx}", type="ellipsoid",
                 pos="0.045 0.0 0.0", size="0.078 0.066 0.064", rgba=glove_rgba)
        add_geom(b, name=f"glove_cuff_{idx}", type="cylinder",
                 pos="-0.015 0.0 0.0", quat="0.7071 0 0.7071 0", size="0.048 0.032", rgba=cuff_rgba)
    print(f"VISUAL_XML_READY: {len(wrist_bodies)} wrist bodies gloved, square ring {2*RING_HALF:.1f}m with 3 ropes & 4 corner posts", flush=True)
    return ET.tostring(root, encoding="unicode")


def draw_bar(draw, x, y, w, h, frac, fg, bg=(35, 38, 46), border=(180, 185, 195), rtl=False):
    frac = max(0.0, min(1.0, float(frac)))
    draw.rectangle((x, y, x + w, y + h), fill=bg, outline=border, width=1)
    fill_w = int(round((w - 2) * frac))
    if fill_w > 0:
        if rtl:
            draw.rectangle((x + w - 1 - fill_w, y + 1, x + w - 1, y + h - 1), fill=fg)
        else:
            draw.rectangle((x + 1, y + 1, x + 1 + fill_w, y + h - 1), fill=fg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="logs/h2_v1/ckpt_008000.pt")
    ap.add_argument("--ckpt_foe", default="logs/h2_v1/ckpt_008000.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--planner", default="logs/planner_sp_v15b_jerk28w2.pt")
    ap.add_argument("--foe", default="logs/planner_sp_v12b_feet.pt")
    ap.add_argument("--name", default="sp_v15b_jerk28w2")
    ap.add_argument("--foe_name", default="sp_v12b_feet")
    ap.add_argument("--bouts", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=9.0)
    ap.add_argument("--tau", type=float, default=0.85)
    ap.add_argument("--u_clip", type=float, default=1.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="~/showcase_v15b_vs_v12b_ring.mp4")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = "cuda:0"
    N, T = a.bouts, int(a.seconds * 50)
    ring = Ring(N, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt_foe)
    lang, lk = move_lang.load(a.lang, dev)
    pnet, pck = load_planner(a.planner, dev)
    sk, sck = load_skill_vocab(pck["skill"], dev)
    fnet, fck = load_planner(a.foe, dev)
    fsk, fsck = load_skill_vocab(fck["skill"], dev)

    m = ring.motion
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone = torch.tensor([bool(re.search("head|d435|mid360|torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    ids = torch.arange(N, device=dev)
    ring.reset = lambda i: None

    frames = []
    hud_rec = []  # per tick: dict of arrays [N] for real simulator HUD quantities

    with torch.no_grad():
        # Exact planner_panel.py --mix starts
        g = {s: ring.starts[torch.randint(len(ring.starts), (N,), device=dev)] for s in ("red", "blue")}
        r = SIZE * (0.8 + 0.9 * torch.rand(N, device=dev))
        th = math.radians(40.0) * (2 * torch.rand(N, device=dev) - 1)
        wild = torch.rand(N, device=dev) < 0.25
        r = torch.where(wild, SIZE * (0.6 + 0.4 * torch.rand(N, device=dev)), r)
        turn = lambda: torch.where(wild, math.radians(130), math.radians(30)) * (2 * torch.rand(N, device=dev) - 1)  # noqa: E731
        hd_r = turn() * wild
        xy_b, hd_b = torch.stack((r * torch.cos(th), r * torch.sin(th)), -1), th + math.pi + turn()
        xy_r = torch.zeros(N, 2, device=dev)
        odd = (torch.arange(N, device=dev) % 2 == 1)
        xy_r, xy_b = torch.where(odd[:, None], xy_b, xy_r), torch.where(odd[:, None], xy_r, xy_b)
        hd_r, hd_b = torch.where(odd, hd_b, hd_r), torch.where(odd, hd_r, hd_b)
        for s, xy, hd in (("red", xy_r, hd_r), ("blue", xy_b, hd_b)):
            ring._anchor(s, ids, g[s], xy, hd)
            p, R, v, w, q, qd = m.ref_state(g[s])
            e = ring.scene[s]
            e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
            e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
            e.write_joint_position_to_sim(q)
            e.write_joint_velocity_to_sim(qd)
            e.set_joint_position_target(q)
        ring.seen.clear()
        ring.sim.forward()
        ring.fresh[:] = True

        z_red = lang.write(move_lang.commands(m, g["red"], lk["G"]))
        z_blue = lang.write(move_lang.commands(m, g["blue"], lk["G"]))
        red = PlannerDriver(pnet, pck, sk, sck, ring, "red", lang, z_red, delay=1, tau=a.tau, u_clip=a.u_clip, sample=True)
        blue = PlannerDriver(fnet, fck, fsk, fsck, ring, "blue", lang, z_blue, delay=1, tau=a.tau, u_clip=a.u_clip, sample=True)

        steady = Steady(ring)
        tot_w = torch.zeros(N, device=dev)
        tot_b = torch.zeros(N, device=dev)
        pwr_w = torch.zeros(N, device=dev)      # decaying recent clean hit impulse (N.s)
        pwr_b = torch.zeros(N, device=dev)
        max_pwr_w = torch.zeros(N, device=dev)  # bout peak single clean hit impulse (N.s)
        max_pwr_b = torch.zeros(N, device=dev)
        spd_ema_w = torch.zeros(N, device=dev)  # smoothed real peak fist speed (m/s)
        spd_ema_b = torch.zeros(N, device=dev)
        str_ema_w = torch.zeros(N, device=dev)  # smoothed real actuator effort |a_prev| (normalized)
        str_ema_b = torch.zeros(N, device=dev)
        ever = torch.zeros(N, 2, dtype=torch.bool, device=dev)

        for t in range(T):
            red.step()
            blue.step()
            ring.contacts = []
            ring.tick()
            steady.see(("red",))

            # Decay recent power meter (~0.8 s decay time constant at 50 Hz)
            pwr_w *= 0.965
            pwr_b *= 0.965
            if ring.contacts:
                call = torch.cat(ring.contacts)
                call = call[striker[call[:, 6].long()] & zone[call[:, 3].long()]]
                for tot, pwr, mpwr, hit_side in ((tot_w, pwr_w, max_pwr_w, 1), (tot_b, pwr_b, max_pwr_b, 0)):
                    c = call[call[:, 5] == hit_side]
                    if len(c):
                        sc = ((c[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * c[:, 0]
                        env_i = c[:, 4].long()
                        tot.index_add_(0, env_i, sc)
                        tick_hit = torch.zeros(N, device=dev)
                        tick_hit.index_add_(0, env_i, sc)
                        pwr.copy_(torch.maximum(pwr, tick_hit))
                        mpwr.copy_(torch.maximum(mpwr, tick_hit))

            # Real live fist speed (m/s) and real normalized joint effort |a_prev|
            lv_w = ring.limbs_now("red")[1][:, :2].norm(dim=-1).amax(-1)
            lv_b = ring.limbs_now("blue")[1][:, :2].norm(dim=-1).amax(-1)
            spd_ema_w = 0.80 * spd_ema_w + 0.20 * lv_w
            spd_ema_b = 0.80 * spd_ema_b + 0.20 * lv_b
            eff_w = ring.a_prev["red"].abs().mean(-1).clamp(0.0, 2.0) / 1.5
            eff_b = ring.a_prev["blue"].abs().mean(-1).clamp(0.0, 2.0) / 1.5
            str_ema_w = 0.85 * str_ema_w + 0.15 * eff_w
            str_ema_b = 0.85 * str_ema_b + 0.15 * eff_b

            wr, wb = ring.world("red"), ring.world("blue")
            ever |= torch.stack((wr[0][:, 2] < 0.4 * SIZE, wb[0][:, 2] < 0.4 * SIZE), -1)
            frames.append([torch.cat((w[0], mat_to_quat(w[1]), w[4]), -1).cpu().numpy() for w in (wr, wb)])
            hud_rec.append({
                "tot_w": tot_w.cpu().numpy().copy(),
                "tot_b": tot_b.cpu().numpy().copy(),
                "pwr_w": pwr_w.cpu().numpy().copy(),
                "pwr_b": pwr_b.cpu().numpy().copy(),
                "mpwr_w": max_pwr_w.cpu().numpy().copy(),
                "mpwr_b": max_pwr_b.cpu().numpy().copy(),
                "spd_w": spd_ema_w.cpu().numpy().copy(),
                "spd_b": spd_ema_b.cpu().numpy().copy(),
                "str_w": str_ema_w.cpu().numpy().copy(),
                "str_b": str_ema_b.cpu().numpy().copy(),
            })
        ring.command.clear()

    st = steady.report()
    summary = {
        "bouts": N, "fighter": a.name, "opponent": a.foe_name,
        "white_landed_Ns": round(float(tot_w.mean().item()), 1),
        "blue_landed_Ns": round(float(tot_b.mean().item()), 1),
        "white_net_Ns": round(float((tot_w - tot_b).mean().item()), 1),
        "white_wins_on_impulse": round(float((tot_w > tot_b).float().mean().item()), 3),
        "white_ever_down": round(float(ever[:, 0].float().mean().item()), 3),
        "blue_ever_down": round(float(ever[:, 1].float().mean().item()), 3),
        "max_single_hit_w_Ns": round(float(max_pwr_w.max().item()), 2),
        "max_single_hit_b_Ns": round(float(max_pwr_b.max().item()), 2),
        "steadiness": st,
        "hud_rules": {
            "health": f"100% * max(0, 1 - taken_clean_Ns / {HP_CAP_NS})",
            "power": f"peak-hold recent clean hit impulse (N.s, decay 0.965/tick) / {PWR_SCALE_NS} N.s",
            "strength": "EMA(|a_prev| / 1.5) normalized joint actuator effort",
            "speed": f"EMA(max L/R wrist speed m/s) / {SPD_SCALE_MS} m/s",
        },
    }
    print("SHOWCASE_SUMMARY:", json.dumps(summary), flush=True)

    # Render presentation video with visual-only ring + gloves + 3 rotating cameras + real HUD
    out_path = os.path.expanduser(a.out)
    xml_str = inject_ring_and_gloves_xml(two_robot_xml(ring.robot, False, 1.0, False))
    model = mujoco.MjModel.from_xml_string(xml_str)
    model.vis.headlight.ambient[:] = 0.50
    model.vis.headlight.diffuse[:] = 0.60
    data = mujoco.MjData(model)
    Wd, Hd = 1280, 720
    renderer, cam = mujoco.Renderer(model, Hd, Wd), mujoco.MjvCamera()

    try:
        font_lg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
        font_md = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except Exception:
        font_lg = ImageFont.load_default(size=20)
        font_md = ImageFont.load_default(size=15)
        font_sm = ImageFont.load_default(size=13)

    # 3 Broadcast Camera Angles (offset azimuth from pair line, elevation deg, distance m, label)
    CAM_PRESETS = [
        (90.0, -12.0, 4.4, "CAM 1: RINGSIDE"),
        (52.0, -16.0, 4.1, "CAM 2: 3/4 CORNER"),
        (118.0, -35.0, 5.2, "CAM 3: OVERHEAD"),
    ]

    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{Wd}x{Hd}", "-r", "25", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", out_path],
        stdin=subprocess.PIPE,
    )
    nq = 7 + ring.J

    for i in range(N):
        # Compute bout-average midpoint so both fighters stay centered cleanly inside the visual 6.2 m square ring
        mids = np.array([(frames[t][0][i, :2] + frames[t][1][i, :2]) * 0.5 for t in range(0, T, 2)])
        bout_off = mids.mean(axis=0)
        # Smooth pair azimuth across bout to prevent jittery camera spin
        az_smooth = None

        for t in range(0, T, 2):
            q_w = frames[t][0][i].copy()
            q_b = frames[t][1][i].copy()
            q_w[:2] -= bout_off
            q_b[:2] -= bout_off
            data.qpos[:nq] = q_w
            data.qpos[nq:2 * nq] = q_b
            mujoco.mj_kinematics(model, data)

            mid = (q_w[:2] + q_b[:2]) * 0.5
            d = q_b[:2] - q_w[:2]
            az_raw = float(np.degrees(np.arctan2(d[1], d[0])))
            if az_smooth is None:
                az_smooth = az_raw
            else:
                diff = (az_raw - az_smooth + 180.0) % 360.0 - 180.0
                az_smooth += 0.12 * diff

            # Rotate cleanly through all 3 camera angles within each 9 s bout (3.0 s per shot, staggered per bout)
            shot_idx = (i + (t // 150)) % 3
            az_off, elev, dist, cam_label = CAM_PRESETS[shot_idx]
            cam.azimuth = az_smooth + az_off
            cam.elevation = elev
            cam.distance = dist
            cam.lookat[:] = [mid[0], mid[1], 0.72 * SIZE]

            renderer.update_scene(data, camera=cam)
            img = Image.fromarray(renderer.render()).convert("RGBA")

            # Semi-transparent top broadcast HUD panel
            overlay = Image.new("RGBA", (Wd, Hd), (0, 0, 0, 0))
            od = ImageDraw.Draw(overlay)
            od.rectangle((18, 12, Wd - 18, 118), fill=(12, 15, 22, 195), outline=(70, 78, 96, 220), width=1)
            od.rectangle((Wd // 2 - 120, 12, Wd // 2 + 120, 118), fill=(22, 26, 36, 220), outline=(95, 104, 124, 230), width=1)
            img = Image.alpha_composite(img, overlay).convert("RGB")
            draw = ImageDraw.Draw(img)

            h = hud_rec[t]
            hp_w = max(0.0, 1.0 - float(h["tot_b"][i]) / HP_CAP_NS)
            hp_b = max(0.0, 1.0 - float(h["tot_w"][i]) / HP_CAP_NS)
            pw_w = min(1.0, float(h["pwr_w"][i]) / PWR_SCALE_NS)
            pw_b = min(1.0, float(h["pwr_b"][i]) / PWR_SCALE_NS)
            st_w = min(1.0, float(h["str_w"][i]))
            st_b = min(1.0, float(h["str_b"][i]))
            sp_w = min(1.0, float(h["spd_w"][i]) / SPD_SCALE_MS)
            sp_b = min(1.0, float(h["spd_b"][i]) / SPD_SCALE_MS)

            # WHITE (LEFT PANEL, red gloves)
            lx = 34
            draw.text((lx, 18), f"WHITE (RED GLOVES)  {a.name}", fill=(245, 245, 248), font=font_md)
            draw.text((lx + 320, 19), f"HP {int(round(100 * hp_w)):3d}% | LANDED {h['tot_w'][i]:4.1f} N.s", fill=(255, 210, 120), font=font_sm)
            draw_bar(draw, lx, 40, 470, 18, hp_w, fg=(225, 65, 58) if hp_w < 0.35 else (62, 205, 110))
            draw.text((lx, 63), f"PWR {h['pwr_w'][i]:3.1f} (pk {h['mpwr_w'][i]:3.1f})", fill=(215, 220, 230), font=font_sm)
            draw_bar(draw, lx + 130, 65, 100, 12, pw_w, fg=(245, 165, 45))
            draw.text((lx + 245, 63), f"STR {int(round(100 * st_w)):2d}%", fill=(215, 220, 230), font=font_sm)
            draw_bar(draw, lx + 318, 65, 152, 12, st_w, fg=(230, 95, 85))
            draw.text((lx, 86), f"FIST SPD {h['spd_w'][i]:3.1f} m/s", fill=(185, 200, 225), font=font_sm)
            draw_bar(draw, lx + 130, 88, 340, 11, sp_w, fg=(95, 195, 245))

            # BLUE (RIGHT PANEL, blue gloves)
            rx = Wd - 34 - 470
            draw.text((rx, 18), f"BLUE  {a.foe_name}", fill=(120, 175, 255), font=font_md)
            draw.text((rx + 285, 19), f"HP {int(round(100 * hp_b)):3d}% | LANDED {h['tot_b'][i]:4.1f} N.s", fill=(255, 210, 120), font=font_sm)
            draw_bar(draw, rx, 40, 470, 18, hp_b, fg=(225, 65, 58) if hp_b < 0.35 else (70, 145, 250), rtl=True)
            draw.text((rx, 63), f"PWR {h['pwr_b'][i]:3.1f} (pk {h['mpwr_b'][i]:3.1f})", fill=(215, 220, 230), font=font_sm)
            draw_bar(draw, rx + 130, 65, 100, 12, pw_b, fg=(245, 165, 45))
            draw.text((rx + 245, 63), f"STR {int(round(100 * st_b)):2d}%", fill=(215, 220, 230), font=font_sm)
            draw_bar(draw, rx + 318, 65, 152, 12, st_b, fg=(90, 150, 250))
            draw.text((rx, 86), f"FIST SPD {h['spd_b'][i]:3.1f} m/s", fill=(185, 200, 225), font=font_sm)
            draw_bar(draw, rx + 130, 88, 340, 11, sp_b, fg=(95, 195, 245))

            # CENTER CLOCK & CAMERA BADGE
            draw.text((Wd // 2 - 58, 22), f"BOUT {i + 1} / {N}", fill=(245, 245, 248), font=font_lg)
            draw.text((Wd // 2 - 36, 52), f"{t * 0.02:4.1f} s", fill=(255, 220, 110), font=font_lg)
            draw.text((Wd // 2 - 82, 86), cam_label, fill=(150, 220, 175), font=font_md)

            ff.stdin.write(np.asarray(img).tobytes())

    ff.stdin.close()
    ff.wait()
    print("WROTE_SHOWCASE:", out_path, flush=True)


if __name__ == "__main__":
    main()
