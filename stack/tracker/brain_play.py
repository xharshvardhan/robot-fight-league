"""Watch the duplex brain: white is the brain, blue is a clip-driven target. Writes a video of several bouts.

  PYTHONPATH=src:tools MUJOCO_GL=egl python tools/brain_play.py --ckpt <body.pt> --motion_dir data/cmu_h2 --lang logs/move_v0.pt \
      --brain logs/brain_v0/brain_0600.pt --out brain.mp4
"""
import argparse
import json
import math
import re
import subprocess

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Driver, Pilot, Steady, hint_of, load_brain, mates
from render import two_robot_xml
from ring import CLOSE_LO, HEALTH, SIZE, STRIKE_V, STRIKER, Ring, _heading

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--motion_dir", required=True)
ap.add_argument("--lang", required=True)
ap.add_argument("--brain", required=True)
ap.add_argument("--bouts", type=int, default=8)
ap.add_argument("--seconds", type=float, default=3.0)
ap.add_argument("--side", type=float, default=40.0)
ap.add_argument("--blind", action="store_true")
ap.add_argument("--clips", action="store_true", help="both fighters just replay human clips: the baseline for the steadiness numbers")
ap.add_argument("--pairs", action="store_true", help="start every bout from a moment of real sparring, both fighters placed as the two people were")
ap.add_argument("--foe", default=None, help="a second brain checkpoint to drive blue (brain against brain)")
ap.add_argument("--delay", type=int, default=0)
ap.add_argument("--cmd", default="none", choices=["none", "left", "right", "swap", "rand"], help="(rand: each fighter gets its own fresh none/left/right every 2 s) which hand white is told to punch with (swap: the other hand every 2 s)")
ap.add_argument("--aim", default="none", choices=["none", "head", "body", "swap"], help="which target white is told to hit (swap: the other one every 2 s)")
ap.add_argument("--foe_aim", default="none", choices=["none", "head", "body", "swap"])
ap.add_argument("--foe_cmd", default="none", choices=["none", "left", "right", "swap", "rand"])
ap.add_argument("--mix", action="store_true", help="starts as in training: a quarter of bouts begin close and turned any way, the rest with blue up to 30 degrees off")
ap.add_argument("--jitter", action="store_true", help="keep the random exploration jitter on, as in training (off by default)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="brain.mp4")
ap.add_argument("--log", default=None, help="also save what eyes/notation.py needs, for the first 8 bouts, as .npz")
a = ap.parse_args()
torch.manual_seed(a.seed)
dev = "cuda:0"
N, T = a.bouts, int(a.seconds * 50)
ring = Ring(N, a.ckpt, a.motion_dir, dev)
lang, lk = move_lang.load(a.lang, dev)
net, ck = load_brain(a.brain, dev)
foe = None
if a.foe:
    foe = load_brain(a.foe, dev)[0]
m = ring.motion
parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
zone = torch.tensor([bool(re.search("head|d435|mid360|torso|logo|waist|pelvis", x)) for x in parts], device=dev)
striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
ids = torch.arange(N, device=dev)
ring.reset = lambda i: None
frames, hits, rec = [], [], []
with torch.no_grad():
    g = {s: ring.starts[torch.randint(len(ring.starts), (N,), device=dev)] for s in ("red", "blue")}
    r = SIZE * (0.8 + 0.9 * torch.rand(N, device=dev))
    th = math.radians(a.side) * (2 * torch.rand(N, device=dev) - 1)
    hd_r = torch.zeros(N, device=dev)
    if a.mix:
        wild = torch.rand(N, device=dev) < 0.25
        r = torch.where(wild, SIZE * (0.6 + 0.4 * torch.rand(N, device=dev)), r)
        turn = lambda: torch.where(wild, math.radians(130), math.radians(30)) * (2 * torch.rand(N, device=dev) - 1)  # noqa: E731
        hd_r = turn() * wild
    xy_b, hd_b = torch.stack((r * torch.cos(th), r * torch.sin(th)), -1), th + math.pi + (turn() if a.mix else 0.0)
    if a.pairs:
        mate = mates(m)
        duo = torch.arange(len(mate), device=dev)
        duo = duo[(mate >= 0) & (m.clip_end[m.clip_id] - duo > T + 20) & (m.root_p[:, 2] > 0.65 * SIZE)]
        g["red"] = duo[torch.randint(len(duo), (N,), device=dev)]
        g["blue"] = mate[g["red"]]
        rot = -_heading(m.root_R[g["red"]])
        c, sn, d = torch.cos(rot), torch.sin(rot), (m.root_p[g["blue"]] - m.root_p[g["red"]])[:, :2]
        xy_b, hd_b = torch.stack((c * d[:, 0] - sn * d[:, 1], sn * d[:, 0] + c * d[:, 1]), -1), _heading(m.root_R[g["blue"]]) + rot
    xy_r = torch.zeros(N, 2, device=dev)
    odd = (torch.arange(N, device=dev) % 2 == 1)                  # every other bout with the two corners swapped, so neither side is favoured by where it starts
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
    ring.sim.forward()
    ring.fresh[:] = True
    mk = lambda model, s, **kw: Driver(model, ring, s, lang, lang.write(move_lang.commands(m, g[s], lk["G"])),  # noqa: E731
                                       hint_of(m, ring.graph["track"], g[s], model.k) if isinstance(model, Pilot) else None, delay=a.delay, sample=a.jitter, **kw)
    red, blue = mk(net, "red", blind=a.blind), mk(foe, "blue") if foe is not None else None
    steady = Steady(ring)
    total, total_b = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    ever, floor, tangled = torch.zeros(N, 2, dtype=torch.bool, device=dev), torch.zeros(N, 2, device=dev), torch.zeros(N, device=dev)   # what the eye sees first: who went down, for how long, and how long they smothered each other
    own = torch.zeros(len(parts), device=dev)                     # white's own hits by the part that made them
    raw = torch.zeros(len(parts), device=dev)                     # every touch on the other body by part, whatever its speed
    tally = torch.zeros(len(parts), len(parts), device=dev)       # impulse by (part that hit, part it hit), both fighters together
    pick = lambda c, x, y: [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]][0 if c == "none" else 1 + (c == y) if c != "swap" else 1 + (t // 100) % 2]  # noqa: E731
    drawn = {}

    def told(c, aim, who):
        if c != "rand":
            return torch.tensor(pick(c, "left", "right") + pick(aim, "head", "body"), device=dev).expand(N, 4)
        if t % 100 == 0:                                          # as in training: a fifth left to themselves, the rest told left or right
            k = torch.randint(5, (N,), device=dev)
            drawn[who] = torch.stack(((k == 1) | (k == 2), k >= 3, k < 0, k < 0), -1).float()
        return drawn[who]
    for t in range(T):
        if not a.clips:
            red.cmd = told(a.cmd, a.aim, 0)
            red.step()
        if blue:
            blue.cmd = told(a.foe_cmd, a.foe_aim, 1)
            blue.step()
        ring.contacts = []
        took = ring.tick()
        if a.log:                                                 # per control step and side: clip, then force and damage on each part
            rec.append([x[:8].cpu().numpy() for s in ("red", "blue") for x in (m.clip_id[ring.f[s]], ring.force[s], took[s])])
        steady.see(("red", "blue") if foe is not None or a.clips else ("red",))
        if ring.contacts:
            call = torch.cat(ring.contacts)
            raw.index_add_(0, call[:, 6].long(), call[:, 0])
            call = call[striker[call[:, 6].long()] & zone[call[:, 3].long()]]
            mine = call[call[:, 5] == 1]
            own.index_add_(0, mine[:, 6].long(), ((mine[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * mine[:, 0])
            tally.index_put_((call[:, 6].long(), call[:, 3].long()), ((call[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * call[:, 0], accumulate=True)
            for tot, hit_side in ((total, 1), (total_b, 0)):
                c = call[call[:, 5] == hit_side]
                tot.index_add_(0, c[:, 4].long(), ((c[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * c[:, 0])
        pw, pb = ring.world("red")[0], ring.world("blue")[0]
        dn = torch.stack((pw[:, 2] < 0.4 * SIZE, pb[:, 2] < 0.4 * SIZE), -1)
        ever |= dn
        floor += dn.float()
        tangled += ((pw[:, :2] - pb[:, :2]).norm(dim=-1) < 0.45 * SIZE).float()
        frames.append([torch.cat((w[0], mat_to_quat(w[1]), w[4]), -1).cpu().numpy() for w in (ring.world("red"), ring.world("blue"))])
        hits.append((total.cpu().numpy().copy(), total_b.cpu().numpy().copy()))
down = [(ring.world(x)[0][:, 2] < 0.4 * SIZE).float().mean().item() for x in ("red", "blue")]
print(json.dumps({"bouts": N, "white_landed_Ns": round(float(hits[-1][0].mean()), 1), "blue_landed_Ns": round(float(hits[-1][1].mean()), 1),
                  "white_net_Ns": round(float((hits[-1][0] - hits[-1][1]).mean()), 1),
                  "white_left_arm_share": round(float(own[torch.tensor(["left" in x for x in parts], device=dev)].sum() / own.sum().clamp(min=1e-6)), 3),
                  "white_wins_on_impulse": round(float((hits[-1][0] > hits[-1][1]).mean()), 3),
                  "white_ever_down": round(float(ever[:, 0].float().mean()), 3), "blue_ever_down": round(float(ever[:, 1].float().mean()), 3),
                  "floor_time": round(float(floor.mean() / T), 3), "tangled_time": round(float(tangled.mean() / T), 3), "white_down_at_end": round(down[0], 3), "blue_down_at_end": round(down[1], 3)}))
print("steadiness:", json.dumps(steady.report()))
share = lambda x: {parts[i]: round(float(x[i] / x.sum().clamp(min=1e-6)), 3) for i in x.argsort(descending=True)[:6] if x[i] > 0}  # noqa: E731
print("touch_with:", json.dumps(share(raw)), "fast_part_of_touches:", round(float(tally.sum() / raw.sum().clamp(min=1e-6)), 3))
print("hit_with:", json.dumps(share(tally.sum(1))), "hit_on:", json.dumps(share(tally.sum(0))))
if a.log:   # as fight_play.py --log wrote it: arrays are [control step, bout, ...]; red is drawn white; health is what ring's damage rule would leave
    log = {"ended": np.full(min(N, 8), -1), "clips": np.array([*m.names, "brain"]), "parts": np.array(parts)}
    for j, (s, brained) in enumerate((("red", not a.clips), ("blue", foe is not None))):
        clip, force, dmg = (np.stack([x[3 * j + k] for x in rec]) for k in range(3))
        log |= {f"{s}_qpos": np.stack([f[j][:8] for f in frames]), f"{s}_hp": HEALTH - dmg.sum(-1).cumsum(0), f"{s}_force": force, f"{s}_dmg": dmg,
                f"{s}_clip": np.full_like(clip, len(m.names)) if brained else clip}      # a brain follows no clip: its move is named "brain"
    np.savez_compressed(a.log, **log)
if a.out == "none":
    raise SystemExit
print("impulse landed on head or body per bout (N.s):", [round(float(x), 1) for x in hits[-1][0]], "blue:", [round(float(x), 1) for x in hits[-1][1]])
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
                       "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.out], stdin=subprocess.PIPE)
nq = 7 + ring.J
for i in range(min(N, 8)):                              # the numbers use every bout; the video shows the first eight
    for t in range(0, T, 2):
        data.qpos[:nq], data.qpos[nq:2 * nq] = frames[t][0][i], frames[t][1][i]
        mujoco.mj_kinematics(model, data)
        mid = (data.qpos[:2] + data.qpos[nq:nq + 2]) / 2
        d = data.qpos[nq:nq + 2] - data.qpos[:2]
        cam.azimuth = float(np.degrees(np.arctan2(d[1], d[0]))) + 90.0
        cam.lookat[:] = [mid[0], mid[1], 0.75 * SIZE]
        renderer.update_scene(data, camera=cam)
        img = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(img)
        draw.text((40, 28), "WHITE: the brain, one move vector every 0.02 s" + ("  (opponent stream OFF)" if a.blind else ""), fill=(20, 20, 20), font=font)
        draw.text((40, 58), "BLUE: " + ("the same kind of brain" if foe is not None else "target playing clips"), fill=(30, 80, 200), font=font)
        draw.text((Wd - 470, 28), f"bout {i + 1}/{N}   {t * 0.02:3.1f}s   white landed {hits[t][0][i]:5.1f} N.s", fill=(20, 20, 20), font=font)
        if foe is not None:
            draw.text((Wd - 250, 58), f"blue landed {hits[t][1][i]:5.1f} N.s", fill=(30, 80, 200), font=font)
        ff.stdin.write(np.asarray(img).tobytes())
ff.stdin.close()
ff.wait()
print("wrote", a.out)
