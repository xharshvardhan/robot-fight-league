"""Play rounds with a trained fight layer and write a video (white vs blue, health bars, current move names).

  PYTHONPATH=src:tools MUJOCO_GL=egl python tools/fight_play.py --ckpt <body.pt> --motion_dir data/cmu_fight58 \
      --fight logs/fight_v0/fight_0300.pt --rounds 3 --out fight.mp4
"""
import argparse
import subprocess

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from fight_train_net import FightNet
from render import two_robot_xml
from ring import HEALTH, SIDES, Ring

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--motion_dir", required=True)
ap.add_argument("--fight", required=True)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--seconds", type=float, default=20.0)
ap.add_argument("--boost", nargs="*", default=[], help="power-trained strikes to use: ckpt.pt:clip_name:start_second")
ap.add_argument("--out", default="fight.mp4")
ap.add_argument("--log", default=None, help="also save everything fight_eyes.py needs, as .npz")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.manual_seed(a.seed)
dev = "cuda:0"
ring = Ring(a.rounds, a.ckpt, a.motion_dir, dev, round_s=a.seconds)
if a.boost:
    from power_net import boost
    for _s in ("red", "blue"):
        ring.residual[_s] = boost(ring, _s, a.boost)
ck = torch.load(a.fight, map_location=dev)
net = FightNet(ck["s_dim"], ck["o_dim"]).to(dev)
net.load_state_dict(ck["net"])
ring.rec = []
ended = np.full(a.rounds, -1)
with torch.no_grad():
    for t in range(int(a.seconds * 2)):
        side = SIDES[t % 2]
        _, done, info = ring.step(side, net(*ring.obs(side))[0].sample())
        for i in done.nonzero().flatten().tolist():
            if ended[i] < 0:
                ended[i] = len(ring.rec)
                fell = [c for c in SIDES if info["fell"][c][i]]
                why = (("slip" if info["slip"][fell[0]][i] else "knockdown") + " of " + ("white" if fell[0] == "red" else "blue")) if fell else ("time" if info["timeout"][i] else "knockout")
                print(f"round {i}: ended at {len(ring.rec) * 0.02:.1f}s by {why}; health white {ring.rec[-1]['red'][1][i]:.1f}, blue {ring.rec[-1]['blue'][1][i]:.1f}", flush=True)
        if (ended >= 0).all():
            break
names = ring.motion.names
J = ring.J
if a.log:   # arrays are [control step, round, ...]; red is drawn white
    col = lambda side, i: np.stack([r[side][i] for r in ring.rec])  # noqa: E731
    np.savez_compressed(a.log, ended=ended, clips=np.array(names), parts=np.array([x.split("/")[-1] for x in ring.sens["red"].primary_names]),
                        **{f"{side}_{k}": col(side, i) for side in SIDES for i, k in enumerate(("qpos", "hp", "clip", "force", "dmg"))})
model = mujoco.MjModel.from_xml_string(two_robot_xml(ring.robot, False, 1.0, False))
model.vis.headlight.ambient[:] = 0.45
model.vis.headlight.diffuse[:] = 0.55
data = mujoco.MjData(model)
W, H = 1280, 720
renderer = mujoco.Renderer(model, H, W)
cam = mujoco.MjvCamera()
cam.distance, cam.elevation = 4.0, -10.0
font = ImageFont.load_default(size=22)
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "25",
                       "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.out], stdin=subprocess.PIPE)
nq = 7 + J
for i in range(a.rounds):
    last = ended[i] if ended[i] > 0 else len(ring.rec)
    for t in range(0, last, 2):
        r = ring.rec[t]
        data.qpos[:nq], data.qpos[nq:2 * nq] = r["red"][0][i], r["blue"][0][i]
        mujoco.mj_kinematics(model, data)
        mid = (data.qpos[:2] + data.qpos[nq:nq + 2]) / 2
        d = data.qpos[nq:nq + 2] - data.qpos[:2]
        cam.azimuth = float(np.degrees(np.arctan2(d[1], d[0]))) + 90.0      # always side-on to the pair
        cam.lookat[:] = [mid[0], mid[1], 0.75]
        renderer.update_scene(data, camera=cam)
        img = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(img)
        for side, x0, col, label in (("red", 40, (230, 230, 230), "WHITE"), ("blue", W - 440, (60, 140, 255), "BLUE")):
            hp = max(float(r[side][1][i]), 0.0) / HEALTH
            draw.rectangle((x0, 30, x0 + 400, 56), outline=(20, 20, 20), fill=(60, 60, 60))
            draw.rectangle((x0, 30, x0 + int(400 * hp), 56), fill=col)
            draw.text((x0, 62), f"{label}  {names[int(r[side][2][i])]}", fill=(20, 20, 20), font=font)
        draw.text((W // 2 - 60, 28), f"R{i + 1}  {t * 0.02:4.1f}s", fill=(20, 20, 20), font=font)
        ff.stdin.write(np.asarray(img).tobytes())
ff.stdin.close()
ff.wait()
print("wrote", a.out)
