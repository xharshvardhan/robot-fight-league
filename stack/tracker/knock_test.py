"""How hard a hit does it take to put a fighter down? A fighter standing in guard (tracker running) is given a
horizontal shove of known impulse on the head or chest, from the front, side or back, and we count how often it falls
in the next 3 s. Gives the knockdown curve the striking has to reach.

  PYTHONPATH=src:tools python tools/knock_test.py --ckpt <body.pt> --motion_dir data/cmu_fight74
"""
import argparse
import json
import math
import os

import torch

from ring import FALL_Z, SIZE, Ring

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--motion_dir", required=True)
ap.add_argument("--per", type=int, default=32)
ap.add_argument("--ms", type=float, default=40.0, help="how long the shove lasts")
ap.add_argument("--out", default="knock.json")
a = ap.parse_args()
dev = "cuda:0"
J = [10, 20, 30, 45, 60, 80, 110, 150, 200, 280]
BODY = ["head_yaw_link" if os.environ.get("ROBOT") == "h2" else "head_link", "torso_link"]
DIR = {"front": math.pi, "side": math.pi / 2, "back": 0.0}       # where the shove pushes, relative to the way red faces (+x)
cases = torch.cartesian_prod(torch.arange(len(J)), torch.arange(len(BODY)), torch.arange(len(DIR))).repeat_interleave(a.per, 0).to(dev)
N = len(cases)
ring = Ring(N, a.ckpt, a.motion_dir, dev)
ring.reset = lambda ids: None
m = ring.motion
guard = int(m.clip_start[m.names.index("guard_pose_76_04")]) + 30
ids = torch.arange(N, device=dev)
with torch.no_grad():
    for side, x, h in (("red", -3.0, 0.0), ("blue", 3.0, math.pi)):          # far apart: nobody touches anybody
        g = torch.full((N,), guard, device=dev)
        ring._anchor(side, ids, g, torch.tensor([x, 0.0], device=dev).expand(N, 2), torch.full((N,), h, device=dev))
        Y, o = ring.Y[side], ring.o[side]
        p, R, v, w, q, qd = m.ref_state(g)
        e = ring.scene[side]
        from blinkmimic.rotations import mat_to_quat, mv3
        e.write_root_link_pose_to_sim(torch.cat((mv3(Y, p) + o, mat_to_quat(Y @ R)), -1))
        e.write_root_link_velocity_to_sim(torch.cat((mv3(Y, v), mv3(Y, w)), -1))
        e.write_joint_position_to_sim(q)
        e.write_joint_velocity_to_sim(qd)
        e.set_joint_position_target(q)
    ring.sim.forward()
    hold = lambda: [ring.f[s].fill_(guard) for s in ("red", "blue")]  # noqa: E731
    for _ in range(25):
        hold(), ring.tick()
    red = ring.scene["red"]
    bn = [x.split("/")[-1] for x in red.body_names]
    steps = max(int(round(a.ms / 20)), 1)
    ang = torch.tensor(list(DIR.values()), device=dev)[cases[:, 2]]
    force = torch.tensor(J, device=dev, dtype=torch.float)[cases[:, 0]] / (steps * 0.02)
    F = torch.zeros(N, len(bn), 3, device=dev)
    for bi, b in enumerate(BODY):
        sel = cases[:, 1] == bi
        F[sel, bn.index(b), 0] = (force * torch.cos(ang))[sel]
        F[sel, bn.index(b), 1] = (force * torch.sin(ang))[sel]
    red.write_external_wrench_to_sim(F, torch.zeros_like(F))
    for _ in range(steps):
        hold(), ring.tick()
    red.write_external_wrench_to_sim(torch.zeros_like(F), torch.zeros_like(F))
    fell = torch.zeros(N, dtype=torch.bool, device=dev)
    moved = torch.zeros(N, device=dev)
    x0 = ring.world("red")[0][:, :2].clone()
    for _ in range(150):
        hold(), ring.tick()
        p = ring.world("red")[0]
        fell |= p[:, 2] < FALL_Z * SIZE
        moved = torch.maximum(moved, (p[:, :2] - x0).norm(dim=-1))
rows = []
for ji, j in enumerate(J):
    for bi, b in enumerate(BODY):
        for di, d in enumerate(DIR):
            sel = (cases[:, 0] == ji) & (cases[:, 1] == bi) & (cases[:, 2] == di)
            rows.append(dict(impulse=j, on=b, dir=d, fell=round(fell[sel].float().mean().item(), 2), moved=round(moved[sel].median().item(), 2)))
json.dump(rows, open(a.out, "w"), indent=1)
for b in BODY:
    for d in DIR:
        print(f"{b:10s} {d:5s} " + "  ".join(f"{r['impulse']}:{r['fell']:.2f}" for r in rows if r["on"] == b and r["dir"] == d), flush=True)
