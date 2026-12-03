"""Does the move language work? Drive the body by move vectors and see whether it still stands and still moves.

  clip    the tracker following clips directly (the baseline)
  replay  the same clips, but written to move vectors and read back every step
  blend   the half-way vector between two different clips, every step
  wander  a random walk on the sphere, starting from a clip

  PYTHONPATH=src:tools python tools/move_test.py --ckpt <body.pt> --motion_dir data/cmu_h2 --lang logs/move_v0.pt
"""
import argparse
import json
import math

import torch
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from ring import FALL_Z, SIDES, SIZE, Ring

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--motion_dir", required=True)
ap.add_argument("--lang", required=True)
ap.add_argument("--envs", type=int, default=512)
ap.add_argument("--seconds", type=float, default=6.0)
ap.add_argument("--wander", type=float, default=0.06, help="size of each random step on the sphere")
a = ap.parse_args()
dev = "cuda:0"
ring = Ring(a.envs, a.ckpt, a.motion_dir, dev)
lang, ck = move_lang.load(a.lang, dev)
m, N, T = ring.motion, a.envs, int(a.seconds * 50)
ok = torch.arange(m.root_p.shape[0], device=dev)
ok = ok[(m.clip_end[m.clip_id[ok]] - ok > T + 20) & (m.root_p[ok, 2] > 0.65 * SIZE)]
ring.reset = lambda ids: None


def place(side, g, x):
    ids = torch.arange(N, device=dev)
    ring._anchor(side, ids, g, torch.stack((x, torch.zeros_like(x)), -1), torch.zeros(N, device=dev))
    Y, o = ring.Y[side], ring.o[side]
    p, R, v, w, q, qd = m.ref_state(g)
    e = ring.scene[side]
    e.write_root_link_pose_to_sim(torch.cat((mv3(Y, p) + o, mat_to_quat(Y @ R)), -1))
    e.write_root_link_velocity_to_sim(torch.cat((mv3(Y, v), mv3(Y, w)), -1))
    e.write_joint_position_to_sim(q)
    e.write_joint_velocity_to_sim(qd)
    e.set_joint_position_target(q)
    ring.a_prev[side][:] = 0.0


out = {}
with torch.no_grad():
    for mode in ("clip", "replay", "blend", "wander"):
        torch.manual_seed(0)
        g = {s: ok[torch.randint(len(ok), (N,), device=dev)] for s in SIDES}
        other = {s: ok[torch.randint(len(ok), (N,), device=dev)] for s in SIDES}
        for s, x in zip(SIDES, (-4.0, 4.0)):
            place(s, g[s], torch.full((N,), x, device=dev))
        ring.sim.forward()
        ring.fresh[:] = True
        z = {s: lang.write(move_lang.commands(m, g[s], ck["G"])) for s in SIDES}
        up = {s: torch.ones(N, dtype=torch.bool, device=dev) for s in SIDES}
        err, speed, n = 0.0, 0.0, 0
        for t in range(T):
            for s in SIDES:
                if mode == "replay":
                    z[s] = lang.write(move_lang.commands(m, ring.f[s], ck["G"]))
                elif mode == "blend":
                    z[s] = F.normalize(lang.write(move_lang.commands(m, ring.f[s], ck["G"])) + lang.write(move_lang.commands(m, other[s] + t, ck["G"])), dim=-1)
                elif mode == "wander":
                    z[s] = F.normalize(z[s] + a.wander * torch.randn_like(z[s]), dim=-1)
                if mode != "clip":
                    ring.command[s] = lang.read(z[s])
            ring.tick()
            for s in SIDES:
                w = ring.world(s)
                up[s] &= w[0][:, 2] > FALL_Z * SIZE
                err += ((w[4] - m.q[ring.f[s]]).abs().mean(-1) * up[s]).sum().item()
                speed += (w[5].abs().mean(-1) * up[s]).sum().item()
                n += up[s].sum().item()
        ring.command.clear()
        out[mode] = {"still_standing_after_%ds" % a.seconds: round(sum(up[s].float().mean().item() for s in SIDES) / 2, 3),
                     "joint_speed_rad_s": round(speed / n, 3)} | ({"joint_error_vs_clip_rad": round(err / n, 4)} if mode in ("clip", "replay") else {})
        print(mode, json.dumps(out[mode]), flush=True)
