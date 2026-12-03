"""The move language: what the body can be told to do, squeezed into one 32-number vector on the unit sphere.

The frozen tracker is told what to do by a "goal" (the next few reference poses, relative to now) and a lean (how the
reference torso is tilted). Here every moment of every clip is turned into that command, and an autoencoder learns to
write it as a move vector and read it back. Any move vector, sent every 0.02 s, is then a command the tracker can
follow, with no clip behind it; nearby vectors mean nearby motions.

  PYTHONPATH=src:tools python tools/move_lang.py --ckpt <body.pt> --motion_dir data/cmu_h2 --out logs/move_v0.pt
"""
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from blinkmimic.rotations import mat_to_6d, yaw_mat

Z = 32


def six_to_mat(x):
    a, b = x[..., 0::2], x[..., 1::2]
    a = F.normalize(a, dim=-1)
    b = F.normalize(b - (a * b).sum(-1, keepdim=True) * a, dim=-1)
    return torch.stack((a, b, torch.cross(a, b, dim=-1)), -1)


def commands(m, f, G):
    """The tracker's command at frames f: goal, then the reference's lean with its heading taken out."""
    R = m.root_R[f]
    return torch.cat((m.goal(f, G), mat_to_6d(yaw_mat(R).transpose(-1, -2) @ R)), -1)


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 768), nn.ELU(), nn.Linear(768, 768), nn.ELU(), nn.Linear(768, o))


class MoveLang(nn.Module):
    def __init__(self, D):
        super().__init__()
        self.enc, self.dec = mlp(D, Z), mlp(Z, D)
        self.register_buffer("mean", torch.zeros(D))
        self.register_buffer("std", torch.ones(D))

    def write(self, c):
        return F.normalize(self.enc((c - self.mean) / self.std), dim=-1)

    def read(self, z):
        """Move vector -> (goal, lean matrix) for Ring.command."""
        c = self.dec(F.normalize(z, dim=-1)) * self.std + self.mean
        return c[..., :-6], six_to_mat(c[..., -6:])


def load(path, dev):
    ck = torch.load(path, map_location=dev)
    lang = MoveLang(ck["D"]).to(dev)
    lang.load_state_dict(ck["net"])
    return lang.eval(), ck


if __name__ == "__main__":
    from ring import ROBOT
    from blinkmimic.kinematics import Kinematics
    from blinkmimic.motion import MotionLib
    from blinkmimic.robot import get_robot

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--motion_dir", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--noise", type=float, default=0.15, help="how far a move vector is jostled before it is read back, so its neighbours mean something too")
    ap.add_argument("--smooth", type=float, default=0.02, help="pull on consecutive moments to sit close together on the sphere")
    ap.add_argument("--out", default="logs/move_v0.pt")
    a = ap.parse_args()
    dev = "cuda:0"
    robot = get_robot(ROBOT)
    m = MotionLib.from_dir(a.motion_dir, robot, Kinematics(robot, dev), dev)
    G = torch.load(a.ckpt, map_location="cpu")["args"]["goal_frames"]
    f = torch.arange(m.root_p.shape[0] - 1, device=dev)
    f = f[m.clip_id[f] == m.clip_id[f + 1]]                    # every frame that has a next frame in the same clip
    c0, c1 = commands(m, f, G), commands(m, f + 1, G)
    lang = MoveLang(c0.shape[-1]).to(dev)
    lang.mean.copy_(c0.mean(0))
    lang.std.copy_(c0.std(0).clamp(min=0.05))
    opt = torch.optim.Adam(lang.parameters(), 3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    for step in range(a.steps):
        i = torch.randint(len(f), (4096,), device=dev)
        z0, z1 = lang.write(c0[i]), lang.write(c1[i])
        back = lang.dec(F.normalize(z0 + a.noise * torch.randn_like(z0) / Z ** 0.5, dim=-1))   # noise of about `noise` in total length
        rec = (back - (c0[i] - lang.mean) / lang.std).square().mean()
        smooth = (z0 - z1).square().sum(-1).mean()
        loss = rec + a.smooth * smooth
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 2000 == 0 or step == a.steps - 1:
            with torch.no_grad():
                clean = (lang.dec(z0) - (c0[i] - lang.mean) / lang.std).square().mean()
            print(f"step {step}: read-back error {rec.item():.4f} (clean {clean.item():.4f}), step between moments {smooth.item() ** 0.5:.3f}", flush=True)
    with torch.no_grad():
        allf = torch.arange(m.root_p.shape[0], device=dev)
        zs = torch.cat([lang.write(commands(m, x, G)) for x in allf.split(8192)])
    torch.save({"net": lang.state_dict(), "D": c0.shape[-1], "G": G, "clip_z": zs.cpu(), "clip_id": m.clip_id.cpu(), "names": m.names}, a.out)
    print("wrote", a.out, "moves for", len(zs), "moments")
