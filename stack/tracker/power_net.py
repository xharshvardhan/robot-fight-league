"""The power correction: a small network added on top of the frozen tracker's joint commands (see power_train.py)."""
import math

import torch
import torch.nn as nn

from blinkmimic.rotations import mv3
from ring import _heading, _yaw


class Residual(nn.Module):
    def __init__(self, d, J):
        super().__init__()
        self.register_buffer("mean", torch.zeros(d))
        self.register_buffer("var", torch.ones(d))
        self.register_buffer("count", torch.tensor(1e-4))
        self.pi = nn.Sequential(nn.Linear(d, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, J))
        self.v = nn.Sequential(nn.Linear(d, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(), nn.Linear(256, 1))
        nn.init.zeros_(self.pi[-1].weight)
        nn.init.zeros_(self.pi[-1].bias)                       # starts as the tracker, unchanged
        self.log_std = nn.Parameter(torch.full((J,), math.log(0.08)))

    def see(self, x):
        n = x.shape[0]
        tot = self.count + n
        d = x.mean(0) - self.mean
        self.var.copy_((self.var * self.count + x.var(0) * n + d.square() * self.count * n / tot) / tot)
        self.mean.add_(d * n / tot)
        self.count.copy_(tot)

    def forward(self, x):
        z = ((x - self.mean) / (self.var.sqrt() + 1e-5)).clamp(-8, 8)
        return torch.distributions.Normal(self.pi(z), self.log_std.exp()), self.v(z).squeeze(-1)


def features(ring, o, act, phase, side="red"):
    """What the correction sees: the tracker's own observation and command, where the opponent's pelvis and chest are,
    where its own hands and feet are, and how far through the move it is (0 to 1)."""
    me, op = ring.world(side), ring.world("blue" if side == "red" else "red")
    Ht = _yaw(_heading(me[1])).transpose(-1, -2)
    tgt = torch.stack((op[0], op[0] + 0.35 * op[1][:, :, 2]), 1) - me[0][:, None]
    limbs = ring.kin.forward(*me)[0][:, ring.limbs] - me[0][:, None]
    return torch.cat((o, act, mv3(Ht[:, None], tgt).flatten(1), mv3(Ht[:, None], limbs).flatten(1), phase if torch.is_tensor(phase) else torch.full((ring.N, 1), phase, device=ring.dev)), -1)


def boost(ring, side, specs):
    """For fights: while `side` is inside a power-trained strike, add that strike's trained correction to the tracker's
    command. specs: "ckpt.pt:clip_name:start_second" strings; each correction covers the 1.5 s from its start."""
    m, T, nets = ring.motion, 75, []
    for spec in specs:
        path, clip, sec = spec.split(":")
        ck = torch.load(path, map_location=ring.dev)
        net = Residual(ck["d"], ck["J"]).to(ring.dev)
        net.load_state_dict(ck["net"])
        nets.append((net, int(m.clip_start[m.names.index(clip)]) + int(float(sec) * 50)))

    def fn(o, act):
        f = ring.f[side]
        for net, g0 in nets:
            on = (f >= g0) & (f < g0 + T)
            if on.any():
                x = features(ring, o, act, ((f - g0).float() / T).clamp(0, 1)[:, None], side)
                act = torch.where(on[:, None], act + net(x)[0].mean, act)
        return act
    return fn
