"""The duplex fight brain: a causal transformer that, every 0.02 s, hears the opponent, feels its own body, remembers
its own last move, and says the next move vector (move_lang.py). One sequence entry per tick; the three streams are
embedded separately and summed. It also guesses what the opponent's stream will look like AHEAD ticks from now.
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from blinkmimic.rotations import mv3
from ring import OTHER, SIZE, _heading, _wrap, _yaw

XO = 24 if os.environ.get("SEE") else 0          # SEE=1: also the speed of the opponent's hands and feet, and where its shoulders and elbows are
VIEW = float(os.environ.get("VIEW", 0))        # width in degrees of what a fighter can see ahead of it; 0 = sees all round

AHEAD = 10          # ticks (0.2 s) the opponent is predicted ahead
STEP = 0.25         # how far one tick can move the move vector across the sphere


def feel(ring, side):
    """(own body [N, Ds], opponent as seen from me [N, Do]), both in my heading frame. Nothing here is hidden
    knowledge: the opponent is only where its body is and how it is moving."""
    me, op = ring.world(side), ring.world(OTHER[side])
    Ht = _yaw(_heading(me[1])).transpose(-1, -2)
    rel = lambda x: mv3(Ht[:, None], x - me[0][:, None]).flatten(1)  # noqa: E731
    o = ring.mdp.obs(ring._in_ref(side), ring.a_prev[side], ring.xi, ring.f[side])[:, :-6]
    mine = ring.limbs_now(side)[0]
    theirs_p, theirs_v = ring.limbs_now(OTHER[side])
    arms_p = ring.arms_now(OTHER[side]) if XO else None
    op_p, op_R, op_v = op[0], op[1], op[2]
    if VIEW:                                    # keep last-seen opponent fixed in WORLD space, then project into my CURRENT heading frame
        chest_w = op_p + 0.35 * SIZE * op_R[:, :, 2]
        chest = mv3(Ht, chest_w - me[0])
        out = torch.atan2(chest[:, 1], chest[:, 0]).abs() > math.radians(VIEW / 2)
        cur = (op_p, op_R, op_v, theirs_p, theirs_v, arms_p)
        old = ring.seen.get(side)
        if old is not None and len(old) == len(cur) and old[0].shape == op_p.shape:
            def keep(a, b):
                if b is None:
                    return None
                m = out.view((-1,) + (1,) * (b.dim() - 1))
                return torch.where(m, a, b)
            op_p, op_R, op_v, theirs_p, theirs_v, arms_p = (keep(a, b) for a, b in zip(old, cur))
        ring.seen[side] = (op_p, op_R, op_v, theirs_p, theirs_v, arms_p)
        ring.in_view[side] = ~out
    up = op_R[:, :, 2]
    pts = torch.stack((op_p, op_p + 0.35 * SIZE * up, op_p + 0.6 * SIZE * up), 1)          # pelvis, chest, head
    dh = _wrap(_heading(op_R) - _heading(me[1]))
    seen = torch.cat((rel(pts), rel(theirs_p), mv3(Ht, op_v), torch.sin(dh)[:, None], torch.cos(dh)[:, None], mv3(Ht, up)), -1)
    if XO:                                      # what gives a punch away: how fast the fists and feet are closing on me, and the shoulders and elbows behind them
        fast = mv3(Ht[:, None], theirs_v - me[2][:, None]).flatten(1)
        seen = torch.cat((seen, fast, rel(arms_p)), -1)
    return torch.cat((o, rel(mine), me[1][:, 2], me[0][:, 2:3], mv3(Ht, me[2])), -1), seen


def mates(m):
    """For every moment of a sparring clip (clips named X_A / X_B): the same moment of the partner's clip; -1 elsewhere."""
    mate = torch.full((m.root_p.shape[0],), -1, device=m.root_p.device)
    for i, n in enumerate(m.names):
        o = n[:-1] + "AB"[n.endswith("_A")]
        if n[-2:] in ("_A", "_B") and o in m.names and m.clip_len[i] == m.clip_len[m.names.index(o)]:
            j = m.names.index(o)
            mate[m.clip_start[i]:m.clip_end[i]] = torch.arange(int(m.clip_start[j]), int(m.clip_end[j]), device=mate.device)
    return mate


class Norm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.register_buffer("mean", torch.zeros(d))
        self.register_buffer("var", torch.ones(d))
        self.register_buffer("count", torch.full((d,), 1e-4))   # per number, so one added later finds its own scale quickly

    def see(self, x):
        n = x.shape[0]
        tot = self.count + n
        d = x.mean(0) - self.mean
        self.var.copy_((self.var * self.count + x.var(0) * n + d.square() * self.count * n / tot) / tot)
        self.mean.add_(d * n / tot)
        self.count.copy_(tot)

    def forward(self, x):
        return ((x - self.mean) / (self.var.sqrt() + 1e-5)).clamp(-8, 8)


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.n1, self.n2 = h, nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, alone=False, cache=None):
        """cache (a dict kept by the caller): given the whole window it is filled; given only the newest tick after
        that, the tick attends to what is kept, so a bout costs one tick of work per tick, not one window."""
        B, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        if alone:                                                                           # each tick attends only to itself
            att = v
        elif cache is not None and T == 1 and "k" in cache:
            cache["k"], cache["v"] = torch.cat((cache["k"], k), 2), torch.cat((cache["v"], v), 2)
            att = F.scaled_dot_product_attention(q, cache["k"], cache["v"])
        else:
            att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            if cache is not None:
                cache["k"], cache["v"] = k, v
        x = x + self.o(att.transpose(1, 2).reshape(B, T, d))
        return x + self.mlp(self.n2(x))


class Brain(nn.Module):
    def __init__(self, ds, do, dz=32, d=256, layers=6, heads=8, ticks=256, memory=True, dh=0):
        super().__init__()
        self.ns, self.no, self.memory = Norm(ds), Norm(do), memory
        self.es, self.eo, self.ez = nn.Linear(ds, d), nn.Linear(do, d), nn.Linear(dz, d)
        self.eh = nn.Linear(dh, d) if dh else None            # the intent stream: where hands, feet and pelvis should be shortly
        self.pos = nn.Parameter(torch.zeros(ticks, d))
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.out = nn.LayerNorm(d)
        self.move, self.value, self.guess = nn.Linear(d, dz), nn.Linear(d, 1), nn.Linear(d, do)
        self.clockv = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 1))
        nn.init.zeros_(self.clockv[2].weight)
        nn.init.zeros_(self.clockv[2].bias)
        nn.init.zeros_(self.move.weight)
        nn.init.zeros_(self.move.bias)                        # starts by holding whatever move it is in
        self.log_std = nn.Parameter(torch.full((dz,), math.log(0.12)))

    def forward(self, s, o, z, blind=False, hint=None, cache=None, at=0, clock=None):
        """s, o, z: [N, T, .] own body, opponent, own previous move. Returns per tick: the distribution of the step to
        take on the sphere, the value, and the guess of the opponent's (normalised) stream AHEAD ticks later."""
        T = s.shape[1]
        eo = self.eo(self.no(o))
        x = self.es(self.ns(s)) + (torch.zeros_like(eo) if blind else eo) + self.ez(z) + self.pos[at:at + T]   # cache, at: see Block; `at` is where in the window these ticks sit
        if hint is not None:
            x = x + self.eh(hint)
        for i, b in enumerate(self.blocks):
            x = b(x, alone=not self.memory, cache=cache[i] if cache is not None else None)                   # no memory = the reflex baseline: same network, every tick on its own
        x = self.out(x)
        v = self.value(x).squeeze(-1)
        if clock is not None:                                 # the judge of "how is this going" also knows the time and the score; the fighter itself does not
            v = v + self.clockv(clock.float()).squeeze(-1).to(v.dtype)
        return torch.distributions.Normal(self.move(x), self.log_std.exp()), v, self.guess(x)


def grow(sd, do):
    """A fighter saved before it was shown more of the opponent: the new numbers start out meaning nothing to it."""
    was = {k: x.shape[0] for k, x in sd.items() if k.endswith(".mean")}
    for k in list(sd):
        x, n = sd[k], do - (sd[k].shape[-1] if k.endswith(("no.mean", "no.var", "eo.weight")) else sd[k].shape[0] if k.endswith(("guess.weight", "guess.bias")) else do)
        if n > 0 and k.endswith(("no.mean", "eo.weight")):
            sd[k] = F.pad(x, (0, n))
        elif n > 0 and k.endswith("no.var"):
            sd[k] = F.pad(x, (0, n), value=1.0)
        elif n > 0 and k.endswith("guess.weight"):
            sd[k] = F.pad(x, (0, 0, 0, n))
        elif n > 0 and k.endswith("guess.bias"):
            sd[k] = F.pad(x, (0, n))
    for k in list(sd):                                          # counts used to be one number per stream; an added number starts its own from nothing
        if k.endswith(".count") and k.replace("count", "mean") in sd:
            m, x = sd[k.replace("count", "mean")].shape[0], sd[k]
            if x.dim() == 0:
                x = x.expand(was[k.replace("count", "mean")]).clone()
            sd[k] = F.pad(x, (0, m - x.shape[0]), value=1e-4)
    return sd


def step_move(z, a):
    return F.normalize(z + STEP * a, dim=-1)


class Steady:
    """How composed a fighter looks, as numbers that can be compared with the same numbers on the human clips:
    torso lean, torso sway, how jerky the joints are, stance width, and how much a planted foot slides."""

    def __init__(self, ring):
        self.ring, self.prev, self.sum, self.n = ring, {}, {}, 0

    def see(self, sides=("red", "blue")):
        """Returns the last side's per-fighter numbers for this tick, so training can charge for them."""
        for s in sides:
            p, R, v, w, q, qd = self.ring.world(s)
            lp, lv = self.ring.limbs_now(s)
            feet_p, feet_v = lp[:, 2:], lv[:, 2:]
            planted = feet_p[..., 2] < 0.11 * SIZE
            flat = feet_p[..., 2] < 0.055 * SIZE             # sole on the floor; a low boxing step (ankle 8-15 cm up) is not a slide. Boxers: 0.13 m/s
            row = {"lean_deg": torch.rad2deg(torch.acos(R[:, 2, 2].clamp(-1, 1))), "sway_rad_s": w.norm(dim=-1),
                   "stance_width_m": (feet_p[:, 0, :2] - feet_p[:, 1, :2]).norm(dim=-1),
                   "foot_slide_m_s": (feet_v[..., :2].norm(dim=-1) * flat).sum(-1) / flat.sum(-1).clamp(min=1),
                   "both_feet_planted": planted.all(-1).float()}
            if s in self.prev:
                row["joint_jerk_rad_s2"] = (qd - self.prev[s]).abs().mean(-1) * 50.0
            self.prev[s] = qd
            for k, x in row.items():
                self.sum[k] = self.sum.get(k, 0.0) + x.mean() / len(sides)      # kept on the GPU: reading it here would stall every tick
        self.n += 1
        return row

    def report(self):
        return {k: round(float(x) / self.n, 3) for k, x in self.sum.items()}


GROUPS = 5            # left hand, right hand, left foot, right foot, pelvis: three numbers each
RATE = 0.1            # how far one tick can move an intent (metres, or radians for the turn)


def hint_of(m, track, f, k):
    """Where the person in the clip has each hand and foot, and where the pelvis has gone and turned, 0.1 * (k + 1) s
    after frame f, seen from frame f's position and heading (hands and feet: forward, left, height above the floor)."""
    fut = torch.minimum(f + 5 * (k + 1), m.clip_end[m.clip_id[f]] - 1)
    R0, R1 = m.root_R[f], m.root_R[fut]
    d = mv3(_yaw(_heading(R0)).transpose(-1, -2), m.root_p[fut] - m.root_p[f])
    return torch.cat((track[f, k].flatten(1), d[:, :2], _wrap(_heading(R1) - _heading(R0))[:, None]), -1)


def pack(h, mask):
    """An intent [N, 15] and which of its five parts are given [N, 5] -> what the habit brain reads [N, 20]."""
    return torch.cat((h * mask.repeat_interleave(3, -1), mask), -1)


class Pilot(nn.Module):
    """One fighter, two parts. `habit` is the pretrained brain, frozen: it turns an intent ("right hand there, pelvis
    there, shortly") into whole-body moves the way the people in the clips moved, and looks after everything the intent
    does not mention. `intent` is the part trained to fight: it watches the opponent and says the intent."""

    def __init__(self, habit, intent, use, k, push=False):
        super().__init__()
        self.habit, self.intent, self.k = habit.eval().requires_grad_(False), intent, k
        self.push = push          # push: the intent is a shove on the move vector itself (a change of plan the habit then carries on), not a hand/pelvis target
        self.register_buffer("use", torch.tensor(use, dtype=torch.float32))
        self.ns, self.no, self.log_std = intent.ns, intent.no, intent.log_std

    memory = property(lambda self: self.intent.memory, lambda self, v: setattr(self.intent, "memory", v))

    def train(self, mode=True):
        super().train(mode)
        self.habit.eval()
        return self


PUSH = float(os.environ.get("PUSH", 1))   # diagnostics only: 0 plays the habit alone, with the trained intent switched off

class Driver:
    """Runs one fighter's brain tick by tick inside a ring: keeps its streams, sets its command."""

    def __init__(self, net, ring, side, lang, z0, h0=None, delay=0, sample=False, blind=False, learn=True):
        self.net, self.ring, self.side, self.lang, self.z, self.h = net, ring, side, lang, z0, h0
        self.delay, self.sample, self.blind, self.pilot = delay, sample, blind, isinstance(net, Pilot)
        self.S, self.O, self.Z, self.H, self.hints, self.seen = [], [], [], [], [], []
        self.kv, self.lo = None, -1                                # what the two brains keep of the window so far, and where that window starts
        self.learn, self.clock, self.K = learn, None, []           # learn: may update the scale of what it sees; clock: (how far into the bout, the score so far), for judging only
        self.tell = []                                             # a habit played on its own: what it is told each tick (append before each step)
        self.cmd, self.C = None, []                                # the instruction it is under now ([N, 2]: left hand, right hand; zeros = its own choice), and its history
        self.W = (net.intent if self.pilot else net).pos.shape[0]

    def step(self, force=None):
        """Returns (what was sampled, its log-probability, value); the last tick's value even when not sampling.
        force = (which fighters [N], the move vector they must be on next [N, 32]): those are made to make that move,
        and what is returned for them is the push that would have made it."""
        net, W = self.net, self.W
        s, o = feel(self.ring, self.side)
        self.seen.append(o)
        o = self.seen[max(0, len(self.seen) - 1 - self.delay)]     # the opponent as it was `delay` ticks ago
        if self.sample and self.learn:
            net.ns.see(s)
            net.no.see(o)
        self.S.append(s), self.O.append(o), self.Z.append(self.z)
        lo = max(0, (len(self.S) - 1) // (W // 2) * (W // 2) - W // 2)   # memory is the last 0.5 to 1 window, hopping by half a window, so training can replay it exactly
        keep = self.pilot and net.push                             # the fast path: only the newest tick is computed, the rest of the window is kept
        if keep and (lo != self.lo or self.kv is None):
            self.kv, self.lo = ([{} for _ in net.intent.blocks], [{} for _ in net.habit.blocks]), lo
            new = slice(lo, None)                                  # the window has moved (or this is the first tick): compute all of it once
        else:
            new = slice(len(self.S) - 1, None) if keep else slice(lo, None)
        at = (len(self.S) - 1 - lo) if new.start != lo else 0
        S, O, Z = (torch.stack(x[new], 1) for x in (self.S, self.O, self.Z))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if self.pilot and net.push:
                told = None
                if net.intent.eh is not None:
                    cw = net.intent.eh.in_features                  # an instruction longer or shorter than this fighter knows is cut or zero-filled
                    self.C.append(F.pad(self.cmd, (0, max(0, cw - self.cmd.shape[1])))[:, :cw] if self.cmd is not None else torch.zeros(len(s), cw, device=s.device))
                    told = torch.stack(self.C[new], 1)
                self.K.append(self.clock if self.clock is not None else torch.zeros(len(s), 2, device=s.device))
                dist, v, _ = net.intent(S, O, Z, blind=self.blind, hint=told, cache=self.kv[0], at=at, clock=torch.stack(self.K[new], 1))
            elif self.pilot:
                self.H.append(self.h)
                dist, v, _ = net.intent(S, O, torch.stack(self.H[lo:], 1), blind=self.blind)
            else:
                dist, v, _ = net(S, O, Z, blind=self.blind, hint=(torch.stack(self.tell[new], 1) if self.tell else torch.zeros(*Z.shape[:2], net.eh.in_features, device=Z.device)) if net.eh is not None else None)
        mu, v = dist.loc[:, -1].float(), v[:, -1].float()
        act = mu + net.log_std.exp() * torch.randn_like(mu) if self.sample else mu
        logp = torch.distributions.Normal(mu, net.log_std.exp()).log_prob(act).sum(-1)
        if self.pilot and net.push:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = net.habit(S, O, Z, hint=torch.zeros(*Z.shape[:2], 4 * GROUPS, device=Z.device), cache=self.kv[1], at=at)[0].loc[:, -1].float()
            if force is not None:
                act = torch.where(force[0][:, None], ((force[1] - self.z) / STEP - h).clamp(-3, 3), act)
            self.z = step_move(self.z, h + PUSH * act)
        elif self.pilot:
            self.h = (self.h + RATE * act).clamp(-1.5, 2.3)
            self.hints.append(pack(self.h, net.use.expand(len(self.h), -1)))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                step = net.habit(S, O, Z, hint=torch.stack(self.hints[lo:], 1))[0].loc[:, -1].float()
            self.z = step_move(self.z, step)
        else:
            self.z = step_move(self.z, act)
        self.ring.command[self.side] = self.lang.read(self.z)
        return act, logp, v


def load_brain(path, dev):
    ck = torch.load(path, map_location=dev)
    do = ck["do"] + (XO if not ck.get("see") else 0)
    mk = lambda **kw: Brain(ck["ds"], do, ticks=ck["ticks"], **kw)  # noqa: E731
    if ck.get("pilot"):
        net = Pilot(mk(dh=4 * GROUPS), mk(dz=32 if ck.get("push") else 3 * GROUPS, memory=ck["memory"], dh=ck.get("cmd", 0)), ck["use"], ck["k"], ck.get("push", False))
    else:
        net = mk(memory=ck["memory"], dh=ck.get("dh", 0))
    net.load_state_dict(grow(ck["net"], do), strict=False)
    return net.to(dev), ck
