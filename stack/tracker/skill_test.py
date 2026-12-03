"""A habit made of short human chunks instead of one averaged next move (check 1 of the rebuild).

A small model learns 0.4 s chunks of the move language from the clips. Each chunk is named by a 16-number skill code:
  post(z_now, the next 20 moves) -> code      (only used to learn, and to replay a clip)
  prior(z_now) -> which codes are likely here
  dec(z_now, code) -> the next 20 moves
It is trained here (a minute or two, no simulator needed), then played on the body, alone, starting from clips it never saw.
Every 0.1 s a new chunk is planned and its first 5 moves are sent to the tracker. Three passes over the same starts:
  clips   the human clip's own moves (the ceiling)
  replay  codes read off the held-out clip (does a chunk carry a whole punch through the body?)
  prior   codes drawn at random from the prior (does it box on its own?)
Counted per pass: strikes a minute (a hand going forward faster than 2 body-sizes m/s relative to the pelvis), how fast, and how soon the hand comes back.

  PYTHONPATH=src:tools python tools/skill_test.py --ckpt <body.pt> --motion_dir data/box_h2 --lang logs/move_v1.pt --out logs/skill_v0.pt
"""
import argparse
import json
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Steady, feel
from move_lang import Z
from ring import FALL_Z, SIDES, SIZE, Ring

H, EXEC, DU = 20, 5, 16          # ticks in a chunk (0.4 s), ticks played before replanning (0.1 s), size of a skill code


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 512), nn.ELU(), nn.Linear(512, 512), nn.ELU(), nn.Linear(512, o))


class Skill(nn.Module):
    def __init__(self, dc=Z):                             # dc: what it knows of now: the move vector it stands on, and (with --body) the body's own state
        super().__init__()
        self.post, self.prior, self.dec = mlp(dc + Z * H, 2 * DU), mlp(dc, 2 * DU), mlp(dc + DU, Z * H)

    def q(self, z, fut):
        return self.post(torch.cat((z, fut.flatten(1)), -1)).chunk(2, -1)

    def p(self, z):
        mu, ls = self.prior(z).chunk(2, -1)
        return mu, ls.clamp(min=math.log(0.1))           # the prior never gets narrower than 0.1, so there is always room to steer

    def chunk(self, z, u):
        return F.normalize(self.dec(torch.cat((z, u), -1)).view(-1, H, Z), dim=-1)


ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--motion_dir", required=True)
ap.add_argument("--lang", required=True)
ap.add_argument("--steps", type=int, default=20000)
ap.add_argument("--beta", type=float, default=0.02)
ap.add_argument("--body", type=int, default=0, help="also show it the body's own state: this many rounds of clips are first played through the tracker (jostled) to collect it")
ap.add_argument("--out", default="logs/skill_v0.pt")
a = ap.parse_args()
dev, N, T = "cuda:0", 256, 300
ring = Ring(N, a.ckpt, a.motion_dir, dev)
lang, lk = move_lang.load(a.lang, dev)
m = ring.motion
with torch.no_grad():
    allf = torch.arange(m.root_p.shape[0], device=dev)
    zs = torch.cat([lang.write(move_lang.commands(m, x, lk["G"])) for x in allf.split(8192)])
    tr = ring.graph["track"][:, :2, :2]                                # hands, now and 0.1 s on, relative to the pelvis
    fast = ((tr[:, 1] - tr[:, 0]).norm(dim=-1).amax(-1) / 0.1 > 3.0).float()     # a hand moving faster than 3 m/s at this frame
left = m.clip_end[m.clip_id] - allf                                    # frames left in the clip
held = m.clip_id % 10 == 0                                             # one clip in ten is never trained on
train = allf[(left > H + 1) & ~held]
print(f"{len(train)} training moments, {int(fast.mean().item() * 1000) / 10}% of frames have a fast hand, {int(held.float().mean().item() * 100)}% of frames held out", flush=True)

ring.reset = lambda i: None
ids = torch.arange(N, device=dev)


def place(s, g, x):
    ring._anchor(s, ids, g, torch.tensor([[x, 0.0]], device=dev).expand(N, -1), torch.zeros(N, device=dev))
    p, R, v, w, q, qd = m.ref_state(g)
    e = ring.scene[s]
    e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
    e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
    e.write_joint_position_to_sim(q)
    e.write_joint_velocity_to_sim(qd)
    e.set_joint_position_target(q)
    ring.a_prev[s][:] = 0.0


S = None
if a.body:                                                             # what the body feels while it follows the clips, a little off them, so the chunks can be told where the body really is
    ok = train[(left[train] > 150 + H + 2) & (m.root_p[train, 2] > 0.65 * SIZE)]
    bs, bf, bz = [], [], []
    with torch.no_grad():
        for it in range(a.body):
            g2 = {s: ok[torch.randint(len(ok), (N,), device=dev)] for s in SIDES}
            place("red", g2["red"], -4.0), place("blue", g2["blue"], 4.0)
            ring.sim.forward()
            ring.fresh[:] = True
            size = {s: 0.12 * torch.rand(N, 1, device=dev) * (torch.rand(N, 1, device=dev) < 0.7) for s in SIDES}
            drift = {s: torch.zeros(N, Z, device=dev) for s in SIDES}
            on2 = {s: zs[g2[s]] for s in SIDES}
            for t in range(150):
                for s in SIDES:
                    bs.append(feel(ring, s)[0]), bf.append(g2[s] + t), bz.append(on2[s])
                    drift[s] = 0.9 * drift[s] + 0.44 * torch.randn_like(drift[s]) / Z ** 0.5
                    on2[s] = F.normalize(zs[g2[s] + t + 1] + size[s] * drift[s], dim=-1)
                    ring.command[s] = lang.read(on2[s])
                ring.tick()
            ring.command.clear()
    S, Fr, Zon = torch.cat(bs), torch.cat(bf), torch.cat(bz)
    s_mean, s_std = S.mean(0), S.std(0).clamp(min=0.05)
    S = (S - s_mean) / s_std
    print(f"{len(S)} moments of body state collected, {S.shape[1]} numbers each", flush=True)

# ---------------------------------------------------------------- learn the chunks
sk = Skill(Z + (S.shape[1] if S is not None else 0)).to(dev)
opt = torch.optim.AdamW(sk.parameters(), 3e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
ar = torch.arange(1, H + 1, device=dev)


def batch(f):
    """(what it knows of now, the move vector it stands on, the next 20 moves, their weights)"""
    if S is not None:
        i = torch.randint(len(S), (len(f),), device=dev)
        f = Fr[i]
    z0 = Zon[i] if S is not None else zs[f]
    return torch.cat((z0, S[i]), -1) if S is not None else z0, z0, zs[f[:, None] + ar], 1 + 3 * fast[f[:, None] + ar]


with torch.no_grad():                                                  # the error of a model that just stays where it is: the scale everything is measured against
    c, z0, fut, w = batch(train[torch.randint(len(train), (65536,), device=dev)])
    stay = (fut - z0[:, None]).square().sum(-1).mean().item()
    dstay = torch.diff(torch.cat((z0[:, None], fut), 1), dim=1).square().sum(-1).mean().item()
for step in range(a.steps):
    c, z0, fut, w = batch(train[torch.randint(len(train), (4096,), device=dev)])
    mq, lq = sk.q(c, fut)
    mp, lp = sk.p(c)
    out = sk.chunk(c, mq + lq.exp() * torch.randn_like(mq))
    rec = (w * (out - fut).square().sum(-1)).mean() / stay
    dif = (torch.diff(torch.cat((z0[:, None], out), 1), dim=1) - torch.diff(torch.cat((z0[:, None], fut), 1), dim=1)).square().sum(-1).mean() / dstay
    kl = (lp - lq + ((2 * lq).exp() + (mq - mp).square()) / (2 * (2 * lp).exp()) - 0.5).mean(0)
    loss = rec + 0.5 * dif + a.beta * min(1.0, step / (0.3 * a.steps)) * kl.clamp(min=0.1).sum()
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    if step % 2000 == 0 or step == a.steps - 1:
        with torch.no_grad():
            hf = allf[(left > H + 1) & held]                           # with --body these are again training moments: held-out clips are only met on the body, below
            c, z0, fut, w = batch(hf[torch.randint(len(hf), (8192,), device=dev)])
            e_post = (sk.chunk(c, sk.q(c, fut)[0]) - fut).square().sum(-1).mean().item() / stay
            e_prior = (sk.chunk(c, sk.p(c)[0]) - fut).square().sum(-1).mean().item() / stay
        print(json.dumps({"step": step, "chunk_error_vs_staying_put": round(rec.item(), 4), "step_error": round(dif.item(), 4), "kl_nats": round(kl.sum().item(), 2),
                          "held_out_error_with_code": round(e_post, 4), "held_out_error_without_code": round(e_prior, 4)}), flush=True)
if a.steps:
    torch.save({"net": sk.state_dict(), "H": H, "DU": DU} | ({"s_mean": s_mean, "s_std": s_std} if S is not None else {}), a.out)
else:
    sk.load_state_dict(torch.load(a.out, map_location=dev)["net"])

# ---------------------------------------------------------------- a reader: does this chunk of moves hold a forward punch, and with which hand?
jab = ((tr[:, 1, :, 0] - tr[:, 0, :, 0]) / 0.1 > 2.0 * SIZE).float()                 # [frames, left / right]: that hand going forward fast, as the counter below counts it
reader = mlp(Z * H, 2).to(dev)
ropt = torch.optim.AdamW(reader.parameters(), 3e-4)
for step in range(4000):
    f = train[torch.randint(len(train), (4096,), device=dev)]
    lab = jab[f[:, None] + ar[1:12]].amax(1)
    bce = F.binary_cross_entropy_with_logits(reader(zs[f[:, None] + ar].flatten(1)), lab, pos_weight=torch.tensor(5.0, device=dev))
    ropt.zero_grad()
    bce.backward()
    ropt.step()
with torch.no_grad():
    f = allf[(left > H + 1) & held][::7]
    lab, say = jab[f[:, None] + ar[1:12]].amax(1) > 0, reader(zs[f[:, None] + ar].flatten(1)) > 0
    print(json.dumps({"reader_on_held_out": {"punches_it_spots": round((say & lab).float().sum().item() / lab.float().sum().item(), 3), "of_its_calls_right": round((say & lab).float().sum().item() / max(1.0, say.float().sum().item()), 3)}}), flush=True)

# ---------------------------------------------------------------- play them on the body
busy = torch.stack([fast[(allf + j).clamp(max=len(allf) - 1)] for j in range(0, T, 5)]).mean(0)      # share of the next 6 s with a fast hand
starts = allf[held & (left > T + H + 5) & (m.root_p[:, 2] > 0.65 * SIZE) & (busy > 0.05)]            # held-out moments with real punching ahead
print(f"{len(starts)} held-out starting moments", flush=True)
torch.manual_seed(0)
g = starts[torch.randint(len(starts), (N,), device=dev)]
with torch.no_grad():
    for mode in ("clips", "prior", "prior_hold", "pick", "pick_hold", "pick_wide", "pick_wide_hold"):   # _hold: each chunk is played out in full (0.4 s) instead of being replanned every 0.1 s                     # mean: the prior's likeliest code, always; pick: the same, but once a second it is told "right hand" for 0.4 s
        torch.manual_seed(1)
        place("red", g, -4.0), place("blue", g, 4.0)
        ring.sim.forward()
        ring.fresh[:] = True
        on, steady, up = zs[g], Steady(ring), torch.ones(N, dtype=torch.bool, device=dev)
        off, spd = [], []
        for t in range(T):
            if mode == "clips":
                on = zs[g + t + 1]
            else:
                hold = mode.endswith("hold")
                cue = t >= 50 and (t % 50 == 0 if hold else t % 50 < 20 and t % EXEC == 0)
                if t == 0 or t - t0 >= (H if hold else EXEC) or (cue and "pick" in mode):
                    t0 = t
                    c = on if S is None else torch.cat((on, (feel(ring, "red")[0] - s_mean) / s_std), -1)
                    mu, ls = sk.p(c)
                    u = sk.q(c, zs[(g + t)[:, None] + ar])[0] if mode == "replay" else mu + mode.startswith("prior") * ls.exp() * torch.randn_like(mu)
                    plan = sk.chunk(c, u)
                    if mode.startswith("pick") and cue:           # told "right hand": of 64 codes drawn here, play the one whose chunk reads most like a right-hand punch
                        us = mu[:, None] + (2.0 if "wide" in mode else 1.0) * ls.exp()[:, None] * torch.randn(N, 64, DU, device=dev)
                        plans = sk.chunk(c[:, None].expand(-1, 64, -1).flatten(0, 1), us.view(-1, DU))
                        plan = plans.view(N, 64, H, Z)[ids, reader(plans.flatten(1))[:, 1].view(N, 64).argmax(1)]
                on = plan[:, t - t0]
            ring.command["red"] = lang.read(on)
            ring.tick()
            steady.see(("red",))
            p, R, v, w, q, qd = ring.world("red")
            wp, wv = ring.limbs_now("red")
            f = F.normalize(R[:, :2, 0], dim=-1)
            off.append(((wp[:, :2, :2] - p[:, None, :2]) * f[:, None]).sum(-1))            # how far ahead of the pelvis each hand is
            spd.append(((wv[:, :2, :2] - v[:, None, :2]) * f[:, None]).sum(-1))            # and how fast it is going forward
            up &= p[:, 2] > FALL_Z * SIZE
        ring.command.clear()
        off, spd = (torch.stack(x).flatten(1).cpu().numpy() for x in (off, spd))            # [T, N * 2 hands]
        peak, back, when = [], [], []
        for h in range(off.shape[1]):
            fa = spd[:, h] > 2.0 * SIZE
            for t0 in np.flatnonzero(fa[1:] & ~fa[:-1]) + 1:
                peak.append(spd[t0:t0 + 15, h].max())
                when.append((t0 >= 50 and t0 % 50 < 25) * (1 + h % 2))                # 1: a left-hand strike in the window after a second mark, 2: a right-hand one
                tp = t0 + int(off[t0:t0 + 25, h].argmax())
                home = np.flatnonzero(off[tp:, h] < off[t0, h] + 0.3 * (off[tp, h] - off[t0, h]))    # back to within 30% of where the punch started from
                back.append(home[0] * 0.02 if len(home) else 9.0)
        peak, back = np.array(peak + [0.0]), np.array(back + [9.0])
        print(json.dumps({"pass": mode, "strikes_per_min": round((len(peak) - 1) / N / (T * 0.02 / 60), 1), "in_the_0.5s_after_each_second_mark_per_fighter": {"left": round(when.count(1) / N, 2), "right": round(when.count(2) / N, 2)}, "median_peak_m_s": round(float(np.median(peak)), 2),
                          "p95_peak_m_s": round(float(np.percentile(peak, 95)), 2), "top_m_s": round(float(spd.max()), 2),
                          "median_hand_back_s": round(float(np.median(back)), 2), "back_within_0.4s": round(float((back <= 0.4).mean()), 3),
                          "still_standing": round(up.float().mean().item(), 3)} | steady.report()), flush=True)
