"""Power training: teach the body to hit through a target. The clip-trained tracker stays frozen; a small correction
on top of its joint commands is trained (PPO) to drive a strike into a standing opponent, paid by the impact a fist,
forearm, shin or foot delivers to the head or body, and by knockdowns, while staying on its own feet and close to
the clip so a punch still looks like a punch.

  PYTHONPATH=src:tools python tools/power_train.py --ckpt <body.pt> --motion_dir data/cmu_fight74 --out logs/power_v0
"""
import argparse
import json
import math
import os
import re
import time

import torch
import torch.nn as nn

from blinkmimic.rotations import mat_to_quat, mv3
from power_net import Residual, features
from ring import CLOSE_LO, FALL_Z, SIZE, STRIKE_V, STRIKER, Ring

FALL_Z = FALL_Z * SIZE

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--motion_dir", required=True)
ap.add_argument("--envs", type=int, default=1024)
ap.add_argument("--iters", type=int, default=400)
ap.add_argument("--steps", type=int, default=75, help="control steps per episode (1.5 s)")
ap.add_argument("--act_cost", type=float, default=0.2)
ap.add_argument("--std", type=float, default=0.2, help="size of the random variation tried on each joint command")
ap.add_argument("--dense", type=float, default=0.05, help="paid every step for a fist or foot driving fast at the target's head or chest from close by")
ap.add_argument("--open", action="store_true", help="the target keeps its arms down: a punching bag with a head")
ap.add_argument("--only", default=None, help="train one strike only: clip name, second, gap, e.g. boxing_15_13,13,0.6")
ap.add_argument("--spread", type=float, default=0.04, help="with --only: how much the starting gap varies, in metres")
ap.add_argument("--resume", default=None)
ap.add_argument("--out", default="logs/power_v0")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda:0"
GAMMA, LAM, CLIP, LR, EPOCHS, BATCHES = 0.99, 0.95, 0.2, 3e-4, 4, 8
N, T = a.envs, a.steps
ring = Ring(N, a.ckpt, a.motion_dir, dev)
m = ring.motion
STRIKE = re.compile("boxing|punch|kick|kata|jumps|lunge|oizuki|roundhouse|video")
starts = torch.cat([torch.arange(int(m.clip_start[i]), int(m.clip_end[i]) - T - 10, 25) for i, n in enumerate(m.names) if STRIKE.search(n)]).to(dev)
starts = starts[m.root_p[starts, 2] > 0.6 * SIZE]
if a.only:
    one = a.only.split(",")
    starts = torch.tensor([int(m.clip_start[m.names.index(one[0])]) + int(float(one[1]) * 50)], device=dev)
worth = torch.ones(len(starts), device=dev)                    # how much each starting moment has delivered lately
parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
zone_w = torch.tensor([2.0 if re.search("head|d435|mid360", x) else 1.0 if re.search("torso|logo|waist|pelvis", x) else 0.0 for x in parts], device=dev)
striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
reset_ring = ring.reset
bn = [x.split("/")[-1] for x in ring.scene["red"].body_names]
ends = [bn.index(b) for b in ("left_wrist_yaw_link", "right_wrist_yaw_link", "left_ankle_roll_link", "right_ankle_roll_link")]
tgts = [bn.index(next(b for b in bn if b in ("head_link", "head_yaw_link"))), bn.index("torso_link")]
tgt_w = torch.tensor([2.0, 1.0], device=dev)
if a.open:
    arms = torch.tensor([bool(re.search("shoulder|elbow|wrist", j)) for j in ring.robot.joint_names], device=dev)
    ring.residual["blue"] = lambda o, act: torch.where(arms, torch.zeros_like(act), act)


def place(side, g, x, heading):
    ids = torch.arange(N, device=dev)
    ring._anchor(side, ids, g, torch.stack((x, torch.zeros_like(x)), -1), torch.full((N,), heading, device=dev))
    Y, o = ring.Y[side], ring.o[side]
    p, R, v, w, q, qd = m.ref_state(g)
    e = ring.scene[side]
    e.write_root_link_pose_to_sim(torch.cat((mv3(Y, p) + o, mat_to_quat(Y @ R)), -1))
    e.write_root_link_velocity_to_sim(torch.cat((mv3(Y, v), mv3(Y, w)), -1))
    e.write_joint_position_to_sim(q)
    e.write_joint_velocity_to_sim(qd)
    e.set_joint_position_target(q)


net = None
buf = {}
step_k = 0


def correct(o, act):
    """Called by the ring for red on every control step."""
    global net
    x = features(ring, o, act, step_k / T)
    if net is None:
        net = Residual(x.shape[-1], act.shape[-1]).to(dev)
        if a.resume:
            net.load_state_dict(torch.load(a.resume, map_location=dev)["net"])
        net.log_std.data.fill_(math.log(a.std))
    net.see(x)
    dist, v = net(x)
    d = dist.sample()
    for key, val in zip(("x", "d", "logp", "v"), (x, d, dist.log_prob(d).sum(-1), v)):
        buf[key].append(val)
    return act + d


ring.residual["red"] = correct
opt = None
t0 = time.time()
for it in range(a.iters):
    buf = {k: [] for k in ("x", "d", "logp", "v", "r", "alive")}
    pick = torch.where(torch.rand(N, device=dev) < 0.5, torch.randint(len(starts), (N,), device=dev), torch.multinomial(worth, N, replacement=True))
    gap = SIZE * (0.4 + 0.4 * torch.rand(N, device=dev)) if not a.only else float(one[2]) + a.spread * (torch.rand(N, device=dev) - 0.5)
    with torch.no_grad():
        ring.reset = reset_ring
        ring.reset(torch.arange(N, device=dev))
        ring.reset = lambda ids: None
        place("red", starts[pick], -gap / 2, 0.0)
        place("blue", ring.starts[torch.randint(len(ring.starts), (N,), device=dev)], gap / 2, math.pi)
        ring.sim.forward()
        alive = torch.ones(N, dtype=torch.bool, device=dev)       # red still on its feet
        down = torch.zeros(N, dtype=torch.bool, device=dev)        # blue already knocked down
        hit_at = torch.full((N,), -999, device=dev)
        delivered = torch.zeros(N, device=dev)
        for step_k in range(T):
            ring.contacts = []
            ring.tick()
            r = torch.zeros(N, device=dev)
            if ring.contacts:
                c = torch.cat(ring.contacts)
                c = c[(c[:, 5] == 1) & striker[c[:, 6].long()]]    # impacts on blue, made by one of red's striking parts
                gate = ((c[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1)
                e = c[:, 4].long()
                r.index_add_(0, e, zone_w[c[:, 3].long()] * gate * c[:, 0] / 10.0)
                delivered.index_add_(0, e, (zone_w[c[:, 3].long()] > 0) * gate * c[:, 0])
                hit_at[e[(zone_w[c[:, 3].long()] > 0) & (c[:, 0] > 5)]] = step_k
            rd, bd = ring.scene["red"].data, ring.scene["blue"].data       # drive: closing speed of the best end on the best target, fading with distance
            gapv = bd.body_link_pos_w[:, None, tgts] - rd.body_link_pos_w[:, ends, None]
            dist = gapv.norm(dim=-1).clamp(min=1e-3)
            closing = ((rd.body_link_lin_vel_w[:, ends, None] - bd.body_link_lin_vel_w[:, None, tgts]) * gapv).sum(-1) / dist
            r = r + a.dense * (tgt_w * closing.clamp(0.0, 8.0) * torch.exp(-dist / (0.2 * SIZE))).amax((1, 2))
            red_z, blue_z = ring.world("red")[0][:, 2], ring.world("blue")[0][:, 2]
            kd = (blue_z < FALL_Z) & ~down & (step_k - hit_at < 50)
            down |= blue_z < FALL_Z
            fell = (red_z < FALL_Z) & alive
            r = r + 5.0 * kd - 5.0 * fell - a.act_cost * buf["d"][-1].square().mean(-1)
            buf["r"].append(r * alive)
            buf["alive"].append(alive.clone())
            alive &= ~fell
        worth[pick] = 0.8 * worth[pick] + 0.2 * (0.3 + delivered)
    B = {k: torch.stack(v) for k, v in buf.items()}                # [T, N, ...]
    live = B["alive"].float()
    nxt = torch.cat((B["alive"][1:], torch.zeros(1, N, dtype=torch.bool, device=dev))).float()    # an episode ends at T or when red falls
    adv, gae = torch.zeros_like(B["r"]), 0.0
    for t in range(T - 1, -1, -1):
        nv = B["v"][t + 1] if t + 1 < T else torch.zeros(N, device=dev)
        delta = B["r"][t] + GAMMA * nxt[t] * nv - B["v"][t]
        gae = delta + GAMMA * LAM * nxt[t] * gae
        adv[t] = gae
    ret = adv + B["v"]
    keep = live.flatten().bool()
    flat = {k: B[k].flatten(0, 1)[keep] for k in ("x", "d", "logp")} | {"adv": adv.flatten()[keep], "ret": ret.flatten()[keep]}
    flat["adv"] = (flat["adv"] - flat["adv"].mean()) / (flat["adv"].std() + 1e-6)
    opt = opt or torch.optim.Adam(net.parameters(), lr=LR)
    for _ in range(EPOCHS):
        for idx in torch.randperm(len(flat["x"]), device=dev).chunk(BATCHES):
            dist, v = net(flat["x"][idx])
            ratio = (dist.log_prob(flat["d"][idx]).sum(-1) - flat["logp"][idx]).exp()
            loss = -torch.min(ratio * flat["adv"][idx], ratio.clamp(1 - CLIP, 1 + CLIP) * flat["adv"][idx]).mean() + 0.5 * (v - flat["ret"][idx]).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    print(json.dumps({"it": it, "min": round((time.time() - t0) / 60, 1), "impulse_to_head_or_body_Ns": round(delivered.mean().item(), 2),
                      "share_over_10Ns": round((delivered > 10).float().mean().item(), 3), "share_over_20Ns": round((delivered > 20).float().mean().item(), 3),
                      "knockdowns": round(down.float().mean().item(), 4), "striker_fell": round((~alive).float().mean().item(), 4),
                      "correction_size": round(B["d"].abs().mean().item(), 3), "reward": round(B["r"].sum(0).mean().item(), 3)}), flush=True)
    if it % 50 == 49 or it == a.iters - 1:
        torch.save({"net": net.state_dict(), "d": net.mean.shape[0], "J": ring.J, "it": it}, os.path.join(a.out, f"power_{it + 1:04d}.pt"))
