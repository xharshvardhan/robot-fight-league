"""Train the fight layer by self-play: one small network picks the next move for both fighters in the ring.

  PYTHONPATH=src:tools python tools/fight_train.py --ckpt logs/cmu58_push/ckpt_005000.pt --motion_dir data/cmu_fight58 \
      --envs 512 --iters 300 --out logs/fight_v0

The body (motion tracker) is frozen. The fighters take turns half a second apart and keep each choice for a second,
so each sees the other's move coming. The network scores each of the K+1 options it is offered (carry on, or jump to a
nearby place in the clip library) from what that option does, so the option list can change size and content freely.
Plain PPO; both fighters use the same weights and both sides' experience is trained on.
"""
import argparse
import json
import os
import time

import torch
import torch.nn as nn

from fight_train_net import FightNet
from ring import SIDES, Ring

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--motion_dir", required=True)
ap.add_argument("--envs", type=int, default=512)
ap.add_argument("--iters", type=int, default=300)
ap.add_argument("--steps", type=int, default=32, help="turns (0.5 s each, fighters alternate) collected per iteration; even")
ap.add_argument("--boost", nargs="*", default=[], help="power-trained strikes to use: ckpt.pt:clip_name:start_second")
ap.add_argument("--out", default="logs/fight_v0")
ap.add_argument("--resume", default=None)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda:0"
GAMMA, LAM, CLIP, ENT, LR, EPOCHS, BATCHES = 0.97, 0.95, 0.2, 0.01, 3e-4, 4, 8


ring = Ring(a.envs, a.ckpt, a.motion_dir, dev)
if a.boost:
    from power_net import boost
    for _s in ("red", "blue"):
        ring.residual[_s] = boost(ring, _s, a.boost)
s0, o0 = ring.obs("red")
net = FightNet(s0.shape[-1], o0.shape[-1]).to(dev)
opt = torch.optim.Adam(net.parameters(), lr=LR)
if a.resume:
    net.load_state_dict(torch.load(a.resume, map_location=dev)["net"])
N, T = a.envs, a.steps
names = ring.motion.names
t0 = time.time()
for it in range(a.iters):
    # Fighters take turns, half a second apart, and each choice is kept for two turns (1 s). A choice made on turn k is
    # paid what its fighter earns on turns k and k+1. Red trains on turns 0, 2, .. T-2 and blue on 1, 3, .. T-1.
    seen = {s: {k: [] for k in ("s", "o", "act", "logp", "v")} for s in SIDES}
    rews, dones = [], []
    stats = {k: 0.0 for k in ("dealt", "fell", "slip", "ko", "timeout", "rounds", "dist", "stay")}
    picks = torch.zeros(len(names), device=dev)
    with torch.no_grad():
        for k in range(T + 2):
            s = SIDES[k % 2]
            st, op = ring.obs(s)
            dist, v = net(st, op)
            act = dist.sample()
            for key, x in zip(seen[s], (st, op, act, dist.log_prob(act), v)):
                seen[s][key].append(x)
            if k > T:                                                               # turn T+1 is only looked at, for blue's last value
                break
            f = ring.f[s]
            picks += torch.bincount(ring.motion.clip_id[torch.where(act == 0, f, ring.graph["next"][f, (act - 1).clamp(min=0)])], minlength=len(names))
            rew, done, info = ring.step(s, act)
            rews.append(rew)
            dones.append(done)
            for key in ("dealt", "fell", "slip", "ko"):
                stats[key] += sum(info[key][x].sum().item() for x in SIDES)
            stats["timeout"] += info["timeout"].sum().item()
            stats["rounds"] += done.sum().item()
            stats["dist"] += info["dist"].mean().item() / (T + 1)
            stats["stay"] += (act == 0).float().mean().item() / (T + 1)
    parts = []
    for i, s in enumerate(SIDES):
        B = {key: torch.stack(x[:T // 2]) for key, x in seen[s].items()}            # [T/2, N, ...]
        turns = range(i, T, 2)
        d0 = torch.stack([dones[k] for k in turns]).float()
        B["r"] = torch.stack([rews[k][s] for k in turns]) + (1 - d0) * torch.stack([rews[k + 1][s] for k in turns])
        B["d"] = torch.maximum(d0, torch.stack([dones[k + 1] for k in turns]).float())
        adv, gae, nv = torch.zeros_like(B["r"]), 0.0, seen[s]["v"][T // 2]
        for t in range(T // 2 - 1, -1, -1):
            delta = B["r"][t] + GAMMA * (1 - B["d"][t]) * nv - B["v"][t]
            gae = delta + GAMMA * LAM * (1 - B["d"][t]) * gae
            adv[t], nv = gae, B["v"][t]
        parts.append(B | {"adv": adv, "ret": adv + B["v"]})
    flat = {key: torch.cat([p[key].flatten(0, 1) for p in parts]) for key in parts[0]}
    flat["adv"] = (flat["adv"] - flat["adv"].mean()) / (flat["adv"].std() + 1e-6)
    for _ in range(EPOCHS):
        for idx in torch.randperm(T * N, device=dev).chunk(BATCHES):
            dist, v = net(flat["s"][idx], flat["o"][idx])
            ratio = (dist.log_prob(flat["act"][idx]) - flat["logp"][idx]).exp()
            loss = (-torch.min(ratio * flat["adv"][idx], ratio.clamp(1 - CLIP, 1 + CLIP) * flat["adv"][idx]).mean()
                    + 0.5 * (v - flat["ret"][idx]).pow(2).mean() - ENT * dist.entropy().mean())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    mins = (T + 1) * N * 0.5 / 60                                                          # ring-minutes simulated this iteration
    top = ", ".join(f"{names[i]} {picks[i] / picks.sum():.0%}" for i in picks.topk(4).indices.tolist())
    row = {"it": it, "min": round((time.time() - t0) / 60, 1), "damage_per_min": round(stats["dealt"] / mins, 2),
           "falls_per_min": round(stats["fell"] / mins, 3), "slips_per_min": round(stats["slip"] / mins, 3), "ko_per_min": round(stats["ko"] / mins, 3),
           "timeouts_per_min": round(stats["timeout"] / mins, 3), "dist": round(stats["dist"], 2), "carry_on": round(stats["stay"], 2),
           "reward": round(flat["r"].mean().item(), 4), "top": top}
    print(json.dumps(row), flush=True)
    if it % 20 == 19 or it == a.iters - 1:
        zones = {s: ring.zone_dmg[s].sum(0) for s in SIDES}
        zn = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
        z = zones["red"] + zones["blue"]
        print("  damage by part so far: " + ", ".join(f"{zn[i]} {z[i] / z.sum().clamp(min=1e-6):.0%}" for i in z.topk(6).indices.tolist()), flush=True)
        torch.save({"net": net.state_dict(), "it": it, "s_dim": s0.shape[-1], "o_dim": o0.shape[-1]}, os.path.join(a.out, f"fight_{it + 1:04d}.pt"))
