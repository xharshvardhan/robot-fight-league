"""Where a trained fight layer's reward really comes from: is damage one-sided or mutual, which decision's move does it
follow, and are falls caused by a hit or by the faller's own move?

  PYTHONPATH=src:tools python tools/fight_diag.py --ckpt <body.pt> --motion_dir data/cmu_fight58 --fight <fight.pt>
"""
import argparse
import json
from collections import defaultdict

import torch

from fight_train_net import FightNet
from ring import OTHER, SIDES, Ring

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--motion_dir", required=True)
ap.add_argument("--fight", required=True)
ap.add_argument("--envs", type=int, default=512)
ap.add_argument("--steps", type=int, default=120)
a = ap.parse_args()
dev = "cuda:0"
ring = Ring(a.envs, a.ckpt, a.motion_dir, dev)
ck = torch.load(a.fight, map_location=dev)
net = FightNet(ck["s_dim"], ck["o_dim"]).to(dev)
net.load_state_dict(ck["net"])
names = ring.motion.names
C = len(names)
z = lambda: torch.zeros(C, device=dev)  # noqa: E731
by_now, by_prev, picked = z(), z(), z()
total = mutual = hit_dec = decs = 0.0
falls = defaultdict(float)
prev_clip = {s: None for s in SIDES}
prev_dealt = {s: torch.zeros(a.envs, device=dev) for s in SIDES}
prev_done = torch.ones(a.envs, dtype=torch.bool, device=dev)
with torch.no_grad():
    for _ in range(a.steps):
        act, clip = {}, {}
        for s in SIDES:
            act[s] = net(*ring.obs(s))[0].sample()
            f = ring.f[s]
            clip[s] = ring.motion.clip_id[torch.where(act[s] == 0, f, ring.graph["next"][f, (act[s] - 1).clamp(min=0)])]
        _, done, info = ring.step(act)
        d = info["dealt"]
        total += (d["red"] + d["blue"]).sum().item()
        mutual += 2 * torch.minimum(d["red"], d["blue"]).sum().item()
        for s in SIDES:
            by_now.index_add_(0, clip[s], d[s])
            picked.index_add_(0, clip[s], torch.ones_like(d[s]))
            if prev_clip[s] is not None:
                by_prev.index_add_(0, prev_clip[s], d[s] * (~prev_done).float())
            hit_dec += (d[s] > 0.05).sum().item()
            decs += a.envs
            fell = info["fell"][s]
            was_hit = (d[OTHER[s]] + prev_dealt[OTHER[s]] * (~prev_done).float()) > 0.05      # hit this decision or the one before
            falls["after a hit"] += (fell & was_hit).sum().item()
            falls["no hit (own move)"] += (fell & ~was_hit).sum().item()
        for s in SIDES:
            idx = clip[s][info["fell"][s]]
            for i in idx.tolist():
                falls["clip:" + names[i]] += 1
        prev_clip, prev_dealt, prev_done = clip, {s: d[s].clone() for s in SIDES}, done
mins = a.steps * a.envs * 0.5 / 60
per = lambda x: {names[i]: round((x[i] / picked[i].clamp(min=1)).item(), 3) for i in (x / picked.clamp(min=1)).topk(8).indices.tolist()}  # noqa: E731
print(json.dumps({
    "damage_per_ring_min": round(total / mins, 2),
    "share_of_damage_that_is_mutual_in_the_same_half_second": round(mutual / max(total, 1e-6), 2),
    "share_of_decisions_that_land_anything": round(hit_dec / decs, 3),
    "falls_per_ring_min": {k: round(v / mins, 3) for k, v in falls.items() if not k.startswith("clip:")},
    "falls_by_clip_top": dict(sorted(((k[5:], int(v)) for k, v in falls.items() if k.startswith("clip:")), key=lambda kv: -kv[1])[:8]),
    "damage_dealt_per_pick_same_decision": per(by_now),
    "damage_dealt_per_pick_decision_after": per(by_prev),
    "most_picked": {names[i]: int(picked[i]) for i in picked.topk(8).indices.tolist()},
}, indent=1))
