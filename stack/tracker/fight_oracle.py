"""Can aiming pay at all? Red always picks the option whose hand or foot will pass closest to blue; blue picks at random
(or with a trained fight layer). If red deals far more than it takes, the moves and the body can land hits and the
learning is what falls short; if not, the moves themselves cannot reach.

  PYTHONPATH=src:tools python tools/fight_oracle.py --ckpt <body.pt> --motion_dir data/cmu_fight58 [--fight <fight.pt>]
"""
import argparse
import json

import torch

from fight_train_net import FightNet
from ring import SIDES, Ring

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--motion_dir", required=True)
ap.add_argument("--fight", default=None, help="blue's fight layer; random if not given")
ap.add_argument("--approach", type=float, default=0.0, help="step in whenever no move passes closer than this [m]")
ap.add_argument("--envs", type=int, default=512)
ap.add_argument("--turns", type=int, default=240)
a = ap.parse_args()
dev = "cuda:0"
ring = Ring(a.envs, a.ckpt, a.motion_dir, dev)
net = None
if a.fight:
    ck = torch.load(a.fight, map_location=dev)
    net = FightNet(ck["s_dim"], ck["o_dim"]).to(dev)
    net.load_state_dict(ck["net"])
tot = {k: {s: 0.0 for s in SIDES} for k in ("dealt", "fell", "slip", "ko")}
reach = []
ring.contacts = []
dist_t = torch.zeros(ring.max_steps + 1, device=dev)
cnt_t = torch.zeros_like(dist_t)
lag = []
with torch.no_grad():
    for k in range(a.turns):
        s = SIDES[k % 2]
        st, op = ring.obs(s)
        if s == "red":
            near = op[..., 16:20].amin(-1)            # closest any hand or foot gets, per option
            act = near.argmin(-1)
            if a.approach:                            # nothing reaches: take the move that ends up nearest to him instead
                act = torch.where(near.amin(-1) > a.approach, op[..., 20].argmin(-1), act)
            reach.append(near.amin(-1))
        else:
            act = net(st, op)[0].sample() if net else torch.randint(op.shape[1], (a.envs,), device=dev)
        t_now = ring.t.clone()
        _, _, info = ring.step(s, act)
        dist_t.index_add_(0, t_now, info["dist"])
        cnt_t.index_add_(0, t_now, torch.ones_like(info["dist"]))
        from blinkmimic.rotations import mv3
        ref = mv3(ring.Y["red"], ring.motion.root_p[ring.f["red"]]) + ring.o["red"]
        lag.append((ring.world("red")[0] - ref)[:, :2].norm(dim=-1).mean().item())
        for key in tot:
            for x in SIDES:
                tot[key][x] += info[key][x].sum().item()
mins = a.turns * a.envs * 0.5 / 60
c = torch.cat(ring.contacts)
q = lambda x: [round(v, 2) for v in torch.quantile(x, torch.tensor([0.5, 0.9, 0.99], device=dev)).tolist()]  # noqa: E731
zn = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
parts = torch.bincount(c[:, 3].long(), minlength=len(zn))
contacts = {"impacts_per_ring_min_both_fighters": round(len(c) / mins, 1), "impulse_Ns_p50_p90_p99": q(c[:, 0]),
            "closing_speed_p50_p90_p99": q(c[:, 1]), "struck_part_speed_p50_p90_p99": q(c[:, 2]),
            "share_over_3Ns": round((c[:, 0] > 3).float().mean().item(), 2), "share_closing_over_1.5": round((c[:, 1] > 1.5).float().mean().item(), 2),
            "share_both": round(((c[:, 0] > 3) & (c[:, 1] > 1.5)).float().mean().item(), 3),
            "parts": {zn[i]: round((parts[i] / parts.sum()).item(), 2) for i in parts.topk(6).indices.tolist()}}
print(json.dumps({"per_ring_minute": {k: {("aimer" if s == "red" else "other"): round(v / mins, 3) for s, v in d.items()} for k, d in tot.items()},
                  "contacts": contacts, "closest_predicted_reach_m_median": round(torch.cat(reach).median().item(), 2),
                  "gap_between_fighters_by_second": [round(x, 2) for x in (dist_t / cnt_t.clamp(min=1))[::2].tolist()],
                  "aimer_body_behind_its_reference_m": round(sum(lag) / len(lag), 2)}, indent=1))
