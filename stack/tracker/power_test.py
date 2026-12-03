"""How hard can this body hit? Every second of every strike clip is thrown at an opponent standing in guard, from
several distances, and the impact it delivers is measured. Gives the ceiling of the current body and a table of which
moves, from where, actually hurt.

  PYTHONPATH=src:tools python tools/power_test.py --ckpt <body.pt> --motion_dir data/cmu_fight74 --out power.json
"""
import argparse
import json
import math
import re

import torch

from blinkmimic.rotations import mat_to_quat, mv3
from ring import SIDES, SIZE, Ring

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--motion_dir", required=True)
ap.add_argument("--gaps", default="0.45,0.6,0.75,0.9")
ap.add_argument("--batch", type=int, default=1024)
ap.add_argument("--power", default=None, help="a trained power correction (power_train.py) to add on top of the body")
ap.add_argument("--out", default="power.json")
a = ap.parse_args()
dev = "cuda:0"
ring = Ring(a.batch, a.ckpt, a.motion_dir, dev)
m = ring.motion
STRIKE = re.compile("boxing|punch|kick|kata|jumps|lunge|oizuki|roundhouse|video")
starts = torch.cat([torch.arange(int(m.clip_start[i]), int(m.clip_end[i]) - 110, 50) for i, n in enumerate(m.names) if STRIKE.search(n)]).to(dev)
starts = starts[m.root_p[starts, 2] > 0.6 * SIZE]
gaps = [float(x) for x in a.gaps.split(",")]
cases = torch.cartesian_prod(torch.arange(len(starts), device=dev), torch.arange(len(gaps), device=dev))
guard = int(m.clip_start[m.names.index("guard_pose_76_04")]) + 30
zone_of = [("head" if re.search("head|d435|mid360", x) else "body" if re.search("torso|logo|waist|pelvis|imu", x) else "guard" if re.search("wrist|hand|elbow|shoulder", x) else "legs")
           for x in (y.split("/")[-1] for y in ring.sens["red"].primary_names)]
zi = torch.tensor([("head", "body", "guard", "legs").index(z) for z in zone_of], device=dev)


def place(side, g, x, heading):
    """Put every ring's `side` fighter at (x, 0) on reference frame g, as Ring.reset does."""
    ids = torch.arange(ring.N, device=dev)
    xy = torch.stack((x, torch.zeros_like(x)), -1)
    ring._anchor(side, ids, g, xy, torch.full((ring.N,), heading, device=dev))
    Y, o = ring.Y[side], ring.o[side]
    p, R, v, w, q, qd = m.ref_state(g)
    e = ring.scene[side]
    e.write_root_link_pose_to_sim(torch.cat((mv3(Y, p) + o, mat_to_quat(Y @ R)), -1))
    e.write_root_link_velocity_to_sim(torch.cat((mv3(Y, v), mv3(Y, w)), -1))
    e.write_joint_position_to_sim(q)
    e.write_joint_velocity_to_sim(qd)
    e.set_joint_position_target(q)


rows = []
reset = ring.reset
if a.power:
    from power_net import Residual, features

    ck = torch.load(a.power, map_location=dev)
    net = Residual(ck["d"], ck["J"]).to(dev)
    net.load_state_dict(ck["net"])
    clock = [0]

    def correct(o, act):                                         # the trained move lasts 1.5 s; afterwards the body is left alone
        clock[0] += 1
        return act + net(features(ring, o, act, clock[0] / 75))[0].mean if clock[0] <= 75 else act

    ring.residual["red"] = correct
with torch.no_grad():
    for b in range(0, len(cases), a.batch):
        c = cases[b:b + a.batch]
        n = len(c)
        pad = torch.cat((c, c[:1].expand(a.batch - n, -1)))
        ring.reset = reset
        ring.reset(torch.arange(a.batch, device=dev))
        ring.reset = lambda ids: None                            # a fall must not restart the ring while we measure
        gap = torch.tensor(gaps, device=dev)[pad[:, 1]]
        place("red", starts[pad[:, 0]], -gap / 2, 0.0)
        place("blue", torch.full((a.batch,), guard, device=dev), gap / 2, math.pi)
        ring.sim.forward()
        ring.hp["red"][:] = ring.hp["blue"][:] = 1e6           # nobody is knocked out; we are measuring
        ring.max_steps = 10 ** 6
        ring.contacts = []
        if a.power:
            clock[0] = 0
        z0 = ring.zone_dmg["blue"].clone()
        fell = {s: torch.zeros(a.batch, dtype=torch.bool, device=dev) for s in SIDES}
        stay = torch.zeros(a.batch, dtype=torch.long, device=dev)
        for k in range(4):                                       # 2 s: the strike second and the second after
            _, _, info = ring.step(SIDES[k % 2], stay)
            for s in SIDES:
                fell[s] |= info["fell"][s]
        imp = torch.zeros(a.batch, 4, device=dev)
        peak = torch.zeros(a.batch, device=dev)
        if ring.contacts:
            cc = torch.cat(ring.contacts)
            cc = cc[cc[:, 5] == 1]                               # impacts on blue
            e = cc[:, 4].long()
            imp.index_put_((e, zi[cc[:, 3].long()]), cc[:, 0], accumulate=True)
            peak.scatter_reduce_(0, e, cc[:, 0], "amax")
        score = (ring.zone_dmg["blue"] - z0).sum(-1)
        for i in range(n):
            f = int(starts[c[i, 0]])
            cl = int(m.clip_id[f])
            rows.append({"clip": m.names[cl], "t": round((f - int(m.clip_start[cl])) / 50, 1), "gap": gaps[int(c[i, 1])],
                         "impulse": {z: round(imp[i, j].item(), 1) for j, z in enumerate(("head", "body", "guard", "legs"))},
                         "peak": round(peak[i].item(), 1), "score": round(score[i].item(), 2),
                         "target_fell": bool(fell["blue"][i]), "striker_fell": bool(fell["red"][i])})
        print(f"{min(b + a.batch, len(cases))}/{len(cases)}", flush=True)
json.dump(rows, open(a.out, "w"))
hb = lambda r: r["impulse"]["head"] + r["impulse"]["body"]  # noqa: E731
best = sorted(rows, key=hb, reverse=True)
t = torch.tensor([hb(r) for r in rows])
print(json.dumps({"cases": len(rows), "impulse_to_head_or_body_Ns_p50_p90_p99_max": [round(torch.quantile(t, q).item(), 1) for q in (0.5, 0.9, 0.99, 1.0)],
                  "share_delivering_over_10Ns": round((t > 10).float().mean().item(), 3), "share_over_20Ns": round((t > 20).float().mean().item(), 3),
                  "target_knocked_down": round(sum(r["target_fell"] for r in rows) / len(rows), 3), "striker_fell": round(sum(r["striker_fell"] for r in rows) / len(rows), 3),
                  "top": [{k: r[k] for k in ("clip", "t", "gap", "impulse", "peak", "target_fell", "striker_fell")} for r in best[:15]]}, indent=1))
