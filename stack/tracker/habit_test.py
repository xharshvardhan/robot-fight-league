"""Does the habit brain do what it is told? Tell it only "right hand: this far forward, at head height" and hold that
for a second and a half; measure how close the right hand gets. Compared with telling it nothing.

  PYTHONPATH=src:tools python tools/habit_test.py --ckpt <body.pt> --motion_dir data/cmu_h2 --lang logs/move_v0.pt --habit logs/habit_k2/pre_0200.pt
"""
import argparse
import json

import torch

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import grow, GROUPS, Brain, Driver, Pilot, Steady, hint_of
from ring import FALL_Z, SIZE, Ring, _heading, _yaw

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--motion_dir", required=True)
ap.add_argument("--lang", required=True)
ap.add_argument("--habit", required=True)
a = ap.parse_args()
dev, N, T = "cuda:0", 512, 75
ring = Ring(N, a.ckpt, a.motion_dir, dev)
lang, lk = move_lang.load(a.lang, dev)
m = ring.motion
hk = torch.load(a.habit, map_location=dev)
ring.reset = lambda i: None
ids = torch.arange(N, device=dev)
with torch.no_grad():
    for told in (0, 1):
        torch.manual_seed(0)
        habit = Brain(hk["ds"], hk["do"], ticks=hk["ticks"], dh=4 * GROUPS)
        habit.load_state_dict(grow(dict(hk["net"]), hk["do"]), strict=False)
        net = Pilot(habit, Brain(hk["ds"], hk["do"], dz=3 * GROUPS, ticks=hk["ticks"]), [0, told, 0, 0, 0], hk["k"]).to(dev)    # a blank intent part: the intent stays where it is put
        g = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
        for s, x in (("red", -4.0), ("blue", 4.0)):
            ring._anchor(s, ids, g, torch.tensor([[x, 0.0]], device=dev).expand(N, -1), torch.zeros(N, device=dev))
            p, R, v, w, q, qd = m.ref_state(g)
            e = ring.scene[s]
            e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
            e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
            e.write_joint_position_to_sim(q)
            e.write_joint_velocity_to_sim(qd)
            e.set_joint_position_target(q)
        ring.sim.forward()
        ring.fresh[:] = True
        h = hint_of(m, ring.graph["track"], g, hk["k"])
        target = torch.stack((SIZE * (0.35 + 0.3 * torch.rand(N, device=dev)), SIZE * 0.2 * (torch.rand(N, device=dev) - 0.5), SIZE * (0.95 + 0.25 * torch.rand(N, device=dev))), -1)
        h[:, 3:6] = target                                     # right hand: forward, left, height
        d = Driver(net, ring, "red", lang, lang.write(move_lang.commands(m, g, lk["G"])), h)
        best = torch.full((N,), 9.0, device=dev)
        steady, up = Steady(ring), torch.ones(N, dtype=torch.bool, device=dev)
        for t in range(T):
            d.step()
            ring.tick()
            steady.see(("red",))
            p, R, v, w, q, qd = ring.world("red")
            hand = ring.kin.forward(p, R, v, w, q, qd)[0][:, ring.limbs[1]]
            rel = mv3(_yaw(_heading(R)).transpose(-1, -2), hand - p)
            rel[:, 2] = hand[:, 2]
            best = torch.minimum(best, (rel - target).norm(dim=-1))
            up &= p[:, 2] > FALL_Z * SIZE
        ring.command.clear()
        print(json.dumps({"told": "right hand target" if told else "nothing", "closest_the_right_hand_got_m": round(best.mean().item(), 3),
                          "within_10cm": round((best < 0.10).float().mean().item(), 3), "still_standing": round(up.float().mean().item(), 3)} | steady.report()), flush=True)
