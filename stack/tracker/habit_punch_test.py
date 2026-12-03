"""Does a habit trained with --punch throw a punch when told to, and stay quiet when not? The habit plays alone (no
intent, no opponent in reach). Three passes: told nothing; told "right hand" for 0.3 s once a second; the same for the left.
Counted per hand: fast forward hand moves (over 2 body-sizes m/s relative to the pelvis, as eyes/notation.py counts attempts).

  PYTHONPATH=src:tools python tools/habit_punch_test.py --ckpt <body.pt> --motion_dir data/box_h2 --lang logs/move_v1.pt --habit logs/habit_p1/pre_0200.pt
"""
import argparse
import json

import torch

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import GROUPS, Brain, Driver, Steady, grow
from ring import FALL_Z, SIZE, Ring

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--motion_dir", required=True)
ap.add_argument("--lang", required=True)
ap.add_argument("--habit", required=True)
a = ap.parse_args()
dev, N, T = "cuda:0", 256, 300
ring = Ring(N, a.ckpt, a.motion_dir, dev)
lang, lk = move_lang.load(a.lang, dev)
m = ring.motion
hk = torch.load(a.habit, map_location=dev)
dh = hk.get("dh", 4 * GROUPS)
ring.reset = lambda i: None
ids = torch.arange(N, device=dev)
with torch.no_grad():
    for name, hand in (("nothing", None), ("right hand", 1), ("left hand", 0)):
        torch.manual_seed(0)
        net = Brain(hk["ds"], hk["do"], ticks=hk["ticks"], dh=dh).to(dev)
        net.load_state_dict(grow(dict(hk["net"]), hk["do"]), strict=False)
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
        d = Driver(net, ring, "red", lang, lang.write(move_lang.commands(m, g, lk["G"])), learn=False)
        steady, up = Steady(ring), torch.ones(N, dtype=torch.bool, device=dev)
        fast_prev = torch.zeros(N, 2, dtype=torch.bool, device=dev)
        n_fast, top, since, obeyed, pulses = torch.zeros(N, 2, device=dev), torch.zeros(N, 2, device=dev), torch.full((N,), 999, device=dev), 0.0, 0
        for t in range(T):
            tell = torch.zeros(N, dh, device=dev)
            on = hand is not None and t % 50 < 15 and t >= 50
            if on and dh > 4 * GROUPS:
                tell[:, 4 * GROUPS + hand] = 1.0
            if on and t % 50 == 0:
                since[:] = 0
                pulses += 1
            d.tell.append(tell)
            d.step()
            ring.tick()
            steady.see(("red",))
            p, R, v, w, q, qd = ring.world("red")
            wp, wv = ring.limbs_now("red")
            f = torch.nn.functional.normalize(R[:, :2, 0], dim=-1)
            speed = ((wv[:, :2, :2] - v[:, None, :2]) * f[:, None]).sum(-1)               # each hand's forward speed relative to the pelvis
            fast = speed > 2.0 * SIZE
            n_fast += (fast & ~fast_prev).float()
            if hand is not None:
                hit = (fast & ~fast_prev)[:, hand] & (since < 30)
                obeyed += hit.float().sum().item()
                since = torch.where(hit, 999, since + 1)
            fast_prev, top = fast, torch.maximum(top, speed)
            up &= p[:, 2] > FALL_Z * SIZE
        ring.command.clear()
        print(json.dumps({"told": name, "fast_left_per_fighter_6s": round(n_fast[:, 0].mean().item(), 2), "fast_right_per_fighter_6s": round(n_fast[:, 1].mean().item(), 2),
                          "top_speed_left_right_m_s": [round(x, 2) for x in top.mean(0).tolist()],
                          "pulses_answered_within_0.6s": round(obeyed / max(1, pulses * N), 3), "still_standing": round(up.float().mean().item(), 3)} | steady.report()), flush=True)
