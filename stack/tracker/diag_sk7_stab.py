"""Fast 30-second 9-second closed-loop 10 Hz stability test across skill_v4, skill_v5, skill_v7 (u_std=0 vs 0.35)."""
import json
import math
import torch
import torch.nn.functional as F
import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Steady, feel
from planner_pretrain import load_planner
from ring import FALL_Z, SIZE, Ring
from skill_vocab import EXEC, load_skill_vocab

dev = "cuda:0"
N, K = 128, 90
ring = Ring(N, "logs/h2_v1/ckpt_008000.pt", "data/box_h2", dev)
lang, lk = move_lang.load("logs/move_v1.pt", dev)
net, ck = load_planner("logs/planner_sp_v7a_guard.pt", dev)
m = ring.motion
ids = torch.arange(N, device=dev)
ring.reset = lambda i: None

for sk_path in ("logs/skill_v4.pt", "logs/skill_v5.pt", "logs/skill_v7.pt"):
    sk, sck = load_skill_vocab(sk_path, dev)
    for u_std in (0.0, 0.15, 0.35):
        torch.manual_seed(0)
        with torch.no_grad():
            g = {s: ring.starts[torch.randint(len(ring.starts), (N,), device=dev)] for s in ("red", "blue")}
            xy_r = torch.zeros(N, 2, device=dev)
            xy_b = torch.stack((torch.full((N,), 1.1 * SIZE, device=dev), torch.zeros(N, device=dev)), -1)
            for s, xy, hd in (("red", xy_r, torch.zeros(N, device=dev)), ("blue", xy_b, torch.full((N,), math.pi, device=dev))):
                ring._anchor(s, ids, g[s], xy, hd)
                p, R, v, w, q, qd = m.ref_state(g[s])
                e = ring.scene[s]
                e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
                e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
                e.write_joint_position_to_sim(q)
                e.write_joint_velocity_to_sim(qd)
                e.set_joint_position_target(q)
            ring.seen.clear()
            ring.sim.forward()
            ring.fresh[:] = True
            on = lang.write(move_lang.commands(m, g["red"], lk["G"]))
            m_prev = torch.zeros(N, dtype=torch.long, device=dev)
            S_h, O_h, Z_h, MP_h = [], [], [], []
            o_prev = None
            alive = torch.ones(N, dtype=torch.bool, device=dev)
            steady = Steady(ring)
            for k in range(K):
                sf, of = feel(ring, "red")
                o_in = of if o_prev is None else o_prev
                o_prev = of
                S_h.append(sf); O_h.append(o_in); Z_h.append(on); MP_h.append(m_prev)
                St, Ot, Zt, MPt = (torch.stack(h[-ck["window"]:], 1) for h in (S_h, O_h, Z_h, MP_h))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lm = net.head_m(net.encode(St, Ot, Zt, MPt)[:, -1]).float()
                mc = torch.multinomial(F.softmax(lm / 0.85, dim=-1), 1).squeeze(-1)
                mp, lp = sk.p(on, mc)
                u_n = torch.randn_like(mp) * u_std if u_std > 0 else torch.zeros_like(mp)
                plan = sk.chunk(on, mc, mp + lp.exp() * u_n.clamp(-1.8, 1.8))
                for sub in range(EXEC):
                    on = plan[:, sub]
                    ring.command["red"] = lang.read(on)
                    ring.tick()
                    steady.see(("red",))
                pw = ring.world("red")[0]
                alive &= pw[:, 2] > FALL_Z * SIZE
                m_prev = mc
            ring.command.clear()
            st = steady.report()
            print(json.dumps({"skill": sk_path, "u_std": u_std, "stand": round(alive.float().mean().item(), 3), "lean": st["lean_deg"], "jerk": st["joint_jerk_rad_s2"], "planted": st["both_feet_planted"]}), flush=True)
