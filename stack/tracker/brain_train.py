"""Teach the duplex brain to hit a live target on purpose. Red is the brain: every 0.02 s it says a move vector, the
move language turns that into a command, the frozen tracker moves the body. Blue shadow-boxes from clips, starting at
a random distance and off to one side, so red has to find it, close, and land. Red is paid for sharp impacts of its
hands and feet on blue's head and body, for knockdowns, and it pays for falling over.

  PYTHONPATH=src:tools python tools/brain_train.py --ckpt <body.pt> --motion_dir data/cmu_h2 --lang logs/move_v0.pt --out logs/brain_v0
"""
import argparse
import json
import math
import os
import re
import time

import torch
import torch.nn as nn

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
import copy
import random


from brain import AHEAD, Brain, Duo, feel, step_move
from ring import CLOSE_LO, FALL_Z, SIZE, STRIKE_V, STRIKER, Ring

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--motion_dir", required=True)
ap.add_argument("--lang", required=True)
ap.add_argument("--envs", type=int, default=512)
ap.add_argument("--iters", type=int, default=600)
ap.add_argument("--ticks", type=int, default=150, help="ticks per episode (3 s); also how far back the brain remembers")
ap.add_argument("--side", type=float, default=40.0, help="blue starts up to this many degrees off red's line")
ap.add_argument("--no_memory", action="store_true", help="the reflex baseline: each tick decided on its own")
ap.add_argument("--blind", action="store_true", help="the opponent stream is switched off")
ap.add_argument("--selfplay", action="store_true", help="blue is a past copy of the brain, not a clip; red also pays for what it takes")
ap.add_argument("--delay", type=int, default=0, help="ticks by which what a fighter sees of the other is out of date")
ap.add_argument("--taken", type=float, default=0.6, help="what an impulse red takes costs, relative to what one it lands pays")
ap.add_argument("--foes", default="", help="other brains to put in the pool blue is drawn from, comma separated checkpoints")
ap.add_argument("--prior", default=None, help="the pretrained brain (brain_pretrain.py): where training starts, and the default it is held near")
ap.add_argument("--stay", type=float, default=1.0, help="what it costs to step away from what the pretrained default would do")
ap.add_argument("--std", type=float, default=0.08)
ap.add_argument("--resume", default=None)
ap.add_argument("--out", default="logs/brain_v0")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda:0"
GAMMA, LAM, CLIP, LR, EPOCHS, BATCHES = 0.99, 0.95, 0.2, 2e-4, 4, 4
N, T = a.envs, a.ticks
ring = Ring(N, a.ckpt, a.motion_dir, dev)
lang, lk = move_lang.load(a.lang, dev)
m = ring.motion
parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
zone_w = torch.tensor([2.0 if re.search("head|d435|mid360", x) else 1.0 if re.search("torso|logo|waist|pelvis", x) else 0.0 for x in parts], device=dev)
striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
bn = [x.split("/")[-1] for x in ring.scene["red"].body_names]
ends = [bn.index(b) for b in bn if re.search("wrist_yaw_link|ankle_roll_link", b)]
tgts = [bn.index(next(b for b in bn if b in ("head_link", "head_yaw_link"))), bn.index("torso_link")]
tgt_w = torch.tensor([2.0, 1.0], device=dev)
reset_ring = ring.reset
ids = torch.arange(N, device=dev)


def place(side, g, xy, heading):
    ring._anchor(side, ids, g, xy, heading)
    Y, o = ring.Y[side], ring.o[side]
    p, R, v, w, q, qd = m.ref_state(g)
    e = ring.scene[side]
    e.write_root_link_pose_to_sim(torch.cat((mv3(Y, p) + o, mat_to_quat(Y @ R)), -1))
    e.write_root_link_velocity_to_sim(torch.cat((mv3(Y, v), mv3(Y, w)), -1))
    e.write_joint_position_to_sim(q)
    e.write_joint_velocity_to_sim(qd)
    e.set_joint_position_target(q)


def start():
    """Red at the origin facing +x; blue 0.8 to 1.7 body-scaled metres away, up to --side degrees off line, facing red give or take 30 degrees."""
    ring.reset = reset_ring
    ring.reset(ids)
    ring.reset = lambda i: None
    g = {s: ring.starts[torch.randint(len(ring.starts), (N,), device=dev)] for s in ("red", "blue")}
    r = SIZE * (0.8 + 0.9 * torch.rand(N, device=dev))
    th = math.radians(a.side) * (2 * torch.rand(N, device=dev) - 1)
    place("red", g["red"], torch.zeros(N, 2, device=dev), torch.zeros(N, device=dev))
    place("blue", g["blue"], torch.stack((r * torch.cos(th), r * torch.sin(th)), -1), th + math.pi + math.radians(30) * (2 * torch.rand(N, device=dev) - 1))
    ring.sim.forward()
    ring.fresh[:] = True
    return {s: lang.write(move_lang.commands(m, g[s], lk["G"])) for s in ("red", "blue")}


with torch.no_grad():
    start()
    s0, o0 = feel(ring, "red")
net = Brain(s0.shape[-1], o0.shape[-1], ticks=T, memory=not a.no_memory).to(dev)
prior = None
if a.prior:
    prior = Brain(s0.shape[-1], o0.shape[-1], ticks=T).to(dev)
    prior.load_state_dict(torch.load(a.prior, map_location=dev)["net"])
    net.ns.load_state_dict(prior.ns.state_dict())
    net.no.load_state_dict(prior.no.state_dict())
    net.log_std.data.fill_(math.log(a.std))
    net = Duo(prior, net).to(dev)                                  # habit (frozen) + intent (trained, starts at nothing)
if a.resume:
    net.load_state_dict(torch.load(a.resume, map_location=dev)["net"])
opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=LR)
foe = copy.deepcopy(net).eval()
pool = [(copy.deepcopy(net.state_dict()), net.memory)]              # past selves blue is drawn from, with whether each has memory
rivals = [(k["net"], k["memory"]) for k in (torch.load(x, map_location=dev) for x in a.foes.split(",") if x)]
clip_z = lk["clip_z"].to(dev)[::4]
t0 = time.time()
for it in range(a.iters):
    with torch.no_grad():
        zz = start()
        z, zb = zz["red"], zz["blue"]
        if a.selfplay:
            sd, foe.memory = random.choice(rivals) if rivals and random.random() < 0.5 else random.choice(pool)
            foe.load_state_dict(sd)
        S, O, Zp, A, LP, V, Rw, AL = [], [], [], [], [], [], [], []
        Sb, Ob, Zb, seen, seen_b = [], [], [], [], []
        taken = torch.zeros(N, device=dev)
        alive = torch.ones(N, dtype=torch.bool, device=dev)
        down = torch.zeros(N, dtype=torch.bool, device=dev)
        hit_at = torch.full((N,), -999, device=dev)
        delivered, sharp_n = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
        d_prev = None
        for t in range(T):
            s, o = feel(ring, "red")
            seen.append(o)
            o = seen[max(0, t - a.delay)]                           # the opponent as it was `delay` ticks ago
            net.ns.see(s)
            net.no.see(o)
            S.append(s), O.append(o), Zp.append(z)
            if a.selfplay:
                sb, ob = feel(ring, "blue")
                seen_b.append(ob)
                Sb.append(sb), Ob.append(seen_b[max(0, t - a.delay)]), Zb.append(zb)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    db = foe(torch.stack(Sb, 1), torch.stack(Ob, 1), torch.stack(Zb, 1))[0]
                zb = step_move(zb, db.loc[:, -1].float() + foe.log_std.exp() * torch.randn_like(zb))
                ring.command["blue"] = lang.read(zb)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                dist, v, _ = net(torch.stack(S, 1), torch.stack(O, 1), torch.stack(Zp, 1), blind=a.blind)
            mu, v = dist.loc[:, -1].float(), v[:, -1].float()
            act = mu + net.log_std.exp() * torch.randn_like(mu)
            z = step_move(z, act)
            ring.command["red"] = lang.read(z)
            ring.contacts = []
            ring.tick()
            r = torch.zeros(N, device=dev)
            if ring.contacts:
                call = torch.cat(ring.contacts)
                c = call[(call[:, 5] == 0) & striker[call[:, 6].long()]]    # impacts on red made by blue's striking parts
                got = zone_w[c[:, 3].long()] * ((c[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * c[:, 0]
                if a.selfplay:
                    r.index_add_(0, c[:, 4].long(), -a.taken * got / 10.0)
                taken.index_add_(0, c[:, 4].long(), got)
                c = call[(call[:, 5] == 1) & striker[call[:, 6].long()]]    # impacts on blue made by red's hands, forearms, shins, feet
                gate = ((c[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1)
                e, zw = c[:, 4].long(), zone_w[c[:, 3].long()]
                r.index_add_(0, e, zw * gate * c[:, 0] / 10.0)
                delivered.index_add_(0, e, (zw > 0) * gate * c[:, 0])
                sharp_n.index_add_(0, e, ((zw > 0) & (gate * c[:, 0] > 10)).float())
                hit_at[e[(zw > 0) & (c[:, 0] > 5)]] = t
            rd, bd = ring.scene["red"].data, ring.scene["blue"].data
            gapv = bd.body_link_pos_w[:, None, tgts] - rd.body_link_pos_w[:, ends, None]
            dd = gapv.norm(dim=-1).clamp(min=1e-3)
            closing = ((rd.body_link_lin_vel_w[:, ends, None] - bd.body_link_lin_vel_w[:, None, tgts]) * gapv).sum(-1) / dd
            r = r + 0.05 * (tgt_w * closing.clamp(0.0, 8.0) * torch.exp(-dd / (0.2 * SIZE))).amax((1, 2))
            me, op = ring.world("red"), ring.world("blue")
            d = (op[0][:, :2] - me[0][:, :2]).norm(dim=-1)
            if d_prev is not None:                                 # getting into range is paid once, by the distance closed, down to arm's length
                r = r + 2.0 * (d_prev.clamp(min=0.7 * SIZE) - d.clamp(min=0.7 * SIZE))
            d_prev = d
            kd = (op[0][:, 2] < FALL_Z * SIZE) & ~down & (t - hit_at < 50)
            down |= op[0][:, 2] < FALL_Z * SIZE
            fell = (me[0][:, 2] < FALL_Z * SIZE) & alive
            r = r + 5.0 * kd - 5.0 * fell - 0.002 * act.square().mean(-1)
            r = r - 0.03 * (d < 0.45 * SIZE) - 0.1 * (1.0 - me[1][:, 2, 2])            # no clinching, no diving in head first
            r = r - 0.05 * torch.cdist(z, clip_z).amin(-1).square()                    # stay near moves a person has made
            A.append(act), LP.append(torch.distributions.Normal(mu, net.log_std.exp()).log_prob(act).sum(-1)), V.append(v)
            Rw.append(r * alive), AL.append(alive.clone())
            alive &= ~fell
        ring.command.clear()
        B = {k: torch.stack(x, 1) for k, x in (("s", S), ("o", O), ("z", Zp), ("a", A), ("lp", LP), ("v", V), ("r", Rw), ("alive", AL))}   # [N, T, ...]
        live = B["alive"].float()
        nxt = torch.cat((live[:, 1:], torch.zeros(N, 1, device=dev)), 1)
        adv, gae = torch.zeros_like(B["r"]), 0.0
        for t in range(T - 1, -1, -1):
            nv = B["v"][:, t + 1] if t + 1 < T else torch.zeros(N, device=dev)
            delta = B["r"][:, t] + GAMMA * nxt[:, t] * nv - B["v"][:, t]
            gae = delta + GAMMA * LAM * nxt[:, t] * gae
            adv[:, t] = gae
        ret = adv + B["v"]
        adv = (adv - adv[live.bool()].mean()) / (adv[live.bool()].std() + 1e-6)
        ahead = net.no(B["o"])[:, AHEAD:]                          # what the opponent's stream really looked like AHEAD ticks later
    for _ in range(EPOCHS):
        for i in torch.randperm(N, device=dev).chunk(BATCHES):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                dist, v, guess = net(B["s"][i], B["o"][i], B["z"][i], blind=a.blind)
            w = live[i]
            ratio = (torch.distributions.Normal(dist.loc.float(), net.log_std.exp()).log_prob(B["a"][i]).sum(-1) - B["lp"][i]).exp()
            pg = -(torch.min(ratio * adv[i], ratio.clamp(1 - CLIP, 1 + CLIP) * adv[i]) * w).sum() / w.sum()
            vl = ((v.float() - ret[i]).pow(2) * w).sum() / w.sum()
            gl = ((guess.float()[:, :-AHEAD] - ahead[i]).pow(2).mean(-1) * w[:, AHEAD:]).sum() / w[:, AHEAD:].sum()
            loss = pg + 0.5 * vl + 0.5 * gl
            if prior is not None:                                  # the deliberate part: how far this move is from the default
                away = (net.added.float().square().mean(-1) * w).sum() / w.sum()
                loss = loss + a.stay * away
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    with torch.no_grad():
        still = ((ahead - net.no(B["o"])[:, :-AHEAD]).pow(2).mean(-1) * live[:, AHEAD:]).sum() / live[:, AHEAD:].sum()   # error of guessing "nothing changes"
    print(json.dumps({"it": it, "min": round((time.time() - t0) / 60, 1), "reward": round(B["r"].sum(1).mean().item(), 3),
                      "impulse_to_head_or_body_Ns": round(delivered.mean().item(), 2), "sharp_hits_per_episode": round(sharp_n.mean().item(), 3),
                      "episodes_with_a_sharp_hit": round((sharp_n > 0).float().mean().item(), 3), "knockdowns": round(down.float().mean().item(), 4),
                      "red_fell": round((~alive).float().mean().item(), 4), "impulse_taken_Ns": round(taken.mean().item(), 2), "end_distance_m": round(d.mean().item(), 2),
                      "opponent_guess_error": round(gl.item(), 4), "error_if_nothing_changed": round(still.item(), 4),
                      "move_step": round(B["a"].abs().mean().item(), 3)} | ({"away_from_default": round(away.item(), 4)} if prior is not None else {})), flush=True)
    if it % 25 == 24 or it == a.iters - 1:
        pool.append((copy.deepcopy(net.state_dict()), net.memory))
        if len(pool) > 8:
            pool.pop(random.randrange(1, len(pool) - 1))
        torch.save({"net": net.state_dict(), "ds": s0.shape[-1], "do": o0.shape[-1], "ticks": T, "memory": not a.no_memory, "it": it, "duo": prior is not None}, os.path.join(a.out, f"brain_{it + 1:04d}.pt"))
