"""Pretraining, the way a language model is pretrained: before the brain is ever asked to hit anything, it learns to
continue human motion. Two fighters replay human clips through the move language; at every tick the brain is asked for
the next move vector the person made, given its own body, its own previous moves, and the other fighter. The vector it
is standing on is jostled, so it also learns to come back to human motion from slightly off it. What it ends up with
is a default: left alone, it stands, steps and holds guard like the people in the clips.

  PYTHONPATH=src:tools python tools/brain_pretrain.py --ckpt <body.pt> --motion_dir data/cmu_h2 --lang logs/move_v0.pt --out logs/brain_pre
"""
import argparse
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import AHEAD, GROUPS, STEP, Brain, feel, hint_of, mates, pack
from ring import SIDES, SIZE, STAND, Ring

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--motion_dir", required=True)
ap.add_argument("--lang", required=True)
ap.add_argument("--envs", type=int, default=512)
ap.add_argument("--iters", type=int, default=200)
ap.add_argument("--ticks", type=int, default=150)
ap.add_argument("--jostle", type=float, default=0.12, help="how far the vector the body is standing on is pushed off the clip")
ap.add_argument("--stand", type=float, default=0.7, help="share of starts taken from guard, boxing and footwork clips")
ap.add_argument("--k", type=int, default=2, help="the intent it is shown is where the person is 0.1 * (k + 1) s later")
ap.add_argument("--jump", type=float, default=0.025, help="chance per tick that the person being copied switches to a different move from a similar pose; only the intent says so")
ap.add_argument("--pairs", type=float, default=0.0, help="share of bouts that replay two people who really sparred each other (clips named X_A / X_B), placed as they stood")
ap.add_argument("--punch", action="store_true", help="also tell it, per hand, whether the person is about to punch (hand going 0.2 body-sizes further forward over the next 0.3 s): a habit that punches on command instead of averaging punches away")
ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--width", type=int, default=256)
ap.add_argument("--out", default="logs/brain_pre")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda:0"
N, T = a.envs, a.ticks
ring = Ring(N, a.ckpt, a.motion_dir, dev)
lang, lk = move_lang.load(a.lang, dev)
m = ring.motion
ids = torch.arange(N, device=dev)
ok = torch.arange(m.root_p.shape[0], device=dev)
ok = ok[(m.clip_end[m.clip_id[ok]] - ok > T + 20) & (m.root_p[ok, 2] > 0.65 * SIZE)]
is_stand = torch.tensor([n.startswith(STAND) for n in m.names], device=dev)
stand = ok[is_stand[m.clip_id[ok]]]
ring.reset = lambda i: None
mate = mates(m)
duo = ok[mate[ok] >= 0]
print(f"{len(duo)} starting moments with a sparring partner", flush=True)
from ring import _heading  # noqa: E402
print(f"{len(ok)} starting moments, {len(stand)} of them in guard, boxing or footwork clips", flush=True)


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
    ring.a_prev[side][:] = 0.0


net = opt = None
t0 = time.time()
for it in range(a.iters):
    with torch.no_grad():
        g = {s: torch.where(torch.rand(N, device=dev) < a.stand, stand[torch.randint(len(stand), (N,), device=dev)], ok[torch.randint(len(ok), (N,), device=dev)]) for s in SIDES}
        r = SIZE * (0.8 + 1.2 * torch.rand(N, device=dev))
        th = math.pi * (2 * torch.rand(N, device=dev) - 1)
        hb = math.pi * (2 * torch.rand(N, device=dev) - 1)
        pair = torch.rand(N, device=dev) < (a.pairs if len(duo) else 0.0)
        if pair.any():
            g["red"] = torch.where(pair, duo[torch.randint(len(duo), (N,), device=dev)], g["red"])
            g["blue"] = torch.where(pair, mate[g["red"]], g["blue"])
            turn = -_heading(m.root_R[g["red"]])                    # red is put at the origin facing +x; blue goes where the partner really stood
            c, sn, d = torch.cos(turn), torch.sin(turn), (m.root_p[g["blue"]] - m.root_p[g["red"]])[:, :2]
            xy = torch.where(pair[:, None], torch.stack((c * d[:, 0] - sn * d[:, 1], sn * d[:, 0] + c * d[:, 1]), -1), torch.stack((r * torch.cos(th), r * torch.sin(th)), -1))
            hb = torch.where(pair, _heading(m.root_R[g["blue"]]) + turn, hb)
        else:
            xy = torch.stack((r * torch.cos(th), r * torch.sin(th)), -1)
        place("red", g["red"], torch.zeros(N, 2, device=dev), torch.zeros(N, device=dev))
        place("blue", g["blue"], xy, hb)
        ring.sim.forward()
        ring.fresh[:] = True
        size = {s: a.jostle * torch.rand(N, 1, device=dev) * (torch.rand(N, 1, device=dev) < 0.7) for s in SIDES}      # 30% of fighters are not jostled at all
        drift = {s: torch.zeros(N, move_lang.Z, device=dev) for s in SIDES}
        on = {s: lang.write(move_lang.commands(m, g[s], lk["G"])) for s in SIDES}                                       # the vector each body is standing on
        S, O, Zp, A, Hn = [], [], [], [], []
        mask = {s: ((torch.rand(N, GROUPS, device=dev) < 0.5) & (torch.rand(N, 1, device=dev) < 0.8)).float() for s in SIDES}   # each part given half the time; one fighter in five is told nothing
        for t in range(T):
            feels = {s: feel(ring, s) for s in SIDES}
            for s in SIDES:                                        # a change of plan: history says one thing, the intent now says another
                f = ring.f[s]
                to = ring.graph["next"][f, torch.randint(ring.K, (N,), device=dev)]
                ring.f[s] = torch.where((torch.rand(N, device=dev) < a.jump) & ~pair & (m.clip_end[m.clip_id[to]] - to > T + 20), to, f)
            for s in SIDES:                                        # one tick on, the person is at the next frame; the brain is asked for the step that gets there
                true_next = lang.write(move_lang.commands(m, torch.minimum(ring.f[s] + 1, m.clip_end[m.clip_id[ring.f[s]]] - 1), lk["G"]))
                hn = pack(hint_of(m, ring.graph["track"], ring.f[s], a.k), mask[s])
                if a.punch:
                    fwd = ring.graph["track"][ring.f[s]][:, :, :2, 0]              # [N, 10 steps of 0.1 s, left hand / right hand] forward of the pelvis
                    hn = torch.cat((hn, (fwd[:, 3] - fwd[:, 0] > 0.2 * SIZE).float()), -1)
                Hn.append(hn)
                S.append(feels[s][0]), O.append(feels[s][1]), Zp.append(on[s]), A.append(((true_next - on[s]) / STEP).clamp(-3, 3))
                drift[s] = 0.9 * drift[s] + 0.44 * torch.randn_like(drift[s]) / move_lang.Z ** 0.5
                on[s] = F.normalize(true_next + size[s] * drift[s], dim=-1)
                ring.command[s] = lang.read(on[s])
            ring.tick()
        ring.command.clear()
        B = {k: torch.stack(x, 0).view(T, 2, N, -1).permute(1, 2, 0, 3).reshape(2 * N, T, -1) for k, x in (("s", S), ("o", O), ("z", Zp), ("a", A), ("h", Hn))}
        if net is None:
            net = Brain(B["s"].shape[-1], B["o"].shape[-1], d=a.width, layers=a.layers, ticks=T, dh=4 * GROUPS + 2 * a.punch).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
        net.ns.see(B["s"].flatten(0, 1))
        net.no.see(B["o"].flatten(0, 1))
        ahead = net.no(B["o"])[:, AHEAD:]
    for _ in range(2):
        for i in torch.randperm(2 * N, device=dev).chunk(8):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                dist, _, guess = net(B["s"][i], B["o"][i], B["z"][i], hint=B["h"][i])
            move = (dist.loc.float() - B["a"][i]).square().mean()
            gl = (guess.float()[:, :-AHEAD] - ahead[i]).square().mean()
            opt.zero_grad()
            (move + 0.5 * gl).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    if it % 5 == 4:
        told = B["h"][:, :, 3 * GROUPS:4 * GROUPS].sum(-1)[:, 0] > 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            e = (net(B["s"][:256], B["o"][:256], B["z"][:256], hint=B["h"][:256])[0].loc.float() - B["a"][:256]).square().mean((1, 2))
        split = {"error_when_told_an_intent": round(e[told[:256]].mean().item(), 4), "error_when_told_nothing": round(e[~told[:256]].mean().item(), 4)}
        print(json.dumps({"it": it, "min": round((time.time() - t0) / 60, 1), "next_move_error": round(move.item(), 4),
                          "error_if_it_said_nothing": round(B["a"].square().mean().item(), 4), "opponent_guess_error": round(gl.item(), 4)} | split | ({"ticks_told_to_punch": round(B["h"][:, :, -2:].mean().item(), 4)} if a.punch else {})), flush=True)
    if it % 50 == 49 or it == a.iters - 1:
        torch.save({"net": net.state_dict(), "ds": B["s"].shape[-1], "do": B["o"].shape[-1], "ticks": T, "memory": True, "it": it, "dh": 4 * GROUPS + 2 * a.punch, "k": a.k,
                    "width": a.width, "layers": a.layers}, os.path.join(a.out, f"pre_{it + 1:04d}.pt"))
