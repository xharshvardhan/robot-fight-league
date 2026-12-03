"""Fight training for the two-part fighter (brain.Pilot). The habit brain is frozen: it moves the whole body the way
people move, and carries out an intent ("right hand there, pelvis there, shortly"). Only the intent part is trained
here: every 0.02 s it watches the opponent and says where the hands (and, with --feet, the feet) and pelvis should go.
It is paid for sharp impacts of its hands and feet on the other's head and body and for knockdowns, and pays for
falling, clinching and (in self-play) for what it takes.

  PYTHONPATH=src:tools python tools/pilot_train.py --ckpt <body.pt> --motion_dir data/cmu_h2 --lang logs/move_v0.pt \
      --habit logs/habit_k2/pre_0200.pt --out logs/pilot_v0
"""
import argparse
import copy
import json
import math
import os
import random
import re
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import AHEAD, GROUPS, XO, Brain, Driver, Pilot, Steady, grow, hint_of, mates
from ring import CLOSE_LO, FALL_Z, SIZE, STRIKE_V, STRIKER, Ring, _heading, _yaw

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--motion_dir", required=True)
ap.add_argument("--lang", required=True)
ap.add_argument("--habit", required=True)
ap.add_argument("--envs", type=int, default=512)
ap.add_argument("--iters", type=int, default=300)
ap.add_argument("--ticks", type=int, default=150)
ap.add_argument("--window", type=int, default=150, help="ticks of memory; a bout (--ticks) may be longer")
ap.add_argument("--face", type=float, default=0.0, help="paid every tick for facing the opponent, charged for standing out of range")
ap.add_argument("--wild", type=float, default=0.0, help="share of bouts that start close and turned any way, as in the middle of a fight")
ap.add_argument("--head", type=float, default=2.0, help="what a hit on the head is worth, against 1 for the chest")
ap.add_argument("--low", type=float, default=1.0, help="what a hit on the waist or pelvis is worth")
ap.add_argument("--vary", type=float, default=0.0, help="a punch with the same hand to the same place as the last one pays (1 - 0.6 * vary) times; a different hand or place pays (1 + 0.5 * vary) times")
ap.add_argument("--only", default=None, choices=["left", "right"], help="a test: only this hand is paid for anything")
ap.add_argument("--profile", action="store_true", help="print where each iteration's time goes")
ap.add_argument("--cmd", action="store_true", help="the fighter is told which hand to punch with (changed every 2 s; sometimes left to itself); a punch with the other hand pays a fifth")
ap.add_argument("--force", type=float, default=0.0, help="share of bouts that open with the fighter made to throw a real boxer's punch with the hand it is told, which it is then trained to copy")
ap.add_argument("--step", type=float, default=0.0, help="paid for every tick with a foot off the floor, up to the 8% of a bout that boxers spend stepping")
ap.add_argument("--point", type=float, default=0.0, help="paid for every clean punch (a fast touch on the head or body, however light), times what the place is worth: what makes a jab worth throwing")
ap.add_argument("--pairs", type=float, default=0.0, help="share of bouts that start from a moment of real sparring: both fighters posed and placed as the two people were")
ap.add_argument("--side", type=float, default=40.0)
ap.add_argument("--feet", action="store_true", help="the intent may also place the feet (kicks); otherwise the habit owns the feet")
ap.add_argument("--selfplay", action="store_true")
ap.add_argument("--delay", type=int, default=0)
ap.add_argument("--taken", type=float, default=0.6)
ap.add_argument("--push", action="store_true", help="the intent shoves the move vector itself (a change of plan); the habit carries the new plan on")
ap.add_argument("--stay", type=float, default=0.5, help="with --push: what a shove costs, by its size squared")
ap.add_argument("--prior", action="store_true", help="charge movement more in the directions human boxers rarely move (from the habit's own spread), so the fighter stays boxer-like")
ap.add_argument("--circle", type=float, default=0.0, help="paid per tick for stepping around the opponent at fighting range (sideways speed with a foot off the floor and no sliding)")
ap.add_argument("--slip", type=float, default=0.0, help="paid when a fast fist that was closing on the head misses because the head moved, with no retreat; twice this for a clean hit within 0.7 s after")
ap.add_argument("--win", type=float, default=0.0, help="with --selfplay: paid at the final bell for the margin of the whole bout (landed minus taken), up to this much either way")
ap.add_argument("--taken_max", type=float, default=0.0, help="with --selfplay: let the cost of being hit rise from --taken toward this while the fighter keeps attacking, and fall back when it stops (0 = fixed cost)")
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--gamma", type=float, default=0.99, help="how much the next tick counts next to this one; 0.997 lets the final bell be felt from the start of a 9 s bout")
ap.add_argument("--warm", type=int, default=0, help="rounds at the start in which only the judge of how-it-is-going learns, not the fighter (use after changing rewards or opponents)")
ap.add_argument("--reach", type=float, default=0.05, help="paid every tick a fist travels toward a target at close range: useful to learn to hit at all, but it also pays for holding arms out (set 0 for a fighter that already hits)")
ap.add_argument("--guard", type=float, default=0.0, help="at fighting range, per tick and per hand that is not punching: paid for being back by the head, charged for hanging out in front (the stiff reaching arm)")
ap.add_argument("--windup", type=float, default=0.0, help="charged per tick and per hand drawn back behind the chest (the big telegraphed backswing the coach sees)")
ap.add_argument("--clinch", type=float, default=0.0, help="smothering: hits landed chest-to-chest pay nothing, and staying there beyond 0.5 s costs this per tick")
ap.add_argument("--kl", type=float, default=0.02, help="stop a round's learning early once the fighter has changed this much (0 = never)")
ap.add_argument("--foes", type=int, default=1, help="with --selfplay: how many different past selves share each round (fighters split evenly between them), chosen in favour of those that still win")
ap.add_argument("--anchors", default="", help="with --selfplay: comma-separated fighter files kept in the pool for good as fixed opponents")
ap.add_argument("--add", action="store_true", help="with --cmd: instructions add to a hit's pay (base 0.25, +0.5 per instruction obeyed, +0.5 for all) instead of zeroing disobedient hits")
ap.add_argument("--miss", type=float, default=0.0, help="with --aim: what a hit on the wrong target is still worth (0 = nothing)")
ap.add_argument("--aim", action="store_true", help="with --cmd: the instruction also names a target (head or body); told one, hits elsewhere are paid --miss")
ap.add_argument("--balance", action="store_true", help="with --cmd: set the left-hand bonus every round so that being told left earns as much as being told right")
ap.add_argument("--left", type=float, default=1.0, help="with --cmd: what a left-arm hit is worth next to a right-arm one (above 1 to build up the weaker hand)")
ap.add_argument("--steady", type=float, default=0.0, help="charged every tick for planted feet sliding (m/s) and joints jerking (per 50 rad/s2) more than in the human clips")
ap.add_argument("--kd", type=float, default=5.0, help="what a knockdown that follows a hit pays")
ap.add_argument("--std", type=float, default=None)
ap.add_argument("--no_memory", action="store_true")
ap.add_argument("--resume", default=None)
ap.add_argument("--out", default="logs/pilot_v0")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda:0"
GAMMA, LAM, CLIP, LR, EPOCHS, BATCHES = 0.99, 0.95, 0.2, 2e-4, 4, 4
N, T, W = a.envs, a.ticks, a.window
ring = Ring(N, a.ckpt, a.motion_dir, dev)
lang, lk = move_lang.load(a.lang, dev)
m = ring.motion
parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
zone_w = torch.tensor([a.head if re.search("head|d435|mid360", x) else 1.0 if re.search("torso|logo", x) else a.low if re.search("waist|pelvis", x) else 0.0 for x in parts], device=dev)
combo_of = torch.tensor([[3 * ("left" in h) + (0 if re.search("head|d435|mid360", x) else 1 if re.search("torso|logo", x) else 2) for x in parts] for h in parts], device=dev)   # [part that hit, part it hit] -> which hand and which place
striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
bn = [x.split("/")[-1] for x in ring.scene["red"].body_names]
ends = [bn.index(b) for b in bn if re.search("wrist_yaw_link|ankle_roll_link", b)]
end_hand = torch.tensor([[float("wrist" in bn[i] and "left" in bn[i]) for i in ends], [float("wrist" in bn[i] and "right" in bn[i]) for i in ends]], device=dev)   # [left, right] x ends
tgts = [bn.index(next(b for b in bn if b in ("head_link", "head_yaw_link"))), bn.index("torso_link")]
tgt_w = torch.tensor([a.head, 1.0], device=dev)
reset_ring = ring.reset
mate = mates(m)
duo = torch.arange(len(mate), device=dev)
duo = duo[(mate >= 0) & (m.clip_end[m.clip_id] - duo > 100) & (m.root_p[:, 2] > 0.65 * SIZE)]
ids = torch.arange(N, device=dev)
head_part = torch.tensor([bool(re.search("head|d435|mid360", x)) for x in parts], device=dev)
left_part = torch.tensor(["left" in x for x in parts], device=dev)
LEAD, HOLD, SEG = 25, 45, 100                                    # a forced punch starts 0.5 s before full reach and is held 0.9 s; an instruction lasts 2 s
reach = mv3(_yaw(-_heading(m.root_R))[:, None], m.body_p[:, ring.limbs[:2]] - m.root_p[:, None])[..., 0]            # how far forward each hand is, left then right
peak = torch.arange(len(mate), device=dev)
near = (m.root_p[mate.clamp(min=0)] - m.root_p)[:, :2].norm(dim=-1) < 1.4 * SIZE
room = (mate >= 0) & near & (peak - LEAD >= m.clip_start[m.clip_id]) & (m.clip_end[m.clip_id] - peak > 120)
demos = [peak[room & (reach[:, k] > reach[mate >= 0, k].quantile(0.97))] - LEAD for k in (0, 1)] if a.force else None
if a.force:
    print(f"real punches to force: {len(demos[0])} left, {len(demos[1])} right", flush=True)


def orders(n):
    """Fresh instructions for n fighters: a fifth are left to themselves, the rest are told left or right."""
    k = torch.randint(5, (n,), device=dev)
    hand = torch.stack(((k == 1) | (k == 2), k >= 3), -1).float()
    if not a.aim:
        return hand
    j = torch.randint(3, (n,), device=dev)                        # and a third each: no target, head, body
    return torch.cat((hand, torch.stack((j == 1, j == 2), -1).float()), -1)


hk = torch.load(a.habit, map_location=dev)
DO = hk["do"] + XO                                             # numbers describing the opponent (more with SEE=1)
habit = Brain(hk["ds"], DO, ticks=hk["ticks"], dh=4 * GROUPS)
habit.load_state_dict(grow(hk["net"], DO), strict=False)
left_w = a.left
stay_w = 1.0                                                   # set once the fighter exists: --prior
hit_cost = a.taken                                             # what being hit costs now; rises with --taken_max
CW = 4 if a.aim else 2                                         # numbers in an instruction: left, right (, head, body)
intent = Brain(hk["ds"], DO, dz=32 if a.push else 3 * GROUPS, ticks=W, memory=not a.no_memory, dh=CW * a.cmd)
if a.cmd:
    nn.init.zeros_(intent.eh.weight)                              # an instruction changes nothing until training gives it a meaning
    nn.init.zeros_(intent.eh.bias)
intent.ns.load_state_dict(habit.ns.state_dict())
intent.no.load_state_dict(habit.no.state_dict())
intent.log_std.data.fill_(math.log(a.std or (0.12 if a.push else 0.3)))
def widen(old):
    """A fighter that knew fewer instructions than this run uses: the new ones start out meaning nothing to it."""
    w = old.get("intent.eh.weight")
    if a.cmd and w is not None and w.shape[1] < CW:
        old["intent.eh.weight"] = F.pad(w, (0, CW - w.shape[1]))
    return grow(old, DO)


class Squad:
    """Several past selves share the blue corner: fighter i is driven by brain who[i]. Every brain looks at every bout
    (so each keeps an exact history of the bouts that are its own) and the move made is the one from the brain in charge."""

    def __init__(self, drivers, who):
        self.drivers, self.who, self.cmd = drivers, who, None

    def step(self):
        for d in self.drivers:
            d.cmd = self.cmd
            d.step()
        z = torch.stack([d.z for d in self.drivers], 1)[torch.arange(len(self.who), device=self.who.device), self.who]
        for d in self.drivers:
            d.z = z
        d.ring.command[d.side] = d.lang.read(z)


net = Pilot(habit, intent, [1, 1, int(a.feet), int(a.feet), 1], hk["k"], a.push).to(dev)
if a.resume:
    net.load_state_dict(widen(torch.load(a.resume, map_location=dev)["net"]), strict=not a.cmd)
if a.prior:
    stay_w = (-2 * habit.log_std).exp().to(dev)
    stay_w = stay_w / stay_w.mean()
opt = torch.optim.Adam(net.intent.parameters(), lr=a.lr)
if a.resume:                                                   # carry on where the last run stopped: the optimiser's memory and the two self-adjusting weights
    _ck = torch.load(a.resume, map_location=dev)
    try:
        opt.load_state_dict(_ck["opt"])
        if any(st.get("exp_avg") is not None and st["exp_avg"].shape != q.shape for q, st in opt.state.items()):
            raise ValueError("the fighter has grown since this was saved")      # start the optimiser afresh
        for _g in opt.param_groups:
            _g["lr"] = a.lr
    except (KeyError, ValueError):
        opt = torch.optim.Adam(net.intent.parameters(), lr=a.lr)
    hit_cost, left_w = max(a.taken, min(_ck.get("hit_cost", a.taken), a.taken_max or a.taken)), _ck.get("left_w", left_w) if a.balance else left_w
    del _ck
foes = [copy.deepcopy(net).eval() for _ in range(a.foes)]
pool = [{"net": copy.deepcopy(net.state_dict()), "beaten": 0.5, "fixed": False}]      # beaten: how often the learner has out-landed it lately
for f in filter(None, a.anchors.split(",")):
    foes[0].load_state_dict(widen(torch.load(f, map_location=dev)["net"]), strict=not a.cmd)
    pool.append({"net": copy.deepcopy(foes[0].state_dict()), "beaten": 0.5, "fixed": True})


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
    """Red at the origin facing +x; blue 0.8 to 1.7 body-scaled metres away, up to --side degrees off line. Returns each side's starting frame."""
    ring.reset = reset_ring
    ring.reset(ids)
    ring.reset = lambda i: None
    g = {s: ring.starts[torch.randint(len(ring.starts), (N,), device=dev)] for s in ("red", "blue")}
    r = SIZE * (0.8 + 0.9 * torch.rand(N, device=dev))
    th = math.radians(a.side) * (2 * torch.rand(N, device=dev) - 1)
    wild = torch.rand(N, device=dev) < a.wild
    r = torch.where(wild, SIZE * (0.6 + 0.4 * torch.rand(N, device=dev)), r)
    turn = lambda: torch.where(wild, math.radians(130), math.radians(30)) * (2 * torch.rand(N, device=dev) - 1)  # noqa: E731
    xy, hr, hb = torch.stack((r * torch.cos(th), r * torch.sin(th)), -1), turn() * wild, th + math.pi + turn()
    pair = torch.rand(N, device=dev) < (a.pairs if len(duo) else 0.0)
    forced, hand = torch.rand(N, device=dev) < a.force, torch.randint(2, (N,), device=dev)
    if forced.any():
        for k in (0, 1):
            g["red"] = torch.where(forced & (hand == k), demos[k][torch.randint(len(demos[k]), (N,), device=dev)], g["red"])
    pair = pair | forced
    if pair.any():                                             # red at the origin facing +x; blue where the sparring partner really stood
        g["red"] = torch.where(pair & ~forced, duo[torch.randint(len(duo), (N,), device=dev)], g["red"])
        g["blue"] = torch.where(pair, mate[g["red"]], g["blue"])
        rot = -_heading(m.root_R[g["red"]])
        c, sn, d = torch.cos(rot), torch.sin(rot), (m.root_p[g["blue"]] - m.root_p[g["red"]])[:, :2]
        xy = torch.where(pair[:, None], torch.stack((c * d[:, 0] - sn * d[:, 1], sn * d[:, 0] + c * d[:, 1]), -1), xy)
        hr, hb = torch.where(pair, 0.0, hr), torch.where(pair, _heading(m.root_R[g["blue"]]) + rot, hb)
    place("red", g["red"], torch.zeros(N, 2, device=dev), hr)
    place("blue", g["blue"], xy, hb)
    ring.sim.forward()
    ring.fresh[:] = True
    return g, forced, hand


def driver(model, side, g, **kw):
    return Driver(model, ring, side, lang, lang.write(move_lang.commands(m, g[side], lk["G"])), hint_of(m, ring.graph["track"], g[side], model.k), delay=a.delay, **kw)


clock = {}


def lap(name, since):
    if a.profile:
        torch.cuda.synchronize()
        clock[name] = clock.get(name, 0.0) + time.time() - since
    return time.time()


t0 = time.time()
for it in range(a.iters):
    tk = lap("", time.time())
    with torch.no_grad():
        g, forced, hand = start()
        cmd = {"red": orders(N), "blue": orders(N)}
        cmd["red"] = torch.where(forced[:, None], F.pad(F.one_hot(hand, 2).float(), (0, CW - 2)), cmd["red"])
        aimed = torch.zeros(2, device=dev)                          # paid hits on the told target, and all hits made while a target was told
        hand_pay = torch.zeros(2, device=dev)                       # what the told left and the told right earned this round, before any bonus
        FO, own, obeyed, lefts = [], torch.zeros(N, device=dev), torch.zeros(N, device=dev), torch.zeros(N, device=dev)
        red = driver(net, "red", g, sample=True)
        blue = None
        if a.selfplay:
            w = torch.tensor([(1 - p["beaten"]) ** 2 + 0.05 for p in pool])    # mostly the ones that still win
            loose, fixed = [j for j, p in enumerate(pool) if not p["fixed"]], [j for j, p in enumerate(pool) if p["fixed"]]
            if a.foes > 1:                                          # one group meets the newest self, half the rest meet fixed anchors every round, the others a past self
                n_fix = a.foes // 2 if fixed else 0
                met = [loose[-1]] + [random.choice(fixed) for _ in range(n_fix)] + [loose[j] for j in torch.multinomial(w[loose], a.foes - 1 - n_fix, replacement=True).tolist()]
            else:
                met = [random.randrange(len(pool))]
            who = torch.arange(N, device=dev) % a.foes
            for f, j in zip(foes, met):
                f.load_state_dict(pool[j]["net"])
            blue = Squad([driver(f, "blue", g, sample=True, learn=False) for f in foes], who)
        A, LP, V, Rw, AL = [], [], [], [], []
        alive = torch.ones(N, dtype=torch.bool, device=dev)
        down = torch.zeros(N, dtype=torch.bool, device=dev)
        hit_at = torch.full((N,), -999, device=dev)
        delivered, sharp_n, taken = (torch.zeros(N, device=dev) for _ in range(3))
        stepped = torch.zeros(N, device=dev)
        threat, cool = torch.zeros(N, 2, dtype=torch.long, device=dev), torch.zeros(N, 2, dtype=torch.long, device=dev)   # per opposing fist: ticks left to watch it, ticks before it counts again
        near, hp0, d0 = torch.zeros(N, 2, device=dev), torch.zeros(N, 2, 3, device=dev), torch.zeros(N, 2, device=dev)
        hurt, def_at = torch.zeros(N, 2, dtype=torch.bool, device=dev), torch.full((N,), -999, device=dev)
        held = torch.zeros(N, dtype=torch.long, device=dev)        # ticks in a row spent chest-to-chest
        threats_n, slips_n = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
        last, punch_at, pay = torch.full((N,), -1, device=dev), torch.full((N,), -999, device=dev), torch.ones(N, device=dev)
        steady, d_prev = Steady(ring), None
        for t in range(T):
            if a.cmd and t and t % SEG == 0:
                cmd = {"red": orders(N), "blue": orders(N)}
            red.cmd = cmd["red"]
            red.clock = torch.stack((torch.full((N,), t / T, device=dev), (delivered - taken) / 50.0), -1)
            now = forced & (t < HOLD)                               # made to throw the real punch: the move vector follows the boxer's
            fr = ring.f["red"]
            act, logp, v = red.step((now, lang.write(move_lang.commands(m, torch.minimum(fr + 1, m.clip_end[m.clip_id[fr]] - 1), lk["G"]))) if a.force else None)
            FO.append(now)
            tk = lap("bookkeeping and rewards", tk)
            if blue:
                blue.cmd = cmd["blue"]
                blue.step()
            tk = lap("the two brains deciding", tk)
            ring.contacts = []
            ring.tick()
            tk = lap("physics and body controller", tk)
            row = steady.see(("red",))
            r = torch.zeros(N, device=dev)
            hit_now, landed_now = torch.zeros(N, dtype=torch.bool, device=dev), torch.zeros(N, dtype=torch.bool, device=dev)
            if ring.contacts:
                call = torch.cat(ring.contacts)
                call = call[striker[call[:, 6].long()]]             # impacts made by a hand, forearm, shin or foot
                val = zone_w[call[:, 3].long()] * ((call[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * call[:, 0]
                e, on_blue = call[:, 4].long(), call[:, 5] == 1
                true = val.clone()                                  # the hit as the referee scores it; val below becomes what training pays for it
                if a.clinch and d_prev is not None:                 # smothered: a hit landed chest-to-chest earns nothing
                    val = torch.where(on_blue & (d_prev[e] < 0.5 * SIZE), 0.0, val)
                obey = torch.ones(len(e), device=dev)
                if a.only:
                    obey = torch.where(on_blue, (left_part[call[:, 6].long()] == (a.only == "left")).float(), obey)
                    val = val * obey
                if a.cmd:                                           # told a hand: only that hand's hits are paid
                    lf = left_part[call[:, 6].long()]
                    c, aim = cmd["red"][e][:, :2], cmd["red"][e][:, 2:]
                    match = torch.where(lf, c[:, 0], c[:, 1]) > 0
                    obey = torch.where(c.sum(-1) > 0, match.float(), 1.0)
                    own.index_add_(0, e[on_blue], val[on_blue] * (c.sum(-1) > 0)[on_blue])     # counted before the pay is cut, so the share is what it really did
                    obeyed.index_add_(0, e[on_blue], (val * match)[on_blue])
                    if a.aim:
                        hd = head_part[call[:, 3].long()]
                        on = torch.where(hd, aim[:, 0], aim[:, 1]) > 0
                        asked = on_blue & (aim.sum(-1) > 0)
                        aimed[0] += true[asked & on].sum()
                        aimed[1] += true[asked].sum()
                    if a.add:                                       # every clean hit earns a base; each instruction obeyed adds to it; obeying all adds more
                        hand_on = c.sum(-1) > 0
                        if a.aim:
                            val = torch.where(asked, val / zone_w[call[:, 3].long()].clamp(min=1e-6), val)   # a named target: head and body are worth the same
                            n_on, n_hit = hand_on.float() + asked.float(), (hand_on & match).float() + (asked & on).float()
                        else:
                            n_on, n_hit = hand_on.float(), (hand_on & match).float()
                        obey = torch.where(n_on > 0, 0.25 + 0.5 * n_hit + 0.5 * (n_hit == n_on).float(), 1.0)
                        val = torch.where(on_blue, val * obey, val)
                    else:
                        val = torch.where(on_blue, val * obey, val)
                        if a.aim:                                   # told a target: hits anywhere else are worth --miss
                            val = torch.where(asked & ~on, val * a.miss, val)
                    told_hand = on_blue & (c.sum(-1) > 0)               # bouts with no hand told say nothing about which instruction earns more
                    hand_pay[0] += (val * lf)[told_hand].sum()
                    hand_pay[1] += (val * ~lf)[told_hand].sum()
                    val = torch.where(told_hand & lf & (c[:, 0] > 0), val * left_w, val)   # the bonus is for a left that was asked for, never for a left thrown instead of the right
                    lefts.index_add_(0, e[on_blue], (true * lf)[on_blue])
                if a.vary or a.point:                               # a new punch (none in the last 0.3 s) is priced by whether it repeats the one before
                    combo, where = combo_of[call[:, 6].long(), call[:, 3].long()], zone_w[call[:, 3].long()]
                    new = on_blue & (where > 0) & (call[:, 1] > CLOSE_LO + 0.3 * (STRIKE_V - CLOSE_LO)) & (t - punch_at[e] > 15)
                    if a.vary:
                        pay[e[new]] = torch.where(last[e[new]] < 0, 1.0, torch.where(combo[new] == last[e[new]], 1 - 0.6 * a.vary, 1 + 0.5 * a.vary))
                    point = torch.zeros(N, device=dev)
                    point[e[new]] = a.point * where[new] * pay[e[new]] * obey[new]
                    r += point
                    last[e[new]], punch_at[e[new]] = combo[new], t
                    val = torch.where(on_blue, val * pay[e], val)
                r.index_add_(0, e[on_blue], val[on_blue] / 10.0)
                delivered.index_add_(0, e[on_blue], true[on_blue])
                if not a.cmd:
                    lefts.index_add_(0, e[on_blue], (true * left_part[call[:, 6].long()])[on_blue])
                sharp_n.index_add_(0, e[on_blue], (true[on_blue] > 10).float())
                hit_at[e[on_blue & (true > 5)]] = t
                landed_now[e[on_blue & (true > 5)]] = True
                hit_now[e[~on_blue & (true > 0)]] = True
                taken.index_add_(0, e[~on_blue], val[~on_blue])
                if a.selfplay:
                    r.index_add_(0, e[~on_blue], -hit_cost * val[~on_blue] / 10.0)
            rd, bd = ring.scene["red"].data, ring.scene["blue"].data
            gapv = bd.body_link_pos_w[:, None, tgts] - rd.body_link_pos_w[:, ends, None]
            dd = gapv.norm(dim=-1).clamp(min=1e-3)
            closing = ((rd.body_link_lin_vel_w[:, ends, None] - bd.body_link_lin_vel_w[:, None, tgts]) * gapv).sum(-1) / dd
            if a.only:
                closing = closing * end_hand[0 if a.only == "left" else 1][None, :, None]
            if a.cmd:                                               # told a hand: only that hand is paid for travelling at the target
                hc = cmd["red"][:, :2]
                closing = closing * torch.where(hc.sum(-1, keepdim=True) > 0, hc @ end_hand, 1.0)[:, :, None]
                if a.aim:                                           # told a target: only travelling at that one is paid
                    ac = cmd["red"][:, 2:]
                    closing = closing * torch.where(ac.sum(-1, keepdim=True) > 0, ac, 1.0)[:, None, :]
            r = r + a.reach * (tgt_w * closing.clamp(0.0, 8.0) * torch.exp(-dd / (0.2 * SIZE))).amax((1, 2))
            me, op = ring.world("red"), ring.world("blue")
            d = (op[0][:, :2] - me[0][:, :2]).norm(dim=-1)
            if d_prev is not None:                                 # getting into range is paid once, by the distance closed, down to arm's length
                r = r + 2.0 * (d_prev.clamp(min=0.7 * SIZE) - d.clamp(min=0.7 * SIZE))
            d_prev = d
            if a.guard:                                            # a hand is either punching (closing fast on the opponent) or it belongs back by the head
                wp, wv = ring.limbs_now("red")
                wp, wv = wp[:, :2], wv[:, :2]
                aim_at = bd.body_link_pos_w[:, tgts[1]][:, None] - wp
                going = ((wv - bd.body_link_lin_vel_w[:, tgts[1]][:, None]) * aim_at).sum(-1) / aim_at.norm(dim=-1).clamp(min=1e-3)
                home = (rd.body_link_pos_w[:, tgts[0]][:, None] - wp).norm(dim=-1) < 0.30 * SIZE
                out = (rd.body_link_pos_w[:, tgts[1]][:, None] - wp).norm(dim=-1) > 0.50 * SIZE
                idle = going < 1.0
                r = r + a.guard * ((idle & home).float().sum(-1) - (idle & out).float().sum(-1)) * (d < 1.3 * SIZE)
            if a.windup:                                           # a hand pulled back behind the plane of the chest is a telegraph, at any range
                wp = ring.limbs_now("red")[0][:, :2]
                back = ((rd.body_link_pos_w[:, tgts[1]][:, None] - wp) * me[1][:, None, :, 0]).sum(-1)
                r = r - a.windup * (back > 0.10 * SIZE).float().sum(-1)
            if a.clinch:
                held = torch.where(d < 0.5 * SIZE, held + 1, 0)
                r = r - a.clinch * (held > 25)
            if a.circle:                                           # stepping round the opponent at fighting range: sideways speed, a foot off the floor, no sliding
                out = F.normalize(me[0][:, :2] - op[0][:, :2], dim=-1)
                side_v = (me[2][:, 0] * -out[:, 1] + me[2][:, 1] * out[:, 0]).abs().clamp(0, 1.2)
                r = r + a.circle * side_v * (1.0 - row["both_feet_planted"]) * (row["foot_slide_m_s"] < 0.35) * ((d > 0.55 * SIZE) & (d < 1.5 * SIZE))
            if a.slip:                                             # a fast fist closing on the head that then misses because the head moved, with no backing off
                bp, bv = ring.limbs_now("blue")
                hp, hv = rd.body_link_pos_w[:, tgts[0]], rd.body_link_lin_vel_w[:, tgts[0]]
                gap = hp[:, None] - bp[:, :2]
                dist = gap.norm(dim=-1).clamp(min=1e-3)
                vc = ((bv[:, :2] - hv[:, None]) * gap).sum(-1) / dist
                arm = (vc > 1.8) & (dist < 0.45 * SIZE) & (d[:, None] < 1.15 * SIZE) & (threat == 0) & (cool == 0)
                threat, near = torch.where(arm, 12, threat), torch.where(arm, dist, torch.minimum(near, dist))
                hp0, d0, hurt = torch.where(arm[..., None], hp[:, None], hp0), torch.where(arm, d[:, None], d0), torch.where(arm, False, hurt | hit_now[:, None])
                threats_n += arm.sum(-1)
                shift = (hp[:, None] - hp0)
                out = F.normalize(me[0][:, :2] - op[0][:, :2], dim=-1)[:, None]
                sideways = (shift[..., :2] - (shift[..., :2] * out).sum(-1, keepdim=True) * out).norm(dim=-1)
                made = (threat > 0) & (vc <= 0) & (near < 0.30 * SIZE) & ~hurt & (d[:, None] < 1.25 * SIZE) & (d[:, None] - d0 < 0.20 * SIZE) & ((sideways > 0.12 * SIZE) | (shift[..., 2] < -0.08 * SIZE))
                r = r + a.slip * made.any(-1)
                slips_n += made.sum(-1)
                def_at = torch.where(made.any(-1), t, def_at)
                cool = torch.where(made | ((threat == 1) & ~made), 20, (cool - 1).clamp(min=0))
                threat = torch.where(made, 0, (threat - 1).clamp(min=0))
                counter = landed_now & (t - def_at <= 35)
                r = r + 2 * a.slip * counter
                def_at = torch.where(counter, -999, def_at)
            if a.face:
                fwd = F.normalize(me[1][:, :2, 0], dim=-1)
                r = r + a.face * ((fwd * (op[0][:, :2] - me[0][:, :2])).sum(-1) / d.clamp(min=1e-3) - (d / SIZE - 1.0).clamp(0, 1))
            kd = (op[0][:, 2] < FALL_Z * SIZE) & ~down & (t - hit_at < 50)
            down |= op[0][:, 2] < FALL_Z * SIZE
            fell = (me[0][:, 2] < FALL_Z * SIZE) & alive
            if a.step:
                air = 1.0 - row["both_feet_planted"]
                r = r + a.step * air * (stepped < 0.08 * T)
                stepped += air
            r = r - a.steady * ((row["foot_slide_m_s"] - 0.25).clamp(min=0) + ((row["joint_jerk_rad_s2"] - 25.0).clamp(min=0) / 50.0 if "joint_jerk_rad_s2" in row else 0.0))
            r = r + a.kd * kd - 5.0 * fell - 0.03 * (d < 0.45 * SIZE) - 0.1 * (1.0 - me[1][:, 2, 2]) - (a.stay if a.push else 0.0005) * (act.square() * stay_w).mean(-1)
            if a.win:                                               # the final bell, or going down: the whole bout's margin, so trading evenly is worth nothing and winning clearly is
                r = r + a.win * torch.tanh((delivered - taken) / 50.0) * (fell | (t == T - 1))
            A.append(act), LP.append(logp), V.append(v), Rw.append(r * alive), AL.append(alive.clone())
            alive &= ~fell
        ring.command.clear()
        tk = lap("bookkeeping and rewards", tk)
        B = {k: torch.stack(x, 1) for k, x in (("s", red.S), ("o", red.O), ("h", red.Z if a.push else red.H), ("a", A), ("lp", LP), ("v", V), ("r", Rw), ("alive", AL), ("f", FO))}
        B["k"] = torch.stack(red.K, 1) if red.K else None
        if a.cmd:
            B["c"] = torch.stack(red.C, 1)
        live = B["alive"].float()
        nxt = torch.cat((live[:, 1:], (torch.zeros(N, 1, device=dev) if a.win else alive.float()[:, None])), 1)   # without a final-bell reward the bout is only cut short, not over
        adv, gae = torch.zeros_like(B["r"]), 0.0
        for t in range(T - 1, -1, -1):
            nv = B["v"][:, t + 1] if t + 1 < T else B["v"][:, t]     # past the cut: what the last moment was judged to be worth
            delta = B["r"][:, t] + a.gamma * nxt[:, t] * nv - B["v"][:, t]
            gae = delta + a.gamma * LAM * nxt[:, t] * gae
            adv[:, t] = gae
        ret = adv + B["v"]
        adv = (adv - adv[live.bool()].mean()) / (adv[live.bool()].std() + 1e-6)
        ahead = net.no(B["o"])[:, AHEAD:]
    tk = lap("bookkeeping and rewards", tk)
    moved = 0.0
    for _ in range(EPOCHS):
        if a.kl and moved > a.kl:
            break
        for i in torch.randperm(N, device=dev).chunk(BATCHES):
            if a.kl and moved > a.kl:
                break
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = []
                for lo in range(0, max(T - W // 2, 1), W // 2):      # the same hopping memory the fighter had in the bout
                    dist, v, guess = net.intent(B["s"][i, lo:lo + W], B["o"][i, lo:lo + W], B["h"][i, lo:lo + W], hint=B["c"][i, lo:lo + W] if a.cmd else None, clock=B["k"][i, lo:lo + W] if B["k"] is not None else None)
                    out.append([x[:, W // 2 if lo else 0:] for x in (dist.loc, v, guess)])
                loc, v, guess = (torch.cat(x, 1) for x in zip(*out))
            w, fo = live[i], B["f"][i].float()
            copy_loss = ((loc.float() - B["a"][i]).square().mean(-1) * fo * w).sum() / (fo * w).sum().clamp(min=1.0)   # where it was made to punch, it learns to give that push itself
            ratio = (torch.distributions.Normal(loc.float(), net.log_std.exp()).log_prob(B["a"][i]).sum(-1) - B["lp"][i]).exp()
            pg = -(torch.min(ratio * adv[i], ratio.clamp(1 - CLIP, 1 + CLIP) * adv[i]) * w * (1 - fo)).sum() / (w * (1 - fo)).sum()
            moved = float(((ratio - 1 - ratio.log()) * w).sum() / w.sum())   # how far the fighter has moved from the one that fought these bouts
            vl = ((v.float() - ret[i]).pow(2) * w).sum() / w.sum()
            gl = ((guess.float()[:, :-AHEAD] - ahead[i]).pow(2).mean(-1) * w[:, AHEAD:]).sum() / w[:, AHEAD:].sum()
            opt.zero_grad()
            ((0.0 if it < a.warm else 1.0) * pg + 0.5 * vl + 0.5 * gl + copy_loss).backward()
            nn.utils.clip_grad_norm_(net.intent.parameters(), 1.0)
            opt.step()
            net.intent.log_std.data.clamp_(max=math.log(0.12))      # the jitter never grows past where it started
    if a.taken_max:                                                # being hit costs more as long as the fighter still comes forward and lands; it eases when it stops
        busy = float((sharp_n > 0).float().mean())
        hit_cost = min(a.taken_max, hit_cost * 1.04) if busy > 0.6 else max(a.taken, hit_cost * 0.9)
    if a.balance:
        left_w = 0.8 * left_w + 0.2 * float((hand_pay[1] / hand_pay[0].clamp(min=1e-6)).clamp(1.0, 8.0))
    print(json.dumps({"it": it, "min": round((time.time() - t0) / 60, 1), "reward": round(B["r"].sum(1).mean().item(), 3),
                      "landed_Ns": round(delivered.mean().item(), 2), "sharp_hits": round(sharp_n.mean().item(), 3),
                      "bouts_with_a_sharp_hit": round((sharp_n > 0).float().mean().item(), 3), "knockdowns": round(down.float().mean().item(), 4),
                      "red_fell": round((~alive).float().mean().item(), 4), "taken_Ns": round(taken.mean().item(), 2), "end_distance_m": round(d.mean().item(), 2),
                      "intent_step": round(B["a"].abs().mean().item(), 3)}
                     | ({"left_hand_share": round((lefts.sum() / delivered.sum().clamp(min=1e-6)).item(), 3), "left_bonus": round(left_w, 2), "threats": round(float(threats_n.mean()), 2), "slips": round(float(slips_n.mean()), 3), "hit_cost": round(hit_cost, 3), "moved": round(moved, 4), "told_target_share": round(float(aimed[0] / aimed[1].clamp(min=1e-6)), 3), "told_hand_share": round((obeyed.sum() / own.sum().clamp(min=1e-6)).item(), 3),
                         "copy_error": round(copy_loss.item(), 4)} if a.cmd else {"left_hand_share": round((lefts.sum() / delivered.sum().clamp(min=1e-6)).item(), 3)}) | steady.report()), flush=True)
    tk = lap("learning from the bouts", tk)
    if a.profile:
        tot = sum(clock.values())
        print("PROFILE", json.dumps({k: f"{100 * v / tot:.0f}%" for k, v in clock.items() if k}), f"{tot / (it + 1):.0f} s per iteration", flush=True)
    if a.selfplay:
        for k, j in enumerate(met):
            pool[j]["beaten"] = 0.8 * pool[j]["beaten"] + 0.2 * float((delivered > taken)[who == k].float().mean())
    if it % 25 == 24 or it == a.iters - 1:
        pool.append({"net": copy.deepcopy(net.state_dict()), "beaten": 0.5, "fixed": False})
        loose = [j for j, p in enumerate(pool[:-1]) if not p["fixed"]]
        if len(loose) > 12:
            pool.pop(random.choice(loose))
        torch.save({"net": net.state_dict(), "ds": hk["ds"], "do": DO, "see": bool(XO), "ticks": W, "memory": not a.no_memory, "it": it, "pilot": True,
                    "use": net.use.tolist(), "k": net.k, "push": a.push, "cmd": CW * a.cmd, "opt": opt.state_dict(), "hit_cost": hit_cost, "left_w": left_w}, os.path.join(a.out, f"pilot_{it + 1:04d}.pt"))
