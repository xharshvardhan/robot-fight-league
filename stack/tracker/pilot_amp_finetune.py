"""50 Hz Pilot Fine-Tune with Curated DuoBox AMP Style Critic (pilot_amp_finetune.py).

Clean extension of tracker/pilot_train.py (leaving pilot_train.py untouched):
  - Supports --ckpt_foe (opponents strictly on frozen h2_v1 while learner trains on h2_v2d_ar18).
  - Resumes cleanly from existing 50 Hz Pilot checkpoints (e.g. logs/windup/pilot_0060.pt) under VIEW=140 SEE=1 ROCK=0.
  - Adds strictly opt-in --amp_ckpt + --amp_w (verified logs/box_amp_v3.pt on the training machine) and opt-in --head_aim_w (0.0 in Run 1).
  - Logs landed_Ns, amp_D, flam19_pct, flam15_pct from iter 1, with pre-registered freeze-abort rule.
"""
import argparse
import copy
import json
import math
import os
import random
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from box_amp import extract_frame_feat_sim_clean, load_box_amp
from brain import AHEAD, GROUPS, XO, Brain, Driver, Pilot, Steady, grow, hint_of, mates
from ring import CLOSE_LO, FALL_Z, SIZE, STRIKE_V, STRIKER, Ring, _heading, _yaw


def flamingo_masks(ring, side):
    p, R, v = ring.world(side)[:3]
    lp = ring.limbs_now(side)[0]
    ank_z = lp[:, 2:, 2]
    slow = v[:, :2].norm(dim=-1) < 0.15
    lean = torch.rad2deg(torch.acos(R[:, 2, 2].clamp(-1, 1)))
    bad = slow | (lean > 18.0)
    f19 = (ank_z.amax(-1) > 0.19 * SIZE) & (ank_z.amin(-1) < 0.11 * SIZE) & bad
    f15 = (ank_z.amax(-1) > 0.15 * SIZE) & (ank_z.amin(-1) < 0.11 * SIZE) & bad
    return f19, f15


ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--ckpt_foe", default="logs/h2_v1/ckpt_008000.pt")
ap.add_argument("--motion_dir", required=True)
ap.add_argument("--lang", required=True)
ap.add_argument("--habit", required=True)
ap.add_argument("--resume", required=True)
ap.add_argument("--amp_ckpt", default="")
ap.add_argument("--amp_w", type=float, default=0.0)
ap.add_argument("--head_aim_w", type=float, default=0.0, help="fast-closing (>1.5 m/s) fist-to-real-head reward (0.0 in Run 1!)")
ap.add_argument("--envs", type=int, default=512)
ap.add_argument("--iters", type=int, default=45)
ap.add_argument("--ticks", type=int, default=225)
ap.add_argument("--window", type=int, default=150)
ap.add_argument("--face", type=float, default=0.0)
ap.add_argument("--wild", type=float, default=0.25)
ap.add_argument("--head", type=float, default=2.0)
ap.add_argument("--low", type=float, default=0.5)
ap.add_argument("--vary", type=float, default=0.4)
ap.add_argument("--cmd", action="store_true")
ap.add_argument("--step", type=float, default=0.0)
ap.add_argument("--point", type=float, default=0.3)
ap.add_argument("--side", type=float, default=40.0)
ap.add_argument("--selfplay", action="store_true")
ap.add_argument("--delay", type=int, default=5)
ap.add_argument("--taken", type=float, default=0.6)
ap.add_argument("--push", action="store_true")
ap.add_argument("--stay", type=float, default=0.5)
ap.add_argument("--prior", action="store_true")
ap.add_argument("--circle", type=float, default=0.05)
ap.add_argument("--slip", type=float, default=1.0)
ap.add_argument("--win", type=float, default=2.0)
ap.add_argument("--lr", type=float, default=6e-5)
ap.add_argument("--gamma", type=float, default=0.995)
ap.add_argument("--warm", type=int, default=3)
ap.add_argument("--reach", type=float, default=0.0)
ap.add_argument("--guard", type=float, default=0.015)
ap.add_argument("--windup", type=float, default=0.03)
ap.add_argument("--clinch", type=float, default=0.05)
ap.add_argument("--kl", type=float, default=0.015)
ap.add_argument("--foes", type=int, default=3)
ap.add_argument("--anchors", default="logs/view2/pilot_0150.pt,logs/view4/pilot_0100.pt,logs/view6/pilot_0150.pt")
ap.add_argument("--balance", action="store_true")
ap.add_argument("--left", type=float, default=1.0)
ap.add_argument("--steady", type=float, default=0.05)
ap.add_argument("--kd", type=float, default=5.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--abort_freeze", action="store_true", help="abort early if landed_Ns < 5 at it 15 or < 8 at it 25")
ap.add_argument("--out", required=True)
a = ap.parse_args()

os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
torch.manual_seed(a.seed)
random.seed(a.seed)
dev = "cuda:0"
LAM, CLIP, EPOCHS, BATCHES = 0.95, 0.2, 4, 4
N, T, W = a.envs, a.ticks, a.window

ring = Ring(N, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt_foe)
lang, lk = move_lang.load(a.lang, dev)
m = ring.motion
parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
zone_w = torch.tensor([a.head if re.search("head|d435|mid360", x) else 1.0 if re.search("torso|logo", x) else a.low if re.search("waist|pelvis", x) else 0.0 for x in parts], device=dev)
combo_of = torch.tensor([[3 * ("left" in h) + (0 if re.search("head|d435|mid360", x) else 1 if re.search("torso|logo", x) else 2) for x in parts] for h in parts], device=dev)
striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
bn = [x.split("/")[-1] for x in ring.scene["red"].body_names]
head_idx = bn.index(next(b for b in bn if b in ("head_yaw_link", "head_link")))
torso_idx = bn.index("torso_link")
ends = [bn.index(b) for b in bn if re.search("wrist_yaw_link|ankle_roll_link", b)]
end_hand = torch.tensor([[float("wrist" in bn[i] and "left" in bn[i]) for i in ends], [float("wrist" in bn[i] and "right" in bn[i]) for i in ends]], device=dev)
tgts = [head_idx, torso_idx]
tgt_w = torch.tensor([a.head, 1.0], device=dev)
left_part = torch.tensor(["left" in x for x in parts], device=dev)
ids = torch.arange(N, device=dev)
reset_ring = ring.reset

disc = None
if a.amp_ckpt and a.amp_w > 0.0:
    disc, _ = load_box_amp(a.amp_ckpt, dev)
    print(f"Loaded AMP critic {a.amp_ckpt} with amp_w={a.amp_w}", flush=True)

rck = torch.load(a.resume, map_location=dev)
hk = torch.load(a.habit, map_location=dev)
DO = rck["do"] + (XO if not rck.get("see") else 0)
CW = rck.get("cmd", 0) or (2 if a.cmd else 0)

habit = Brain(hk["ds"], DO, ticks=hk["ticks"], dh=4 * GROUPS)
habit.load_state_dict(grow(dict(hk["net"]), DO), strict=False)
intent = Brain(hk["ds"], DO, dz=32 if a.push else 3 * GROUPS, ticks=W, memory=rck.get("memory", True), dh=CW)
net = Pilot(habit, intent, rck.get("use", [1, 1, 0, 0, 1]), rck.get("k", hk["k"]), rck.get("push", a.push)).to(dev)


def widen(old):
    sd = dict(old)
    w = sd.get("intent.eh.weight")
    if CW and w is not None and w.shape[1] < CW:
        sd["intent.eh.weight"] = F.pad(w, (0, CW - w.shape[1]))
    return grow(sd, DO)


net.load_state_dict(widen(rck["net"]), strict=False)
stay_w = 1.0
if a.prior:
    stay_w = (-2 * habit.log_std).exp().to(dev)
    stay_w = stay_w / stay_w.mean()
left_w = rck.get("left_w", a.left) if a.balance else a.left
opt = torch.optim.Adam(net.intent.parameters(), lr=a.lr)
# Dedicated value-only optimizer for warm-up so value-head adaptation NEVER scrambles the shared policy trunk!
val_params = list(net.intent.value.parameters()) + list(net.intent.clockv.parameters())
opt_v = torch.optim.Adam(val_params, lr=3e-4)
print(f"Resumed {a.resume}: ds={hk['ds']}, do={DO}, cmd={CW}, push={net.push}, amp_w={a.amp_w}, head_aim_w={a.head_aim_w}, left_w={left_w:.2f}", flush=True)

foes = [copy.deepcopy(net).eval() for _ in range(a.foes)]
pool = [{"net": copy.deepcopy(net.state_dict()), "beaten": 0.5, "fixed": False}]
for fpath in filter(None, a.anchors.split(",")):
    if os.path.exists(fpath):
        fck = torch.load(fpath, map_location=dev)
        foes[0].load_state_dict(widen(fck["net"]), strict=False)
        pool.append({"net": copy.deepcopy(foes[0].state_dict()), "beaten": 0.5, "fixed": True})
print(f"Opponent pool size: {len(pool)} (fixed anchors={sum(p['fixed'] for p in pool)}, all on frozen h2_v1)", flush=True)


def orders(n):
    if not CW:
        return torch.zeros(n, 0, device=dev)
    k = torch.randint(5, (n,), device=dev)
    hand = torch.stack(((k == 1) | (k == 2), k >= 3), -1).float()
    if CW <= 2:
        return hand
    return F.pad(hand, (0, CW - 2))


class Squad:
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
    ring.reset = reset_ring
    ring.reset(ids)
    ring.reset = lambda i: None
    g = {s: ring.starts[torch.randint(len(ring.starts), (N,), device=dev)] for s in ("red", "blue")}
    r = SIZE * (0.8 + 0.9 * torch.rand(N, device=dev))
    th = math.radians(a.side) * (2 * torch.rand(N, device=dev) - 1)
    wild = torch.rand(N, device=dev) < a.wild
    r = torch.where(wild, SIZE * (0.6 + 0.4 * torch.rand(N, device=dev)), r)
    turn = lambda: torch.where(wild, math.radians(130), math.radians(30)) * (2 * torch.rand(N, device=dev) - 1)
    xy, hr, hb = torch.stack((r * torch.cos(th), r * torch.sin(th)), -1), turn() * wild, th + math.pi + turn()
    place("red", g["red"], torch.zeros(N, 2, device=dev), hr)
    place("blue", g["blue"], xy, hb)
    ring.sim.forward()
    ring.fresh[:] = True
    ring.seen.clear()
    ring.in_view.clear()
    return g


def driver(model, side, g, **kw):
    return Driver(model, ring, side, lang, lang.write(move_lang.commands(m, g[side], lk["G"])), hint_of(m, ring.graph["track"], g[side], model.k), delay=a.delay, **kw)


t0 = time.time()
for it in range(a.iters):
    with torch.no_grad():
        net.eval()
        g = start()
        cmd = {"red": orders(N), "blue": orders(N)}
        hand_pay = torch.zeros(2, device=dev)
        lefts = torch.zeros(N, device=dev)
        red = driver(net, "red", g, sample=True, learn=False)  # keep frozen windup norm stats intact (don't shift norm on resume!)
        blue = None
        if a.selfplay:
            w_p = torch.tensor([(1 - p["beaten"]) ** 2 + 0.05 for p in pool])
            loose = [j for j, p in enumerate(pool) if not p["fixed"]]
            fixed = [j for j, p in enumerate(pool) if p["fixed"]]
            if a.foes > 1:
                n_fix = a.foes // 2 if fixed else 0
                met = [loose[-1]] + [random.choice(fixed) for _ in range(n_fix)] + [loose[j] for j in torch.multinomial(w_p[loose], a.foes - 1 - n_fix, replacement=True).tolist()]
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
        delivered, taken = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
        threat, cool = torch.zeros(N, 2, dtype=torch.long, device=dev), torch.zeros(N, 2, dtype=torch.long, device=dev)
        near, hp0, d0 = torch.zeros(N, 2, device=dev), torch.zeros(N, 2, 3, device=dev), torch.zeros(N, 2, device=dev)
        hurt, def_at = torch.zeros(N, 2, dtype=torch.bool, device=dev), torch.full((N,), -999, device=dev)
        held = torch.zeros(N, dtype=torch.long, device=dev)
        slips_n = torch.zeros(N, device=dev)
        last, punch_at, pay = torch.full((N,), -1, device=dev), torch.full((N,), -999, device=dev), torch.ones(N, device=dev)
        steady, d_prev = Steady(ring), None
        amp_buf = []
        amp_sum, amp_cnt = 0.0, 0
        f19_sum = f15_sum = 0.0

        for t in range(T):
            if CW and t and t % 100 == 0:
                cmd = {"red": orders(N), "blue": orders(N)}
            red.cmd = cmd["red"] if CW else None
            red.clock = torch.stack((torch.full((N,), t / T, device=dev), (delivered - taken) / 50.0), -1)
            act, logp, v = red.step()
            if blue:
                blue.cmd = cmd["blue"] if CW else None
                blue.step()
            ring.contacts = []
            ring.tick()
            row = steady.see(("red",))
            m19, m15 = flamingo_masks(ring, "red")
            f19_sum += float(m19.float().mean())
            f15_sum += float(m15.float().mean())

            r = torch.zeros(N, device=dev)
            hit_now = torch.zeros(N, dtype=torch.bool, device=dev)
            landed_now = torch.zeros(N, dtype=torch.bool, device=dev)
            if ring.contacts:
                call = torch.cat(ring.contacts)
                call = call[striker[call[:, 6].long()]]
                val = zone_w[call[:, 3].long()] * ((call[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * call[:, 0]
                e, on_blue = call[:, 4].long(), call[:, 5] == 1
                true = val.clone()
                if a.clinch and d_prev is not None:
                    val = torch.where(on_blue & (d_prev[e] < 0.5 * SIZE), 0.0, val)
                obey = torch.ones(len(e), device=dev)
                if CW:
                    lf = left_part[call[:, 6].long()]
                    c = cmd["red"][e][:, :2]
                    match = torch.where(lf, c[:, 0], c[:, 1]) > 0
                    obey = torch.where(c.sum(-1) > 0, match.float(), 1.0)
                    val = torch.where(on_blue, val * obey, val)
                    told_hand = on_blue & (c.sum(-1) > 0)
                    hand_pay[0] += (val * lf)[told_hand].sum()
                    hand_pay[1] += (val * ~lf)[told_hand].sum()
                    val = torch.where(told_hand & lf & (c[:, 0] > 0), val * left_w, val)
                    lefts.index_add_(0, e[on_blue], (true * lf)[on_blue])
                if a.vary or a.point:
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
                if not CW:
                    lefts.index_add_(0, e[on_blue], (true * left_part[call[:, 6].long()])[on_blue])
                hit_at[e[on_blue & (true > 5)]] = t
                landed_now[e[on_blue & (true > 5)]] = True
                hit_now[e[~on_blue & (true > 0)]] = True
                taken.index_add_(0, e[~on_blue], true[~on_blue])
                if a.selfplay:
                    r.index_add_(0, e[~on_blue], -a.taken * true[~on_blue] / 10.0)

            rd, bd = ring.scene["red"].data, ring.scene["blue"].data
            me, op = ring.world("red"), ring.world("blue")
            d = (op[0][:, :2] - me[0][:, :2]).norm(dim=-1)
            if d_prev is not None:
                r = r + 2.0 * (d_prev.clamp(min=0.7 * SIZE) - d.clamp(min=0.7 * SIZE))
            d_prev = d

            # Opt-in fast-closing head-aim reward (0.0 in Run 1; for Run 2 strict 1-change!)
            if a.head_aim_w > 0:
                wp, wv = ring.limbs_now("red")
                opp_hd = bd.body_link_pos_w[:, head_idx]
                opp_hd_v = bd.body_link_lin_vel_w[:, head_idx]
                gap_h = opp_hd[:, None] - wp[:, :2]
                dd_h = gap_h.norm(dim=-1).clamp(min=1e-3)
                vc_h = ((wv[:, :2] - opp_hd_v[:, None]) * gap_h).sum(-1) / dd_h
                fast_aim = (vc_h - 1.5).clamp(0.0, 6.0) * torch.exp(-dd_h / (0.24 * SIZE))
                r = r + a.head_aim_w * fast_aim.amax(-1) * (d < 1.2 * SIZE)

            if a.guard:
                wp, wv = ring.limbs_now("red")
                wp, wv = wp[:, :2], wv[:, :2]
                aim_at = bd.body_link_pos_w[:, tgts[1]][:, None] - wp
                going = ((wv - bd.body_link_lin_vel_w[:, tgts[1]][:, None]) * aim_at).sum(-1) / aim_at.norm(dim=-1).clamp(min=1e-3)
                home = (rd.body_link_pos_w[:, tgts[0]][:, None] - wp).norm(dim=-1) < 0.30 * SIZE
                out_h = (rd.body_link_pos_w[:, tgts[1]][:, None] - wp).norm(dim=-1) > 0.50 * SIZE
                idle = going < 1.0
                r = r + a.guard * ((idle & home).float().sum(-1) - (idle & out_h).float().sum(-1)) * (d < 1.3 * SIZE)
            if a.windup:
                wp = ring.limbs_now("red")[0][:, :2]
                back = ((rd.body_link_pos_w[:, tgts[1]][:, None] - wp) * me[1][:, None, :, 0]).sum(-1)
                r = r - a.windup * (back > 0.10 * SIZE).float().sum(-1)
            if a.clinch:
                held = torch.where(d < 0.5 * SIZE, held + 1, 0)
                r = r - a.clinch * (held > 25)
            if a.circle:
                out_v = F.normalize(me[0][:, :2] - op[0][:, :2], dim=-1)
                side_v = (me[2][:, 0] * -out_v[:, 1] + me[2][:, 1] * out_v[:, 0]).abs().clamp(0, 1.2)
                r = r + a.circle * side_v * (1.0 - row["both_feet_planted"]) * (row["foot_slide_m_s"] < 0.35) * ((d > 0.55 * SIZE) & (d < 1.5 * SIZE))
            if a.slip:
                bp, bv = ring.limbs_now("blue")
                hp, hv = rd.body_link_pos_w[:, tgts[0]], rd.body_link_lin_vel_w[:, tgts[0]]
                gap = hp[:, None] - bp[:, :2]
                dist = gap.norm(dim=-1).clamp(min=1e-3)
                vc = ((bv[:, :2] - hv[:, None]) * gap).sum(-1) / dist
                arm = (vc > 1.8) & (dist < 0.45 * SIZE) & (d[:, None] < 1.15 * SIZE) & (threat == 0) & (cool == 0)
                threat, near = torch.where(arm, 12, threat), torch.where(arm, dist, torch.minimum(near, dist))
                hp0, d0, hurt = torch.where(arm[..., None], hp[:, None], hp0), torch.where(arm, d[:, None], d0), torch.where(arm, False, hurt | hit_now[:, None])
                shift = hp[:, None] - hp0
                out_u = F.normalize(me[0][:, :2] - op[0][:, :2], dim=-1)[:, None]
                sideways = (shift[..., :2] - (shift[..., :2] * out_u).sum(-1, keepdim=True) * out_u).norm(dim=-1)
                made = (threat > 0) & (vc <= 0) & (near < 0.30 * SIZE) & ~hurt & (d[:, None] < 1.25 * SIZE) & (d[:, None] - d0 < 0.20 * SIZE) & ((sideways > 0.12 * SIZE) | (shift[..., 2] < -0.08 * SIZE))
                r = r + a.slip * made.any(-1)
                slips_n += made.sum(-1)
                def_at = torch.where(made.any(-1), t, def_at)
                cool = torch.where(made | ((threat == 1) & ~made), 20, (cool - 1).clamp(min=0))
                threat = torch.where(made, 0, (threat - 1).clamp(min=0))
                counter = landed_now & (t - def_at <= 35)
                r = r + 2 * a.slip * counter
                def_at = torch.where(counter, -999, def_at)

            # AMP style critic reward (STRICTLY ONE NEW TERM in Run 1!)
            if disc is not None:
                amp_buf.append(extract_frame_feat_sim_clean(ring, "red", head_idx))
                if len(amp_buf) >= 5:
                    snip = torch.cat((amp_buf[-5], amp_buf[-3], amp_buf[-1]), dim=-1)
                    d_rew = disc.amp_reward(snip)
                    r = r + a.amp_w * d_rew
                    amp_sum += float(d_rew.mean())
                    amp_cnt += 1

            kd = (op[0][:, 2] < FALL_Z * SIZE) & ~down & (t - hit_at < 50)
            down |= op[0][:, 2] < FALL_Z * SIZE
            fell = (me[0][:, 2] < FALL_Z * SIZE) & alive
            r = r - a.steady * ((row["foot_slide_m_s"] - 0.25).clamp(min=0) + ((row["joint_jerk_rad_s2"] - 25.0).clamp(min=0) / 50.0 if "joint_jerk_rad_s2" in row else 0.0))
            r = r + a.kd * kd - 5.0 * fell - 0.03 * (d < 0.45 * SIZE) - 0.1 * (1.0 - me[1][:, 2, 2]) - a.stay * (act.square() * stay_w).mean(-1)
            if a.win:
                r = r + a.win * torch.tanh((delivered - taken) / 50.0) * (fell | (t == T - 1))
            A.append(act), LP.append(logp), V.append(v), Rw.append(r * alive), AL.append(alive.clone())
            alive &= ~fell
        ring.command.clear()

        B = {k: torch.stack(x, 1) for k, x in (("s", red.S), ("o", red.O), ("h", red.Z), ("a", A), ("lp", LP), ("v", V), ("r", Rw), ("alive", AL))}
        B["k"] = torch.stack(red.K, 1) if red.K else None
        if CW:
            B["c"] = torch.stack(red.C, 1)
        live = B["alive"].float()
        nxt = torch.cat((live[:, 1:], torch.zeros(N, 1, device=dev)), 1)
        adv, gae = torch.zeros_like(B["r"]), 0.0
        for t in range(T - 1, -1, -1):
            nv = B["v"][:, t + 1] if t + 1 < T else B["v"][:, t]
            delta = B["r"][:, t] + a.gamma * nxt[:, t] * nv - B["v"][:, t]
            gae = delta + a.gamma * LAM * nxt[:, t] * gae
            adv[:, t] = gae
        ret = adv + B["v"]
        adv = (adv - adv[live.bool()].mean()) / (adv[live.bool()].std() + 1e-6)
        ahead = net.no(B["o"])[:, AHEAD:]

    net.train()
    moved = 0.0
    for _ in range(EPOCHS):
        if a.kl and it >= a.warm and moved > a.kl:
            break
        for i in torch.randperm(N, device=dev).chunk(BATCHES):
            if a.kl and it >= a.warm and moved > a.kl:
                break
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out_l = []
                for lo in range(0, max(T - W // 2, 1), W // 2):
                    dist, v, guess = net.intent(B["s"][i, lo:lo + W], B["o"][i, lo:lo + W], B["h"][i, lo:lo + W], hint=B["c"][i, lo:lo + W] if CW else None, clock=B["k"][i, lo:lo + W] if B["k"] is not None else None)
                    out_l.append([x[:, W // 2 if lo else 0:] for x in (dist.loc, v, guess)])
                loc, v, guess = (torch.cat(x, 1) for x in zip(*out_l))
            w = live[i]
            vl = ((v.float() - ret[i]).pow(2) * w).sum() / w.sum().clamp(min=1.0)
            if it < a.warm:
                # Warm-up ONLY updates value + clockv heads -> EXACTLY 0.0000 policy KL drift!
                opt_v.zero_grad()
                vl.backward()
                nn.utils.clip_grad_norm_(val_params, 1.0)
                opt_v.step()
                moved = 0.0
            else:
                ratio = (torch.distributions.Normal(loc.float(), net.log_std.exp()).log_prob(B["a"][i]).sum(-1) - B["lp"][i]).exp()
                pg = -(torch.min(ratio * adv[i], ratio.clamp(1 - CLIP, 1 + CLIP) * adv[i]) * w).sum() / w.sum().clamp(min=1.0)
                moved = float(((ratio - 1 - ratio.log()) * w).sum().detach() / w.sum().clamp(min=1.0))
                gl = ((guess.float()[:, :-AHEAD] - ahead[i]).pow(2).mean(-1) * w[:, AHEAD:]).sum() / w[:, AHEAD:].sum().clamp(min=1.0)
                opt.zero_grad()
                (pg + 0.5 * vl + 0.1 * gl).backward()
                nn.utils.clip_grad_norm_(net.intent.parameters(), 1.0)
                opt.step()
                net.intent.log_std.data.clamp_(max=math.log(0.12))

    if a.balance and CW:
        left_w = 0.8 * left_w + 0.2 * float((hand_pay[1] / hand_pay[0].clamp(min=1e-6)).clamp(1.0, 8.0))
    if a.selfplay:
        for k, j in enumerate(met):
            pool[j]["beaten"] = 0.8 * pool[j]["beaten"] + 0.2 * float((delivered > taken)[who == k].float().mean())

    land_m = float(delivered.mean().item())
    if it == 0 or (it + 1) % 5 == 0 or it == a.iters - 1:
        st = steady.report()
        print(json.dumps({
            "it": it + 1, "min": round((time.time() - t0) / 60, 1),
            "rew": round(B["r"].sum(1).mean().item(), 2),
            "landed_Ns": round(land_m, 2),
            "taken_Ns": round(taken.mean().item(), 2),
            "net_Ns": round((delivered - taken).mean().item(), 2),
            "left_hand_share": round((lefts.sum() / delivered.sum().clamp(min=1e-6)).item(), 3),
            "fell": round((~alive).float().mean().item(), 4),
            "slips": round(slips_n.mean().item(), 3),
            "amp_D": round(amp_sum / max(1, amp_cnt), 4) if disc is not None else None,
            "flam19_pct": round(100.0 * f19_sum / T, 3),
            "flam15_pct": round(100.0 * f15_sum / T, 3),
            "moved": round(moved, 4),
        } | st), flush=True)

    # Pre-registered freeze-abort check
    if a.abort_freeze and (((it + 1) == 15 and land_m < 5.0) or ((it + 1) == 25 and land_m < 8.0)):
        print(f"ABORT_FROZEN at it={it+1}: landed_Ns={land_m:.2f}", flush=True)
        sys.exit(2)

    if (it + 1) % 15 == 0 or it == a.iters - 1:
        pool.append({"net": copy.deepcopy(net.state_dict()), "beaten": 0.5, "fixed": False})
        loose = [j for j, p in enumerate(pool[:-1]) if not p["fixed"]]
        if len(loose) > 10:
            pool.pop(random.choice(loose))
        torch.save({
            "net": net.state_dict(), "ds": hk["ds"], "do": DO, "see": bool(XO), "ticks": W,
            "memory": rck.get("memory", True), "it": it + 1, "pilot": True,
            "use": net.use.tolist(), "k": net.k, "push": net.push, "cmd": CW,
            "left_w": left_w, "amp_ckpt": a.amp_ckpt, "amp_w": a.amp_w, "head_aim_w": a.head_aim_w,
        }, a.out)

print(f"SAVED {a.out} in {(time.time() - t0)/60:.1f} min", flush=True)
