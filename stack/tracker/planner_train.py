"""Milestone 4: 10 Hz KL-Anchored PPO Self-Play for the Predictive Boxing Planner.

Starts from a supervised imitation Planner (planner_pre_v2.pt) over a frozen Named Move Book (skill_v4.pt).
Every 0.1 s (EXEC=5 ticks), the Planner chooses:
  - m ~ Categorical(logits_m) over V named moves
  - u_nudge ~ Normal(mu_u(x, m), sigma_u) in spreads (clamped to [-u_clip, u_clip])
Trained with 10 Hz PPO (gamma=0.99 -> final bell 40% visible at t=0 over 9 s bouts):
  - KL anchor to frozen imitation planner (prevents mode collapse and keeps boxing mechanics human)
  - Critic-only warm-up (--warm 15) before policy updates (Rulebook #7/#8)
  - Disjoint frozen opponent anchors (NEVER panel3 anchors view1/view3/circle) + self-play pool
  - Clean striker-on-zone impulse reward (head 1.5x, left bonus, taken cost, bout-margin bell bonus)
  - Facing, fighting-range, anti-tangle, lean, light-feet, and heavy fall (-10) shaping

  PYTHONPATH=src:tools_s ROBOT=h2 SEE=1 VIEW=140 MUJOCO_GL=egl python tools_s/planner_train.py \
      --ckpt logs/h2_v1/ckpt_008000.pt --motion_dir data/box_h2 --lang logs/move_v1.pt \
      --init logs/planner_pre_v2.pt --anchors logs/view2/pilot_0150.pt,logs/view5/pilot_0150.pt \
      --envs 256 --iters 150 --warm 15 --lr 5e-5 --kl_ref 0.05 --out logs/planner_sp_v1.pt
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
from brain import Driver, Pilot, Steady, feel, hint_of, load_brain
from ik_aim import StrikeIKHook, parse_ik_cfg
from label_moves import MOVE_ID, PUNCH_IDS
from planner_panel import MOVE_HOLD_NAMES, PlannerDriver, build_sharp_book
from planner_pretrain import Planner, load_planner
from ring import CLOSE_LO, SIZE, STRIKE_V, STRIKER, Ring, _heading, _wrap
from skill_vocab import DU, EXEC, load_skill_vocab


class _SliceRing:
    """Env-slice proxy of Ring so Driver / PlannerDriver can drive stratified opponent groups in one N-env batch."""

    def __init__(self, ring, sl: slice):
        self._r, self._sl = ring, sl
        self.mdp = ring.mdp
        self.seen, self.in_view, self.command = {}, {}, {}

    def world(self, side):
        return tuple(x[self._sl] for x in self._r.world(side))

    def _in_ref(self, side):
        return tuple(x[self._sl] for x in self._r._in_ref(side))

    def limbs_now(self, side):
        p, v = self._r.limbs_now(side)
        return p[self._sl], v[self._sl]

    def arms_now(self, side):
        return self._r.arms_now(side)[self._sl]

    @property
    def a_prev(self):
        return {s: self._r.a_prev[s][self._sl] for s in ("red", "blue")}

    @property
    def f(self):
        return {s: self._r.f[s][self._sl] for s in ("red", "blue")}

    @property
    def xi(self):
        return self._r.xi[self._sl]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--motion_dir", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--init", required=True, help="starting Planner checkpoint")
    ap.add_argument("--ref", default="", help="frozen imitation Planner checkpoint for KL anchor (defaults to --init)")
    ap.add_argument("--skill", default="", help="override skill_vocab checkpoint")
    ap.add_argument("--anchors", default="", help="comma-separated frozen 50Hz Pilot opponents DISJOINT from panel3")
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--seconds", type=float, default=9.0)
    ap.add_argument("--warm", type=int, default=15, help="critic-only warm-up rounds (Rulebook #7/#8)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--kl_ref", type=float, default=0.05, help="KL penalty to frozen imitation move distribution")
    ap.add_argument("--u_anchor", type=float, default=0.02, help="L2 anchor on mu_u toward imitation reference")
    ap.add_argument("--u_std", type=float, default=0.25, help="initial exploration std on continuous style nudge u")
    ap.add_argument("--u_floor", type=float, default=0.10)
    ap.add_argument("--u_clip", type=float, default=1.5)
    ap.add_argument("--taken", type=float, default=0.6)
    ap.add_argument("--head", type=float, default=1.5)
    ap.add_argument("--left_w", type=float, default=1.2)
    ap.add_argument("--win", type=float, default=2.5, help="final-bell bout margin reward")
    ap.add_argument("--reach", type=float, default=0.0, help="dense reward for fast fist (>1 m/s) closing on opponent head/chest at fighting range")
    ap.add_argument("--point", type=float, default=0.0, help="per clean fast contact on head/body (makes quick jabs worth throwing)")
    ap.add_argument("--ent", type=float, default=0.015, help="categorical move entropy bonus to prevent collapse to one move")
    ap.add_argument("--face", type=float, default=0.05, help="facing and approach shaping per 0.1 s tick")
    ap.add_argument("--lean", type=float, default=0.05, help="penalty per 10 deg torso tilt past 12 deg")
    ap.add_argument("--light_feet", type=float, default=0.08, help="narrow stance + light non-sliding feet bonus")
    ap.add_argument("--step_feet", type=float, default=0.0, help="moving/pivoting natural-height boxing step reward (ankle_z in 0.11..0.19*SIZE while translating/pivoting, penalizes stationary high-knee flamingo hops)")
    ap.add_argument("--clinch", type=float, default=0.08, help="penalty per 0.1 s tick spent tangled <0.48*SIZE")
    ap.add_argument("--foot_sep", type=float, default=0.0, help="anti-toe-lock penalty per 0.1 s tick when min foot-to-foot gap < 0.28 m (prevents lead-foot collision without pushing pelvis out of range)")
    ap.add_argument("--seed", type=int, default=-1, help="optional RNG seed for independent training-seed verification (-1 = unseeded default)")
    ap.add_argument("--strike_hold", type=int, default=1, help="10 Hz ticks to commit on strike moves (1=0.1s, 2=0.2s punch completion; non-strikes always 0.1s)")
    ap.add_argument("--jab_hold", type=int, default=0, help="optional 10 Hz hold ticks for left/lead strikes only (0 = same as --strike_hold; e.g. 3 lets jab reach its 0.30s peak)")
    ap.add_argument("--jab_skip", type=int, default=0, help="50 Hz ticks to skip at start of left/lead strike chunk playback (0=default; e.g. 5 skips dead wind-up so jab hits 55 cm peak inside strike_hold=2)")
    ap.add_argument("--move_hold", type=int, default=1, help="10 Hz ticks to commit on footwork/dodge moves (pivot/pull_back/slip/duck/circle; 1=0.1s default, 2-3=0.2-0.3s visible completion)")
    ap.add_argument("--strike_interrupt", action="store_true", help="allow strike decisions to interrupt an active move_hold dodge/footwork hold immediately (no counter-punch lockout)")
    ap.add_argument("--angle_w", type=float, default=0.0, help="lateral orbiting/angle-creation footwork reward (upright, facing, non-sliding tangential speed around opponent)")
    ap.add_argument("--ring_footwork", type=float, default=0.0, help="1.0s anti-wiggle sustained net lateral orbit (>12 deg/s) + in-and-out pocket distance-reset reward (upright, facing, non-sliding, in-range)")
    ap.add_argument("--orbit_w", type=float, default=0.0, help="pure 1.0s sustained net lateral orbit (>8 deg/s) strictly at arm's-length (0.58-1.05*SIZE, zero crowding bribe)")
    ap.add_argument("--jerk_w", type=float, default=0.0, help="per-0.1s penalty for joint_jerk_rad_s2 above --jerk_thr")
    ap.add_argument("--jerk_thr", type=float, default=22.0, help="jerk threshold (rad/s^2) above which --jerk_w applies")
    ap.add_argument("--guard_w", type=float, default=0.0, help="per-0.1s visible guard & active dodge reward (penalize low non-punching hands, reward dodging/blocking live attacks)")
    ap.add_argument("--evade_w", type=float, default=0.0, help="Field Sweep #2 engagement+clearance head evasion reward (0.7*clearance + 0.3*engagement on active slips/head-moves under live threat)")
    ap.add_argument("--evade_path", type=float, default=0.0, help="arXiv 2611.23825 predicted-strike-path evasion (0.7*clearance + 0.3*stay_engaged) gated strictly on real 0.20s lateral/downward/pullback head motion (>=9-18 cm, NO is_dodge loophole) + safe duck lean allowance (<=20 deg)")
    ap.add_argument("--foot_angle", type=float, default=0.0, help="Session 40 Ali-style footwork & anti-stall: remove pocket retreat fine (<=0.88*SIZE), penalize flat-footed toe-to-toe stall, reward 1.0s net lateral orbit (>=14 deg) & post-exchange step-out reset, lift ref footwork KL floor")
    ap.add_argument("--whiff_evade", type=float, default=0.0, help="Session 40 clean-whiff duck/slip-and-counter: reward real 0.20s head drop (>=11-21cm) or lateral slip (>=13-20cm) under threat with ZERO head/body AND ZERO forearm-block contact + 0.5s counter bonus, drop dodge guard/lean fines, lift crushed duck_weave bias")
    ap.add_argument("--close_range", action="store_true", help="close fighting-range geometry: range target 0.72-0.85*SIZE + exp(-dd/0.25*SIZE) proximity-gated reach (ends out-of-range air pawing)")
    ap.add_argument("--arm_range", action="store_true", help="arm's-length boxing band: range target 0.62-0.72*SIZE (0.84-0.97 m pelvis) with anti-toe-collision tangle <0.56*SIZE")
    ap.add_argument("--pocket", action="store_true", help="true physical punching pocket: range target 0.54-0.62*SIZE (0.73-0.84 m, inside H2 0.70 m head reach & above 0.65 m tangle) + strike-shaping cutoff 0.76*SIZE")
    ap.add_argument("--vary", type=float, default=0.0, help="combo variety pricing: repeating same hand+target pays (1-0.6*vary), switching hand or head/body pays (1+0.5*vary), plus left-hand reach balance")
    ap.add_argument("--hand_vary", action="store_true", help="require strict left/right HAND alternation for --vary bonus (blocks right-hand-only head/body farming)")
    ap.add_argument("--reset_u", action="store_true", help="zero-init head_u last layer and anchor u toward 0 for lossless cross-skill-book transfer")
    ap.add_argument("--u_punches_only", action="store_true", help="keep continuous u_nudge active ONLY on strike moves (zero on footwork/dodges/guard so u never crushes slips/ducks or spikes non-punch jerk)")
    ap.add_argument("--vocab_w", type=float, default=0.0, help="in-range upright bout-level move-diversity bonus vocab_w/(1+count[m]) for non-guard moves")
    ap.add_argument("--aim_w", type=float, default=0.0, help="pure-positive 3D fist-to-target head/body aiming precision bonus on active fast strikes + head-contact bonus")
    ap.add_argument("--aim_ray", action="store_true", help="decouple head aiming from pelvis crowding: replace 3D aim_w distance with 2D perpendicular (dy,dz) head-ray precision (sigma=0.09*SIZE) strictly at clean arm's-length (0.56-0.85*SIZE) and forward fist extension (>0.28 m)")
    ap.add_argument("--strike_thr", action="store_true", help="Field Sweep #2 thresholded strike reward: 0 proximity/graze bribe (disables aim_prox & reach); pays velocity-scaled impact+snap+head bonus ONLY when rel>=1.6 m/s AND s_hit>=2.0 N.s")
    ap.add_argument("--keep_aim_prox", action="store_true", help="keep 3D Gaussian head-precision shaping (aim_prox on fast strikes vc>0.8 m/s) active even when --strike_thr is enabled")
    ap.add_argument("--punch_bias", type=float, default=0.0, help="one-time init boost added to head_m.bias on strike tokens to ignite offence from passive imitation starts")
    ap.add_argument("--straight_bias", type=float, default=0.0, help="one-time init boost added to head_m.bias on starved crisp punches (jab_head/cross_head/rear_uppercut/lead_hook), applied to self-ref when --ref is omitted")
    ap.add_argument("--xfer_from", default="", help="optional source Planner checkpoint (e.g. 15-move fighter) to warm-start encoder, value head, and matching move rows by name")
    ap.add_argument("--league", action="store_true", help="MJTag anti-passive-collapse league: FIFO pool up to 32 past ckpts, (1-win)^2 sampling, permanent passive guard dummy")
    ap.add_argument("--strat_opp", action="store_true", help="stratified mixed-opponent rollouts: every iteration splits the N envs across all anchors (~35%), self (~50%), and clips (clips_share) simultaneously")
    ap.add_argument("--clips_share", type=float, default=0.15, help="share of rounds against reference clips")
    ap.add_argument("--ckpt_foe", default="", help="optional frozen tracker ckpt for blue/opponent (fair tracker RL)")
    ap.add_argument("--ik_aim", default="", help="optional analytical 50 Hz MuJoCo Jacobian-IK preset or k=v string below planner for red")
    ap.add_argument("--sharp_punch", default="", help="optional sharp un-blurred move_v1 punch retrieval mode (e.g. peak8_b3)")
    ap.add_argument("--real_clip", default="", help="Session 41 non-averaging RealClipBook mode (e.g. fw_b5, fwd_b5, all_b5)")
    ap.add_argument("--abort_freeze", action="store_true", help="pre-registered freeze abort: exit(2) if landed < 5.0 at it 15 or < 8.0 at it 25")
    ap.add_argument("--out", default="logs/planner_sp_v1.pt")
    a = ap.parse_args()

    dev, N = "cuda:0", a.envs
    if a.seed >= 0:
        random.seed(a.seed)
        torch.manual_seed(a.seed)
    K = int(a.seconds * 10)  # 90 decisions = 9.0 s
    ring = Ring(N, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt_foe)
    lang, lk = move_lang.load(a.lang, dev)
    net, ck = load_planner(a.init, dev)
    # Disable dropout during RL so log_probs match exactly between rollout and PPO update
    for mod in net.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = 0.0
    if a.ref:
        ref, _ = load_planner(a.ref, dev)
        for mod in ref.modules():
            if isinstance(mod, nn.Dropout):
                mod.p = 0.0
        ref.eval().requires_grad_(False)
    else:
        ref = copy.deepcopy(net).eval().requires_grad_(False)
    sk_path = a.skill or ck["skill"]
    sk, sck = load_skill_vocab(sk_path, dev)
    active_moves = sck["active_moves"]
    if a.real_clip:
        from real_clip_book import HybridRealSkill, RealClipBook, parse_rcb_spec
        sk = HybridRealSkill(sk, RealClipBook(ring, lk, active_moves, **parse_rcb_spec(a.real_clip)))
        print(json.dumps({"real_clip": a.real_clip, "counts": sk.rcb.counts}), flush=True)
    V = len(active_moves)
    W = ck["window"]
    guard_id = active_moves.index("bounce_guard") if "bounce_guard" in active_moves else 0
    is_strike = torch.tensor([MOVE_ID.get(nm, -1) in PUNCH_IDS for nm in active_moves], dtype=torch.bool, device=dev)
    is_left_strike = torch.tensor([nm.startswith(("jab", "lead")) for nm in active_moves], dtype=torch.bool, device=dev)
    is_body_strike = torch.tensor([nm.endswith("_body") for nm in active_moves], dtype=torch.bool, device=dev)
    is_dodge = torch.tensor([nm in ("slip_left", "slip_right", "duck_weave", "pull_back") for nm in active_moves], dtype=torch.bool, device=dev)
    is_move_hold = torch.tensor([nm in MOVE_HOLD_NAMES for nm in active_moves], dtype=torch.bool, device=dev)
    if a.xfer_from:
        src_net, src_ck = load_planner(a.xfer_from, dev)
        src_moves = src_ck["active_moves"]
        with torch.no_grad():
            # Copy shared encoder, norms, transformer blocks, value head, and opponent-state predictor
            sd_dst = net.state_dict()
            for k_s, v_s in src_net.state_dict().items():
                if k_s in sd_dst and sd_dst[k_s].shape == v_s.shape and not k_s.startswith(("em.", "head_m.", "head_u.", "head_opp.")):
                    sd_dst[k_s].copy_(v_s)
            net.load_state_dict(sd_dst)
            # Map matching move rows by exact name into em, head_m, and head_opp
            matched_b = []
            for di, nm in enumerate(active_moves):
                if nm in src_moves:
                    si = src_moves.index(nm)
                    net.em.weight[:, di].copy_(src_net.em.weight[:, si])
                    net.head_m.weight[di].copy_(src_net.head_m.weight[si])
                    net.head_m.bias[di].copy_(src_net.head_m.bias[si])
                    net.head_opp.weight[di].copy_(src_net.head_opp.weight[si])
                    net.head_opp.bias[di].copy_(src_net.head_opp.bias[si])
                    matched_b.append(src_net.head_m.bias[si].item())
            net.em.bias.copy_(src_net.em.bias)
            # Set unmatched new moves to modest neutral bias below mean so transferred punching/spacing stays intact at iter 0
            mean_b = sum(matched_b) / max(1, len(matched_b))
            for di, nm in enumerate(active_moves):
                if nm not in src_moves:
                    net.head_m.bias[di] = mean_b - 0.5
        print(json.dumps({"xfer_from": a.xfer_from, "matched_moves": len(matched_b), "total_V": V}), flush=True)
    if a.reset_u:
        nn.init.zeros_(net.head_u[-1].weight)
        nn.init.zeros_(net.head_u[-1].bias)
    if a.punch_bias != 0.0:
        with torch.no_grad():
            net.head_m.bias[is_strike] += a.punch_bias
    if a.straight_bias != 0.0:
        is_straight_starved = torch.tensor([nm in ("jab_head", "cross_head", "rear_uppercut", "lead_hook") for nm in active_moves], dtype=torch.bool, device=dev)
        with torch.no_grad():
            net.head_m.bias[is_straight_starved] += a.straight_bias
            if not a.ref:
                ref.head_m.bias[is_straight_starved] += a.straight_bias
    if a.foot_angle > 0:
        is_fw_move = torch.tensor([nm in ("circle_left", "circle_right", "step_back") for nm in active_moves], dtype=torch.bool, device=dev)
        with torch.no_grad():
            ref.head_m.bias[is_fw_move] += 2.2
    if a.whiff_evade > 0 and "duck_weave" in active_moves:
        duck_id = active_moves.index("duck_weave")
        with torch.no_grad():
            net.head_m.bias[duck_id] += 2.6
            ref.head_m.bias[duck_id] += 2.6
    if "log_std_u" in ck and not a.reset_u:
        log_std_u = nn.Parameter(ck["log_std_u"].to(dev).clamp(math.log(a.u_floor), math.log(a.u_std)))
    else:
        log_std_u = nn.Parameter(torch.full((DU,), math.log(a.u_std), device=dev))

    # Load frozen anchor opponents (disjoint from panel3!)
    anchors = []
    if a.anchors:
        for path in [x.strip() for x in a.anchors.split(",") if x.strip()]:
            if os.path.exists(path):
                fnet, _ = load_brain(path, dev)
                fnet.eval().requires_grad_(False)
                anchors.append((os.path.basename(os.path.dirname(path)), fnet))
    print(json.dumps({"init": a.init, "skill": sk_path, "window": W, "V": V, "anchors": [x[0] for x in anchors]}), flush=True)

    m = ring.motion
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone_w = torch.tensor([a.head if re.search("head|d435|mid360", x) else 1.0 if re.search("torso|logo|waist|pelvis", x) else 0.0 for x in parts], device=dev)
    head_part = torch.tensor([bool(re.search("head|d435|mid360", x)) for x in parts], device=dev)
    arm_part = torch.tensor([bool(re.search("shoulder|elbow|wrist|hand|arm", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    left_part = torch.tensor(["left" in x for x in parts], device=dev)
    bn_b = [x.split("/")[-1] for x in ring.scene["blue"].body_names]
    head_b_idx = bn_b.index(next(b for b in bn_b if b in ("head_yaw_link", "head_link")))
    torso_b_idx = bn_b.index("torso_link")
    bn_r = [x.split("/")[-1] for x in ring.scene["red"].body_names]
    head_r_idx = bn_r.index(next(b for b in bn_r if b in ("head_yaw_link", "head_link")))
    ids = torch.arange(N, device=dev)
    ring.reset = lambda i: None
    sharp_red = build_sharp_book(a.sharp_punch, ring, lk, active_moves) if a.sharp_punch else None
    ik_red = StrikeIKHook(ring, "red", active_moves, **parse_ik_cfg(a.ik_aim)) if a.ik_aim else None
    if ik_red is not None:
        ring.residual["red"] = ik_red

    # Past-self opponent pool for self-play (starts with imitation reference)
    self_pool = [copy.deepcopy(net).eval().requires_grad_(False)]
    league_win = {"dummy": 0.5, "clips": 0.5, "self_0": 0.5}
    for anm, _ in anchors:
        league_win[f"pilot_{anm}"] = 0.5
    opt = torch.optim.Adam(list(net.parameters()) + [log_std_u], lr=a.lr)
    t0 = time.time()

    for it in range(a.iters):
        # Choose opponent for this round
        opp_key = None
        if a.strat_opp:
            opp_kind = "strat"
            opp_name = "strat"
            opp_net = random.choice(self_pool)
        elif a.league:
            # MJTag-inspired anti-passive league: permanent passive guard dummy + clips + anchors + FIFO self_pool
            cands = [("dummy", "dummy", None, "dummy"), ("clips", "clips", None, "clips")]
            for anm, anet in anchors:
                cands.append(("pilot", anm, anet, f"pilot_{anm}"))
            for si, snet in enumerate(self_pool):
                sk_k = f"self_{si}"
                cands.append(("self", "self", snet, sk_k))
            wts = []
            for ok, _, _, lkey in cands:
                w_ema = league_win.get(lkey, 0.5)
                base_w = (1.0 - w_ema) ** 2 + 0.08
                if ok == "dummy":
                    base_w = max(base_w, 0.35)
                elif ok == "clips":
                    base_w = max(base_w, 0.20)
                elif ok == "self":
                    base_w = base_w / max(1.0, len(self_pool) * 0.35)
                wts.append(base_w)
            opp_kind, opp_name, opp_net, opp_key = random.choices(cands, weights=wts, k=1)[0]
        else:
            roll = random.random()
            if anchors and roll < 0.35:
                opp_name, opp_net = random.choice(anchors)
                opp_kind = "pilot"
            elif roll < 1.0 - a.clips_share:
                opp_kind = "self"
                opp_name = "self"
                opp_net = random.choice(self_pool)
            else:
                opp_kind = "clips"
                opp_name = "clips"
                opp_net = None

        with torch.no_grad():
            net.eval()
            g = {s: ring.starts[torch.randint(len(ring.starts), (N,), device=dev)] for s in ("red", "blue")}
            r_d = SIZE * (0.8 + 0.9 * torch.rand(N, device=dev))
            th = math.radians(40.0) * (2 * torch.rand(N, device=dev) - 1)
            wild = torch.rand(N, device=dev) < 0.25
            r_d = torch.where(wild, SIZE * (0.6 + 0.4 * torch.rand(N, device=dev)), r_d)
            turn = lambda: torch.where(wild, math.radians(130), math.radians(30)) * (2 * torch.rand(N, device=dev) - 1)  # noqa: E731
            hd_r = turn() * wild
            xy_b, hd_b = torch.stack((r_d * torch.cos(th), r_d * torch.sin(th)), -1), th + math.pi + turn()
            xy_r = torch.zeros(N, 2, device=dev)
            odd = (ids % 2 == 1)
            xy_r, xy_b = torch.where(odd[:, None], xy_b, xy_r), torch.where(odd[:, None], xy_r, xy_b)
            hd_r, hd_b = torch.where(odd, hd_b, hd_r), torch.where(odd, hd_r, hd_b)
            for s, xy, hd in (("red", xy_r, hd_r), ("blue", xy_b, hd_b)):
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
            if ik_red is not None:
                ik_red.reset_state()

            on_r = lang.write(move_lang.commands(m, g["red"], lk["G"]))
            m_prev = torch.full((N,), guard_id, dtype=torch.long, device=dev)
            blue = None
            on_b_dum = None
            strat_slices = None
            if opp_kind == "strat":
                n_cl = int(round(N * a.clips_share))
                n_anc_tot = int(round(N * 0.35)) if anchors else 0
                per_a = (n_anc_tot // len(anchors)) if anchors else 0
                n_anc_tot = per_a * len(anchors)
                n_self = N - n_anc_tot - n_cl
                strat_slices = []
                cur_i = 0
                for anm, anet in anchors:
                    sl_a = slice(cur_i, cur_i + per_a)
                    prx = _SliceRing(ring, sl_a)
                    z_ba = lang.write(move_lang.commands(m, g["blue"][sl_a], lk["G"]))
                    drv_a = Driver(anet, prx, "blue", lang, z_ba,
                                   hint_of(m, ring.graph["track"], g["blue"][sl_a], anet.k) if isinstance(anet, Pilot) else None,
                                   delay=5, sample=False)
                    strat_slices.append(("pilot", anm, sl_a, prx, drv_a))
                    cur_i += per_a
                if n_self > 0:
                    sl_s = slice(cur_i, cur_i + n_self)
                    prx_s = _SliceRing(ring, sl_s)
                    z_bs = lang.write(move_lang.commands(m, g["blue"][sl_s], lk["G"]))
                    drv_s = PlannerDriver(opp_net, ck, sk, sck, prx_s, "blue", lang, z_bs, delay=1, tau=0.85, u_clip=a.u_clip, sample=True, jab_skip=a.jab_skip, u_punches_only=a.u_punches_only)
                    strat_slices.append(("self", "self", sl_s, prx_s, drv_s))
                    cur_i += n_self
                if n_cl > 0:
                    sl_c = slice(cur_i, cur_i + n_cl)
                    strat_slices.append(("clips", "clips", sl_c, None, None))
            elif opp_kind == "self":
                z_b = lang.write(move_lang.commands(m, g["blue"], lk["G"]))
                blue = PlannerDriver(opp_net, ck, sk, sck, ring, "blue", lang, z_b, delay=1, tau=0.85, u_clip=a.u_clip, sample=True, jab_skip=a.jab_skip, u_punches_only=a.u_punches_only)
            elif opp_kind == "pilot":
                z_b = lang.write(move_lang.commands(m, g["blue"], lk["G"]))
                blue = Driver(opp_net, ring, "blue", lang, z_b,
                              hint_of(m, ring.graph["track"], g["blue"], opp_net.k) if isinstance(opp_net, Pilot) else None,
                              delay=5, sample=False)
            elif opp_kind == "dummy":
                on_b_dum = lang.write(move_lang.commands(m, g["blue"], lk["G"]))

            S_h, O_h, Z_h, MP_h = [], [], [], []
            o_prev = None
            ACT_M, ACT_U, LP, VAL, REW, ALIVE, DEC = [], [], [], [], [], [], []
            alive = torch.ones(N, dtype=torch.bool, device=dev)
            hold_left = torch.zeros(N, dtype=torch.long, device=dev)
            plan_off = torch.zeros(N, dtype=torch.long, device=dev)
            plan_r = None
            tot_r, tot_b = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
            move_cnt = torch.zeros(V, device=dev)
            steady = Steady(ring)
            drawn_foe = None
            std_u = log_std_u.exp()
            d_prev_r = None
            last_combo = torch.full((N,), -1, dtype=torch.long, device=dev)
            last_hit_t = torch.full((N,), -999, dtype=torch.long, device=dev)
            combo_pay = torch.ones(N, device=dev)
            bout_mc = torch.zeros(N, V, device=dev)
            rf_th_hist = []
            rf_d_hist = []
            orb_th_hist = []
            fa_th_hist = []
            fa_d_hist = []
            hr_ev_hist = []
            thr_prev = torch.zeros(N, dtype=torch.bool, device=dev)
            clr_prev = torch.full((N,), 9.9, device=dev)
            took_prev = torch.zeros(N, device=dev)
            arm_blk_prev = torch.zeros(N, device=dev)
            whiff_ctr = torch.zeros(N, dtype=torch.long, device=dev)

            for k in range(K):
                sf, of = feel(ring, "red")
                o_in = of if o_prev is None else o_prev
                o_prev = of
                S_h.append(sf)
                O_h.append(o_in)
                Z_h.append(on_r)
                MP_h.append(m_prev)
                sl = slice(max(0, len(S_h) - W), None)
                St, Ot, Zt, MPt = (torch.stack(h[sl], 1) for h in (S_h, O_h, Z_h, MP_h))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x_e = net.encode(St, Ot, Zt, MPt)
                    lm = net.head_m(x_e[:, -1])
                    val = net.head_v(x_e[:, -1]).squeeze(-1)
                lm, val = lm.float(), val.float()
                dm = torch.distributions.Categorical(logits=lm)
                m_samp = dm.sample()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mu_u = net.predict_u(x_e[:, -1], m_samp)
                mu_u = mu_u.float()
                du = torch.distributions.Normal(mu_u, std_u)
                u_act = du.sample()
                u_on = is_strike[m_samp].float() if a.u_punches_only else torch.ones(N, device=dev)
                lp_tot = dm.log_prob(m_samp) + du.log_prob(u_act).sum(-1) * u_on
                u_nudge = u_act.clamp(-a.u_clip, a.u_clip) * u_on[:, None]
                mp_s, lp_s = sk.p(on_r, m_samp)
                plan_new = sk.chunk(on_r, m_samp, mp_s + lp_s.exp() * u_nudge)
                if sharp_red is not None:
                    plan_new = sharp_red.replace_punches(on_r, m_samp, plan_new)

                in_mh_hold = (hold_left > 0) & is_move_hold[m_prev]
                decide = hold_left == 0
                if a.strike_interrupt:
                    decide = decide | (in_mh_hold & is_strike[m_samp])
                if ik_red is not None:
                    ik_red.notify_decision(m_samp, decide if plan_r is not None else torch.ones_like(decide))
                if plan_r is None:
                    plan_r = plan_new
                else:
                    plan_r = torch.where(decide[:, None, None], plan_new, plan_r)
                jab_start = torch.where(is_left_strike[m_samp] & is_strike[m_samp], torch.full_like(plan_off, a.jab_skip), torch.zeros_like(plan_off))
                plan_off = torch.where(decide, jab_start, plan_off + EXEC)
                m_cur = torch.where(decide, m_samp, m_prev)
                jab_h = a.jab_hold if a.jab_hold > 0 else a.strike_hold
                dur = torch.where(
                    is_left_strike[m_samp] & is_strike[m_samp],
                    torch.full_like(hold_left, jab_h),
                    torch.where(
                        is_strike[m_samp],
                        torch.full_like(hold_left, a.strike_hold),
                        torch.where(is_move_hold[m_samp], torch.full_like(hold_left, a.move_hold), torch.ones_like(hold_left)),
                    ),
                )
                hold_left = (torch.where(decide, dur, hold_left) - 1).clamp(min=0)
                move_cnt.index_add_(0, m_cur, (alive & decide).float())

                r_step = torch.zeros(N, device=dev)
                took_tick = torch.zeros(N, device=dev)
                arm_blk_tick = torch.zeros(N, device=dev)
                whiff_ctr = (whiff_ctr - 1).clamp(min=0)
                opp_threat = torch.zeros(N, dtype=torch.bool, device=dev)
                if a.evade_w > 0 or a.evade_path > 0 or a.whiff_evade > 0:
                    pw_ev0 = ring.world("red")[0]
                    hw_ev0 = ring.scene["red"].data.body_link_pos_w[:, head_r_idx]
                    hr_start = hw_ev0 - pw_ev0
                    if a.evade_path > 0 or a.whiff_evade > 0:
                        hr_ev_hist.append(torch.cat((hw_ev0[:, :2] - pw_ev0[:, :2], hw_ev0[:, 2:3]), -1))
                    min_clr = torch.full((N,), 9.9, device=dev)
                for sub in range(EXEC):
                    t_abs = k * EXEC + sub
                    idx_t = (plan_off + sub).clamp(max=plan_r.shape[1] - 1)
                    on_r = plan_r[ids, idx_t]
                    ring.command["red"] = lang.read(on_r)
                    if opp_kind == "strat":
                        gs_b, ts_b = [], []
                        for skind, _, sl_x, prx_x, drv_x in strat_slices:
                            if skind == "pilot":
                                if t_abs % 100 == 0:
                                    m_x = sl_x.stop - sl_x.start
                                    kk = torch.randint(5, (m_x,), device=dev)
                                    drv_x.cmd = torch.stack(((kk == 1) | (kk == 2), kk >= 3, kk < 0, kk < 0), -1).float()
                                drv_x.step()
                                g_x, t_x = prx_x.command["blue"]
                            elif skind == "self":
                                drv_x.step()
                                g_x, t_x = prx_x.command["blue"]
                            else:
                                z_cl = lang.write(move_lang.commands(m, ring.f["blue"][sl_x], lk["G"]))
                                g_x, t_x = lang.read(z_cl)
                            gs_b.append(g_x)
                            ts_b.append(t_x)
                        ring.command["blue"] = (torch.cat(gs_b, 0), torch.cat(ts_b, 0))
                    elif opp_kind == "self":
                        blue.step()
                    elif opp_kind == "pilot":
                        if t_abs % 100 == 0:
                            kk = torch.randint(5, (N,), device=dev)
                            drawn_foe = torch.stack(((kk == 1) | (kk == 2), kk >= 3, kk < 0, kk < 0), -1).float()
                        blue.cmd = drawn_foe
                        blue.step()
                    elif opp_kind == "dummy":
                        if sub == 0:
                            gd_m = torch.full((N,), guard_id, dtype=torch.long, device=dev)
                            mp_d, _ = sk.p(on_b_dum, gd_m)
                            dum_ch = sk.chunk(on_b_dum, gd_m, mp_d)
                        on_b_dum = dum_ch[:, sub]
                        ring.command["blue"] = lang.read(on_b_dum)
                    ring.contacts = []
                    ring.tick()
                    row_st = steady.see(("red",))
                    if a.jerk_w > 0 and "joint_jerk_rad_s2" in row_st:
                        r_step = r_step - (a.jerk_w / EXEC) * (row_st["joint_jerk_rad_s2"] - a.jerk_thr).clamp(min=0.0) / 10.0
                    if a.guard_w > 0 or a.evade_w > 0 or a.evade_path > 0 or a.whiff_evade > 0:
                        pw_g = ring.world("red")[0]
                        pb_g = ring.world("blue")[0]
                        bp_g, bv_g = ring.limbs_now("blue")
                        dist_g = (pb_g[:, :2] - pw_g[:, :2]).norm(dim=-1)
                        head_r_g = ring.scene["red"].data.body_link_pos_w[:, head_r_idx]
                        # Opponent hand closing fast toward our real head within striking range
                        to_me = head_r_g[:, None] - bp_g[:, :2]
                        u_me = to_me / to_me.norm(dim=-1, keepdim=True).clamp(min=1e-3)
                        v_in_h = (bv_g[:, :2] * u_me).sum(-1)
                        v_in, thr_hi = v_in_h.max(-1)
                        v_thr = 1.8 if (a.evade_path > 0 or a.whiff_evade > 0) else 2.0
                        thr_sub = (dist_g < 1.40 * SIZE) & (v_in > v_thr)
                        opp_threat |= thr_sub
                        if (a.evade_w > 0 or a.evade_path > 0 or a.whiff_evade > 0) and thr_sub.any():
                            fb_p = bp_g[ids, thr_hi]
                            fb_v = bv_g[ids, thr_hi]
                            v2 = (fb_v * fb_v).sum(-1).clamp(min=1e-3)
                            t_ca = (((head_r_g - fb_p) * fb_v).sum(-1) / v2).clamp(0.0, 0.30 if (a.evade_path > 0 or a.whiff_evade > 0) else 0.25)
                            clr_sub = (head_r_g - (fb_p + t_ca[:, None] * fb_v)).norm(dim=-1)
                            min_clr = torch.where(thr_sub, torch.minimum(min_clr, clr_sub), min_clr)
                    if a.reach > 0 and not a.strike_thr:
                        pw_s = ring.world("red")[0]
                        pb_s, Rb_s, vb_s = ring.world("blue")[:3]
                        wp_s, wv_s = ring.limbs_now("red")
                        dist_s = (pb_s[:, :2] - pw_s[:, :2]).norm(dim=-1)
                        max_r_s = 0.76 if a.pocket else (0.86 if a.arm_range else (1.35 if a.close_range else 1.65))
                        in_r = (dist_s > 0.45 * SIZE) & (dist_s < max_r_s * SIZE)
                        bp_s = ring.scene["blue"].data.body_link_pos_w
                        tgt_h = bp_s[:, head_b_idx]
                        tgt_c = bp_s[:, torso_b_idx] + 0.15 * Rb_s[:, :, 2]
                        hand_w = torch.tensor([a.left_w if a.vary > 0 else 1.0, 1.0], device=dev)[None, :]
                        # Fastest closing hand (>1.0 m/s, so holding arms out earns 0) toward opponent real head or chest
                        best_c = torch.zeros(N, device=dev)
                        for tgt in (tgt_h, tgt_c):
                            d_t = tgt[:, None] - wp_s[:, :2]
                            dd_t = d_t.norm(dim=-1).clamp(min=1e-3)
                            u_t = d_t / dd_t[..., None]
                            vc = ((wv_s[:, :2] - vb_s[:, None]) * u_t).sum(-1)
                            prox = torch.exp(-dd_t / (0.25 * SIZE)) if (a.close_range or a.pocket) else 1.0
                            score_h = ((vc - 1.0).clamp(min=0.0) / 2.5).clamp(max=1.5) * prox * hand_w
                            best_c = torch.maximum(best_c, score_h.amax(-1))
                        r_step = r_step + (a.reach / EXEC) * best_c * in_r.float()
                    if a.aim_w > 0 and (not a.strike_thr or a.keep_aim_prox):
                        pw_a = ring.world("red")[0]
                        pb_a, Rb_a, vb_a = ring.world("blue")[:3]
                        wp_a, wv_a = ring.limbs_now("red")
                        dist_a = (pb_a[:, :2] - pw_a[:, :2]).norm(dim=-1)
                        if a.aim_ray:
                            in_a = is_strike[m_cur] & (dist_a > 0.56 * SIZE) & (dist_a < 0.85 * SIZE)
                        else:
                            max_r_a = 0.76 if a.pocket else (0.86 if a.arm_range else 1.35)
                            in_a = is_strike[m_cur] & (dist_a > 0.42 * SIZE) & (dist_a < max_r_a * SIZE)
                        if in_a.any():
                            h_idx = torch.where(is_left_strike[m_cur], 0, 1)
                            fist_p = wp_a[ids, h_idx]
                            fist_v = wv_a[ids, h_idx]
                            bp_a = ring.scene["blue"].data.body_link_pos_w
                            tgt_head_a = bp_a[:, head_b_idx]
                            tgt_body_a = bp_a[:, torso_b_idx] + 0.15 * Rb_a[:, :, 2]
                            tgt_a = torch.where(is_body_strike[m_cur][:, None], tgt_body_a, tgt_head_a)
                            vec_a = tgt_a - fist_p
                            d_a = vec_a.norm(dim=-1).clamp(min=1e-3)
                            vc_a = ((fist_v - vb_a) * (vec_a / d_a[:, None])).sum(-1)
                            if a.aim_ray:
                                d_xy = tgt_a[:, :2] - pw_a[:, :2]
                                u_xy = d_xy / d_xy.norm(dim=-1, keepdim=True).clamp(min=1e-3)
                                fist_fwd = ((fist_p[:, :2] - pw_a[:, :2]) * u_xy).sum(-1)
                                ext_ok = ((fist_fwd - 0.28) / 0.14).clamp(0.0, 1.0)
                                dy_lat = vec_a[:, 0] * (-u_xy[:, 1]) + vec_a[:, 1] * u_xy[:, 0]
                                dz_h = vec_a[:, 2]
                                e_perp2 = dy_lat.square() + dz_h.square()
                                prec = torch.exp(-0.5 * e_perp2 / ((0.09 * SIZE) ** 2)) * ext_ok
                                fast_ok = ((vc_a - 1.0).clamp(min=0.0) / 2.0).clamp(max=1.5)
                            else:
                                # Pure-positive 3D Gaussian precision (sigma = 0.16*SIZE = 22 cm) around REAL head_yaw_link/torso
                                prec = torch.exp(-0.5 * (d_a / (0.16 * SIZE)).square())
                                fast_ok = ((vc_a - 0.8).clamp(min=0.0) / 2.0).clamp(max=1.5)
                            r_step = r_step + (a.aim_w / EXEC) * prec * fast_ok * in_a.float()
                    if ring.contacts:
                        c_raw = torch.cat(ring.contacts)
                        if a.whiff_evade > 0:
                            c_ab = c_raw[striker[c_raw[:, 6].long()] & (c_raw[:, 5] == 0) & arm_part[c_raw[:, 3].long()]]
                            if len(c_ab):
                                sc_ab = ((c_ab[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * c_ab[:, 0]
                                arm_blk_tick.index_add_(0, c_ab[:, 4].long(), sc_ab)
                        call = c_raw[striker[c_raw[:, 6].long()] & (zone_w[c_raw[:, 3].long()] > 0)]
                        if len(call):
                            scale = ((call[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * call[:, 0]
                            w_z = zone_w[call[:, 3].long()]
                            # White landed on Blue (hit_side == 1)
                            c_hit = call[call[:, 5] == 1]
                            if len(c_hit):
                                s_hit = scale[call[:, 5] == 1]
                                ei = c_hit[:, 4].long()
                                lf_h = left_part[c_hit[:, 6].long()]
                                if a.vary > 0:
                                    cid = lf_h.long() if a.hand_vary else (2 * lf_h.long() + head_part[c_hit[:, 3].long()].long())
                                    is_new = (s_hit > 0) & ((t_abs - last_hit_t[ei]) > 15)
                                    if is_new.any():
                                        ei_n, cid_n = ei[is_new], cid[is_new]
                                        same = (last_combo[ei_n] >= 0) & (cid_n == last_combo[ei_n])
                                        diff = (last_combo[ei_n] >= 0) & (cid_n != last_combo[ei_n])
                                        combo_pay[ei_n] = torch.where(same, 1.0 - 0.6 * a.vary, torch.where(diff, 1.0 + 0.5 * a.vary, 1.0))
                                        last_combo[ei_n] = cid_n
                                        last_hit_t[ei_n] = t_abs
                                    v_mult = combo_pay[ei]
                                else:
                                    v_mult = 1.0
                                w_hit = w_z[call[:, 5] == 1] * torch.where(lf_h, a.left_w, 1.0) * v_mult
                                if a.strike_thr:
                                    rel_h = c_hit[:, 1]
                                    ok_thr = (rel_h >= 1.6) & (s_hit >= 2.0)
                                    v_bonus = (rel_h / 2.5).clamp(max=1.6)
                                    r_step.index_add_(0, ei, ok_thr.float() * (0.5 * s_hit * v_bonus * w_hit + 1.5 * a.point * v_bonus * w_hit))
                                    if a.aim_w > 0:
                                        is_hd = head_part[c_hit[:, 3].long()].float()
                                        r_step.index_add_(0, ei, ok_thr.float() * 0.5 * a.aim_w * s_hit * v_bonus * is_hd)
                                else:
                                    r_step.index_add_(0, ei, 0.5 * s_hit * w_hit + a.point * (s_hit > 0).float() * w_hit)
                                    if a.aim_w > 0:
                                        is_hd = head_part[c_hit[:, 3].long()].float()
                                        r_step.index_add_(0, ei, 0.4 * a.aim_w * s_hit * is_hd)
                                if a.whiff_evade > 0:
                                    ctr_ok = (whiff_ctr[ei] > 0) & (s_hit > 0.5)
                                    if ctr_ok.any():
                                        r_step.index_add_(0, ei, ctr_ok.float() * 0.5 * a.whiff_evade * (s_hit / 4.0).clamp(max=1.5))
                                if ik_red is not None:
                                    ik_red.mark_hit(ei[s_hit > 0.5])
                                tot_r.index_add_(0, ei, s_hit)
                            # Blue landed on White (hit_side == 0)
                            c_tok = call[call[:, 5] == 0]
                            if len(c_tok):
                                s_tok = scale[call[:, 5] == 0]
                                w_tok = w_z[call[:, 5] == 0]
                                r_step.index_add_(0, c_tok[:, 4].long(), -0.5 * a.taken * s_tok * w_tok)
                                tot_b.index_add_(0, c_tok[:, 4].long(), s_tok)
                                took_tick.index_add_(0, c_tok[:, 4].long(), s_tok)

                # Posture, facing, approach (no free reward for sitting back in guard), light feet, guard, fall check
                pw, Rw, _, _, _, _ = ring.world("red")
                pb = ring.world("blue")[0]
                wp, wv = ring.limbs_now("red")
                dxy = pb[:, :2] - pw[:, :2]
                dist = dxy.norm(dim=-1)
                bear = _wrap(torch.atan2(dxy[:, 1], dxy[:, 0]) - _heading(Rw))
                cos_b = torch.cos(bear)
                tangle = dist < (0.56 if a.arm_range else 0.48) * SIZE
                # Penalize turning away (>40 deg) and standing out of punching range
                if a.pocket:
                    if d_prev_r is not None:
                        r_step = r_step + 1.5 * (d_prev_r.clamp(min=0.54 * SIZE) - dist.clamp(min=0.54 * SIZE))
                    d_prev_r = dist
                    r_step = r_step - a.face * ((cos_b < 0.75).float() + (dist - 0.62 * SIZE).clamp(min=0.0))
                elif a.arm_range:
                    r_lo_a = 0.88 * SIZE if a.foot_angle > 0 else 0.62 * SIZE
                    r_fc_a = 0.90 * SIZE if a.foot_angle > 0 else 0.72 * SIZE
                    if d_prev_r is not None:
                        r_step = r_step + 1.5 * (d_prev_r.clamp(min=r_lo_a) - dist.clamp(min=r_lo_a))
                    d_prev_r = dist
                    r_step = r_step - a.face * ((cos_b < 0.75).float() + (dist - r_fc_a).clamp(min=0.0))
                elif a.close_range:
                    r_lo_c = 0.88 * SIZE if a.foot_angle > 0 else 0.72 * SIZE
                    r_fc_c = 0.90 * SIZE if a.foot_angle > 0 else 0.85 * SIZE
                    if d_prev_r is not None:
                        r_step = r_step + 1.5 * (d_prev_r.clamp(min=r_lo_c) - dist.clamp(min=r_lo_c))
                    d_prev_r = dist
                    r_step = r_step - a.face * ((cos_b < 0.75).float() + (dist - r_fc_c).clamp(min=0.0))
                else:
                    r_step = r_step - a.face * ((cos_b < 0.75).float() + (dist - 1.10 * SIZE).clamp(min=0.0))
                r_step = r_step - a.clinch * tangle.float()
                if a.foot_sep > 0:
                    bp_feet = ring.limbs_now("blue")[0][:, 2:, :2]
                    fg_sep = torch.cdist(wp[:, 2:, :2], bp_feet).amin((1, 2))
                    r_step = r_step - a.foot_sep * (0.28 - fg_sep).clamp(min=0.0) / 0.28

                lean_deg = torch.rad2deg(torch.acos(Rw[:, 2, 2].clamp(-1, 1)))
                if a.evade_path > 0 or a.whiff_evade > 0:
                    lean_thr = torch.where(is_dodge[m_cur], torch.full_like(lean_deg, 20.0), torch.full_like(lean_deg, 12.0))
                    r_step = r_step - a.lean * (lean_deg - lean_thr).clamp(min=0.0) / 10.0
                else:
                    r_step = r_step - a.lean * (lean_deg - 12.0).clamp(min=0.0) / 10.0

                if a.vocab_w > 0:
                    in_box = decide & (m_cur != guard_id) & (dist < 1.35 * SIZE) & (dist > 0.45 * SIZE) & (lean_deg < 15.0) & (cos_b > 0.70)
                    if in_box.any():
                        ei_v = ids[in_box]
                        mv_v = m_cur[in_box]
                        cnt_v = bout_mc[ei_v, mv_v]
                        r_step.index_add_(0, ei_v, a.vocab_w / (1.0 + cnt_v))
                        bout_mc[ei_v, mv_v] = cnt_v + 1.0

                if a.guard_w > 0:
                    hz = wp[:, :2, 2] - pw[:, 2:3]  # [N, 2] hand heights above pelvis (chin ~0.48*SIZE, chest ~0.32*SIZE)
                    non_punch = (wv[:, :2].norm(dim=-1) < 1.8).float()
                    low_pen = ((0.36 * SIZE - hz).clamp(min=0.0) / (0.20 * SIZE) * non_punch).mean(-1)
                    if a.whiff_evade > 0:
                        low_pen = low_pen * (~is_dodge[m_cur]).float()
                    clean_def = (opp_threat & (took_tick == 0) & ((hz.amax(-1) >= 0.36 * SIZE) | is_dodge[m_cur])).float()
                    r_step = r_step - a.guard_w * low_pen + 0.5 * a.guard_w * clean_def

                if a.evade_w > 0:
                    hr_end = ring.scene["red"].data.body_link_pos_w[:, head_r_idx] - pw
                    head_disp = (hr_end - hr_start).norm(dim=-1)
                    eng = ((dist > 0.50 * SIZE) & (dist < 1.15 * SIZE) & (cos_b > 0.75) & (lean_deg < 16.0)).float()
                    clr_sc = ((min_clr - 0.14) / 0.20).clamp(0.0, 1.0)
                    active_ev = ((head_disp > 0.055) | is_dodge[m_cur]).float()
                    r_step = r_step + a.evade_w * (0.7 * clr_sc + 0.3 * eng) * eng * (opp_threat & (took_tick == 0)).float() * active_ev

                if a.evade_path > 0:
                    hw_end = ring.scene["red"].data.body_link_pos_w[:, head_r_idx]
                    hr_ev_end = torch.cat((hw_end[:, :2] - pw[:, :2], hw_end[:, 2:3]), -1)
                    hr_ev_ref = hr_ev_hist[-2] if len(hr_ev_hist) >= 2 else hr_ev_hist[-1]
                    d_ev_xy = hr_ev_end[:, :2] - hr_ev_ref[:, :2]
                    hd_ev = _heading(Rw)
                    fwd_ev = torch.stack((torch.cos(hd_ev), torch.sin(hd_ev)), -1)
                    lat_ev = torch.stack((-torch.sin(hd_ev), torch.cos(hd_ev)), -1)
                    d_lat = (d_ev_xy * lat_ev).sum(-1)
                    d_back = (-(d_ev_xy * fwd_ev).sum(-1)).clamp(min=0.0)
                    d_down = (hr_ev_ref[:, 2] - hr_ev_end[:, 2]).clamp(min=0.0)
                    ev_mag = torch.sqrt(d_lat.square() + d_back.square() + d_down.square() + 1e-8)
                    # Zero below 9 cm (blocks 7 cm fake slips and forward punch lunges); 1.0 at >=18 cm real slip/duck/pull
                    ev_amp = ((ev_mag - 0.09) / 0.09).clamp(0.0, 1.0)
                    thr_win = opp_threat | thr_prev
                    clr_eff = torch.where(opp_threat, min_clr, clr_prev)
                    clr_sc = ((clr_eff - 0.14) / 0.22).clamp(0.0, 1.0)
                    stay_sc = (1.0 - ((dist - 0.85 * SIZE).clamp(min=0.0) / (0.30 * SIZE))).clamp(0.0, 1.0)
                    eng_ep = ((dist > 0.48 * SIZE) & (dist < 1.15 * SIZE) & (cos_b > 0.72) & (lean_deg < 22.0) & (pw[:, 2] > 0.52 * SIZE)).float()
                    clean_ev = (thr_win & (took_tick == 0) & (took_prev == 0)).float()
                    r_step = r_step + a.evade_path * (0.7 * clr_sc + 0.3 * stay_sc) * eng_ep * clean_ev * ev_amp
                    thr_prev = opp_threat.clone()
                    clr_prev = min_clr.clone()
                    took_prev = took_tick.clone()

                if a.whiff_evade > 0:
                    hw_end = ring.scene["red"].data.body_link_pos_w[:, head_r_idx]
                    hr_ev_end = torch.cat((hw_end[:, :2] - pw[:, :2], hw_end[:, 2:3]), -1)
                    hr_ev_ref = hr_ev_hist[-2] if len(hr_ev_hist) >= 2 else hr_ev_hist[-1]
                    d_ev_xy = hr_ev_end[:, :2] - hr_ev_ref[:, :2]
                    hd_ev = _heading(Rw)
                    lat_ev = torch.stack((-torch.sin(hd_ev), torch.cos(hd_ev)), -1)
                    d_lat_abs = (d_ev_xy * lat_ev).sum(-1).abs()
                    d_down = (hr_ev_ref[:, 2] - hr_ev_end[:, 2]).clamp(min=0.0)
                    # Impossible for bounce_guard (-1.8cm down, 9cm lat, arm_blk>0) to farm; pays clean-whiff ducks & slips!
                    duck_sc = ((d_down - 0.11) / 0.10).clamp(0.0, 1.0)
                    slip_sc = ((d_lat_abs - 0.13) / 0.07).clamp(0.0, 1.0)
                    ev_amp = torch.maximum(1.25 * duck_sc, slip_sc)
                    thr_win = opp_threat | thr_prev
                    clr_eff = torch.where(opp_threat, min_clr, clr_prev)
                    clr_sc = ((clr_eff - 0.14) / 0.22).clamp(0.0, 1.0)
                    stay_sc = (1.0 - ((dist - 0.85 * SIZE).clamp(min=0.0) / (0.30 * SIZE))).clamp(0.0, 1.0)
                    eng_ep = ((dist > 0.48 * SIZE) & (dist < 1.15 * SIZE) & (cos_b > 0.72) & (lean_deg < 22.0) & (pw[:, 2] > 0.52 * SIZE)).float()
                    clean_whiff = (thr_win & (took_tick == 0) & (took_prev == 0) & (arm_blk_tick == 0) & (arm_blk_prev == 0)).float()
                    r_step = r_step + a.whiff_evade * (0.7 * clr_sc + 0.3 * stay_sc) * eng_ep * clean_whiff * ev_amp
                    good_whiff = (clean_whiff > 0.5) & (ev_amp > 0.25) & (eng_ep > 0.5)
                    whiff_ctr = torch.where(good_whiff, torch.full_like(whiff_ctr, 5), whiff_ctr)
                    thr_prev = opp_threat.clone()
                    clr_prev = min_clr.clone()
                    took_prev = took_tick.clone()
                    arm_blk_prev = arm_blk_tick.clone()

                if a.light_feet > 0 or a.angle_w > 0 or a.step_feet > 0 or a.ring_footwork > 0 or a.orbit_w > 0 or a.foot_angle > 0:
                    feet_p, feet_v = wp[:, 2:], wv[:, 2:]
                    sw = (feet_p[:, 0, :2] - feet_p[:, 1, :2]).norm(dim=-1)
                    planted = (feet_p[..., 2] < 0.11 * SIZE).all(-1).float()
                    flat = feet_p[..., 2] < 0.055 * SIZE
                    slide = (feet_v[..., :2].norm(dim=-1) * flat).sum(-1) / flat.sum(-1).clamp(min=1)
                    if a.light_feet > 0:
                        r_step = r_step - a.light_feet * (sw - 0.66).clamp(min=0.0) + 0.35 * a.light_feet * (1.0 - planted) * (slide < 0.30).float()
                    if a.step_feet > 0:
                        _, _, vw_r, ww_r = ring.world("red")[:4]
                        rv_xy = vw_r[:, :2].norm(dim=-1)
                        moving = ((rv_xy > 0.15) | (ww_r[:, 2].abs() > 0.35)).float()
                        max_az = feet_p[..., 2].amax(-1)
                        nat_step = ((1.0 - planted) * (max_az < 0.19 * SIZE).float() * (slide < 0.30).float() * (lean_deg < 15.0).float() * moving)
                        flamingo = ((max_az > 0.20 * SIZE) & (rv_xy < 0.12)).float()
                        r_step = r_step - 0.55 * (sw - 0.66).clamp(min=0.0) + a.step_feet * nat_step - 0.5 * a.step_feet * flamingo
                    if a.angle_w > 0:
                        tang = torch.stack((-dxy[:, 1], dxy[:, 0]), -1) / dist.clamp(min=1e-3)[:, None]
                        side_v = (ring.world("red")[2][:, :2] * tang).sum(-1).abs().clamp(max=1.2)
                        low_step = (~flat.all(-1) & (feet_p[..., 2].amax(-1) < 0.14 * SIZE)).float()
                        in_ang = ((dist > 0.50 * SIZE) & (dist < 1.35 * SIZE) & (cos_b > 0.70) & (lean_deg < 14.0) & (slide < 0.35)).float()
                        r_step = r_step + a.angle_w * side_v * low_step * in_ang
                    if a.ring_footwork > 0:
                        th_rf = torch.atan2(pw[:, 1] - pb[:, 1], pw[:, 0] - pb[:, 0])
                        rf_th_hist.append(th_rf)
                        rf_d_hist.append(dist)
                        if len(rf_th_hist) > 10:
                            d_orb = _wrap(th_rf - rf_th_hist[-11]).abs()
                            orb_sc = ((d_orb - 0.21) / 0.35).clamp(0.0, 1.2)
                            d_win = torch.stack(rf_d_hist[-11:], -1)
                            was_in = d_win.amin(-1) < 0.65 * SIZE
                            d_swing = (dist - rf_d_hist[-11]).abs()
                            inout_sc = (was_in.float() * ((d_swing - 0.18) / 0.25).clamp(0.0, 1.0))
                            in_rf = ((dist > 0.50 * SIZE) & (dist < 1.15 * SIZE) & (cos_b > 0.72) & (lean_deg < 14.0) & (slide < 0.35)).float()
                            r_step = r_step + a.ring_footwork * (orb_sc + 0.5 * inout_sc) * in_rf
                    if a.orbit_w > 0:
                        th_o = torch.atan2(pw[:, 1] - pb[:, 1], pw[:, 0] - pb[:, 0])
                        orb_th_hist.append(th_o)
                        if len(orb_th_hist) > 10:
                            d_orb = _wrap(th_o - orb_th_hist[-11]).abs()
                            orb_sc = ((d_orb - 0.14) / 0.30).clamp(0.0, 1.5)
                            in_orb = ((dist > 0.58 * SIZE) & (dist < 1.05 * SIZE) & (cos_b > 0.72) & (lean_deg < 14.0) & (slide < 0.35)).float()
                            r_step = r_step + a.orbit_w * orb_sc * in_orb
                    if a.foot_angle > 0:
                        tang_fa = torch.stack((-dxy[:, 1], dxy[:, 0]), -1) / dist.clamp(min=1e-3)[:, None]
                        side_v_fa = (ring.world("red")[2][:, :2] * tang_fa).sum(-1).abs()
                        # Break flat-footed toe-to-toe stalling once in range
                        stall_fa = ((dist < 0.72 * SIZE) & (planted > 0.5) & (side_v_fa < 0.25)).float()
                        r_step = r_step - 0.25 * a.foot_angle * stall_fa
                        th_fa = torch.atan2(pw[:, 1] - pb[:, 1], pw[:, 0] - pb[:, 0])
                        fa_th_hist.append(th_fa)
                        fa_d_hist.append(dist)
                        if len(fa_th_hist) > 10:
                            d_orb_fa = _wrap(th_fa - fa_th_hist[-11]).abs()
                            orb_sc_fa = ((d_orb_fa - 0.24) / 0.42).clamp(0.0, 1.2)
                            d_win_fa = torch.stack(fa_d_hist[-11:], -1)
                            d_min_fa = d_win_fa.amin(-1)
                            was_in_fa = (d_min_fa < 0.66 * SIZE).float()
                            out_sc_fa = was_in_fa * ((dist - d_min_fa - 0.16) / 0.24).clamp(0.0, 1.0)
                            in_fa = ((dist > 0.56 * SIZE) & (dist < 1.12 * SIZE) & (cos_b > 0.72) & (lean_deg < 14.0) & (slide < 0.35)).float()
                            r_step = r_step + a.foot_angle * (orb_sc_fa + 0.5 * out_sc_fa) * in_fa

                fell = alive & (pw[:, 2] < 0.4 * SIZE)
                r_step = torch.where(fell, r_step - 10.0, r_step)
                if k == K - 1 and a.win > 0:
                    r_step = r_step + a.win * ((tot_r - tot_b) / 20.0).clamp(-1.0, 1.0)
                r_step = r_step * alive.float()

                ACT_M.append(m_samp), ACT_U.append(u_act), LP.append(lp_tot), VAL.append(val * alive.float()), REW.append(r_step), ALIVE.append(alive.clone()), DEC.append(decide.clone())
                alive = alive & ~fell
                m_prev = m_cur
            ring.command.clear()

            # Stack rollout tensors [N, K, ...] (K=90 fits full sequence in window W=90!)
            S_seq = torch.stack(S_h, 1)
            O_seq = torch.stack(O_h, 1)
            Z_seq = torch.stack(Z_h, 1)
            MP_seq = torch.stack(MP_h, 1)
            AM_seq = torch.stack(ACT_M, 1)
            AU_seq = torch.stack(ACT_U, 1)
            LP_seq = torch.stack(LP, 1)
            V_seq = torch.stack(VAL, 1)
            R_seq = torch.stack(REW, 1)
            M_seq = torch.stack(ALIVE, 1)
            D_seq = torch.stack(DEC, 1)

            # GAE returns at 10 Hz (gamma=0.99, lam=0.95)
            adv = torch.zeros_like(R_seq)
            last = torch.zeros(N, device=dev)
            for k in reversed(range(K)):
                nv = V_seq[:, k + 1] if k + 1 < K else torch.zeros(N, device=dev)
                last = R_seq[:, k] + a.gamma * nv - V_seq[:, k] + a.gamma * 0.95 * last
                adv[:, k] = last
            ret = adv + V_seq
            m_f = (M_seq & D_seq).float()
            adv = (adv - (adv * m_f).sum() / m_f.sum().clamp(min=1)) / (((adv.square() * m_f).sum() / m_f.sum().clamp(min=1)).sqrt() + 1e-6)

            # Reference imitation logits & mu_u for KL anchor
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ref_x = ref.encode(S_seq[:, :W], O_seq[:, :W], Z_seq[:, :W], MP_seq[:, :W])
                ref_lm = ref.head_m(ref_x).float()
                ref_mu = ref.predict_u(ref_x, AM_seq[:, :W]).float()
            if a.reset_u:
                ref_mu = torch.zeros_like(ref_mu)
            ref_lp = F.log_softmax(ref_lm, dim=-1)

        # PPO update (4 epochs x 4 minibatches of sequences)
        net.train()
        pg_w = 0.0 if it < a.warm else 1.0
        stop = False
        kl_mean = 0.0
        for _ in range(4):
            for bi in torch.randperm(N, device=dev).chunk(4):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x_e = net.encode(S_seq[bi, :W], O_seq[bi, :W], Z_seq[bi, :W], MP_seq[bi, :W])
                    lm = net.head_m(x_e)
                    mu_u = net.predict_u(x_e, AM_seq[bi, :W])
                    val = net.head_v(x_e.detach() if pg_w == 0.0 else x_e).squeeze(-1)
                lm, mu_u, val = lm.float(), mu_u.float(), val.float()
                v_mask = M_seq[bi, :W].float()
                mask = (M_seq[bi, :W] & D_seq[bi, :W]).float()
                denom = mask.sum().clamp(min=1.0)

                dm = torch.distributions.Categorical(logits=lm)
                du = torch.distributions.Normal(mu_u, log_std_u.exp())
                u_on_b = is_strike[AM_seq[bi, :W]].float() if a.u_punches_only else torch.ones_like(mask)
                new_lp = dm.log_prob(AM_seq[bi, :W]) + du.log_prob(AU_seq[bi, :W]).sum(-1) * u_on_b
                old_lp = LP_seq[bi, :W]
                approx_kl = ((old_lp - new_lp) * mask).sum() / denom
                if pg_w > 0 and approx_kl.item() > 0.04:
                    stop = True
                    break
                ratio = (new_lp - old_lp).clamp(-10, 10).exp()
                ad_b = adv[bi, :W]
                pg = -(torch.minimum(ratio * ad_b, ratio.clamp(0.8, 1.2) * ad_b) * mask).sum() / denom
                vf = 0.25 * ((val - ret[bi, :W]).square() * v_mask).sum() / v_mask.sum().clamp(min=1.0)
                # KL(pi_m || ref_m) keeps move vocabulary grounded in human boxing
                p_cur = F.softmax(lm, dim=-1)
                kl_r = ((p_cur * (F.log_softmax(lm, dim=-1) - ref_lp[bi])).sum(-1) * mask).sum() / denom
                ent_m = (dm.entropy() * mask).sum() / denom
                u_anc = ((mu_u - ref_mu[bi]).square().mean(-1) * mask * u_on_b).sum() / (mask * u_on_b).sum().clamp(min=1.0)
                loss = pg_w * (pg + a.kl_ref * kl_r + a.u_anchor * u_anc - a.ent * ent_m) + vf
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(net.parameters()) + [log_std_u], 1.0)
                opt.step()
                log_std_u.data.clamp_(math.log(a.u_floor), math.log(0.4))
                kl_mean = kl_r.item()
            if stop:
                break

        if a.league:
            if opp_key is not None:
                wr_it = (tot_r > tot_b).float().mean().item()
                league_win[opp_key] = 0.7 * league_win.get(opp_key, 0.5) + 0.3 * wr_it
            if it >= a.warm and (it - a.warm) % 5 == 4:
                self_pool.append(copy.deepcopy(net).eval().requires_grad_(False))
                if len(self_pool) > 32:
                    self_pool.pop(1)  # keep initial policy at index 0, FIFO cap 32
                league_win[f"self_{len(self_pool) - 1}"] = 0.5
        elif it >= a.warm and (it - a.warm) % 15 == 14:
            self_pool.append(copy.deepcopy(net).eval().requires_grad_(False))
            if len(self_pool) > 6:
                self_pool.pop(1)  # always keep imitation reference at index 0

        if it % 5 == 0 or it == a.iters - 1:
            mix = (move_cnt / move_cnt.sum().clamp(min=1)).cpu().tolist()
            st = steady.report()
            row_log = {
                "it": it, "min": round((time.time() - t0) / 60, 1), "opp": opp_name,
                "landed": round(tot_r.mean().item(), 1), "taken": round(tot_b.mean().item(), 1),
                "net": round((tot_r - tot_b).mean().item(), 1), "win": round((tot_r > tot_b).float().mean().item(), 3),
                "stand": round(alive.float().mean().item(), 3), "rew": round(R_seq.sum(1).mean().item(), 2),
                "kl_ref": round(kl_mean, 3), "u_std": round(log_std_u.exp().mean().item(), 3),
                "moves_gt5": sum(1 for x in mix if x > 0.05), "top1_move": active_moves[int(max(range(V), key=lambda i: mix[i]))],
                "top1_pct": round(max(mix), 3), "lean": st["lean_deg"], "jerk": st["joint_jerk_rad_s2"],
                "planted": st["both_feet_planted"], "stance": st["stance_width_m"],
            }
            if strat_slices:
                for skind, snm, sl_x, _, _ in strat_slices:
                    row_log[f"net_{snm}"] = round((tot_r[sl_x] - tot_b[sl_x]).mean().item(), 1)
            print(json.dumps(row_log), flush=True)
            if a.abort_freeze:
                ld_now = float(tot_r.mean().item())
                if (it == 15 and ld_now < 5.0) or (it == 25 and ld_now < 8.0):
                    print(f"ABORT_FROZEN it={it} landed={ld_now:.2f}", flush=True)
                    sys.exit(2)

        if (it + 1) % 40 == 0 or it == a.iters - 1:
            jab_h = a.jab_hold if a.jab_hold > 0 else a.strike_hold
            torch.save({"net": net.state_dict(), "ds": ck["ds"], "do": ck["do"], "window": W, "dropout": 0.0,
                        "active_moves": active_moves, "skill": sk_path, "width": ck.get("width", 256), "layers": ck.get("layers", 6),
                        "strike_hold": a.strike_hold, "jab_hold": jab_h, "jab_skip": a.jab_skip, "move_hold": a.move_hold,
                        "strike_interrupt": bool(a.strike_interrupt), "u_punches_only": bool(a.u_punches_only),
                        "ik_aim": a.ik_aim, "sharp_punch": a.sharp_punch, "real_clip": a.real_clip, "it": it + 1, "log_std_u": log_std_u.data.cpu()}, a.out)
    print("saved", a.out, flush=True)
