"""Held-out panel3 evaluator and video recorder for 10 Hz Planner + SkillVocab fighters.

Matches tracker/panel.sh and tracker/brain_play.py settings exactly:
  VIEW=140, SEE=1, ROBOT=h2, BM_CONTACT_Z=0.065, ROCK=0, 256 bouts x 9 s, --mix, seed=0.
Opponent (--foe) can be:
  - empty / "clips": clip-driven target
  - "SELF": same Planner checkpoint
  - any 50 Hz brain.Pilot checkpoint (e.g. logs/view1/pilot_0150.pt, logs/view3/pilot_0150.pt, logs/circle/pilot_0060.pt)
  - any 10 Hz Planner checkpoint (auto-detected by "active_moves" in checkpoint dict)

  PYTHONPATH=src:tools_s ROBOT=h2 SEE=1 VIEW=140 MUJOCO_GL=egl python tools_s/planner_panel.py \
      --ckpt logs/h2_v1/ckpt_008000.pt --motion_dir data/box_h2 --lang logs/move_v1.pt \
      --planner logs/planner_sp_v1.pt --foe logs/view3/pilot_0150.pt --name sp_v1 --foe_name best \
      --bouts 256 --seconds 9 --out none
"""
import argparse
import json
import math
import re
import subprocess

import numpy as np
import torch
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Driver, Pilot, Steady, feel, hint_of, load_brain
from label_moves import MOVE_ID, PUNCH_IDS
from ik_aim import StrikeIKHook, parse_ik_cfg
from planner_pretrain import load_planner
from reflex_train import REFLEX_MOVES, load_reflex, threat_features
from ring import CLOSE_LO, HEALTH, SIZE, STRIKE_V, STRIKER, Ring
from sharp_punch import SharpPunchBook
from skill_vocab import EXEC, load_skill_vocab
from strike_aim import StrikeAimHook, load_strike_aim


MOVE_HOLD_NAMES = ("pivot_left", "pivot_right", "pull_back", "slip_left", "slip_right", "duck_weave", "circle_left", "circle_right")


def build_sharp_book(spec: str, ring, lk: dict, active_moves):
    if not spec or spec in ("none", "off", "0"):
        return None
    if spec == "raw_b3":
        return SharpPunchBook(ring, lk, active_moves, blend_ticks=3, peak_align=False)
    if spec == "peak8_b2":
        return SharpPunchBook(ring, lk, active_moves, blend_ticks=2, peak_align=True, target_peak_tick=8)
    return SharpPunchBook(ring, lk, active_moves, blend_ticks=3, peak_align=True, target_peak_tick=8)


class PlannerDriver:
    """Drives one side of a Ring at 10 Hz using a Planner + frozen SkillVocab (+ optional 50 Hz Layer 3 Reflex / StrikeAim / IK / SharpPunch)."""

    def __init__(self, net, ck, sk, sck, ring, side, lang, z0, delay: int = 1, tau: float = 0.8, u_clip: float = 1.5, sample: bool = True, strike_hold: int = None, move_hold: int = None, jab_skip: int = None, strike_interrupt: bool = None, u_punches_only: bool = None, reflex=None, reflex_ck=None, strike_aim=None, sharp_book=None, guard_route: str = ""):
        self.net, self.ck, self.sk, self.sck = net, ck, sk, sck
        self.ring, self.side, self.lang = ring, side, lang
        self.strike_aim = strike_aim
        self.sharp_book = sharp_book
        self.guard_route = str(guard_route or "")
        am = list(sck["active_moves"])
        self.gr_cross_head = am.index("cross_head") if "cross_head" in am else -1
        self.gr_rear_up = am.index("rear_uppercut") if "rear_uppercut" in am else -1
        self.gr_cross_body = am.index("cross_body") if "cross_body" in am else -1
        self.gr_rear_hook = am.index("rear_hook") if "rear_hook" in am else -1
        self.gr_tog = torch.zeros(len(z0), dtype=torch.bool, device=z0.device)
        self.W = ck["window"]
        self.V = len(sck["active_moves"])
        self.guard_id = sck["active_moves"].index("bounce_guard") if "bounce_guard" in sck["active_moves"] else 0
        self.delay, self.tau, self.u_clip, self.sample = delay, tau, u_clip, sample
        self.strike_hold = ck.get("strike_hold", 1) if strike_hold is None else strike_hold
        self.jab_hold = ck.get("jab_hold", self.strike_hold) if strike_hold is None else strike_hold
        self.jab_skip = ck.get("jab_skip", 0) if jab_skip is None else jab_skip
        self.move_hold = ck.get("move_hold", 1) if move_hold is None else move_hold
        self.strike_interrupt = bool(ck.get("strike_interrupt", False)) if strike_interrupt is None else bool(strike_interrupt)
        self.u_punches_only = bool(ck.get("u_punches_only", False)) if u_punches_only is None else bool(u_punches_only)
        self.is_strike = torch.tensor([MOVE_ID.get(nm, -1) in PUNCH_IDS for nm in sck["active_moves"]], dtype=torch.bool, device=z0.device)
        self.is_left_strike = torch.tensor([nm.startswith(("jab", "lead")) for nm in sck["active_moves"]], dtype=torch.bool, device=z0.device)
        self.is_move_hold = torch.tensor([nm in MOVE_HOLD_NAMES for nm in sck["active_moves"]], dtype=torch.bool, device=z0.device)
        self.on = z0.clone()
        self.m_prev = torch.full((len(z0),), self.guard_id, dtype=torch.long, device=z0.device)
        self.hold_left = torch.zeros(len(z0), dtype=torch.long, device=z0.device)
        self.plan_off = torch.zeros(len(z0), dtype=torch.long, device=z0.device)
        self._env_ids = torch.arange(len(z0), device=z0.device)
        self.S, self.O, self.Z, self.MP = [], [], [], []
        self.o_buf, self.o_buf_50, self.pred_buf = [], [], []
        self.plan = None
        self.sub = EXEC
        self.move_cnt = torch.zeros(self.V, device=z0.device)
        # Optional Layer 3 50 Hz Reflex takeover (0.04 s default visual delay)
        self.reflex = reflex
        self.r_delay = reflex_ck.get("delay", 2) if reflex_ck else 2
        self.r_dodge_ticks = reflex_ck.get("dodge_ticks", 10) if reflex_ck else 10
        self.r_cd_ticks = reflex_ck.get("cooldown", 15) if reflex_ck else 15
        self.r_fire_thresh = reflex_ck.get("fire_thresh", 0.0) if reflex_ck else 0.0
        self.r_tight = bool(reflex_ck.get("tight_gate", False)) if reflex_ck else False
        self.r_moves = tuple(reflex_ck.get("moves", REFLEX_MOVES)) if reflex_ck else REFLEX_MOVES
        self.r_dodge_ids = torch.tensor([self.guard_id] + [sck["active_moves"].index(nm) for nm in self.r_moves[1:]], dtype=torch.long, device=z0.device)
        self.r_left = torch.zeros(len(z0), dtype=torch.long, device=z0.device)
        self.r_cd = torch.zeros(len(z0), dtype=torch.long, device=z0.device)
        self.r_sub = torch.zeros(len(z0), dtype=torch.long, device=z0.device)
        self.r_plan = None
        self.r_active_act = torch.zeros(len(z0), dtype=torch.long, device=z0.device)
        self.r_cnt = torch.zeros(len(self.r_moves), device=z0.device)
        self.r_ticks = 0
        self.r_total = 0

    @torch.no_grad()
    def step(self):
        sf_now, of_now = feel(self.ring, self.side)
        self.o_buf_50.append(of_now)
        if self.sub >= EXEC:
            self.o_buf.append(of_now)
            o_in = self.o_buf[max(0, len(self.o_buf) - 1 - self.delay)]
            self.S.append(sf_now)
            self.O.append(o_in)
            self.Z.append(self.on)
            self.MP.append(self.m_prev)
            sl = slice(max(0, len(self.S) - self.W), None)
            St, Ot, Zt, MPt = (torch.stack(h[sl], 1) for h in (self.S, self.O, self.Z, self.MP))
            in_mh_hold = (self.hold_left > 0) & self.is_move_hold[self.m_prev] & (self.r_left == 0)
            decide = (self.hold_left == 0) & (self.r_left == 0)
            if decide.any() or (self.strike_interrupt and in_mh_hold.any()) or self.plan is None:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x = self.net.encode(St, Ot, Zt, MPt)
                    lm = self.net.head_m(x[:, -1])
                    if self.reflex is not None:
                        self.pred_buf.append(self.net.head_o(x[:, -1])[:, :self.ck["do"]].float())
                lm = lm.float()
                if self.sample and self.tau > 0:
                    m_cur = torch.multinomial(F.softmax(lm / self.tau, dim=-1), 1).squeeze(-1)
                else:
                    m_cur = lm.argmax(-1)
                if self.strike_interrupt:
                    decide = decide | (in_mh_hold & self.is_strike[m_cur])
                # Optional fair delayed guard-aware move routing (VIEW=140 + 0.10 s delay)
                if self.guard_route == "body_hook" and self.strike_aim is not None and self.gr_cross_body >= 0 and self.gr_rear_hook >= 0:
                    cov = self.strike_aim.delayed_head_covered()
                    is_ch = (m_cur == self.gr_cross_head) | (m_cur == self.gr_rear_up)
                    reroute = decide & cov & is_ch
                    if reroute.any():
                        alt = torch.where(self.gr_tog, torch.full_like(m_cur, self.gr_rear_hook), torch.full_like(m_cur, self.gr_cross_body))
                        m_cur = torch.where(reroute, alt, m_cur)
                        self.gr_tog = torch.where(reroute, ~self.gr_tog, self.gr_tog)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mu_u = self.net.predict_u(x[:, -1], m_cur)
                mu_u = mu_u.float().clamp(-self.u_clip, self.u_clip)
                if self.u_punches_only:
                    mu_u = torch.where(self.is_strike[m_cur][:, None], mu_u, torch.zeros_like(mu_u))
                mp, lp = self.sk.p(self.on, m_cur)
                plan_new = self.sk.chunk(self.on, m_cur, mp + lp.exp() * mu_u)
                if self.sharp_book is not None:
                    plan_new = self.sharp_book.replace_punches(self.on, m_cur, plan_new)
                if self.plan is None:
                    self.plan = plan_new
                    decide = torch.ones_like(decide)
                else:
                    self.plan = torch.where(decide[:, None, None], plan_new, self.plan)
                jab_start = torch.where(self.is_left_strike[m_cur] & self.is_strike[m_cur], torch.full_like(self.plan_off, self.jab_skip), torch.zeros_like(self.plan_off))
                self.plan_off = torch.where(decide, jab_start, self.plan_off + EXEC)
                self.m_prev = torch.where(decide, m_cur, self.m_prev)
                dur = torch.where(
                    self.is_left_strike[m_cur] & self.is_strike[m_cur],
                    torch.full_like(self.hold_left, self.jab_hold),
                    torch.where(
                        self.is_strike[m_cur],
                        torch.full_like(self.hold_left, self.strike_hold),
                        torch.where(self.is_move_hold[m_cur], torch.full_like(self.hold_left, self.move_hold), torch.ones_like(self.hold_left)),
                    ),
                )
                self.hold_left = torch.where(decide, dur, self.hold_left)
                if self.strike_aim is not None:
                    self.strike_aim.notify_decision(m_cur, decide)
                self.move_cnt.index_add_(0, m_cur[decide], torch.ones(int(decide.sum().item()), device=m_cur.device))
            else:
                if self.reflex is not None:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        x = self.net.encode(St, Ot, Zt, MPt)
                        self.pred_buf.append(self.net.head_o(x[:, -1])[:, :self.ck["do"]].float())
                self.plan_off = self.plan_off + EXEC
            self.hold_left = (self.hold_left - 1).clamp(min=0)
            self.sub = 0

        if self.reflex is not None:
            of_del = self.o_buf_50[max(0, len(self.o_buf_50) - 1 - self.r_delay)]
            o_norm = self.net.no(of_del)
            o_pred = self.pred_buf[max(0, len(self.pred_buf) - 3)] if len(self.pred_buf) >= 3 else o_norm
            in_threat, t_feat, _ = threat_features(of_del, tight=self.r_tight)
            can_fire = in_threat & (self.r_left == 0) & (self.r_cd == 0)
            if can_fire.any():
                logits_r, _ = self.reflex(o_norm, o_norm - o_pred, t_feat, self.on)
                if self.r_fire_thresh > 0.0:
                    probs_r = F.softmax(logits_r, dim=-1)
                    p_dodge = 1.0 - probs_r[:, 0]
                    best_d = 1 + logits_r[:, 1:].argmax(-1)
                    act_r = torch.where(p_dodge >= self.r_fire_thresh, best_d, torch.zeros_like(best_d))
                else:
                    act_r = logits_r.argmax(-1)
                self.r_cnt.index_add_(0, act_r[can_fire], torch.ones(int(can_fire.sum().item()), device=act_r.device))
                fire = can_fire & (act_r > 0)
                if fire.any():
                    d_mid = self.r_dodge_ids[act_r]
                    mp_d, _ = self.sk.p(self.on, d_mid)
                    d_plan = self.sk.chunk(self.on, d_mid, mp_d)
                    self.r_plan = d_plan if self.r_plan is None else torch.where(fire[:, None, None], d_plan, self.r_plan)
                    self.r_left = torch.where(fire, torch.full_like(self.r_left, self.r_dodge_ticks), self.r_left)
                    self.r_sub = torch.where(fire, torch.zeros_like(self.r_sub), self.r_sub)
                    self.r_cd = torch.where(fire, torch.full_like(self.r_cd, self.r_dodge_ticks + self.r_cd_ticks), self.r_cd)
                    self.hold_left = torch.where(fire, torch.zeros_like(self.hold_left), self.hold_left)
                    self.m_prev = torch.where(fire, d_mid, self.m_prev)
                    self.r_active_act = torch.where(fire, act_r, self.r_active_act)

        idx_t = (self.plan_off + self.sub).clamp(max=self.plan.shape[1] - 1)
        on_plan = self.plan[self._env_ids, idx_t]
        in_ref = self.r_left > 0
        self.r_total += len(self.on)
        if self.r_plan is not None and in_ref.any():
            idx_r = self.r_sub.clamp(max=self.r_plan.shape[1] - 1)
            self.on = torch.where(in_ref[:, None], self.r_plan[self._env_ids, idx_r], on_plan)
            self.r_sub = torch.where(in_ref, self.r_sub + 1, self.r_sub)
            self.r_ticks += int(in_ref.sum().item())
        else:
            self.on = on_plan
        self.r_left = (self.r_left - 1).clamp(min=0)
        self.r_cd = (self.r_cd - 1).clamp(min=0)
        self.r_active_act = torch.where(self.r_left > 0, self.r_active_act, torch.zeros_like(self.r_active_act))
        self.sub += 1
        self.ring.command[self.side] = self.lang.read(self.on)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ckpt_foe", default="", help="optional frozen tracker ckpt for blue/opponent (fair tracker eval)")
    ap.add_argument("--motion_dir", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--planner", required=True)
    ap.add_argument("--skill", default="", help="override skill_vocab checkpoint path stored in planner")
    ap.add_argument("--reflex", default="", help="optional Layer 3 Reflex checkpoint for on/off ablation")
    ap.add_argument("--strike_aim", default="", help="optional 50 Hz Target-Conditioned StrikeAimNet checkpoint for red")
    ap.add_argument("--ik_aim", default="", help="optional analytical 50 Hz MuJoCo Jacobian-IK preset or k=v string for red")
    ap.add_argument("--guard_route", default="", help="optional fair delayed guard-aware move routing (e.g. body_hook)")
    ap.add_argument("--sharp_punch", default="", help="optional sharp un-blurred move_v1 punch retrieval mode (e.g. peak8_b3, raw_b3)")
    ap.add_argument("--real_clip", default="", help="optional override for Session 41 RealClipBook mode")
    ap.add_argument("--strike_hold", type=int, default=0, help="optional override for strike_hold ticks (0=use checkpoint value)")
    ap.add_argument("--foe", default="", help="opponent checkpoint (empty=clips, SELF=same planner, or Pilot/Planner .pt)")
    ap.add_argument("--name", default="planner")
    ap.add_argument("--foe_name", default="clips")
    ap.add_argument("--bouts", type=int, default=256)
    ap.add_argument("--seconds", type=float, default=9.0)
    ap.add_argument("--side", type=float, default=40.0)
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--u_clip", type=float, default=1.5)
    ap.add_argument("--greedy", action="store_true", help="argmax move token instead of sampling at tau")
    ap.add_argument("--delay", type=int, default=1, help="planner delay in 10 Hz ticks (1 = 0.1 s)")
    ap.add_argument("--foe_delay", type=int, default=5, help="50 Hz Pilot opponent delay in 50 Hz ticks (5 = 0.1 s)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clinch_break", type=float, default=0.0, help="eval-only referee clinch break threshold in seconds (0.0=OFF default; e.g. 0.5 separates after 0.5 s chest-to-chest)")
    ap.add_argument("--tsv", default="", help="append one panel3 TSV row to this file")
    ap.add_argument("--out", default="none", help="output mp4 path or 'none'")
    ap.add_argument("--log", default="", help="optional .npz for eyes/notation.py")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = "cuda:0"
    N, T = a.bouts, int(a.seconds * 50)
    ring = Ring(N, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt_foe)
    lang, lk = move_lang.load(a.lang, dev)
    pnet, pck = load_planner(a.planner, dev)
    sk_path = a.skill or pck["skill"]
    sk, sck = load_skill_vocab(sk_path, dev)
    active_moves = sck["active_moves"]
    rcb_spec = a.real_clip or pck.get("real_clip", "")
    if rcb_spec:
        from real_clip_book import HybridRealSkill, RealClipBook, parse_rcb_spec
        sk = HybridRealSkill(sk, RealClipBook(ring, lk, active_moves, **parse_rcb_spec(rcb_spec)))
    rnet, rck = load_reflex(a.reflex, dev) if a.reflex else (None, None)

    foe_kind = "clips"
    foe_model = foe_ck = foe_sk = foe_sck = None
    if a.foe == "SELF":
        foe_kind = "planner"
        foe_model, foe_ck, foe_sk, foe_sck = pnet, pck, sk, sck
    elif a.foe:
        raw_ck = torch.load(a.foe, map_location=dev)
        if "active_moves" in raw_ck:
            foe_kind = "planner"
            foe_model, foe_ck = load_planner(a.foe, dev)
            foe_sk, foe_sck = load_skill_vocab(foe_ck["skill"], dev)
            if foe_ck.get("real_clip", ""):
                from real_clip_book import HybridRealSkill, RealClipBook, parse_rcb_spec
                foe_sk = HybridRealSkill(foe_sk, RealClipBook(ring, lk, foe_sck["active_moves"], **parse_rcb_spec(foe_ck["real_clip"])))
        else:
            foe_kind = "pilot"
            foe_model, foe_ck = load_brain(a.foe, dev)
            foe_model.eval()

    m = ring.motion
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    head_mask = torch.tensor([bool(re.search("head|d435|mid360", x)) for x in parts], device=dev)
    zone = torch.tensor([bool(re.search("head|d435|mid360|torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    ids = torch.arange(N, device=dev)
    ring.reset = lambda i: None

    frames, hits, rec = [], [], []
    with torch.no_grad():
        # Exact brain_play.py --mix starts (seed=0)
        g = {s: ring.starts[torch.randint(len(ring.starts), (N,), device=dev)] for s in ("red", "blue")}
        r = SIZE * (0.8 + 0.9 * torch.rand(N, device=dev))
        th = math.radians(a.side) * (2 * torch.rand(N, device=dev) - 1)
        wild = torch.rand(N, device=dev) < 0.25
        r = torch.where(wild, SIZE * (0.6 + 0.4 * torch.rand(N, device=dev)), r)
        turn = lambda: torch.where(wild, math.radians(130), math.radians(30)) * (2 * torch.rand(N, device=dev) - 1)  # noqa: E731
        hd_r = turn() * wild
        xy_b, hd_b = torch.stack((r * torch.cos(th), r * torch.sin(th)), -1), th + math.pi + turn()
        xy_r = torch.zeros(N, 2, device=dev)
        odd = (torch.arange(N, device=dev) % 2 == 1)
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

        z_red = lang.write(move_lang.commands(m, g["red"], lk["G"]))
        sa_hook = None
        if a.ik_aim:
            sa_hook = StrikeIKHook(ring, "red", active_moves, **parse_ik_cfg(a.ik_aim))
            ring.residual["red"] = sa_hook
        elif a.strike_aim:
            sa_net, sa_ck = load_strike_aim(a.strike_aim, dev)
            sa_hook = StrikeAimHook(
                ring, "red", active_moves, net=sa_net,
                delay_50=sa_ck.get("delay_50", 5),
                leg_scale=sa_ck.get("leg_scale", 0.0),
                smooth_alpha=sa_ck.get("smooth_alpha", 0.45),
                strike_ticks=sa_ck.get("strike_ticks", 20),
                sample=False,
            )
            ring.residual["red"] = sa_hook
        sharp_red = build_sharp_book(a.sharp_punch, ring, lk, active_moves) if a.sharp_punch else None
        sh_ov = a.strike_hold if a.strike_hold > 0 else None
        red = PlannerDriver(pnet, pck, sk, sck, ring, "red", lang, z_red, delay=a.delay, tau=a.tau, u_clip=a.u_clip, sample=not a.greedy, strike_hold=sh_ov, reflex=rnet, reflex_ck=rck, strike_aim=sa_hook, sharp_book=sharp_red, guard_route=a.guard_route)
        blue = None
        if foe_kind == "planner":
            z_blue = lang.write(move_lang.commands(m, g["blue"], lk["G"]))
            blue_sa = None
            if a.foe == "SELF" and a.ik_aim:
                blue_sa = StrikeIKHook(ring, "blue", foe_sck["active_moves"], **parse_ik_cfg(a.ik_aim))
                ring.residual["blue"] = blue_sa
            elif a.foe == "SELF" and a.strike_aim:
                sa_net_b, sa_ck_b = load_strike_aim(a.strike_aim, dev)
                blue_sa = StrikeAimHook(
                    ring, "blue", foe_sck["active_moves"], net=sa_net_b,
                    delay_50=sa_ck_b.get("delay_50", 5),
                    leg_scale=sa_ck_b.get("leg_scale", 0.0),
                    smooth_alpha=sa_ck_b.get("smooth_alpha", 0.45),
                    strike_ticks=sa_ck_b.get("strike_ticks", 20),
                    sample=False,
                )
                ring.residual["blue"] = blue_sa
            sharp_blue = sharp_red if (a.foe == "SELF" and sharp_red is not None) else None
            blue = PlannerDriver(foe_model, foe_ck, foe_sk, foe_sck, ring, "blue", lang, z_blue, delay=a.delay, tau=a.tau, u_clip=a.u_clip, sample=not a.greedy, strike_hold=(sh_ov if a.foe == "SELF" else None), strike_aim=blue_sa, sharp_book=sharp_blue, guard_route=(a.guard_route if a.foe == "SELF" else ""))
        elif foe_kind == "pilot":
            z_blue = lang.write(move_lang.commands(m, g["blue"], lk["G"]))
            blue = Driver(foe_model, ring, "blue", lang, z_blue,
                          hint_of(m, ring.graph["track"], g["blue"], foe_model.k) if isinstance(foe_model, Pilot) else None,
                          delay=a.foe_delay, sample=False)

        steady = Steady(ring)
        total, total_b, head_b = torch.zeros(N, device=dev), torch.zeros(N, device=dev), torch.zeros(N, device=dev)
        ever = torch.zeros(N, 2, dtype=torch.bool, device=dev)
        floor = torch.zeros(N, 2, device=dev)
        tangled = torch.zeros(N, device=dev)
        clinch_ticks = torch.zeros(N, dtype=torch.long, device=dev)
        clinch_breaks = torch.zeros(N, dtype=torch.long, device=dev)
        cb_thr = int(round(a.clinch_break * 50)) if a.clinch_break > 0.0 else 0
        own = torch.zeros(len(parts), device=dev)
        drawn_foe = None
        n_film = min(N, 8)
        need_frames = (a.out != "none") or bool(a.log)
        ref_hud = []

        for t in range(T):
            red.step()
            if foe_kind == "planner":
                blue.step()
            elif foe_kind == "pilot":
                if t % 100 == 0:
                    k = torch.randint(5, (N,), device=dev)
                    drawn_foe = torch.stack(((k == 1) | (k == 2), k >= 3, k < 0, k < 0), -1).float()
                blue.cmd = drawn_foe
                blue.step()
            ring.contacts = []
            took = ring.tick()
            steady.see(("red",))
            if ring.contacts:
                call = torch.cat(ring.contacts)
                call = call[striker[call[:, 6].long()] & zone[call[:, 3].long()]]
                mine = call[call[:, 5] == 1]
                if len(mine):
                    own.index_add_(0, mine[:, 6].long(), ((mine[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * mine[:, 0])
                for tot, hit_side in ((total, 1), (total_b, 0)):
                    c = call[call[:, 5] == hit_side]
                    if len(c):
                        sc = ((c[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * c[:, 0]
                        tot.index_add_(0, c[:, 4].long(), sc)
                        if hit_side == 1 and sa_hook is not None:
                            sa_hook.mark_hit(c[sc > 0.5, 4].long())
                        if hit_side == 0:
                            head_b.index_add_(0, c[:, 4].long(), sc * head_mask[c[:, 3].long()].float())
            pw, pb = ring.world("red")[0], ring.world("blue")[0]
            dn = torch.stack((pw[:, 2] < 0.4 * SIZE, pb[:, 2] < 0.4 * SIZE), -1)
            ever |= dn
            floor += dn.float()
            in_clinch = (pw[:, :2] - pb[:, :2]).norm(dim=-1) < 0.45 * SIZE
            tangled += in_clinch.float()
            if cb_thr > 0:
                clinch_ticks = torch.where(in_clinch, clinch_ticks + 1, torch.zeros_like(clinch_ticks))
                brk = clinch_ticks >= cb_thr
                if brk.any():
                    b_ids = torch.nonzero(brk, as_tuple=False).squeeze(-1)
                    wr_b, wb_b = ring.world("red"), ring.world("blue")
                    d_xy = wb_b[0][b_ids, :2] - wr_b[0][b_ids, :2]
                    d_n = d_xy.norm(dim=-1, keepdim=True)
                    u_xy = torch.where(d_n > 1e-3, d_xy / d_n.clamp(min=1e-3), torch.tensor([[1.0, 0.0]], device=dev).expand(len(b_ids), -1))
                    mid_xy = 0.5 * (wr_b[0][b_ids, :2] + wb_b[0][b_ids, :2])
                    sep = 0.5 * 0.95 * SIZE
                    for side_s, sgn, wb_cur in (("red", -1.0, wr_b), ("blue", 1.0, wb_b)):
                        e_s = ring.scene[side_s]
                        p_new = wb_cur[0][b_ids].clone()
                        p_new[:, :2] = mid_xy + sgn * sep * u_xy
                        v_new = torch.zeros(len(b_ids), 6, device=dev)
                        e_s.write_root_link_pose_to_sim(torch.cat((p_new, mat_to_quat(wb_cur[1][b_ids])), -1), env_ids=b_ids)
                        e_s.write_root_link_velocity_to_sim(v_new, env_ids=b_ids)
                    ring.sim.forward()
                    clinch_ticks[b_ids] = 0
                    clinch_breaks[b_ids] += 1
            if need_frames:
                wr, wb = ring.world("red"), ring.world("blue")
                frames.append([torch.cat((w[0][:n_film], mat_to_quat(w[1][:n_film]), w[4][:n_film]), -1).cpu().numpy() for w in (wr, wb)])
                hits.append((total[:n_film].cpu().numpy().copy(), total_b[:n_film].cpu().numpy().copy()))
                ref_hud.append(red.r_active_act[:n_film].cpu().numpy().copy())
                if a.log:
                    b_clip = blue.m_prev[:n_film].cpu().numpy() if foe_kind == "planner" else m.clip_id[ring.f["blue"]][:n_film].cpu().numpy()
                    rec.append([red.m_prev[:n_film].cpu().numpy(), ring.force["red"][:n_film].cpu().numpy(), took["red"][:n_film].cpu().numpy(),
                                b_clip, ring.force["blue"][:n_film].cpu().numpy(), took["blue"][:n_film].cpu().numpy()])
        ring.command.clear()

    mix = (red.move_cnt / red.move_cnt.sum().clamp(min=1)).cpu().tolist()
    st = steady.report()
    res = {
        "bouts": N, "fighter": a.name, "opponent": a.foe_name,
        "white_landed_Ns": round(float(total.mean().item()), 1),
        "blue_landed_Ns": round(float(total_b.mean().item()), 1),
        "white_head_taken_Ns": round(float(head_b.mean().item()), 1),
        "white_net_Ns": round(float((total - total_b).mean().item()), 1),
        "white_left_arm_share": round(float(own[torch.tensor(["left" in x for x in parts], device=dev)].sum() / own.sum().clamp(min=1e-6)), 3),
        "white_wins_on_impulse": round(float((total > total_b).float().mean().item()), 3),
        "white_ever_down": round(float(ever[:, 0].float().mean().item()), 3),
        "blue_ever_down": round(float(ever[:, 1].float().mean().item()), 3),
        "floor_time": round(float(floor.mean().item() / T), 3),
        "tangled_time": round(float(tangled.mean().item() / T), 3),
        "clinch_break_s": a.clinch_break,
        "clinch_breaks_per_bout": round(float(clinch_breaks.float().mean().item()), 3),
        "moves_over_5pct": sum(1 for x in mix if x > 0.05),
        "move_mix": {active_moves[i]: round(mix[i], 3) for i in range(len(active_moves)) if mix[i] >= 0.01},
    }
    if rnet is not None:
        rmix = (red.r_cnt / red.r_cnt.sum().clamp(min=1)).cpu().tolist()
        res["reflex_tick_pct"] = round(red.r_ticks / max(1, red.r_total), 4)
        res["reflex_fires_per_bout"] = round(float(red.r_cnt[1:].sum().item()) / N, 2)
        res["reflex_mix"] = {red.r_moves[i]: round(rmix[i], 3) for i in range(len(red.r_moves))}
    print(json.dumps(res), flush=True)
    print("steadiness:", json.dumps(st), flush=True)

    if a.tsv:
        import os
        tsv_path = os.path.expanduser(a.tsv)
        header = "fighter\topponent\tlanded\ttaken\tnet\twin_rate\tleft_arm\tjerk\tflat_feet\twhite_down\tblue_down\tfloor_time\ttangled\tlean_deg\n"
        need_h = not os.path.exists(tsv_path)
        with open(tsv_path, "a") as fp:
            if need_h:
                fp.write(header)
            fp.write("\t".join(map(str, (
                a.name, a.foe_name, res["white_landed_Ns"], res["blue_landed_Ns"], res["white_net_Ns"], res["white_wins_on_impulse"],
                res["white_left_arm_share"], st["joint_jerk_rad_s2"], st["both_feet_planted"],
                res["white_ever_down"], res["blue_ever_down"], res["floor_time"], res["tangled_time"], st["lean_deg"],
            ))) + "\n")

    if a.log:
        import os
        log_path = os.path.expanduser(a.log)
        log = {"ended": np.full(n_film, -1), "clips": np.array([*active_moves, "pilot"]), "parts": np.array(parts)}
        for j, s in enumerate(("red", "blue")):
            clip, force, dmg = (np.stack([x[3 * j + k] for x in rec]) for k in range(3))
            log |= {f"{s}_qpos": np.stack([f[j] for f in frames]), f"{s}_hp": HEALTH - dmg.sum(-1).cumsum(0),
                    f"{s}_force": force, f"{s}_dmg": dmg, f"{s}_clip": clip}
        np.savez_compressed(log_path, **log)
        print("wrote", log_path, flush=True)

    if a.out != "none":
        import os
        import mujoco
        from PIL import Image, ImageDraw, ImageFont
        from render import two_robot_xml
        out_path = os.path.expanduser(a.out)

        model = mujoco.MjModel.from_xml_string(two_robot_xml(ring.robot, False, 1.0, False))
        model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = 0.45, 0.55
        data = mujoco.MjData(model)
        Wd, Hd = 1280, 720
        renderer, cam = mujoco.Renderer(model, Hd, Wd), mujoco.MjvCamera()
        cam.distance, cam.elevation = 4.6, -10.0
        font = ImageFont.load_default(size=22)
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{Wd}x{Hd}", "-r", "25",
                               "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out_path], stdin=subprocess.PIPE)
        nq = 7 + ring.J
        for i in range(n_film):
            for t in range(0, T, 2):
                data.qpos[:nq], data.qpos[nq:2 * nq] = frames[t][0][i], frames[t][1][i]
                mujoco.mj_kinematics(model, data)
                mid = (data.qpos[:2] + data.qpos[nq:nq + 2]) / 2
                d = data.qpos[nq:nq + 2] - data.qpos[:2]
                cam.azimuth = float(np.degrees(np.arctan2(d[1], d[0]))) + 90.0
                cam.lookat[:] = [mid[0], mid[1], 0.75 * SIZE]
                renderer.update_scene(data, camera=cam)
                img = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(img)
                draw.text((40, 28), f"WHITE: 10 Hz Planner ({a.name}, {len(active_moves)}-move book)" + (" + 50 Hz Reflex" if rnet is not None else ""), fill=(20, 20, 20), font=font)
                draw.text((40, 58), f"BLUE: {a.foe_name}", fill=(30, 80, 200), font=font)
                if rnet is not None and ref_hud[t][i] > 0:
                    draw.text((40, 92), f"REFLEX TAKEOVER: {red.r_moves[int(ref_hud[t][i])].upper()}", fill=(200, 20, 20), font=font)
                draw.text((Wd - 480, 28), f"bout {i + 1}/{n_film}  {t * 0.02:3.1f}s  W:{hits[t][0][i]:5.1f}  B:{hits[t][1][i]:5.1f} N.s", fill=(20, 20, 20), font=font)
                ff.stdin.write(np.asarray(img).tobytes())
        ff.stdin.close()
        ff.wait()
        print("wrote", out_path, flush=True)
