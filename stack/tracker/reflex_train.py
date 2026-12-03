"""Milestone 5: Layer 3 Muscle-Memory Reflex Takeover (50 Hz, 0.04 s visual latency).

Tiny ~53k network running every 0.02 s alongside a frozen Layer 2 Planner and frozen Layer 1 SkillVocab.
Reads ONLY honest 0.04 s delayed visual inputs (SEE=1, VIEW=140):
  - normalized delayed opponent view `no(o_{t-2})`
  - planner surprise `no(o_{t-2}) - o_hat(t-0.2s)` (what the planner failed to predict!)
  - immediate fist geometry & closing speeds from `o_{t-2}`
  - current own move vector `z_now`

Normally OFF (`PASS`). When an opponent hand threatens within ~0.30 s time-to-impact (`in_threat`)
and cooldown is clear, Reflex chooses {PASS, slip_left, slip_right, duck_weave, step_back}.
If a dodge is chosen, it immediately interrupts the planner's current chunk for `dodge_ticks` (10 = 0.20 s)
into a Layer 1 dodge, then hands control straight back to Layer 2 (with a cooldown) to counter-punch.

Trained with 50 Hz PPO ONLY on the ~53k Reflex parameters against disjoint aggressive attackers
(NEVER panel3 opponents view1/view3/circle).

  PYTHONPATH=src:tools_s ROBOT=h2 SEE=1 VIEW=140 MUJOCO_GL=egl python tools_s/reflex_train.py \
      --ckpt logs/h2_v1/ckpt_008000.pt --motion_dir data/box_h2 --lang logs/move_v1.pt \
      --planner logs/planner_sp_v3.pt \
      --anchors logs/view2/pilot_0150.pt,logs/windup/pilot_0060.pt,logs/cost3/pilot_0060.pt \
      --delay 2 --iters 80 --envs 256 --out logs/reflex_v1.pt
"""
import argparse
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
from brain import Driver, Pilot, Steady, feel, hint_of, load_brain
from label_moves import MOVE_ID, PUNCH_IDS
from move_lang import Z
from planner_pretrain import load_planner
from ring import CLOSE_LO, SIZE, STRIKE_V, STRIKER, Ring
from skill_vocab import EXEC, load_skill_vocab

REFLEX_MOVES = ("PASS", "slip_left", "slip_right", "duck_weave", "step_back")


def threat_features(of_del: torch.Tensor, tight: bool = False):
    """Extract honest fist-threat geometry & threat gate solely from 0.04 s delayed SEE=1 view `of_del`."""
    N = of_del.shape[0]
    dev = of_del.device
    hp = of_del[:, 9:15].view(N, 2, 3)  # opponent left/right wrists in my heading frame
    if of_del.shape[1] >= 35:
        hv = of_del[:, 29:35].view(N, 2, 3)  # relative hand velocities
    else:
        hv = torch.zeros_like(hp)
    chin = torch.tensor([0.0, 0.0, 0.48 * SIZE], device=dev)[None, None, :]
    d_c = chin - hp
    dist_h = d_c.norm(dim=-1)  # [N, 2]
    v_close = (hv * (d_c / dist_h.clamp(min=0.05)[..., None])).sum(-1)  # [N, 2]
    tti = (dist_h / v_close.clamp(min=0.1)).clamp(max=2.0)  # [N, 2]
    if tight:
        in_threat = ((dist_h < 0.85 * SIZE) & (v_close > 2.0) & (tti < 0.25)).any(-1)  # [N]
    else:
        in_threat = ((dist_h < 1.15 * SIZE) & (v_close > 1.5) & (tti < 0.32)).any(-1)  # [N]
    # Compact 10-d feature summary: relative hand positions (6), closing speeds/4 (2), inv_tti (2)
    feats = torch.cat((hp.flatten(1) / SIZE, (v_close / 4.0).clamp(-2.0, 2.0), (0.3 / tti.clamp(min=0.05)).clamp(0.0, 2.0)), -1)
    return in_threat, feats, v_close.amax(-1)


class ReflexNet(nn.Module):
    """Tiny ~54k muscle-memory reflex network."""

    def __init__(self, do: int, dz: int = Z, h1: int = 192, h2: int = 128, n_act: int = 5, pass_bias: float = 1.5):
        super().__init__()
        self.do, self.dz, self.h1, self.h2, self.n_act = do, dz, h1, h2, n_act
        in_d = 2 * do + 11 + dz  # o_norm + surprise_vec + surprise_mag + threat_feats(10) + z_now
        self.trunk = nn.Sequential(nn.Linear(in_d, h1), nn.ELU(), nn.Linear(h1, h2), nn.ELU())
        self.head_a = nn.Linear(h2, n_act)
        self.head_v = nn.Linear(h2, 1)
        nn.init.zeros_(self.head_v.weight)
        nn.init.zeros_(self.head_v.bias)
        with torch.no_grad():
            self.head_a.bias.zero_()
            self.head_a.bias[0] = pass_bias

    def forward(self, o_norm: torch.Tensor, surprise: torch.Tensor, t_feat: torch.Tensor, z_now: torch.Tensor):
        smag = (surprise.norm(dim=-1, keepdim=True) / math.sqrt(self.do)).clamp(max=4.0)
        x = self.trunk(torch.cat((o_norm, surprise.clamp(-4.0, 4.0), smag, t_feat, z_now), -1))
        return self.head_a(x), self.head_v(x).squeeze(-1)


def load_reflex(path: str, dev: str):
    ck = torch.load(path, map_location=dev)
    net = ReflexNet(ck["do"], dz=ck.get("dz", Z), h1=ck.get("h1", 192), h2=ck.get("h2", 128), n_act=len(ck.get("moves", REFLEX_MOVES))).to(dev)
    net.load_state_dict(ck["net"])
    net.eval()
    return net, ck


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--motion_dir", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--planner", required=True, help="frozen Layer 2 Planner checkpoint")
    ap.add_argument("--skill", default="", help="override frozen SkillVocab checkpoint")
    ap.add_argument("--anchors", required=True, help="comma-separated disjoint 50Hz Pilot attackers")
    ap.add_argument("--delay", type=int, default=2, help="reflex visual delay in 50 Hz ticks (2 = 0.04 s default)")
    ap.add_argument("--dodge_ticks", type=int, default=10, help="ticks to hold Layer 1 dodge on takeover (10 = 0.20 s)")
    ap.add_argument("--cooldown", type=int, default=15, help="cooldown ticks after dodge before next takeover (15 = 0.30 s)")
    ap.add_argument("--cost", type=float, default=0.10, help="per-takeover cost to prevent spam")
    ap.add_argument("--dodge_bonus", type=float, default=0.35, help="bonus for cleanly dodging an incoming threat with 0 damage")
    ap.add_argument("--head_w", type=float, default=2.0, help="head damage penalty multiplier")
    ap.add_argument("--pass_bias", type=float, default=1.5, help="initial logit bias on PASS (0.0 for unbiased active reflex)")
    ap.add_argument("--fire_thresh", type=float, default=0.0, help="at eval time, fire best dodge whenever P(dodge)=1-P(PASS) >= fire_thresh (0.0 = argmax)")
    ap.add_argument("--miss_only", action="store_true", help="v3: tight threat gate + reward dodge_bonus ONLY when fast fist passes pre-dodge head pose and head moved clear with 0 damage")
    ap.add_argument("--moves", default="", help="comma-separated reflex moves starting with PASS (default: PASS,slip_left,slip_right,duck_weave,step_back)")
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--seconds", type=float, default=9.0)
    ap.add_argument("--tau", type=float, default=0.85)
    ap.add_argument("--u_clip", type=float, default=1.8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default="logs/reflex_v1.pt")
    a = ap.parse_args()

    dev, N, T = "cuda:0", a.envs, int(a.seconds * 50)
    ring = Ring(N, a.ckpt, a.motion_dir, dev)
    lang, lk = move_lang.load(a.lang, dev)
    pnet, pck = load_planner(a.planner, dev)
    for mod in pnet.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = 0.0
    pnet.eval().requires_grad_(False)
    sk_path = a.skill or pck["skill"]
    sk, sck = load_skill_vocab(sk_path, dev)
    sk.eval().requires_grad_(False)
    active_moves = sck["active_moves"]
    guard_id = active_moves.index("bounce_guard") if "bounce_guard" in active_moves else 0
    is_strike = torch.tensor([MOVE_ID.get(nm, -1) in PUNCH_IDS for nm in active_moves], dtype=torch.bool, device=dev)
    strike_hold = pck.get("strike_hold", 1)
    reflex_moves = tuple(x.strip() for x in a.moves.split(",") if x.strip()) if a.moves else REFLEX_MOVES
    assert reflex_moves[0] == "PASS", "First reflex move must be PASS"
    dodge_act_ids = torch.tensor([guard_id] + [active_moves.index(nm) for nm in reflex_moves[1:]], dtype=torch.long, device=dev)

    anchors = []
    for path in [x.strip() for x in a.anchors.split(",") if x.strip()]:
        if os.path.exists(path):
            fnet, _ = load_brain(path, dev)
            fnet.eval().requires_grad_(False)
            anchors.append((os.path.basename(os.path.dirname(path)), fnet))
    assert anchors, "Need at least one disjoint anchor attacker"

    rnet = ReflexNet(pck["do"], n_act=len(reflex_moves), pass_bias=a.pass_bias).to(dev)
    n_params = sum(p.numel() for p in rnet.parameters())
    print(json.dumps({"planner": a.planner, "skill": sk_path, "delay_ticks": a.delay, "delay_s": round(a.delay * 0.02, 3),
                      "dodge_ticks": a.dodge_ticks, "cooldown": a.cooldown, "pass_bias": a.pass_bias, "fire_thresh": a.fire_thresh,
                      "miss_only": a.miss_only, "moves": list(reflex_moves),
                      "cost": a.cost, "dodge_bonus": a.dodge_bonus, "head_w": a.head_w, "params": n_params, "anchors": [x[0] for x in anchors]}), flush=True)

    m = ring.motion
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    head_mask = torch.tensor([bool(re.search("head|d435|mid360", x)) for x in parts], device=dev)
    zone_w = torch.tensor([a.head_w if re.search("head|d435|mid360", x) else 1.0 if re.search("torso|logo|waist|pelvis", x) else 0.0 for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    ids = torch.arange(N, device=dev)
    ring.reset = lambda i: None

    opt = torch.optim.Adam(rnet.parameters(), lr=a.lr)
    W = pck["window"]
    t0 = time.time()

    for it in range(a.iters):
        opp_name, opp_net = random.choice(anchors)
        with torch.no_grad():
            rnet.eval()
            g = {s: ring.starts[torch.randint(len(ring.starts), (N,), device=dev)] for s in ("red", "blue")}
            r_d = SIZE * (0.75 + 0.85 * torch.rand(N, device=dev))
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

            on_r = lang.write(move_lang.commands(m, g["red"], lk["G"]))
            z_b = lang.write(move_lang.commands(m, g["blue"], lk["G"]))
            blue = Driver(opp_net, ring, "blue", lang, z_b,
                          hint_of(m, ring.graph["track"], g["blue"], opp_net.k) if isinstance(opp_net, Pilot) else None,
                          delay=5, sample=False)
            m_prev = torch.full((N,), guard_id, dtype=torch.long, device=dev)
            hold_left = torch.zeros(N, dtype=torch.long, device=dev)
            plan_off = torch.zeros(N, dtype=torch.long, device=dev)
            plan_r = None
            S_h, O_h, Z_h, MP_h, o_buf_50, pred_buf = [], [], [], [], [], []
            o_prev_10 = None
            reflex_left = torch.zeros(N, dtype=torch.long, device=dev)
            reflex_cd = torch.zeros(N, dtype=torch.long, device=dev)
            reflex_plan = None
            reflex_sub = torch.zeros(N, dtype=torch.long, device=dev)
            dodge_clean = torch.zeros(N, dtype=torch.bool, device=dev)
            had_close_whiff = torch.zeros(N, dtype=torch.bool, device=dev)
            head_at_fire = torch.zeros(N, 3, device=dev)
            miss_cnt = 0.0
            alive = torch.ones(N, dtype=torch.bool, device=dev)
            tot_r, tot_b, head_b = torch.zeros(N, device=dev), torch.zeros(N, device=dev), torch.zeros(N, device=dev)
            act_cnt = torch.zeros(len(reflex_moves), device=dev)
            gate_cnt = 0.0
            steady = Steady(ring)
            drawn_foe = None

            # Store 50 Hz trajectories for PPO (only masked on gated decision ticks!)
            ON_L, SUR_L, TF_L, ZN_L, ACT_L, LP_L, VAL_L, REW_L, GATE_L = [], [], [], [], [], [], [], [], []

            for t in range(T):
                sf, of = feel(ring, "red")
                o_buf_50.append(of)
                of_del = o_buf_50[max(0, len(o_buf_50) - 1 - a.delay)]

                # Layer 2 Planner tick every EXEC=5 (0.10 s)
                if t % EXEC == 0:
                    o_in_10 = of if o_prev_10 is None else o_prev_10
                    o_prev_10 = of
                    S_h.append(sf), O_h.append(o_in_10), Z_h.append(on_r), MP_h.append(m_prev)
                    sl = slice(max(0, len(S_h) - W), None)
                    St, Ot, Zt, MPt = (torch.stack(h[sl], 1) for h in (S_h, O_h, Z_h, MP_h))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        x_e = pnet.encode(St, Ot, Zt, MPt)
                        lm = pnet.head_m(x_e[:, -1])
                        o_hat_02 = pnet.head_o(x_e[:, -1])[:, :pck["do"]]
                    pred_buf.append(o_hat_02.float())
                    decide = (hold_left == 0) & (reflex_left == 0)
                    if decide.any() or plan_r is None:
                        lm_f = lm.float()
                        m_samp = torch.multinomial(F.softmax(lm_f / a.tau, dim=-1), 1).squeeze(-1)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            mu_u = pnet.predict_u(x_e[:, -1], m_samp)
                        mu_u = mu_u.float().clamp(-a.u_clip, a.u_clip)
                        mp_s, lp_s = sk.p(on_r, m_samp)
                        plan_new = sk.chunk(on_r, m_samp, mp_s + lp_s.exp() * mu_u)
                        if plan_r is None:
                            plan_r = plan_new
                            decide = torch.ones(N, dtype=torch.bool, device=dev)
                        else:
                            plan_r = torch.where(decide[:, None, None], plan_new, plan_r)
                        plan_off = torch.where(decide, torch.zeros_like(plan_off), plan_off + EXEC)
                        m_prev = torch.where(decide, m_samp, m_prev)
                        dur = torch.where(is_strike[m_samp], torch.full_like(hold_left, strike_hold), torch.ones_like(hold_left))
                        hold_left = torch.where(decide, dur, hold_left)
                    else:
                        plan_off = plan_off + EXEC
                    hold_left = (hold_left - 1).clamp(min=0)

                # Layer 3 Reflex evaluation every 50 Hz tick (0.02 s) with 0.04 s delay
                o_norm = pnet.no(of_del)
                # Compare delayed actual opponent view against what planner predicted 0.20 s ago (2 planner ticks back)
                o_pred = pred_buf[max(0, len(pred_buf) - 3)] if len(pred_buf) >= 3 else o_norm
                surprise = o_norm - o_pred
                in_threat, t_feat, _ = threat_features(of_del, tight=a.miss_only)
                can_fire = alive & in_threat & (reflex_left == 0) & (reflex_cd == 0)

                logits_r, val_r = rnet(o_norm, surprise, t_feat, on_r)
                dist_r = torch.distributions.Categorical(logits=logits_r)
                act_r = dist_r.sample()
                lp_r = dist_r.log_prob(act_r)

                fire = can_fire & (act_r > 0)
                if fire.any():
                    d_mid = dodge_act_ids[act_r]
                    mp_d, _ = sk.p(on_r, d_mid)
                    d_plan = sk.chunk(on_r, d_mid, mp_d)
                    if reflex_plan is None:
                        reflex_plan = d_plan
                    else:
                        reflex_plan = torch.where(fire[:, None, None], d_plan, reflex_plan)
                    reflex_left = torch.where(fire, torch.full_like(reflex_left, a.dodge_ticks), reflex_left)
                    reflex_sub = torch.where(fire, torch.zeros_like(reflex_sub), reflex_sub)
                    reflex_cd = torch.where(fire, torch.full_like(reflex_cd, a.dodge_ticks + a.cooldown), reflex_cd)
                    hold_left = torch.where(fire, torch.zeros_like(hold_left), hold_left)  # let planner counter right after dodge!
                    m_prev = torch.where(fire, d_mid, m_prev)
                    dodge_clean = torch.where(fire, torch.ones_like(dodge_clean), dodge_clean)
                    had_close_whiff = torch.where(fire, torch.zeros_like(had_close_whiff), had_close_whiff)
                    pw_f, Rw_f = ring.world("red")[:2]
                    head_f = pw_f + 0.6 * SIZE * Rw_f[:, :, 2]
                    head_at_fire = torch.where(fire[:, None], head_f, head_at_fire)
                if can_fire.any():
                    act_cnt.index_add_(0, act_r[can_fire], torch.ones(int(can_fire.sum().item()), device=dev))
                    gate_cnt += float(can_fire.sum().item())

                # Pick active command: Reflex override when active, else Layer 2 Planner chunk
                idx_p = (plan_off + (t % EXEC)).clamp(max=plan_r.shape[1] - 1)
                on_plan = plan_r[ids, idx_p]
                in_ref = reflex_left > 0
                if reflex_plan is not None and in_ref.any():
                    idx_r = reflex_sub.clamp(max=reflex_plan.shape[1] - 1)
                    on_r = torch.where(in_ref[:, None], reflex_plan[ids, idx_r], on_plan)
                    reflex_sub = torch.where(in_ref, reflex_sub + 1, reflex_sub)
                else:
                    on_r = on_plan

                ring.command["red"] = lang.read(on_r)
                if t % 100 == 0:
                    kk = torch.randint(5, (N,), device=dev)
                    drawn_foe = torch.stack(((kk == 1) | (kk == 2), kk >= 3, kk < 0, kk < 0), -1).float()
                blue.cmd = drawn_foe
                blue.step()
                ring.contacts = []
                ring.tick()
                steady.see(("red",))

                r_t = -a.cost * fire.float()
                took_w = torch.zeros(N, device=dev)
                if ring.contacts:
                    call = torch.cat(ring.contacts)
                    call = call[striker[call[:, 6].long()] & (zone_w[call[:, 3].long()] > 0)]
                    if len(call):
                        scale = ((call[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * call[:, 0]
                        w_z = zone_w[call[:, 3].long()]
                        c_hit = call[call[:, 5] == 1]
                        if len(c_hit):
                            s_hit = scale[call[:, 5] == 1]
                            tot_r.index_add_(0, c_hit[:, 4].long(), s_hit)
                            r_t.index_add_(0, c_hit[:, 4].long(), 0.25 * s_hit)  # reward counter-hits after dodge!
                        c_tok = call[call[:, 5] == 0]
                        if len(c_tok):
                            s_tok = scale[call[:, 5] == 0]
                            w_tok = w_z[call[:, 5] == 0]
                            tot_b.index_add_(0, c_tok[:, 4].long(), s_tok)
                            head_b.index_add_(0, c_tok[:, 4].long(), s_tok * head_mask[c_tok[:, 3].long()].float())
                            took_w.index_add_(0, c_tok[:, 4].long(), s_tok * w_tok)
                            r_t.index_add_(0, c_tok[:, 4].long(), -1.0 * s_tok * w_tok)

                pw, Rw = ring.world("red")[:2]
                if a.miss_only and (reflex_left > 0).any():
                    head_now = pw + 0.6 * SIZE * Rw[:, :, 2]
                    bp_r, bv_r = ring.limbs_now("blue")
                    fast_f = bv_r[:, :2].norm(dim=-1).amax(-1) > 1.5
                    d_old = (bp_r[:, :2] - head_at_fire[:, None]).norm(dim=-1).amin(-1)
                    d_new = (bp_r[:, :2] - head_now[:, None]).norm(dim=-1).amin(-1)
                    had_close_whiff |= (reflex_left > 0) & fast_f & (d_old < 0.36 * SIZE) & (d_new > d_old + 0.06 * SIZE)
                dodge_clean = dodge_clean & (took_w == 0)
                finished_dodge = (reflex_left == 1) & dodge_clean & (had_close_whiff if a.miss_only else True)
                miss_cnt += float(finished_dodge.sum().item())
                r_t = r_t + a.dodge_bonus * finished_dodge.float()
                reflex_left = (reflex_left - 1).clamp(min=0)
                reflex_cd = (reflex_cd - 1).clamp(min=0)

                lean_deg = torch.rad2deg(torch.acos(Rw[:, 2, 2].clamp(-1, 1)))
                r_t = r_t - 0.01 * (lean_deg - 16.0).clamp(min=0.0) / 10.0
                fell = alive & (pw[:, 2] < 0.4 * SIZE)
                r_t = torch.where(fell, r_t - 10.0, r_t)
                r_t = r_t * alive.float()
                alive = alive & ~fell

                ON_L.append(o_norm), SUR_L.append(surprise), TF_L.append(t_feat), ZN_L.append(on_r)
                ACT_L.append(act_r), LP_L.append(lp_r), VAL_L.append(val_r * alive.float()), REW_L.append(r_t), GATE_L.append(can_fire)
            ring.command.clear()

            ON_s = torch.stack(ON_L, 1)
            SUR_s = torch.stack(SUR_L, 1)
            TF_s = torch.stack(TF_L, 1)
            ZN_s = torch.stack(ZN_L, 1)
            ACT_s = torch.stack(ACT_L, 1)
            LP_s = torch.stack(LP_L, 1)
            V_s = torch.stack(VAL_L, 1)
            R_s = torch.stack(REW_L, 1)
            G_s = torch.stack(GATE_L, 1)

            # Short-horizon GAE at 50 Hz (gamma=0.96 -> ~0.5 s horizon covering dodge + immediate counter)
            adv = torch.zeros_like(R_s)
            last = torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nv = V_s[:, t + 1] if t + 1 < T else torch.zeros(N, device=dev)
                last = R_s[:, t] + 0.96 * nv - V_s[:, t] + 0.96 * 0.92 * last
                adv[:, t] = last
            ret = adv + V_s

        # PPO update on gated ticks (flatten only gated ticks for fast, clean credit assignment)
        g_idx = G_s.nonzero(as_tuple=False)
        if len(g_idx) >= 64:
            bi, ti = g_idx[:, 0], g_idx[:, 1]
            on_g, sur_g, tf_g, zn_g = ON_s[bi, ti], SUR_s[bi, ti], TF_s[bi, ti], ZN_s[bi, ti]
            act_g, lp_g, ret_g, adv_g = ACT_s[bi, ti], LP_s[bi, ti], ret[bi, ti], adv[bi, ti]
            adv_g = (adv_g - adv_g.mean()) / (adv_g.std() + 1e-6)
            rnet.train()
            M = len(act_g)
            bs = min(2048, max(256, M // 4))
            for _ in range(4):
                perm = torch.randperm(M, device=dev)
                stop = False
                for st_i in range(0, M, bs):
                    sl = perm[st_i:st_i + bs]
                    logits, val = rnet(on_g[sl], sur_g[sl], tf_g[sl], zn_g[sl])
                    dist = torch.distributions.Categorical(logits=logits)
                    nlp = dist.log_prob(act_g[sl])
                    akl = (lp_g[sl] - nlp).mean()
                    if akl.item() > 0.03:
                        stop = True
                        break
                    rat = (nlp - lp_g[sl]).clamp(-10, 10).exp()
                    pg = -torch.minimum(rat * adv_g[sl], rat.clamp(0.8, 1.2) * adv_g[sl]).mean()
                    vf = 0.25 * (val - ret_g[sl]).square().mean()
                    ent = dist.entropy().mean()
                    loss = pg + vf - 0.01 * ent
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(rnet.parameters(), 1.0)
                    opt.step()
                if stop:
                    break

        if it % 10 == 0 or it == a.iters - 1:
            mix = (act_cnt / act_cnt.sum().clamp(min=1)).cpu().tolist()
            fires = act_cnt[1:].sum().item()
            st = steady.report()
            print(json.dumps({
                "it": it, "min": round((time.time() - t0) / 60, 1), "opp": opp_name,
                "landed": round(tot_r.mean().item(), 1), "taken": round(tot_b.mean().item(), 1),
                "head_taken": round(head_b.mean().item(), 1), "stand": round(alive.float().mean().item(), 3),
                "gate_pct": round(gate_cnt / (N * T), 3), "fire_pct": round(fires / (N * T), 4),
                "fires_per_bout": round(fires / N, 2), "clean_misses_per_bout": round(miss_cnt / N, 2),
                "mix": {reflex_moves[i]: round(mix[i], 3) for i in range(len(reflex_moves))},
                "lean": st["lean_deg"], "jerk": st["joint_jerk_rad_s2"],
            }), flush=True)

        if (it + 1) % 40 == 0 or it == a.iters - 1:
            torch.save({"net": rnet.state_dict(), "do": pck["do"], "dz": Z, "h1": rnet.h1, "h2": rnet.h2,
                        "moves": list(reflex_moves), "delay": a.delay, "dodge_ticks": a.dodge_ticks, "cooldown": a.cooldown,
                        "fire_thresh": a.fire_thresh, "tight_gate": a.miss_only, "planner": a.planner, "skill": sk_path, "it": it + 1}, a.out)
    print("saved", a.out, flush=True)
