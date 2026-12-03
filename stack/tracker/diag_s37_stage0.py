"""Session 37 Stage 0 Forensic Probes (~3 min on the training machine):
  0A. Safe tracker duck depth on h2_v2d_ar18: bucket real duck_weave clips by head drop
      (12-18, 18-24, 24-30, 30-38, >38 cm), execute on h2_v2d_ar18 -> immediate transition
      to cross_head / circle_left / bounce_guard; measure stand %, jerk, lean, recovery.
  0B. Zero-RL mu_u suppression & strike-interruptible move_hold=2 probe on frozen sp_v31a_s0
      and sp_v36a_mh3 vs v15b_h2v1: isolate whether zeroing mu_u on dodges/footwork restores
      skill_v4's +14-18 cm live slips & circling with zero RL.
  0C. Zero-RL left-hand cutoff probe on frozen sp_v31a_s0: compare default jab_hold=2 vs
      jab_hold=3 vs jab_skip=4 on left_arm_share, landed/taken/net, jerk, flat_feet.
"""
import argparse
import json
import re

import numpy as np
import torch
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Steady, feel
from diag_s36_layer_audit import place_side
from label_moves import H, MOVES, MOVE_ID, PUNCH_IDS, label_motion_lib
from planner_panel import MOVE_HOLD_NAMES, PlannerDriver
from planner_pretrain import load_planner
from ring import CLOSE_LO, FALL_Z, SIZE, STRIKE_V, STRIKER, Ring, _heading, _wrap, _yaw
from skill_vocab import EXEC, load_skill_vocab


class FlexPlannerDriver(PlannerDriver):
    """Test harness extending PlannerDriver with optional u_zero_nonstrike & strike-interruptible move_hold."""

    def __init__(self, *args, u_zero_mh: bool = False, strike_interrupt: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.u_zero_mh = u_zero_mh
        self.strike_interrupt = strike_interrupt

    @torch.no_grad()
    def step(self):
        sf_now, of_now = feel(self.ring, self.side)
        self.o_buf_50.append(of_now)
        if self.sub >= EXEC:
            self.o_buf.append(of_now)
            o_in = self.o_buf[max(0, len(self.o_buf) - 1 - self.delay)]
            self.S.append(sf_now); self.O.append(o_in); self.Z.append(self.on); self.MP.append(self.m_prev)
            sl = slice(max(0, len(self.S) - self.W), None)
            St, Ot, Zt, MPt = (torch.stack(h[sl], 1) for h in (self.S, self.O, self.Z, self.MP))
            in_mh_hold = (self.hold_left > 0) & self.is_move_hold[self.m_prev]
            decide = (self.hold_left == 0) & (self.r_left == 0)
            need_eval = decide.any() or (self.strike_interrupt and in_mh_hold.any()) or self.plan is None
            if need_eval:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    x = self.net.encode(St, Ot, Zt, MPt)
                    lm = self.net.head_m(x[:, -1])
                lm = lm.float()
                m_cur = torch.multinomial(F.softmax(lm / self.tau, dim=-1), 1).squeeze(-1) if (self.sample and self.tau > 0) else lm.argmax(-1)
                if self.strike_interrupt:
                    # Allow an incoming strike decision to interrupt an active dodge/footwork hold cleanly!
                    decide = decide | (in_mh_hold & self.is_strike[m_cur])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    mu_u = self.net.predict_u(x[:, -1], m_cur)
                mu_u = mu_u.float().clamp(-self.u_clip, self.u_clip)
                if self.u_zero_mh:
                    mu_u = torch.where(self.is_move_hold[m_cur][:, None], torch.zeros_like(mu_u), mu_u)
                mp, lp = self.sk.p(self.on, m_cur)
                plan_new = self.sk.chunk(self.on, m_cur, mp + lp.exp() * mu_u)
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
                self.move_cnt.index_add_(0, m_cur[decide], torch.ones(int(decide.sum().item()), device=m_cur.device))
            else:
                self.plan_off = self.plan_off + EXEC
            self.hold_left = (self.hold_left - 1).clamp(min=0)
            self.sub = 0
        idx_t = (self.plan_off + self.sub).clamp(max=self.plan.shape[1] - 1)
        self.on = self.plan[self._env_ids, idx_t]
        self.sub += 1
        self.ring.command[self.side] = self.lang.read(self.on)


@torch.no_grad()
def eval_h2h_variant(ring, lang, zs, pnet, pck, sk, sck, foe_net, foe_ck, foe_sk, foe_sck, head_idx,
                     move_hold=None, u_zero_mh=False, strike_interrupt=False, jab_hold_ov=None, jab_skip_ov=None):
    N, dev = ring.N, ring.dev
    am = list(sck["active_moves"])
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone = torch.tensor([bool(re.search("head|d435|mid360|torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)
    left_p = torch.tensor(["left" in x for x in parts], device=dev)

    torch.manual_seed(0)
    gr = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    gb = ring.starts[torch.randint(len(ring.starts), (N,), device=dev)]
    place_side(ring, "red", gr, -0.5, 0.0)
    place_side(ring, "blue", gb, 0.5, 3.14159)
    ring.seen.clear(); ring.sim.forward(); ring.fresh[:] = True

    red = FlexPlannerDriver(pnet, pck, sk, sck, ring, "red", lang, zs[gr], delay=1, tau=0.85, u_clip=1.8, sample=True,
                            move_hold=move_hold, u_zero_mh=u_zero_mh, strike_interrupt=strike_interrupt)
    if jab_hold_ov is not None:
        red.jab_hold = jab_hold_ov
    if jab_skip_ov is not None:
        red.jab_skip = jab_skip_ov
    blue = PlannerDriver(foe_net, foe_ck, foe_sk, foe_sck, ring, "blue", lang, zs[gb], delay=1, tau=0.85, u_clip=1.8, sample=True)

    steady = Steady(ring)
    land_r, land_l, taken_r = torch.zeros(N, device=dev), torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    down_r = torch.zeros(N, dtype=torch.bool, device=dev)
    M_l, H_l, P_l, R_l, PB_l = [], [], [], [], []
    for _ in range(450):
        red.step(); blue.step()
        ring.contacts = []
        ring.tick()
        steady.see(("red",))
        p, R = ring.world("red")[:2]
        pb = ring.world("blue")[0]
        down_r |= p[:, 2] < FALL_Z * SIZE
        M_l.append(red.m_prev.clone()); H_l.append(ring.scene["red"].data.body_link_pos_w[:, head_idx].clone())
        P_l.append(p.clone()); R_l.append(R.clone()); PB_l.append(pb.clone())
        if ring.contacts:
            c = torch.cat(ring.contacts)
            c = c[striker[c[:, 6].long()] & zone[c[:, 3].long()]]
            if len(c):
                sc = ((c[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * c[:, 0]
                hr = c[:, 5] == 1
                if hr.any():
                    land_r.index_add_(0, c[hr, 4].long(), sc[hr])
                    hl = hr & left_p[c[:, 6].long()]
                    if hl.any():
                        land_l.index_add_(0, c[hl, 4].long(), sc[hl])
                hb = c[:, 5] == 0
                if hb.any():
                    taken_r.index_add_(0, c[hb, 4].long(), sc[hb])
    ring.command.clear()
    st = steady.report()
    M_t, H_t, P_t, R_t, PB_t = torch.stack(M_l, 1), torch.stack(H_l, 1), torch.stack(P_l, 1), torch.stack(R_l, 1), torch.stack(PB_l, 1)
    ang = torch.atan2(P_t[:, :, 1] - PB_t[:, :, 1], P_t[:, :, 0] - PB_t[:, :, 0])
    d_ang_net = torch.rad2deg(_wrap(ang[:, -1] - ang[:, 0]).abs()).median().item()

    res = {
        "landed": round(float(land_r.mean()), 2), "taken": round(float(taken_r.mean()), 2),
        "net": round(float((land_r - taken_r).mean()), 2),
        "left_share": round(float(land_l.sum() / land_r.sum().clamp(min=1e-4)), 3),
        "down": round(float(down_r.float().mean()), 3),
        "jerk": round(st["joint_jerk_rad_s2"], 2), "flat": round(st["both_feet_planted"], 3),
        "lean": round(st["lean_deg"], 2), "orbit_net_deg": round(float(d_ang_net), 1),
    }
    for nm in ("slip_left", "slip_right", "circle_left", "circle_right"):
        ai = am.index(nm)
        is_m = M_t == ai
        starts = is_m & torch.cat((torch.ones(N, 1, dtype=torch.bool, device=dev), ~is_m[:, :-1]), 1)
        dys, durs = [], []
        for bi in range(N):
            for ts in starts[bi].nonzero(as_tuple=False).squeeze(-1).tolist():
                if ts + 20 >= 450: continue
                te = ts
                while te < 450 and M_t[bi, te].item() == ai: te += 1
                durs.append((te - ts) * 20.0)
                Ht = _yaw(_heading(R_t[bi, ts:ts+1])).transpose(-1, -2)
                if nm.startswith("circle"):
                    pr = mv3(Ht, P_t[bi, ts:min(ts+20, 450)] - P_t[bi, ts:ts+1])
                    dys.append(float(pr[:, 1].max().item() * 100) if nm == "circle_left" else float(pr[:, 1].min().item() * 100))
                else:
                    hr = mv3(Ht, H_t[bi, ts:min(ts+20, 450)] - H_t[bi, ts:ts+1])
                    dys.append(float(hr[:, 1].max().item() * 100) if nm == "slip_left" else float(hr[:, 1].min().item() * 100))
        res[nm] = {"ep": len(dys), "dur": round(float(np.median(durs)), 0) if durs else 0.0, "dy_cm": round(float(np.median(dys)), 1) if dys else 0.0}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="logs/h2_v2d_ar18/ckpt_002500.pt")
    ap.add_argument("--ckpt_foe", default="logs/h2_v1/ckpt_008000.pt")
    ap.add_argument("--motion_dir", default="data/box_h2")
    ap.add_argument("--lang", default="logs/move_v1.pt")
    ap.add_argument("--n", type=int, default=128)
    a = ap.parse_args()

    dev, N = "cuda:0", a.n
    ring = Ring(N, a.ckpt, a.motion_dir, dev, ckpt_blue=a.ckpt_foe)
    lang, lk = move_lang.load(a.lang, dev)
    sk, sck = load_skill_vocab("logs/skill_v4.pt", dev)
    am = list(sck["active_moves"])
    m = ring.motion
    ring.reset = lambda i: None
    bn = [x.split("/")[-1] for x in ring.scene["red"].body_names]
    head_idx = bn.index(next(b for b in bn if b in ("head_yaw_link", "head_link")))

    with torch.no_grad():
        allf = torch.arange(m.root_p.shape[0], device=dev)
        zs = F.normalize(lk["clip_z"].to(dev), dim=-1)
        raw_labels = label_motion_lib(m, ring.limbs, h=H, extended=False)
        left = m.clip_end[m.clip_id] - allf
        cstart = m.clip_start[m.clip_id]
        prev5 = torch.maximum(allf - 5, cstart)
        valid = (left > H + 25) & (raw_labels >= 0) & (m.root_p[:, 2] > 0.65 * SIZE)
        is_onset = (raw_labels >= 0) & (raw_labels != raw_labels[prev5])
        ar_h = torch.arange(H + 1, device=dev)

        # ---- PART 0A: SAFE TRACKER DUCK DEPTH ON h2_v2d_ar18 ----
        duck_id = MOVE_ID["duck_weave"]
        dp = allf[valid & (raw_labels == duck_id) & is_onset]
        win = dp[:, None] + ar_h[None, :]
        rp, rR = m.root_p[win], m.root_R[win]
        hw = rp + 0.635 * rR[:, :, :, 2]
        h_drop_cm = (hw[:, 0:1, 2] - hw[:, :, 2]).amax(1) * 100.0
        guard_id = am.index("bounce_guard")
        cross_id = am.index("cross_head")
        gm = torch.full((N,), guard_id, dtype=torch.long, device=dev)
        cm = torch.full((N,), cross_id, dtype=torch.long, device=dev)
        g_pool = allf[valid & (raw_labels == MOVE_ID["bounce_guard"])]
        g_bg = g_pool[:N]

        duck_buckets = {}
        for lo, hi_b in ((12, 18), (18, 24), (24, 30), (30, 38), (38, 60)):
            sel = dp[(h_drop_cm >= lo) & (h_drop_cm < hi_b)]
            if len(sel) < 16:
                duck_buckets[f"{lo}_{hi_b}cm"] = {"count": int(len(sel))}
                continue
            torch.manual_seed(0)
            g_d = sel[torch.randint(len(sel), (N,), device=dev)]
            place_side(ring, "red", g_d, -4.0); place_side(ring, "blue", g_bg, 4.0)
            ring.seen.clear(); ring.sim.forward(); ring.fresh[:] = True
            up = torch.ones(N, dtype=torch.bool, device=dev)
            st = Steady(ring)
            h_start = ring.scene["red"].data.body_link_pos_w[:, head_idx, 2].clone()
            h_min = h_start.clone()
            # 20 ticks real move_v1 duck -> 15 ticks cross_head counter -> 20 ticks bounce_guard recovery!
            on = zs[g_d].clone()
            pl_c = pl_g = None
            for t in range(55):
                if t < 20:
                    on = zs[g_d + t]
                elif t < 35:
                    if pl_c is None:
                        mp_c, _ = sk.p(on, cm); pl_c = sk.chunk(on, cm, mp_c)
                    on = pl_c[:, min(t - 20, H - 1)]
                else:
                    if pl_g is None:
                        mp_g, _ = sk.p(on, gm); pl_g = sk.chunk(on, gm, mp_g)
                    on = pl_g[:, min(t - 35, H - 1)]
                ring.command["red"] = lang.read(on); ring.command["blue"] = lang.read(zs[g_bg])
                ring.tick(); st.see(("red",))
                p_r = ring.world("red")[0]
                up &= p_r[:, 2] > FALL_Z * SIZE
                h_min = torch.minimum(h_min, ring.scene["red"].data.body_link_pos_w[:, head_idx, 2])
            ring.command.clear()
            rep = st.report()
            duck_buckets[f"{lo}_{hi_b}cm"] = {
                "count": int(len(sel)),
                "actual_drop_med_cm": round(float(((h_start - h_min) * 100.0).median()), 1),
                "stand_after_counter": round(float(up.float().mean()), 3),
                "jerk": round(rep["joint_jerk_rad_s2"], 1),
                "lean": round(rep["lean_deg"], 1),
                "planted": round(rep["both_feet_planted"], 3),
            }
        print("PART0A_TRACKER_DUCK_DEPTH:", json.dumps(duck_buckets), flush=True)

        # ---- PART 0B & 0C: ZERO-RL mu_u, MOVE_HOLD, & LEFT-HAND JAB PROBES ----
        foe_net, foe_ck = load_planner("logs/planner_sp_v15b_jerk28w2.pt", dev)
        foe_sk, foe_sck = load_skill_vocab(foe_ck["skill"], dev)
        s0_net, s0_ck = load_planner("logs/planner_sp_v31a_h2v2d_v15b.pt", dev)
        m3_net, m3_ck = load_planner("logs/planner_sp_v36a_mh3.pt", dev)

        probes = [
            ("s0_base_mh1",          s0_net, s0_ck, 1, False, False, None, None),
            ("s0_u0mh_mh1",          s0_net, s0_ck, 1, True,  False, None, None),
            ("s0_mh2_int",           s0_net, s0_ck, 2, False, True,  None, None),
            ("s0_u0mh_mh2_int",      s0_net, s0_ck, 2, True,  True,  None, None),
            ("s0_u0mh_mh3_int",      s0_net, s0_ck, 3, True,  True,  None, None),
            ("m3_base_mh3",          m3_net, m3_ck, 3, False, False, None, None),
            ("m3_u0mh_mh3",          m3_net, m3_ck, 3, True,  False, None, None),
            ("m3_u0mh_mh2_int",      m3_net, m3_ck, 2, True,  True,  None, None),
            ("s0_jab_hold3",         s0_net, s0_ck, 1, False, False, 3,    0),
            ("s0_jab_skip4",         s0_net, s0_ck, 1, False, False, 2,    4),
        ]
        res_b = {}
        for nm, pnet, pck, mh, uz, si, jh, js in probes:
            res_b[nm] = eval_h2h_variant(ring, lang, zs, pnet, pck, sk, sck, foe_net, foe_ck, foe_sk, foe_sck, head_idx,
                                         move_hold=mh, u_zero_mh=uz, strike_interrupt=si, jab_hold_ov=jh, jab_skip_ov=js)
            print(f"PROBE_{nm}:", json.dumps(res_b[nm]), flush=True)
        print("READY_S37_STAGE0", flush=True)


if __name__ == "__main__":
    main()
