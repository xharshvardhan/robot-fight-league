"""Experiment 3: 10 Hz Predictive Imitation Planner over the Named Move Book (skill_v1.pt).

Collects paired DuoBox sparring trajectories (SEE=1, VIEW=140 world-fixed, 0.1 s visual delay),
trains a 6-layer d=256 causal transformer to predict:
  - logits_m [V]: move token distribution (inv_sqrt class-weighted CE)
  - mu_u [DU]: normalized style code nudge toward the clip's posterior
  - pred_o [2*Do]: opponent state +0.2 s and +0.4 s ahead (normalized)
  - logits_m_opp [V]: opponent's current move token
Evaluates 9 s held-out two-fighter bouts (normal vs --blind), writes --log .npz for eyes/notation.py
and --film .mp4 for eyes/coach.py.

  PYTHONPATH=src:tools_s ROBOT=h2 SEE=1 VIEW=140 MUJOCO_GL=egl python tools_s/planner_pretrain.py \
      --ckpt logs/h2_v1/ckpt_008000.pt --motion_dir data/box_h2 --lang logs/move_v1.pt \
      --skill logs/skill_v1.pt --window 60 --epochs 150 --lr 3e-4 --tau 0.8 \
      --out logs/planner_pre_v1.pt --film ~/planner_pre_v1.mp4 --log ~/planner_pre_v1.npz
"""
import argparse
import json
import math
import re
import subprocess
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Block, Norm, Steady, feel, mates
from label_moves import MOVE_ID, MOVE_ID_22, label_motion_lib
from move_lang import Z
from ring import CLOSE_LO, FALL_Z, HEALTH, SIDES, SIZE, STRIKE_V, STRIKER, Ring, _heading
from skill_vocab import DU, EXEC, H, load_skill_vocab


class Planner(nn.Module):
    def __init__(self, ds: int, do: int, v: int, dz: int = Z, du: int = DU, d: int = 256, layers: int = 6, heads: int = 8, ticks: int = 60, dropout: float = 0.0):
        super().__init__()
        self.ds, self.do, self.v, self.dz, self.du, self.ticks = ds, do, v, dz, du, ticks
        self.ns, self.no = Norm(ds), Norm(do)
        self.es, self.eo, self.ez, self.em = nn.Linear(ds, d), nn.Linear(do, d), nn.Linear(dz, d), nn.Linear(v, d)
        self.pos = nn.Parameter(torch.zeros(ticks, d))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.out = nn.LayerNorm(d)
        self.head_m = nn.Linear(d, v)
        self.head_u = nn.Sequential(nn.Linear(d + v, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, du))
        self.head_o = nn.Linear(d, 2 * do)
        self.head_opp = nn.Linear(d, v)
        self.head_v = nn.Linear(d, 1)
        nn.init.zeros_(self.head_v.weight)
        nn.init.zeros_(self.head_v.bias)

    def encode(self, s: torch.Tensor, o: torch.Tensor, z: torch.Tensor, m_prev: torch.Tensor, blind: bool = False):
        T = s.shape[1]
        eo = self.eo(self.no(o))
        mp = F.one_hot(m_prev.clamp(min=0, max=self.v - 1).long(), self.v).float() if m_prev.dim() == 2 else m_prev.float()
        x = self.drop(self.es(self.ns(s)) + (torch.zeros_like(eo) if blind else eo) + self.ez(z) + self.em(mp) + self.pos[:T])
        for b in self.blocks:
            x = self.drop(b(x))
        return self.out(x)

    def predict_u(self, x: torch.Tensor, m_cur: torch.Tensor) -> torch.Tensor:
        mh = F.one_hot(m_cur.clamp(min=0, max=self.v - 1).long(), self.v).float()
        return self.head_u(torch.cat((x, mh), -1))

    def forward(self, s: torch.Tensor, o: torch.Tensor, z: torch.Tensor, m_prev: torch.Tensor, m_cur: torch.Tensor = None, blind: bool = False):
        x = self.encode(s, o, z, m_prev, blind=blind)
        lm = self.head_m(x)
        mc = lm.argmax(-1) if m_cur is None else m_cur
        mu_u = self.predict_u(x, mc)
        return lm, mu_u, self.head_o(x), self.head_opp(x), self.head_v(x).squeeze(-1)


def load_planner(path: str, dev: str):
    ck = torch.load(path, map_location=dev)
    net = Planner(ck["ds"], ck["do"], len(ck["active_moves"]), d=ck.get("width", 256), layers=ck.get("layers", 6), ticks=ck["window"], dropout=ck.get("dropout", 0.0)).to(dev)
    net.load_state_dict(ck["net"])
    net.eval()
    return net, ck


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--motion_dir", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--skill", required=True)
    ap.add_argument("--window", type=int, default=60, help="10 Hz context ticks (60 = 6 s)")
    ap.add_argument("--rollouts", type=int, default=16, help="paired rollout batches for dataset collection")
    ap.add_argument("--val_rollouts", type=int, default=2, help="held-out paired rollout batches for validation")
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--save_best", action="store_true", help="keep lowest-val-loss checkpoint instead of final overfit epoch")
    ap.add_argument("--u_clip", type=float, default=2.5, help="clamp predicted style code mu_u in spreads during eval")
    ap.add_argument("--tau", type=float, default=0.8)
    ap.add_argument("--tau_sweep", default="", help="comma-separated extra taus to evaluate (no filming), e.g. 1.0,1.15")
    ap.add_argument("--jostle", type=float, default=0.06)
    ap.add_argument("--eval_bouts", type=int, default=64)
    ap.add_argument("--eval_seconds", type=float, default=9.0)
    ap.add_argument("--out", default="logs/planner_pre_v1.pt")
    ap.add_argument("--film", default="")
    ap.add_argument("--log", default="")
    a = ap.parse_args()

    dev, N, W = "cuda:0", a.envs, a.window
    ring = Ring(N, a.ckpt, a.motion_dir, dev)
    lang, lk = move_lang.load(a.lang, dev)
    sk, sck = load_skill_vocab(a.skill, dev)
    active_moves = sck["active_moves"]
    V = len(active_moves)
    guard_id = active_moves.index("bounce_guard") if "bounce_guard" in active_moves else 0
    m = ring.motion
    ring.reset = lambda i: None
    ids = torch.arange(N, device=dev)

    with torch.no_grad():
        allf = torch.arange(m.root_p.shape[0], device=dev)
        zs = torch.cat([lang.write(move_lang.commands(m, x, lk["G"])) for x in allf.split(8192)])
        use_ext = bool(sck.get("extended", False))
        mid_map = MOVE_ID_22 if use_ext else MOVE_ID
        raw_lab = label_motion_lib(m, ring.limbs, h=H, extended=use_ext)
        raw_to_act = torch.full((len(mid_map),), -1, dtype=torch.long, device=dev)
        for ai, nm in enumerate(active_moves):
            raw_to_act[mid_map[nm]] = ai
        act_lab = torch.where(raw_lab >= 0, raw_to_act[raw_lab.clamp(min=0)], torch.full_like(raw_lab, -1))
        mate = mates(m)

    need_frames = (W + 4) * EXEC + H + 5
    left = m.clip_end[m.clip_id] - allf
    has_mate = mate >= 0
    mate_safe = mate.clamp(min=0)
    pair_id = torch.minimum(m.clip_id, m.clip_id[mate_safe])
    held = (pair_id % 10) == 0  # hold out both partners of a sparring pair together (no partner leakage)
    pair_ok = has_mate & (left > need_frames) & (left[mate_safe] > need_frames) & (m.root_p[:, 2] > 0.65 * SIZE) & (m.root_p[mate_safe, 2] > 0.65 * SIZE)
    duo_train = allf[pair_ok & ~held]
    duo_held = allf[pair_ok & held]
    print(json.dumps({"active_moves": active_moves, "duo_train_starts": len(duo_train), "duo_held_starts": len(duo_held)}), flush=True)

    def place_n(side, env_ids, g, xy, heading):
        ring._anchor(side, env_ids, g, xy, heading)
        Y, o = ring.Y[side][env_ids], ring.o[side][env_ids]
        p, R, v, w, q, qd = m.ref_state(g)
        e = ring.scene[side]
        e.write_root_link_pose_to_sim(torch.cat((mv3(Y, p) + o, mat_to_quat(Y @ R)), -1), env_ids=env_ids)
        e.write_root_link_velocity_to_sim(torch.cat((mv3(Y, v), mv3(Y, w)), -1), env_ids=env_ids)
        e.write_joint_position_to_sim(q, env_ids=env_ids)
        e.write_joint_velocity_to_sim(qd, env_ids=env_ids)
        e.set_joint_position_target(q, env_ids=env_ids)
        ring.a_prev[side][env_ids] = 0.0

    ar_h = torch.arange(1, H + 1, device=dev)

    @torch.no_grad()
    def collect(pool, n_batches: int, jostle: float):
        """Replay paired DuoBox sparring and record 10 Hz sequences of length W + 4."""
        S_all, O_all, Z_all, M_all, MO_all, U_all = [], [], [], [], [], []
        K_tot = W + 4
        for _ in range(n_batches):
            gr = pool[torch.randint(len(pool), (N,), device=dev)]
            gb = mate[gr]
            turn = -_heading(m.root_R[gr])
            c, sn, dxy = torch.cos(turn), torch.sin(turn), (m.root_p[gb] - m.root_p[gr])[:, :2]
            xy_b = torch.stack((c * dxy[:, 0] - sn * dxy[:, 1], sn * dxy[:, 0] + c * dxy[:, 1]), -1)
            hb = _heading(m.root_R[gb]) + turn
            place_n("red", ids, gr, torch.zeros(N, 2, device=dev), torch.zeros(N, device=dev))
            place_n("blue", ids, gb, xy_b, hb)
            ring.seen.clear()
            ring.sim.forward()
            ring.fresh[:] = True

            size = {s: jostle * torch.rand(N, 1, device=dev) * (torch.rand(N, 1, device=dev) < 0.5) for s in SIDES}
            drift = {s: torch.zeros(N, Z, device=dev) for s in SIDES}
            on = {s: zs[gr if s == "red" else gb] for s in SIDES}
            fr_cur = {"red": gr.clone(), "blue": gb.clone()}

            Ss, Os, Zs, Ms, MOs, Us = ({s: [] for s in SIDES} for _ in range(6))
            for k in range(K_tot):
                feels = {s: feel(ring, s) for s in SIDES}
                for s in SIDES:
                    oth = "blue" if s == "red" else "red"
                    f_now = fr_cur[s]
                    tm = act_lab[f_now]
                    tmo = act_lab[fr_cur[oth]]
                    # Compute target normalized style code u via frozen SkillVocab
                    fut = zs[f_now[:, None] + ar_h]
                    tm_safe = tm.clamp(min=0)
                    mq, _ = sk.q(on[s], tm_safe, fut)
                    mp, lp = sk.p(on[s], tm_safe)
                    tu = ((mq - mp) / lp.exp()).clamp(-2.5, 2.5)
                    Ss[s].append(feels[s][0].half())
                    Os[s].append(feels[s][1].half())
                    Zs[s].append(on[s].half())
                    Ms[s].append(tm.to(torch.int16))
                    MOs[s].append(tmo.to(torch.int16))
                    Us[s].append(tu.half())
                for _ in range(EXEC):
                    for s in SIDES:
                        fr_cur[s] = torch.minimum(fr_cur[s] + 1, m.clip_end[m.clip_id[fr_cur[s]]] - 1)
                        true_next = zs[fr_cur[s]]
                        drift[s] = 0.9 * drift[s] + 0.44 * torch.randn_like(drift[s]) / Z ** 0.5
                        on[s] = F.normalize(true_next + size[s] * drift[s], dim=-1)
                        ring.command[s] = lang.read(on[s])
                    ring.tick()
            ring.command.clear()
            for s in SIDES:
                S_all.append(torch.stack(Ss[s], 1))
                O_all.append(torch.stack(Os[s], 1))
                Z_all.append(torch.stack(Zs[s], 1))
                M_all.append(torch.stack(Ms[s], 1))
                MO_all.append(torch.stack(MOs[s], 1))
                U_all.append(torch.stack(Us[s], 1))
        return {
            "s": torch.cat(S_all, 0),
            "o": torch.cat(O_all, 0),
            "z": torch.cat(Z_all, 0),
            "m": torch.cat(M_all, 0),
            "mo": torch.cat(MO_all, 0),
            "u": torch.cat(U_all, 0),
        }

    def prep_batch(D, idx):
        """Slice delayed opponent input (delay=1 tick = 0.1 s), previous move token, and +0.2/+0.4 s targets."""
        s = D["s"][idx, :W].float()
        o_raw = D["o"][idx].float()  # [B, W+4, Do]
        o_in = torch.cat((o_raw[:, :1], o_raw[:, :W - 1]), 1)  # 0.1 s visual delay
        z = D["z"][idx, :W].float()
        m_tgt = D["m"][idx, :W].long()
        m_prev = torch.cat((torch.full((len(idx), 1), guard_id, dtype=torch.long, device=dev), m_tgt[:, :-1]), 1)
        m_prev = torch.where(m_prev >= 0, m_prev, torch.full_like(m_prev, guard_id))
        mo_tgt = D["mo"][idx, :W].long()
        u_tgt = D["u"][idx, :W].float()
        return s, o_in, o_raw, z, m_prev, m_tgt, mo_tgt, u_tgt

    t0 = time.time()
    if a.epochs:
        D_tr = collect(duo_train, a.rollouts, a.jostle)
        D_va = collect(duo_held, a.val_rollouts, 0.0)
        ds, do = D_tr["s"].shape[-1], D_tr["o"].shape[-1]
        net = Planner(ds, do, V, ticks=W, dropout=a.dropout).to(dev)
        with torch.no_grad():
            net.ns.see(D_tr["s"][:, :W].float().flatten(0, 1))
            net.no.see(D_tr["o"][:, :W].float().flatten(0, 1))
            m_flat = D_tr["m"][:, :W].long().flatten()
            cnt = torch.bincount(m_flat[m_flat >= 0], minlength=V).float().clamp(min=1.0)
            cls_w = (cnt.mean() / cnt).sqrt().clamp(0.3, 4.0)
            cls_w = cls_w / cls_w.mean()
        print(json.dumps({"collected_min": round((time.time() - t0) / 60, 2), "train_seqs": len(D_tr["s"]), "val_seqs": len(D_va["s"]),
                          "ds": ds, "do": do, "window": W, "dropout": a.dropout, "class_weights": [round(x, 2) for x in cls_w.cpu().tolist()]}), flush=True)

        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
        n_tr = len(D_tr["s"])
        best_val, best_sd, best_ep = float("inf"), None, -1
        for ep in range(a.epochs):
            net.train()
            perm = torch.randperm(n_tr, device=dev)
            for bi in perm.split(a.batch):
                s, o_in, o_raw, z, mp, mt, mot, ut = prep_batch(D_tr, bi)
                o02, o04 = net.no(o_raw[:, 2:W + 2]), net.no(o_raw[:, 4:W + 4])
                o_tgt = torch.cat((o02, o04), -1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lm, mu_u, po, lmo, _ = net(s, o_in, z, mp, m_cur=mt)
                lm, mu_u, po, lmo = lm.float(), mu_u.float(), po.float(), lmo.float()
                loss_m = F.cross_entropy(lm.flatten(0, 1), mt.flatten(), weight=cls_w, ignore_index=-1)
                valid_m = (mt >= 0).float()
                loss_u = ((mu_u - ut).square().mean(-1) * valid_m).sum() / valid_m.sum().clamp(min=1.0)
                loss_o = (po - o_tgt).square().mean()
                loss_opp = F.cross_entropy(lmo.flatten(0, 1), mot.flatten(), ignore_index=-1)
                loss = 1.0 * loss_m + 0.5 * loss_u + 0.5 * loss_o + 0.2 * loss_opp
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()

            if ep % 5 == 0 or ep == a.epochs - 1:
                net.eval()
                with torch.no_grad():
                    vi = torch.arange(len(D_va["s"]), device=dev)
                    vs, vo_in, vo_raw, vz, vmp, vmt, vmot, vut = prep_batch(D_va, vi)
                    vo02, vo04 = net.no(vo_raw[:, 2:W + 2]), net.no(vo_raw[:, 4:W + 4])
                    vo_in_n = net.no(vo_in)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        vlm, vmu, vpo, _, _ = net(vs, vo_in, vz, vmp, m_cur=vmt)
                    vlm, vmu, vpo = vlm.float(), vmu.float(), vpo.float()
                    vmask = vmt >= 0
                    vloss_m = F.cross_entropy(vlm.flatten(0, 1), vmt.flatten(), weight=cls_w, ignore_index=-1).item()
                    vloss_u = (((vmu - vut).square().mean(-1) * vmask.float()).sum() / vmask.float().sum().clamp(min=1.0)).item()
                    vloss_o = (vpo - torch.cat((vo02, vo04), -1)).square().mean().item()
                    vloss = vloss_m + 0.5 * vloss_u + 0.5 * vloss_o
                    if a.save_best and vloss < best_val:
                        best_val, best_ep = vloss, ep
                        best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    acc1 = (vlm.argmax(-1)[vmask] == vmt[vmask]).float().mean().item()
                    top3 = (vlm.topk(min(3, V), dim=-1).indices[vmask] == vmt[vmask, None]).any(-1).float().mean().item()
                    p02_mse = (vpo[..., :do] - vo02).square().mean().item()
                    s02_mse = (vo_in_n - vo02).square().mean().item()
                    p04_mse = (vpo[..., do:] - vo04).square().mean().item()
                    s04_mse = (vo_in_n - vo04).square().mean().item()
                if ep % 10 == 0 or ep == a.epochs - 1 or ep == best_ep:
                    print(json.dumps({"ep": ep, "min": round((time.time() - t0) / 60, 1),
                                      "loss_m": round(loss_m.item(), 3), "val_loss": round(vloss, 3), "best_ep": best_ep,
                                      "val_acc1": round(acc1, 3), "val_top3": round(top3, 3),
                                      "pred02_mse": round(p02_mse, 4), "static02_mse": round(s02_mse, 4), "pred02_ratio": round(p02_mse / max(s02_mse, 1e-6), 3),
                                      "pred04_ratio": round(p04_mse / max(s04_mse, 1e-6), 3)}), flush=True)
        if a.save_best and best_sd is not None:
            net.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
            print(json.dumps({"restored_best_ep": best_ep, "best_val_loss": round(best_val, 3)}), flush=True)
        torch.save({"net": net.state_dict(), "ds": ds, "do": do, "window": W, "dropout": a.dropout, "active_moves": active_moves, "skill": a.skill, "width": 256, "layers": 6}, a.out)
    else:
        net, _ = load_planner(a.out, dev)
    net.eval()

    # ---------------------------------------------------------------- Held-out 9 s two-fighter eval (normal vs --blind)
    Eb = min(a.eval_bouts, N)
    e_ids = torch.arange(Eb, device=dev)
    K_eval = int(a.eval_seconds * 10)  # 90 decisions = 9.0 s
    T_eval = K_eval * EXEC
    parts = [x.split("/")[-1] for x in ring.sens["red"].primary_names]
    zone = torch.tensor([bool(re.search("head|d435|mid360|torso|logo|waist|pelvis", x)) for x in parts], device=dev)
    striker_m = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in parts], device=dev)

    # Hold out evaluation starts from duo_held (or valid held-out frames if short)
    eval_pool = allf[has_mate & held & (left > T_eval + 20) & (left[mate_safe] > T_eval + 20) & (m.root_p[:, 2] > 0.65 * SIZE) & (m.root_p[mate_safe, 2] > 0.65 * SIZE)]
    if len(eval_pool) < Eb:
        eval_pool = duo_held
    torch.manual_seed(0)
    ev_gr = eval_pool[torch.randint(len(eval_pool), (Eb,), device=dev)]
    ev_gb = mate[ev_gr]

    @torch.no_grad()
    def eval_sparring(blind_red: bool, record_film: bool = False, tau_override: float = None):
        tau_use = a.tau if tau_override is None else tau_override
        torch.manual_seed(1)
        turn = -_heading(m.root_R[ev_gr])
        c, sn, dxy = torch.cos(turn), torch.sin(turn), (m.root_p[ev_gb] - m.root_p[ev_gr])[:, :2]
        xy_b = torch.stack((c * dxy[:, 0] - sn * dxy[:, 1], sn * dxy[:, 0] + c * dxy[:, 1]), -1)
        hb = _heading(m.root_R[ev_gb]) + turn
        xy_r, hd_r = torch.zeros(Eb, 2, device=dev), torch.zeros(Eb, device=dev)
        odd = (e_ids % 2 == 1)
        xy_r, xy_b = torch.where(odd[:, None], xy_b, xy_r), torch.where(odd[:, None], xy_r, xy_b)
        hd_r, hd_b = torch.where(odd, hb, hd_r), torch.where(odd, hd_r, hb)
        place_n("red", e_ids, ev_gr, xy_r, hd_r)
        place_n("blue", e_ids, ev_gb, xy_b, hd_b)
        # Park unused envs cleanly far away if Eb < N
        if Eb < N:
            rest = torch.arange(Eb, N, device=dev)
            g_rest = ev_gr[:1].expand(N - Eb)
            place_n("red", rest, g_rest, torch.full((N - Eb, 2), 40.0, device=dev), torch.zeros(N - Eb, device=dev))
            place_n("blue", rest, g_rest, torch.full((N - Eb, 2), -40.0, device=dev), torch.zeros(N - Eb, device=dev))
        ring.seen.clear()
        ring.sim.forward()
        ring.fresh[:] = True

        on = {"red": zs[ev_gr], "blue": zs[ev_gb]}
        m_prev = {"red": torch.full((Eb,), guard_id, dtype=torch.long, device=dev), "blue": torch.full((Eb,), guard_id, dtype=torch.long, device=dev)}
        S_hist, O_hist, Z_hist, MP_hist = ({s: [] for s in SIDES} for _ in range(4))
        o_prev = {}
        move_cnt = torch.zeros(V, device=dev)
        steady = Steady(ring)
        up = torch.ones(Eb, dtype=torch.bool, device=dev)
        cool = torch.zeros(Eb, 2, dtype=torch.long, device=dev)
        fast_prev = torch.zeros(Eb, 2, dtype=torch.bool, device=dev)
        strikes_hand = torch.zeros(2, device=dev)
        total_r, total_b = torch.zeros(Eb, device=dev), torch.zeros(Eb, device=dev)
        frames, hits, rec = [], [], []
        n_film = min(Eb, 8)

        for k in range(K_eval):
            plans = {}
            for s in SIDES:
                sf, of = feel(ring, s)
                sf, of = sf[:Eb], of[:Eb]
                o_in = o_prev.get(s, of)
                o_prev[s] = of
                S_hist[s].append(sf)
                O_hist[s].append(o_in)
                Z_hist[s].append(on[s])
                MP_hist[s].append(m_prev[s])
                sl = slice(max(0, len(S_hist[s]) - W), None)
                St, Ot, Zt, MPt = (torch.stack(h[sl], 1) for h in (S_hist[s], O_hist[s], Z_hist[s], MP_hist[s]))
                x_enc = net.encode(St, Ot, Zt, MPt, blind=(blind_red and s == "red"))
                lm = net.head_m(x_enc[:, -1])
                probs = F.softmax(lm / tau_use, dim=-1)
                m_cur = torch.multinomial(probs, 1).squeeze(-1)
                mu_u = net.predict_u(x_enc[:, -1], m_cur)
                mp, lp = sk.p(on[s], m_cur)
                u_cur = mp + lp.exp() * mu_u.clamp(-a.u_clip, a.u_clip)
                plans[s] = sk.chunk(on[s], m_cur, u_cur)
                m_prev[s] = m_cur
                if s == "red":
                    move_cnt.index_add_(0, m_cur, torch.ones_like(m_cur, dtype=torch.float))

            for i in range(EXEC):
                for s in SIDES:
                    on[s] = plans[s][:, i]
                    cmd_s = lang.read(on[s])
                    if Eb < N:
                        # Pad unused envs with first env's command
                        cmd_s = tuple(torch.cat((x, x[:1].expand(N - Eb, *x.shape[1:])), 0) for x in cmd_s)
                    ring.command[s] = cmd_s
                ring.contacts = []
                took = ring.tick()
                # Track steady and strikes on active red fighters (first Eb)
                p, R, v, w, q, qd = (x[:Eb] for x in ring.world("red"))
                wp, wv = (x[:Eb] for x in ring.limbs_now("red"))
                fvec = F.normalize(R[:, :2, 0], dim=-1)
                spd = ((wv[:, :2, :2] - v[:, None, :2]) * fvec[:, None]).sum(-1)
                fast = spd > 2.0 * SIZE
                strike = fast & ~fast_prev & (cool == 0)
                cool, fast_prev = torch.where(strike, 18, (cool - 1).clamp(min=0)), fast
                strikes_hand += (strike & up[:, None]).float().sum(0)
                up &= p[:, 2] > FALL_Z * SIZE
                if Eb == N:
                    steady.see(("red",))
                else:
                    # Manual steady on first Eb red fighters
                    feet_p, feet_v = wp[:, 2:], wv[:, 2:]
                    planted = feet_p[..., 2] < 0.11 * SIZE
                    flat = feet_p[..., 2] < 0.055 * SIZE
                    row = {"lean_deg": torch.rad2deg(torch.acos(R[:, 2, 2].clamp(-1, 1))), "sway_rad_s": w.norm(dim=-1),
                           "stance_width_m": (feet_p[:, 0, :2] - feet_p[:, 1, :2]).norm(dim=-1),
                           "foot_slide_m_s": (feet_v[..., :2].norm(dim=-1) * flat).sum(-1) / flat.sum(-1).clamp(min=1),
                           "both_feet_planted": planted.all(-1).float()}
                    if "red" in steady.prev:
                        row["joint_jerk_rad_s2"] = (qd - steady.prev["red"]).abs().mean(-1) * 50.0
                    steady.prev["red"] = qd
                    for rk, rv in row.items():
                        steady.sum[rk] = steady.sum.get(rk, 0.0) + rv.mean()
                    steady.n += 1

                if ring.contacts:
                    call = torch.cat(ring.contacts)
                    call = call[(call[:, 4].long() < Eb) & striker_m[call[:, 6].long()] & zone[call[:, 3].long()]]
                    for tot, hit_side in ((total_r, 1), (total_b, 0)):
                        cc = call[call[:, 5] == hit_side]
                        if len(cc):
                            tot.index_add_(0, cc[:, 4].long(), ((cc[:, 1] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0, 1) * cc[:, 0])

                if record_film:
                    wr, wb = ring.world("red"), ring.world("blue")
                    frames.append([torch.cat((x[0][:n_film], mat_to_quat(x[1][:n_film]), x[4][:n_film]), -1).cpu().numpy() for x in (wr, wb)])
                    hits.append((total_r[:n_film].cpu().numpy().copy(), total_b[:n_film].cpu().numpy().copy()))
                    if a.log:
                        rec.append([
                            m_prev["red"][:n_film].cpu().numpy(), ring.force["red"][:n_film].cpu().numpy(), took["red"][:n_film].cpu().numpy(),
                            m_prev["blue"][:n_film].cpu().numpy(), ring.force["blue"][:n_film].cpu().numpy(), took["blue"][:n_film].cpu().numpy(),
                        ])
        ring.command.clear()

        mix = (move_cnt / move_cnt.sum().clamp(min=1)).cpu().tolist()
        tot_strikes = strikes_hand.sum().item()
        spm = tot_strikes / Eb / (a.eval_seconds / 60.0)
        res = {
            "bouts": Eb,
            "strikes_per_min": round(spm, 1),
            "left_share": round(strikes_hand[0].item() / max(tot_strikes, 1.0), 3),
            "moves_over_5pct": sum(1 for x in mix if x > 0.05),
            "move_mix": {active_moves[i]: round(mix[i], 3) for i in range(V) if mix[i] >= 0.01},
            "white_landed_Ns": round(total_r.mean().item(), 1),
            "blue_landed_Ns": round(total_b.mean().item(), 1),
            "still_standing": round(up.float().mean().item(), 3),
        } | steady.report()

        if record_film and a.log:
            log = {"ended": np.full(n_film, -1), "clips": np.array(active_moves), "parts": np.array(parts)}
            for j, s in enumerate(("red", "blue")):
                clip, force, dmg = (np.stack([x[3 * j + k] for x in rec]) for k in range(3))
                log |= {f"{s}_qpos": np.stack([f[j] for f in frames]), f"{s}_hp": HEALTH - dmg.sum(-1).cumsum(0),
                        f"{s}_force": force, f"{s}_dmg": dmg, f"{s}_clip": clip}
            np.savez_compressed(a.log, **log)
            print("wrote", a.log, flush=True)

        if record_film and a.film:
            import mujoco
            from PIL import Image, ImageDraw, ImageFont
            from render import two_robot_xml

            model = mujoco.MjModel.from_xml_string(two_robot_xml(ring.robot, False, 1.0, False))
            model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = 0.45, 0.55
            data, Wd, Hd = mujoco.MjData(model), 1280, 720
            renderer, cam = mujoco.Renderer(model, Hd, Wd), mujoco.MjvCamera()
            cam.distance, cam.elevation = 4.6, -10.0
            font = ImageFont.load_default(size=22)
            ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{Wd}x{Hd}", "-r", "25",
                                   "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.film], stdin=subprocess.PIPE)
            nq = 7 + ring.J
            for i in range(n_film):
                for t in range(0, T_eval, 2):
                    data.qpos[:nq], data.qpos[nq:2 * nq] = frames[t][0][i], frames[t][1][i]
                    mujoco.mj_kinematics(model, data)
                    mid = (data.qpos[:2] + data.qpos[nq:nq + 2]) / 2
                    d = data.qpos[nq:nq + 2] - data.qpos[:2]
                    cam.azimuth = float(np.degrees(np.arctan2(d[1], d[0]))) + 90.0
                    cam.lookat[:] = [mid[0], mid[1], 0.75 * SIZE]
                    renderer.update_scene(data, camera=cam)
                    img = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(img)
                    draw.text((40, 28), f"10 Hz Predictive Imitation Planner (tau={a.tau}, {V} moves, zero RL)", fill=(20, 20, 20), font=font)
                    draw.text((40, 58), "WHITE vs BLUE: both driven by Planner + SkillVocab on held-out starts", fill=(30, 80, 200), font=font)
                    draw.text((Wd - 480, 28), f"bout {i + 1}/{n_film}  {t * 0.02:3.1f}s  W:{hits[t][0][i]:4.1f}  B:{hits[t][1][i]:4.1f} N.s", fill=(20, 20, 20), font=font)
                    ff.stdin.write(np.asarray(img).tobytes())
            ff.stdin.close()
            ff.wait()
            print("wrote", a.film, flush=True)
        return res

    res_norm = eval_sparring(blind_red=False, record_film=bool(a.film or a.log))
    res_blind = eval_sparring(blind_red=True, record_film=False)
    drop = 1.0 - res_blind["strikes_per_min"] / max(res_norm["strikes_per_min"], 1e-6)
    print(json.dumps({"tau": a.tau, "eval_normal": res_norm, "eval_blind": res_blind, "blind_strike_drop": round(drop, 3)}), flush=True)
    if a.tau_sweep:
        for ts in a.tau_sweep.split(","):
            tv = float(ts.strip())
            rn = eval_sparring(blind_red=False, record_film=False, tau_override=tv)
            rb = eval_sparring(blind_red=True, record_film=False, tau_override=tv)
            dr = 1.0 - rb["strikes_per_min"] / max(rn["strikes_per_min"], 1e-6)
            print(json.dumps({"tau_sweep": tv, "eval_normal": rn, "eval_blind": rb, "blind_strike_drop": round(dr, 3)}), flush=True)
