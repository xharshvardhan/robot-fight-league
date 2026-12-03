"""Check 3 of the habit rebuild: can a small trained top layer make the chunk habit throw the hand it is told to?

One fighter, alone, 6 s. After the first second, once a second it is told "left" or "right" for 0.5 s, then "hold" for 0.5 s.
Ten times a second the top layer picks where to push the skill code, in units of the habit's own spread at that moment
(0 = the habit's likeliest chunk); the chunk habit (skill_test.py, trained without body state) turns that into the next 5 moves.
Paid: +3 for the first strike with the told hand in each call; -1.5 for any other strike; a little for the told hand's
speed until it lands; a little for staying up; -5 for falling; a small charge for pushing far or changing the push.
A strike is a hand going forward faster than 2 body-sizes m/s relative to the pelvis, at most one per hand per 0.35 s.
Pass mark (Gemini Neon, 26 Nov): 70% of calls answered, 10 right for every wrong, 98% still standing.

  PYTHONPATH=src:tools python tools/skill_probe.py --ckpt <body.pt> --motion_dir data/box_h2 --lang logs/move_v1.pt --skill logs/skill_v0.pt
"""
import argparse
import json
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import move_lang
from blinkmimic.rotations import mat_to_quat, mv3
from brain import Norm, Steady, feel
from move_lang import Z
from ring import FALL_Z, SIZE, Ring

H, EXEC, DU = 20, 5, 16


def mlp(i, o, w=512):
    return nn.Sequential(nn.Linear(i, w), nn.ELU(), nn.Linear(w, w), nn.ELU(), nn.Linear(w, o))


class Skill(nn.Module):                                   # as in skill_test.py
    def __init__(self, dc=Z):
        super().__init__()
        self.post, self.prior, self.dec = mlp(dc + Z * H, 2 * DU), mlp(dc, 2 * DU), mlp(dc + DU, Z * H)

    def p(self, z):
        mu, ls = self.prior(z).chunk(2, -1)
        return mu, ls.clamp(min=math.log(0.1))

    def chunk(self, z, u):
        return F.normalize(self.dec(torch.cat((z, u), -1)).view(-1, H, Z), dim=-1)


ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--motion_dir", required=True)
ap.add_argument("--lang", required=True)
ap.add_argument("--skill", required=True)
ap.add_argument("--envs", type=int, default=1024)
ap.add_argument("--iters", type=int, default=150)
ap.add_argument("--smooth", type=float, default=0.05, help="charge for changing the push from one decision to the next")
ap.add_argument("--noise", type=float, default=0.5, help="how widely it tries pushes at the start, in spreads")
ap.add_argument("--floor", type=float, default=0.135, help="the least it keeps trying")
ap.add_argument("--shape", type=float, default=0.2, help="paid for the told hand's forward speed until it lands")
ap.add_argument("--lean", type=float, default=0.0, help="charge per decision for each 10 degrees the pelvis tilts past 10")
ap.add_argument("--light_feet", type=float, default=0.0, help="charge wide stance past 0.66 m and reward light foot unweighting without sliding")
ap.add_argument("--lr", type=float, default=1e-4, help="fixed low learning rate (Rulebook #7)")
ap.add_argument("--warm", type=int, default=0, help="critic-only warm-up rounds after --init or reward change (Rulebook #7/#8)")
ap.add_argument("--out", default="logs/skill_probe.pt")
ap.add_argument("--init", default="", help="start training from this trained top layer")
ap.add_argument("--film", default="", help="write a video of the first 8 fighters of the final held-out test (with --iters 0, --out is loaded, not trained)")
a = ap.parse_args()
dev, N, K = "cuda:0", a.envs, 60                          # K decisions of 0.1 s
ring = Ring(N, a.ckpt, a.motion_dir, dev)
lang, lk = move_lang.load(a.lang, dev)
m = ring.motion
sk = Skill().to(dev)
sk.load_state_dict(torch.load(a.skill, map_location=dev)["net"])
log_std = nn.Parameter(torch.full((DU,), math.log(a.noise), device=dev))
ring.reset = lambda i: None
ids = torch.arange(N, device=dev)
with torch.no_grad():
    allf = torch.arange(m.root_p.shape[0], device=dev)
    zs = torch.cat([lang.write(move_lang.commands(m, x, lk["G"])) for x in allf.split(8192)])
left = m.clip_end[m.clip_id] - allf
held = m.clip_id % 10 == 0
ok = (left > K * EXEC + 5) & (m.root_p[:, 2] > 0.65 * SIZE)
starts = {"train": allf[ok & ~held], "held": allf[ok & held]}


def place(s, g, x):
    ring._anchor(s, ids, g, torch.tensor([[x, 0.0]], device=dev).expand(N, -1), torch.zeros(N, device=dev))
    p, R, v, w, q, qd = m.ref_state(g)
    e = ring.scene[s]
    e.write_root_link_pose_to_sim(torch.cat((mv3(ring.Y[s], p) + ring.o[s], mat_to_quat(ring.Y[s] @ R)), -1))
    e.write_root_link_velocity_to_sim(torch.cat((mv3(ring.Y[s], v), mv3(ring.Y[s], w)), -1))
    e.write_joint_position_to_sim(q)
    e.write_joint_velocity_to_sim(qd)
    e.set_joint_position_target(q)
    ring.a_prev[s][:] = 0.0


net = norm = None


def film(fr, cues):
    if not a.film:
        return
    import subprocess
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    from render import two_robot_xml
    model = mujoco.MjModel.from_xml_string(two_robot_xml(ring.robot, False, 1.0, False))
    model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = 0.45, 0.55
    data, Wd, Hd = mujoco.MjData(model), 1280, 720
    renderer, cam, font, big = mujoco.Renderer(model, Hd, Wd), mujoco.MjvCamera(), ImageFont.load_default(size=22), ImageFont.load_default(size=64)
    cam.distance, cam.elevation = 3.6, -10.0
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{Wd}x{Hd}", "-r", "25",
                           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.film], stdin=subprocess.PIPE)
    nq = 7 + ring.J
    for i in range(8):
        for t in range(0, len(fr), 2):
            data.qpos[:nq] = fr[t][i]
            data.qpos[nq:2 * nq] = fr[t][i]
            data.qpos[nq] += 50.0                           # the second robot of the scene is parked out of sight
            mujoco.mj_kinematics(model, data)
            yaw = np.degrees(np.arctan2(2 * (fr[t][i][3] * fr[t][i][6] + fr[t][i][4] * fr[t][i][5]), 1 - 2 * (fr[t][i][5] ** 2 + fr[t][i][6] ** 2)))
            cam.azimuth, cam.lookat[:] = float(yaw) + 135.0, [fr[t][i][0], fr[t][i][1], 0.75 * SIZE]
            renderer.update_scene(data, camera=cam)
            img = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(img)
            draw.text((40, 28), f"Punch-on-call drill: one fighter alone, told a hand once a second   fighter {i + 1}/8   {t * 0.02:3.1f}s", fill=(20, 20, 20), font=font)
            c = cues[t][i]
            draw.text((40, 70), ("LEFT", "RIGHT", "hold")[c], fill=((200, 40, 40), (30, 80, 200), (150, 150, 150))[c], font=big)
            ff.stdin.write(np.asarray(img).tobytes())
    ff.stdin.close()
    ff.wait()


@torch.no_grad()
def bout(which, sample):
    """One 6 s episode for every fighter. Returns what PPO needs and what happened."""
    global net, norm
    g = starts[which][torch.randint(len(starts[which]), (N,), device=dev)]
    place("red", g, -4.0), place("blue", g, 4.0)
    ring.sim.forward()
    ring.fresh[:] = True
    on, a_prev, alive = zs[g], torch.zeros(N, DU, device=dev), torch.ones(N, dtype=torch.bool, device=dev)
    cool, fast_prev = torch.zeros(N, 2, dtype=torch.long, device=dev), torch.zeros(N, 2, dtype=torch.bool, device=dev)
    hand, hit = torch.zeros(N, dtype=torch.long, device=dev), torch.zeros(N, dtype=torch.bool, device=dev)
    steady, off, sp, fr, cues = Steady(ring), [], [], [], []
    O, A, LP, V, Rw, M = [], [], [], [], [], []
    n = {"answered": 0.0, "wrong_hand_in_a_call": 0.0, "strikes_while_told_hold": 0.0, "push": 0.0, "left_calls": 0.0, "left_answered": 0.0}
    for k in range(K):
        sec, ph = divmod(k * EXEC, 50)
        cue = sec >= 1 and ph < 25
        if sec >= 1 and ph == 0:
            hand, hit = torch.randint(0, 2, (N,), device=dev), torch.zeros(N, dtype=torch.bool, device=dev)
            n["left_calls"] += (hand == 0).float().sum().item()
        told = torch.stack(((hand == 0) & cue, (hand == 1) & cue, torch.full_like(hit, not cue)), -1).float()
        obs = torch.cat((on, feel(ring, "red")[0], told, torch.full((N, 1), 1 - (ph % 25) / 25, device=dev), a_prev), -1)
        if net is None:
            net = nn.ModuleDict({"pi": mlp(obs.shape[1], DU, 256), "v": mlp(obs.shape[1], 1, 256)}).to(dev)
            norm = Norm(obs.shape[1]).to(dev)
        if sample:
            norm.see(obs)
        x = norm(obs)
        mu_a, val = net["pi"](x), net["v"](x)[:, 0]
        act = mu_a + log_std.exp() * torch.randn_like(mu_a) if sample else mu_a
        push = act.clamp(-3, 3)
        mu, ls = sk.p(on)
        plan = sk.chunk(on, mu + ls.exp() * push)
        # Mask smoothness charge on cue-flip ticks (ph % 25 == 0) so punch onset snaps cleanly
        smooth_mask = 0.0 if (sec >= 1 and ph % 25 == 0) else 1.0
        r = 0.1 - 0.005 * push.square().sum(-1) - a.smooth * smooth_mask * (push - a_prev).square().sum(-1)
        best, before = torch.zeros(N, device=dev), hit.clone()
        for i in range(EXEC):
            on = plan[:, i]
            ring.command["red"] = lang.read(on)
            ring.tick()
            if not sample:
                steady.see(("red",))
            p, R, v, w, q, qd = ring.world("red")
            f = F.normalize(R[:, :2, 0], dim=-1)
            wp, wv = ring.limbs_now("red")
            spd = ((wv[:, :2, :2] - v[:, None, :2]) * f[:, None]).sum(-1)
            if not sample:
                off.append(((wp[:, :2, :2] - p[:, None, :2]) * f[:, None]).sum(-1)), sp.append(spd)
                fr.append(torch.cat((p, mat_to_quat(R), q), -1)[:8].cpu().numpy()), cues.append((hand[:8] if cue else torch.full_like(hand[:8], 2)).cpu().numpy())
            fast = spd > 2.0 * SIZE
            strike = fast & ~fast_prev & (cool == 0)
            cool, fast_prev = torch.where(strike, 18, (cool - 1).clamp(min=0)), fast
            good = strike[ids, hand] & ~hit if cue else torch.zeros_like(hit)
            bad = strike.float().sum(-1) - good.float()
            r, hit = r + 3.0 * good - 1.5 * bad, hit | good
            best = torch.maximum(best, spd[ids, hand])
            n["answered"] += (good & alive).float().sum().item()
            n["left_answered"] += (good & alive & (hand == 0)).float().sum().item()
            n["wrong_hand_in_a_call" if cue else "strikes_while_told_hold"] += (bad * alive).sum().item()
        if cue:
            r = r + a.shape * (best / 3).clamp(0, 1.5) * ~before
        r = r - a.lean * (torch.rad2deg(torch.acos(R[:, 2, 2].clamp(-1, 1))) - 10).clamp(min=0) / 10
        if a.light_feet:
            feet_p, feet_v = wp[:, 2:], wv[:, 2:]
            sw = (feet_p[:, 0, :2] - feet_p[:, 1, :2]).norm(dim=-1)
            planted = (feet_p[..., 2] < 0.11 * SIZE).all(-1).float()
            flat = feet_p[..., 2] < 0.055 * SIZE
            slide = (feet_v[..., :2].norm(dim=-1) * flat).sum(-1) / flat.sum(-1).clamp(min=1)
            r = r - a.light_feet * (sw - 0.66).clamp(min=0) + 0.35 * a.light_feet * (1.0 - planted) * (slide < 0.30).float()
        fell = alive & (p[:, 2] < FALL_Z * SIZE)
        r = torch.where(fell, torch.full_like(r, -5.0), r) * alive
        n["push"] += (push.norm(dim=-1) * alive).sum().item() / alive.sum().clamp(min=1).item() / K
        O.append(x), A.append(act), LP.append(torch.distributions.Normal(mu_a, log_std.exp()).log_prob(act).sum(-1)), V.append(val * alive), Rw.append(r), M.append(alive.clone())
        alive, a_prev = alive & ~fell, push
    ring.command.clear()
    calls = N * (K * EXEC // 50 - 1)
    what = {"calls_answered": round(n["answered"] / calls, 3), "left_calls_answered": round(n["left_answered"] / n["left_calls"], 3),
            "right_calls_answered": round((n["answered"] - n["left_answered"]) / (calls - n["left_calls"]), 3), "wrong_hand_per_call": round(n["wrong_hand_in_a_call"] / calls, 3),
            "strikes_while_told_hold_per_fighter": round(n["strikes_while_told_hold"] / N, 2), "still_standing": round(alive.float().mean().item(), 3),
            "push_size_in_spreads": round(n["push"], 2), "reward_per_bout": round(torch.stack(Rw).sum(0).mean().item(), 2)}
    if not sample:                                        # how soon a punching hand is back to within 30% of where it started (as skill_test.py)
        off, sp = (torch.stack(x).flatten(1).cpu().numpy() for x in (off, sp))
        back = []
        for h in range(off.shape[1]):
            fa = sp[:, h] > 2.0 * SIZE
            for t0 in np.flatnonzero(fa[1:] & ~fa[:-1]) + 1:
                tp = t0 + int(off[t0:t0 + 25, h].argmax())
                home = np.flatnonzero(off[tp:, h] < off[t0, h] + 0.3 * (off[tp, h] - off[t0, h]))
                back.append(home[0] * 0.02 if len(home) else 9.0)
        back = np.array(back + [9.0])
        what |= steady.report() | {"median_hand_back_s": round(float(np.median(back)), 2), "back_within_0.4s": round(float((back <= 0.4).mean()), 3)}
        film(fr, cues)
    return [torch.stack(x) for x in (O, A, LP, V, Rw, M)], what


if a.init or not a.iters:                                 # start from a trained top layer (--init), or only test one (--iters 0 loads --out)
    keep, a.film = a.film, ""
    bout("train", False)                                  # builds the networks
    a.film = keep
    ck = torch.load(a.init or a.out, map_location=dev)
    net.load_state_dict(ck["net"]), norm.load_state_dict(ck["norm"])
    if a.init and "log_std" in ck:
        log_std.data.copy_(ck["log_std"].to(dev).clamp(math.log(a.floor), math.log(a.noise)))
opt = None
for it in range(a.iters):
    (O, A, LP, V, Rw, M), what = bout("train", True)
    if opt is None:
        opt = torch.optim.Adam(list(net.parameters()) + [log_std], a.lr)
    adv, last = torch.zeros_like(Rw), torch.zeros(N, device=dev)
    for k in reversed(range(K)):                          # V is already 0 once a fighter is down, so a fall ends its return
        nv = V[k + 1] if k + 1 < K else torch.zeros(N, device=dev)
        last = Rw[k] + 0.97 * nv - V[k] + 0.97 * 0.95 * last
        adv[k] = last
    ret = adv + V
    o, ac, lp, ad, rt = (x[M] for x in (O, A, LP, adv, ret))
    ad = (ad - ad.mean()) / (ad.std() + 1e-6)
    stop = False
    for _ in range(4):
        for i in torch.randperm(len(o), device=dev).chunk(8):
            new = torch.distributions.Normal(net["pi"](o[i]), log_std.exp()).log_prob(ac[i]).sum(-1)
            ratio = (new - lp[i]).exp()
            if (lp[i] - new).mean() > 0.02:               # the policy has moved far enough for one round
                stop = True
                break
            pg_w = 0.0 if it < a.warm else 1.0
            loss = -pg_w * torch.minimum(ratio * ad[i], ratio.clamp(0.8, 1.2) * ad[i]).mean() + 0.5 * (net["v"](o[i])[:, 0] - rt[i]).square().mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            log_std.data.clamp_(math.log(a.floor), 0.4)
        if stop:
            break
    if it % 5 == 0 or it == a.iters - 1:
        print(json.dumps({"it": it} | what | {"noise": round(log_std.exp().mean().item(), 2)}), flush=True)
if a.iters:
    torch.save({"net": net.state_dict(), "norm": norm.state_dict(), "log_std": log_std.data}, a.out)
print(json.dumps({"final_on_held_out_starts_no_noise": bout("held", False)[1]}), flush=True)
