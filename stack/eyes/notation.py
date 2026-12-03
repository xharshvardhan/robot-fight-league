"""The simulator's own account of a round, written as fight notation: what each fighter did each second, every strike
attempt and what became of it, and every bit of damage and where it came from. Ground truth, read from the fight log
that tracker/brain_play.py --log (or the older fight_play.py --log) writes (50 steps a second: both poses, health, clip, contact force and damage per part).

  python notation.py fight.npz [--round 0] [--json out.json]

WHITE is the log's "red". Distances in metres, speeds in m/s.
"""
import argparse
import json
import os

import mujoco
import numpy as np

ROBOT = os.environ.get("ROBOT", "g1")              # g1 or h2; SIZE scales the distances and speeds that were tuned on the G1
G1_XML, FOOT, SIZE = {"g1": ("menagerie/unitree_g1/g1.xml", "ankle_roll", 1.0),
                      "h2": (os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "robots", "h2", "h2.xml"), "ankle_pitch", 1.35)}[ROBOT]
HZ = 50
ENDS = {"left hand": "left_wrist_yaw_link", "right hand": "right_wrist_yaw_link", "left foot": f"left_{FOOT}_link", "right foot": f"right_{FOOT}_link"}
FAST = {"hand": 2.0 * SIZE, "foot": 2.5 * SIZE}        # an end moving this fast relative to its own pelvis, and closing, is a strike attempt
NAME = {"red": "WHITE", "blue": "BLUE"}
OTHER = {"red": "blue", "blue": "red"}


def zone(part: str) -> str:
    for key, z in (("head", "head"), ("camera", "head"), ("d435", "head"), ("mid360", "head"), ("torso", "chest"), ("logo", "chest"), ("waist", "belly"), ("pelvis", "belly"),
                   ("shoulder", "arm"), ("elbow", "arm"), ("wrist", "hand"), ("hand", "hand"), ("hip", "thigh"), ("knee", "shin"), ("ankle", "foot")):
        if key in part:
            return z
    return part


def kinematics(qpos):
    """qpos [T, 36] -> body positions [T, B, 3], heading [T], tilt from upright [T] (rad)."""
    m = mujoco.MjModel.from_xml_path(G1_XML)
    d = mujoco.MjData(m)
    P, head, tilt = [], [], []
    for q in qpos:
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        P.append(d.xpos.copy())
        R = d.xmat[1].reshape(3, 3)
        head.append(np.arctan2(R[1, 0], R[0, 0]))
        tilt.append(np.arccos(np.clip(d.xmat[m.body("torso_link").id].reshape(3, 3)[2, 2], -1, 1)))
    return np.array(P), np.array(head), np.array(tilt), [m.body(i).name for i in range(m.nbody)]


def runs(mask, bridge=4):
    """Start and end (exclusive) of each stretch of True, joining stretches less than `bridge` steps apart."""
    out, start = [], None
    for i, v in enumerate(list(mask) + [False] * (bridge + 1)):
        if v and start is None:
            start = i
        if v:
            last = i
        if start is not None and not v and i - last > bridge:
            out.append((start, last + 1))
            start = None
    return out


def analyse(log, r):
    T = int(log["ended"][r]) if log["ended"][r] > 0 else len(log["red_qpos"])
    parts, clips = [str(x) for x in log["parts"]], [str(x) for x in log["clips"]]
    K = {}
    for s in ("red", "blue"):
        P, head, tilt, names = kinematics(log[f"{s}_qpos"][:T, r])
        K[s] = dict(P=P, head=head, tilt=tilt, names=names, hp=log[f"{s}_hp"][:T, r], clip=log[f"{s}_clip"][:T, r],
                    force=log[f"{s}_force"][:T, r], dmg=log[f"{s}_dmg"][:T, r])
    gap = np.linalg.norm(K["red"]["P"][:, 1, :2] - K["blue"]["P"][:, 1, :2], axis=-1)
    attempts, hits = [], []
    for s in ("red", "blue"):
        me, op = K[s], K[OTHER[s]]
        names = me["names"]
        bearing = np.arctan2(*(op["P"][:, 1, :2] - me["P"][:, 1, :2]).T[::-1])
        me["off_line"] = np.degrees(np.abs((bearing - me["head"] + np.pi) % (2 * np.pi) - np.pi))
        targets = op["P"][:, 1:]                                                         # every body of the opponent
        for end, body in ENDS.items():
            p = me["P"][:, names.index(body)]
            rel_v = np.gradient(p - me["P"][:, 1], 1 / HZ, axis=0)
            dist = np.linalg.norm(targets - p[:, None], axis=-1)                         # [T, B]
            near = dist.min(-1)
            closing = -np.gradient(near, 1 / HZ)
            speed = np.linalg.norm(rel_v, axis=-1)
            for a, b in runs((speed > FAST[end.split()[1]]) & (closing > 1.0)):
                b2 = min(b + 5, T)
                i = a + int(near[a:b2].argmin())
                took = op["dmg"][a:b2 + 5].sum(0)                                        # what the opponent took during it
                touched = me["force"][a:b2 + 5][:, [k for k, x in enumerate(parts) if body.split("_")[0] in x and ("wrist" in x or "hand" in x or "ankle" in x or "knee" in x)]].max() > 100
                att = dict(t=round(a / HZ, 2), who=NAME[s], limb=end, clip=clips[int(me["clip"][a])], range=round(float(gap[a]), 2),
                           peak_speed=round(float(speed[a:b].max()), 1), closest=round(float(near[i]), 2),
                           aimed_at=zone(op["names"][1 + int(dist[i].argmin())]), off_line_deg=int(me["off_line"][a]))
                if took.sum() > 0.02:
                    att["outcome"] = f"scores {took.sum():.2f} on {zone(parts[int(took.argmax())])}"
                elif touched:
                    att["outcome"] = "touches, scores nothing"
                else:
                    att["outcome"] = "misses by %d cm (%s)" % (round(100 * max(near[i] - 0.08, 0)), "out of range" if gap[a] > 1.0 * SIZE else ("off line" if me["off_line"][a] > 35 else "falls short"))
                att["_span"] = (a, b2 + 5)
                attempts.append(att)
    for s in ("red", "blue"):                                                            # every bit of damage `s` took, and why
        dealer = OTHER[s]
        for a, b in runs(K[s]["dmg"].sum(-1) > 0.01, bridge=2):
            d = K[s]["dmg"][a:b].sum(0)
            cause = [x for x in attempts if x["who"] == NAME[dealer] and x["_span"][0] - 2 <= a <= x["_span"][1]]
            mutual = K[dealer]["dmg"][max(a - 5, 0):b + 5].sum() > 0.01
            hits.append(dict(t=round(a / HZ, 2), taken_by=NAME[s], amount=round(float(d.sum()), 2), on=zone(parts[int(d.argmax())]),
                             from_=(f"{cause[0]['limb']} strike" if cause else "no strike (bump or lean)"), mutual=bool(mutual)))
    # Raw impacts, from contact force alone, so they do not depend on whatever the reward was paying at the time.
    impacts = []
    for s in ("red", "blue"):
        for j, part in enumerate(parts):
            for a, b in runs(K[s]["force"][:, j] > 100.0, bridge=1):
                cause = [x for x in attempts if x["who"] == NAME[OTHER[s]] and x["_span"][0] - 2 <= a <= x["_span"][1]]
                impacts.append(dict(t=round(a / HZ, 2), on=NAME[s], zone=zone(part), impulse=round(float(K[s]["force"][a:b, j].sum() / HZ), 1),
                                    blow=round(float(K[s]["force"][a:min(b, a + 3), j].sum() / HZ), 1),      # first 60 ms only: a hit, not a press
                                    by=cause[0]["limb"] if cause else None))
    K["impacts"] = sorted(impacts, key=lambda x: x["t"])
    return K, gap, sorted(attempts, key=lambda x: x["t"]), sorted(hits, key=lambda x: x["t"]), T, clips


def report(log, r):
    K, gap, attempts, hits, T, clips = analyse(log, r)
    out = [f"ROUND {r + 1}: {T / HZ:.1f} s. Final health WHITE {K['red']['hp'][-1]:.1f}, BLUE {K['blue']['hp'][-1]:.1f}."]
    total = sum(h["amount"] for h in hits) or 1e-9
    by_strike = sum(h["amount"] for h in hits if "strike" in h["from_"] and "no strike" not in h["from_"])
    scored = [x for x in attempts if x["outcome"].startswith("scores")]
    out.append(f"Strike attempts {len(attempts)} (WHITE {sum(x['who'] == 'WHITE' for x in attempts)}, BLUE {sum(x['who'] == 'BLUE' for x in attempts)}); "
               f"{len(scored)} scored, {sum('touches' in x['outcome'] for x in attempts)} touched for nothing, {sum('misses' in x['outcome'] for x in attempts)} missed.")
    out.append(f"Damage {total:.2f} in {len(hits)} events: {100 * by_strike / total:.0f}% from a strike, {100 - 100 * by_strike / total:.0f}% from bumps or leaning; "
               f"{100 * sum(h['amount'] for h in hits if h['mutual']) / total:.0f}% while both were taking damage.")
    out.append(f"Range: {100 * (gap > 1.0 * SIZE).mean():.0f}% of the round out of reach (>1.0 m), {100 * (gap < 0.5 * SIZE).mean():.0f}% chest to chest (<0.5 m). "
               f"Off line by more than 35 deg: WHITE {100 * (K['red']['off_line'] > 35).mean():.0f}%, BLUE {100 * (K['blue']['off_line'] > 35).mean():.0f}% of the time.")
    for s in ("red", "blue"):
        sw = np.flatnonzero(np.diff(K[s]["clip"]) != 0)
        out.append(f"{NAME[s]} changed move {len(sw)} times; lowest pelvis {K[s]['P'][:, 1, 2].min():.2f} m; most tilted {np.degrees(K[s]['tilt'].max()):.0f} deg.")
    out.append("")
    for sec in range(int(np.ceil(T / HZ))):
        a, b = sec * HZ, min((sec + 1) * HZ, T)
        line = [f"{sec:02d}s gap {gap[a:b].mean():.2f}"]
        for s in ("red", "blue"):
            k = K[s]
            mine = [x for x in attempts if x["who"] == NAME[s] and sec <= x["t"] < sec + 1]
            took = [h for h in hits if h["taken_by"] == NAME[s] and sec <= h["t"] < sec + 1]
            move = " > ".join(dict.fromkeys(clips[int(c)].rsplit("_", 2)[0] for c in k["clip"][a:b]))
            txt = f"{NAME[s]} [{move}]"
            for x in mine:
                txt += f"; {x['limb']} at {x['aimed_at']} from {x['range']} m, {x['peak_speed']} m/s: {x['outcome']}"
            if not mine:
                step = np.linalg.norm(k["P"][b - 1, 1, :2] - k["P"][a, 1, :2])
                txt += "; " + ("moves %.2f m" % step if step > 0.15 else "on the spot")
            for h in took:
                txt += f"; TAKES {h['amount']} on {h['on']} from {h['from_']}" + (" (mutual)" if h["mutual"] else "")
            if k["P"][a:b, 1, 2].min() < 0.55 * SIZE or np.degrees(k["tilt"][a:b].max()) > 40:
                txt += "; STUMBLING"
            line.append(txt)
        out.append("\n   ".join(line))
    for x in attempts:
        x.pop("_span")
    facts = dict(seconds=T / HZ, out_of_reach=float((gap > 1.0 * SIZE).mean()), chest_to_chest=float((gap < 0.5 * SIZE).mean()),
                 off_line={NAME[s]: float((K[s]["off_line"] > 35).mean()) for s in ("red", "blue")},
                 stumbling={NAME[s]: float(((K[s]["P"][:, 1, 2] < 0.55 * SIZE) | (np.degrees(K[s]["tilt"]) > 40)).mean()) for s in ("red", "blue")})
    return "\n".join(out), dict(attempts=attempts, hits=hits, impacts=K["impacts"], facts=facts, gap=[round(float(g), 2) for g in gap[::HZ]])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    log = np.load(a.log)
    data = {}
    for r in ([a.round] if a.round is not None else range(len(log["ended"]))):
        text, data[r] = report(log, r)
        print(text + "\n")
    if a.json:
        json.dump(data, open(a.json, "w"), indent=1)
