"""The objective: how good is a fighter, measured only from what happened in the ring, never from the reward it was
trained on. Reads the notation of logged rounds (notation.py --json) and, if given, the per-action judgements of the
video model (judge.py). One row per run, so branches can be compared.

  python evaluate.py name=notation.json[,judged1.json,judged2.json] ...
"""
import json
import sys

TARGET = ("head", "chest", "belly")


def score(notation, judged):
    R = list(notation.values())
    mins = sum(r["facts"]["seconds"] for r in R) / 60
    att = [x for r in R for x in r["attempts"]]
    imp = [x for r in R for x in r["impacts"]]
    on_target = [x for x in imp if x["zone"] in TARGET]
    mean = lambda v: sum(v) / max(len(v), 1)  # noqa: E731
    row = {"ring_minutes": round(mins, 2),
           "strike_attempts_per_min": round(len(att) / mins, 1),
           "share_missing": round(mean([x["outcome"].startswith("misses") for x in att]), 2),
           "impacts_on_head_or_body_per_min": round(len(on_target) / mins, 1),
           "of_those_from_a_strike": round(mean([x["by"] is not None for x in on_target]), 2),
           "hard_hits_per_min_(strike_to_head_or_body_over_10Ns)": round(sum(x["by"] is not None and x["impulse"] >= 10 for x in on_target) / mins, 2),
           "sharp_hits_per_min_(over_10Ns_in_first_60ms)": round(sum(x["by"] is not None and x.get("blow", 0) >= 10 for x in on_target) / mins, 2),
           "biggest_sharp_hit_Ns": max([x.get("blow", 0) for x in on_target if x["by"]] or [0]),
           "biggest_strike_impulse_Ns": max([x["impulse"] for x in on_target if x["by"]] or [0]),
           "share_of_impacts_on_guard": round(mean([x["zone"] in ("hand", "arm") for x in imp]), 2),
           "time_out_of_reach": round(mean([r["facts"]["out_of_reach"] for r in R]), 2),
           "time_chest_to_chest": round(mean([r["facts"]["chest_to_chest"] for r in R]), 2),
           "time_off_line": round(mean([v for r in R for v in r["facts"]["off_line"].values()]), 2),
           "time_stumbling": round(mean([v for r in R for v in r["facts"]["stumbling"].values()]), 2)}
    J = [x["judge"] for x in judged if "error" not in x["judge"]]
    if J:
        real = [j for j in J if j["is_strike"]]
        row |= {"viewer_actions_judged": len(J), "viewer_real_strikes_share": round(len(real) / len(J), 2),
                "viewer_clean_lands_share_of_real": round(mean([j["result"] == "lands clean" for j in real]), 2),
                "viewer_quality_1to5": round(mean([j["quality"] for j in real]), 2), "viewer_natural_1to5": round(mean([j["natural"] for j in J]), 2)}
    return row


rows = {}
for arg in sys.argv[1:]:
    name, files = arg.split("=")
    files = files.split(",")
    rows[name] = score(json.load(open(files[0])), [x for f in files[1:] for x in json.load(open(f))])
keys = list(next(iter(rows.values())))
for r in rows.values():
    keys += [k for k in r if k not in keys]
w = max(len(k) for k in keys)
print(" " * w + "".join(f"{n:>12}" for n in rows))
for k in keys:
    print(f"{k:<{w}}" + "".join(f"{str(r.get(k, '')):>12}" for r in rows.values()))
