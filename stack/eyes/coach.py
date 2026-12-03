"""The coach: a video model watches a fight at 10 frames a second and scores it as a boxing coach would.
This is the judge of how a fight LOOKS; the opponent panel is the judge of who wins. A fighter is better only if both say so.

  WATCH_PROJECT=<your-gcp-project> python coach.py fight.mp4 [--bout 9] [--model gemini-4-neon] > fight.coach.json
"""
import argparse
import json
import os
import subprocess
import tempfile

KEYS = ("balance", "distance", "punch_quality", "defence", "footwork", "looks_like_boxing")
PROMPT = """This is a simulated boxing video between two humanoid robots, WHITE and BLUE. It shows several bouts of {bout} seconds
each, one after another (bout N starts at (N-1)*{bout} s). Ignore the on-screen text. Judge it as a boxing coach would. Be blunt.
Only report what you can see; say "unclear" where you cannot tell.
For each bout: who looks better; any fall (who, at what second, and why: a punch, a tangle, or lost balance alone); seconds spent
pressed chest-to-chest or tangled; clean punches seen by each (hand, head or body); any slip, dodge or block; footwork; stance.
Then score the whole video 0-10 on: balance (stay on feet, upright), distance (box at arm's length rather than smother),
punch_quality (clean, extended, from a stance, hand returns), defence (guard up, slips, blocks), footwork (purposeful steps,
angles), looks_like_boxing. Give one sentence of reason per score.
Then coach them. For each of the most visible faults (three to five, most important first) give: fault (what you see),
when (two or three timestamps where it is clearest), mechanics (what the body is doing wrong, in terms of stance, weight,
hips, shoulders, hands, feet), likely_cause (what kind of training incentive would produce this habit), drill (what you would
have them practise), and sign_of_progress (one thing that could be counted from the fight to show it is improving).
Finally say what, if anything, they do well and should keep."""
BOUT = {"type": "OBJECT", "required": ["bout", "better", "falls", "tangled_seconds", "clean_punches_white", "clean_punches_blue", "defence_seen", "footwork", "stance"],
        "properties": {"bout": {"type": "INTEGER"}, "tangled_seconds": {"type": "NUMBER"}, "clean_punches_white": {"type": "INTEGER"}, "clean_punches_blue": {"type": "INTEGER"}}
        | {k: {"type": "STRING"} for k in ("better", "falls", "defence_seen", "footwork", "stance")}}
SCHEMA = {"type": "OBJECT", "required": ["bouts", "scores", "reasons", "faults", "keep"], "properties": {
    "bouts": {"type": "ARRAY", "items": BOUT},
    "scores": {"type": "OBJECT", "required": list(KEYS), "properties": {k: {"type": "INTEGER"} for k in KEYS}},
    "reasons": {"type": "OBJECT", "properties": {k: {"type": "STRING"} for k in KEYS}},
    "faults": {"type": "ARRAY", "items": {"type": "OBJECT", "required": ["fault", "when", "mechanics", "likely_cause", "drill", "sign_of_progress"],
                                          "properties": {k: {"type": "STRING"} for k in ("fault", "when", "mechanics", "likely_cause", "drill", "sign_of_progress")}}},
    "keep": {"type": "STRING"}}}

if __name__ == "__main__":
    from gemini import ask

    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--bout", type=float, default=9.0, help="seconds per bout in the video")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--model", default="gemini-4-neon")
    a = ap.parse_args()
    small = os.path.join(tempfile.mkdtemp(), "fight.mp4")          # under the 20 MB inline limit
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a.video, "-vf", "scale=960:-2", "-c:v", "libx264", "-crf", "27", small], check=True)
    print(json.dumps(ask(small, PROMPT.format(bout=a.bout), SCHEMA, a.model, a.fps), indent=1))
