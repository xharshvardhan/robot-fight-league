"""Per-action judging. The simulator knows exactly when each strike attempt happens (notation.py); this cuts a short
slow-motion clip around each one and has the video model judge that single action. Timing comes from the simulator,
the opinion from the viewer.

  python judge.py fight.mp4 notation.json --round 0 --out judged.json     # fight.mp4: rounds back to back, --seconds each
"""
import argparse
import json
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

from gemini import ask

PROMPT = """Slow-motion clip (4x slower than real time) from a simulated sparring match between two humanoid robots.
WHITE is the pale robot, BLUE is the blue one. Around the middle of the clip, {who} moves its {limb} quickly toward the opponent.
Judge that one action by {who} only.
- is_strike: is it a deliberate-looking strike (true), or just an arm or leg moving as part of stepping, balancing or a pose (false)?
- kind: e.g. "jab", "straight", "hook", "front kick", "roundhouse", "knee", "push", "flail", "not a strike"
- target: the part of the opponent it is going for: "head", "chest", "belly", "arms or guard", "legs", "nothing"
- result: "lands clean", "glances", "blocked on the guard", "misses", "not a strike"
- defender: what the opponent does about it: "nothing", "blocks", "moves away", "hits back", "was not facing"
- natural: 1-5, how natural and balanced the movement looks (1 broken or stumbling, 5 like a trained fighter)
- quality: 1-5, how good a fighting action this was overall (1 pointless, 5 clean, well-timed and effective)
- note: one short sentence on what a spectator would notice.
Only report what you can see; if you cannot tell, choose the more cautious answer."""
S = {"type": "STRING"}
SCHEMA = {"type": "OBJECT", "required": ["is_strike", "kind", "target", "result", "defender", "natural", "quality", "note"],
          "properties": {"is_strike": {"type": "BOOLEAN"}, "kind": S, "target": S, "result": S, "defender": S,
                         "natural": {"type": "INTEGER"}, "quality": {"type": "INTEGER"}, "note": S}}

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("notation")
ap.add_argument("--round", type=int, default=0)
ap.add_argument("--seconds", type=float, default=20.0, help="length of each round in the video")
ap.add_argument("--top", type=int, default=100, help="pixels of overlay to crop off the top")
ap.add_argument("--model", default="gemini-4-hydrogen")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
attempts = json.load(open(a.notation))[str(a.round)]["attempts"]
attempts = attempts[:a.limit] if a.limit else attempts
tmp = tempfile.mkdtemp()


def judge(i):
    x = attempts[i]
    clip = f"{tmp}/{i}.mp4"
    start = max(a.round * a.seconds + x["t"] - 0.5, a.round * a.seconds)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-t", "1.4", "-i", a.video,
                    "-vf", f"crop=iw:ih-{a.top}:0:{a.top},setpts=4*PTS", "-an", "-c:v", "libx264", "-crf", "20", clip], check=True)
    try:
        return x | {"judge": ask(clip, PROMPT.format(who=x["who"], limb=x["limb"]), SCHEMA, a.model)}
    except Exception as e:  # noqa: BLE001
        return x | {"judge": {"error": str(e)[:200]}}


with ThreadPoolExecutor(8) as ex:
    out = list(ex.map(judge, range(len(attempts))))
json.dump(out, open(a.out, "w"), indent=1)
for x in out:
    j = x["judge"]
    print(f"{x['t']:5.2f} {x['who']:5} {x['limb']:10} sim: {x['outcome'][:34]:34} | viewer: " + (j.get("error") or f"{j['kind']}, {j['target']}, {j['result']}, def {j['defender']}, nat {j['natural']} q {j['quality']} - {j['note']}")[:170])
