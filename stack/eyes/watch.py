"""Second pair of eyes: a video model watches one round and writes it down beat by beat.

  python watch.py round.mp4 [--fps 10] [--model gemini-4-hydrogen] > round.watch.json

The answer is a viewer's account, not ground truth: check its hits against the simulator's contact log before trusting it.
Uses Vertex AI through gcloud (project and profile from the environment: WATCH_PROJECT, CLOUDSDK_ACTIVE_CONFIG_NAME).
"""
import argparse
import json

PROMPT = """This is a simulated sparring round between two humanoid robots, WHITE and BLUE, seen from the side.
Watch closely and write down what happens, one entry per second of video, in order.
For each second and each fighter give:
- action: what it is doing in a few words (e.g. "steps forward", "right straight punch", "front kick with left leg", "stands still", "stumbles")
- target: what the action is aimed at on the opponent ("head", "chest", "legs", "none")
- result: "lands clean", "glances", "blocked", "misses", "no attack"
- rating: 1-5, how good a fighting choice and execution that was (1 pointless or clumsy, 5 clean and effective)
Then give overall notes: does it look like a real fight, what looks wrong or unnatural (roaming, not facing each other,
jerky changes of movement, hits that seem to come from nowhere), and the three most important moments with timestamps.
Only report what you can see. If you cannot tell, say "unclear"."""

SIDE = {"type": "OBJECT", "properties": {k: {"type": "STRING"} for k in ("action", "target", "result")} | {"rating": {"type": "INTEGER"}},
        "required": ["action", "target", "result", "rating"]}
SCHEMA = {"type": "OBJECT", "required": ["beats", "looks_like_a_fight", "problems", "key_moments"], "properties": {
    "beats": {"type": "ARRAY", "items": {"type": "OBJECT", "required": ["second", "white", "blue"],
                                         "properties": {"second": {"type": "INTEGER"}, "white": SIDE, "blue": SIDE}}},
    "looks_like_a_fight": {"type": "STRING"}, "problems": {"type": "ARRAY", "items": {"type": "STRING"}},
    "key_moments": {"type": "ARRAY", "items": {"type": "STRING"}}}}

if __name__ == "__main__":
    from gemini import ask

    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--model", default="gemini-4-hydrogen")
    a = ap.parse_args()
    print(json.dumps(ask(a.video, PROMPT, SCHEMA, a.model, a.fps), indent=1))
