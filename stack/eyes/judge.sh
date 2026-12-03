#!/bin/bash
# The laptop half of scoring a checkpoint: the video coach on both films, and per-punch notation on the logged bouts.
#   bash eyes/judge.sh <folder with NAME_self.mp4, NAME_old.mp4, NAME_self.npz> <NAME>      -> runs/judge/NAME_*.coach.json, NAME_self.notation.json
D=$(cd "$1" && pwd) && N=$2 && cd "$(dirname "$0")" && O=../runs/judge
for k in self old; do
  ffprobe -v error -show_entries format=duration -of csv=p=0 $D/${N}_$k.mp4 > /dev/null || { echo "$k film unreadable"; continue; }
  for try in 1 2; do          # the coach sometimes times out or answers with broken JSON: one retry
    WATCH_PROJECT=<your-gcp-project> timeout 400 python3 coach.py $D/${N}_$k.mp4 > $O/${N}_$k.coach.json 2> /dev/null
    python3 -c "import json,sys; s=json.load(open('$O/${N}_$k.coach.json'))['scores']; print('$N $k coach', '/'.join(str(s[x]) for x in ('balance','distance','punch_quality','defence','footwork','looks_like_boxing')))" 2> /dev/null && break
  done
done
[ -f $D/${N}_self.npz ] && ROBOT=h2 ../motions/.venv/bin/python notation.py $D/${N}_self.npz --json $O/${N}_self.notation.json | tail -15
