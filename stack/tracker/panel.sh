#!/bin/bash
# The fixed opponent panel: the one test that says whether a fighter is better.
# Each fighter meets four fixed opponents, 256 bouts of 9 s each, same seed, training-style starts,
# independent random hand instructions for both sides, plain impulse (no head doubling), no jitter.
#   bash panel.sh <name>=<checkpoint> [<name>=<checkpoint> ...]   -> one line per match in ~/panel.tsv
export VIEW=140
TOOLS=${TOOLS:-tools}                                            # which copy of the code to score with
cd ~/blinkmimic && export PATH=$HOME/.local/bin:$PATH PYTHONPATH=src:$TOOLS MUJOCO_GL=egl ROBOT=h2 BM_CONTACT_Z=0.065
B="--ckpt logs/h2_v1/ckpt_008000.pt --motion_dir data/box_h2 --lang logs/move_v1.pt --delay 5 --bouts 256 --seconds 9 --mix --cmd rand --foe_cmd rand --seed 0 --out none $JIT"                       # JIT=--jitter scores the fighter with its exploration jitter left on
ANCHORS="brawler=logs/view1/pilot_0150.pt best=logs/view3/pilot_0150.pt clips= self=SELF"
OUT=${PANEL_OUT:-$HOME/panel2.tsv}                                # panel2: adds what a viewer sees first (falls, time on the floor, time smothering, lean)
[ -f $OUT ] || printf "fighter\topponent\tlanded\ttaken\tnet\twin_rate\tleft_arm\tjerk\tflat_feet\twhite_down\tblue_down\tfloor_time\ttangled\tlean_deg\n" > $OUT
ONE=$(mktemp)                                                    # one scratch file per panel, so two panels at once cannot mix their lines
for f in "$@"; do
  name=${f%%=*}; P=${f#*=}
  for o in $ANCHORS; do
    on=${o%%=*}; O=${o#*=}; [ "$O" = SELF ] && O=$P
    grep -q "^$name	$on	" $OUT && continue
    .venv/bin/python $TOOLS/brain_play.py $B --brain $P ${O:+--foe $O} 2>&1 | grep -a '^{"bouts"\|^steadiness' > $ONE
    .venv/bin/python - "$name" "$on" "$ONE" <<'E' >> $OUT
import json, sys
l = open(sys.argv[3]).read().splitlines()
if len(l) < 2:
    print(f"{sys.argv[1]}\t{sys.argv[2]}\tFAILED")
else:
    a, s = json.loads(l[0]), json.loads(l[1].split(":", 1)[1])
    print("\t".join(map(str, (sys.argv[1], sys.argv[2], a["white_landed_Ns"], a["blue_landed_Ns"], a["white_net_Ns"], a["white_wins_on_impulse"],
                              a["white_left_arm_share"], s["joint_jerk_rad_s2"], s["both_feet_planted"],
                              a["white_ever_down"], a["blue_ever_down"], a["floor_time"], a["tangled_time"], s["lean_deg"]))))
E
  done
done
echo PANEL_DONE >> ~/panel.log
