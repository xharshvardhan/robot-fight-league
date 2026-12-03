#!/bin/bash
# One script per machine: train -> panel -> one idle-guarded shutdown.
# League run 1: from the best all-rounder (add1b), three opponents per round chosen in favour of those that still win,
# with the brawler (view1) and the old best (view3) kept in the pool for good. Scored on the fixed panel at rounds 75 and 150.
export VIEW=140
cp ~/new/*.py ~/blinkmimic/tools/
L=~/blinkmimic/logs
bash ~/train.sh league1 --resume $L/add1b/pilot_0150.pt --aim --add --balance --left 2.0 --foes 3 --anchors $L/view1/pilot_0150.pt,$L/view3/pilot_0150.pt \
  --steady 0.15 --selfplay --delay 5 --taken 0.05 --kd 15 --ticks 450 --face 0.05 --wild 0.3 --envs 384 --iters 150
sleep 300
if ! grep -q '^{"it": 1,' ~/league1.train; then echo "FAILED TO START" > ~/league1.status; tail -8 ~/league1.train >> ~/league1.status; sleep 1200; sudo shutdown -h now; fi
until [ -f $L/league1/pilot_0075.pt ]; do sleep 30; done
bash ~/panel.sh league1_075=logs/league1/pilot_0075.pt > ~/panel.out 2>&1
until grep -q '^{"it": 149,' ~/league1.train; do sleep 30; done; sleep 20
bash ~/panel.sh league1_150=logs/league1/pilot_0150.pt >> ~/panel.out 2>&1
echo DONE > ~/league1.status
sleep 2400                                                       # idle guard: stop the machine if nothing is using the GPU 40 minutes later
[ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && sudo shutdown -h now
