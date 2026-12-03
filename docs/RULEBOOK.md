# Robot fight league: rulebook
> Written by Gemini Neon as an outside reviewer on 25 Nov 2026 from the full project record and code, then checked by the assistant.
> Corrections made after checking: the health check is HOURLY (the owner changed it from 30 minutes on 24 Nov: "increase that… to one hour or 1.5 hours"), and line numbers refer to the code as it stood that day.


### What "better" means (evaluation gates)
1. Never call a fighter "better" unless it beats the prior best on BOTH the held-out opponent panel (`panel2.tsv`) AND the video coach (`eyes/coach.py`, 10 fps) without any coach sub-score regressing. *(14, 18, 25 Nov)*
2. Watch a rendered clip (`brain_play.py`) whenever a score jumps; never trust training-log metrics to rank fighters. *(14, 25 Nov)*
3. Every panel evaluation must report visual/stability metrics (`white_down`, `blue_down`, `floor_time`, `tangled`, `lean_deg`, `jerk`, `flat_feet`, mutual-damage share) alongside net impulse, using mirrored red/blue starts. *(14, 25 Nov)*
4. Held-out panel opponents must NEVER appear in training `--anchors`; retire `--clips` as a headline score and never use `brain_play.py --clips` to grade a fighter. *(14, 20, 25 Nov)*
5. Pair video judging (`eyes/coach.py` / `eyes/judge.py`) with simulator ground truth (`eyes/notation.py` + `eyes/evaluate.py`); treat video models as viewers, not physics truth. *(18 Nov)*
6. Record code commit, env flags (`ROBOT`, `SEE`, `VIEW`, `ROCK`, `FIGHT_CFG`), and IST timestamp on every panel row and coach report. *(13, 25 Nov)*

### Training stability
7. Use a fixed low learning rate (`1e-4`), a per-round KL cap (`0.02`), a hard `log_std` cap, and 25–50 critic-only warm-up updates after any reward or opponent-pool change. *(13, 25 Nov)*
8. On `--resume` across a reward or architecture change, reset optimizer momentum and run critic warm-up; never blindly reload stale Adam state. *(13, 25 Nov)*
9. Preserve human-like motion: never cut `--stay`, `--prior`, or `--steady` without verifying `jerk`, `flat_feet`, `lean_deg`, `intent_step`, and `eyes/coach.py` scores. *(20, 25 Nov)*
10. Change one experimental variable at a time; prove it in a 10-min smoke and 40-min gate run before launching a full run. *(22, 25 Nov)*

### Reward design
11. Check every new reward for both failure modes: mutual-trading loops (high landed + high taken + high `tangled`) and standoffs (zero contact). *(14 Nov)*
12. Score strikes using true directional closing speed and actual colliding body pairs (never `secondary_policy="any"` and never proximity-guessed links); scale force/impulse thresholds to the active robot (`H2`: `J_SOFT=8, J_FULL=30`). *(14, 18 Nov)*
13. Enforce a referee clinch break (0.5–1.0 s chest-to-chest separation) and match training fall height (`FALL_Z`) to evaluation fall height. *(13, 14 Nov)*
14. Make terminal/end-of-bout rewards visible to the learner (`GAMMA` and critic clock inputs calibrated so start-of-bout discount is not negligible). *(14, 25 Nov)*
15. Keep `ROCK` (stagger) OFF unless fighters have working get-ups, H2 thresholds are set, and the owner approves; never film or score with `ROCK` on without disclosing it. *(18, 25 Nov)*
16. Current architecture target: Unitree H2 main body (G1 second), frozen motion tracker + continuous 0.02 s duplex transformer + slow-clock coach stream; aim for publishable ablations. *(17, 19 Nov)*

### Machines, cost and scheduling
17. Stay within the daily compute budget; touch only this project's own cloud resources. *(18 Nov)*
18. Keep GPUs saturated (default 2 runs per A100; do not stop idle L4 VMs mid-session due to stockout) and never render clips on a GPU running training. *(12, 18, 24 Nov)*
19. Act as a smart scheduler: never sit idle waiting for a run—advance independent code, evals, profiling, Neon consults, or research in parallel. *(25 Nov)*
20. Before any long run, check VM `lastStartTimestamp` against the 14 h max-run-duration, chain follow-up/eval steps on the VM via script + `nohup`, and run the hourly health check (`CronCreate`; owner set 1 to 1.5 h on 24 Nov). *(19, 23 Nov)*
21. Never run raw `pkill -f` over SSH with a pattern matching the command itself; use PID files or remote scripts, and quote `"${m}:path"` in zsh. *(12–23 Nov)*
22. Profile with `cProfile` before guessing speed bottlenecks; report speedups with measured s/iter numbers. *(22, 25 Nov)*

### Data and licensing
23. Never put LAFAN1, AMASS, BONES-SEED or other non-commercial datasets or weights in the repository. Films of fighters trained on non-commercial research data are published only as non-commercial research results, with the dataset credited. *(11, 16, 17 Nov; 3 Dec)*
24. Keep YouTube/broadcast source videos in scratch only (never in repo or published videos); no SMPL non-commercial body models (use GEM-X/SOMA). *(17 Nov)*
25. In the public repository: no credentials or secret paths, no restricted data or weights. *(14 Nov)*

### Communication with the owner
26. Report all times in IST, never UTC. *(13 Nov)*
27. Always report when a tool/practice is changed or dropped, exact flags (`ROCK`, `SEE`, `VIEW`), both panel and coach scores, and any unconfirmed rule choices before relying on them. *(17, 18, 25 Nov)*
28. Keep `videos.html` (plain HTML, not artifact), `architecture.html`, and ~5 learning-stage clips per candidate run updated for owner review. *(11, 12, 13 Nov)*

### Research and outside models
29. Consult Gemini Neon routinely (free account creds) on RL, optimization, and robotics decisions, and GPT Astra 6.2 when seeking consensus; pass code+brief scratch folders only (no creds, no licensed data) and verify all claims in code. *(22, 24, 25 Nov)*
30. Run a short literature/library sweep every ~3 days or before starting a new sub-problem, verifying abstract-level claims against code before adopting. *(25 Nov)*

---

