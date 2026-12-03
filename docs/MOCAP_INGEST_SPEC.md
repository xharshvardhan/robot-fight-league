# New-Motion Ingestion, Prompting & Stage 0 Gate Spec

Prepared ahead of any owner decision on [MOCAP_REQUEST.md](file://lead/MOCAP_REQUEST.md). Requires zero tokens and zero downloads; ready to execute immediately if new motion is authorized.

## 1. Exact Text Prompts for Missing Moves (30 Prompts, 50 Hz)
Target style: orthodox professional boxer inspired by Muhammad Ali and Sugar Ray Leonard — loose upright stance, balls-of-feet bounce, crisp hip/shoulder rotation, immediate cheekbone guard return, zero flat-footed lunging. Generate/capture 4–8 s per clip (~180–300 s per category).

### A. Fast Snapping Jabs & Lead Hooks (Need 180 s each)
1. "Orthodox pro boxer bouncing lightly on balls of feet, fires three crisp snapping left jabs straight to head height and retracts hand immediately to cheekbone, right guard glued to chin."
2. "Orthodox boxer steps in half a pace with a sharp stiff left jab to head height, then springs back out of range in balanced stance."
3. "Orthodox boxer drops knees slightly and snaps a fast left jab to solar plexus body height, returning immediately to high guard."
4. "Orthodox boxer pivots lead foot and whips a tight horizontal left hook at head height with hip turn, right hand pinned to jaw, rapid guard recovery."
5. "Orthodox boxer dips knees and digs a tight left hook to liver/body height, snapping straight back to upright guard."
6. "Orthodox boxer throws a double left jab (high-high then low-high) while gliding forward lightly on balls of feet."

### B. Crisp Crosses & Uppercuts (Need 180 s each)
7. "Orthodox boxer pivots rear heel and drives a straight snapping right cross directly to chin height, left hand tight on cheek, clean instant retraction."
8. "Orthodox boxer bends knees and drives a straight right cross to body height while keeping head off the centerline, returning to high guard."
9. "Orthodox boxer drops front shoulder slightly and fires a crisp compact lead left uppercut rising cleanly to chin height, then snaps back to guard."
10. "Orthodox boxer loads rear hip slightly and drives an explosive rear right uppercut straight up to chin height, left hand locked to jaw."
11. "Orthodox boxer throws alternating single head-height right cross and low body cross from light-footed guard bounce."
12. "Orthodox boxer fires a quick counter rear uppercut immediately after a slight knee dip, snapping back into tight high guard."

### C. Light-Footed Circling, Angles & Pivots (Need 300 s)
13. "Muhammad Ali style boxer bouncing lightly on the balls of both feet in orthodox guard, circling smoothly to the left in a 90-degree arc while facing center."
14. "Sugar Ray Leonard style boxer bouncing lightly on toes, circling briskly to the right in a 90-degree arc without crossing feet, hands high."
15. "Orthodox boxer executes a sharp 45-degree lead-foot pivot to the left to cut an angle around an opponent, staying balanced in high guard."
16. "Orthodox boxer executes a sharp 45-degree pivot to the right, resetting stance smoothly on balls of feet."
17. "Orthodox boxer performs rapid in-and-out pendulum footwork bounce: darts forward 40 cm, immediately springs back 40 cm on balls of feet."
18. "Orthodox boxer alternates lateral glide left, sudden stop, lateral glide right with lively ankle unweighting and upright torso."

### D. Deep Slips, Ducks & Slip-and-Counters (Need 240 s)
19. "Orthodox boxer bends knees and rotates shoulders to slip head sharply 25 cm left outside an incoming straight punch, hands glued to cheeks."
20. "Orthodox boxer slips head sharply 25 cm right outside an incoming jab while loading rear hip, upright balanced base."
21. "Orthodox boxer bends knees into a deep 25 cm duck and U-shaped bob-and-weave roll from left to right under a hook, staying upright without hinging waist forward."
22. "Orthodox boxer slips sharply right and immediately counters with a snapping right cross to head height, returning cleanly to guard."
23. "Orthodox boxer slips sharply left and immediately counters with a tight lead left hook to head height."
24. "Orthodox boxer rolls under a hook (deep weave) and comes up firing a crisp rear uppercut to chin height."

### E. Multi-Punch Combinations & Feints (Need 300 s)
25. "Orthodox boxer bounces lightly, snaps a fast 1-2 jab-cross combo to head height with full hip rotation and immediate step-out."
26. "Orthodox boxer fires a crisp 1-2-3 combo (left jab, right cross, tight left hook to head) with fluid weight transfer and tight guard return."
27. "Orthodox boxer throws a 1-1-2 double-jab right-cross combo while stepping in smoothly, then pivots 30 degrees left."
28. "Orthodox boxer throws a head jab, dips knees into a body cross, and finishes with a sharp lead left hook to the head."
29. "Orthodox boxer throws a quick left jab, right uppercut, left hook three-punch combination at close-mid range, snapping straight back to guard."
30. "Orthodox boxer throws two sharp shoulder/head feints to draw a reaction, then explodes with a fast 1-2 combo and lateral exit."

---

## 2. Retarget-and-Check Pipeline (G1 / SOMA / BVH -> H2)
1. **Joint & Scale Mapping:**
   - **Kimodo-G1-RP (34-DoF Unitree G1 CSV -> 29-DoF H2):** Map matching revolute joints directly (12 legs, 3 waist, 14 arms); drop extra G1 hand/neck DoFs; scale root translation linearly by `H2_HEIGHT / G1_HEIGHT = 1.35`; align ground plane so minimum ankle/sole contact sits at `z = 0.0` (no floating > 3 cm, no floor penetration > 2 cm).
   - **SOMA / Commercial Optical BVH:** Retarget via existing BlinkMimic kinematics solver to H2 URDF joint limits, resample via cubic spline to exact `50 Hz`, filter high-frequency capture noise (`Butterworth 12 Hz` zero-phase) before computing finite-difference `qvel`.
2. **Automatic Labelling & Symmetry Audit:**
   - Run `tracker/label_moves.py` to verify intended move class matches kinematics, verify zero NaNs / joint-limit violations, and strip lead-in/lead-out dead frames (> 0.5 s idle).

---

## 3. Locked Stage 0 Clip Acceptance Gate (`tracker/mocap_gate.py`)
Every incoming clip MUST pass ALL universal bars + its category bar BEFORE entering `data/box_h2_v2`:

| Check | Locked Threshold | Why |
|---|---|---|
| **Upright & Grounded** | `min(root_z) >= 0.65 * SIZE` (`0.878 m`), `p99(lean_deg) <= 32°`, `NaN == 0` | Rejects falls, crouch-kneels, and broken retargets |
| **Kinematic Smoothness** | Reference `joint_jerk <= 35.0 rad/s²` (median), `max_qvel <= 25 rad/s` | Rejects noisy/popping mocap before training |
| **Frozen Tracker Replay (`h2_v1`)** | `down == 0.0%`, `jerk <= 35.0`, `flam19 <= 0.10%`, `flam15 <= 1.0%`, median root pos err `<= 0.12 m` | Proves H2 physics can track the clip cleanly without falling or flamingoing |
| **Category: Strikes** | Peak fist speed `>= 4.0 m/s`, peak reach forward `>= 0.48 m`, post-peak return within `<= 0.35 s`, non-punching hand stays near guard | Prevents slow shoves, dead wind-ups, and parked arms |
| **Category: Circling / Footwork** | Mean planar speed `>= 0.45 m/s` OR yaw/arc `>= 25°/s`, `both_feet_planted <= 0.78` | Rejects flat-footed shuffles |
| **Category: Slips / Ducks** | Orthogonal head shift `>= 20 cm` (lateral or downward drop), `lean_deg <= 32°` | Rejects shallow nods (`-7 cm`) and off-balance tipping |
| **Category: Combos** | `>= 2` distinct alternating-hand speed peaks `>= 3.8 m/s` within `0.8 s` | Verifies true chained multi-punch rhythm |
