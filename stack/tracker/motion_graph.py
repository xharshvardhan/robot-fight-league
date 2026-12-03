"""Motion graph over the clip library: the fight layer's action space.

At a decision point the reference motion is at some frame f. The fight layer may let the clip run on, or jump to one
of K other places in the library whose pose and velocity are close to the pose at f, so the body can follow the jump.
Each option is described to the fight layer by what it does over the next second (how far each hand and foot reaches,
where the body ends up), not by an index, so clips can be added to the library without changing the network.

  graph = build(motion, kin_names)      # motion: blinkmimic MotionLib
  graph["next"][f]    (K,) frames one may jump to from f         graph["cost"][f]  (K,) pose distance of each jump
  graph["summary"][g] (D,) what following the library from g does over the next HORIZON frames
  graph["track"][g]   (10,4,3) where each hand and foot is every 0.1 s of that second, in the heading frame at g
                      (x, y from the root at g; z is height above the floor), so the ring can ask "will this reach him?"
"""
import os
import torch

from blinkmimic.rotations import mv3, yaw_mat

HORIZON = 50        # frames (1 s) a move is described by and committed to
STRIDE = 5          # jump targets are every 5th frame (0.1 s)
BIN = 50            # at most one target per clip per second, so the K options are different moves, not neighbours
EXCLUDE = 25        # no jumps to within half a second of where the clip already is


def pose_features(m) -> torch.Tensor:
    """What must match for the body to survive a jump: joints, joint speeds, height, tilt, root velocity."""
    Rt = m.root_R.transpose(-1, -2)
    return torch.cat((m.q, 0.1 * m.qd, 2.0 * m.root_p[:, 2:3], 2.0 * Rt[:, :, 2], 0.5 * m.root_v_local, 0.2 * m.root_w_local), -1)


def summaries(m, names: list[str]):
    """Per frame: over the next HORIZON frames, in the heading frame at that frame: the furthest forward, sideways
    and highest each hand and foot gets, the lowest the pelvis gets, and where the root ends up (x, y, turn)."""
    F = m.num_frames
    idx = [names.index(b) for b in sorted((b for b in names if "wrist_yaw" in b or "ankle" in b), key=lambda b: ("ankle" in b, "right" in b))]   # hands then feet, left first
    end = m.clip_end[m.clip_id]
    fut = torch.minimum(torch.arange(F, device=m.device)[:, None] + torch.arange(1, HORIZON + 1, device=m.device), end[:, None])  # (F,H)
    out, track = [], []
    for s in range(0, F, 4096):
        f = torch.arange(s, min(s + 4096, F), device=m.device)
        H = yaw_mat(m.root_R[f])
        Ht = H.transpose(-1, -2)[:, None, None]
        limbs = mv3(Ht, m.body_p[fut[f]][:, :, idx] - m.root_p[f][:, None, None])   # (B,H,4,3)
        root = mv3(Ht[:, 0], m.root_p[fut[f]] - m.root_p[f][:, None])               # (B,H,3)
        fwd = mv3(Ht[:, 0, 0], m.root_R[fut[f, -1]][:, :, 0])
        t = limbs[:, STRIDE - 1::STRIDE].clone()
        t[..., 2] += m.root_p[f][:, None, None, 2]
        track.append(t)
        out.append(torch.cat((limbs[..., 0].amax(1), limbs[..., 1].abs().amax(1), limbs[..., 2].amax(1),
                              m.root_p[fut[f]][:, :, 2].amin(1, keepdim=True), root[:, -1, :2], torch.atan2(fwd[:, 1], fwd[:, 0])[:, None]), -1))
    return torch.cat(out), torch.cat(track)   # (F, 16), (F, 10, 4, 3)


def build(m, names: list[str], K: int = 15) -> dict:
    feat = pose_features(m)
    F = m.num_frames
    frames = torch.arange(F, device=m.device)
    ok = (frames % STRIDE == 0) & (frames + HORIZON <= m.clip_end[m.clip_id])   # a target needs a full move after it
    tgt = frames[ok]
    bin_of = m.frame_bin[tgt]                                                    # 1 s bins, unique per clip
    nb = int(m.num_bins)
    nxt, cost = [], []
    step = max(64, min(2048, int(2e8 // (K * len(tgt)))))                      # keeps the (frames, K, targets) table below in memory on big clip sets
    for s in range(0, F, step):
        f = frames[s:s + step]
        d = torch.cdist(feat[f], feat[tgt])                                      # (B,T)
        near = (m.clip_id[tgt][None] == m.clip_id[f][:, None]) & ((tgt[None] - f[:, None]).abs() < EXCLUDE)
        d = d.masked_fill(near, float("inf"))
        best = torch.full((len(f), nb), float("inf"), device=m.device)
        best.scatter_reduce_(1, bin_of[None].expand(len(f), -1), d, "amin")       # best target in each bin
        c, b = best.topk(K, largest=False)
        # which target achieved that minimum
        hit = (d[:, None, :] == c[:, :, None]) & (bin_of[None, None, :] == b[:, :, None])
        nxt.append(tgt[hit.float().argmax(-1)])
        cost.append(c)
    summary, track = summaries(m, names)
    return {"next": torch.cat(nxt), "cost": torch.cat(cost), "summary": summary, "track": track}


if __name__ == "__main__":   # PYTHONPATH=src python motion_graph.py data/cmu_fight58
    import sys

    from blinkmimic.kinematics import Kinematics
    from blinkmimic.motion import MotionLib
    from blinkmimic.robot import get_robot

    robot = get_robot(os.environ.get("ROBOT", "g1"))
    m = MotionLib.from_dir(sys.argv[1], robot, Kinematics(robot, "cuda:0"), "cuda:0")
    g = build(m, list(robot.tracked_bodies))
    c = g["cost"]
    print(f"{m.num_frames} frames, {len(m.names)} clips; jump cost: best {c[:, 0].median():.2f} (median), "
          f"15th option {c[:, -1].median():.2f}; share of frames whose best jump leaves the clip: "
          f"{(m.clip_id[g['next'][:, 0]] != m.clip_id).float().mean():.2f}")
    f = int(m.clip_start[m.names.index("boxing_14_01")]) + 500
    for k in range(5):
        j = int(g["next"][f, k])
        print(f"  from boxing_14_01 @10.0s -> {m.names[int(m.clip_id[j])]} @{(j - int(m.clip_start[m.clip_id[j]])) / 50:.1f}s  cost {c[f, k]:.2f}")
    torch.save({k: v.cpu() for k, v in g.items()}, "motion_graph.pt")
