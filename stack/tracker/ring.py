"""The ring: two G1s whose bodies are a frozen motion tracker, and a fight layer that picks what each body does.

Runs inside a BlinkMimic checkout (PYTHONPATH=src:tools). The fighters take turns: every DECIDE control steps (0.5 s)
one of them either lets its reference clip run on or jumps to one of K nearby places in the clip library
(motion_graph.py), and is then committed to that for a second while the other one, half a second later, sees it coming
and answers. The tracker follows whatever reference it is handed. Scoring is the robot damage model: every contact between the two robots is charged to
the body part it lands on, by how fragile that part is on the real G1, on both robots.
"""
import json
import math
import os

import torch
from mjlab.scene import Scene, SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import Simulation
from mjlab.terrains import TerrainEntityCfg

import blinkmimic.networks as networks
import motion_graph
from blinkmimic.dr import XiLayout
from blinkmimic.env import DECIMATION, PHYSICS_DT, make_sim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.motion import CONTROL_DT, MotionLib
from blinkmimic.networks import Policy, policy_kwargs
from blinkmimic.robot import get_robot
from blinkmimic.rotations import mat_to_6d, mat_to_quat, mv3, quat_to_mat

SIDES = ("red", "blue")
OTHER = {"red": "blue", "blue": "red"}
DECIDE = 25                       # control steps between turns (0.5 s); each fighter decides every second turn
# What a hit is worth by where it lands (18 Nov 2026, replaces the real-robot fragility table, which paid most for
# hitting a raised hand): head most, then chest and belly; a hit on a hand or forearm is a block; legs count a little.
# First match wins.
VULN = ((r".*head.*|d435_link|mid360_link|camera", 3.0), (r".*(wrist|hand|elbow).*", 0.1), (r".*ankle.*", 0.1), (r".*knee.*", 0.3),
        (r".*hip.*", 0.5), (r".*shoulder.*", 0.5), (r".*", 1.0))
STRIKER = r".*(wrist|hand|elbow|knee|ankle).*"   # fists, forearms, shins and feet: what one hits with
STRIKE_V = 2.5      # m/s: a striking part moving this fast at impact is doing the hitting and takes nothing
CLOSE_LO = 1.0      # m/s: contacts closing slower than this are leaning or shoving and score nothing; full score at STRIKE_V
# An impact is the impulse over its first 4 steps. Measured 18 Nov 2026 over 30k impacts between two G1s: median
# 4.4 N s, 90th percentile 11.6, 99th 23. So 2 N s scores nothing, 8 N s one unit, capped at two units.
WINDOW, J_SOFT, J_FULL, COOL = 4, 2.0, 8.0, 0.3
HEALTH, FALL_Z = 8.0, 0.30
HIT_MEMORY = 50                   # control steps (1 s): a fall this soon after being hit is a knockdown, otherwise a slip
STEER = 0.6                       # most a fighter's reference is turned toward the opponent per decision [rad]
STAND = ("boxing", "guard", "footwork", "punch", "left_punch")   # clips a round may start from
WIN = 10.0                        # paid for a knockout or knockdown, charged for being knocked out, knocked down or slipping
# Being rocked: a hit worth ROCK_AT or more leaves the fighter who took it with weakened control for ROCK_STEPS
# control steps (its joints hold ROCK of where they are instead of following the tracker), so a hard hit staggers
# and can drop it. Off when ROCK is 0.
ROCK, ROCK_AT, ROCK_STEPS = float(os.environ.get("ROCK", 0)), 1.0, 30
EFFORT = {}                       # "fight-spec" motors: joint-name pattern -> torque limit multiplier, e.g. {"shoulder|elbow|wrist": 3}
STIFF = {}                        # joint-name pattern -> stiffness multiplier (damping follows by its square root, same damping ratio)
ROBOT = os.environ.get("ROBOT", "g1")   # which body: g1, or h2 (1.8 m, 75 kg); SIZE scales the distances that were tuned on the G1
SIZE = {"g1": 1.0, "h2": 1.35}[ROBOT]
FACE_W = 0.0                      # charged each turn a fighter is turned more than 35 degrees away from the opponent
# A reward is data: a training branch overrides any constant above with FIGHT_CFG='{"J_SOFT": 6, "FACE_W": 0.05}'.
globals().update(json.loads(os.environ.get("FIGHT_CFG", "{}")))


def _yaw(a: torch.Tensor) -> torch.Tensor:
    c, s, o, one = torch.cos(a), torch.sin(a), torch.zeros_like(a), torch.ones_like(a)
    return torch.stack((c, -s, o, s, c, o, o, o, one), -1).reshape(a.shape + (3, 3))


def _heading(R: torch.Tensor) -> torch.Tensor:
    return torch.atan2(R[..., 1, 0], R[..., 0, 0])


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


class Ring:
    def __init__(self, n: int, ckpt: str, motion_dir: str, dev: str = "cuda:0", K: int = 15, round_s: float = 15.0, ckpt_blue: str = ""):
        import re

        self.N, self.dev, self.K = n, dev, K
        self.robot = robot = get_robot(ROBOT)
        self.J = robot.num_joints
        self.kin = Kinematics(robot, dev)
        self.motion = m = MotionLib.from_dir(motion_dir, robot, self.kin, dev)
        self.mdp = MDP(self.kin, m, torch.tensor(robot.default_joint_pos_list(), device=dev), XiLayout(robot, dev).dim, robot.sensing)
        self.graph = motion_graph.build(m, list(robot.tracked_bodies), K)
        self.limbs = [robot.tracked_bodies.index(b) for b in sorted((b for b in robot.tracked_bodies if "wrist_yaw" in b or "ankle" in b), key=lambda b: ("ankle" in b, "right" in b))]
        starts = torch.cat([torch.arange(int(m.clip_start[i]) + 50, int(m.clip_end[i]) - 100, 10) for i, nm in enumerate(m.names) if nm.startswith(STAND) and int(m.clip_len[i]) > 200])
        self.starts = starts[(m.root_p[starts.to(dev), 2] > 0.65 * SIZE).cpu()].to(dev)   # upright frames only
        self.max_steps = int(round_s / CONTROL_DT / DECIDE)

        def entity(bit):   # collision geoms touch the floor and the other robot, never their own robot
            cfg = robot.robot_cfg()
            if EFFORT or STIFF:                                # same commands; only the torque ceiling or the spring moves
                import dataclasses
                k = lambda table, x: next((v for pat, v in table.items() if re.search(pat, x.target_names_expr[0])), 1.0)  # noqa: E731
                acts = tuple(dataclasses.replace(x, effort_limit=x.effort_limit * k(EFFORT, x), stiffness=x.stiffness * k(STIFF, x),
                                                 damping=x.damping * k(STIFF, x) ** 0.5) for x in cfg.articulation.actuators)
                cfg.articulation = dataclasses.replace(cfg.articulation, actuators=acts)
            base = cfg.spec_fn

            def spec():
                s = base()
                for g in s.geoms:
                    if g.conaffinity:
                        g.contype, g.conaffinity = bit, 1 | (6 - bit)
                return s

            cfg.spec_fn = spec
            return cfg

        sensors = tuple(ContactSensorCfg(name=f"hit_{s}", primary=ContactMatch(mode="body", pattern=".*", entity=s),
                                         secondary=ContactMatch(mode="subtree", pattern="pelvis", entity=OTHER[s]),
                                         fields=("found", "force"), reduce="netforce", history_length=DECIMATION) for s in SIDES)
        self.scene = Scene(SceneCfg(num_envs=n, env_spacing=0.0, terrain=TerrainEntityCfg(terrain_type="plane"),
                                    entities={"red": entity(2), "blue": entity(4)}, sensors=sensors), device=dev)
        cfg = make_sim(robot)
        cfg.njmax, cfg.nconmax = 2000, 400
        self.sim = Simulation(num_envs=n, cfg=cfg, model=self.scene.compile(), device=dev)
        self.scene.initialize(mj_model=self.sim.mj_model, model=self.sim.model, data=self.sim.data)
        self.sens = {s: self.scene[f"hit_{s}"] for s in SIDES}
        names = [x.split("/")[-1] for x in self.sens["red"].primary_names]
        self.vuln = torch.tensor([next(v for pat, v in VULN if re.fullmatch(pat, x)) for x in names], device=dev)
        self.striker = torch.tensor([bool(re.fullmatch(STRIKER, x)) for x in names], device=dev)
        self.P = len(names)
        bn = [x.split("/")[-1] for x in self.scene["red"].body_names]
        self.arm_ids = [bn.index(x) for x in ("left_shoulder_roll_link", "right_shoulder_roll_link", "left_elbow_link", "right_elbow_link")]
        self.limb_ids = [bn.index(robot.tracked_bodies[i]) for i in self.limbs]      # the hands and feet, as the simulator numbers its bodies
        self.body_of = torch.tensor([bn.index(x) for x in names], device=dev)

        ck = torch.load(ckpt, map_location=dev)
        ca = ck["args"]
        self.G, self.H = ca["goal_frames"], ca["hist"]
        networks.AMP_DTYPE = torch.bfloat16 if ca.get("amp", "none") == "bf16" else None
        w = lambda k: tuple(int(x) for x in ca[k].split(","))  # noqa: E731
        self.pi = Policy(self.mdp.obs_dim, m.goal_dim(self.G), self.J, hist=self.H, enc_hidden=w("enc_hidden"), dec_hidden=w("dec_hidden"),
                         **policy_kwargs(ca, robot)).to(dev)
        self.pi.load_state_dict(ck["pi"])
        self.pi.eval()
        self.pi_blue = None
        if ckpt_blue and ckpt_blue != ckpt:
            ck_b = torch.load(ckpt_blue, map_location=dev)
            ca_b = ck_b["args"]
            assert ca_b["goal_frames"] == self.G and ca_b["hist"] == self.H, "ckpt_blue G/H mismatch"
            wb = lambda k: tuple(int(x) for x in ca_b[k].split(","))  # noqa: E731
            self.pi_blue = Policy(self.mdp.obs_dim, m.goal_dim(self.G), self.J, hist=self.H, enc_hidden=wb("enc_hidden"), dec_hidden=wb("dec_hidden"),
                                  **policy_kwargs(ca_b, robot)).to(dev)
            self.pi_blue.load_state_dict(ck_b["pi"])
            self.pi_blue.eval()
        self.default_q = torch.tensor(robot.default_joint_pos_list(), device=dev)
        self.alpha = torch.tensor(robot.action_scale_list(), device=dev)
        self.xi = torch.zeros(n, self.mdp.xi_dim, device=dev)

        z = lambda *shape: torch.zeros(n, *shape, device=dev)  # noqa: E731
        self.f = {s: torch.zeros(n, dtype=torch.long, device=dev) for s in SIDES}
        self.Y = {s: torch.eye(3, device=dev).repeat(n, 1, 1) for s in SIDES}     # where each reference frame sits in the ring
        self.o = {s: z(3) for s in SIDES}
        self.a_prev = {s: z(self.J) for s in SIDES}
        self.hist = {s: z(self.H, self.mdp.obs_dim) for s in SIDES}
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)
        self.hp = {s: torch.full((n,), HEALTH, device=dev) for s in SIDES}
        self.dz = {s: {k: z(self.P) for k in ("left", "j", "cool", "v", "rel", "by")} | {"was": torch.zeros(n, self.P, dtype=torch.bool, device=dev)} for s in SIDES}
        self.t = torch.zeros(n, dtype=torch.long, device=dev)
        self.rocked = {s: torch.zeros(n, dtype=torch.long, device=dev) for s in SIDES}
        self.since_hit = {s: torch.full((n,), 10 * HIT_MEMORY, dtype=torch.long, device=dev) for s in SIDES}
        self.zone_dmg = {s: z(self.P) for s in SIDES}     # running totals for logging
        self.contacts = None
        self.seen, self.in_view = {}, {}                   # brain.feel: the opponent as each side last saw it
        self.residual = {}
        self.command = {}                                  # move_lang.py: side -> (goal [N, goal_dim], tilt [N, 3, 3]) replaces the clip
        self.force = {}
        self.rec = None                                    # fight_play.py sets a list: per control step, both poses and health
        self.reset(torch.arange(n, device=dev))

    # ------------------------------------------------------------------ state
    def world(self, side):
        e = self.scene[side]
        q = self.sim.data.qpos[:, e.indexing.free_joint_q_adr]
        v = self.sim.data.qvel[:, e.indexing.free_joint_v_adr]
        R = quat_to_mat(q[:, 3:7])
        return q[:, :3].clone(), R, v[:, :3].clone(), mv3(R, v[:, 3:6]), e.data.joint_pos.clone(), e.data.joint_vel.clone()

    def arms_now(self, side):
        """Where the shoulders and elbows are: [N, 4, 3]."""
        return self.scene[side].data.body_link_pos_w[:, self.arm_ids]

    def limbs_now(self, side):
        """Where the hands and feet are and how fast they move, read from the simulator (not recomputed from joint angles): [N, 4, 3] each."""
        d = self.scene[side].data
        return d.body_link_pos_w[:, self.limb_ids], d.body_link_lin_vel_w[:, self.limb_ids]

    def _in_ref(self, side):
        """The fighter's state as its tracker sees it: in the frame its reference clip is anchored in."""
        p, R, v, w, q, qd = self.world(side)
        Yt = self.Y[side].transpose(-1, -2)
        return mv3(Yt, p - self.o[side]), Yt @ R, mv3(Yt, v), mv3(Yt, w), q, qd

    def _anchor(self, side, ids, g, xy, heading):
        """Place the reference so that its root at frame g sits at xy with this heading."""
        m = self.motion
        Y = _yaw(heading - _heading(m.root_R[g]))
        self.Y[side][ids] = Y
        o = torch.zeros(len(ids), 3, device=self.dev)
        o[:, :2] = xy - mv3(Y, m.root_p[g])[:, :2]
        self.o[side][ids] = o
        self.f[side][ids] = g

    def reset(self, ids):
        if len(ids) == 0:
            return
        n, m = len(ids), self.motion
        self.seen = {}                                     # a new bout starts with a fresh look
        self.sim.reset(ids)
        self.scene.reset(ids)
        gap = SIZE * (0.9 + 0.8 * torch.rand(n, device=self.dev))
        for side, sign in zip(SIDES, (-1.0, 1.0)):
            g = self.starts[torch.randint(len(self.starts), (n,), device=self.dev)]
            xy = torch.stack((sign * gap / 2, torch.zeros_like(gap)), -1)
            self._anchor(side, ids, g, xy, torch.full((n,), 0.0 if sign < 0 else math.pi, device=self.dev))
            Y, o = self.Y[side][ids], self.o[side][ids]
            p, R, v, w, q, qd = m.ref_state(g)
            e = self.scene[side]
            e.write_root_link_pose_to_sim(torch.cat((mv3(Y, p) + o, mat_to_quat(Y @ R)), -1), env_ids=ids)
            e.write_root_link_velocity_to_sim(torch.cat((mv3(Y, v), mv3(Y, w)), -1), env_ids=ids)
            e.write_joint_position_to_sim(q, env_ids=ids)
            e.write_joint_velocity_to_sim(qd, env_ids=ids)
            e.set_joint_position_target(q, env_ids=ids)
            self.a_prev[side][ids] = 0.0
            self.hp[side][ids] = HEALTH
            self.since_hit[side][ids] = 10 * HIT_MEMORY
            self.rocked[side][ids] = 0
            for k in ("left", "j", "cool", "v", "rel", "by"):
                self.dz[side][k][ids] = 0.0
            self.dz[side]["was"][ids] = False
        self.fresh[ids] = True
        self.t[ids] = 0
        self.sim.forward()

    # ------------------------------------------------------------------ what the fight layer sees
    def _aim(self, me, op):
        """The heading a fighter's reference gets at its decision: turned toward the opponent, by at most STEER."""
        bearing = torch.atan2(op[0][:, 1] - me[0][:, 1], op[0][:, 0] - me[0][:, 0])
        return _heading(me[1]) + _wrap(bearing - _heading(me[1])).clamp(-STEER, STEER)

    def _reach(self, frames, heading, mover, target):
        """How close each hand and foot comes to the target's pelvis or chest over the next second if the mover's
        reference runs from `frames` [N, M] with this heading, and how far from the target the mover ends up."""
        A = _yaw(heading).transpose(-1, -2)
        pts = torch.stack((target[0], target[0] + 0.35 * SIZE * target[1][:, :, 2]), 1)                  # pelvis, chest
        flat = torch.cat((mover[0][:, :2], torch.zeros_like(mover[0][:, :1])), -1)
        tgt = mv3(A[:, None], pts - flat[:, None])                                                # [N, 2, 3]
        tr = self.graph["track"][frames]                                                          # [N, M, 10, 4, 3]
        near = (tr[..., None, :] - tgt[:, None, None, None]).norm(dim=-1).amin((2, 4))            # [N, M, 4]
        end = (self.graph["summary"][frames][..., 13:15] - tgt[:, None, 0, :2]).norm(dim=-1, keepdim=True)
        return torch.cat((near, end), -1)

    def obs(self, side):
        """(state [N, S], options [N, K+1, D]). Everything is in the fighter's own heading frame."""
        me, op = self.world(side), self.world(OTHER[side])
        Ht = _yaw(_heading(me[1])).transpose(-1, -2)
        mine = self.kin.forward(*me)[0][:, self.limbs]
        theirs = self.kin.forward(*op)[0][:, self.limbs]
        rel = lambda x: mv3(Ht[:, None], x - me[0][:, None]).flatten(1)  # noqa: E731
        d = mv3(Ht, op[0] - me[0])
        dh = _wrap(_heading(op[1]) - _heading(me[1]))
        fo = self.f[OTHER[side]]                                                                  # what the opponent is in the middle of
        threat = self._reach(fo[:, None], _heading(op[1]), op, me)[:, 0]
        state = torch.cat((d, torch.sin(dh)[:, None], torch.cos(dh)[:, None], rel(mine), rel(theirs), mv3(Ht, me[2]), mv3(Ht, op[2]),
                           threat, self.graph["summary"][fo],
                           me[1][:, 2], op[1][:, 2], me[0][:, 2:3], (self.hp[side] / HEALTH)[:, None], (self.hp[OTHER[side]] / HEALTH)[:, None],
                           (self.t.float() / self.max_steps)[:, None]), -1)
        f, g = self.f[side], self.graph
        frames = torch.cat((f[:, None], g["next"][f]), 1)                                         # option 0 = carry on
        cost = torch.cat((torch.zeros(self.N, 1, device=self.dev), g["cost"][f]), 1)
        stay = torch.zeros(self.N, self.K + 1, 1, device=self.dev)
        stay[:, 0] = 1.0
        return state, torch.cat((g["summary"][frames], self._reach(frames, self._aim(me, op), me, op), cost[..., None], stay), -1)

    # ------------------------------------------------------------------ one decision (0.5 s)
    def _damage(self, side):
        """Damage this side takes this control step, per body part [N, P]."""
        st = self.dz[side]
        h = self.sens[side].data.force_history.norm(dim=-1)            # [N, P, substeps] newtons
        imp = h.mean(-1) * CONTROL_DT
        self.force[side] = h.amax(-1)
        touch = h.amax(-1) > 100.0
        start = touch & ~st["was"] & (st["left"] == 0) & (st["cool"] <= 0)
        st["was"] = touch
        st["left"] = torch.where(start, torch.full_like(st["left"], WINDOW + 1), st["left"])
        st["j"] = torch.where(start, torch.zeros_like(st["j"]), st["j"])
        me, op = self.scene[side].data, self.scene[OTHER[side]].data
        v = me.body_link_lin_vel_w[:, self.body_of]
        near = torch.cdist(me.body_link_pos_w[:, self.body_of], op.body_link_pos_w[:, self.body_of]).argmin(-1)   # the other fighter's closest part
        pick = near[..., None].expand(-1, -1, 3)
        gap = torch.gather(op.body_link_pos_w[:, self.body_of], 1, pick) - me.body_link_pos_w[:, self.body_of]
        rel = -((torch.gather(op.body_link_lin_vel_w[:, self.body_of], 1, pick) - v) * gap).sum(-1) / gap.norm(dim=-1).clamp(min=1e-3)
        rel = rel.clamp(min=0.0)                           # closing speed only: a brush past, a shove or two bodies parting is not a strike (was speed in any direction until 25 Nov)
        st["v"] = torch.where(start, v.norm(dim=-1), st["v"])
        st["rel"] = torch.where(start, rel, st["rel"])
        st["by"] = torch.where(start, near.float(), st["by"])          # which of the other fighter's parts did it
        live = st["left"] > 0
        st["j"] += live * imp
        st["left"] = (st["left"] - 1).clamp(min=0)
        done = live & (st["left"] == 0)
        st["cool"] = torch.where(done, torch.full_like(st["cool"], COOL), st["cool"] - CONTROL_DT)
        if self.contacts is not None:                      # fight_oracle.py: every finished impact as (impulse, closing speed, own speed, part, ring, side hit, part that hit it)
            i = done.nonzero()
            self.contacts.append(torch.stack((st["j"][done], st["rel"][done], st["v"][done], i[:, 1].float(), i[:, 0].float(),
                                              torch.full((len(i),), float(SIDES.index(side)), device=self.dev), st["by"][done]), -1))
        return self.vuln * ((st["rel"] - CLOSE_LO) / (STRIKE_V - CLOSE_LO)).clamp(0.0, 1.0) * torch.where(self.striker, (1.0 - st["v"] / STRIKE_V).clamp(min=0.0), torch.ones_like(st["v"])) * ((st["j"] - J_SOFT) / (J_FULL - J_SOFT)).clamp(0.0, 2.0) * done

    @torch.no_grad()
    def tick(self):
        """One control step (0.02 s) for both fighters. Returns what each took, per part [N, P]."""
        m = self.motion
        for s in SIDES:
            o = self.mdp.obs(self._in_ref(s), self.a_prev[s], self.xi, self.f[s])
            goal = m.goal(self.f[s], self.G)
            if s in self.command:                              # driven by a move vector: the reference is "my own heading, this lean", and the goal is decoded
                goal, tilt = self.command[s]
                R = self.world(s)[1]
                o = torch.cat((o[:, :-6], mat_to_6d(R.transpose(-1, -2) @ _yaw(_heading(R)) @ tilt)), -1)
            shifted = torch.cat((self.hist[s][:, 1:], o[:, None]), 1)
            self.hist[s] = torch.where(self.fresh[:, None, None], o[:, None].expand(-1, self.H, -1), shifted)
            pi_s = self.pi_blue if (s == "blue" and self.pi_blue is not None) else self.pi
            act = pi_s(self.hist[s], goal).float()
            if s in self.residual:                             # power_train.py: a learned correction on top of the tracker
                act = self.residual[s](o, act)
            target = self.default_q + self.alpha * act
            if ROCK:
                target = torch.where((self.rocked[s] > 0)[:, None], ROCK * self.scene[s].data.joint_pos + (1 - ROCK) * target, target)
                self.rocked[s] = (self.rocked[s] - 1).clamp(min=0)
            self.scene[s].set_joint_position_target(target)
            self.a_prev[s] = act
            self.f[s] = torch.minimum(self.f[s] + 1, m.clip_end[m.clip_id[self.f[s]]] - 1)
        self.fresh[:] = False
        for _ in range(DECIMATION):
            self.scene.write_data_to_sim()
            self.sim.step()
            self.scene.update(PHYSICS_DT)
        took = {s: self._damage(s) for s in SIDES}
        for s in SIDES:
            self.rocked[s][took[s].sum(-1) >= ROCK_AT] = ROCK_STEPS
        return took

    @torch.no_grad()
    def step(self, s: str, choice: torch.Tensor):
        """Fighter `s` decides (choice [N]: option index, 0 = carry on); the other carries on with what it is doing.
        Then half a second is played. Returns reward per side, done, and what happened."""
        m, dev, N = self.motion, self.dev, self.N
        ids = torch.arange(N, device=dev)
        pos = {x: self.world(x) for x in SIDES}
        f = self.f[s]
        c = choice.clone()
        c[(c == 0) & (f >= m.clip_end[m.clip_id[f]] - 2 * DECIDE)] = 1            # a clip with less than a second left must move on
        g = torch.where(c == 0, f, self.graph["next"][f, (c - 1).clamp(min=0)])
        self._anchor(s, ids, g, pos[s][0][:, :2], self._aim(pos[s], pos[OTHER[s]]))   # the reference restarts from where the body really is
        rew = {s: torch.zeros(N, device=dev) for s in SIDES}
        over = torch.zeros(N, dtype=torch.bool, device=dev)
        lost = {s: torch.zeros(N, dtype=torch.bool, device=dev) for s in SIDES}
        fell = {s: torch.zeros(N, dtype=torch.bool, device=dev) for s in SIDES}
        dealt = {s: torch.zeros(N, device=dev) for s in SIDES}
        for _ in range(DECIDE):
            live = (~over).float()
            raw = self.tick()
            took = {}
            for s in SIDES:
                d = took[s] = raw[s] * live[:, None]
                self.zone_dmg[s] += d
                d = d.sum(-1)
                self.hp[s] -= d
                self.since_hit[s] = torch.where(d > 0.05, torch.zeros_like(self.since_hit[s]), self.since_hit[s] + 1)
                dealt[OTHER[s]] += d
                rew[OTHER[s]] += d
                rew[s] -= d
            if self.rec is not None:                           # per control step: pose, health, clip, then force and damage on each part
                w = {s: self.world(s) for s in SIDES}
                self.rec.append({s: (torch.cat((w[s][0], mat_to_quat(w[s][1]), w[s][4]), -1).cpu().numpy(), self.hp[s].cpu().numpy(),
                                     self.motion.clip_id[self.f[s]].cpu().numpy(), self.force[s].cpu().numpy(), took[s].cpu().numpy())
                                 for s in SIDES} | {"over": over.cpu().numpy()})
            for s in SIDES:
                down = (self.world(s)[0][:, 2] < FALL_Z * SIZE) & ~over
                fell[s] |= down
                lost[s] |= down | ((self.hp[s] <= 0) & ~over)
            over |= lost["red"] | lost["blue"]
        self.t += 1
        timeout = (self.t >= self.max_steps) & ~over
        slip = {s: fell[s] & (self.since_hit[s] >= HIT_MEMORY) for s in SIDES}    # went down without being hit: no prize for the other
        for s in SIDES:
            win = lost[OTHER[s]] & ~lost[s] & ~slip[OTHER[s]]
            ahead = torch.sign(self.hp[s] - self.hp[OTHER[s]])
            quiet = (self.hp[s] + self.hp[OTHER[s]]) > 2 * HEALTH - 1.0             # a round where almost nothing landed
            off = _wrap(torch.atan2(*(pos[OTHER[s]][0][:, :2] - pos[s][0][:, :2]).flip(-1).unbind(-1)) - _heading(pos[s][1])).abs() > 0.61
            rew[s] += WIN * win.float() - WIN * lost[s].float() - FACE_W * off.float() + timeout * torch.where(quiet, -3.0, 3.0 * ahead)
        done = over | timeout
        info = {"dealt": dealt, "fell": fell, "slip": slip, "ko": {s: lost[s] & ~fell[s] for s in SIDES}, "timeout": timeout,
                "dist": (pos["red"][0][:, :2] - pos["blue"][0][:, :2]).norm(dim=-1)}
        self.reset(done.nonzero().squeeze(-1))
        return rew, done, info
