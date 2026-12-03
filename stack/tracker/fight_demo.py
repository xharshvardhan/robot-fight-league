"""Two tracker-driven G1s in one ring, each following a scripted clip. No fight layer yet.

Checks the step the fight layer depends on: do two bodies that were trained alone keep their feet when they hit
each other, and how hard are the contacts? Runs inside a BlinkMimic checkout (github.com/fuyichen0725/blinkmimic):

  PYTHONPATH=src:tools MUJOCO_GL=egl python fight_demo.py --ckpt logs/cmu_s0/ckpt_003500.pt --motion_dir data/cmu_fight \
      --bouts roundhouse_mawashigeri_135_07:boxing_14_01 --out fight.mp4

Each bout is "red_clip:blue_clip". Red starts at -gap/2 facing +x, blue at +gap/2 facing -x. The tracker only ever
sees its own state relative to its reference, so each robot's state is rotated into its reference's frame before
the observation is built; nothing else about the tracker changes.
"""
import argparse
import math
import subprocess

import mujoco
import numpy as np
import torch
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import Simulation
from mjlab.terrains import TerrainEntityCfg
from PIL import Image, ImageDraw, ImageFont

import blinkmimic.networks as networks
from blinkmimic.dr import XiLayout
from blinkmimic.env import DECIMATION, PHYSICS_DT, make_sim
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.motion import MotionLib
from blinkmimic.networks import Policy, policy_kwargs
from blinkmimic.robot import get_robot
from blinkmimic.rotations import mat_to_quat, mv3, quat_to_mat
from render import two_robot_xml

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--motion_dir", required=True)
ap.add_argument("--bouts", nargs="+", required=True, help="red_clip:blue_clip")
ap.add_argument("--gap", type=float, default=1.0, help="distance between the two pelvises at the start [m]")
ap.add_argument("--seconds", type=float, default=12.0)
ap.add_argument("--out", default="fight.mp4")
a = ap.parse_args()

dev = "cuda:0"
robot = get_robot("g1")
kin = Kinematics(robot, dev)
motion = MotionLib.from_dir(a.motion_dir, robot, kin, dev)
xi_dim = XiLayout(robot, dev).dim
mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), xi_dim, robot.sensing)
N, J = len(a.bouts), robot.num_joints
SIDES = ("red", "blue")


def entity(bit: int):
    """A G1 whose collision geoms touch the floor and the other robot, but not itself."""
    cfg = robot.robot_cfg()
    base = cfg.spec_fn

    def spec():
        s = base()
        for g in s.geoms:
            if g.conaffinity:   # collision geoms; the floor is contype 1
                g.contype, g.conaffinity = bit, 1 | (6 - bit)
        return s

    cfg.spec_fn = spec
    return cfg


scene = Scene(SceneCfg(num_envs=N, env_spacing=0.0, terrain=TerrainEntityCfg(terrain_type="plane"),
                       entities={"red": entity(2), "blue": entity(4)}), device=dev)
sim_cfg = make_sim(robot)
sim_cfg.njmax, sim_cfg.nconmax = 2000, 400   # two robots in contact need far more than one robot on a floor
sim = Simulation(num_envs=N, cfg=sim_cfg, model=scene.compile(), device=dev)
scene.initialize(mj_model=sim.mj_model, model=sim.model, data=sim.data)

ck = torch.load(a.ckpt, map_location=dev)
ca = ck["args"]
K, H = ca["goal_frames"], ca["hist"]
networks.AMP_DTYPE = torch.bfloat16 if ca.get("amp", "none") == "bf16" else None
widths = lambda k: tuple(int(x) for x in ca[k].split(","))  # noqa: E731
pi = Policy(mdp.obs_dim, motion.goal_dim(K), J, hist=H, enc_hidden=widths("enc_hidden"), dec_hidden=widths("dec_hidden"),
            **policy_kwargs(ca, robot)).to(dev)
pi.load_state_dict(ck["pi"])
pi.eval()

default_q = torch.tensor(robot.default_joint_pos_list(), device=dev)
alpha = torch.tensor(robot.action_scale_list(), device=dev)
xi = torch.zeros(N, xi_dim, device=dev)


def yaw(angle: float) -> torch.Tensor:
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=dev)


# where each side's reference frame sits in the ring
FRAME = {"red": (yaw(0.0), torch.tensor([-a.gap / 2, 0.0, 0.0], device=dev)),
         "blue": (yaw(math.pi), torch.tensor([a.gap / 2, 0.0, 0.0], device=dev))}
clip = {s: torch.tensor([motion.names.index(b.split(":")[i]) for b in a.bouts], device=dev) for i, s in enumerate(SIDES)}
f = {s: motion.clip_start[clip[s]].clone() for s in SIDES}
end = {s: motion.clip_end[clip[s]] for s in SIDES}
a_prev = {s: torch.zeros(N, J, device=dev) for s in SIDES}
hist = {s: None for s in SIDES}


def world_state(side):
    e = scene[side]
    q = sim.data.qpos[:, e.indexing.free_joint_q_adr]
    v = sim.data.qvel[:, e.indexing.free_joint_v_adr]
    R = quat_to_mat(q[:, 3:7])
    return q[:, :3].clone(), R, v[:, :3].clone(), mv3(R, v[:, 3:6]), e.data.joint_pos.clone(), e.data.joint_vel.clone()


def ref_state(side):
    """The robot's state as its tracker sees it: in the frame its reference clip was recorded in."""
    p, R, v, w, q, qd = world_state(side)
    Y, o = FRAME[side]
    Yt = Y.T
    return mv3(Yt, p - o), Yt @ R, mv3(Yt, v), mv3(Yt, w), q, qd


for side in SIDES:   # start both on the first frame of their clips
    e = scene[side]
    Y, o = FRAME[side]
    p, R, v, w, q, qd = motion.ref_state(f[side])
    e.write_root_link_pose_to_sim(torch.cat((mv3(Y, p) + o, mat_to_quat(Y @ R)), -1))
    e.write_root_link_velocity_to_sim(torch.cat((mv3(Y, v), mv3(Y, w)), -1))
    e.write_joint_position_to_sim(q)
    e.write_joint_velocity_to_sim(qd)
    e.set_joint_position_target(q)
sim.forward()

steps = int(a.seconds * 50)
rec = {s: [] for s in SIDES}
min_z = {s: torch.full((N,), 9.0, device=dev) for s in SIDES}
with torch.no_grad():
    for t in range(steps):
        for side in SIDES:
            S = ref_state(side)
            o = mdp.obs(S, a_prev[side], xi, f[side])
            hist[side] = o.unsqueeze(1).repeat(1, H, 1) if hist[side] is None else torch.cat((hist[side][:, 1:], o.unsqueeze(1)), 1)
            act = pi(hist[side], motion.goal(f[side], K)).float()
            scene[side].set_joint_position_target(default_q + alpha * act)
            a_prev[side] = act
            p, R, _, _, q, _ = world_state(side)
            rec[side].append(torch.cat((p, mat_to_quat(R), q), -1).cpu().numpy())
            min_z[side] = torch.minimum(min_z[side], p[:, 2])
            f[side] = torch.minimum(f[side] + 1, end[side] - 1)
        for _ in range(DECIMATION):
            scene.write_data_to_sim()
            sim.step()
            scene.update(PHYSICS_DT)

for i, b in enumerate(a.bouts):
    print(f"{b}: lowest pelvis red {min_z['red'][i]:.2f} m, blue {min_z['blue'][i]:.2f} m "
          f"(standing is about 0.75; below 0.45 is a fall)", flush=True)

# ---- video: red drawn solid, blue with the renderer's second (ghost) body made opaque
model = mujoco.MjModel.from_xml_string(two_robot_xml(robot, False, 1.0, False))
model.vis.headlight.ambient[:] = 0.45
model.vis.headlight.diffuse[:] = 0.55
data = mujoco.MjData(model)
W, Hpx = 1280, 720
renderer = mujoco.Renderer(model, Hpx, W)
cam = mujoco.MjvCamera()
cam.distance, cam.azimuth, cam.elevation = 4.2, 90.0, -10.0
font = ImageFont.load_default(size=22)
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{Hpx}", "-r", "25",
                       "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", a.out], stdin=subprocess.PIPE)
nq = 7 + J
for i, b in enumerate(a.bouts):
    for t in range(0, steps, 2):
        data.qpos[:nq] = rec["red"][t][i]
        data.qpos[nq:2 * nq] = rec["blue"][t][i]
        mujoco.mj_kinematics(model, data)
        cam.lookat[:] = [(data.qpos[0] + data.qpos[nq]) / 2, (data.qpos[1] + data.qpos[nq + 1]) / 2, 0.75]
        renderer.update_scene(data, camera=cam)
        img = Image.fromarray(renderer.render())
        draw = ImageDraw.Draw(img)
        txt = f"white: {b.split(':')[0]}   blue: {b.split(':')[1]}   t={t * 0.02:4.1f}s"
        bb = draw.textbbox((16, 12), txt, font=font)
        draw.rectangle((bb[0] - 6, bb[1] - 4, bb[2] + 6, bb[3] + 4), fill=(255, 255, 255))
        draw.text((16, 12), txt, fill=(20, 20, 20), font=font)
        ff.stdin.write(np.asarray(img).tobytes())
ff.stdin.close()
ff.wait()
print("wrote", a.out)
