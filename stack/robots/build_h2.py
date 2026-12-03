"""Unitree H2 URDF (unitree_ros, BSD-3) -> h2/h2.xml: free-floating pelvis, head locked (29 joints, like our G1),
every link its own body, and the mesh soles replaced by four small spheres per foot, which the GPU simulator handles
far better against the floor than a mesh.

  python build_h2.py
"""
import re
from pathlib import Path

import mujoco
import numpy as np

D = Path(__file__).parent / "h2"
text = re.sub(r"<!--.*?-->", "", (D / "H2.urdf").read_text(), flags=re.S)
text = re.sub(r'(<joint name="head_(?:pitch|yaw)_joint" type=")revolute', r"\1fixed", text)
text = re.sub(r"<mujoco>.*?</mujoco>", "", text, flags=re.S)
text = re.sub(r"(<robot[^>]*>)", r'\1<mujoco><compiler meshdir="meshes" balanceinertia="true" discardvisual="false" fusestatic="false" strippath="true"/></mujoco>', text, count=1)
tmp = D / "_h2.urdf"
tmp.write_text(text)
model = mujoco.MjModel.from_xml_path(str(tmp))
mujoco.mj_saveLastXML(str(D / "h2.xml"), model)
tmp.unlink()
xml = (D / "h2.xml").read_text()
assert '<body name="pelvis"' in xml, "pelvis body missing"
xml = re.sub(r'(<body name="pelvis"[^>]*>)', r'\1\n      <freejoint name="floating_base_joint"/>', xml, count=1)
(D / "h2.xml").write_text(xml)

spec = mujoco.MjSpec.from_file(str(D / "h2.xml"))
m = spec.compile()
for side in ("left", "right"):
    body = spec.body(f"{side}_ankle_pitch_link")
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for k, g in enumerate(body.geoms):
        g.name = g.name or f"{side}_foot_mesh_{k}"
    m = spec.compile()
    for g in body.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            gi, mid = m.geom(g.name).id, m.mesh(g.meshname).id
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, m.geom_quat[gi])
            v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]] @ rot.reshape(3, 3).T + m.geom_pos[gi]   # in the foot link's frame
            lo, hi = np.minimum(lo, v.min(0)), np.maximum(hi, v.max(0))
            g.contype = g.conaffinity = 0                      # the mesh stays as a visual
    r = 0.012
    for i, x in enumerate((lo[0] + r, hi[0] - r)):
        for j, y in enumerate((lo[1] + r, hi[1] - r)):
            body.add_geom(name=f"{side}_sole_{i}{j}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[r, 0, 0], pos=[x, y, lo[2] + r], contype=1, conaffinity=1)
    print(side, "foot box", lo.round(3), hi.round(3))
m = spec.compile()
(D / "h2.xml").write_text(spec.to_xml())
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
print("nq", m.nq, "nv", m.nv, "bodies", m.nbody, "mass", round(m.body_mass.sum(), 1))
print("joints", [m.joint(i).name for i in range(1, m.njnt)])
print("head z", d.body("head_yaw_link").xpos[2].round(3), "pelvis->sole", (d.body("pelvis").xpos[2] - min(d.geom(f"left_sole_{i}{j}").xpos[2] for i in (0, 1) for j in (0, 1)) + 0.012).round(3))
print("collision geoms", sum(1 for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]), "of", m.ngeom)
