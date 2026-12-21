"""Build the G2 + workcell MuJoCo model from the official URDF.

All layout numbers come from drawing G1-LAY-001 (inches, origin = lower-left
inside corner of the room, x right, y up). They are converted to metres here.

End effector, by environment variable:
    G2_TOOL=omnipicker        (default) both Omnipicker grippers, as in the official model
    G2_TOOL=reve_s125         a broccoli scoop bolted to each arm flange instead of the gripper:
                              revision "reve", size tag "s125" (also reve_s100, or any <rev>_<tag>
                              with G2/cad/broccoli_scoop/<rev>/out/<tag>/collision_proxy.json)
    G2_CAMERA=forearm         also attach the forearm camera and its bracket to arm_*_link5
                              (G2/cad/camera_forearm/out/bracket); only with a scoop
    G2_CAD_DIR=<path>         where G2/cad is, when it is not next to sim/ (a git worktree finds
                              the main checkout's through the sim/official link)
The scoop and camera shapes, poses and masses are read from those CAD outputs at build time.
"""
from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
# Official AgiBot description: github.com/AgibotTech/genie_sim_robot_model (Apache-2.0),
# pinned commit below; URDF expanded from robots/genie/g2/g2_crs_omnipicker.urdf.xacro
# with the official collision_type="fine" option (convex STL hulls).
OFFICIAL_REPO = ROOT / "official" / "genie_sim_robot_model"
OFFICIAL_COMMIT = "fb6de335f6a293605204a17608cf0b22b1fef6de"
BUILD = ROOT / "build"
ARM = __import__("os").environ.get("G2_ARM", "crs")          # "crs" or "crsB": must match the real robot
if ARM not in ("crs", "crsB"):
    raise ValueError(f"G2_ARM must be crs or crsB, got {ARM!r}")
TOOL = os.environ.get("G2_TOOL", "omnipicker")
_TOOL_RE = re.fullmatch(r"(rev[a-z0-9]+)_(s\d+)", TOOL)
if TOOL != "omnipicker" and not _TOOL_RE:
    raise ValueError(f"G2_TOOL must be omnipicker or <rev>_<size tag> such as reve_s125, got {TOOL!r}")
HAS_GRIPPER = TOOL == "omnipicker"
CAMERA = os.environ.get("G2_CAMERA", "")
if CAMERA not in ("", "forearm"):
    raise ValueError(f"G2_CAMERA must be unset or forearm, got {CAMERA!r}")
if CAMERA and HAS_GRIPPER:
    raise ValueError("G2_CAMERA=forearm needs a scoop tool (G2_TOOL=reve_...): the Omnipicker model keeps its own camera")
# official top-level xacro: with the Omnipicker, or the arm alone (no gripper, no wrist camera)
XACRO_VARIANT = "omnipicker" if HAS_GRIPPER else "no_gripper"
URDF_SRC = BUILD / "official" / f"g2_{ARM}_{XACRO_VARIANT}_fine.urdf"
# geom name prefixes ik.py keys on: tool_<side>_* are the hands, fcam_<side>_* the forearm camera
TOOL_GEOM_PREFIX = "tool_"
CAMERA_GEOM_PREFIX = "fcam_"
CAMERA_SLAB_M = 0.035      # the bracket is cut into convex slabs this long along the forearm
# Official TCP note: the URDF no longer has a gripper centre link and asks downstream
# code to offset from gripper_<side>_base_link; Genie Sim configs place the grasp
# centre ~0.13 m past the end-effector mount, i.e. ~0.131 m from gripper_r_base_link.
TCP_OFFSET_FROM_GRIPPER_BASE = 0.131

IN = 0.0254  # metres per inch

# ---- layout (inches) --------------------------------------------------------
ROBOT_BASE_IN = tuple(float(v) for v in __import__("os").environ.get("G2_BASE_IN", "101.5,84").split(","))  # chassis centre
ROBOT_YAW_DEG = float(__import__("os").environ.get("G2_YAW_DEG", "90"))  # 0: chassis +x faces the bin; 90: faces +y

HOPPER_BASE = dict(x0=30, y0=88, w=40, d=35, h=34)   # stainless base
HOPPER = dict(cx=50, cy=105.5, inner_r=19, wall=0.5, rim=50, depth=13)
FRAME_TOP_IN = 63.0                # frame-top height, still to be measured
# Frame over the hopper: geometry unmeasured. Default 0 = nothing overhead on the robot's
# approach side (the bimanual pour needs that). FRAME_SLAB_IN=1 models a solid ceiling
# at 62-63 in over the hopper base, under which the bimanual pour does NOT keep 5 cm.
FRAME_SLAB_IN = float(__import__("os").environ.get("FRAME_SLAB_IN", "0"))
BIN_HEIGHT_IN = float(__import__("os").environ.get("BIN_HEIGHT_IN", "30"))
SOURCE_BIN = dict(x0=132, y0=40, w=48, d=48, h=BIN_HEIGHT_IN, wall=0.5)  # height TBD

# joints that stay fixed in the POC (chassis does not move)
LOCKED_PATTERNS = ("wheel", "steer")


def ensure_official_urdf() -> Path:
    """Expand the official xacro (collision_type="fine") for the selected arm, once."""
    if URDF_SRC.exists():
        return URDF_SRC
    import shutil
    import subprocess
    if not (OFFICIAL_REPO / "robots").exists():  # fresh checkout: fetch the pinned official model
        OFFICIAL_REPO.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "https://github.com/AgibotTech/genie_sim_robot_model.git",
                        str(OFFICIAL_REPO)], check=True)
        subprocess.run(["git", "-C", str(OFFICIAL_REPO), "checkout", "--quiet", OFFICIAL_COMMIT], check=True)
    src = BUILD / "xacro_src"
    if src.exists():
        shutil.rmtree(src)
    g2 = OFFICIAL_REPO / "robots" / "genie" / "g2"
    shutil.copytree(g2 / "xacro", src / "xacro")
    for f in g2.glob("*.urdf.xacro"):
        shutil.copy(f, src / f.name)
    for f in src.rglob("*.xacro"):
        f.write_text(f.read_text().replace("$(find genie_sim_robot_model)/robots/genie/g2", str(src)))
    top = src / f"g2_{ARM}_{XACRO_VARIANT}.urdf.xacro"
    fine = src / f"g2_{ARM}_{XACRO_VARIANT}_fine.urdf.xacro"
    fine.write_text(top.read_text().replace('collision_type="coarse"', 'collision_type="fine"'))
    URDF_SRC.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(ROOT / ".venv" / "bin" / "xacro"), str(fine), "-o", str(URDF_SRC)], check=True)
    return URDF_SRC


def _prepared_urdf() -> Path:
    """Resolve mesh paths, drop loop joints (gripper 4-bar closures), lock the chassis."""
    BUILD.mkdir(exist_ok=True)
    text = ensure_official_urdf().read_text()
    text = text.replace("package://genie_sim_robot_model/", f"{OFFICIAL_REPO}/")
    tree = ET.ElementTree(ET.fromstring(text))
    root = tree.getroot()
    for loop in root.findall("loop_joint"):
        root.remove(loop)
    for joint in root.findall("joint"):
        name = joint.get("name", "")
        if any(p in name for p in LOCKED_PATTERNS) and joint.get("type") in ("revolute", "continuous"):
            joint.set("type", "fixed")
            for tag in ("limit", "axis", "dynamics", "mimic"):
                el = joint.find(tag)
                if el is not None:
                    joint.remove(el)
    mj = ET.SubElement(root, "mujoco")
    ET.SubElement(mj, "compiler", dict(discardvisual="true", fusestatic="false",
                                       strippath="false", balanceinertia="true"))
    out = BUILD / (f"g2_{ARM}_prepared.urdf" if HAS_GRIPPER else f"g2_{ARM}_{XACRO_VARIANT}_prepared.urdf")
    tree.write(out)
    return out


def _obj_for(dae: Path) -> Path:
    """Convert an official .dae visual mesh to .obj (geometry unchanged) for MuJoCo."""
    import trimesh

    out = BUILD / "visual_obj" / dae.relative_to(OFFICIAL_REPO).with_suffix(".obj")
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        mesh = trimesh.load(dae, force="mesh")
        mesh.export(out)
    return out


def _rpy_quat(rpy: list[float]) -> list[float]:
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_euler("xyz", rpy).as_quat()
    return [w, x, y, z]


def _add_official_visuals(spec: mujoco.MjSpec) -> None:
    """Attach the official visual meshes (non-colliding) to each link body."""
    root = ET.fromstring(URDF_SRC.read_text().replace("package://genie_sim_robot_model/", f"{OFFICIAL_REPO}/"))
    for link in root.findall("link"):
        try:
            body = spec.body(link.get("name"))
        except Exception:
            body = None
        if body is None:
            continue
        for i, vis in enumerate(link.findall("visual")):
            mesh_el = vis.find("geometry/mesh")
            if mesh_el is None:
                continue
            src = Path(mesh_el.get("filename"))
            path = _obj_for(src) if src.suffix.lower() == ".dae" else src
            mname = f"vis_{link.get('name')}_{i}"
            mesh = spec.add_mesh()
            mesh.name = mname
            mesh.file = str(path)
            scale = mesh_el.get("scale")
            if scale:
                mesh.scale = [float(v) for v in scale.split()]
            g = body.add_geom()
            g.type = mujoco.mjtGeom.mjGEOM_MESH
            g.meshname = mname
            o = vis.find("origin")
            if o is not None:
                g.pos = [float(v) for v in o.get("xyz", "0 0 0").split()]
                g.quat = _rpy_quat([float(v) for v in o.get("rpy", "0 0 0").split()])
            g.contype = 0
            g.conaffinity = 0
            g.group = 2
            g.density = 0
            g.mass = 0
            g.rgba = [0.9, 0.9, 0.92, 1] if "arm" in link.get("name") or "body" in link.get("name") else [0.75, 0.75, 0.78, 1]


# ---- scoop tool and forearm camera (read from the CAD outputs) -----------------
def cad_dir() -> Path:
    """G2/cad (not in git): next to sim/, or in the main checkout a worktree links to."""
    if os.environ.get("G2_CAD_DIR"):
        return Path(os.environ["G2_CAD_DIR"]).expanduser()
    for sim in (ROOT, (ROOT / "official").resolve().parent):
        cand = sim.parent / "G2" / "cad"
        if cand.is_dir():
            return cand
    raise FileNotFoundError("G2/cad not found next to sim/; set G2_CAD_DIR")


def tool_proxy_path() -> Path:
    rev, tag = _TOOL_RE.groups()
    return cad_dir() / "broccoli_scoop" / rev / "out" / tag / "collision_proxy.json"


def load_tool_proxy() -> dict:
    """The scoop's collision proxy file, checked for the frame and units this module assumes."""
    path = tool_proxy_path()
    if not path.exists():
        raise FileNotFoundError(f"G2_TOOL={TOOL}: {path} not found")
    doc = json.loads(path.read_text())
    if doc.get("frame") != "arm_r_end_link" or doc.get("units") != "m":
        raise ValueError(f"{path}: expected frame arm_r_end_link in m, got {doc.get('frame')!r} in {doc.get('units')!r}")
    return doc


def tool_left_map(doc: dict) -> np.ndarray:
    """Diagonal map right end-link coordinates -> left end-link coordinates, from the file's `left_arm` text."""
    m = re.search(r"\(\s*(-?)x\s*,\s*(-?)y\s*,\s*(-?)z\s*\)", doc.get("left_arm", ""))
    if not m:
        raise ValueError(f"cannot read the left-arm mapping from left_arm = {doc.get('left_arm')!r}")
    return np.diag([-1.0 if s else 1.0 for s in m.groups()])


def tool_tcp(doc: dict, side: str) -> tuple[np.ndarray, np.ndarray]:
    """TCP the proxy file suggests, in arm_<side>_end_link: origin at the lip centre, x along the floor
    toward the lip, z the floor normal (bowl opening side). Returns (position, rotation matrix)."""
    tcp = doc["tcp"]
    axes = tcp["axes_in_end_link"]
    axis = lambda key: np.array(next(v for k, v in axes.items() if k.startswith(key)), float)  # noqa: E731
    S = np.eye(3) if side == "r" else tool_left_map(doc)
    pos = S @ np.array(tcp["lip_centre"]["xyz_m"], float)
    x, z = S @ axis("floor_forward"), S @ axis("floor_normal")
    x, z = x / np.linalg.norm(x), z / np.linalg.norm(z)
    return pos, np.c_[x, np.cross(z, x), z]


def _mat_quat(R: np.ndarray) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q.tolist()


def _hull(V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convex hull of points as (vertices, faces wound outward)."""
    from scipy.spatial import ConvexHull

    hull = ConvexHull(V)
    idx = np.unique(hull.simplices)
    remap = -np.ones(len(V), int)
    remap[idx] = np.arange(len(idx))
    Vh, F = V[idx], remap[hull.simplices]
    n = np.cross(Vh[F[:, 1]] - Vh[F[:, 0]], Vh[F[:, 2]] - Vh[F[:, 0]])
    flip = np.einsum("ij,ij->i", n, Vh[F[:, 0]] - Vh.mean(0)) < 0
    F[flip] = F[flip][:, ::-1]
    return Vh, F


def _add_convex(spec: mujoco.MjSpec, body, name: str, V: np.ndarray, rgba: list[float]) -> None:
    """One convex collision piece on `body`: collides like the robot's own hulls, carries no mass
    (the mass is on a separate inertial body), and is drawn (group 1) since it has no visual mesh."""
    Vh, F = _hull(np.asarray(V, float))
    mesh = spec.add_mesh()
    mesh.name = f"{name}_mesh"
    mesh.uservert = Vh.ravel()
    mesh.userface = F.astype(np.int32).ravel()
    g = body.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_MESH
    g.meshname = mesh.name
    g.contype = 1
    g.conaffinity = 2
    g.group = 1
    g.density = 0
    g.mass = 0
    g.rgba = rgba


def _solid_inertia(pieces: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(centre of mass, 3x3 inertia about it per unit mass) of convex pieces filled at one density."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body()
    for i, V in enumerate(pieces):
        Vh, F = _hull(np.asarray(V, float))
        mesh = spec.add_mesh()
        mesh.name = f"p{i}"
        mesh.uservert = Vh.ravel()
        mesh.userface = F.astype(np.int32).ravel()
        g = body.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_MESH
        g.meshname = mesh.name
    m = spec.compile()
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.body_iquat[1])
    R = R.reshape(3, 3)
    return m.body_ipos[1].copy(), R @ np.diag(m.body_inertia[1]) @ R.T / m.body_mass[1]


def _add_inertial(parent, name: str, mass: float, com: np.ndarray, unit_inertia: np.ndarray) -> None:
    """A massless-geometry child body that carries `mass` at `com` (parent frame)."""
    b = parent.add_body()
    b.name = name
    b.mass = mass
    b.ipos = com
    I = mass * unit_inertia
    b.fullinertia = [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]
    b.explicitinertial = True


def _add_scoops(spec: mujoco.MjSpec) -> None:
    """Scoop collision pieces, mass and TCP site on both arm_*_end_link, as the proxy file says.

    Mass and centre of mass are the file's (empty tool with its bolts, no product). The file gives
    no inertia tensor: the pieces' own (as solids of one density, about their centroid) is scaled to
    the tool mass. The right TCP site is at the file's suggested TCP; the left one is its mirror.
    """
    doc = load_tool_proxy()
    pay = doc["payload_for_the_sim"]
    for side in ("r", "l"):
        S = np.eye(3) if side == "r" else tool_left_map(doc)
        end = spec.body(f"arm_{side}_end_link")
        pieces = [np.array(p["vertices_m"], float) @ S.T for p in doc["pieces"]]
        for p, V in zip(doc["pieces"], pieces):
            _add_convex(spec, end, f"{TOOL_GEOM_PREFIX}{side}_{p['name']}", V, [0.78, 0.80, 0.83, 1])
        _, unit_inertia = _solid_inertia(pieces)
        _add_inertial(end, f"tool_{side}", float(pay["tool_mass_kg"]), S @ np.array(pay["tool_com_m"], float),
                      unit_inertia)
        pos, R = tool_tcp(doc, side)
        site = end.add_site()
        site.name = f"tcp_{side}"
        site.pos = pos
        site.quat = _mat_quat(R)
        site.size = [0.01, 0, 0]


def load_camera_parts() -> tuple[dict, list[tuple[dict, np.ndarray]]]:
    """Forearm camera manifest and each part's STL vertices (arm_r_link5 frame, metres)."""
    import trimesh

    folder = cad_dir() / "camera_forearm" / "out" / "bracket"
    man = json.loads((folder / "manifest.json").read_text())
    frame = man.get("frame", "")
    if "arm_r_link5" not in frame or "mirror y" not in frame or not man.get("units", "").startswith("mm"):
        raise ValueError(f"{folder / 'manifest.json'}: expected the arm_r_link5 frame in mm with the left arm "
                         f"as its y mirror, got frame {frame!r}, units {man.get('units')!r}")
    return man, [(p, np.asarray(trimesh.load(folder / p["stl"], force="mesh").vertices, float) * 1e-3)
                 for p in man["parts"]]


def _clip_z(poly: np.ndarray, z: float, keep_above: bool) -> np.ndarray:
    """Clip a convex polygon (n x 3) by the plane z = const, keeping one side."""
    d = (poly[:, 2] - z) * (1.0 if keep_above else -1.0)
    out = []
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        if d[i] >= 0:
            out.append(poly[i])
        if (d[i] > 0) != (d[j] > 0) and d[i] != d[j]:
            out.append(poly[i] + (poly[j] - poly[i]) * (d[i] / (d[i] - d[j])))
    return np.array(out).reshape(-1, 3)


def _slabs(stl: Path) -> list[np.ndarray]:
    """Cut a mesh (mm) into slabs along z (the forearm axis); returns each slab's points in metres.
    Their hulls together cover the part, and follow an L-shaped bracket far closer than one hull."""
    import trimesh

    tris = np.asarray(trimesh.load(stl, force="mesh").triangles, float)
    z0, z1 = tris[:, :, 2].min(), tris[:, :, 2].max()
    n = max(1, int(np.ceil((z1 - z0) / (CAMERA_SLAB_M * 1e3) - 1e-9)))
    edges = np.linspace(z0, z1, n + 1)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        pts = [_clip_z(_clip_z(t, a, True), b, False) for t in tris
               if t[:, 2].max() >= a and t[:, 2].min() <= b]
        V = np.unique(np.round(np.vstack([p for p in pts if len(p)]), 6), axis=0) if pts else np.zeros((0, 3))
        if len(V) >= 4 and np.ptp(V, axis=0).min() > 1e-6:
            out.append(V * 1e-3)
    return out


def _add_forearm_cameras(spec: mujoco.MjSpec) -> None:
    """Camera head and bracket envelopes on both arm_*_link5, as convex collision pieces with their mass.

    The bracket envelope is L-shaped, so it is cut into slabs along the forearm and each slab's hull is
    one piece (a single hull would fill the space between the riser and the forearm).
    """
    man, parts = load_camera_parts()
    folder = cad_dir() / "camera_forearm" / "out" / "bracket"
    for side in ("r", "l"):
        S = np.diag([1.0, 1.0, 1.0] if side == "r" else [1.0, -1.0, 1.0])   # manifest: left arm = y mirror
        l5 = spec.body(f"arm_{side}_link5")
        for part, _ in parts:
            pieces = [V @ S.T for V in _slabs(folder / part["stl"])]
            for i, V in enumerate(pieces):
                _add_convex(spec, l5, f"{CAMERA_GEOM_PREFIX}{side}_{part['name']}_{i}", V, [0.95, 0.45, 0.10, 1])
            com, unit_inertia = _solid_inertia(pieces)
            _add_inertial(l5, f"fcam_{side}_{part['name']}", float(part["mass_g"]) * 1e-3, com, unit_inertia)


def _box(body, name, center, half, rgba, group=1):
    g = body.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = half
    g.pos = center
    g.rgba = rgba
    g.group = group
    g.contype = 2
    g.conaffinity = 1
    return g


def _add_workcell(spec: mujoco.MjSpec) -> None:
    wb = spec.worldbody
    floor = wb.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [6, 6, 0.1]
    floor.pos = [192 * IN / 2, 160 * IN / 2, 0]
    floor.rgba = [0.82, 0.84, 0.86, 1]
    floor.contype = 0      # visual only: the chassis is driven kinematically, wheels do not touch
    floor.conaffinity = 0

    steel = [0.62, 0.66, 0.70, 1]
    hb = HOPPER_BASE
    _box(wb, "hopper_base",
         [(hb["x0"] + hb["w"] / 2) * IN, (hb["y0"] + hb["d"] / 2) * IN, hb["h"] / 2 * IN],
         [hb["w"] / 2 * IN, hb["d"] / 2 * IN, hb["h"] / 2 * IN], steel)

    hp = HOPPER
    bottom_in = hp["rim"] - hp["depth"]
    # pedestal between the base top and the hopper bottom (treated as solid)
    _box(wb, "hopper_pedestal",
         [hp["cx"] * IN, hp["cy"] * IN, (hb["h"] + bottom_in) / 2 * IN],
         [10 * IN, 10 * IN, (bottom_in - hb["h"]) / 2 * IN], steel)
    floor_g = wb.add_geom()
    floor_g.name = "hopper_floor"
    floor_g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    floor_g.size = [(hp["inner_r"] + hp["wall"]) * IN, 0.25 * IN, 0]
    floor_g.pos = [hp["cx"] * IN, hp["cy"] * IN, (bottom_in + 0.25) * IN]
    floor_g.rgba = [0.25, 0.45, 0.75, 1]
    floor_g.contype = 2
    floor_g.conaffinity = 1
    n_seg = 36
    r_mid = (hp["inner_r"] + hp["wall"] / 2) * IN
    seg_half_len = np.pi * r_mid / n_seg * 1.05
    for i in range(n_seg):
        a = 2 * np.pi * i / n_seg
        g = _box(wb, f"hopper_wall_{i}",
                 [hp["cx"] * IN + r_mid * np.cos(a), hp["cy"] * IN + r_mid * np.sin(a),
                  (bottom_in + hp["depth"] / 2) * IN],
                 [hp["wall"] / 2 * IN, seg_half_len, hp["depth"] / 2 * IN],
                 [0.25, 0.45, 0.75, 1])
        g.quat = [np.cos(a / 2), 0, 0, np.sin(a / 2)]

    # conservative frame: a solid slab over the whole hopper-base footprint,
    # bottom face at FRAME_TOP - FRAME_SLAB (62 in)
    slab_bottom = FRAME_TOP_IN - FRAME_SLAB_IN
    if FRAME_SLAB_IN > 0:
        _box(wb, "hopper_frame_slab",
             [(hb["x0"] + hb["w"] / 2) * IN, (hb["y0"] + hb["d"] / 2) * IN,
              (slab_bottom + FRAME_SLAB_IN / 2) * IN],
             [hb["w"] / 2 * IN, hb["d"] / 2 * IN, FRAME_SLAB_IN / 2 * IN],
             [0.9, 0.55, 0.2, 0.45])

    sb = SOURCE_BIN
    cx, cy = (sb["x0"] + sb["w"] / 2) * IN, (sb["y0"] + sb["d"] / 2) * IN
    hx, hy, hz, t = sb["w"] / 2 * IN, sb["d"] / 2 * IN, sb["h"] / 2 * IN, sb["wall"] / 2 * IN
    blue = [0.20, 0.40, 0.80, 1]
    _box(wb, "bin_floor", [cx, cy, t], [hx, hy, t], blue)
    _box(wb, "bin_wall_w", [cx - hx + t, cy, hz], [t, hy, hz], blue)
    _box(wb, "bin_wall_e", [cx + hx - t, cy, hz], [t, hy, hz], blue)
    _box(wb, "bin_wall_s", [cx, cy - hy + t, hz], [hx, t, hz], blue)
    _box(wb, "bin_wall_n", [cx, cy + hy - t, hz], [hx, t, hz], blue)

    light = wb.add_light()
    light.pos = [2.4, 1.6, 4.0]
    light.dir = [0, 0, -1]
    light.diffuse = [0.8, 0.8, 0.8]


def _lowest_robot_point(model: mujoco.MjModel) -> float:
    """Lowest z of any robot collision/visual geometry (wheels), with base_link at z=0."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    low = np.inf
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == 0:
            continue
        R, p = data.geom_xmat[g].reshape(3, 3), data.geom_xpos[g]
        t = model.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_MESH:
            m = model.geom_dataid[g]
            v = model.mesh_vert[model.mesh_vertadr[m]: model.mesh_vertadr[m] + model.mesh_vertnum[m]]
            low = min(low, float(np.min((v @ R.T + p)[:, 2])))
        elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
            r, h = model.geom_size[g][:2]
            az = abs(R[2, 2])
            low = min(low, float(p[2] - r * np.sqrt(max(0.0, 1 - az**2)) - h * az))
        elif t == mujoco.mjtGeom.mjGEOM_BOX:
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            low = min(low, float(np.min((corners * model.geom_size[g]) @ R.T + p, axis=0)[2]))
        elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
            low = min(low, float(p[2] - model.geom_size[g][0]))
        else:
            low = min(low, float(p[2] - model.geom_rbound[g]))
    return low


def build_model() -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(_prepared_urdf()))
    spec.compiler.discardvisual = False  # URDF visuals already dropped; keep our official visual meshes
    spec.option.timestep = 0.002
    spec.option.gravity = [0, 0, -9.81]
    base = spec.worldbody.first_body()
    base.pos = [0.0, 0.0, 0.0]
    # mobile base: planar x / y / yaw joints (the swerve chassis is driven as a whole)
    for name, jtype, axis in (("base_x", mujoco.mjtJoint.mjJNT_SLIDE, [1, 0, 0]),
                              ("base_y", mujoco.mjtJoint.mjJNT_SLIDE, [0, 1, 0]),
                              ("base_yaw", mujoco.mjtJoint.mjJNT_HINGE, [0, 0, 1])):
        j = base.add_joint()
        j.name, j.type, j.axis = name, jtype, axis
    for g in spec.geoms:
        g.contype = 1
        g.conaffinity = 2  # robot<->workcell only; self-collision is checked geometrically in ik.py
        g.group = 3        # official collision hulls: hidden in renders
        g.rgba = [0.85, 0.85, 0.88, 0.5]
    _add_official_visuals(spec)
    if HAS_GRIPPER:
        for side in ("r", "l"):
            site = spec.body(f"gripper_{side}_base_link").add_site()
            site.name = f"tcp_{side}"
            site.pos = [0, 0, TCP_OFFSET_FROM_GRIPPER_BASE]
            site.size = [0.01, 0, 0]
    else:
        _add_scoops(spec)
        if CAMERA == "forearm":
            _add_forearm_cameras(spec)
    # put the wheels on the floor (base_link origin sits above the wheel contact point)
    probe = spec.compile()
    base.pos = [0.0, 0.0, -_lowest_robot_point(probe)]
    _add_workcell(spec)

    vis = spec.visual
    vis.global_.offwidth = 1280
    vis.global_.offheight = 720
    model = spec.compile()
    (BUILD / "g2_workcell.xml").write_text(spec.to_xml())
    return model


def robot_hinge_joints(model: mujoco.MjModel) -> list[str]:
    names = []
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
            names.append(model.joint(j).name)
    return names


if __name__ == "__main__":
    m = build_model()
    print("bodies", m.nbody, "joints", m.njnt, "geoms", m.ngeom, "eq", m.neq)
    print([n for n in robot_hinge_joints(m) if re.match(r"idx", n)])
