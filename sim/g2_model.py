"""Build the G2 + workcell MuJoCo model from the official URDF.

All layout numbers come from drawing G1-LAY-001 (inches, origin = lower-left
inside corner of the room, x right, y up). They are converted to metres here.

End effector, by environment variable:
    G2_TOOL=omnipicker        (default) both Omnipicker grippers, as in the official model
    G2_TOOL=reve_s125         a broccoli scoop bolted to each arm flange instead of the gripper:
                              revision "reve", size tag "s125" (also reve_s100, or any <rev>_<tag>
                              with G2/cad/broccoli_scoop/<rev>/out/<tag>/collision_proxy.json)
    G2_TOOL=revf2_a | revf2_b the Rev F2 scoop A (ramp 28.7 deg) or B (ramp 23 deg) on both flanges
    G2_TOOL=revf2_ab          Rev F2 scoop A on the right arm and B on the left
                              (G2/cad/broccoli_scoop/revf2/out/proxy/<A|B>_m10/collision_proxy.json)
    G2_CAMERA=forearm         also attach the forearm camera and its bracket to arm_*_link5
                              (G2/cad/camera_forearm/out/bracket); only with a scoop
    G2_CAD_DIR=<path>         where G2/cad is, when it is not next to sim/ (a git worktree finds
                              the main checkout's through the sim/official link)
The scoop and camera shapes, poses and masses are read from those CAD outputs at build time.

Workcell options, by environment variable (defaults: today's workcell, nothing above the hopper):
    BIN_HEIGHT_IN=30          source bin height
    HOPPER_RIM_IN=50          hopper rim height
    HOPPER_BAIL=1             the bail: a thin band across the drum, bent like a shallow roof (BAIL)
    HOPPER_JIB=1              the jib: a post on the base top and an arm rising to above the drum
                              centre, with the chain that hangs from its free end (JIB)
    JIB_POST_CORNER=front_right | rear_right     which corner of the base top the post stands on
    BAIL_CLEAR_IN, BAIL_END_CLEAR_IN, BAIL_BAND_IN, BAIL_THICK_IN, BAIL_SPAN_IN, BAIL_DIR_DEG,
    JIB_POST_DX_IN, JIB_POST_DY_IN, JIB_POST_DIA_IN, JIB_POST_TOP_IN, JIB_ARM_JOINT_IN,
    JIB_ARM_TIP_IN, JIB_ARM_H_IN, JIB_ARM_W_IN   their sizes, see BAIL and JIB below
    FRAME_SLAB_IN=1           the older stand-in: a solid slab over the whole hopper base
    BIN_CUTOUT_W_IN=24        an access cutout this wide in one wall of the source bin, open to the rim
                              (0 = off, the default); BIN_CUTOUT_SILL_IN its lower edge above the floor,
                              BIN_CUTOUT_SIDE the wall (w, e, s, n; w faces the bin station),
                              BIN_CUTOUT_X_IN its offset from the wall's middle (BIN_CUTOUT)
BAIL, JIB, HOPPER, SOURCE_BIN and BIN_CUTOUT are plain dicts read by build_model(), so a script can also change
a value and build again.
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
# Rev F2: which scoop option is on the (right, left) arm; both are mounted 10 deg (folder tag m10)
REVF2_TOOLS = {"revf2_a": ("A", "A"), "revf2_b": ("B", "B"), "revf2_ab": ("A", "B")}
REVF2_MOUNT_TAG = "m10"
if TOOL != "omnipicker" and TOOL not in REVF2_TOOLS and not _TOOL_RE:
    raise ValueError("G2_TOOL must be omnipicker, revf2_a, revf2_b, revf2_ab or <rev>_<size tag> such as "
                     f"reve_s125, got {TOOL!r}")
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


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _env_flag(name: str) -> bool:
    value = os.environ.get(name, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1, got {value!r}")
    return value == "1"

# ---- layout (inches) --------------------------------------------------------
ROBOT_BASE_IN = tuple(float(v) for v in __import__("os").environ.get("G2_BASE_IN", "101.5,84").split(","))  # chassis centre
ROBOT_YAW_DEG = float(__import__("os").environ.get("G2_YAW_DEG", "90"))  # 0: chassis +x faces the bin; 90: faces +y

HOPPER_BASE = dict(x0=30, y0=88, w=40, d=35, h=34)   # stainless base
HOPPER = dict(cx=50, cy=105.5, inner_r=19, wall=0.5, rim=_env_float("HOPPER_RIM_IN", 50), depth=13)
FRAME_TOP_IN = 63.0                # frame-top height, still to be measured
# Frame over the hopper: geometry unmeasured. Default 0 = nothing overhead on the robot's
# approach side (the bimanual pour needs that). FRAME_SLAB_IN=1 models a solid ceiling
# at 62-63 in over the hopper base, under which the bimanual pour does NOT keep 5 cm.
FRAME_SLAB_IN = float(__import__("os").environ.get("FRAME_SLAB_IN", "0"))
# What is above the hopper, as two separate parts. All sizes are estimates (about +/-2 in) until
# measured; heights are above the hopper rim, so they follow HOPPER["rim"].
# "Front" of the hopper is its -y side, "right" its +x side.
#
# Bail: a thin band on edge, fixed outside the drum wall at two opposite sides and bent like a
# shallow roof over the drum centre, with a lifting eye on the peak.
BAIL = dict(
    on=_env_flag("HOPPER_BAIL"),
    clear=_env_float("BAIL_CLEAR_IN", 8.0),          # underside above the rim at the drum centre
    end_clear=_env_float("BAIL_END_CLEAR_IN", 2.5),  # underside above the rim at both ends (the eaves)
    band=_env_float("BAIL_BAND_IN", 2.0),            # height of the band (vertical), also the width of the end drops
    thick=_env_float("BAIL_THICK_IN", 0.5),          # plate thickness (horizontal, across the band)
    span=_env_float("BAIL_SPAN_IN", 44.0),           # end to end, outside faces; the drum is 39 in outside
    dir_deg=_env_float("BAIL_DIR_DEG", 0.0),         # direction of the band in plan: 0 = along x (left to right)
    drop_below=1.0,                                  # the end drops reach this far below the rim
    eye_w=4.0, eye_h=3.0,                            # lifting eye on the peak: width along the band, height
)
# Jib: a round post on the base top near a right-hand corner, and an arm that rises from the post to
# a free end above the drum centre, where a chain and hook hold the bail's eye.
JIB_POST_CORNERS = {"front_right": -1.0, "rear_right": 1.0}    # sign of the post's y offset from the drum centre
JIB = dict(
    on=_env_flag("HOPPER_JIB"),
    corner=os.environ.get("JIB_POST_CORNER", "front_right"),   # not settled: front right or rear right
    post_dx=_env_float("JIB_POST_DX_IN", 19.0),      # post axis from the drum centre, to the right (+x)
    post_dy=_env_float("JIB_POST_DY_IN", 15.0),      # and to the front or the rear, by `corner`
    post_dia=_env_float("JIB_POST_DIA_IN", 2.0),
    post_top=_env_float("JIB_POST_TOP_IN", 11.0),    # post top above the rim (with the thin rod on top of it)
    arm_joint=_env_float("JIB_ARM_JOINT_IN", 3.5),   # arm centre line above the rim at the post
    arm_tip=_env_float("JIB_ARM_TIP_IN", 19.0),      # arm centre line above the rim over the drum centre
    arm_h=_env_float("JIB_ARM_H_IN", 3.0),           # arm section, across its length in the vertical plane
    arm_w=_env_float("JIB_ARM_W_IN", 1.5),           # arm section, horizontal
    arm_past=2.0,                                    # the arm runs on this far past the drum centre (plan length)
    chain_dia=1.0,                                   # chain and hook, from the arm over the drum centre down to the eye
)
if JIB["corner"] not in JIB_POST_CORNERS:
    raise ValueError(f"JIB_POST_CORNER must be one of {sorted(JIB_POST_CORNERS)}, got {JIB['corner']!r}")
BAIL_GEOM_PREFIX = "hopper_bail_"
JIB_GEOM_PREFIX = "hopper_jib_"
BIN_HEIGHT_IN = float(__import__("os").environ.get("BIN_HEIGHT_IN", "30"))
SOURCE_BIN = dict(x0=132, y0=40, w=48, d=48, h=BIN_HEIGHT_IN, wall=0.5)  # height TBD
# Access cutout in one wall of the source bin: a notch open to the rim. Size and place are not
# measured. With w = 0 (the default) the wall is one box, as before.
BIN_WALLS = ("w", "e", "s", "n")      # -x, +x, -y, +y; the bin station faces the w wall
BIN_CUTOUT = dict(
    w=_env_float("BIN_CUTOUT_W_IN", 0.0),          # width of the opening along the wall; 0 = no cutout
    sill=_env_float("BIN_CUTOUT_SILL_IN", 24.0),   # lower edge of the opening above the room floor
    side=os.environ.get("BIN_CUTOUT_SIDE", "w"),   # which wall
    x=_env_float("BIN_CUTOUT_X_IN", 0.0),          # centre of the opening from the wall's middle: toward +y
)                                                  # on the w and e walls, toward +x on the s and n walls
BIN_WALL_GEOM_PREFIX = "bin_wall_"


def bin_cutout() -> dict:
    """The cutout's parameters (inches) when it is on, checked against the bin; {} when it is off."""
    c, sb = BIN_CUTOUT, SOURCE_BIN
    if c["w"] == 0:
        return {}
    if c["side"] not in BIN_WALLS:
        raise ValueError(f"BIN_CUTOUT_SIDE must be one of {BIN_WALLS}, got {c['side']!r}")
    length = sb["d"] if c["side"] in ("w", "e") else sb["w"]
    if c["w"] < 0 or abs(c["x"]) + c["w"] / 2 > length / 2:
        raise ValueError(f"bin cutout {c['w']} in wide at offset {c['x']} in does not fit the {length} in wall")
    if not 0 <= c["sill"] < sb["h"]:
        raise ValueError(f"BIN_CUTOUT_SILL_IN must be at least 0 and under the bin height {sb['h']}, got {c['sill']}")
    return dict(c)


def bin_wall_boxes(side: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """The boxes one bin wall is made of, as (geom name, centre, half sizes) in the room frame, inches.

    Without a cutout in this wall: one box, bin_wall_<side>. With one: bin_wall_<side>_sill under the
    opening over the wall's whole length, and bin_wall_<side>_a / _b beside the opening (toward the
    lower / higher coordinate along the wall) from the sill to the rim. They do not overlap and add up
    to the wall minus the opening; a piece of no size is left out. Every name keeps "wall" in it, so
    that ik.Relax can never name one.
    """
    sb, cut = SOURCE_BIN, bin_cutout()
    along = 1 if side in ("w", "e") else 0                    # axis the wall runs along
    length = sb["d"] if along == 1 else sb["w"]
    mid = np.array([sb["x0"] + sb["w"] / 2, sb["y0"] + sb["d"] / 2])
    face = (sb["w"] if along == 1 else sb["d"]) / 2 - sb["wall"] / 2
    sign = -1.0 if side in ("w", "s") else 1.0

    def box(name: str, a0: float, a1: float, z0: float, z1: float):
        centre, half = np.zeros(3), np.zeros(3)
        centre[along], half[along] = mid[along] + (a0 + a1) / 2, (a1 - a0) / 2
        centre[1 - along], half[1 - along] = mid[1 - along] + sign * face, sb["wall"] / 2
        centre[2], half[2] = (z0 + z1) / 2, (z1 - z0) / 2
        return name, centre, half

    name = f"{BIN_WALL_GEOM_PREFIX}{side}"
    if not cut or cut["side"] != side:
        return [box(name, -length / 2, length / 2, 0.0, sb["h"])]
    lo, hi, sill = cut["x"] - cut["w"] / 2, cut["x"] + cut["w"] / 2, cut["sill"]
    parts = [(f"{name}_sill", -length / 2, length / 2, 0.0, sill),
             (f"{name}_a", -length / 2, lo, sill, sb["h"]), (f"{name}_b", hi, length / 2, sill, sb["h"])]
    return [box(*p) for p in parts if p[2] - p[1] > 1e-9 and p[4] - p[3] > 1e-9]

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


def tool_proxy_path(side: str = "r") -> Path:
    """The collision proxy file of the scoop on arm `side` ("r" or "l")."""
    if TOOL in REVF2_TOOLS:
        option = REVF2_TOOLS[TOOL]["rl".index(side)]
        return (cad_dir() / "broccoli_scoop" / "revf2" / "out" / "proxy" / f"{option}_{REVF2_MOUNT_TAG}"
                / "collision_proxy.json")
    rev, tag = _TOOL_RE.groups()
    return cad_dir() / "broccoli_scoop" / rev / "out" / tag / "collision_proxy.json"


def load_tool_proxy(side: str = "r") -> dict:
    """The proxy file of the scoop on arm `side`, checked for the frame and units this module assumes.
    Every file is written for the right arm; tool_left_map() carries it to the left one."""
    path = tool_proxy_path(side)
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


def tool_side_map(doc: dict, side: str) -> np.ndarray:
    """Map from the file's frame (arm_r_end_link) to arm_<side>_end_link."""
    return np.eye(3) if side == "r" else tool_left_map(doc)


def tool_tcp(doc: dict, side: str) -> tuple[np.ndarray, np.ndarray]:
    """TCP the proxy file suggests, in arm_<side>_end_link: origin at the lip centre, x along the floor
    toward the lip, z the floor normal (bowl opening side). Returns (position, rotation matrix)."""
    tcp = doc["tcp"]
    axes = tcp["axes_in_end_link"]
    axis = lambda key: np.array(next(v for k, v in axes.items() if k.startswith(key)), float)  # noqa: E731
    S = tool_side_map(doc, side)
    pos = S @ np.array(tcp["lip_centre"]["xyz_m"], float)
    x, z = S @ axis("floor_forward"), S @ axis("floor_normal")
    x, z = x / np.linalg.norm(x), z / np.linalg.norm(z)
    return pos, np.c_[x, np.cross(z, x), z]


def tool_inertia(doc: dict, side: str) -> np.ndarray | None:
    """The file's inertia tensor of the empty tool about its centre of mass (kg m2), axes parallel to
    arm_<side>_end_link, or None when the file has none (Rev E)."""
    inr = doc["payload_for_the_sim"].get("inertia")
    if not inr:
        return None
    if not inr.get("frame", "").startswith("arm_r_end_link") or "minus sign" not in inr.get("sign", ""):
        raise ValueError(f"inertia: expected the arm_r_end_link frame and tensor elements, got {inr.get('frame')!r}")
    t = inr["about_com_kg_m2"]
    I = np.array([[t["ixx"], t["ixy"], t["ixz"]], [t["ixy"], t["iyy"], t["iyz"]], [t["ixz"], t["iyz"], t["izz"]]], float)
    S = tool_side_map(doc, side)
    return S @ I @ S.T


def bowl_frame(side: str, doc: dict | None = None) -> dict:
    """The bowl of the scoop on arm `side`, in arm_<side>_end_link (metres), so that a planner can ask
    for the pitch of the flat floor without knowing the mounting angle or which option is on the arm.

    R: columns x = along the flat floor toward the lip, y = across, z = floor normal (opening side);
    lip_centre (the TCP), floor_front (end of the flat floor, start of the bend), floor_centre and
    floor_rear (NOMINAL rear end of the flat floor, 135.0 mm behind floor_front on Rev F2. The
    printed floor is flat for 128.8 mm only: the corner radius to the back wall starts about 6 mm in
    front of this point, which still lies in the floor plane. Use it for the floor's line and pitch,
    not as the last point product can rest on. How it is found: the file gives the centre and the front end of the flat
    floor on its centre line; the rear end is the front end mirrored about the centre). Files without
    these points (Rev E: one straight floor) give None for them. The pitch of the flat floor in the
    world is asin of the z component of the x axis, positive with the lip up; ik.Checker.bowl() does it.
    """
    doc = doc or load_tool_proxy(side)
    S = tool_side_map(doc, side)
    pos, R = tool_tcp(doc, side)
    tcp = doc["tcp"]
    point = lambda key: S @ np.array(tcp[key]["xyz_m"], float) if key in tcp else None  # noqa: E731
    centre, front = point("bowl_centre"), point("ramp_start_centre")
    rear = None if centre is None or front is None else 2 * centre - front
    num = lambda key: float(doc[key]) if key in doc else None  # noqa: E731
    return dict(R=R, lip_centre=pos, floor_front=front, floor_centre=centre, floor_rear=rear,
                option=doc.get("option"), mount_deg=num("m_deg"), ramp_deg=num("ramp_deg"),
                best_carry_pitch_deg=num("best_carry_pitch_deg"),
                mass_kg=float(doc["payload_for_the_sim"]["tool_mass_kg"]),
                struck_volume_L=doc["payload_for_the_sim"].get("struck_volume_L"))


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


def _add_inertial(parent, name: str, mass: float, com: np.ndarray, I: np.ndarray) -> None:
    """A massless-geometry child body that carries `mass` at `com` (parent frame) with the inertia
    tensor `I` about `com`, axes parallel to the parent's."""
    b = parent.add_body()
    b.name = name
    b.mass = mass
    b.ipos = com
    b.fullinertia = [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]
    b.explicitinertial = True


# sites on arm_<side>_end_link next to tcp_<side>, same axes: the ends and centre of the flat floor
BOWL_SITES = {"floor_rear": "bowl_rear_", "floor_centre": "bowl_centre_", "floor_front": "bowl_front_"}


def _add_scoops(spec: mujoco.MjSpec) -> None:
    """Scoop collision pieces, mass and TCP site on both arm_*_end_link, as each side's proxy file says.

    Mass, centre of mass and (where the file has one) the inertia tensor are the file's: the empty tool
    with its bolts, no product. They are not taken from the collision pieces, which are solid hulls
    around a thin shell. A file with no inertia tensor (Rev E) gets the pieces' own, as solids of one
    density about their centroid, scaled to the tool mass. Sites: tcp_<side> at the lip centre and
    bowl_rear_ / bowl_centre_ / bowl_front_<side> on the flat floor (see bowl_frame), all with x along
    the flat floor toward the lip and z the floor normal. The left side is the file's own mapping.
    """
    for side in ("r", "l"):
        doc = load_tool_proxy(side)
        pay = doc["payload_for_the_sim"]
        S = tool_side_map(doc, side)
        end = spec.body(f"arm_{side}_end_link")
        pieces = [np.array(p["vertices_m"], float) @ S.T for p in doc["pieces"]]
        for p, V in zip(doc["pieces"], pieces):
            _add_convex(spec, end, f"{TOOL_GEOM_PREFIX}{side}_{p['name']}", V, [0.78, 0.80, 0.83, 1])
        mass = float(pay["tool_mass_kg"])
        inertia = tool_inertia(doc, side)
        if inertia is None:
            inertia = mass * _solid_inertia(pieces)[1]
        _add_inertial(end, f"tool_{side}", mass, S @ np.array(pay["tool_com_m"], float), inertia)
        bowl = bowl_frame(side, doc)
        for key, name in {"lip_centre": "tcp_", **BOWL_SITES}.items():
            if bowl[key] is None:
                continue
            site = end.add_site()
            site.name = f"{name}{side}"
            site.pos = bowl[key]
            site.quat = _mat_quat(bowl["R"])
            site.size = [0.01 if key == "lip_centre" else 0.004, 0, 0]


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
            mass = float(part["mass_g"]) * 1e-3
            _add_inertial(l5, f"fcam_{side}_{part['name']}", mass, com, mass * unit_inertia)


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


def _beam(body, name, p0, p1, width, height, rgba, extend=(0.0, 0.0)):
    """A box along the line p0 -> p1 (metres): `width` horizontal across its length, `height` across
    its length in the vertical plane through it. `extend` lengthens it past p0 and past p1."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    x = (p1 - p0) / np.linalg.norm(p1 - p0)
    p0, p1 = p0 - extend[0] * x, p1 + extend[1] * x
    y = np.cross([0.0, 0.0, 1.0], x)
    y /= np.linalg.norm(y)
    g = _box(body, name, (p0 + p1) / 2, [np.linalg.norm(p1 - p0) / 2, width / 2, height / 2], rgba)
    g.quat = _mat_quat(np.c_[x, y, np.cross(x, y)])
    return g


def bail_points() -> dict[str, np.ndarray]:
    """Key points of the bail in the room frame (inches): the peak and the two eaves on the band's
    lower edge, and the unit vector along the band in plan."""
    hp, b = HOPPER, BAIL
    a = np.deg2rad(b["dir_deg"])
    u = np.array([np.cos(a), np.sin(a), 0.0])
    c = np.array([hp["cx"], hp["cy"], hp["rim"]], float)
    half = b["span"] / 2 - b["thick"]            # the roof runs between the inside faces of the end drops
    return dict(u=u, peak=c + [0, 0, b["clear"]],
                eave_a=c - half * u + [0, 0, b["end_clear"]], eave_b=c + half * u + [0, 0, b["end_clear"]])


def jib_points() -> dict[str, np.ndarray]:
    """Key points of the jib in the room frame (inches): post foot and top on its axis, and the arm's
    centre line at the post axis and above the drum centre (the arm runs on past both, see _add_jib)."""
    hp, j = HOPPER, JIB
    post = np.array([hp["cx"] + j["post_dx"], hp["cy"] + JIB_POST_CORNERS[j["corner"]] * j["post_dy"]])
    return dict(post_foot=np.array([*post, HOPPER_BASE["h"]]), post_top=np.array([*post, hp["rim"] + j["post_top"]]),
                arm_joint=np.array([*post, hp["rim"] + j["arm_joint"]]),
                arm_tip=np.array([hp["cx"], hp["cy"], hp["rim"] + j["arm_tip"]]))


def overhead_parts() -> dict:
    """The parts above the hopper that are in the model, with their parameters (inches, degrees)."""
    out = {}
    if BAIL["on"]:
        out["bail"] = {k: v for k, v in BAIL.items() if k != "on"}
    if JIB["on"]:
        out["jib"] = {k: v for k, v in JIB.items() if k != "on"}
    return out


def bail_eye_top_in() -> float:
    """Height of the top of the bail's lifting eye above the floor (inches)."""
    return HOPPER["rim"] + BAIL["clear"] + BAIL["band"] + BAIL["eye_h"]


def _add_bail(wb, rgba) -> None:
    b, pts = BAIL, bail_points()
    u, up = pts["u"], np.array([0.0, 0.0, 1.0])
    for tag, eave in (("a", pts["eave_a"]), ("b", pts["eave_b"])):
        run = pts["peak"] - eave
        # a band `band` high measured vertically is thinner across its own slope
        across = b["band"] * np.linalg.norm(run[:2]) / np.linalg.norm(run)
        mid = up * b["band"] / 2
        # its end faces are square to the slope: run it on a little at both ends, into the end drop
        # and the other half, so that the underside is whole from the eave to the peak
        more = across / 2 * run[2] / np.linalg.norm(run[:2])
        _beam(wb, f"{BAIL_GEOM_PREFIX}roof_{tag}", (eave + mid) * IN, (pts["peak"] + mid) * IN,
              b["thick"] * IN, across * IN, rgba, extend=(more * IN, more * IN))
        # end drop: a plate outside the drum wall, from below the rim up to the top of the eave
        s = 1.0 if tag == "b" else -1.0
        z0, z1 = HOPPER["rim"] - b["drop_below"], eave[2] + b["band"]
        centre = np.array([*(eave[:2] + s * u[:2] * b["thick"] / 2), (z0 + z1) / 2])
        g = _box(wb, f"{BAIL_GEOM_PREFIX}drop_{tag}", centre * IN,
                 [b["thick"] / 2 * IN, b["band"] / 2 * IN, (z1 - z0) / 2 * IN], rgba)
        g.quat = _mat_quat(np.c_[u, np.cross(up, u), up])
    eye = pts["peak"] + up * (b["band"] + b["eye_h"] / 2)
    g = _box(wb, f"{BAIL_GEOM_PREFIX}eye", eye * IN,
             [b["eye_w"] / 2 * IN, b["thick"] / 2 * IN, b["eye_h"] / 2 * IN], rgba)
    g.quat = _mat_quat(np.c_[u, np.cross(up, u), up])


def _add_jib(wb, rgba) -> None:
    j, pts = JIB, jib_points()
    post = wb.add_geom()
    post.name = f"{JIB_GEOM_PREFIX}post"
    post.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    post.size = [j["post_dia"] / 2 * IN, (pts["post_top"][2] - pts["post_foot"][2]) / 2 * IN, 0]
    post.pos = (pts["post_foot"] + pts["post_top"]) / 2 * IN
    post.rgba = rgba
    post.contype = 2
    post.conaffinity = 1
    run = pts["arm_tip"] - pts["arm_joint"]
    per_plan = np.linalg.norm(run) / np.linalg.norm(run[:2])      # arm length per unit of plan length
    _beam(wb, f"{JIB_GEOM_PREFIX}arm", pts["arm_joint"] * IN, pts["arm_tip"] * IN, j["arm_w"] * IN, j["arm_h"] * IN,
          rgba, extend=(j["post_dia"] / 2 * per_plan * IN, j["arm_past"] * per_plan * IN))
    # chain and hook: from the arm over the drum centre down to the top of the bail's eye
    top, bottom = pts["arm_tip"][2], bail_eye_top_in()
    if top > bottom:
        chain = wb.add_geom()
        chain.name = f"{JIB_GEOM_PREFIX}chain"
        chain.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        chain.size = [j["chain_dia"] / 2 * IN, (top - bottom) / 2 * IN, 0]
        chain.pos = [HOPPER["cx"] * IN, HOPPER["cy"] * IN, (top + bottom) / 2 * IN]
        chain.rgba = rgba
        chain.contype = 2
        chain.conaffinity = 1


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

    if BAIL["on"]:
        _add_bail(wb, [0.85, 0.50, 0.15, 1])
    if JIB["on"]:
        _add_jib(wb, [0.80, 0.35, 0.15, 1])

    sb = SOURCE_BIN
    cx, cy = (sb["x0"] + sb["w"] / 2) * IN, (sb["y0"] + sb["d"] / 2) * IN
    hx, hy, hz, t = sb["w"] / 2 * IN, sb["d"] / 2 * IN, sb["h"] / 2 * IN, sb["wall"] / 2 * IN
    blue = [0.20, 0.40, 0.80, 1]
    _box(wb, "bin_floor", [cx, cy, t], [hx, hy, t], blue)
    if not bin_cutout():      # the tracked plan's model: these four lines, unchanged
        _box(wb, "bin_wall_w", [cx - hx + t, cy, hz], [t, hy, hz], blue)
        _box(wb, "bin_wall_e", [cx + hx - t, cy, hz], [t, hy, hz], blue)
        _box(wb, "bin_wall_s", [cx, cy - hy + t, hz], [hx, t, hz], blue)
        _box(wb, "bin_wall_n", [cx, cy + hy - t, hz], [hx, t, hz], blue)
    else:
        for side in BIN_WALLS:
            for name, centre, half in bin_wall_boxes(side):
                _box(wb, name, centre * IN, half * IN, blue)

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
