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
    G2_CAMERA=flange          the stacked camera mount instead: arm flange -> camera plate with mast and
                              camera -> scoop adapter -> scoop, on both arms (G2/cad/camera_mount/revc1/out).
                              The scoop, its mass, tcp_* and bowl_* sit one plate thickness further along
                              the tool axis; only with a scoop. See FLANGE_MOUNT below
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
    BIN_W_IN=48, BIN_D_IN=48  footprint of the source bin along x and along y. The wall that faces the bin
                              station (w) and the bin's middle in y stay where they are (bin_footprint())
    DEST=hopper | box         what the robot dumps into: the hopper (default), or an open rectangular carton
                              on a plain platform in its place (no hopper; the bail, the jib and the slab
                              cannot be on with it)
    DEST_BOX_W_IN, DEST_BOX_D_IN       outside size of the carton along x and along y (walls 0.25 in)
    DEST_BOX_RIM_IN, DEST_BOX_DEPTH_IN its rim above the room floor and its outside height; the platform
                              top is at rim - depth
    DEST_BOX_X_IN, DEST_BOX_Y_IN       its centre (default: where the drum centre is)
    DEST_PLATFORM_W_IN, DEST_PLATFORM_D_IN   size of the platform, centred under the carton (DEST_BOX)
    ROOM_W_IN=192, ROOM_D_IN=160       inside size of the room along x and along y (ROOM)
    HOPPER_BASE_X_IN, HOPPER_BASE_Y_IN   lower-left corner of the hopper base; HOPPER_BASE_W_IN, HOPPER_BASE_D_IN,
                              HOPPER_BASE_H_IN its size along x and y and the height of its top (HOPPER_BASE)
    HOPPER_X_IN, HOPPER_Y_IN  centre of the hopper drum; HOPPER_ID_IN its inside diameter, HOPPER_WALL_IN its wall,
                              HOPPER_DEPTH_IN rim down to the underside of its bottom plate (HOPPER)
    HOPPER_RISER_W_IN         the block between the base top and the drum: its width along x, centred on the drum;
    HOPPER_RISER_FRONT_Y_IN, HOPPER_RISER_REAR_Y_IN   its front (-y) and rear face (HOPPER_RISER; default: 20 in
                              square under the drum centre). It reaches from the base top to the drum's underside
    BIN_FACE_X_IN=132         outside face of the bin wall that faces the bin station (the w wall)
    BIN_MID_Y_IN=64           middle of the bin along y; BIN_WALL_IN=0.5 its wall thickness
    BIN_YAW_DEG=0             the bin turned by this angle (counter-clockwise from above) about the middle of the
                              w wall's outside face. For checking a plan against a bin that does not stand square:
                              the planner's own numbers (scoop_skill.Rig) take the bin as square
    JIB_POST_DY_REAR_IN       the post's offset to the rear when it stands on the rear right corner (default:
                              JIB_POST_DY_IN, the same as to the front)
BAIL, JIB, HOPPER, HOPPER_BASE, HOPPER_RISER, SOURCE_BIN, BIN_CUTOUT, DEST_BOX and ROOM are plain dicts read by
build_model(), so a script can also change a value and build again. cell_options() lists those of them that are
not as built in, for a plan's workcell block; cell_error() says why a plan's block does not suit this model. dest_opening() describes the opening to dump into, the same way for
the hopper and the carton; layout_options() lists what is not at its default, for a plan's layout block.
"""
from __future__ import annotations

import functools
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
if CAMERA not in ("", "forearm", "flange"):
    raise ValueError(f"G2_CAMERA must be unset, forearm or flange, got {CAMERA!r}")
if CAMERA and HAS_GRIPPER:
    raise ValueError(f"G2_CAMERA={CAMERA} needs a scoop tool (G2_TOOL=reve_...): the Omnipicker model keeps its own camera")
CAMERA_OPTIONS = ("none", "forearm", "flange")     # what a plan's "camera" field may say; "none" = G2_CAMERA unset


def plan_camera_error(doc: dict) -> str | None:
    """Why a plan cannot be used in this model as far as the camera option goes, or None when it can.

    A plan is made for one G2_CAMERA and says so in its `camera` field. With the flange mount the scoop
    sits one plate thickness further out, so a plan made without it reaches that much too far in a model
    (or on a robot) that has it, and the other way round. A plan with no `camera` field (the Omnipicker
    plan, earlier scoop plans) was made without the plate and is taken as such: it is used with G2_CAMERA
    unset or forearm, and refused with flange. A flange plan also states its plate thickness
    (`camera_plate_m`), which must be the model's; a plan made without the plate must not carry one."""
    here = CAMERA or "none"
    made = doc.get("camera")
    if made is None:
        if "camera_plate_m" in doc:
            return ("the plan names no camera option but carries a camera plate thickness (camera_plate_m "
                    f"{doc['camera_plate_m']!r}): the two do not belong together")
        return (None if here != "flange" else
                "the plan does not name a camera option, so it was made without the camera plate; the model is "
                "built with G2_CAMERA=flange, where the scoops sit one plate thickness further out")
    if made not in CAMERA_OPTIONS:
        return f"the plan names an unknown camera option {made!r}"
    if made != here:
        return (f"the plan was made with G2_CAMERA={made}, the model is built with G2_CAMERA={here}: set G2_CAMERA "
                "as for the planner")
    # the plate the plan was made with must be the model's: the scoops sit that far further out
    plate = doc.get("camera_plate_m")
    if made != "flange":
        return None if plate is None else (f"the plan was made with G2_CAMERA={made} but carries a camera plate "
                                           f"thickness (camera_plate_m {plate!r}): the two do not belong together")
    mine = flange_mount()["plate_t_m"]
    number = isinstance(plate, (int, float)) and not isinstance(plate, bool) and np.isfinite(plate)
    if not number or abs(plate - mine) > 1e-6:
        return (f"the plan's camera plate (camera_plate_m {plate!r}) is not the model's ({mine:g} m): the scoops "
                "sit one plate thickness further out, so plan again with this model")
    return None


# official top-level xacro: with the Omnipicker, or the arm alone (no gripper, no wrist camera)
XACRO_VARIANT = "omnipicker" if HAS_GRIPPER else "no_gripper"
URDF_SRC = BUILD / "official" / f"g2_{ARM}_{XACRO_VARIANT}_fine.urdf"
# geom name prefixes ik.py keys on: tool_<side>_* are the hands, fcam_<side>_* the forearm camera
TOOL_GEOM_PREFIX = "tool_"
CAMERA_GEOM_PREFIX = "fcam_"
CAMERA_SLAB_M = 0.035      # the bracket is cut into convex slabs this long along the forearm
# G2_CAMERA=flange: the camera mount stacked between the arm flange and the scoop adapter. Its collision
# pieces are fmnt_<side>_<piece>_<i> on arm_<side>_end_link, in three separately named kinds:
#   plate  the printed camera plate with its mast (one part), cut into convex slabs along the mast
#   head   the cradle with the camera in it: the slide-on cradle with its cap around the housing box,
#          the larger of the two cradle versions (the camera is not measured yet)
#   plug   the room a right-angle plug needs behind the camera (two boxes: the plug, then the cable going down)
MOUNT_GEOM_PREFIX = "fmnt_"
MOUNT_PIECES = ("plate", "head", "plug")
FLANGE_MOUNT = dict(
    rev="revc1",                  # folder under G2/cad/camera_mount; its out/ is read at build time
    # the plate with mast is cut into convex pieces at these distances from the tool axis along the mast
    # (mm): the disc, the neck, the foot of the bar, the straight bar, and six for the head seat. Each
    # piece's hull then stands at most 2 mm outside the part's own cross-sections (check_tool_model.py)
    cuts_mm=(34.0, 43.0, 64.0, 172.0, 178.0, 184.0, 190.0, 196.0, 202.0),
    head_parts=("cradle", "cap", "ref_housing"),     # STLs whose common hull is the head
    plug_points=("gate_cable_ra_r.npz", "plug_body"),  # the right-angle plug body, points in the mount's frame
)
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
ROOM_DEFAULT = dict(w=192.0, d=160.0)
ROOM = dict(w=_env_float("ROOM_W_IN", ROOM_DEFAULT["w"]), d=_env_float("ROOM_D_IN", ROOM_DEFAULT["d"]))  # inside size
ROBOT_BASE_IN = tuple(float(v) for v in __import__("os").environ.get("G2_BASE_IN", "101.5,84").split(","))  # chassis centre
ROBOT_YAW_DEG = float(__import__("os").environ.get("G2_YAW_DEG", "90"))  # 0: chassis +x faces the bin; 90: faces +y

HOPPER_BASE_DEFAULT = dict(x0=30, y0=88, w=40, d=35, h=34)   # stainless base
HOPPER_DEFAULT = dict(cx=50, cy=105.5, inner_r=19, wall=0.5, rim=50.0, depth=13)
HOPPER_RISER_DEFAULT = dict(w=20, front=None, rear=None)     # the block between base top and drum (see _add_hopper)


def _env_over(default: dict, names: dict, scale: dict | None = None) -> dict:
    """`default` with the entries replaced whose environment variable (names: key -> variable) is set. A value
    that is not set stays the very object of the default, so a model built without the variable is the same to
    the last bit, and so is everything a plan writes of it. scale: key -> factor on the variable's value."""
    out = dict(default)
    for key, var in names.items():
        if var in os.environ:
            out[key] = float(os.environ[var]) * (scale or {}).get(key, 1.0)
    return out


HOPPER_BASE = _env_over(HOPPER_BASE_DEFAULT, dict(x0="HOPPER_BASE_X_IN", y0="HOPPER_BASE_Y_IN", w="HOPPER_BASE_W_IN",
                                                  d="HOPPER_BASE_D_IN", h="HOPPER_BASE_H_IN"))
HOPPER = _env_over(HOPPER_DEFAULT, dict(cx="HOPPER_X_IN", cy="HOPPER_Y_IN", inner_r="HOPPER_ID_IN", wall="HOPPER_WALL_IN",
                                        rim="HOPPER_RIM_IN", depth="HOPPER_DEPTH_IN"), dict(inner_r=0.5))
HOPPER_RISER = _env_over(HOPPER_RISER_DEFAULT, dict(w="HOPPER_RISER_W_IN", front="HOPPER_RISER_FRONT_Y_IN",
                                                    rear="HOPPER_RISER_REAR_Y_IN"))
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
    **({"post_dy_rear": float(os.environ["JIB_POST_DY_REAR_IN"])}   # to the rear, when that is not the same
       if "JIB_POST_DY_REAR_IN" in os.environ else {}),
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
BIN_FACE_X_DEFAULT, BIN_MID_Y_DEFAULT, BIN_WALL_DEFAULT = 132.0, 64.0, 0.5
BIN_FACE_X_IN = _env_float("BIN_FACE_X_IN", BIN_FACE_X_DEFAULT)    # outside face of the wall that faces the bin station (the w wall)
BIN_MID_Y_IN = _env_float("BIN_MID_Y_IN", BIN_MID_Y_DEFAULT)       # middle of the bin along y
BIN_FOOTPRINT_DEFAULT = (48.0, 48.0)


def bin_footprint(w: float, d: float) -> dict:
    """x0, y0, w, d of a source bin `w` along x and `d` along y (inches): the w wall's outside face and
    the bin's middle in y do not move with the size. For SOURCE_BIN.update() in a script."""
    if not (w > 0 and d > 0):
        raise ValueError(f"the bin footprint must be positive, got {w} x {d} in")
    return dict(x0=BIN_FACE_X_IN, y0=BIN_MID_Y_IN - d / 2, w=float(w), d=float(d))


SOURCE_BIN = dict(**bin_footprint(_env_float("BIN_W_IN", BIN_FOOTPRINT_DEFAULT[0]),
                                  _env_float("BIN_D_IN", BIN_FOOTPRINT_DEFAULT[1])),
                  h=BIN_HEIGHT_IN, wall=_env_float("BIN_WALL_IN", BIN_WALL_DEFAULT),  # height TBD
                  **({"yaw_deg": float(os.environ["BIN_YAW_DEG"])} if "BIN_YAW_DEG" in os.environ else {}))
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


# ---- destination: the hopper, or an open carton on a platform in its place -------------------
DEST = os.environ.get("DEST", "hopper")
if DEST not in ("hopper", "box"):
    raise ValueError(f"DEST must be hopper or box, got {DEST!r}")


def _env_opt(name: str) -> float | None:
    return float(os.environ[name]) if name in os.environ else None


# An open rectangular carton standing on a plain platform (a solid block on the room floor). Sizes are
# placeholders until the real ones are set by environment variable.
DEST_BOX = dict(
    on=DEST == "box",
    w=_env_float("DEST_BOX_W_IN", 20.0),             # outside size along x
    d=_env_float("DEST_BOX_D_IN", 26.0),             # outside size along y
    rim=_env_float("DEST_BOX_RIM_IN", 50.0),         # rim above the room floor
    depth=_env_float("DEST_BOX_DEPTH_IN", 12.0),     # outside height; the platform top is at rim - depth
    wall=0.25,                                       # walls and bottom
    x=_env_opt("DEST_BOX_X_IN"),                     # centre; None = the drum centre (HOPPER cx, cy)
    y=_env_opt("DEST_BOX_Y_IN"),
    plat_w=_env_float("DEST_PLATFORM_W_IN", float(HOPPER_BASE["w"])),   # platform, centred under the carton
    plat_d=_env_float("DEST_PLATFORM_D_IN", float(HOPPER_BASE["d"])),
)
DEST_GEOM_PREFIX = "dest_"
DEST_BOX_WALL_GEOM_PREFIX = "dest_box_wall_"


def dest_box() -> dict:
    """The carton's parameters (inches) with its centre filled in, checked; {} when the hopper is the
    destination."""
    b = DEST_BOX
    if not b["on"]:
        return {}
    on = [name for name, flag in (("HOPPER_BAIL", BAIL["on"]), ("HOPPER_JIB", JIB["on"]),
                                  ("FRAME_SLAB_IN", FRAME_SLAB_IN > 0)) if flag]
    if on:
        raise ValueError(f"DEST=box has no hopper: {' and '.join(on)} cannot be on with it")
    out = {k: v for k, v in b.items() if k != "on"}
    out["x"] = float(HOPPER["cx"] if b["x"] is None else b["x"])
    out["y"] = float(HOPPER["cy"] if b["y"] is None else b["y"])
    if min(b["w"], b["d"]) <= 2 * b["wall"] or b["depth"] <= b["wall"]:
        raise ValueError(f"the carton {b['w']} x {b['d']} x {b['depth']} in leaves no room inside {b['wall']} in walls")
    if b["rim"] - b["depth"] <= 0:
        raise ValueError(f"DEST_BOX_RIM_IN {b['rim']} must be above DEST_BOX_DEPTH_IN {b['depth']}: the carton "
                         "stands on a platform")
    if b["plat_w"] < b["w"] or b["plat_d"] < b["d"]:
        raise ValueError(f"the platform {b['plat_w']} x {b['plat_d']} in is smaller than the carton {b['w']} x {b['d']} in")
    return out


def dest_box_boxes() -> list[tuple[str, np.ndarray, np.ndarray]]:
    """The boxes of the carton and its platform, as (geom name, centre, half sizes) in the room frame,
    inches: dest_platform (room floor to the carton's underside), dest_box_floor, and the four walls
    dest_box_wall_w / _e / _s / _n (-x, +x, -y, +y) from the bottom's top face to the rim. None overlap."""
    b = dest_box()
    c, t = np.array([b["x"], b["y"]]), b["wall"]
    z0 = b["rim"] - b["depth"]                       # platform top = underside of the carton
    zw = (z0 + t + b["rim"]) / 2, (b["rim"] - z0 - t) / 2
    P = DEST_BOX_WALL_GEOM_PREFIX
    parts = [(f"{DEST_GEOM_PREFIX}platform", [0, 0, z0 / 2], [b["plat_w"] / 2, b["plat_d"] / 2, z0 / 2]),
             (f"{DEST_GEOM_PREFIX}box_floor", [0, 0, z0 + t / 2], [b["w"] / 2, b["d"] / 2, t / 2]),
             (f"{P}w", [-(b["w"] - t) / 2, 0, zw[0]], [t / 2, b["d"] / 2, zw[1]]),
             (f"{P}e", [(b["w"] - t) / 2, 0, zw[0]], [t / 2, b["d"] / 2, zw[1]]),
             (f"{P}s", [0, -(b["d"] - t) / 2, zw[0]], [b["w"] / 2 - t, t / 2, zw[1]]),
             (f"{P}n", [0, (b["d"] - t) / 2, zw[0]], [b["w"] / 2 - t, t / 2, zw[1]])]
    return [(name, np.array([c[0] + p[0], c[1] + p[1], p[2]], float), np.array(h, float)) for name, p, h in parts]


def dest_opening() -> dict:
    """The opening the robot dumps into, the same keys for the hopper and the carton (inches, room frame):
    kind ("hopper" or "box"), shape ("round" or "rect"), centre (x, y), size (clear inside size along x
    and along y; for the round drum both are its inside diameter), outer (outside size), rim (height of
    the rim above the room floor), depth (rim down to the inside bottom) and wall (thickness)."""
    b = dest_box()
    if b:
        return dict(kind="box", shape="rect", centre=(b["x"], b["y"]),
                    size=(b["w"] - 2 * b["wall"], b["d"] - 2 * b["wall"]), outer=(b["w"], b["d"]),
                    rim=float(b["rim"]), depth=b["depth"] - b["wall"], wall=b["wall"])
    hp = HOPPER
    inner, outer = 2.0 * hp["inner_r"], 2.0 * (hp["inner_r"] + hp["wall"])
    return dict(kind="hopper", shape="round", centre=(float(hp["cx"]), float(hp["cy"])), size=(inner, inner),
                outer=(outer, outer), rim=float(hp["rim"]), depth=hp["depth"] - HOPPER_FLOOR_IN, wall=hp["wall"])


HOPPER_FLOOR_IN = 0.5          # thickness of the drum's bottom plate, inside the drum depth
HOPPER_RIM_DEFAULT = 50.0


def dest_footprint() -> tuple[float, float, float, float]:
    """x0, y0, x1, y1 of what stands on the room floor at the destination (hopper base or platform)."""
    b = dest_box()
    if b:
        return (b["x"] - b["plat_w"] / 2, b["y"] - b["plat_d"] / 2, b["x"] + b["plat_w"] / 2, b["y"] + b["plat_d"] / 2)
    hb = HOPPER_BASE
    return (hb["x0"], hb["y0"], hb["x0"] + hb["w"], hb["y0"] + hb["d"])


def check_layout() -> None:
    """Raise when the source bin or the destination does not stand inside the room."""
    sb = SOURCE_BIN
    for name, (x0, y0, x1, y1) in (("source bin", (sb["x0"], sb["y0"], sb["x0"] + sb["w"], sb["y0"] + sb["d"])),
                                   ("destination", dest_footprint())):
        if x0 < 0 or y0 < 0 or x1 > ROOM["w"] or y1 > ROOM["d"]:
            raise ValueError(f"the {name} (x {x0:g} to {x1:g}, y {y0:g} to {y1:g} in) is not inside the "
                             f"{ROOM['w']:g} x {ROOM['d']:g} in room")


def layout_options() -> dict:
    """What is not at its default in the room, the bin footprint and the destination (inches), for a
    plan's layout block; {} with the defaults. Bin height, cutout and what is above the hopper have
    their own entries there."""
    out, sb = {}, SOURCE_BIN
    if ROOM != ROOM_DEFAULT:
        out["room_in"] = dict(ROOM)
    foot = dict(x0=sb["x0"], y0=sb["y0"], w=sb["w"], d=sb["d"])
    if foot != bin_footprint(*BIN_FOOTPRINT_DEFAULT):
        out["bin_footprint_in"] = foot
    if dest_box():
        b = dest_box()
        out["destination_in"] = dict(dest_opening(), platform=dict(w=b["plat_w"], d=b["plat_d"], h=b["rim"] - b["depth"]))
    elif HOPPER["rim"] != HOPPER_RIM_DEFAULT:
        out["hopper_rim_in"] = HOPPER["rim"]
    return out


CELL_DICTS = dict(HOPPER=HOPPER_DEFAULT, HOPPER_BASE=HOPPER_BASE_DEFAULT, HOPPER_RISER=HOPPER_RISER_DEFAULT,
                  ROOM=ROOM_DEFAULT)      # what a plan's workcell block names only when it is not as built in


def cell_options() -> dict:
    """The dicts of CELL_DICTS that are not as built in, by name, for the `model` entry of a plan's workcell
    block; {} in the built-in cell (a plan made there is written as before). The bin (SOURCE_BIN, BIN_CUTOUT) and
    the carton are always in that block, what is above the hopper in the plan's layout block."""
    here = globals()
    return {name: dict(here[name]) for name, default in CELL_DICTS.items() if here[name] != default}


def apply_plan_cell(cell: dict, layout: dict | None = None) -> None:
    """Make the module's workcell the one a scoop plan was made in (its `workcell` and `layout` blocks), whatever
    the environment says: bin, cutout, carton, hopper, base, riser, room, and the sizes of bail and jib. A dict the
    plan does not name is put back as built in, with one exception: a plan made before CELL_DICTS were written
    names no hopper, and its hopper rim (HOPPER_RIM_IN, the one hopper option of that time) stays as set."""
    here = globals()
    SOURCE_BIN["h"] = float(cell["bin_height_in"])
    BAIL["on"], JIB["on"] = bool(cell["bail"]), bool(cell["jib"])
    JIB["corner"] = cell.get("jib_corner") or JIB["corner"]
    named = cell.get("model", {})
    for name, default in CELL_DICTS.items():
        if name not in named:
            keep = {"rim": HOPPER["rim"]} if name == "HOPPER" else {}
            here[name].clear()
            here[name].update({**default, **keep})
    if "SOURCE_BIN" in named:
        SOURCE_BIN.pop("yaw_deg", None)        # a plan is made for a square bin unless it says otherwise
    for name, values in named.items():
        if name not in CELL_DICTS and name not in ("SOURCE_BIN", "BIN_CUTOUT", "DEST_BOX"):
            raise ValueError(f"the plan's workcell names {name!r}, which this model does not know")
        here[name].update(values)
    over = (layout or {}).get("hopper_overhead_in") or {}
    for part, target in (("bail", BAIL), ("jib", JIB)):
        if part in over:
            if part == "jib":
                JIB.pop("post_dy_rear", None)
            target.update({k: v for k, v in over[part].items() if k != "corner"})
    check_layout()


dest_box()          # a DEST=box that cannot be built fails here, at import
check_layout()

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
    Every file is written for the right arm; tool_left_map() carries it to the left one.

    With G2_CAMERA=flange the document returned is the scoop where it sits on the camera plate: every
    position in it (collision pieces, the tcp block, the centres of mass) is one plate thickness further
    along the tool axis than in the file, and `camera_plate` says so. tool_tcp(), bowl_frame() and every
    other reader of the document therefore get the moved values."""
    path = tool_proxy_path(side)
    if not path.exists():
        raise FileNotFoundError(f"G2_TOOL={TOOL}: {path} not found")
    doc = json.loads(path.read_text())
    if doc.get("frame") != "arm_r_end_link" or doc.get("units") != "m":
        raise ValueError(f"{path}: expected frame arm_r_end_link in m, got {doc.get('frame')!r} in {doc.get('units')!r}")
    if CAMERA == "flange":
        _move_tool_doc(doc, flange_mount()["plate_t_m"])
    return doc


def _move_tool_doc(doc: dict, t: float) -> None:
    """Move every position of a scoop proxy document t metres along the tool axis (+z of the end link, the
    file's frame): the scoop on a camera plate of thickness t. The flange face and the wrist centre are
    the robot's and stay."""
    if "+z out of the flange along the tool axis" not in doc.get("frame_note", ""):
        raise ValueError(f"cannot move the scoop along the tool axis: frame_note = {doc.get('frame_note')!r}")
    shift = np.array([0.0, 0.0, float(t)])
    move = lambda v: (np.asarray(v, float) + shift).round(9).tolist()  # noqa: E731
    for piece in doc["pieces"]:
        for key in ("vertices_m", "aabb_min_m", "aabb_max_m", "centroid_m"):
            if key in piece:
                piece[key] = move(piece[key])
    for value in doc["tcp"].values():
        if isinstance(value, dict) and "xyz_m" in value:
            value["xyz_m"] = move(value["xyz_m"])
    pay = doc["payload_for_the_sim"]
    for key in ("tool_com_m", "struck_centroid_m"):
        if key in pay:
            pay[key] = move(pay[key])
    pay.pop("tool_com_G_mm", None)          # the scoop CAD's own frame: not moved, so not passed on
    doc["camera_plate"] = dict(thickness_m=float(t), note="every position in this document is moved this far along "
                               "the tool axis (+z) from the file: the scoop sits on the camera plate")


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


def _clip_z(poly: np.ndarray, z: float, keep_above: bool, axis: int = 2) -> np.ndarray:
    """Clip a convex polygon (n x 3) by the plane z = const (or that of another axis), keeping one side."""
    d = (poly[:, axis] - z) * (1.0 if keep_above else -1.0)
    out = []
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        if d[i] >= 0:
            out.append(poly[i])
        if (d[i] > 0) != (d[j] > 0) and d[i] != d[j]:
            out.append(poly[i] + (poly[j] - poly[i]) * (d[i] / (d[i] - d[j])))
    return np.array(out).reshape(-1, 3)


def _slabs(stl: Path, axis: int = 2, cuts_mm: tuple[float, ...] | None = None) -> list[np.ndarray]:
    """Cut a mesh (mm) into slabs along z (the forearm axis); returns each slab's points in metres.
    Their hulls together cover the part, and follow an L-shaped bracket far closer than one hull.
    `axis` and `cuts_mm`: cut along another axis of the file, at these places instead of evenly."""
    import trimesh

    tris = np.asarray(trimesh.load(stl, force="mesh").triangles, float)
    z0, z1 = tris[:, :, axis].min(), tris[:, :, axis].max()
    if cuts_mm is None:
        n = max(1, int(np.ceil((z1 - z0) / (CAMERA_SLAB_M * 1e3) - 1e-9)))
        edges = np.linspace(z0, z1, n + 1)
    else:
        edges = np.array([z0, *sorted(c for c in cuts_mm if z0 < c < z1), z1])
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        pts = [_clip_z(_clip_z(t, a, True, axis), b, False, axis) for t in tris
               if t[:, axis].max() >= a and t[:, axis].min() <= b]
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


# ---- G2_CAMERA=flange: the camera mount stacked on the flange (read from the CAD outputs) --------------
def flange_mount_dir() -> Path:
    """The out/ folder of the camera mount revision the model uses."""
    return cad_dir() / "camera_mount" / FLANGE_MOUNT["rev"] / "out"


def plate_thickness_from_mast(stl: Path, flange_z_mm: float) -> float:
    """Thickness (mm) of the camera plate measured on the part itself: between the flat face that lies on
    the arm flange and the flat face the scoop adapter lies on. Both are normal to the tool axis (z of the
    file) and are searched inside the bolt circle's neighbourhood (within 27 mm of the tool axis); the
    rear one is the face at the flange plane, the front one the largest flat area that looks forward."""
    import trimesh

    mesh = trimesh.load(stl, force="mesh")
    tri, normal, area = np.asarray(mesh.triangles), np.asarray(mesh.face_normals), np.asarray(mesh.area_faces)
    centre = tri.mean(axis=1)
    near = np.hypot(centre[:, 0], centre[:, 1]) < 27.0
    back = near & (normal[:, 2] < -0.999) & (np.abs(centre[:, 2] - flange_z_mm) < 1e-3)
    if area[back].sum() < 500.0:
        raise ValueError(f"{stl}: no flat face on the flange plane z = {flange_z_mm}")
    front = near & (normal[:, 2] > 0.999)
    levels = np.round(centre[front, 2], 3)
    best = max(np.unique(levels), key=lambda z: area[front][levels == z].sum())
    return float(best - flange_z_mm)


@functools.lru_cache(maxsize=None)
def _flange_mount(folder: str) -> dict:
    out = Path(folder)
    man = json.loads((out / "parts" / "manifest.json").read_text())
    frame = man.get("frame", "")
    m = re.search(r"flange face z = (-?\d+(?:\.\d+)?)", frame)
    if not m or "+z tool axis" not in frame or "+x bowl opening side" not in frame or not man.get("units", "").startswith("mm"):
        raise ValueError(f"{out / 'parts' / 'manifest.json'}: expected the scoop CAD frame G (+z tool axis, +x bowl "
                         f"opening side, flange face z = ...) in mm, got frame {frame!r}, units {man.get('units')!r}")
    flange_z = float(m.group(1))
    if not np.allclose(_mount_to_end_link(np.array([man["camera_centre_G"]], float), flange_z)[0],
                       np.array(man["camera_centre_E"], float) * 1e-3, atol=1e-6):
        raise ValueError(f"{out}: the manifest's camera centre in G and in E do not agree with p_E = (-y_G, x_G, z_G - flange z)")
    measured = plate_thickness_from_mast(out / "parts" / "mast.stl", flange_z)
    stated = man.get("stack", {}).get("plate_t")
    if stated is not None and abs(float(stated) - measured) > 0.05:
        raise ValueError(f"{out}: the manifest says a {stated} mm plate, the mast's own faces are {measured:.3f} mm apart")
    return dict(folder=out, manifest=man, flange_z_mm=flange_z, plate_t_measured_mm=measured,
                plate_t_m=(float(stated) if stated is not None else measured) * 1e-3)


def flange_mount() -> dict:
    """The camera mount's CAD outputs: its manifest, the flange plane of its frame, and the plate thickness
    (plate_t_m: the manifest's stack.plate_t, or, for a manifest without it, the distance between the
    part's two clamped faces; when both exist they must agree within 0.05 mm)."""
    return _flange_mount(str(flange_mount_dir()))


def _mount_to_end_link(P: np.ndarray, flange_z_mm: float) -> np.ndarray:
    """Points in the mount's CAD frame G (mm) -> arm_r_end_link (m): p_E = (-y_G, x_G, z_G - flange z)."""
    P = np.asarray(P, float)
    return np.c_[-P[:, 1], P[:, 0], P[:, 2] - flange_z_mm] * 1e-3


_MOUNT_AXES = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])   # the rotation part of that map


def mount_side_map(doc: dict, side: str) -> np.ndarray:
    """Map of the camera mount from arm_r_end_link to arm_<side>_end_link: on the left arm the whole stack
    is turned half a turn about the tool axis with the flange, as the scoop is. The scoop's own left map
    is written as a mirror, which is the same thing for a scoop (it is symmetric about its mid plane) but
    not for the mount, whose plug is off-centre. So the mirror is completed to the turn it stands for:
    the scoop's map times the mirror in the scoop's mid plane (x of the end link)."""
    S = tool_side_map(doc, side)
    if np.linalg.det(S) < 0:
        S = S @ np.diag([-1.0, 1.0, 1.0])
    if not np.allclose(S @ [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]) or not np.isclose(np.linalg.det(S), 1.0):
        raise ValueError(f"the scoop's left-arm map {np.diag(tool_side_map(doc, side))} is not a turn about the tool axis")
    return S


def _plug_boxes(P: np.ndarray, axis: np.ndarray) -> list[np.ndarray]:
    """The plug room as convex pieces. P: the corner points of a prism that is a box, or an L of two boxes
    (a right-angle plug: the plug body, then the cable going down), in the mount's frame; `axis`: the
    camera's optical axis there. The L is cut at its inside corner, so no piece fills the corner."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    w = np.cross([0.0, 0.0, 1.0], a)
    w /= np.linalg.norm(w)                         # across: normal to the plane of the tool axis and the optical axis
    F = np.c_[a, np.cross(w, a), w]                # columns: along the axis, up, across
    Q = np.round(np.asarray(P, float) @ F, 4)
    if len(np.unique(Q[:, 2])) != 2:
        raise ValueError("the plug points are not a prism across the camera")
    flat = np.unique(Q[:, :2], axis=0)
    from scipy.spatial import ConvexHull

    inside = np.setdiff1d(np.arange(len(flat)), ConvexHull(flat).vertices)
    if len(inside) == 0:
        groups = [Q]
    elif len(inside) == 1:
        # the L's inside corner: one leg lies above it, the other below; each leg is as long (along the axis)
        # as its own points away from the corner's level, and ends at that level
        corner = flat[inside[0]]
        level = np.array([[corner[0], corner[1], Q[0, 2]]])
        groups = [np.vstack([leg, np.c_[leg[:, :1], np.full(len(leg), corner[1]), leg[:, 2:]], level])
                  for leg in (Q[Q[:, 1] > corner[1] + 1e-3], Q[Q[:, 1] < corner[1] - 1e-3])]
    else:
        raise ValueError("the plug points are neither a box nor an L of two boxes")
    out = []
    for G in groups:
        lo, hi = G.min(axis=0), G.max(axis=0)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        out.append(corners @ F.T)
    return out


def flange_mount_pieces() -> dict[str, list[np.ndarray]]:
    """The mount's convex collision pieces in arm_r_end_link (m), by kind (MOUNT_PIECES):
    plate: the camera plate with mast, cut along the mast at FLANGE_MOUNT["cuts_mm"];
    head:  one hull round the slide-on cradle, its cap and the camera housing box;
    plug:  the right-angle plug room, one box per leg of the L."""
    import trimesh

    fm = flange_mount()
    parts, fz = fm["folder"] / "parts", fm["flange_z_mm"]
    to_E = lambda V_mm: _mount_to_end_link(V_mm, fz)  # noqa: E731
    plate = [to_E(V * 1e3) for V in _slabs(parts / "mast.stl", axis=0, cuts_mm=FLANGE_MOUNT["cuts_mm"])]
    head = [to_E(np.vstack([np.asarray(trimesh.load(parts / f"{n}.stl", force="mesh").vertices, float)
                            for n in FLANGE_MOUNT["head_parts"]]))]
    file, key = FLANGE_MOUNT["plug_points"]
    plug = [to_E(V) for V in _plug_boxes(np.load(parts / file)[key], fm["manifest"]["optical_axis_G"])]
    return dict(plate=plate, head=head, plug=plug)


def flange_mount_inertial() -> dict:
    """Mass (kg), centre of mass and inertia tensor about it (kg m2) of the mount with camera, in
    arm_r_end_link, and how they are made up (`parts`).

    Total mass and centre of mass are the CAD's (out/checks.json, stack.mount_itself: printed parts as
    sliced, the camera, and screws, plug and cable on the mast). The inertia is the sum of: the plate
    with mast, the cradle and the cap as solids of their own shape at their sliced mass; the camera as a
    uniform block the size of the housing box at the CAD's camera mass (ASSUMED: the camera has not been
    weighed or measured); and the rest (screws, plug, cable) as a point mass at the one place that gives
    the CAD's total centre of mass."""
    import trimesh

    fm = flange_mount()
    parts, fz = fm["folder"] / "parts", fm["flange_z_mm"]
    own = json.loads((fm["folder"] / "checks.json").read_text())["stack"]["mount_itself"]
    total = float(own["total_kg"])
    com = _mount_to_end_link(np.array([own["centre_of_mass_G"]], float), fz)[0]
    rows = []
    for name, stl in (("mast", "mast"), ("cradle", "cradle"), ("cap", "cap"), ("camera", "ref_housing")):
        mesh = trimesh.load(parts / f"{stl}.stl", force="mesh")
        mass = float(own["mass_kg"][name])
        unit = np.asarray(mesh.moment_inertia, float) / mesh.volume * 1e-6        # per kg, about its own centre, G axes
        rows.append((name, mass, _mount_to_end_link(np.array([mesh.center_mass]), fz)[0], mass * _MOUNT_AXES @ unit @ _MOUNT_AXES.T))
    rest = total - sum(r[1] for r in rows)
    if rest < -1e-9:
        raise ValueError(f"{fm['folder'] / 'checks.json'}: the parts weigh more than the stated total")
    if rest > 1e-6:
        rows.append(("screws, plug, cable", rest, (total * com - sum(r[1] * r[2] for r in rows)) / rest, np.zeros((3, 3))))
    inertia = np.zeros((3, 3))
    for _, mass, c, I in rows:
        d = c - com
        inertia += I + mass * (d @ d * np.eye(3) - np.outer(d, d))
    return dict(mass=total, com=com, inertia=inertia, parts=[dict(name=n, mass=m, com=c) for n, m, c, _ in rows])


MOUNT_COLOURS = dict(plate=[0.95, 0.45, 0.10, 1], head=[0.20, 0.45, 0.85, 1], plug=[0.10, 0.60, 0.55, 1])


def _add_flange_mounts(spec: mujoco.MjSpec) -> None:
    """The stacked camera mount on both arm_*_end_link: collision pieces fmnt_<side>_<plate|head|plug>_<i>
    and one body fmnt_<side> with its mass. The left one is the right one turned half a turn about the
    tool axis (mount_side_map)."""
    pieces, inr = flange_mount_pieces(), flange_mount_inertial()
    for side in ("r", "l"):
        R = mount_side_map(load_tool_proxy(side), side)
        end = spec.body(f"arm_{side}_end_link")
        for kind in MOUNT_PIECES:
            for i, V in enumerate(pieces[kind]):
                _add_convex(spec, end, f"{MOUNT_GEOM_PREFIX}{side}_{kind}_{i}", V @ R.T, MOUNT_COLOURS[kind])
        _add_inertial(end, f"{MOUNT_GEOM_PREFIX}{side}".rstrip("_"), inr["mass"], R @ inr["com"], R @ inr["inertia"] @ R.T)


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
    dy = j.get("post_dy_rear", j["post_dy"]) if j["corner"] == "rear_right" else j["post_dy"]
    post = np.array([hp["cx"] + j["post_dx"], hp["cy"] + JIB_POST_CORNERS[j["corner"]] * dy])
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


def _add_floor(wb) -> None:
    floor = wb.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [6, 6, 0.1]
    floor.pos = [ROOM["w"] * IN / 2, ROOM["d"] * IN / 2, 0]
    floor.rgba = [0.82, 0.84, 0.86, 1]
    floor.contype = 0      # visual only: the chassis is driven kinematically, wheels do not touch
    floor.conaffinity = 0


def riser_footprint() -> tuple[float, float, float, float]:
    """x0, y0, x1, y1 of the block between the base top and the drum (inches): HOPPER_RISER["w"] wide, centred on
    the drum in x; from its front face to its rear face, each 10 in from the drum centre when not given."""
    hp, r = HOPPER, HOPPER_RISER
    front = hp["cy"] - 10.0 if r["front"] is None else r["front"]
    rear = hp["cy"] + 10.0 if r["rear"] is None else r["rear"]
    if not (r["w"] > 0 and rear > front):
        raise ValueError(f"the hopper riser must have a size: width {r['w']} in, front y {front} in, rear y {rear} in")
    return (hp["cx"] - r["w"] / 2, front, hp["cx"] + r["w"] / 2, rear)


def _add_hopper(wb, steel) -> None:
    hb = HOPPER_BASE
    _box(wb, "hopper_base",
         [(hb["x0"] + hb["w"] / 2) * IN, (hb["y0"] + hb["d"] / 2) * IN, hb["h"] / 2 * IN],
         [hb["w"] / 2 * IN, hb["d"] / 2 * IN, hb["h"] / 2 * IN], steel)

    hp = HOPPER
    bottom_in = hp["rim"] - hp["depth"]
    # pedestal between the base top and the hopper bottom (treated as solid)
    if HOPPER_RISER == HOPPER_RISER_DEFAULT:      # the tracked plans' model: these lines, unchanged
        _box(wb, "hopper_pedestal",
             [hp["cx"] * IN, hp["cy"] * IN, (hb["h"] + bottom_in) / 2 * IN],
             [10 * IN, 10 * IN, (bottom_in - hb["h"]) / 2 * IN], steel)
    else:
        x0, y0, x1, y1 = riser_footprint()
        _box(wb, "hopper_pedestal",
             [(x0 + x1) / 2 * IN, (y0 + y1) / 2 * IN, (hb["h"] + bottom_in) / 2 * IN],
             [(x1 - x0) / 2 * IN, (y1 - y0) / 2 * IN, (bottom_in - hb["h"]) / 2 * IN], steel)
    floor_g = wb.add_geom()
    floor_g.name = "hopper_floor"
    floor_g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    floor_g.size = [(hp["inner_r"] + hp["wall"]) * IN, HOPPER_FLOOR_IN / 2 * IN, 0]
    floor_g.pos = [hp["cx"] * IN, hp["cy"] * IN, (bottom_in + HOPPER_FLOOR_IN / 2) * IN]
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


def _add_dest_box(wb, steel) -> None:
    card = [0.72, 0.56, 0.36, 1]
    for name, centre, half in dest_box_boxes():
        _box(wb, name, centre * IN, half * IN, steel if name.endswith("platform") else card)


def bin_pivot_in() -> tuple[float, float]:
    """The point a turned bin (SOURCE_BIN["yaw_deg"]) turns about: the middle of the w wall's outside face."""
    sb = SOURCE_BIN
    return (sb["x0"], sb["y0"] + sb["d"] / 2)


def _turn_bin(wb, yaw: float) -> None:
    """Turn the bin's floor and walls, already added square, by `yaw` about bin_pivot_in()."""
    c, s = np.cos(yaw), np.sin(yaw)
    px, py = (v * IN for v in bin_pivot_in())
    for g in wb.geoms:
        if g.name == "bin_floor" or g.name.startswith(BIN_WALL_GEOM_PREFIX):
            dx, dy = g.pos[0] - px, g.pos[1] - py
            g.pos = [px + c * dx - s * dy, py + s * dx + c * dy, g.pos[2]]
            g.quat = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]


def _add_workcell(spec: mujoco.MjSpec) -> None:
    wb = spec.worldbody
    check_layout()
    _add_floor(wb)
    steel = [0.62, 0.66, 0.70, 1]
    if dest_box():
        _add_dest_box(wb, steel)
    else:
        _add_hopper(wb, steel)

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
    if sb.get("yaw_deg"):
        _turn_bin(wb, np.deg2rad(sb["yaw_deg"]))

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
        elif CAMERA == "flange":
            _add_flange_mounts(spec)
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
