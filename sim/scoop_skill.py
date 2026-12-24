"""Parametric dig for the flange-mounted scoops: a checked waypoint chain, or a refusal that names the limit.

    rig = Rig(bin_height_in=30)
    res = dig(rig, DigParams(surface_h=0.45, entry_x=0.45, entry_pitch_deg=-20, depth=0.08, push=0.14))
    res.ok, res.waypoints, res.refusal

The dig is a stroke of the scoop LIP in a vertical plane (u = distance from the inside face of the bin's near
wall along the robot's heading, z = height):

    ABOVE      lip above the rim, at the entry pitch
    HOVER      straight down to just above the product surface, behind the entry point on the entry line
    PLUNGE     along the flat floor's own direction to `depth` below the surface
    PUSH       level push of `push` at that depth                                  (the scoop is loaded from here)
    TURN       turn to the exit pitch about the rear end of the flat floor
    LIFT       straight up at the exit pitch
    TURN_UP    turn to the carry pitch as low as that is possible
    CLEAR      lip above the rim at the carry pitch, ready for the chassis to back off

"Pitch" is the angle of the bowl's flat floor, nose (lip) up positive, in degrees. Lengths are metres.
The chassis does not move during the chain; its station is part of the result.

Rules checked at every waypoint and along every straight joint-space move between two of them:
robot to workcell 50 mm (bin walls included, always); scoop to bin floor `Rules.floor` (the scoop is in the
product there); camera and bracket `Rules.food` and arm links `Rules.wrist` above the product surface (only the
scoop touches product), and with `Rules.adapter` set the scoop's flange adapter that far above it too; self clearance and
coupled joint limits of ik.py; scoop to scoop 20 mm; torso tilt and waist shift; joint limits with ik.py's
margin and shoulder j2 < 0 (by the solver's bounds); and, while loaded, the pitch inside the band of the move.

Everything is deterministic: the same parameters give the same chain or the same refusal.
"""
from __future__ import annotations

import copy
import json
import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

import g2_model
import ik

ROOT = Path(__file__).resolve().parent
IN = g2_model.IN
TORSO = ik.BODY[:3]                      # torso roll (body joint 4) and waist yaw (joint 5) stay at zero
ARMS = {"r": ik.ARM_R, "l": ik.ARM_L}
MIRROR = np.array([-1, 1, -1, 1, -1, 1, -1.0])     # q_left = MIRROR * q_right is the mirror posture
LAT = 0.17                               # m, lip centre from the robot's mid-plane
SEEDS = json.loads((ROOT / "scoop_seeds.json").read_text())["seeds"]
_DEFAULTS = {n: copy.deepcopy(getattr(g2_model, n)) for n in ("BAIL", "JIB", "HOPPER", "SOURCE_BIN", "BIN_CUTOUT")}


@dataclass(frozen=True)
class Rules:
    env: float = ik.ENV_CLEARANCE        # robot, scoop and camera to the workcell
    self_: float = ik.SELF_CLEARANCE     # non-neighbouring robot parts (as ik.py counts them)
    scoops: float = 0.020                # scoop to scoop
    floor: float = 0.010                 # scoop to the bin floor while digging (instead of env)
    food: float = 0.050                  # camera and bracket above the product surface
    wrist: float = 0.010                 # arm links above the product surface (only the scoop touches product)
    tilt_deg: float = float(np.rad2deg(ik.MAX_TORSO_TILT))
    shift: float = ik.MAX_WAIST_SHIFT
    lip_tol: float = 0.010               # lip position error of a waypoint
    pitch_tol_deg: float = 2.0
    roll_tol_deg: float = 3.0
    yaw_tol_deg: float = 25.0            # toe-in of the scoop against the robot's heading
    load_band_deg: float = 3.0           # loaded move: pitch stays within its two end pitches plus this
    carry_band_deg: float = 5.0          # loaded carry: pitch stays this close to the carry pitch
    line_tol: float = 0.030              # lip stays this close to the straight line between two waypoints
    max_joint_step: float = 0.9          # rad between neighbouring waypoints (a larger step is an IK branch jump)
    wall_margin: float = 0.12            # lip centre to a bin wall, by the parameters alone
    com_forward: float | None = None     # cap on the centre of mass ahead of the wheel-base centre (None: not checked)
    load_kg: float = 0.0                 # product in each scoop, counted in the centre of mass
    adapter: float | None = None         # the scoop's flange adapter above the product surface (None: not checked)


# With the camera mount stacked on the flange the adapter is the lowest piece next to the plate, and the dig is
# chosen so that it stays out of the product: checked like the camera, at 0 mm. Without the plate it is not checked
# (the plans made that way let the bare adapter dip in by up to 11 mm when the joints do not arrive together).
RULES = Rules(adapter=0.0) if g2_model.CAMERA == "flange" else Rules()


@dataclass(frozen=True)
class DigParams:
    surface_h: float                 # product surface above the bin's inside floor
    entry_x: float                   # where the lip meets the surface: from the inside face of the near wall
    entry_y: float = 0.0             # ... and across the bin, from its centre line (robot's left positive)
    entry_pitch_deg: float = -20.0   # flat floor while entering and pushing
    depth: float = 0.08              # lip below the surface at the end of the plunge
    push: float = 0.14               # level push at that depth
    exit_pitch_deg: float = -20.0    # flat floor while lifting out (0 to -30)
    arms: str = "both"               # "both", "right" or "left"
    standoff: float | None = None    # chassis centre to the outside face of the near wall; None = try STANDOFFS
    clear_above_rim: float = 0.16    # lip above the rim at the end
    idle: str = "above"              # one arm: the other waits "above" the bin, or "tucked": no target, from the reset pose

    def key(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    def written(self) -> dict:
        """The parameters as a plan file records them: `idle` only when it is not the default, so a plan made
        with both arms or the default idle arm is byte for byte what it was before `idle` existed. A reader
        takes a missing `idle` as "above"."""
        d = asdict(self)
        if d["idle"] == "above":
            del d["idle"]
        return d


# The default dig, one for all three tool sets. Why these numbers:
# - entry at -28 deg: the peanut runs lift more the flatter the scoop enters (B at -19 lifts 81, at -25 56), but
#   the arm link behind the bowl must stay 10 mm above the product (Rules.wrist). With an 80 mm deep lip -20 breaks
#   that at once and -25 by 1 to 2 mm when the joints do not arrive together; -28 is the flattest pitch tried
#   that keeps it in both arrival profiles;
# - depth 80 mm: about 2.5 pieces more per mm, limited by the same wrist rule;
# - push 140 mm: the long push of the best peanut stroke (U20b);
# - exit at -20 deg: leaving at -20 keeps most of the load (A 51 of 65, B 40 of 55), -30 loses more.
DEFAULT_DIG = dict(entry_x=0.45, entry_y=0.0, entry_pitch_deg=-28.0, depth=0.08, push=0.14, exit_pitch_deg=-20.0)
if g2_model.CAMERA == "flange":
    # With the camera mount stacked on the flange the plate is the lowest part behind the bowl: at -28 deg and
    # 80 mm it is 49.7 mm above the product in the push when the joints do not arrive together (50 needed), and the
    # adapter under it dips in. The plate rises about 6 mm and the adapter 4.5 mm per degree of entry pitch. -40 is
    # the flattest entry of those tried (-28 to -40, depth 50 to 100 mm) that keeps the full depth with the plate
    # 60 mm and the adapter 1 mm above the product in both arrival profiles; estimated cost about a quarter of
    # the load (entry pitch is worth about 3 pieces per degree, depth 2.5 per mm in the peanut runs).
    DEFAULT_DIG["entry_pitch_deg"] = -40.0

STANDOFFS = (0.445, 0.50, 0.56)      # tried in this order when DigParams.standoff is None
# How often a move of the dig that breaks a rule is halved. With the camera mount on the flange once more: the plate
# and the adapter ride low over the product in the push, where the torso joints move far, and a move must be short
# for them to stay up when the joints do not arrive together.
REFINE_DEPTH = 3 if g2_model.CAMERA == "flange" else 2


@dataclass(frozen=True)
class Refusal:
    stage: str                       # waypoint or move where it failed
    limit: str                       # "parameters", "ik", "env", "floor", "self", "scoops", "food", "coupled", ...
    detail: str                      # the pair, joint or reason
    value: float | None = None       # the number that failed (m, deg or rad by the limit)
    required: float | None = None

    def __str__(self) -> str:
        num = "" if self.value is None else f" {self.value:.4g} (needs {self.required:.4g})"
        return f"{self.stage}: {self.limit}{num} {self.detail}".rstrip()


@dataclass
class DigResult:
    ok: bool
    params: DigParams
    station: dict | None = None                  # base_x, base_y, base_yaw of the chassis during the dig
    waypoints: list[dict] = field(default_factory=list)
    refusal: Refusal | None = None
    tried: list[dict] = field(default_factory=list)   # one entry per standoff tried
    summary: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ArmTarget:
    lip: tuple[float, float, float]      # world
    pitch_deg: float
    hold: bool = False                   # idle arm: the position is a wish, only the rules are binding


@dataclass(frozen=True)
class Ctx:
    """What applies to a posture or a move besides the fixed rules."""
    dig: bool = False                    # scoop may come within Rules.floor of the bin floor
    surface_z: float | None = None       # product surface (world z) under the food rule; None = no product near
    plane: tuple | None = None           # ((nx, ny, nz), c): every robot point keeps Rules.env behind n . p <= c
    loaded: tuple[str, ...] = ()         # sides whose scoop carries product
    band: dict | None = None             # side -> (pitch_min, pitch_max) to keep along a move
    idle: tuple[str, ...] = ()           # sides whose scoop does not dig: it stays Rules.food above the product


def profiles(qa: dict, qb: dict, n: int):
    """(label, posture) along the move qa -> qb: n postures with all joints in step ("sync"), then n with every
    joint moving at one speed until it arrives ("indep"). The chassis joints, if they differ, go in step."""
    keys = [k for k in qa if k in qb]
    a, b = np.array([qa[k] for k in keys]), np.array([qb[k] for k in keys])
    d = b - a
    arm = np.array([k not in ik.BASE for k in keys])
    for t in np.linspace(0.0, 1.0, n):
        yield "sync", dict(zip(keys, a + t * d))
    far = float(np.max(np.abs(d[arm]))) if arm.any() else 0.0
    if far > 1e-9:
        for t in np.linspace(0.0, 1.0, n):
            yield "indep", dict(zip(keys, a + np.where(arm, np.sign(d) * np.minimum(np.abs(d), far * t), t * d)))


def mirror_arm(q: dict, src: str = "r") -> dict:
    dst = "l" if src == "r" else "r"
    return {d: float(s * q[a]) for d, a, s in zip(ARMS[dst], ARMS[src], MIRROR) if a in q}


def seed_q(name: str) -> dict:
    q = dict(SEEDS[name])
    return {**q, **mirror_arm(q), ik.BODY[3]: 0.0, ik.BODY[4]: 0.0}


class Rig:
    """The robot with its scoops in one workcell variant, the solver and the rule checks."""

    def __init__(self, bin_height_in: float | None = None, bail: bool = True, jib: bool = True,
                 jib_corner: str = "front_right", rules: Rules = RULES, bin_size_in: tuple | None = None,
                 cutout: dict | None = None, bin_bottom_in: float | None = None):
        """bin_size_in: (along x, along y) footprint; cutout: entries of g2_model.BIN_CUTOUT to change (w=0 is
        no cutout). What is not given stays as the environment set it.
        bin_bottom_in: the inside bottom of the bin above the room floor when the bin stands on something (a
        pallet). The model's bin is not changed (its walls reach the room floor); product heights are then
        measured from this bottom and no part of a scoop may come within Rules.floor of it."""
        self.bin_bottom = None if bin_bottom_in is None else float(bin_bottom_in) * IN
        for n, d in _DEFAULTS.items():
            getattr(g2_model, n).clear()
            getattr(g2_model, n).update(copy.deepcopy(d))
        if g2_model.HAS_GRIPPER:
            raise ValueError("scoop_skill needs a scoop tool: set G2_TOOL (and G2_CAMERA=forearm or flange)")
        if bin_height_in is not None:
            g2_model.SOURCE_BIN["h"] = float(bin_height_in)
        if bin_size_in is not None:
            g2_model.SOURCE_BIN.update(g2_model.bin_footprint(*bin_size_in))
        if cutout is not None:
            g2_model.BIN_CUTOUT.update(cutout)
        if g2_model.DEST_BOX["on"]:              # the carton has nothing overhead
            bail = jib = False
        g2_model.BAIL["on"], g2_model.JIB["on"], g2_model.JIB["corner"] = bool(bail), bool(jib), jib_corner
        self.rules = rules
        self.bin_height_in = float(g2_model.SOURCE_BIN["h"])
        self.jib_corner = jib_corner if jib else None
        self.overhead = g2_model.overhead_parts()
        self.model = m = g2_model.build_model()
        self.chk = chk = ik.Checker(m)
        self.data = chk.data
        name = lambda g: m.geom(g).name                                    # noqa: E731
        self.gname = lambda g: name(g) or m.body(m.geom_bodyid[g]).name    # noqa: E731
        robot, env = chk.robot_geoms, chk.env_geoms
        self.tool = {s: [g for g in robot if name(g).startswith(f"{ik.TOOL_GEOM}{s}_")] for s in "rl"}
        # the camera with what holds it, on the forearm or on the flange: under the product rule Rules.food
        self.cam = {s: [g for g in robot if name(g).startswith((f"{ik.CAMERA_GEOM}{s}_", f"{ik.MOUNT_GEOM}{s}_"))]
                    for s in "rl"}
        self.adapter = [g for s in "rl" for g in self.tool[s] if name(g) == f"{ik.TOOL_GEOM}{s}_mount"]
        tools = set(self.tool["r"] + self.tool["l"])
        self.bail_geoms = [g for g in env if name(g).startswith(g2_model.BAIL_GEOM_PREFIX)]
        # the arm links proper: under the product rule (Rules.wrist), as the camera is under Rules.food
        arm_body = lambda g: m.body(m.geom_bodyid[g]).name.startswith(("arm_r", "arm_l"))   # noqa: E731
        cams = set(self.cam["r"] + self.cam["l"])
        self.link_geoms = [g for g in robot if g not in tools and g not in cams and arm_body(g)]
        self.verts = {g: m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]: m.mesh_vertadr[m.geom_dataid[g]]
                                     + m.mesh_vertnum[m.geom_dataid[g]]].copy()
                      for g in robot if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH}
        self.wc = self._workcell()
        self.tools = self._tool_info()
        self.same_tools = self.tools["r"]["option"] == self.tools["l"]["option"]
        self.head = {n: 0.0 for n in ik.HEAD}
        self.extra_seeds: list[dict] = []        # more starting postures for dig(), see seed_names()
        self.base_body = m.body("base_link").id
        self.wheel_bodies = [b for b in range(m.nbody) if "wheel" in m.body(b).name]
        self.tool_body = {s: int(m.geom_bodyid[self.tool[s][0]]) for s in "rl"}
        self.flange = ik.has_flange_camera(m)
        self.wrist_adr = {n: int(m.jnt_qposadr[m.joint(n).id]) for n in ik.WRIST_J7 + ik.ELBOW_J4}

    # ---- numbers read back from the model ---------------------------------------------------------------------
    def _workcell(self) -> dict:
        """Bin and destination in metres, from the model's own parameters (so a wall with a cutout, another
        footprint or the carton in place of the hopper need nothing special here). hop_c, hop_r and hop_rim_z
        describe the destination opening whatever it is: centre, half its clear size along y, rim height.
        cutout: None, or the opening's wall, its sill (world z) and its two ends along the wall (world)."""
        sb, op, cut = g2_model.SOURCE_BIN, g2_model.dest_opening(), g2_model.bin_cutout()
        fl = self.model.geom("bin_floor")
        x0, y0, t = sb["x0"] * IN, sb["y0"] * IN, sb["wall"] * IN
        x1, y1 = x0 + sb["w"] * IN, y0 + sb["d"] * IN
        out = dict(bin_x=(x0 + t, x1 - t), bin_y=(y0 + t, y1 - t),                      # inside faces
                   bin_x_out=x0,                                                        # outside face of the near wall
                   bin_floor_z=float(fl.pos[2] + fl.size[2]), bin_rim_z=sb["h"] * IN, cutout=None,
                   hop_c=(op["centre"][0] * IN, op["centre"][1] * IN), hop_r=op["size"][1] / 2 * IN,
                   hop_rim_z=op["rim"] * IN, dest_kind=op["kind"], dest_half_x=op["size"][0] / 2 * IN)
        if cut:
            mid = 0.5 * (y0 + y1) if cut["side"] in ("w", "e") else 0.5 * (x0 + x1)
            out["cutout"] = dict(side=cut["side"], sill_z=cut["sill"] * IN,
                                 span=(mid + (cut["x"] - cut["w"] / 2) * IN, mid + (cut["x"] + cut["w"] / 2) * IN))
        if self.bin_bottom is not None:
            if not out["bin_floor_z"] <= self.bin_bottom < out["bin_rim_z"]:
                raise ValueError("bin_bottom_in must be between the model's bin floor and the rim")
            out["bin_floor_z"] = self.bin_bottom
        return out

    def _tool_info(self) -> dict:
        """Per side: scoop option, best carry pitch, the rear end of the flat floor in the lip frame (along the
        floor toward the lip, along the floor normal) and the centroid of a struck load in the end link."""
        self.set({**{n: 0.0 for n in ik.BODY}, **ik.RESET_POSE, "base_x": 0.0, "base_y": 0.0, "base_yaw": 0.0})
        out = {}
        for s in "rl":
            doc = g2_model.load_tool_proxy(s)
            frame = g2_model.bowl_frame(s, doc)
            b = self.chk.bowl(s)
            if b["floor_rear"] is None or frame["best_carry_pitch_deg"] is None:
                raise ValueError(f"G2_TOOL={g2_model.TOOL}: the scoop file has no flat floor or carry pitch (needs Rev F2)")
            rel = b["floor_rear"] - b["lip"]
            pay = doc["payload_for_the_sim"]
            out[s] = dict(option=str(frame["option"]), carry_pitch_deg=float(frame["best_carry_pitch_deg"]),
                          ramp_deg=frame["ramp_deg"], mass_kg=frame["mass_kg"],
                          pivot=(float(rel @ b["forward"]), float(rel @ b["normal"])),
                          struck_centroid=(g2_model.tool_side_map(doc, s) @ np.array(pay["struck_centroid_m"], float)).tolist(),
                          struck_volume_L=float(pay["struck_volume_L"]))
        return out

    # ---- state ------------------------------------------------------------------------------------------------
    def set(self, q: dict) -> None:
        self.chk.set_q(q)

    def bowl(self, side: str):
        """Lip centre, flat-floor forward axis (toward the lip), across axis and floor normal (opening side)."""
        s = self.model.site(f"tcp_{side}").id
        R = self.data.site_xmat[s].reshape(3, 3)
        return self.data.site_xpos[s].copy(), R[:, 0].copy(), R[:, 1].copy(), R[:, 2].copy()

    def pitch_deg(self, side: str) -> float:
        return float(np.degrees(np.arcsin(np.clip(self.bowl(side)[1][2], -1, 1))))

    def low_point(self, geoms, box=None) -> float:
        """Lowest z of the mesh vertices of `geoms` (inside the plan box (x0, x1, y0, y1) if given)."""
        d, low = self.data, np.inf
        for g in geoms:
            V = self.verts.get(g)
            if V is None or d.geom_xpos[g][2] - self.model.geom_rbound[g] >= low:
                continue
            W = V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            if box is not None:
                W = W[(W[:, 0] > box[0]) & (W[:, 0] < box[1]) & (W[:, 1] > box[2]) & (W[:, 1] < box[3])]
            if len(W):
                low = min(low, float(W[:, 2].min()))
        return low

    def beyond_plane(self, plane) -> float:
        """Largest n . p - c over the robot's collision vertices (negative: all of it is behind the plane)."""
        n, c = np.asarray(plane[0], float), float(plane[1])
        d, worst = self.data, -np.inf
        for g, V in self.verts.items():
            if d.geom_xpos[g] @ n + self.model.geom_rbound[g] - c <= worst:
                continue
            worst = max(worst, float(((V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]) @ n).max() - c))
        return worst

    def bail_plane(self) -> tuple | None:
        """The vertical plane through the bail's near face, seen from the front dock (-y side)."""
        if not self.bail_geoms:
            return None
        return ((0.0, 1.0, 0.0), self.wc["hop_c"][1] - g2_model.BAIL["thick"] / 2 * IN)

    def com(self, load_kg: float | None = None) -> dict:
        """Centre of mass of the whole robot (scoops, cameras and `load_kg` of product in each scoop, default
        Rules.load_kg) at the posture last set, in the chassis frame and measured from the centre of the wheel
        base (the mean of the wheel bodies): forward (chassis +x), left, height above the floor, and the mass."""
        m, d = self.model, self.data
        load = self.rules.load_kg if load_kg is None else load_kg
        mass = float(m.body_subtreemass[self.base_body])
        c = d.subtree_com[self.base_body] * mass
        for s in "rl":
            b = self.tool_body[s]
            c = c + load * (d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.array(self.tools[s]["struck_centroid"]))
        mass += 2 * load
        centre = np.mean([d.xpos[b] for b in self.wheel_bodies], axis=0)
        R = d.xmat[self.base_body].reshape(3, 3)
        v = R.T @ (c / mass - centre)
        return dict(forward=float(v[0]), left=float(v[1]), height=float(c[2] / mass), mass=mass)

    def gravity_torque(self, load_kg: float | None = None) -> dict:
        """Static joint torque (N m) that holds the posture last set against gravity, with `load_kg` of product
        in each scoop: joint name -> torque, for the torso and arm joints."""
        m, d = self.model, self.data
        load = self.rules.load_kg if load_kg is None else load_kg
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        tau = d.qfrc_bias.copy()
        jacp = np.zeros((3, m.nv))
        for s in "rl":
            b = self.tool_body[s]
            p = d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.array(self.tools[s]["struck_centroid"])
            mujoco.mj_jac(m, d, jacp, None, p, b)
            tau -= jacp.T @ (load * m.opt.gravity)
        return {n: float(tau[m.jnt_dofadr[m.joint(n).id]]) for n in ik.BODY + ik.ARM_R + ik.ARM_L}

    # ---- rule numbers of the current state ----------------------------------------------------------------------
    def _margins(self, ctx: Ctx, cutoff: float) -> dict:
        """name -> (true distance or value, its requirement, pair). Smaller than the requirement = broken.
        Each group reports its pair with the least margin, against that pair's own requirement."""
        chk, R = self.chk, self.rules
        out = {}
        relax = ik.dig_relax(R.floor) if ctx.dig else None
        for k, group in (("env", "env"), ("self", "self"), ("scoops", "hand")):
            c = chk.clearance(group, cutoff, relax if k == "env" else None)
            out[k] = (c.distance, c.required, chk.pair_names(c.pair))
        if ctx.surface_z is not None:
            wc = self.wc
            box = (*wc["bin_x"], *wc["bin_y"])
            out["food"] = (min(cutoff, self.low_point(self.cam["r"] + self.cam["l"], box) - ctx.surface_z), R.food,
                           "camera or bracket above the product surface")
            out["wrist"] = (min(cutoff, self.low_point(self.link_geoms, box) - ctx.surface_z), R.wrist,
                            "arm link above the product surface")
            if R.adapter is not None:
                out["adapter"] = (min(cutoff, self.low_point(self.adapter, box) - ctx.surface_z), R.adapter,
                                  "scoop adapter above the product surface")
        if ctx.surface_z is not None and ctx.idle:
            wc = self.wc
            low = self.low_point([g for s in ctx.idle for g in self.tool[s]], (*wc["bin_x"], *wc["bin_y"]))
            out["idle"] = (min(cutoff, low - ctx.surface_z), R.food, "idle scoop above the product surface")
        if self.bin_bottom is not None:
            out["floor"] = (min(cutoff, self.low_point(self.tool["r"] + self.tool["l"]) - self.bin_bottom), R.floor,
                            "scoop above the raised bin bottom")
        if ctx.plane is not None:
            out["plane"] = (min(cutoff, -self.beyond_plane(ctx.plane)), R.env, "robot to the bail plane")
        return out

    def _state_limits(self) -> list[tuple[str, float, float]]:
        chk, R = self.chk, self.rules
        tilt, shift = chk.torso_state()
        out = [("coupled", max(0.0, chk.coupled_violation()), 1e-3),
               ("tilt", float(np.degrees(tilt)), R.tilt_deg + 0.5),
               ("shift", shift, R.shift + 0.01)]
        if R.com_forward is not None:
            out.append(("com", self.com()["forward"], R.com_forward))
        return out

    def wrist_excess(self) -> float:
        """rad the wrist roll of the posture last set is beyond what the camera mount allows (ik.wrist_excess)."""
        return ik.wrist_excess(self.model, {n: float(self.data.qpos[a]) for n, a in self.wrist_adr.items()})

    # ---- solve ------------------------------------------------------------------------------------------------
    def solve(self, base: dict, targets: dict[str, ArmTarget], seed: dict, free: tuple[str, ...], ctx: Ctx,
              mirror: bool = False, torso: bool = True, nfev: int = 120, mg: float = 0.008, reg: float = 0.01) -> dict:
        """Least-squares posture. `free`: sides whose arm joints are solved; with mirror=True only the first is
        and the other arm is its mirror image. Joints not solved keep the seed's values."""
        R = self.rules
        names = (TORSO if torso else []) + [n for s in (free[:1] if mirror else free) for n in ARMS[s]]
        lo, hi = ik.bounds(self.model, names)
        x0 = np.clip(np.array([seed[n] for n in names]), lo + 1e-4, hi - 1e-4)
        yaw = base["base_yaw"]
        h = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        fixed = {**self.head, **seed, **base, ik.BODY[3]: 0.0, ik.BODY[4]: 0.0}
        j6 = [i for i, n in enumerate(names) if n.endswith("joint6")]

        def full(x):
            q = {**fixed, **dict(zip(names, x))}
            if mirror:
                q.update(mirror_arm(q, free[0]))
            return q

        def residual(x):
            self.set(full(x))
            res = []
            for s, t in targets.items():
                lip, fwd, across, nrm = self.bowl(s)
                p = np.radians(t.pitch_deg)
                res += [(1.0 if t.hold else 10.0) * (lip - np.array(t.lip)),
                        np.array([3.0 * (fwd[2] - np.sin(p)), 3.0 * across[2], 1.0 * (h[0] * fwd[1] - h[1] * fwd[0]),
                                  3.0 * max(0.0, -nrm[2])])]
            res.append(20.0 * np.array([max(0.0, v - (lim - (0.003 if k != "coupled" else 0.0)))
                                        for k, v, lim in self._soft_limits()]))
            res.append(30.0 * np.array([max(0.0, req + mg - d) for d, req, _ in
                                        self._margins(ctx, max(R.env, R.food) + mg + 0.05).values()]))
            res.append(0.3 * x[j6])
            res.append(reg * (x - x0))
            return np.concatenate(res)

        sol = least_squares(residual, x0, bounds=(lo, hi), diff_step=1e-3, max_nfev=nfev)
        q = full(sol.x)
        return {n: float(q[n]) for n in ik.BODY + ik.ARM_R + ik.ARM_L + ik.BASE + ik.HEAD}

    def solve_arms(self, base: dict, targets: dict[str, ArmTarget], seed: dict, ctx: Ctx, lead: str | None = None,
                   mirror: bool | None = None, mg: float = 0.008) -> dict:
        """Posture for the targets of both arms: as mirror images when the two scoops are the same and the
        targets are (mirror=None decides by the scoops), else the lead arm with the torso, then the other arm
        with the torso where the first put it."""
        lead = lead or next(iter(targets))
        if mirror is None:
            mirror = self.same_tools and len(targets) == 2 and not any(t.hold for t in targets.values())
        if mirror:
            return self.solve(base, {lead: targets[lead]}, seed, (lead,), ctx, mirror=True, mg=mg)
        q = self.solve(base, {lead: targets[lead]}, seed, (lead,), ctx, mg=mg)
        for s in targets:
            if s != lead:
                q = self.solve(base, {s: targets[s]}, q, (s,), ctx, torso=False, nfev=80, mg=mg)
        return q

    def repair(self, q: dict, ctx: Ctx, mg: float = 0.03, nfev: int = 600) -> dict:
        """Nudge a posture until it keeps the rules with `mg` to spare, staying near q (no lip target)."""
        base = {n: q[n] for n in ik.BASE}
        return self.solve(base, {}, q, ("r", "l"), ctx, mg=mg, reg=0.05, nfev=nfev)

    # (deg, m) the solver stays inside the torso tilt and waist shift caps by this much. The checks use the caps
    # themselves. A caller that joins postures by joint moves sets it, so that a move between two postures at a
    # cap does not pass it when the torso joints do not arrive together.
    solve_spare: tuple[float, float] = (0.0, 0.0)

    def _soft_limits(self):
        """As _state_limits, but against the planning values (the check allows a little more)."""
        chk, R = self.chk, self.rules
        cv = 0.0
        for idx, A, b in chk.coupled:
            cv = max(cv, float(np.max(A @ self.data.qpos[idx] - (b - ik.COUPLED_MARGIN))))
        tilt, shift = chk.torso_state()
        spare_tilt, spare_shift = self.solve_spare
        out = [("coupled", max(0.0, cv), 0.0), ("tilt", float(tilt), np.radians(R.tilt_deg - spare_tilt)),
               ("shift", shift, R.shift - spare_shift)]
        if R.com_forward is not None:
            out.append(("com", self.com()["forward"], R.com_forward))
        return out

    # ---- check ------------------------------------------------------------------------------------------------
    def report(self, q: dict, targets: dict[str, ArmTarget] | None = None, ctx: Ctx = Ctx(), stage: str = "") -> dict:
        """Every rule number of posture q. report["refusal"] is the first broken limit, or None."""
        self.set(q)
        R = self.rules
        yaw = q["base_yaw"]
        h = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        rep: dict = dict(lip={}, pitch_deg={}, roll_deg={}, yaw_deg={}, lip_err={})
        refusal = None

        def refuse(limit, detail, value=None, required=None):
            nonlocal refusal
            if refusal is None:
                refusal = Refusal(stage, limit, detail, None if value is None else float(value), required)

        for s in "rl":
            lip, fwd, across, nrm = self.bowl(s)
            rep["lip"][s] = [round(float(v), 4) for v in lip]
            rep["pitch_deg"][s] = round(float(np.degrees(np.arcsin(np.clip(fwd[2], -1, 1)))), 2)
            rep["roll_deg"][s] = round(float(np.degrees(np.arcsin(np.clip(across[2], -1, 1)))), 2)
            rep["yaw_deg"][s] = round(float(np.degrees(np.arctan2(h[0] * fwd[1] - h[1] * fwd[0], h[:2] @ fwd[:2]))), 2)
            t = (targets or {}).get(s)
            if t is None:
                continue
            err = float(np.linalg.norm(lip - np.array(t.lip)))
            rep["lip_err"][s] = round(err, 4)
            why = f"{'right' if s == 'r' else 'left'} scoop; held back by {self._binding(q, s, ctx)}"
            if not t.hold and err > R.lip_tol:
                refuse("ik", f"lip {err * 1e3:.0f} mm from its target, {why}", err, R.lip_tol)
            if abs(rep["pitch_deg"][s] - t.pitch_deg) > R.pitch_tol_deg:
                refuse("ik", f"pitch {rep['pitch_deg'][s]:.1f} deg instead of {t.pitch_deg:.1f}, {why}",
                       abs(rep["pitch_deg"][s] - t.pitch_deg), R.pitch_tol_deg)
            if abs(rep["roll_deg"][s]) > R.roll_tol_deg or nrm[2] <= 0:
                refuse("ik", f"roll {rep['roll_deg'][s]:.1f} deg, {why}", abs(rep["roll_deg"][s]), R.roll_tol_deg)
            if abs(rep["yaw_deg"][s]) > R.yaw_tol_deg:
                refuse("ik", f"toe-in {rep['yaw_deg'][s]:.1f} deg, {why}", abs(rep["yaw_deg"][s]), R.yaw_tol_deg)
        for k, v, lim in self._state_limits():
            rep[k] = round(v, 5)
            if v > lim:
                refuse(k, {"coupled": "coupled joint limit", "tilt": "torso tilt, deg", "shift": "waist shift, m",
                           "com": "centre of mass ahead of the wheel-base centre, m"}[k], v, lim)
        if not ik.on_robot_branch(q):
            refuse("joint", "shoulder j2 >= 0")
        for k, (d, req, pair) in self._margins(ctx, 1.0).items():
            rep[f"{k}_m"], rep[f"{k}_pair"] = round(float(d), 4), pair
            if d < req:
                refuse(k, pair, d, req)
        rep["refusal"] = refusal
        return rep

    def _binding(self, q: dict, side: str, ctx: Ctx) -> str:
        """What stops the solver at posture q: joints at their limit and rules at their cap."""
        R = self.rules
        names = TORSO + ARMS[side]
        lo, hi = ik.bounds(self.model, names)
        out = [f"joint {n.split('_', 1)[1]} at its limit" for n, a, b in zip(names, lo, hi)
               if q[n] - a < 2e-3 or b - q[n] < 2e-3]
        tilt, shift = self.chk.torso_state()
        if np.degrees(tilt) > R.tilt_deg - 0.5:
            out.append(f"torso tilt {np.degrees(tilt):.1f} deg")
        if shift > R.shift - 0.005:
            out.append(f"waist shift {shift * 1e3:.0f} mm")
        if self.chk.coupled_violation() > -2e-3:
            out.append("coupled joint limit")
        if R.com_forward is not None and self.com()["forward"] > R.com_forward - 0.005:
            out.append(f"com {self.com()['forward']:.3f} m")
        for k, (d, req, pair) in self._margins(ctx, 0.3).items():
            if d < req + 0.012:
                out.append(f"{k} {d * 1e3:.0f} mm ({pair})")
        return "; ".join(out) or "reach"

    def move(self, qa: dict, qb: dict, ctx: Ctx = Ctx(), stage: str = "", n: int = 13, line: bool = True) -> dict:
        """Straight joint-space move qa -> qb, with all joints in step and with every joint at the same speed
        (independent arrival), as the planner checks arm moves: worst numbers on the way and the first broken
        limit. With ctx.band the pitch of each listed side must stay inside its band; with line=True each lip
        stays within Rules.line_tol of the straight line between its end points."""
        return self.sweep(qa, qb, profiles(qa, qb, n), ctx, stage, line)

    def sweep(self, qa: dict, qb: dict, postures, ctx: Ctx = Ctx(), stage: str = "", line: bool = False) -> dict:
        """As move(), over any sequence of (label, posture) between qa and qb (the planner's timing profiles)."""
        R = self.rules
        keys = [k for k in qa if k in qb]
        worst: dict = {}
        refusal = None
        lips = {}
        for q in (qa, qb):
            self.set(q)
            for s in "rl":
                lips.setdefault(s, []).append(self.bowl(s)[0])
        pitch_rng = {s: [np.inf, -np.inf] for s in "rl"}
        off_line = 0.0
        arm_keys = [k for k in keys if k not in ik.BASE]
        step = max(abs(qb[k] - qa[k]) for k in arm_keys)
        if step > R.max_joint_step and line:
            jn = max(arm_keys, key=lambda k: abs(qb[k] - qa[k]))
            refusal = Refusal(stage, "ik", f"joint step {step:.2f} rad on {jn.split('_', 1)[1]} (branch jump)", step,
                              R.max_joint_step)
        for label, q in postures:
            self.set(q)
            for k, v, lim in self._state_limits():
                if v > worst.get(k, -np.inf):
                    worst[k] = v
                if v > lim and refusal is None:
                    refusal = Refusal(stage, k, f"[{label}]", v, lim)
            for k, (d, req, pair) in self._margins(ctx, 0.3).items():
                if d - req < worst.get(f"{k}_margin", np.inf):
                    worst[f"{k}_margin"], worst[f"{k}_m"], worst[f"{k}_required"] = float(d - req), float(d), float(req)
                    worst[f"{k}_pair"] = f"{pair} [{label}]"
                if d < req and refusal is None:
                    refusal = Refusal(stage, k, f"{pair} [{label}]", d, req)
            for s in "rl":
                lip = self.bowl(s)[0]
                p = self.pitch_deg(s)
                pitch_rng[s] = [min(pitch_rng[s][0], p), max(pitch_rng[s][1], p)]
                if line and label == "sync":
                    a, b = lips[s]
                    ab = b - a
                    u = np.clip((lip - a) @ ab / max(ab @ ab, 1e-12), 0, 1)
                    off_line = max(off_line, float(np.linalg.norm(lip - (a + u * ab))))
                band = (ctx.band or {}).get(s)
                if band and not (band[0] <= p <= band[1]) and refusal is None:
                    refusal = Refusal(stage, "pitch", f"{'right' if s == 'r' else 'left'} scoop at {p:.1f} deg, outside "
                                      f"{band[0]:.1f} to {band[1]:.1f} [{label}]", p, band[0] if p < band[0] else band[1])
        if line and off_line > R.line_tol and refusal is None:
            refusal = Refusal(stage, "path", "lip leaves the straight line between the waypoints", off_line, R.line_tol)
        return dict({k: (round(v, 4) if isinstance(v, float) else v) for k, v in worst.items()},
                    pitch_range_deg={s: [round(v, 2) for v in pitch_rng[s]] for s in "rl"},
                    lip_off_line_m=round(off_line, 4), refusal=refusal)


# ---- the stroke ----------------------------------------------------------------------------------------------------
def _rot(p_deg: float) -> np.ndarray:
    """(along the floor, along its normal) -> (u, z) in the stroke plane, at floor pitch p."""
    c, s = np.cos(np.radians(p_deg)), np.sin(np.radians(p_deg))
    return np.array([[c, -s], [s, c]])


def _turned(lip: np.ndarray, pivot_local, p_from: float, p_to: float) -> np.ndarray:
    """Lip position (u, z) after turning from pitch p_from to p_to about the rear end of the flat floor."""
    pv = np.asarray(pivot_local, float)
    return lip + _rot(p_from) @ pv - _rot(p_to) @ pv


def _steps(a: np.ndarray, b: np.ndarray, pa: float, pb: float, max_len: float, max_deg: float) -> list[tuple]:
    """Points after a, up to and including b, no further apart than max_len and max_deg."""
    n = max(1, int(np.ceil(np.linalg.norm(b - a) / max_len - 1e-9)), int(np.ceil(abs(pb - pa) / max_deg - 1e-9)))
    return [(a + (b - a) * k / n, pa + (pb - pa) * k / n) for k in range(1, n + 1)]


def stroke(p: DigParams, rig: Rig, side: str) -> dict:
    """The lip key points (u, z) of one arm, before the lift. z is in the world."""
    wc = rig.wc
    zs = wc["bin_floor_z"] + p.surface_h
    th = np.radians(-p.entry_pitch_deg)
    entry = np.array([p.entry_x, zs])
    plunge = entry + np.array([p.depth / np.tan(th), -p.depth])
    push = plunge + [p.push, 0.0]
    hover = entry + np.array([-0.04 / np.tan(th), 0.04])
    above = np.array([hover[0], max(wc["bin_rim_z"] + 0.12, hover[1])])
    turn = _turned(push, rig.tools[side]["pivot"], p.entry_pitch_deg, p.exit_pitch_deg)
    return dict(surface_z=zs, above=above, hover=hover, plunge=plunge, push=push, turn=turn)


def check_params(p: DigParams, rig: Rig) -> Refusal | None:
    wc, R = rig.wc, rig.rules
    inner = wc["bin_rim_z"] - wc["bin_floor_z"]
    length, width = wc["bin_x"][1] - wc["bin_x"][0], wc["bin_y"][1] - wc["bin_y"][0]
    bad = lambda detail, v=None, req=None: Refusal("parameters", "parameters", detail, v, req)   # noqa: E731
    if p.arms not in ("both", "right", "left"):
        return bad(f"arms must be both, right or left, not {p.arms!r}")
    if p.idle not in ("above", "tucked"):
        return bad(f"idle must be above or tucked, not {p.idle!r}")
    if not -45.0 <= p.entry_pitch_deg <= -10.0:
        return bad("entry pitch must be -45 to -10 deg (nose down)", p.entry_pitch_deg, -10.0)
    if not -30.0 <= p.exit_pitch_deg <= 10.0:       # above 0: the scoop curls up past level while still in the product
        return bad("exit pitch must be -30 to 10 deg", p.exit_pitch_deg, 10.0)
    if p.exit_pitch_deg < p.entry_pitch_deg:
        return bad("exit pitch below the entry pitch: the scoop would turn nose down with its load",
                   p.exit_pitch_deg, p.entry_pitch_deg)
    if not 0.0 < p.depth <= 0.20:
        return bad("depth must be above 0 and at most 0.20 m", p.depth, 0.20)
    if not 0.0 <= p.push <= 0.40:
        return bad("push must be 0 to 0.40 m", p.push, 0.40)
    if not 0.0 < p.surface_h <= inner + 1e-9:
        return bad("product surface must be above the bin floor and not above the rim", p.surface_h, inner)
    if p.surface_h - p.depth < R.floor + 0.012:
        return bad("the lip would end too close to the bin floor", p.surface_h - p.depth, R.floor + 0.012)
    sides = {"both": "rl", "right": "r", "left": "l"}[p.arms]
    half = (LAT if p.arms == "both" else 0.0) + 0.09          # outer edge of the outer scoop from the stroke's centre line
    if abs(p.entry_y) + half > width / 2 - R.env:
        return bad("the stroke is too close to a side wall of the bin", width / 2 - abs(p.entry_y) - half, R.env)
    for s in sides:
        k = stroke(p, rig, s)
        if k["hover"][0] < R.wall_margin:
            return bad("the entry starts too close to the near wall", float(k["hover"][0]), R.wall_margin)
        if max(k["push"][0], k["turn"][0]) > length - R.wall_margin:
            return bad("the push ends too close to the far wall", length - float(max(k["push"][0], k["turn"][0])),
                       R.wall_margin)
    return None


def _world(rig: Rig, base: dict, side: str, uz: np.ndarray, y_centre: float, arms: str) -> tuple:
    lat = 0.0 if arms != "both" else (LAT if side == "l" else -LAT)
    return (rig.wc["bin_x"][0] + float(uz[0]), y_centre + lat, float(uz[1]))


def seed_names(rig: Rig) -> list:
    """Starting postures for the end of the push, in the order tried: the stored ones that suit the bin height,
    then rig.extra_seeds (full posture dicts a caller adds, e.g. other torso heights)."""
    tag = "48" if rig.bin_height_in > 40 else "30"
    return [f"dig{tag}_p-20", f"dig{tag}_p-30", f"dig{tag}_p-10", f"dig{tag}_ramp", f"lift{tag}"] + list(rig.extra_seeds)


def dig(rig: Rig, p: DigParams, moves_n: int = 13, push_only: bool = False, thorough: bool = False) -> DigResult:
    """The checked chain for one dig, or the refusal. See the module text. With push_only the answer is about
    the posture at the end of the push alone (a quick screen: ok means that posture exists, not the chain).
    Normally the chain is built from the first seed that gives a push posture; with thorough=True it is built
    from every seed in turn, at every standoff, until one chain passes (slower; for saying "out of reach")."""
    bad = check_params(p, rig)
    if bad:
        return DigResult(False, p, refusal=bad)
    tried, best = [], None
    for standoff in ((p.standoff,) if p.standoff is not None else STANDOFFS):
        for seeds in ([(s,) for s in seed_names(rig)] if thorough else [tuple(seed_names(rig))]):
            res = _dig_at(rig, p, float(standoff), moves_n, push_only, seeds)
            tried.append(dict(standoff=standoff, ok=res.ok, reached=len(res.waypoints),
                              refusal=None if res.ok else str(res.refusal),
                              **({"seed": seeds[0] if isinstance(seeds[0], str) else "extra"} if thorough else {})))
            if res.ok:
                res.tried = tried
                return res
            if best is None or len(res.waypoints) > len(best.waypoints):
                best = res
    best.tried = tried
    return best


def _dig_at(rig: Rig, p: DigParams, standoff: float, moves_n: int, push_only: bool = False,
            seeds: tuple | None = None) -> DigResult:
    wc, R = rig.wc, rig.rules
    rim = wc["bin_rim_z"]
    y_bin = 0.5 * (wc["bin_y"][0] + wc["bin_y"][1]) + p.entry_y
    active = {"both": ("r", "l"), "right": ("r",), "left": ("l",)}[p.arms]
    idle = tuple(s for s in "rl" if s not in active)
    # one arm: the chassis stands so that this arm's lip is on the stroke's line
    base_y = y_bin if p.arms == "both" else y_bin + (LAT if p.arms == "right" else -LAT)
    base = dict(base_x=wc["bin_x_out"] - standoff, base_y=base_y, base_yaw=0.0)
    mirror = p.arms == "both" and rig.same_tools
    keys = {s: stroke(p, rig, s) for s in active}
    zs = keys[active[0]]["surface_z"]
    carry = {s: rig.tools[s]["carry_pitch_deg"] for s in "rl"}
    lead = active[0]

    def targets(pts: dict, pitch: dict) -> dict:
        tg = {s: ArmTarget(_world(rig, base, s, pts[s], y_bin, p.arms), pitch[s]) for s in active}
        for s in (idle if p.idle == "above" else ()):      # the idle arm waits above the bin at its carry pitch
            lat = LAT if s == "l" else -LAT
            tg[s] = ArmTarget((wc["bin_x"][0] + 0.35, base_y + lat, rim + 0.20), carry[s], hold=True)
        return tg

    def solve(tg: dict, seed: dict, ctx: Ctx) -> dict:
        if idle and p.idle == "tucked":      # no target: it starts folded and moves only as the solver and rules take it
            return rig.solve(base, tg, seed, active + idle, ctx)
        return rig.solve_arms(base, tg, seed, ctx, lead, mirror)

    wps: list[dict] = []

    def waypoint(name: str, q: dict, tg: dict, ctx: Ctx, rep: dict, loaded: bool) -> dict:
        return dict(name=name, q=q, targets=tg, ctx=ctx, loaded=loaded,
                    report={k: v for k, v in rep.items() if k != "refusal"})

    def fail(ref: Refusal) -> DigResult:
        return DigResult(False, p, station=base, waypoints=list(wps), refusal=replace(
            ref, detail=f"{ref.detail} [chassis {standoff * 1e3:.0f} mm from the bin]"))

    def band(pa: dict, pb: dict, sides) -> dict:
        return {s: (min(pa[s], pb[s]) - R.load_band_deg, max(pa[s], pb[s]) + R.load_band_deg) for s in sides}

    dig_ctx = Ctx(dig=True, surface_z=zs, idle=idle)
    ep = {s: p.entry_pitch_deg for s in active}
    xp = {s: p.exit_pitch_deg for s in active}

    # 1. the hardest posture first: the end of the push, from every seed that suits the bin
    tag = "48" if rig.bin_height_in > 40 else "30"
    tg_push = targets({s: keys[s]["push"] for s in active}, ep)
    q_push = rep_push = None
    for sd in (seeds or seed_names(rig)):
        seed = seed_q(sd) if isinstance(sd, str) else {**seed_q(f"lift{tag}"), **sd}
        for s in idle:
            seed.update({n: (seed_q(f"lift{tag}") if p.idle == "above" else ik.RESET_POSE)[n] for n in ARMS[s]})
        q = solve(tg_push, seed, dig_ctx)
        rep = rig.report(q, tg_push, dig_ctx, "PUSH")
        if q_push is None or (rep["refusal"] is None and rep_push["refusal"] is not None):
            q_push, rep_push = q, rep
        if rep["refusal"] is None:
            break
    if rep_push["refusal"] is not None:
        return fail(rep_push["refusal"])
    if push_only:
        return DigResult(True, p, station=base, waypoints=[waypoint("PUSH", q_push, tg_push, dig_ctx, rep_push, True)],
                         summary=dict(standoff=standoff, push_only=True))

    def chain(q_from: dict, legs: list[tuple], reverse: bool = False) -> tuple[list[dict], Refusal | None]:
        """Walk the legs from q_from, each waypoint warm-started from the last. legs: (name, {side: [(uz, pitch),
        ...]}, ctx of the waypoints, loaded). With reverse the chain is walked backward in time."""
        out, q_prev = [], q_from
        for name, pts, ctx, loaded, *rest in legs:
            mid = rest[0] if rest else None        # walking backward, the points before a leg's end lead to this one
            n = len(pts[active[0]])
            for i in range(n):
                tg = targets({s: pts[s][i][0] for s in active}, {s: pts[s][i][1] for s in active})
                q = solve(tg, q_prev, ctx)
                rep = rig.report(q, tg, ctx, name)
                if rep["refusal"] is not None:
                    return out, rep["refusal"]
                out.append(waypoint(name if i == n - 1 else f"{mid or name}~", q, tg, ctx, rep, loaded))
                q_prev = q
        return out, None

    # 2. backward in time from the push: plunge, hover, above
    def seg(a, b, pa, pb, s, max_len=0.10):
        return _steps(np.asarray(keys[s][a]), np.asarray(keys[s][b]), pa[s], pb[s], max_len, 8.0)

    back_legs = [("PLUNGE", {s: seg("push", "plunge", ep, ep, s) for s in active}, dig_ctx, False, "PUSH"),
                 ("HOVER", {s: seg("plunge", "hover", ep, ep, s) for s in active}, dig_ctx, False, "PLUNGE"),
                 ("ABOVE", {s: seg("hover", "above", ep, ep, s) for s in active}, dig_ctx, False, "HOVER")]
    before, ref = chain(q_push, back_legs, reverse=True)
    wps = list(reversed(before)) + [waypoint("PUSH", q_push, tg_push, dig_ctx, rep_push, True)]
    if ref is not None:
        return fail(ref)

    # 3. forward: turn to the exit pitch, lift at it, turn up to the carry pitch as low as possible
    turn_leg = [("TURN", {s: _steps(keys[s]["push"], keys[s]["turn"], p.entry_pitch_deg, p.exit_pitch_deg, 0.10, 8.0)
                          for s in active}, dig_ctx, True)]
    if abs(p.exit_pitch_deg - p.entry_pitch_deg) > 1e-9:
        more, ref = chain(q_push, turn_leg)
        wps += more
        if ref is not None:
            return fail(ref)
    cp = {s: carry[s] for s in active}
    z_now = {s: float(keys[s]["turn"][1]) for s in active}
    u_now = {s: float(keys[s]["turn"][0]) for s in active}
    z0 = min(z_now.values())
    turned_up, last_ref = None, None
    level = max(z0, rim - 0.20)
    while level <= rim + 0.20 + 1e-9:
        rise = level - z0
        if rise > 1e-9:
            legs = [("LIFT", {s: _steps(np.array([u_now[s], z_now[s]]), np.array([u_now[s], z_now[s] + rise]),
                                        xp[s], xp[s], 0.10, 8.0) for s in active}, dig_ctx, True)]
            more, ref = chain(wps[-1]["q"], legs)
            if ref is not None:
                wps += more
                return fail(ref)
            wps += more
            for s in active:
                z_now[s] += rise
            z0 = level
        if abs(p.exit_pitch_deg - max(cp.values())) < 1e-9 and level >= rim:
            turned_up = []
            break
        ctx_up = Ctx(dig=True, surface_z=zs, idle=idle)
        legs = [("TURN_UP", {s: _steps(np.array([u_now[s], z_now[s]]),
                                       _turned(np.array([u_now[s], z_now[s]]), rig.tools[s]["pivot"], xp[s], cp[s]),
                                       xp[s], cp[s], 0.10, 8.0) for s in active}, ctx_up, True)]
        more, ref = chain(wps[-1]["q"], legs)
        if ref is None:
            ok = True
            for a, b in zip([wps[-1]] + more[:-1], more):
                pa, pb = ({s: w["targets"][s].pitch_deg for s in active} for w in (a, b))
                mv = rig.move(a["q"], b["q"], replace(ctx_up, band=band(pa, pb, active)), "TURN_UP", moves_n)
                if mv["refusal"] is not None:
                    ok, ref = False, mv["refusal"]
                    break
            if ok:
                turned_up = more
                break
        last_ref = ref
        level += 0.05
    if turned_up is None:
        return fail(replace(last_ref, detail=f"{last_ref.detail}; no turn to the carry pitch up to "
                                             f"{(level - 0.05 - rim) * 1e3:+.0f} mm from the rim"))
    turn_up_z = z0
    wps += turned_up
    lip_now = {s: (_turned(np.array([u_now[s], z_now[s]]), rig.tools[s]["pivot"], xp[s], cp[s]) if turned_up
                   else np.array([u_now[s], z_now[s]])) for s in active}
    top = rim + p.clear_above_rim
    if min(v[1] for v in lip_now.values()) < top - 1e-6:
        legs = [("CLEAR", {s: _steps(lip_now[s], np.array([lip_now[s][0], top]), cp[s], cp[s], 0.10, 8.0)
                           for s in active}, Ctx(dig=True, surface_z=zs, idle=idle), True)]
        more, ref = chain(wps[-1]["q"], legs)
        wps += more
        if ref is not None:
            return fail(ref)
    wps[-1]["name"] = "CLEAR"

    # 4. every move between neighbours; a move that breaks a rule gets a waypoint in its middle (REFINE_DEPTH times at most)
    def move_ctx(a: dict, b: dict) -> Ctx:
        pa, pb = ({s: w["targets"][s].pitch_deg for s in active} for w in (a, b))
        loaded = a["loaded"] and b["loaded"]
        return replace(b["ctx"], band=band(pa, pb, active) if loaded else None, loaded=active if loaded else ())

    def refine(a: dict, b: dict, depth: int) -> tuple[list[dict], Refusal | None]:
        """Waypoints after a up to b, each with its checked move."""
        stage = f"{a['name'].rstrip('~')} -> {b['name'].rstrip('~')}"
        mv = rig.move(a["q"], b["q"], move_ctx(a, b), stage, moves_n)
        if mv["refusal"] is None:
            return [{**b, "move": {k: v for k, v in mv.items() if k != "refusal"}}], None
        if depth >= REFINE_DEPTH:
            return [], mv["refusal"]
        tg = {s: ArmTarget(tuple(0.5 * (np.array(a["targets"][s].lip) + np.array(b["targets"][s].lip))),
                           0.5 * (a["targets"][s].pitch_deg + b["targets"][s].pitch_deg), b["targets"][s].hold)
              for s in b["targets"]}
        q = solve(tg, {n: 0.5 * (a["q"][n] + b["q"][n]) for n in b["q"]}, b["ctx"])
        rep = rig.report(q, tg, b["ctx"], stage)
        if rep["refusal"] is not None:
            return [], mv["refusal"]
        m = waypoint(f"{b['name'].rstrip('~')}~", q, tg, b["ctx"], rep, a["loaded"] and b["loaded"])
        first, ref = refine(a, m, depth + 1)
        if ref is not None:
            return first, ref
        second, ref = refine(m, b, depth + 1)
        return first + second, ref

    done = [wps[0]]
    for b in wps[1:]:
        more, ref = refine(done[-1], b, 0)
        done += more
        if ref is not None:
            wps = done
            return fail(ref)
    wps = done
    wps[-1]["name"] = "CLEAR"
    # names: the last waypoint of each stage keeps the stage's name, those leading to it are <stage>~1, ~2, ...
    start = 0
    for i, w in enumerate(wps):
        stage = w["name"].rstrip("~").split("~")[0]
        if i == len(wps) - 1 or wps[i + 1]["name"].rstrip("~").split("~")[0] != stage:
            for k, x in enumerate(wps[start:i]):
                x["name"] = f"{stage}~{k + 1}"
            w["name"] = stage
            start = i + 1
    moves = [w["move"] for w in wps[1:]]
    lows = {k: min(m[k] for m in moves if k in m) for k in ("env_m", "self_m", "scoops_m", "food_m", "wrist_m")
            + (("adapter_m",) if R.adapter is not None else ())}
    lip_end = {s: keys[s]["push"] for s in active}
    summary = dict(standoff=standoff, waypoints=len(wps), turn_up_lip_below_rim=round(rim - turn_up_z, 3),
                   deepest_lip_below_rim=round(rim - min(float(v[1]) for v in lip_end.values()), 3),
                   deepest_lip_above_floor=round(min(float(v[1]) for v in lip_end.values()) - wc["bin_floor_z"], 3),
                   **{f"min_{k}": round(v, 4) for k, v in lows.items()})
    return DigResult(True, p, station=base, waypoints=wps, summary=summary)


def prune(rig: Rig, wps: list[dict], active: tuple[str, ...], n: int = 25) -> list[dict]:
    """Drop waypoints the robot does not need: b goes when the direct move a -> c keeps every rule, the pitch
    band of the three and the lip within Rules.line_tol of the two straight pieces it replaces."""
    R = rig.rules
    out = [wps[0]]
    i = 0
    while i < len(wps) - 1:
        j = len(wps) - 1
        while j > i + 1:
            a, c = wps[i], wps[j]
            mids = wps[i + 1:j]
            pitches = {s: [w["targets"][s].pitch_deg for w in wps[i:j + 1]] for s in active}
            same_line = all(_on_line(a, w, c, s, 0.5 * R.line_tol) for w in mids for s in active)
            same_line &= all("~" in w["name"] for w in mids)        # named key points always stay
            loaded = all(w["loaded"] for w in wps[i:j + 1])
            ctxs = [w["ctx"] for w in wps[i + 1:j + 1]]
            ctx = replace(ctxs[0], band={s: (min(pitches[s]) - R.load_band_deg, max(pitches[s]) + R.load_band_deg)
                                         for s in active} if loaded else None)
            if same_line and all(cx == ctxs[0] for cx in ctxs) and rig.move(a["q"], c["q"], ctx, "", n)["refusal"] is None:
                break
            j -= 1
        out.append(wps[j])
        i = j
    return out


PATH_TOL = (0.004, 0.8)    # m, deg: how far a joined dig move may take the bowl from the path of the pieces it replaces


def bowl_poses(rig: Rig, qa: dict, qb: dict, step: float = 0.001) -> np.ndarray:
    """The bowls along the in-step move qa -> qb, a posture every `step` rad of the joint that travels most: rows
    of (lip x, y, z in m, floor pitch in deg) for the right scoop, then the same four for the left."""
    keys = [k for k in qb if k in qa]
    far = max(abs(qb[k] - qa[k]) for k in keys)
    rows = []
    for t in np.linspace(0.0, 1.0, int(np.clip(np.ceil(far / step) + 1, 3, 801))):
        rig.set({k: qa[k] + t * (qb[k] - qa[k]) for k in keys})
        rows.append([v for s in "rl" for v in (*rig.bowl(s)[0], rig.pitch_deg(s))])
    return np.array(rows)


def path_deviation(new: np.ndarray, old: np.ndarray, tol: tuple[float, float] = PATH_TOL) -> dict:
    """How far the bowl path `new` is from the path `old` (rows as bowl_poses gives them), both ways: every pose
    of one is matched with the pose of the other that is nearest in lip position and pitch together (each
    counted against its tolerance), per scoop. lip_m and pitch_deg are the largest of the matched pairs; `within`
    says that every pose of either path has one of the other inside both tolerances."""
    lip = pitch = share = 0.0
    for c in (0, 4):
        dp = np.linalg.norm(new[:, None, c:c + 3] - old[None, :, c:c + 3], axis=2)
        da = np.abs(new[:, None, c + 3] - old[None, :, c + 3])
        d = np.maximum(dp / tol[0], da / tol[1])
        for axis in (0, 1):
            j = np.argmin(d, axis=axis)
            pick = (j, np.arange(d.shape[1])) if axis == 0 else (np.arange(d.shape[0]), j)
            lip, pitch, share = max(lip, float(dp[pick].max())), max(pitch, float(da[pick].max())), max(share, float(d[pick].max()))
    return dict(lip_m=lip, pitch_deg=pitch, within=bool(share <= 1.0))


def prune_pieces(rig: Rig, qs: list[dict], fixed: list[bool], joined_ok, tol: tuple[float, float] = PATH_TOL) -> tuple[list[int], dict]:
    """Drop waypoints of the chain qs one piece at a time: from each kept waypoint the move goes straight to the
    farthest later one for which (1) no waypoint between them is `fixed`, (2) the bowls of the joined move stay
    within `tol` of the path through the waypoints it leaves out (path_deviation) and (3) joined_ok(i, k) holds
    (the caller's move check). Where no joined move passes, the chain keeps its next waypoint: one piece that
    cannot be joined costs nothing elsewhere.

    Returns the indices kept and the largest deviation of the joined moves (lip_m, pitch_deg)."""
    pieces = [bowl_poses(rig, a, b) for a, b in zip(qs[:-1], qs[1:])]
    kept, worst, i = [0], dict(lip_m=0.0, pitch_deg=0.0), 0
    while i < len(qs) - 1:
        k = i + 1
        while k < len(qs) - 1 and not fixed[k]:
            k += 1                                   # the farthest waypoint a move from i may go to
        while k > i + 1:
            dev = path_deviation(bowl_poses(rig, qs[i], qs[k]), np.vstack(pieces[i:k]), tol)
            if dev["within"] and joined_ok(i, k):
                worst = {n: max(worst[n], dev[n]) for n in worst}
                break
            k -= 1
        kept.append(k)
        i = k
    return kept, worst


def _on_line(a: dict, b: dict, c: dict, side: str, tol: float) -> bool:
    pa, pb, pc = (np.array(w["targets"][side].lip) for w in (a, b, c))
    ac = pc - pa
    u = np.clip((pb - pa) @ ac / max(ac @ ac, 1e-12), 0, 1)
    return float(np.linalg.norm(pb - (pa + u * ac))) <= tol


def bowl_path_rows(rig: Rig, wps: list[dict]) -> list[dict]:
    """Lip position (bin frame: u from the near wall's inside face, y from the bin centre line, z above the bin
    floor) and floor pitch of both scoops at each waypoint."""
    wc = rig.wc
    yc = 0.5 * (wc["bin_y"][0] + wc["bin_y"][1])
    rows = []
    for w in wps:
        rig.set(w["q"])
        row = dict(name=w["name"], loaded=bool(w.get("loaded")))
        for s in "rl":
            lip = rig.bowl(s)[0]
            row.update({f"u_{s}": round(float(lip[0] - wc["bin_x"][0]), 4), f"y_{s}": round(float(lip[1] - yc), 4),
                        f"z_{s}": round(float(lip[2] - wc["bin_floor_z"]), 4), f"pitch_{s}": round(rig.pitch_deg(s), 2)})
        rows.append(row)
    return rows
