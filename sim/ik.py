"""Constrained IK for the G2 right arm + waist, using the MuJoCo model itself.

Constraints (soft, via least squares residuals; checked hard afterwards):
- TCP position and approach-axis direction
- AgiBot coupled-joint limits (A q <= b - margin) from genie_sim_moveit_plugins
- torso upright and waist shift (keeps the centre of mass near the chassis)
- clearance to the workcell and to the robot's own body

Clearances: every checked pair of geoms has its own required distance (Checker.required), and
Checker.clearance() returns the true distance and the requirement of the pair with the least margin.
A caller that digs passes a Relax (see dig_relax) to lower or drop the requirement of named
scoop-to-workcell pairs for that call only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parent

BODY = [f"idx0{i}_body_joint{i}" for i in range(1, 6)]
ARM_R = [f"idx6{i}_arm_r_joint{i}" for i in range(1, 8)]
ARM_L = [f"idx2{i}_arm_l_joint{i}" for i in range(1, 8)]
HEAD = ["idx11_head_joint1", "idx12_head_joint2", "idx13_head_joint3"]
GRIP_R = "idx71_gripper_r_inner_joint1"
GRIP_L = "idx31_gripper_l_inner_joint1"
GRIP_OPEN, GRIP_CLOSED = -0.785, 0.0
IK_JOINTS = BODY + ARM_R
BIMANUAL_JOINTS = BODY + ARM_L + ARM_R
BASE = ["base_x", "base_y", "base_yaw"]

TCP_SITE = "tcp_r"
COUPLED_MARGIN = 0.02      # rad, same idea as the MoveIt plugins' margin
ENV_CLEARANCE = 0.05       # m, required distance robot <-> workcell
SELF_CLEARANCE = 0.02      # m, required distance between non-neighbouring robot parts
# m, required distance between the forearm camera (with its bracket) and its own arm's links 6 and 7.
# The bracket is a printed part that stands 11 to 37 mm off the wrist over the wrist's range, never in
# contact; the forearm camera study required 10 mm for bracket clearances. At SELF_CLEARANCE this pair
# alone would forbid about 40 % of arm postures. Every other self pair keeps SELF_CLEARANCE.
CAMERA_WRIST_CLEARANCE = 0.01
HAND_CLEARANCE = 0.005     # m, the two cupped Omnipickers sit ~1 cm apart but must never touch
SCOOP_CLEARANCE = 0.02     # m, required distance between the two flange-mounted scoops
MAX_WAIST_SHIFT = 0.13     # m, horizontal shift of body_link5 from its upright position
MAX_TORSO_TILT = np.deg2rad(10.0)
LIMIT_MARGIN = 0.03        # rad, stay off the hard joint limits (GDK soft limits sit there)


# Shoulder branch. The shoulder axes j1..j3 intersect, so (j1 - pi, -j2, j3 + pi) puts the hand in the
# same pose; the IK must pick the branch the real robot uses. On the robot's reset pose (read with
# GDK, 2026-11-23) both arms have j2 = -1.571: L = (1.571, -1.571, -1.571, -1.571, 0, 0, 0),
# R = (-1.571, -1.571, 1.571, -1.571, 0, 0, 0). Keeping j2 < 0 keeps the plan on that branch; on the
# other one the right arm sat ~3 rad away from the robot's pose in every joint j1..j3.
RESET_POSE = {
    **dict(zip(ARM_L, (1.571, -1.571, -1.571, -1.571, 0.0, 0.0, 0.0))),
    **dict(zip(ARM_R, (-1.571, -1.571, 1.571, -1.571, 0.0, 0.0, 0.0))),
}
SHOULDER_J2 = (ARM_L[1], ARM_R[1])
SHOULDER_J2_MAX = -0.05    # rad, also keeps the IK off the j2 = 0 shoulder singularity

# Wrist roll with the camera mount stacked on the flange (G2_CAMERA=flange): |j7| at most 72 deg on both
# arms. The mast turns with j7 and carries the camera head and its right-angle plug past the forearm:
# beyond this angle the plug comes within 10 mm of the upper arm (link 3) when the elbow is folded, and
# near the joint's own 88 deg limit the head and the plug meet links 3 and 4 (camera mount Rev C.1,
# independent check). 72 deg holds for an elbow (j4) down to FLANGE_CAMERA_J4_VALID = -114 deg, which is as
# far as the scoop plans fold it; at -120 deg the figure is 70. It is a bound, not a clearance pair: the
# clearance pairs below still judge every posture, this only keeps the solvers out of the range where
# they must fail. Inside the bound the pairs can still refuse: check_tool_model.py finds the plug room
# on link 2 at 72 deg, and 9 mm off at 60 deg, with j4 at -114 deg and j5 near 90 deg. It is the whole
# bound (no LIMIT_MARGIN is taken off it: the 10 mm is its margin).
WRIST_J7 = (ARM_L[6], ARM_R[6])
FLANGE_CAMERA_J7_MAX = np.deg2rad(72.0)
FLANGE_CAMERA_J4_VALID = np.deg2rad(-114.0)
ELBOW_J4 = (ARM_L[3], ARM_R[3])
# An explicit option of a planner, off by default (set_wide_wrist): the bound depends on the elbow. |j7| up to
# FLANGE_CAMERA_J7_WIDE while that arm's elbow is no deeper than FLANGE_CAMERA_J4_WIDE, FLANGE_CAMERA_J7_MAX
# otherwise. Basis: the sweep of this model keeps 10 mm on every own-arm pair up to 82 deg with j4 at -90 deg and
# 78 at -105 (independent check of the model, note 1); the CAD check gives 84 down to -100. It is a rule for
# every sample of a move (wrist_excess), not only for the solver's bounds, because it couples two joints.
FLANGE_CAMERA_J7_WIDE = np.deg2rad(80.0)
FLANGE_CAMERA_J4_WIDE = np.deg2rad(-100.0)
WIDE_WRIST = False


def set_wide_wrist(on: bool) -> None:
    """Switch the elbow-dependent wrist bound on or off for everything that asks this module."""
    global WIDE_WRIST
    WIDE_WRIST = bool(on)


def wrist_limit(j4: float | None, soft: bool = False) -> float:
    """Largest |j7| (rad) of an arm whose elbow is at j4 (None: not known, the narrow bound). soft: for a solver,
    the step at FLANGE_CAMERA_J4_WIDE replaced by a ramp over the 5 deg above it, on the safe side."""
    if not WIDE_WRIST or j4 is None:
        return float(FLANGE_CAMERA_J7_MAX)
    if soft:
        f = float(np.clip((j4 - FLANGE_CAMERA_J4_WIDE) / np.deg2rad(5.0), 0.0, 1.0))
        return float(FLANGE_CAMERA_J7_MAX + f * (FLANGE_CAMERA_J7_WIDE - FLANGE_CAMERA_J7_MAX))
    return float(FLANGE_CAMERA_J7_WIDE if j4 >= FLANGE_CAMERA_J4_WIDE else FLANGE_CAMERA_J7_MAX)
MOUNT_BODY = "fmnt_"       # g2_model names the mount's mass body fmnt_<side>: present only with G2_CAMERA=flange


def has_flange_camera(model: mujoco.MjModel) -> bool:
    """Whether the model carries the camera mount stacked on the arm flanges (G2_CAMERA=flange)."""
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{MOUNT_BODY}r") >= 0


def bounds(model: mujoco.MjModel, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Joint bounds for the solvers and planners: the model's ranges less LIMIT_MARGIN, the shoulder
    branch (SHOULDER_J2_MAX), and with the flange camera mount the wrist roll (FLANGE_CAMERA_J7_MAX)."""
    lo = np.array([model.jnt_range[model.joint(n).id][0] for n in names]) + LIMIT_MARGIN
    hi = np.array([model.jnt_range[model.joint(n).id][1] for n in names]) - LIMIT_MARGIN
    hi = np.array([min(h, SHOULDER_J2_MAX) if n in SHOULDER_J2 else h for n, h in zip(names, hi)])
    if has_flange_camera(model):
        wrist = np.array([n in WRIST_J7 for n in names])
        most = FLANGE_CAMERA_J7_WIDE if WIDE_WRIST else FLANGE_CAMERA_J7_MAX      # wide: wrist_excess() has the rest
        lo = np.where(wrist, np.maximum(lo, -most), lo)
        hi = np.where(wrist, np.minimum(hi, most), hi)
        # ... and the elbow stays where that wrist bound was measured (the joint itself folds to -141 deg, where
        # the plug room meets the upper arm well inside the wrist bound)
        elbow = np.array([n in ELBOW_J4 for n in names])
        lo = np.where(elbow, np.maximum(lo, FLANGE_CAMERA_J4_VALID), lo)
    return lo, hi


def wrist_excess(model: mujoco.MjModel, q: dict[str, float], soft: bool = False) -> float:
    """How far (rad) the wrist roll of posture q is beyond its bound, the worse arm; 0 when it is inside, and
    always 0 for a model without the flange camera mount. The bound is FLANGE_CAMERA_J7_MAX, or with the wide
    option (set_wide_wrist) what that arm's elbow allows (wrist_limit). With `soft` the solver's ramp. For
    checking a posture, every sample of a move, or a plan that did not come out of a solver."""
    if not has_flange_camera(model):
        return 0.0
    return max(0.0, *(abs(q[j7]) - wrist_limit(q.get(j4), soft) for j7, j4 in zip(WRIST_J7, ELBOW_J4) if j7 in q))


def on_robot_branch(q: dict[str, float]) -> bool:
    return all(q[n] < 0.0 for n in SHOULDER_J2 if n in q)


# Geom name prefixes g2_model gives a flange-mounted tool (scoop) and the forearm camera with its
# bracket. Tool pieces sit on arm_<side>_end_link and are that arm's hand, as the gripper_<side>_*
# bodies are on the Omnipicker model; camera pieces sit on arm_<side>_link5.
TOOL_GEOM = "tool_"
CAMERA_GEOM = "fcam_"
CAMERA_WRIST_LINKS = ("_link6", "_link7")   # own-arm links the camera is held to at CAMERA_WRIST_CLEARANCE

# The camera mount stacked on the flange (G2_CAMERA=flange): pieces fmnt_<side>_<kind>_<i> on
# arm_<side>_end_link, kinds plate (the camera plate with its mast), head (cradle with the camera) and
# plug (the room of a right-angle plug). Every piece of every kind is held to:
MOUNT_GEOM = "fmnt_"
MOUNT_KINDS = ("plate", "head", "plug")
MOUNT_ENV_CLEARANCE = ENV_CLEARANCE      # m, to the workcell (the bin, the hopper, bail and jib)
MOUNT_OTHER_CLEARANCE = SELF_CLEARANCE   # m, to the other arm, its scoop and its mount, and to the robot's body
MOUNT_OWN_ARM_CLEARANCE = 0.01           # m, to the links of its own arm (1 to 6): the mast is designed to pass
#                                          the wrist and forearm at 15 mm or more, and the wrist bound
#                                          FLANGE_CAMERA_J7_MAX is where head and plug still keep 10 mm
# Not pairs at all, because they are bolted together and touch by design: the mount against its own scoop
# (the adapter lies on the plate) and against link 7 of its own arm, which carries the flange.


@dataclass(frozen=True)
class Clearance:
    """The pair with the least margin in one group of pairs: its true distance, its own requirement,
    and the two geoms ((-1, -1) and the largest requirement of the group when no pair is nearer than
    the cutoff; the distance is then the cutoff)."""
    distance: float
    required: float
    pair: tuple[int, int] = (-1, -1)

    @property
    def margin(self) -> float:
        return self.distance - self.required

    def ok(self) -> bool:
        return self.distance >= self.required


@dataclass(frozen=True)
class Relax:
    """Pairs whose requirement one call changes, for digging. Each rule is (tool geom name prefix,
    workcell geom name prefix, required distance in m, or None for "not checked"). Checker allows
    only this, and raises ValueError for any other rule:
    - the first name is a flange-mounted tool piece prefix (tool_<side>_...);
    - every workcell geom the second name matches is the bin floor (DIG_FLOOR_GEOM, with a distance of
      0 or more, never None) or product (a geom named PRODUCT_GEOM..., with a distance of 0 or more, or
      None).
    So walls, the hopper and what is above it can never be named, the bin floor can never be dropped,
    and no requirement can be negative. Every pair no rule names keeps its requirement."""
    rules: tuple[tuple[str, str, float | None], ...]


DIG_FLOOR_GEOM = "bin_floor"      # the only workcell geom whose requirement a Relax rule may lower
PRODUCT_GEOM = "product"          # name prefix of product geoms: may be lowered or not checked


def dig_relax(floor_clearance: float, sides: str = "rl", floor: str = DIG_FLOOR_GEOM,
              product: str = PRODUCT_GEOM) -> Relax:
    """The digging exemption for the scoops of `sides`: scoop to the bin floor at `floor_clearance`
    (m) instead of ENV_CLEARANCE, scoop to product (workcell geoms named product*, if the model has
    any) not checked. Bin walls, the arm, the camera and everything else stay as they are."""
    rules = []
    for s in sides:
        rules += [(f"{TOOL_GEOM}{s}_", floor, float(floor_clearance)), (f"{TOOL_GEOM}{s}_", product, None)]
    return Relax(tuple(rules))


def _side(body_name: str) -> str:
    if body_name.startswith(("arm_r", "gripper_r")):
        return "R"
    if body_name.startswith(("arm_l", "gripper_l")):
        return "L"
    return "B"  # body / head / chassis


@dataclass(frozen=True)
class Target:
    pos: tuple[float, float, float]          # world, metres
    approach: tuple[float, float, float]     # desired TCP local-z direction (world)
    pos_tol: float = 0.01
    approach_tol_deg: float = 5.0
    up: tuple[float, float, float] | None = None   # desired gripper local x (camera side), defines roll


@dataclass
class Checker:
    model: mujoco.MjModel
    data: mujoco.MjData = field(init=False)
    qadr: dict[str, int] = field(init=False)
    coupled: list[tuple[list[int], np.ndarray, np.ndarray]] = field(init=False)
    env_geoms: list[int] = field(init=False)
    robot_geoms: list[int] = field(init=False)
    self_pairs: list[tuple[int, int]] = field(init=False)
    hand_pairs: list[tuple[int, int]] = field(init=False)
    required: dict[tuple[int, int], float] = field(init=False)
    _groups: dict = field(init=False, default_factory=dict)
    upright_waist_b: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        m = self.model
        self.data = mujoco.MjData(m)
        self.qadr = {m.joint(j).name: m.jnt_qposadr[j] for j in range(m.njnt)}
        cfg = yaml.safe_load((ROOT / "coupled_constraints.yaml").read_text())
        self.coupled = [
            ([self.qadr[n] for n in c["joint_names"]], np.array(c["A"]), np.array(c["b"]))
            for c in cfg["coupled_constraints"]
        ]
        self.env_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and m.geom(g).name != "floor"]
        self.robot_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0 and m.geom_contype[g] != 0]
        pairs = self._self_pairs()
        is_hand_pair = lambda a, b: {self.hand_side(a), self.hand_side(b)} == {"L", "R"}  # noqa: E731
        self.hand_pairs = [(a, b) for a, b in pairs if is_hand_pair(a, b)]
        self.self_pairs = [(a, b) for a, b in pairs if not is_hand_pair(a, b)]
        # Required distance of every checked pair: robot to workcell, self pairs (the camera against
        # its own wrist links has its own), and the two hands (scoops or Omnipickers).
        self.required = {p: MOUNT_ENV_CLEARANCE if self.attachment(p[0]) == "mount" else ENV_CLEARANCE
                         for p in self.env_pairs()}
        self.required.update({p: CAMERA_WRIST_CLEARANCE if self.camera_wrist_pair(*p) else
                              self.mount_requirement(*p) or SELF_CLEARANCE for p in self.self_pairs})
        self.required.update({p: SCOOP_CLEARANCE if self.attachment(p[0]) == self.attachment(p[1]) == "tool"
                              else HAND_CLEARANCE for p in self.hand_pairs})
        mujoco.mj_forward(m, self.data)
        self.upright_waist_b = self._in_base(self.data.xpos[m.body("body_link5").id])[:2].copy()

    def _in_base(self, p: np.ndarray) -> np.ndarray:
        b = self.model.body("base_link").id
        R = self.data.xmat[b].reshape(3, 3)
        return R.T @ (p - self.data.xpos[b])

    # -- geometry helpers ---------------------------------------------------
    def hand_side(self, geom: int) -> str | None:
        """"L" / "R" for a geom of a hand (Omnipicker body, or a piece of a flange-mounted tool), else None."""
        body = self.model.body(self.model.geom_bodyid[geom]).name
        gname = self.model.geom(geom).name
        for side in ("l", "r"):
            if body.startswith(f"gripper_{side}") or gname.startswith(f"{TOOL_GEOM}{side}_"):
                return side.upper()
        return None

    def attachment(self, geom: int) -> str | None:
        """"tool" for a piece of a flange-mounted tool, "camera" for a forearm camera or bracket piece,
        "mount" for a piece of the camera mount stacked on the flange, None for the robot's own geoms
        (arm links, Omnipicker, body)."""
        gname = self.model.geom(geom).name
        return ("tool" if gname.startswith(TOOL_GEOM) else "camera" if gname.startswith(CAMERA_GEOM)
                else "mount" if gname.startswith(MOUNT_GEOM) else None)

    def mount_kind(self, geom: int) -> str | None:
        """"plate", "head" or "plug" for a piece of the flange camera mount, else None."""
        gname = self.model.geom(geom).name
        return gname.split("_")[2] if gname.startswith(MOUNT_GEOM) else None

    def mount_requirement(self, a: int, b: int) -> float | None:
        """Required distance of a self pair with a flange camera mount piece in it (None for other pairs):
        MOUNT_OWN_ARM_CLEARANCE against a link of the mount's own arm, MOUNT_OTHER_CLEARANCE against
        everything else of the robot (the other arm with its scoop and mount, torso, head, chassis)."""
        ka, kb = self.attachment(a), self.attachment(b)
        if "mount" not in (ka, kb):
            return None
        m = self.model
        sa, sb = (_side(m.body(m.geom_bodyid[g]).name) for g in (a, b))
        return MOUNT_OWN_ARM_CLEARANCE if sa == sb and None in (ka, kb) else MOUNT_OTHER_CLEARANCE

    def same_arm_pair(self, a: int, b: int) -> bool:
        """Whether two geoms of one arm are checked against each other (at SELF_CLEARANCE, except
        the camera vs. links 6 and 7: CAMERA_WRIST_CLEARANCE).

        A scoop reaches 0.4 to 0.5 m past the flange and can fold back into its own upper arm, and
        the camera bracket stands off the forearm, so every tool or camera piece is checked against
        the other parts of its own arm: scoop vs. links 1 to 6 and vs. the camera, camera vs. links
        1 to 4, 6 and 7. Not checked:
        - link vs. link (as on the Omnipicker model; with no attachment nothing else is left);
        - two pieces of the same attachment (one rigid part);
        - a piece vs. the link it is rigidly fixed to (scoop vs. link 7, which carries the flange;
          camera vs. link 5): their distance never changes, and the mount touches the link there
          by construction.
        The camera mount stacked on the flange (G2_CAMERA=flange) is checked against links 1 to 6 of
        its own arm (at MOUNT_OWN_ARM_CLEARANCE, see mount_requirement). Not against link 7, which it is
        bolted to, and not against its own scoop, whose adapter lies on the plate.
        """
        ka, kb = self.attachment(a), self.attachment(b)
        if ka == kb or {ka, kb} == {"mount", "tool"}:
            return False
        m = self.model
        return m.body_weldid[m.geom_bodyid[a]] != m.body_weldid[m.geom_bodyid[b]]

    def camera_wrist_pair(self, a: int, b: int) -> bool:
        """A forearm camera or bracket piece and link 6 or 7 of the same arm."""
        m = self.model
        ka, kb = self.attachment(a), self.attachment(b)
        if {ka, kb} != {"camera", None}:
            return False
        cam, link = (a, b) if ka == "camera" else (b, a)
        nc, nl = m.body(m.geom_bodyid[cam]).name, m.body(m.geom_bodyid[link]).name
        return _side(nc) == _side(nl) != "B" and nl.endswith(CAMERA_WRIST_LINKS)

    def _chain(self, body: int) -> set[int]:
        out = set()
        while body != 0:
            out.add(body)
            body = self.model.body_parentid[body]
        return out

    def _self_pairs(self) -> list[tuple[int, int]]:
        """Both arms/grippers vs. torso/head/chassis, and right arm vs. left arm.

        Skipped: link geoms on the same arm (official hulls of neighbouring links overlap by
        design) and each arm's first link vs. the torso link it is mounted on.
        A flange-mounted tool and a forearm camera are on arm bodies, so they are in all of
        these pairs, and in the same-arm pairs of same_arm_pair().
        """
        m = self.model
        name = lambda g: m.body(m.geom_bodyid[g]).name  # noqa: E731
        pairs = []
        for i, a in enumerate(self.robot_geoms):
            for b in self.robot_geoms[i + 1:]:
                na, nb = name(a), name(b)
                sa, sb = _side(na), _side(nb)
                if sa == sb:
                    if sa != "B" and self.same_arm_pair(a, b):
                        pairs.append((a, b))
                    continue
                arm, other = (na, nb) if sa != "B" else (nb, na)
                if arm.endswith(("_link1", "_link2")) and other in ("arm_base_link", "body_link5"):
                    continue  # shoulder mount: sits 2 cm from the torso shell by design
                ba, bb = m.geom_bodyid[a], m.geom_bodyid[b]
                if m.body_parentid[ba] == bb or m.body_parentid[bb] == ba:
                    continue
                pairs.append((a, b))
        return pairs

    def set_q(self, q: dict[str, float]) -> None:
        for n, v in q.items():
            self.data.qpos[self.qadr[n]] = v
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        # keep mimic gripper links consistent for collision checks
        self._apply_mimic()

    def _apply_mimic(self) -> None:
        m, d = self.model, self.data
        for e in range(m.neq):
            if m.eq_type[e] != mujoco.mjtEq.mjEQ_JOINT:
                continue
            j1, j2 = m.eq_obj1id[e], m.eq_obj2id[e]
            c = m.eq_data[e]
            x = d.qpos[m.jnt_qposadr[j2]]
            d.qpos[m.jnt_qposadr[j1]] = c[0] + c[1] * x + c[2] * x**2
        mujoco.mj_kinematics(m, d)

    def min_distance(self, pairs: list[tuple[int, int]], cutoff: float) -> tuple[float, tuple[int, int]]:
        """Smallest true distance over the pairs (at most cutoff), and the pair. It knows nothing of
        the pairs' requirements: use clearance() to judge a posture."""
        best, arg = cutoff, (-1, -1)
        fromto = np.zeros(6)
        if not len(pairs):
            return best, arg
        pa = np.asarray(pairs)
        # broad phase: skip pairs whose bounding spheres are already farther apart than the cutoff
        gap = (np.linalg.norm(self.data.geom_xpos[pa[:, 0]] - self.data.geom_xpos[pa[:, 1]], axis=1)
               - self.model.geom_rbound[pa[:, 0]] - self.model.geom_rbound[pa[:, 1]])
        for a, b in pa[gap < cutoff]:
            dist = mujoco.mj_geomDistance(self.model, self.data, a, b, cutoff, fromto)
            if dist < best:
                best, arg = dist, (int(a), int(b))
        return best, arg

    def _group(self, pairs, relax: Relax | None) -> tuple[np.ndarray, np.ndarray, float]:
        """(pairs, their required distances, the largest of them) for "env" / "self" / "hand" or a list
        of pairs, with the rules of `relax` applied. The named groups are cached per relax."""
        key = (pairs, relax) if isinstance(pairs, str) else None
        if key in self._groups:
            return self._groups[key]
        plist = {"env": self.env_pairs, "self": lambda: self.self_pairs,
                 "hand": lambda: self.hand_pairs}[pairs]() if isinstance(pairs, str) else list(pairs)
        plist = [(int(a), int(b)) for a, b in plist]
        unknown = [p for p in plist if p not in self.required]
        if unknown:
            raise ValueError(f"{len(unknown)} pairs are not pairs of this checker, e.g. {unknown[0]}")
        lim: dict[tuple[int, int], float | None] = {p: self.required[p] for p in plist}
        env = set(self.env_geoms)
        gname = lambda g: self.model.geom(g).name  # noqa: E731
        for rule in (relax.rules if relax else ()):
            tool, wc, value = rule
            if not isinstance(tool, str) or not tool.startswith(TOOL_GEOM) or not isinstance(wc, str) or not wc:
                raise ValueError(f"Relax rule {rule!r}: only tool pieces ({TOOL_GEOM}<side>_...) against a named "
                                 "workcell geom can be relaxed")
            if value is not None and not (isinstance(value, (int, float)) and not isinstance(value, bool)
                                          and np.isfinite(value) and value >= 0):
                raise ValueError(f"Relax rule {rule!r}: the required distance must be a number of 0 or more")
            for g in self.env_geoms:          # whatever group is asked for: the rule itself must be allowed
                n = gname(g)
                if not n.startswith(wc):
                    continue
                if n == DIG_FLOOR_GEOM:
                    if value is None:
                        raise ValueError(f"Relax rule {rule!r}: {n} cannot be dropped, state a distance")
                elif not n.startswith(PRODUCT_GEOM):
                    raise ValueError(f"Relax rule {rule!r} names {n!r}: only {DIG_FLOOR_GEOM} and {PRODUCT_GEOM}* "
                                     "can be relaxed")
            for a, b in plist:
                if b in env and gname(a).startswith(tool) and gname(b).startswith(wc):
                    lim[(a, b)] = value
        kept = [p for p in plist if lim[p] is not None]
        out = (np.array(kept, int).reshape(-1, 2), np.array([lim[p] for p in kept], float),
               max((v for v in lim.values() if v is not None), default=0.0))
        if key:
            self._groups[key] = out
        return out

    def max_required(self, pairs, relax: Relax | None = None) -> float:
        """Largest required distance in a group of pairs (0 for an empty group)."""
        return self._group(pairs, relax)[2]

    def clearance(self, pairs, cutoff: float = 1.0, relax: Relax | None = None) -> Clearance:
        """The pair with the least margin (true distance minus its own requirement) among `pairs`:
        "env" (robot to workcell), "self", "hand" (scoop to scoop, or gripper to gripper), or a list of
        pairs taken from those. Only pairs nearer than `cutoff` (m) are measured. `relax` changes the
        requirement of the pairs it names, or drops them, for this call."""
        pa, lim, lim_max = self._group(pairs, relax)
        best = Clearance(cutoff, lim_max)
        if not len(pa):
            return best
        fromto = np.zeros(6)
        gap = (np.linalg.norm(self.data.geom_xpos[pa[:, 0]] - self.data.geom_xpos[pa[:, 1]], axis=1)
               - self.model.geom_rbound[pa[:, 0]] - self.model.geom_rbound[pa[:, 1]])
        best_margin = np.inf
        for i in np.flatnonzero(gap < cutoff):
            a, b = pa[i]
            dist = mujoco.mj_geomDistance(self.model, self.data, a, b, cutoff, fromto)
            if dist < cutoff and dist - lim[i] < best_margin:
                best_margin = dist - lim[i]
                best = Clearance(float(dist), float(lim[i]), (int(a), int(b)))
        return best

    def pair_names(self, pair: tuple[int, int]) -> str:
        """"<geom or body> x <geom or body>" of a pair, for reports ("" for (-1, -1))."""
        if pair[0] < 0:
            return ""
        m = self.model
        return " x ".join(m.geom(g).name or m.body(m.geom_bodyid[g]).name for g in pair)

    def bowl(self, side: str) -> dict:
        """Where the scoop bowl of arm `side` ("r" / "l") is in the world, at the posture last set:
        pitch_deg of the flat floor (lip up positive, whatever the mounting angle), roll_deg (the
        across axis against the horizontal), the lip centre, the front and rear end of the flat floor
        (None for a scoop file without them), and the floor's forward and normal axes. floor_rear is
        the nominal end: on Rev F2 about 6 mm behind where the flat ends (see g2_model.bowl_frame)."""
        m, d = self.model, self.data
        tcp = m.site(f"tcp_{side}").id
        R = d.site_xmat[tcp].reshape(3, 3)

        def point(name: str):
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, f"{name}_{side}")
            return None if sid < 0 else d.site_xpos[sid].copy()

        return dict(pitch_deg=float(np.rad2deg(np.arcsin(np.clip(R[2, 0], -1, 1)))),
                    roll_deg=float(np.rad2deg(np.arcsin(np.clip(R[2, 1], -1, 1)))),
                    lip=d.site_xpos[tcp].copy(), floor_front=point("bowl_front"), floor_centre=point("bowl_centre"),
                    floor_rear=point("bowl_rear"), forward=R[:, 0].copy(), normal=R[:, 2].copy())

    def env_pairs(self) -> list[tuple[int, int]]:
        m = self.model
        # every robot collision geom (arms, grippers, torso, legs, chassis) vs the workcell
        return [(a, b) for a in self.robot_geoms for b in self.env_geoms]

    def tcp(self, site: str = TCP_SITE) -> tuple[np.ndarray, np.ndarray]:
        s = self.model.site(site).id
        return self.data.site_xpos[s].copy(), self.data.site_xmat[s].reshape(3, 3)[:, 2].copy()

    def tcp_up(self, site: str) -> np.ndarray:
        """Gripper local x axis (camera side) in world frame."""
        return self.data.site_xmat[self.model.site(site).id].reshape(3, 3)[:, 0].copy()

    def coupled_violation(self) -> float:
        worst = -np.inf
        for idx, A, b in self.coupled:
            q = self.data.qpos[idx]
            worst = max(worst, float(np.max(A @ q - (b - COUPLED_MARGIN))))
        return worst

    def torso_state(self) -> tuple[float, float]:
        b = self.model.body("body_link5").id
        z = self.data.xmat[b].reshape(3, 3)[:, 2]
        tilt = float(np.arccos(np.clip(z[2], -1, 1)))
        shift = float(np.linalg.norm(self._in_base(self.data.xpos[b])[:2] - self.upright_waist_b))
        return tilt, shift


def solve(chk: Checker, target: Target, seed: dict[str, float],
          fixed: dict[str, float], reg: float = 0.02) -> dict[str, float]:
    """Solve IK for IK_JOINTS; `fixed` joints (head, left arm, grippers) are held."""
    lo, hi = bounds(chk.model, IK_JOINTS)
    x0 = np.clip(np.array([seed[n] for n in IK_JOINTS]), lo + 1e-4, hi - 1e-4)
    tpos, tapp = np.array(target.pos), np.array(target.approach) / np.linalg.norm(target.approach)

    def residual(x: np.ndarray) -> np.ndarray:
        chk.set_q({**fixed, **dict(zip(IK_JOINTS, x))})
        p, a = chk.tcp()
        res = [10.0 * (p - tpos), 2.0 * (a - tapp)]
        cv = []
        for idx, A, b in chk.coupled:
            cv.extend(np.maximum(0.0, A @ chk.data.qpos[idx] - (b - COUPLED_MARGIN)))
        res.append(20.0 * np.array(cv))
        tilt, shift = chk.torso_state()
        res.append(20.0 * np.array([max(0.0, tilt - MAX_TORSO_TILT), max(0.0, shift - MAX_WAIST_SHIFT)]))
        res.append(30.0 * _clearance_residual(chk, 0.01, None, hands=False))
        res.append(reg * (x - x0))
        return np.concatenate(res)

    sol = least_squares(residual, x0, bounds=(lo, hi), diff_step=1e-3, max_nfev=400)
    return dict(zip(IK_JOINTS, sol.x))


def repair(chk: Checker, q_mid: dict[str, float], fixed: dict[str, float]) -> dict[str, float]:
    """Nudge a via-point so it meets clearance/coupled/torso limits, staying near q_mid."""
    lo, hi = bounds(chk.model, IK_JOINTS)
    x0 = np.clip(np.array([q_mid[n] for n in IK_JOINTS]), lo + 1e-4, hi - 1e-4)
    margin = 0.03  # aim above the requirement so the interpolated path keeps clearance

    def residual(x: np.ndarray) -> np.ndarray:
        chk.set_q({**fixed, **dict(zip(IK_JOINTS, x))})
        cv = []
        for idx, A, b in chk.coupled:
            cv.extend(np.maximum(0.0, A @ chk.data.qpos[idx] - (b - COUPLED_MARGIN)))
        tilt, shift = chk.torso_state()
        return np.concatenate([
            20.0 * np.array(cv),
            20.0 * np.array([max(0.0, tilt - MAX_TORSO_TILT), max(0.0, shift - MAX_WAIST_SHIFT)]),
            30.0 * _clearance_residual(chk, margin, None, hands=False),
            0.05 * (x - x0),
        ])

    sol = least_squares(residual, x0, bounds=(lo, hi), diff_step=1e-3, max_nfev=300)
    return dict(zip(IK_JOINTS, sol.x))


@dataclass(frozen=True)
class Report:
    """One posture against the limits. env_clear, self_clear and hand_clear are true distances (m): of
    the pair with the least margin in each group, see Checker.clearance(). `required` holds that pair's
    own requirement per group, and `closest` its geoms; they are not dataclass fields, so that the
    plan files keep their layout (limits() and as_dict() give them)."""
    pos_err: float
    approach_err_deg: float
    coupled: float
    tilt_deg: float
    shift: float
    env_clear: float
    self_clear: float
    hand_clear: float = 1.0

    required = None     # {"env": m, "self": m, "hand": m}, set by evaluate() / evaluate_multi()
    closest = None      # {"env": "geom x geom", ...}

    def limits(self) -> dict[str, float]:
        """Required distance per group. A Report rebuilt from a plan file has the general ones."""
        return dict(self.required or dict(env=ENV_CLEARANCE, self=SELF_CLEARANCE, hand=HAND_CLEARANCE))

    def as_dict(self) -> dict:
        """The fields, and each clearance with its limit and pair."""
        lim, near = self.limits(), self.closest or {}
        return {**{k: getattr(self, k) for k in self.__dataclass_fields__},
                "clearance": {g: dict(distance_m=getattr(self, f"{g}_clear"), required_m=lim[g], pair=near.get(g, ""))
                              for g in ("env", "self", "hand")}}

    def ok(self, target: Target | None = None) -> bool:
        reach = target is None or (self.pos_err <= target.pos_tol and self.approach_err_deg <= target.approach_tol_deg)
        lim = self.limits()
        # torso limits are this project's own stability margins (not AgiBot limits); soft-solved, 1 cm / 0.5 deg slack
        return (reach and self.coupled <= 1e-3 and self.tilt_deg <= np.rad2deg(MAX_TORSO_TILT) + 0.5
                and self.shift <= MAX_WAIST_SHIFT + 0.01 and self.env_clear >= lim["env"]
                and self.self_clear >= lim["self"] and self.hand_clear >= lim["hand"])


def _report(chk: Checker, relax: Relax | None, hands: bool, *head: float) -> Report:
    groups = ("env", "self") + (("hand",) if hands else ())
    c = {g: chk.clearance(g, 1.0, relax) for g in groups}
    rep = Report(*head, *(c[g].distance for g in groups))
    object.__setattr__(rep, "required", {**{g: c[g].required for g in groups},
                                         **({} if hands else {"hand": HAND_CLEARANCE})})
    object.__setattr__(rep, "closest", {g: chk.pair_names(c[g].pair) for g in groups})
    return rep


def _clearance_residual(chk: Checker, margin: float, relax: Relax | None, hands: bool = True) -> np.ndarray:
    """How far the env, self (and hand) pair with the least margin is below its requirement + margin
    (the hands: + 2 mm). Pairs farther than that + 0.05 m are not measured."""
    out = []
    for group, extra in (("env", margin), ("self", margin)) + ((("hand", 0.0),) if hands else ()):
        c = chk.clearance(group, chk.max_required(group, relax) + extra + 0.05, relax)
        out.append(max(0.0, c.required + (extra if group != "hand" else 0.002) - c.distance))
    return np.array(out)


def evaluate(chk: Checker, q: dict[str, float], target: Target | None = None, relax: Relax | None = None) -> Report:
    chk.set_q(q)
    p, a = chk.tcp()
    tilt, shift = chk.torso_state()
    pos_err = float(np.linalg.norm(p - np.array(target.pos))) if target else 0.0
    app_err = 0.0
    if target:
        ta = np.array(target.approach) / np.linalg.norm(target.approach)
        app_err = float(np.rad2deg(np.arccos(np.clip(a @ ta, -1, 1))))
    return _report(chk, relax, False, pos_err, app_err, max(0.0, chk.coupled_violation()),
                   float(np.rad2deg(tilt)), shift)


def _residual_common(chk: Checker, margin: float, relax: Relax | None = None) -> list[np.ndarray]:
    cv = []
    for idx, A, b in chk.coupled:
        cv.extend(np.maximum(0.0, A @ chk.data.qpos[idx] - (b - COUPLED_MARGIN)))
    tilt, shift = chk.torso_state()
    return [20.0 * np.array(cv),
            20.0 * np.array([max(0.0, tilt - (MAX_TORSO_TILT - np.deg2rad(0.3))),
                             max(0.0, shift - (MAX_WAIST_SHIFT - 0.003))]),
            30.0 * _clearance_residual(chk, margin, relax)]


def solve_multi(chk: Checker, targets: dict[str, Target], seed: dict[str, float],
                fixed: dict[str, float], joints: list[str] = BIMANUAL_JOINTS,
                reg: float = 0.02, max_nfev: int = 500, relax: Relax | None = None) -> dict[str, float]:
    """IK for several TCP sites at once (e.g. both hands), with all clearance constraints.
    `relax`: the digging exemption for this call (dig_relax)."""
    lo, hi = bounds(chk.model, joints)
    x0 = np.clip(np.array([seed[n] for n in joints]), lo + 1e-4, hi - 1e-4)
    tgts = [(site, np.array(t.pos), np.array(t.approach) / np.linalg.norm(t.approach),
             None if t.up is None else np.array(t.up) / np.linalg.norm(t.up)) for site, t in targets.items()]

    def residual(x: np.ndarray) -> np.ndarray:
        chk.set_q({**fixed, **dict(zip(joints, x))})
        res = []
        for site, tp, ta, tu in tgts:
            p, a = chk.tcp(site)
            res += [10.0 * (p - tp), 2.0 * (a - ta)]
            if tu is not None:
                res.append(2.0 * (chk.tcp_up(site) - tu))
        res += _residual_common(chk, 0.01, relax)
        res.append(reg * (x - x0))
        return np.concatenate(res)

    sol = least_squares(residual, x0, bounds=(lo, hi), diff_step=1e-3, max_nfev=max_nfev)
    return dict(zip(joints, sol.x))


def repair_multi(chk: Checker, q_mid: dict[str, float], fixed: dict[str, float],
                 joints: list[str] = BIMANUAL_JOINTS, relax: Relax | None = None) -> dict[str, float]:
    """Nudge a via-point to meet clearance/coupled/torso limits, staying near q_mid."""
    lo, hi = bounds(chk.model, joints)
    x0 = np.clip(np.array([q_mid[n] for n in joints]), lo + 1e-4, hi - 1e-4)

    def residual(x: np.ndarray) -> np.ndarray:
        chk.set_q({**fixed, **dict(zip(joints, x))})
        return np.concatenate(_residual_common(chk, 0.03, relax) + [0.05 * (x - x0)])

    sol = least_squares(residual, x0, bounds=(lo, hi), diff_step=1e-3, max_nfev=300)
    return dict(zip(joints, sol.x))


def evaluate_multi(chk: Checker, q: dict[str, float], targets: dict[str, Target] | None = None,
                   relax: Relax | None = None) -> Report:
    """Worst-case report over all TCP targets (or just constraints when targets is None).
    `relax`: the digging exemption for this call (dig_relax)."""
    chk.set_q(q)
    tilt, shift = chk.torso_state()
    pos_err = app_err = 0.0
    for site, t in (targets or {}).items():
        p, a = chk.tcp(site)
        ta = np.array(t.approach) / np.linalg.norm(t.approach)
        pos_err = max(pos_err, float(np.linalg.norm(p - np.array(t.pos))))
        app_err = max(app_err, float(np.rad2deg(np.arccos(np.clip(a @ ta, -1, 1)))))
        if t.up is not None:
            tu = np.array(t.up) / np.linalg.norm(t.up)
            app_err = max(app_err, float(np.rad2deg(np.arccos(np.clip(chk.tcp_up(site) @ tu, -1, 1)))))
    return _report(chk, relax, True, pos_err, app_err, max(0.0, chk.coupled_violation()),
                   float(np.rad2deg(tilt)), shift)
