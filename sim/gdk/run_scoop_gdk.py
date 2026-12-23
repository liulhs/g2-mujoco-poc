"""Run a scoop cycle plan of plan_scoop.py (Rev F2 scoops bolted to both arm flanges) on a real G2 via GDK.

It shares the GDK wrapper, the chassis legs and the gates of run_poc_gdk.py, and sends no gripper command at
all. It has not run on a robot. Default is a DRY RUN that prints the phases; real motion needs --execute.

    python run_scoop_gdk.py --plan ../out/scoop_plan_revf2_a_bin30.json --scoops A                  # dry run
    python run_scoop_gdk.py --plan ... --scoops A --execute --control-mode <N> \\
        --replay-report ../out/replay_report_scoop_plan_revf2_a_bin30.json --until DRIVE_TO_BIN      # real robot

Why a runner of its own: the clearances of a scoop plan hold only while the joints move IN STEP (all at the
same fraction of a move). With another timing the scoops meet each other in the unfold and a forearm meets
the cutout sill. So:

- every arm move is sent as dense waypoints on the in-step line, with speeds in proportion; the next waypoint
  is sent only when the measured joints have come within half a spacing of the previous one, so the target is
  never more than 1.5 spacings ahead of the robot;
- a move is done when the joints have stayed on its end posture for DWELL;
- while a move runs, the measured joints are compared with the planned line (the nearest point of the line,
  so timing does not count). The plan states per move how far the joints may leave the line before a clearance
  is used up (segments[].sync, from sim/sync_margin.py): `all_joints_rad` for the largest joint deviation and
  `one_joint_rad` for the sum of the deviations. The runner takes the one that allows the coarser spacing,
  aborts at ABORT_SHARE of it and spaces the waypoints at SPACING_SHARE of that limit. Joints that run freely
  between two waypoints are then at most 0.375 of the limit off the line; after an abort they can go on by
  1.5 spacings (0.75 of the limit) and by what they move between two state reads (kept under 0.25 of it: a
  move with a small limit is slowed for that, for reads up to STATE_PERIOD apart), so the plan's bound is not
  passed. An abort sends nothing more of the path and asks the arms to hold where
  they are; the chassis task is cancelled;
- during a chassis leg the arms must hold their posture within the same kind of limit;
- a plan without those numbers, a plan with smooth timing (plan_scoop.py --fast: rounded corners), a plan with
  a move faster than the others (speed_scale above 1), a replay report made above 0.5 rad/s or with the
  velocity feed-forward, and --speed above 0.5 are refused. The runner cannot reproduce them.

Gates on --execute, besides those of run_poc_gdk.py (all_ok, layout measured or --accept-assumed-layout, arm
type, control mode, ESTOP-READY, RELOCALIZED):
- --scoops A, B or AB (AB: A on the right arm, B on the left) must name the plan's scoops, checked by eye
  on the robot; a gripper reported by GDK on either arm refuses the plan;
- --replay-report: the replay of this plan, without contact, at 0.5 rad/s or less;
- the joints must be on the plan's first posture within the first move's bound; they are then brought onto it;
- a plan that digs: the operator confirms the plan's bin height, cutout, sill and product level against the
  real bin (BIN-CHECKED), and types DIG before the first plunge;
- after every chassis leg the stop pose is checked against the plan's budget (3 cm, 2 deg). The runner has NO
  confirmed pose source: by default it stops and asks the operator (POSE-OK). --pose-call Class.method names a
  GDK getter once one has been read on the robot; outside the budget the runner stops and asks.

--until PHASE stops BEFORE the first move of that phase (run_poc_gdk.py stops after a waypoint); --from PHASE
starts there, with the robot on the posture and at the place where that phase starts. --sequential drives a
leg that moves the arms as arms first, then chassis (the planner checked every combination of the two).

Open questions for the real controller are in docs/SCOOP_CYCLE.md; nothing here assumes an answer to them.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import run_poc_gdk as rp
from run_poc_gdk import COMMANDED, Abort

LOG = logging.getLogger("g2_scoop")

SCOOPS = {"A": "revf2_a", "B": "revf2_b", "AB": "revf2_ab"}                 # what the operator states -> G2_TOOL
OPTIONS = {"revf2_a": ("A", "A"), "revf2_b": ("B", "B"), "revf2_ab": ("A", "B")}   # tool -> (right, left)
DEFAULT_SPEED = 0.15       # rad/s
ABORT_SHARE = 0.5          # the runner aborts at this share of the plan's deviation bound
SPACING_SHARE = 0.5        # waypoint spacing as a share of the abort limit
LEAD = 0.5                 # the next waypoint is sent when the robot is within this many spacings of the last
MAX_SPACING = 0.02         # rad of the fastest joint between two waypoints, whatever the plan allows
MIN_SPACING = 0.002        # rad: a move that needs finer waypoints than this is refused (re-plan with more room)
POLL = 0.01                # s between joint state reads during a move
STATE_PERIOD = 0.02        # s, the longest gap between two joint state reads the speed of a move is sized for
READ_SHARE = 0.25          # of the abort limit: the most the fastest joint may travel between two state reads
MIN_JOINT_SPEED = 0.01     # rad/s sent for a joint that hardly moves (as run_poc_gdk.py)
HOLD_SPEED = 0.05          # rad/s in the hold request of an abort
SETTLE_SHARE = 0.5         # of the abort limit: how near the first posture the joints are brought before the run
SETTLE_TIMEOUT = 5.0       # s
DWELL = 0.1                # s the joints are watched on the end posture of a move before it counts as done
POSE_BUDGET_M = 0.03       # the plan's chassis pose budget (plan_scoop.py measures its station moves with it)
POSE_BUDGET_DEG = 2.0
REPLAY_TRACKING = 0.05     # rad, replay.py's own limits for REPLAY_OK
REPLAY_SLACK = 0.005       # m
BIN_PHRASE, DIG_PHRASE, POSE_PHRASE, RECHECK = "BIN-CHECKED", "DIG", "POSE-OK", "RECHECK"


@dataclass(frozen=True)
class Seg:
    """One planned move: from the waypoint before to this one."""
    name: str
    note: str
    kind: str                                   # "arm", "drive" (chassis alone) or "combo" (arms during a leg)
    qa: tuple[float, ...]                       # COMMANDED joints at the start
    qb: tuple[float, ...]
    base_a: tuple[float, float, float]          # chassis pose of the plan (m, m, rad) at the start
    base_b: tuple[float, float, float]
    rel: tuple[float, float, float] | None
    tol_all: float                              # rad, the plan's bound on the largest joint deviation
    tol_one: float                              # rad, the plan's bound on the sum of the joint deviations
    scale: float = 1.0                          # speed of this move against --speed (1 or less)
    dig: bool = False

    @property
    def phase(self) -> str:
        return self.name.split("~")[0]


@dataclass(frozen=True)
class Dense:
    """How one arm move is sent and watched."""
    norm: str                  # "max": largest joint deviation; "sum": sum of the joint deviations
    limit: float               # rad, abort above this
    n: int                     # waypoints
    spacing: float             # rad of the fastest joint between two waypoints
    duration: float            # s at the commanded speed
    velocities: tuple[float, ...]


@dataclass(frozen=True)
class Step:
    seg: Seg
    kind: str                                   # "arm", "drive" or "combo"
    dense: Dense | None = None
    legs: tuple[rp.Step, ...] = ()
    hold_limit: float = 0.0                     # rad, largest joint deviation from the held posture in a leg

    @property
    def name(self) -> str:
        return self.seg.name

    @property
    def phase(self) -> str:
        return self.seg.phase


@dataclass(frozen=True)
class ScoopPlan:
    doc: dict
    segs: list[Seg]
    expected_arm: str
    tool: str
    layout_measured: bool
    source: Path

    @property
    def digs(self) -> bool:
        return any(s.dig for s in self.segs)


def load_scoop_plan(path: Path) -> ScoopPlan:
    doc = json.loads(path.read_text())
    if not doc.get("all_ok"):
        raise Abort(f"{path.name} is not marked all_ok by the simulator; refusing to run it")
    if doc.get("expected_arm") not in ("crs", "crsB"):
        raise Abort(f"{path.name} does not say which arm (crs/crsB) it was planned for")
    tool = doc.get("expected_end_effector")
    if tool not in OPTIONS:
        raise Abort(f"{path.name} was made for {tool!r}: this runner takes plans of plan_scoop.py for "
                    f"{sorted(OPTIONS)} only (run_poc_gdk.py runs the Omnipicker plan)")
    fitted = tuple((doc.get("tools") or {}).get(s, {}).get("option") for s in "rl")
    if fitted != OPTIONS[tool]:
        raise Abort(f"{path.name}: its tools block says right {fitted[0]}, left {fitted[1]}, which is not {tool}")
    if (doc.get("timing") or {}).get("smooth"):
        raise Abort(f"{path.name} was planned with smooth timing (plan_scoop.py --fast): its runs of waypoints are "
                    "meant to be driven as one move with rounded corners, which this runner cannot reproduce. "
                    "Plan without --fast")
    if not isinstance(doc.get("sync"), dict):
        raise Abort(f"{path.name} does not state how far the joints may leave the in-step line (no sync block): "
                    "its clearances hold only in step, so plan it again with the present plan_scoop.py")
    wps, segments = doc["waypoints"], doc.get("segments", [])
    if len(segments) != len(wps) - 1:
        raise Abort(f"{path.name}: {len(wps)} waypoints but {len(segments)} segments")
    for w in wps:
        missing = [n for n in COMMANDED + ["base_x", "base_y", "base_yaw"] if n not in w["joints"]]
        if missing:
            raise Abort(f"waypoint {w['name']} lacks joints {missing}")
    segs = []
    for a, b, sg in zip(wps[:-1], wps[1:], segments):
        name = b["name"]
        if (sg.get("frm"), sg.get("to")) != (a["name"], name):
            raise Abort(f"{path.name}: segment {sg.get('frm')} -> {sg.get('to')} is not {a['name']} -> {name}")
        sync = sg.get("sync") or {}
        try:
            tol_all, tol_one = float(sync["all_joints_rad"]), float(sync["one_joint_rad"])
        except (KeyError, TypeError, ValueError):
            raise Abort(f"{name}: the plan gives no in-step tolerance for this move") from None
        if not (tol_all > 0 and tol_one > 0):
            raise Abort(f"{name}: the plan leaves no room for any joint deviation on this move "
                        f"({sync.get('all_joints_limited_by') or sync}); plan it with more clearance")
        scale = float(b.get("speed_scale", 1.0))
        if not 0 < scale <= 1:
            raise Abort(f"{name}: speed_scale {scale} asks for a move faster than the plan's speed (or none); "
                        "the runner only slows moves down")
        qa, qb = (tuple(float(w["joints"][n]) for n in COMMANDED) for w in (a, b))
        moves = any(abs(y - x) > 1e-4 for x, y in zip(qa, qb))
        rel = None
        if b.get("kind") == "drive":
            if "relative_move" not in b:
                raise Abort(f"drive waypoint {name} has no relative_move")
            r = b["relative_move"]
            rel = (float(r["dx_m"]), float(r["dy_m"]), float(r["dyaw_rad"]))
            if moves and not b.get("combo_group"):
                raise Abort(f"{name}: arms must hold their pose during a chassis leg")
            kind = "combo" if moves else "drive"
        else:
            if b.get("combo_group"):
                raise Abort(f"{name}: an arm waypoint in a blended run ({b['combo_group']}); the runner drives "
                            "straight moves only")
            kind = "arm"
        base = [tuple(float(w["joints"][n]) for n in ("base_x", "base_y", "base_yaw")) for w in (a, b)]
        if kind == "arm" and any(abs(y - x) > 1e-6 for x, y in zip(*base)):
            raise Abort(f"{name}: the chassis pose changes in an arm move")
        segs.append(Seg(name, b.get("note", ""), kind, qa, qb, base[0], base[1], rel, tol_all, tol_one, scale,
                        bool(a.get("dig") or b.get("dig"))))
    return ScoopPlan(doc, segs, doc["expected_arm"], tool, bool(doc.get("layout", {}).get("measured")), path)


def check_scoops(plan: ScoopPlan, stated: str | None, needed: bool) -> None:
    """The operator states the scoops on the robot; they must be the plan's."""
    if stated is None:
        if needed:
            raise Abort(f"state the scoops on the robot with --scoops ({', '.join(SCOOPS)}): the plan was made "
                        f"for {plan.tool}, and GDK cannot name a scoop")
        return
    if SCOOPS[stated] != plan.tool:
        r, l = OPTIONS[plan.tool]
        raise Abort(f"--scoops {stated} is not what {plan.source.name} was made for: {plan.tool} (scoop {r} on the "
                    f"right arm, {l} on the left). Its reach and clearances do not apply to other scoops")


def check_speed(speed: float) -> float:
    if not speed > 0:
        raise Abort(f"--speed {speed}: must be above 0")
    if speed > rp.MAX_SPEED + 1e-9:
        raise Abort(f"--speed {speed} is above the runner's cap of {rp.MAX_SPEED} rad/s: scoop plans are replayed "
                    "at 0.5 rad/s at most; faster replays are simulation studies")
    return speed


def check_replay_report(path: Path, plan: ScoopPlan) -> None:
    """The plan's physics replay must be one the runner can stand for: this plan, no contact, 0.5 rad/s or less,
    no velocity feed-forward, no rounded corners."""
    rep = json.loads(path.read_text())
    bad = []
    if rep.get("plan") != plan.source.name:
        bad.append(f"it is the replay of {rep.get('plan')!r}, not of {plan.source.name}")
    if rep.get("tool") != plan.tool:
        bad.append(f"tool {rep.get('tool')!r}, the plan has {plan.tool}")
    for key in ("max_joint_speed_rad_s", "body_joint_speed_rad_s"):
        if not isinstance(rep.get(key), (int, float)) or rep[key] > rp.MAX_SPEED + 1e-9:
            bad.append(f"{key} = {rep.get(key)} (the runner's cap is {rp.MAX_SPEED})")
    if rep.get("arm_velocity_feed_forward"):
        bad.append("it used the arm velocity feed-forward, which the robot's controller is not known to have")
    if rep.get("smooth_timing"):
        bad.append("it used smooth timing (rounded corners)")
    if rep.get("robot_workcell_contacts") or rep.get("robot_self_contacts"):
        bad.append("it has contacts")
    track = rep.get("max_tracking_error_rad")
    if not isinstance(track, (int, float)) or track >= REPLAY_TRACKING:
        bad.append(f"tracking error {track} rad (limit {REPLAY_TRACKING})")
    for group, v in (rep.get("least_margin") or {}).items():
        if v["distance_m"] < v["required_m"] - REPLAY_SLACK:
            bad.append(f"{group} clearance {v['distance_m']} m under the required {v['required_m']} m")
    if bad:
        raise Abort(f"{path.name} does not back this run: " + "; ".join(bad))


# ---- the in-step line ----------------------------------------------------------------------------------------------
def deviation(q: tuple[float, ...], a: tuple[float, ...], b: tuple[float, ...], norm: str) -> tuple[float, float]:
    """(deviation, progress) of the measured joints q against the line a -> b: the point of the line nearest to
    q in the given norm ("max": largest joint difference, "sum": sum of the joint differences), and where it is
    on the line (0 at a, 1 at b). Timing does not enter: a robot that is late but on the line deviates by 0."""
    d = [y - x for x, y in zip(a, b)]
    r = [x - y for x, y in zip(q, a)]

    def off(s: float) -> float:
        diffs = [abs(ri - s * di) for ri, di in zip(r, d)]
        return max(diffs) if norm == "max" else sum(diffs)

    if all(abs(di) < 1e-9 for di in d):
        return off(0.0), 1.0
    if norm == "sum":          # weighted median of each joint's own progress
        pts = sorted((ri / di, abs(di)) for ri, di in zip(r, d) if abs(di) >= 1e-9)
        half, acc, s = sum(w for _, w in pts) / 2, 0.0, pts[-1][0]
        for p, w in pts:
            acc += w
            if acc >= half:
                s = p
                break
        s = min(1.0, max(0.0, s))
        return off(s), s
    lo, hi = 0.0, 1.0          # the largest difference is convex in s
    for _ in range(50):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if off(m1) <= off(m2):
            hi = m2
        else:
            lo = m1
    s = (lo + hi) / 2
    return off(s), s


def dense(seg: Seg, vmax: float) -> Dense | None:
    """Waypoint spacing and abort limit of an arm move, from the plan's bounds (None: the arms do not move)."""
    deltas = [abs(y - x) for x, y in zip(seg.qa, seg.qb)]
    far, total = max(deltas), sum(deltas)
    if far <= 1e-4:
        return None
    n, norm, limit = min((math.ceil(size / (SPACING_SHARE * ABORT_SHARE * tol)), norm, ABORT_SHARE * tol)
                         for norm, tol, size in (("max", seg.tol_all, far), ("sum", seg.tol_one, total)))
    n = max(1, n, math.ceil(far / MAX_SPACING))
    spacing = far / n
    if spacing < MIN_SPACING and n > 1:
        raise Abort(f"{seg.name}: the plan allows the joints only {seg.tol_all:.4f} rad off the in-step line "
                    f"({seg.tol_one:.4f} rad in sum), which needs waypoints {spacing:.4f} rad apart; under "
                    f"{MIN_SPACING} rad the runner cannot tell a deviation from servo error. Plan this move with "
                    "more clearance")
    # a deviation grows at up to the joint speed between two state reads: slow the move where the limit is small
    speed = min(vmax * seg.scale, READ_SHARE * limit / STATE_PERIOD)
    return Dense(norm, limit, n, spacing, far / speed, tuple(max(speed * d / far, MIN_JOINT_SPEED) for d in deltas))


def plan_steps(plan: ScoopPlan, vmax: float, sequential: bool = False) -> list[Step]:
    steps = []
    for seg in plan.segs:
        d = dense(seg, vmax)
        hold = ABORT_SHARE * seg.tol_all
        if seg.kind == "arm":
            if d is not None:
                steps.append(Step(seg, "arm", d))
            continue
        legs = tuple(rp.chassis_legs(seg.name, seg.note, seg.rel))
        if seg.kind == "combo" and sequential:
            # arms first at the start pose, then the leg with the arms still: two edges of the grid of chassis and
            # arm progress that the planner checked
            first = Seg(f"{seg.name}~arms", f"arms before the leg: {seg.note}", "arm", seg.qa, seg.qb, seg.base_a,
                        seg.base_a, None, seg.tol_all, seg.tol_one, seg.scale, seg.dig)
            then = Seg(seg.name, seg.note, "drive", seg.qb, seg.qb, seg.base_a, seg.base_b, seg.rel, seg.tol_all,
                       seg.tol_one, seg.scale, seg.dig)
            steps += [Step(first, "arm", d), Step(then, "drive", None, legs, hold)]
        else:
            steps.append(Step(seg, seg.kind, d if seg.kind == "combo" else None, legs, hold))
    return steps


def window(steps: list[Step], start: str | None, until: str | None) -> list[Step]:
    """The steps from the first move of phase `start` up to, not including, the first move of phase `until`."""
    phases = list(dict.fromkeys(s.phase for s in steps))
    i0 = 0
    if start is not None:
        if start not in phases:
            raise Abort(f"--from {start}: no such phase; choose one of {phases}")
        i0 = next(i for i, s in enumerate(steps) if s.phase == start)
    i1 = len(steps)
    if until is not None:
        hits = [i for i, s in enumerate(steps) if s.phase == until and i > i0]
        if not hits:
            raise Abort(f"--until {until}: no such phase after the start; choose one of {phases}")
        i1 = hits[0]
    return steps[i0:i1]


# ---- chassis pose --------------------------------------------------------------------------------------------------
def pose_from(obj: Any, depth: int = 0) -> tuple[float, float, float] | None:
    """(x, y, yaw) from a GDK return value: the first place in it with x, y and yaw (or theta), or with a
    position (x, y) and an orientation quaternion (z, w). Metres and radians are assumed."""
    if depth > 4 or obj is None or isinstance(obj, (bool, int, float, str)):
        return None
    if isinstance(obj, (list, tuple)):
        return next((p for p in (pose_from(v, depth + 1) for v in obj) if p), None)
    d = rp._as_dict(obj)
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)      # noqa: E731
    yaw = next((d[k] for k in ("yaw", "theta") if num(d.get(k))), None)
    if num(d.get("x")) and num(d.get("y")) and yaw is not None:
        return float(d["x"]), float(d["y"]), float(yaw)
    if "position" in d and "orientation" in d:
        p, o = rp._as_dict(d["position"]), rp._as_dict(d["orientation"])
        if all(num(p.get(k)) for k in "xy") and all(num(o.get(k)) for k in "zw"):
            return float(p["x"]), float(p["y"]), 2 * math.atan2(o["z"], o["w"])
    return next((p for p in (pose_from(v, depth + 1) for v in d.values()) if p), None)


class PoseSource:
    """A GDK getter named by the operator (--pose-call Class.method), read after every chassis leg."""

    def __init__(self, gdk: Any, call: str) -> None:
        cls, _, method = call.partition(".")
        if not method or not hasattr(gdk, cls) or not hasattr(getattr(gdk, cls), method):
            raise Abort(f"--pose-call {call}: this GDK has no such Class.method")
        self.call, self.read_raw = call, getattr(getattr(gdk, cls)(), method)
        self.anchor: tuple | None = None        # (measured pose, plan pose) at the start of the run

    def read(self) -> tuple[float, float, float]:
        raw = self.read_raw()
        pose = pose_from(raw)
        if pose is None:
            raise Abort(f"{self.call}() gave nothing with x, y and yaw (or position and orientation): {raw!r}")
        return pose

    def error(self, plan_pose: tuple[float, float, float]) -> tuple[float, float]:
        """(m, deg) between the measured pose and where the plan has the chassis, both taken from the anchor."""
        (mx, my, myaw), (px, py, pyaw) = self.anchor
        dx, dy = plan_pose[0] - px, plan_pose[1] - py
        c, s = math.cos(myaw - pyaw), math.sin(myaw - pyaw)
        want = (mx + c * dx - s * dy, my + s * dx + c * dy, myaw + plan_pose[2] - pyaw)
        x, y, yaw = self.read()
        dyaw = math.remainder(yaw - want[2], 2 * math.pi)
        return math.hypot(x - want[0], y - want[1]), abs(math.degrees(dyaw))


def check_pose(step: Step, pose: PoseSource | None) -> None:
    """After a chassis leg: the stop pose against the plan's budget. Outside it, or without a pose source, the
    run stops and asks the operator."""
    budget = f"{POSE_BUDGET_M * 100:.0f} cm and {POSE_BUDGET_DEG:.0f} deg"
    if pose is None:
        rp._require(input(f"  {step.name}: the runner has no pose source. Check the chassis against its floor mark "
                          f"for this stop: within {budget}? Type {POSE_PHRASE} (anything else aborts): "), POSE_PHRASE)
        return
    while True:
        off_m, off_deg = pose.error(step.seg.base_b)
        if off_m <= POSE_BUDGET_M and off_deg <= POSE_BUDGET_DEG:
            LOG.info("  %s: chassis %.1f cm and %.1f deg off the plan (%s), inside the budget", step.name,
                     off_m * 100, off_deg, pose.call)
            return
        LOG.warning("  %s: chassis %.1f cm and %.1f deg off the plan (%s): OUTSIDE the budget of %s", step.name,
                    off_m * 100, off_deg, pose.call, budget)
        rp._require(input(f"  The next arm moves were checked only inside the budget. Bring the chassis back onto "
                          f"its mark and type {RECHECK} to read the pose again (anything else aborts): "), RECHECK)


# ---- the robot -----------------------------------------------------------------------------------------------------
class ScoopG2(rp.G2):
    """run_poc_gdk.G2 with in-step arm moves. No method here touches a gripper."""

    def read(self) -> tuple[float, ...]:
        now = self.joint_positions()
        return tuple(now[n] for n in COMMANDED)

    def send(self, positions: tuple[float, ...], velocities: tuple[float, ...], life: float, detail: str) -> None:
        req = self.gdk.JointControlReq()
        req.joint_names = list(COMMANDED)
        req.joint_positions = list(positions)
        req.joint_velocities = list(velocities)
        req.life_time = life
        req.detail = detail
        rc = self.robot.joint_control_request(req)
        if rc not in (None, 0):
            raise Abort(f"{detail}: joint_control_request returned {rc}")

    def hold(self) -> None:
        """Ask the arms to stay where they are measured now: the stop of an abort. Best effort."""
        try:
            self.send(self.read(), (HOLD_SPEED,) * len(COMMANDED), 2.0, "g2_scoop:HOLD")
        except Exception as exc:
            LOG.warning("hold request failed: %s", exc)

    def settle(self, step: Step) -> None:
        """Bring the joints from within the plan's bound of the first posture onto it."""
        a = step.seg.qa
        norm, limit = (step.dense.norm, step.dense.limit) if step.dense else ("max", step.hold_limit)
        q = self.read()
        if deviation(q, a, a, norm)[0] <= SETTLE_SHARE * limit:
            return
        try:
            self.send(a, (rp.APPROACH_SPEED,) * len(COMMANDED), SETTLE_TIMEOUT, f"g2_scoop:settle:{step.name}")
            t0 = time.time()
            while deviation(self.read(), a, a, norm)[0] > SETTLE_SHARE * limit:
                if time.time() - t0 > SETTLE_TIMEOUT:
                    raise Abort(f"the joints did not come within {SETTLE_SHARE * limit:.4f} rad of the first posture "
                                f"in {SETTLE_TIMEOUT:.0f} s: the servo error at rest is too large for this plan's bounds")
                time.sleep(POLL)
        except BaseException:
            self.hold()
            raise

    def move_in_step(self, step: Step, tick: Callable[[], None] = lambda: None) -> float:
        """Send the move as dense in-step waypoints and watch the measured joints against the line. Returns the
        largest deviation seen. Any abort holds the arms."""
        seg, d = step.seg, step.dense
        a, b = seg.qa, seg.qb
        delta = [y - x for x, y in zip(a, b)]
        sub = d.duration / d.n
        speed = d.spacing / sub
        q = self.read()
        dev, s = deviation(q, a, b, d.norm)
        if dev > d.limit:
            raise Abort(f"{seg.name}: the joints are {dev:.4f} rad off the planned line before the move "
                        f"(limit {d.limit:.4f}, {d.norm}); nothing sent")
        try:
            worst, k, sent_at, read_at, arrived_at = dev, 0, time.time(), time.time(), None
            while True:
                blocked = 0.0
                if k < d.n and s >= (k - LEAD) / d.n:
                    k += 1
                    t = time.time()
                    self.send(tuple(x + k / d.n * dx for x, dx in zip(a, delta)), d.velocities, sub * 1.5 + 2.0,
                              f"g2_scoop:{seg.name}[{k}/{d.n}]")
                    sent_at = time.time()
                    blocked = sent_at - t                     # a request that blocks is not a slow state read
                elif k == d.n and deviation(q, b, b, d.norm)[0] <= SETTLE_SHARE * d.limit:
                    # on the end posture: watch it for DWELL, so a joint that runs on past it is still caught
                    arrived_at = arrived_at if arrived_at is not None else time.time()
                    if time.time() - arrived_at >= DWELL:
                        return worst
                else:
                    arrived_at = None
                tick()
                time.sleep(POLL)
                now = time.time()
                q = self.read()
                dev, s = deviation(q, a, b, d.norm)
                worst = max(worst, dev)
                if dev > d.limit:
                    raise Abort(f"{seg.name}: joints {dev:.4f} rad off the in-step line at {s * 100:.0f} % of the "
                                f"move (limit {d.limit:.4f} rad, {d.norm} of the joint deviations; the plan's bound "
                                f"is {d.limit / ABORT_SHARE:.4f}); stopped at waypoint {k} of {d.n}")
                if (now - read_at - blocked) * speed > READ_SHARE * d.limit:
                    raise Abort(f"{seg.name}: {now - read_at - blocked:.3f} s between two joint state reads, in which "
                                f"a joint at {speed:.2f} rad/s moves more than {READ_SHARE:.2f} of the abort limit "
                                f"({d.limit:.4f} rad): the joint states come too slowly for this move")
                read_at = now
                if now - sent_at > sub * 3 + 2.0:
                    raise Abort(f"{seg.name}: no progress {now - sent_at:.1f} s after waypoint {k} of {d.n} "
                                f"(at {s * 100:.0f} % of the move)")
        except BaseException:
            self.hold()
            raise

    def _watch_hold(self, step: Step) -> None:
        dev = max(abs(x - y) for x, y in zip(self.read(), step.seg.qb))
        if dev > step.hold_limit:
            raise Abort(f"{step.name}: a joint is {dev:.4f} rad off the posture it must hold during the chassis leg "
                        f"(limit {step.hold_limit:.4f})")

    def drive(self, step: Step) -> None:
        """The chassis legs of a step, the arms holding their posture."""
        try:
            for leg in step.legs:
                self.start_relative_move(leg)
                t0 = time.time()
                while not self._chassis_done(leg):
                    self._watch_hold(step)
                    if time.time() - t0 > rp.CHASSIS_TIMEOUT:
                        raise Abort(f"{leg.name}: relative_move did not finish within {rp.CHASSIS_TIMEOUT:.0f} s")
                    time.sleep(0.1)
        except BaseException:
            self.cancel_chassis()
            raise

    def combo(self, step: Step) -> float:
        """Start the chassis leg, drive the arms in step while it moves, then wait for the chassis. A split turn
        starts its next part when the current one has finished."""
        pending = list(step.legs)
        state = {"leg": pending.pop(0), "done": False, "t0": time.time()}

        def tick() -> None:
            if state["done"]:
                return
            if self._chassis_done(state["leg"]):
                if pending:
                    state["leg"] = pending.pop(0)
                    self.start_relative_move(state["leg"])
                    state["t0"] = time.time()
                else:
                    state["done"] = True
            elif time.time() - state["t0"] > rp.CHASSIS_TIMEOUT:
                raise Abort(f"{state['leg'].name}: relative_move did not finish within {rp.CHASSIS_TIMEOUT:.0f} s")

        try:
            self.start_relative_move(state["leg"])
            worst = self.move_in_step(step, tick)
            while not state["done"]:
                tick()
                self._watch_hold(step)
                time.sleep(0.1)
            return worst
        except BaseException:
            self.cancel_chassis()
            raise


def verify_no_gripper(g2: rp.G2, plan: ScoopPlan) -> None:
    """GDK cannot name a scoop; it can only contradict one by reporting a gripper."""
    models = g2.end_models()
    LOG.info("robot reports end effectors: %s", models or "(not exposed by this GDK)")
    if models:
        fitted = {k: v for k, v in models.items()
                  if v is not None and str(v).strip().lower() not in rp.NO_GRIPPER_REPORTS}
        if fitted or len(models) < 2:
            raise Abort(f"plan was made for {plan.tool} scoops bolted to both arm flanges (no gripper) but robot "
                        f"reports {models}; collision checks do not apply")


# ---- printing ------------------------------------------------------------------------------------------------------
def describe(step: Step) -> str:
    d = step.dense
    arm = (f"{d.duration:5.1f}s in {d.n} waypoints {d.spacing:.4f} rad apart, abort at {d.limit:.4f} rad "
           f"({d.norm})") if d else ""
    if step.kind == "arm":
        return f"[arms   ] -> {step.name:18s} {arm}: {step.seg.note}"
    dx, dy, dyaw = step.seg.rel
    leg = f"relative_move dx={dx:+.3f} m dy={dy:+.3f} m dyaw={math.degrees(dyaw):+6.1f} deg in {len(step.legs)} part(s)"
    if step.kind == "combo":
        return f"[combo  ] {step.name:21s} {leg}, arms meanwhile {arm}: {step.seg.note}"
    return f"[chassis] {step.name:21s} {leg}, arms hold within {step.hold_limit:.4f} rad: {step.seg.note}"


def bin_facts(plan: ScoopPlan) -> list[str]:
    """What the plan assumes about the bin and the dig, for the operator to compare with the real bin."""
    doc = plan.doc
    wc, lay, dig = doc.get("workcell", {}), doc.get("layout", {}), doc.get("dig", {})
    model = wc.get("model", {})
    cut, p, summ = model.get("BIN_CUTOUT", {}), dig.get("params", {}), dig.get("summary", {})
    out = [f"bin height {wc.get('bin_height_in')} in" + (f", footprint {model['SOURCE_BIN'].get('w')} x "
                                                         f"{model['SOURCE_BIN'].get('d')} in" if "SOURCE_BIN" in model else "")]
    out.append(f"cutout {cut.get('w')} in wide in the {cut.get('side')} wall, sill {cut.get('sill')} in above the floor"
               if cut.get("w") else "no cutout in the bin wall")
    out.append(f"product surface {lay.get('assumed', {}).get('product_surface_below_rim_m')} m below the rim")
    if p:
        out.append(f"dig: lip {p.get('depth', 0) * 1e3:.0f} mm under the surface, pushed {p.get('push', 0) * 1e3:.0f} mm, "
                   f"entry {p.get('entry_pitch_deg')} deg, exit {p.get('exit_pitch_deg')} deg; deepest lip "
                   f"{summ.get('deepest_lip_below_rim')} m below the rim, {summ.get('deepest_lip_above_floor')} m above "
                   "the bin floor")
    return out


WARNINGS = (
    "The plan's bin height, cutout, sill and product level are the model's: confirm each against the real bin "
    "before any move over the bin. A higher sill or product surface than planned is a collision.",
    "The lip depth holds for joints in step and an empty scoop. In the replay 1 kg in a scoop took it about "
    "20 mm deeper; out of step it goes much deeper (the runner aborts first).",
    "The chassis stop pose is not measured by the runner unless --pose-call is given; the arm moves at the bin "
    "and at the destination were checked only within 3 cm and 2 deg of the planned stop.",
    "Not checked by the runner: the pitch of a loaded scoop (spill), the ceiling above the unfold, people.",
)


def dry_run(plan: ScoopPlan, steps: list[Step], vmax: float) -> None:
    r, l = OPTIONS[plan.tool]
    LOG.info("DRY RUN: %s, %s (scoop %s on the right arm, %s on the left, no gripper), %s arm, layout measured: %s",
             plan.source.name, plan.tool, r, l, plan.expected_arm, plan.layout_measured)
    LOG.info("Speed %.2f rad/s (cap %.1f). Arm moves are sent as in-step waypoints and watched against the line.",
             vmax, rp.MAX_SPEED)
    if not steps:
        LOG.info("No step in this window.")
        return
    LOG.info("The robot must be on the posture where %s starts.", steps[0].phase)
    LOG.info("Phases (moves, arm time, waypoints, tightest abort limit, chassis legs):")
    groups: list[list[Step]] = []
    for s in steps:
        if groups and groups[-1][0].phase == s.phase:
            groups[-1].append(s)
        else:
            groups.append([s])
    for g in groups:
        ds = [s.dense for s in g if s.dense]
        legs = [s for s in g if s.legs]
        text = (f"{sum(d.duration for d in ds):6.1f} s, {sum(d.n for d in ds):4d} waypoints "
                f"{min(d.spacing for d in ds):.4f} to {max(d.spacing for d in ds):.4f} rad apart, "
                f"abort at {min(d.limit for d in ds):.4f} rad") if ds else "   arms hold"
        for s in legs:
            dx, dy, dyaw = s.seg.rel
            text += (f"; chassis dx={dx:+.3f} m dy={dy:+.3f} m dyaw={math.degrees(dyaw):+.1f} deg"
                     + (" with the arms moving" if s.kind == "combo" else ""))
        flags = " [in the bin]" if any(s.seg.dig for s in g) else ""
        LOG.info("  %-16s %2d move(s) %s%s", g[0].phase, len(g), text, flags)
    ds = [s.dense for s in steps if s.dense]
    LOG.info("arm motion ~%.0f s at %.2f rad/s in %d waypoints, plus %d chassis legs (%d with the arms moving)",
             sum(d.duration for d in ds), vmax, sum(d.n for d in ds), sum(1 for s in steps if s.legs),
             sum(1 for s in steps if s.kind == "combo"))
    tight = plan.doc["sync"].get("tightest", {})
    if tight:
        LOG.info("Tightest move of the plan: %s", {k: (v.get("rad"), v.get("move"), v.get("limited_by")) for k, v in tight.items()})
    if any(s.seg.dig for s in steps):
        LOG.info("The plan's bin and dig:")
        for line in bin_facts(plan):
            LOG.info("  %s", line)
    LOG.info("WARNINGS:")
    for wtext in WARNINGS:
        LOG.info("  - %s", wtext)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, required=True, help="a plan of plan_scoop.py")
    ap.add_argument("--scoops", choices=list(SCOOPS), help="the scoops on the robot: A, B, or AB (A right, B left)")
    ap.add_argument("--execute", action="store_true", help="move the real robot")
    ap.add_argument("--speed", type=float, default=DEFAULT_SPEED, help="peak joint speed, rad/s (refused above 0.5)")
    ap.add_argument("--replay-report", type=Path, help="replay.py's report of this plan (required with --execute)")
    ap.add_argument("--from", dest="start", metavar="PHASE", help="start at the first move of this phase")
    ap.add_argument("--until", metavar="PHASE", help="stop BEFORE the first move of this phase")
    ap.add_argument("--sequential", action="store_true", help="arms first, then chassis, on legs planned with both")
    ap.add_argument("--pose-call", metavar="Class.method",
                    help="GDK getter of the chassis pose (x, y, yaw), read after every chassis leg")
    ap.add_argument("--no-step", action="store_true", help="do not pause before each move")
    ap.add_argument("--i-have-run-this-before", action="store_true", help="required with --no-step")
    ap.add_argument("--confirm-arm", choices=["crs", "crsB"])
    ap.add_argument("--control-mode", type=int,
                    help="motion control mode (get_motion_control_status().mode) the robot must already be in")
    ap.add_argument("--accept-assumed-layout", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        plan = load_scoop_plan(args.plan)
        check_scoops(plan, args.scoops, needed=args.execute)
        vmax = check_speed(args.speed)
        if args.replay_report is not None:
            check_replay_report(args.replay_report, plan)
        elif args.execute:
            raise Abort("--execute needs --replay-report: the report of this plan's physics replay (replay.py), "
                        "made at 0.5 rad/s or less without the velocity feed-forward")
        steps = window(plan_steps(plan, vmax, args.sequential), args.start, args.until)
        if args.no_step and not args.i_have_run_this_before:
            raise Abort("--no-step needs --i-have-run-this-before (run step-by-step first)")
    except Abort as exc:
        LOG.error("ABORT: %s", exc)
        return 2
    if not args.execute:
        dry_run(plan, steps, vmax)
        return 0
    if not steps:
        LOG.error("ABORT: no step between --from and --until")
        return 2

    import agibot_gdk  # only available on the robot / GDK dev PC

    g2 = ScoopG2(agibot_gdk)
    try:
        g2.require_control_mode(args.control_mode)
        g2.check_ok()
        rp.verify_arm(g2, plan, args.confirm_arm)
        verify_no_gripper(g2, plan)
        if not plan.layout_measured and not args.accept_assumed_layout:
            raise Abort("plan was made with an ASSUMED layout (bin, destination, start pose); measure, re-plan, "
                        "or pass --accept-assumed-layout")
        first = steps[0]
        off = {n: round(x - y, 4) for n, x, y in zip(COMMANDED, g2.read(), first.seg.qa)
               if abs(x - y) > min(rp.START_TOL, first.seg.tol_all)}
        if off:
            raise Abort(f"the robot is not on the posture where {first.phase} starts (within "
                        f"{min(rp.START_TOL, first.seg.tol_all):.3f} rad, the plan's bound for that move): {off}. "
                        "There is no checked way there from another posture")
        pose = PoseSource(agibot_gdk, args.pose_call) if args.pose_call else None
        chassis = any(s.legs for s in steps)
        if pose is not None and chassis:
            pose.anchor = (pose.read(), first.seg.base_a)
            LOG.info("chassis pose source: %s (now %s); taken as the place where %s starts", pose.call,
                     tuple(round(v, 3) for v in pose.anchor[0]), first.phase)
        elif chassis:
            LOG.info("chassis pose source: NONE. After every chassis leg the run stops for the operator to check "
                     "the stop against a floor mark (%s).", POSE_PHRASE)
        if any(s.seg.dig for s in steps):
            LOG.info("This run goes into the bin. The plan assumes:")
            for line in bin_facts(plan):
                LOG.info("  %s", line)
            rp._require(input(f"Compare each line with the real bin (tape measure). Type {BIN_PHRASE}: "), BIN_PHRASE)
        rp._require(input(f"A move cannot be cancelled from software once sent. Keep a hand on the hardware "
                          f"E-STOP and type {rp.ESTOP_PHRASE}: "), rp.ESTOP_PHRASE)
        if chassis:
            rp._require(input(f"Chassis legs follow. Confirm the robot was relocalized on the G02 Pad and stands "
                              f"where {first.phase} starts in the plan; type RELOCALIZED: "), "RELOCALIZED")
        g2.settle(first)
        plunged, worst = False, 0.0
        for s in steps:
            LOG.info(describe(s))
            if s.phase == "PLUNGE" and not plunged:
                rp._require(input(f"  The next move is the FIRST PLUNGE into the product. Type {DIG_PHRASE}: "),
                            DIG_PHRASE)
                plunged = True
            elif not args.no_step:
                input("  Enter = send this step (E-STOP to stop it), Ctrl-C = abort before sending ")
            g2.check_ok()
            if s.kind == "arm":
                dev = g2.move_in_step(s)
            elif s.kind == "combo":
                dev = g2.combo(s)
            else:
                g2.drive(s)
                dev = None
            if dev is not None:
                worst = max(worst, dev / s.dense.limit)
                LOG.info("  largest deviation from the line %.4f rad (%.0f %% of the abort limit)", dev,
                         100 * dev / s.dense.limit)
            if s.legs:
                check_pose(s, pose)
        LOG.info("done; the largest deviation of the run was %.0f %% of its abort limit", 100 * worst)
        return 0
    except KeyboardInterrupt:
        LOG.warning("aborted by operator: if a move was running, the arms were asked to hold and the chassis leg "
                    "was cancelled; nothing further is sent")
        return 130
    except Abort as exc:
        LOG.error("ABORT: %s", exc)
        return 2
    finally:
        g2.close()


if __name__ == "__main__":
    sys.exit(main())
