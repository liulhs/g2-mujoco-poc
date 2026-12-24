"""Run a scoop cycle plan of plan_scoop.py (Rev F2 scoops bolted to both arm flanges) on a real G2 via GDK.

It shares the GDK wrapper, the chassis legs and the gates of run_poc_gdk.py, and sends no gripper command at
all. It has not run on a robot. Default is a DRY RUN that prints the phases; real motion needs --execute.

    python run_scoop_gdk.py --plan ../out/scoop_plan_revf2_a_bin30.json --scoops A                  # dry run
    python run_scoop_gdk.py --plan ... --scoops A --execute --control-mode <N> \\
        --replay-report ../out/replay_report_scoop_plan_revf2_a_bin30.json --until DRIVE_TO_BIN      # real robot

Why a runner of its own: the clearances of a scoop plan hold only while the joints move IN STEP (all at the
same fraction of a move). With another timing the scoops meet each other in the unfold and a forearm meets
the cutout sill. So:

- The plan states per move how far the joints may leave the in-step line (segments[].sync.rows, from
  sim/sync_margin.py): rows of weights, one per joint. The joints are inside the bound while
  sum(w_i * |deviation_i|) <= 1 for every row, and no joint is more than JOINT_CAP off. A joint counts by what it
  does to the parts that are near, so a steady servo error of a few mrad on every joint fits where one sum over
  all joints would not. The bound holds with the chassis anywhere inside the pose error the plan accepts for the
  stop (sync.stop_pose_error; smaller than 3 cm and 2 deg at stops where a move is tight). "Measure" below is the
  largest row sum: 1 on the bound.
- Every arm move is sent as dense waypoints on the in-step line (SPACING_SHARE of the bound apart) with speeds
  in exact proportion, one per waypoint time. A waypoint is sent only while the measured joints are within
  SEND_SHARE of it (measure): joints that run freely toward a target on the line, each at its own pace, stay
  within that of the line. A robot that lags is waited for.
- While a move runs, the measured joints are compared with the line (its nearest point, so timing does not
  count); above ABORT_SHARE of the bound the run aborts. A move is slowed so that between two joint state reads
  (up to STATE_PERIOD apart) the joints travel at most READ_SHARE of the bound; reads farther apart abort.
- A move is done when the joints have stayed on its end posture for DWELL, within ARRIVE_SHARE of the bound of
  this move and of the next step.
- A waypoint with hold_s (the end of a tip): after the move the arms rest on its end posture for that long,
  watched against the move's bound, before the next step is offered. More than MAX_HOLD is refused.
- During a chassis leg the arms must hold their posture within ABORT_SHARE of the leg's bound; this is checked
  before the leg starts, too.
- Every joint reading is checked: a missing joint, a value that is not a finite number, or a read that raises
  aborts at once.
- Any abort, Ctrl-C, end of input at a prompt or unexpected error: the arms are asked to hold where they are
  measured (the last good reading if a new one fails), the chassis task is cancelled, one message says which
  move, where, and what was done. There is no recovery path: the operator takes over.
- Refused: a plan without these bounds, with bounds that are not finite or looser than the caps, a plan whose
  waypoints or bounds were changed after planning (sync.plan_sha256), a plan with smooth timing (plan_scoop.py
  --fast: rounded corners) or with a move faster than the others, a replay report that is not of this very plan
  (same hash), was made above 0.5 rad/s, with the velocity feed-forward or with smooth timing, or does not say;
  and --speed above 0.5.

A FLOWING plan (plan_scoop.py --flow: one motion through the waypoints on rounded corners, the arms moving while
the chassis drives) is driven in another way, on the fake robot and in a dry run only: --execute on such a plan is
REFUSED until the questions in FLOW_QUESTIONS are answered on the robot (FLOW_ANSWERED; no flag opens it).
- The commanded posture is the plan's own, FlowPath.at_s(s(tau)) (flow_path.py: sim/flow.py without numpy), sent
  every FLOW_PERIOD as the target. tau runs at a time scale r <= 1 in place of
  the plan's time: path and chassis coupling are functions of s, so everything the plan checked holds at any r.
  --speed sets the largest r (speed / the plan's joint speed limit). r is lowered while the joints use much of
  the bound or lag so far along the path that the next rounded corner would take them there, and changes only
  as fast as the plan's joint acceleration limits allow (rdot_bounds); nothing waits for "arrived" inside a run.
  The chassis is NOT on this time scale: every chassis leg is one relative_move, as for other plans, with the
  controller's own speed profile.
- What is sent is the state of the time law itself: the target is integrated under the caps, ramps and limits
  and never extrapolated, so the sent targets, not only an internal command, keep the acceleration limits and
  come to rest exactly on a stop; the command the joints are watched against is that target FLOW_LEAD earlier.
  After a request that came too late the law starts again from rest on the last target (it does not jump).
- The measured joints are compared with the line of the move the command is on and of the moves it was on up to
  FLOW_TRAIL ago; inside a rounded corner the neighbouring move's line counts too, and the smaller measure is
  taken. The corner itself uses up to 0.2 of the bound and nothing is subtracted for it. Above ABORT_SHARE: abort.
- An abort brakes ALONG the planned path (the largest deceleration inside the acceleration limits) and cancels
  the chassis task at once. Once a flowing run has sent a request, every way out of it (abort, Ctrl-C, error; in
  motion or at rest, in a hold, at a pose check, between two runs) ends with ONE hold at the last target on the
  planned path, never at a joint reading: nobody can tell whether a reading after a flowing motion is fresh, and
  a stale one is behind the arms and out of step. The message says how far the last reading is from that target.
  Before the first flowing request the abort is the one of other plans.
- --flow mixed (the default, the first mode meant for a robot): the motion rests at every stop of the plan, and at
  the chassis stops before arm work (the bin, the hopper), where the stop pose is confirmed as for other plans
  (POSE-OK, or --pose-call) and DIG is typed before the run that plunges. --execute needs --pose-call in this
  mode too: the chassis stops at the leg ends INSIDE a run are not rested on, so the operator cannot confirm
  them, and without a pose source they would lose the confirmation every stop of other plans has; with it they
  are read and a stop outside the accepted error aborts. The dry run works without it, and so do the fake-robot
  tests (FLOW_UNREAD_STOPS). Every chassis leg is one relative_move
  as before; the arms may pass the end of a leg only when it has finished (they brake to rest there along the
  path while it has not), so arms and chassis are only ever combined inside one move, which is what its bound
  covers.
- --flow full: no rest at the stations. It needs --pose-call: the pose is read every period and gives where the
  chassis is on its leg. Between two legs the arms pass as in mixed mode, when the first leg has finished (the
  next relative_move cannot start before that); how far arms and
  chassis are apart across a waypoint is measured in seconds of plan time, r is lowered while the chassis is
  behind, and the run aborts above FLOW_LAG_ABORT of the 0.2 s. A chassis off the line of its leg by more than the
  accepted pose error aborts. The stop pose of a station is read when its leg ends, and the arms brake to rest
  before the station while it has not been read inside the accepted error. Without --pose-call it is refused.
- Before the start: a move whose bound is under a steady error of FLOW_STEADY on every joint is refused by name;
  the joint error measured at rest on the first posture is laid on every move of the run with its corner, and a
  move it would take above FLOW_START_SHARE is refused by name.
- --from and --until cut a flowing plan only where the run rests.

Gates on --execute, besides those of run_poc_gdk.py (all_ok, layout measured or --accept-assumed-layout, arm
type, control mode, ESTOP-READY, RELOCALIZED):
- --scoops A, B or AB (AB: A on the right arm, B on the left) must name the plan's scoops, checked by eye
  on the robot; a gripper reported by GDK on either arm refuses the plan;
- --camera none, forearm or flange must name what the plan was made with (its `camera` field; a plan without
  the field was made without the camera plate: none), checked by eye on the robot. flange is the camera plate
  stacked between the arm flange and the scoop adapter: it puts the scoop one plate thickness further out, so
  a plan made without it digs that much too deep on a robot that has it;
- --replay-report: the replay of this plan, without contact, at 0.5 rad/s or less;
- the joints must be on the plan's first posture within the first move's bound; they are then brought onto it;
- the place the robot must stand on is printed (the plan's start place in the layout frame, see FRAME, and the
  accepted error). A plan records it (layout.stations_in_deg.start); one that does not, or whose record is not
  the chassis pose of its first waypoint, is refused. When it is not the default start place of plan_scoop.py
  (a plan made with START_POSE_IN), the operator types the plan's START PLACE (x and y in inches, heading in degrees) before
  anything is sent; no flag skips that. The runner cannot measure the place;
- a plan that digs: the operator confirms the plan's bin height, cutout, sill and product level against the
  real bin (BIN-CHECKED), and types DIG before the first plunge;
- after every chassis leg the stop pose is checked against the pose error the plan accepts for that stop. The
  runner has NO confirmed pose source: by default it stops and asks the operator (POSE-OK). --pose-call
  Class.method names a GDK getter once one has been read on the robot; outside the accepted error the runner
  stops and asks.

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
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import run_poc_gdk as rp
from flow_path import FlowPath, smoothstep_inv
from plan_hash import plan_hash
from run_poc_gdk import COMMANDED, Abort

LOG = logging.getLogger("g2_scoop")

SCOOPS = {"A": "revf2_a", "B": "revf2_b", "AB": "revf2_ab"}                 # what the operator states -> G2_TOOL
OPTIONS = {"revf2_a": ("A", "A"), "revf2_b": ("B", "B"), "revf2_ab": ("A", "B")}   # tool -> (right, left)
# The camera option a plan was made with (its "camera" field; none when it has no such field) and what the
# operator states with --camera. flange: the camera plate stacked between the arm flange and the scoop adapter.
CAMERAS = {"none": "no camera mount", "forearm": "the camera on a bracket clamped to each forearm",
           "flange": "the camera plate stacked between each arm flange and its scoop adapter"}
SYNC_VERSION = 2
# The wrist roll (arm joint 7) that keeps the stacked camera mount off its own arm: the bound of ik.py for a flange
# plan. The runner's own number: a plan cannot widen it, and there is no option that does.
FLANGE_J7_MAX = math.radians(72.0)
FLANGE_J4_MIN = math.radians(-114.0)       # the elbow (arm joint 4) down to which that wrist bound was measured
WRIST_TOL = 1e-4               # rad, the plan's joints are rounded
DEFAULT_SPEED = 0.15       # rad/s
JOINT_CAP = 0.05           # rad: no joint may be farther off the line than this, whatever the plan's rows say
ALL_CAP = 0.03             # rad: a plan whose rows would let every joint be farther off than this is refused
MAX_ROWS = 64              # rows per move the runner accepts
# shares of the plan's bound (measure 1):
ABORT_SHARE = 0.8          # abort above this
SEND_SHARE = 0.8           # a waypoint is sent only while the measured joints are within this of it
SPACING_SHARE = 0.1        # one waypoint spacing
READ_SHARE = 0.1           # the most the joints may travel along the line between two state reads
ARRIVE_SHARE = 0.7         # on the end posture (of this move and by the next step's bound) within this: done
MAX_SPACING = 0.02         # rad of the fastest joint between two waypoints, whatever the plan allows
MIN_SPACING = 0.0005       # rad: a move that needs finer waypoints than this is refused (re-plan with more room)
POLL = 0.01                # s between joint state reads during a move
STATE_PERIOD = 0.02        # s, the longest gap between two joint state reads the speed of a move is sized for
STILL = 1e-4               # rad: a joint that travels less than this in a move counts as not moving
REST_SHARE = 0.05          # of the bound: the most the joints may move during DWELL to count as arrived
STILL_SPEED = 0.01         # rad/s sent for such a joint (as run_poc_gdk.py); moving joints get exact proportion
HOLD_SPEED = 0.05          # rad/s in the hold request of an abort
SETTLE_TIMEOUT = 5.0       # s
FROZEN = 0.3               # s: joint readings that do not change at all for this long, in a move under way, abort
DWELL = 0.1                # s the joints are watched on the end posture of a move before it counts as done
MAX_HOLD = 10.0            # s, the longest rest on a waypoint a plan may ask for (hold_s)
POSE_ERROR_M = 0.03        # the largest chassis pose error a plan may accept at a stop (plan_scoop.py's budget)
POSE_ERROR_DEG = 2.0
REPLAY_TRACKING = 0.05     # rad, replay.py's own limits for REPLAY_OK
REPLAY_PEAK_SLACK = 1.05   # a flowing plan's replayed speeds and accelerations may pass its limits by this (servo overshoot)
# ---- a flowing plan (timing.flow) ----
FLOW_PERIOD = 0.02         # s between two requests of the stream (and two joint state reads)
FLOW_LEAD = 0.04           # s of plan time the target is ahead of the command: one lost request leaves a target
FLOW_TRAIL = 0.2           # s of plan time: the measured joints may be on a move the command was on this long ago
FLOW_SLOW_SHARE = 0.6      # of the bound: above it the time scale is lowered, down to FLOW_MIN_RATE at ABORT_SHARE
FLOW_MIN_RATE = 0.1
FLOW_RAMP_UP = 2.0         # 1/s: the time scale rises and falls no faster than this (and than the plan's
FLOW_RAMP_DOWN = 2.0       # acceleration limits allow); a stop at a waypoint and an abort use all the limits allow
FLOW_LATE_ROW = 5          # requests in a row that came after the target of the one before ran out: abort
FLOW_LATE_MANY, FLOW_LATE_WINDOW = 10, 50      # ... or this many of the last so many requests of a run
FLOW_SNAP = 1e-4           # s of plan time before a stop inside which the command is put on the stop (a small step)
FLOW_SUB = 0.004           # s: the time scale is integrated in steps no longer than this
FLOW_READ_GAP = 0.05       # s at the plan's own speed between two joint state reads; more aborts
FLOW_DEAD = 0.003          # rad of path: joints this near the command count as not lagging
FLOW_ALONG_SHARE = 0.5     # of the accepted pose error: a chassis this near the command along its leg is not lagging
FLOW_LAG_SLOW, FLOW_LAG_STOP, FLOW_LAG_ABORT = 0.4, 0.7, 0.8     # shares of the lag the plan was checked for
FLOW_STEADY = 0.003        # rad on every joint: a move whose bound is under this is refused before the start
FLOW_TIGHT_SHARE = 0.6     # a move that such an error takes above this is named before the start (the planner's share)
FLOW_START_SHARE = 0.75    # the error measured at rest at the start, laid on a move with its corner, must stay under this
FLOW_BRAKE_TIMEOUT = 5.0   # s
FLOW_CORNER_SHARE = 0.2    # the most of a move's bound a rounded corner may use by itself (plan_scoop.py's ROUND_SHARE)
FLOW_LOOK = 0.3            # s: the motion is slowed for the use of the bound this far ahead at the rate it grows
FLOW_NOISE = 0.001         # rad: a joint this little behind the command gets no extra velocity
FLOW_CATCH = 0.1           # s: a joint's error behind the command is smoothed over this before it adds to its velocity
# What is not known about the real controller and decides whether a flowing plan can be driven this way. Real
# execution of a flowing plan is refused while one of them is not in FLOW_ANSWERED. No argument changes that: an
# answer is written here, with the test that measured it, by whoever read it on the robot.
FLOW_QUESTIONS = {
    "pass-through": "does joint_control_request with a position and a velocity pass THROUGH the target at that "
                    "velocity when the next request arrives in time, or does the arm slow down to every target "
                    "(then a stream stutters and a trajectory or servo interface is needed)",
    "chassis with a joint stream": "can relative_move run while joint requests arrive every 20 ms, and how does "
                                   "its own speed profile compare with the plan's chassis limits",
    "pose source rate": "which GDK call gives the chassis pose, in which frame and unit, how exact, and how often "
                        "(full flow reads it every 20 ms)",
    "coast after a cancel": "how far and how long do the chassis after cancel_task and the arms after the last "
                            "request coast (the abort brakes the arms along the path and cancels the chassis)",
}
FLOW_ANSWERED: frozenset = frozenset()
FLOW_UNREAD_STOPS = False  # True (fake-robot tests only): --execute of a flowing plan without --pose-call
REPLAY_SLACK = 0.005       # m
BIN_PHRASE, DIG_PHRASE, POSE_PHRASE, RECHECK = "BIN-CHECKED", "DIG", "POSE-OK", "RECHECK"
START_OFFSET = "START OFFSET"
START_PLACE = "START PLACE"
IN = 0.0254                                    # m per inch: the layout's unit
DEFAULT_START_IN = (84.0, 60.0, 90.0)          # plan_scoop.py's start place without START_POSE_IN (in, in, deg)
PLACE_TOL = (0.02, 0.05)                       # in, deg: a recorded place and a chassis pose of the plan are the same
FRAME = ("layout drawing G1-LAY-001: x and y are inches from the lower-left inside corner of the room, x to the right "
         "and y up on the drawing; the place is the chassis centre (the model's base_link); heading 0 deg faces +x, "
         "90 deg faces +y")
NEXT = ("Next: keep clear until the robot stands still (hardware E-STOP if it does not). The runner has no way "
        "back from here: check the robot and the workcell by eye, move it by hand or with the vendor tools, and "
        "start again only from a posture and place where a phase of the plan starts (--from PHASE).")

Rows = tuple[tuple[float, ...], ...]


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
    rows: Rows                                  # the plan's bound: weights per COMMANDED joint, 1/rad
    stop_error: tuple[float, float]             # m, deg: chassis pose error the plan accepts at this move's stop
    scale: float = 1.0                          # speed of this move against --speed (1 or less)
    dig: bool = False
    carries: bool = False                       # a scoop is loaded or in the product
    at_bound: tuple[float, float] | None = None   # deg of scoop pitch, m of lip height: the most at the bound
    hold: float = 0.0                           # s the arms rest on the end posture before the next move (end of a tip)

    @property
    def phase(self) -> str:
        return self.name.split("~")[0]

    @property
    def allows(self) -> tuple[float, float]:
        """rad off the line at the abort limit: on every joint at once, on the most critical joint alone."""
        return (min(ABORT_SHARE / max(sum(w) for w in self.rows), ABORT_SHARE * JOINT_CAP),
                min(ABORT_SHARE / max(max(w) for w in self.rows), ABORT_SHARE * JOINT_CAP))


@dataclass(frozen=True)
class Dense:
    """How one arm move is sent."""
    n: int                     # waypoints
    spacing: float             # rad of the fastest joint between two waypoints
    duration: float            # s at the commanded speed
    velocities: tuple[float, ...]
    travel: float              # measure of the whole move (1 = the bound)


@dataclass(frozen=True)
class Step:
    seg: Seg
    kind: str                                   # "arm", "drive" or "combo"
    dense: Dense | None = None
    legs: tuple[rp.Step, ...] = ()
    number: int = 0                             # 1.. in the whole plan
    next_rows: Rows = ()                        # the bound of the step after this one in the run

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
    sha: str
    start_error: tuple[float, float]
    start_in: tuple[float, float, float] = DEFAULT_START_IN     # where the plan starts (in, in, deg), see FRAME
    flow: FlowPath | None = None                                # a flowing plan's motion (timing.flow)

    @property
    def camera(self) -> str:
        """The camera option the plan was made with; a plan that does not say was made without the plate."""
        return self.doc.get("camera", "none")

    @property
    def digs(self) -> bool:
        return any(s.dig for s in self.segs)


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _pose_error(name: str, v: Any) -> tuple[float, float]:
    if not (isinstance(v, dict) and _finite(v.get("m")) and _finite(v.get("deg"))
            and 0 < v["m"] <= POSE_ERROR_M + 1e-9 and 0 < v["deg"] <= POSE_ERROR_DEG + 1e-9):
        raise Abort(f"{name}: the chassis pose error the plan accepts here is {v!r}; it must be above 0 and at most "
                    f"{POSE_ERROR_M * 100:.0f} cm and {POSE_ERROR_DEG:.0f} deg, the planner's budget")
    return float(v["m"]), float(v["deg"])


def _turn(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def _place_in(base: tuple[float, float, float]) -> tuple[float, float, float]:
    """A chassis pose of the plan (m, m, rad) as a place of the layout (in, in, deg)."""
    return base[0] / IN, base[1] / IN, math.degrees(base[2])


def _place(v: tuple[float, float, float]) -> str:
    return (f"x {v[0]:g} in, y {v[1]:g} in ({v[0] * IN:.3f} m, {v[1] * IN:.3f} m), heading {v[2]:g} deg")


def _start_place(name: str, doc: dict) -> tuple[float, float, float]:
    """The start place the plan records, refused unless it is the chassis pose of the plan's first waypoint."""
    stations = (doc.get("layout") or {}).get("stations_in_deg")
    v = stations.get("start") if isinstance(stations, dict) else None
    if not (isinstance(v, (list, tuple)) and len(v) == 3 and all(_finite(x) for x in v)):
        raise Abort(f"{name} does not record where the robot must stand at the start (layout.stations_in_deg.start "
                    f"is {v!r}, needs x in, y in, heading deg): the operator could not be told the place. Plan it "
                    "again with the present plan_scoop.py")
    start = (float(v[0]), float(v[1]), float(v[2]))
    j = doc["waypoints"][0]["joints"]
    first = _place_in((j["base_x"], j["base_y"], j["base_yaw"]))
    if (math.hypot(start[0] - first[0], start[1] - first[1]) > PLACE_TOL[0]
            or abs(_turn(start[2] - first[2])) > PLACE_TOL[1]):
        raise Abort(f"{name}: the start place it records ({_place(start)}) is not the chassis pose of its first "
                    f"waypoint {doc['waypoints'][0].get('name')} ({_place(first)}). Which of the two the robot must "
                    "stand on is not known; plan it again")
    return start


def off_default(start: tuple[float, float, float]) -> tuple[float, float] | None:
    """(m, deg) from the default start place, None when the plan starts on it."""
    d = math.hypot(start[0] - DEFAULT_START_IN[0], start[1] - DEFAULT_START_IN[1])
    turn = abs(_turn(start[2] - DEFAULT_START_IN[2]))
    return None if d <= PLACE_TOL[0] and turn <= PLACE_TOL[1] else (d * IN, turn)


def start_place(plan: ScoopPlan, every: list[Step], first: Step) -> list[str]:
    """Where the robot must stand: the plan's start place, how far that is from the default one, the place where
    this run starts when it starts later in the plan, and the error the plan accepts there."""
    acc = start_error(plan, every, first)
    out = [f"Places are in the frame of the {FRAME}.",
           f"The plan starts at {_place(plan.start_in)}."]
    off = off_default(plan.start_in)
    if off is not None:
        out.append(f"NOT the default mark: the default start place is {_place(DEFAULT_START_IN)}; this plan's is "
                   f"{off[0] * 100:.2f} cm from it" + (f" and turned {off[1]:g} deg" if off[1] > PLACE_TOL[1] else "")
                   + ". A robot on the default mark is outside what this plan was checked for.")
    if first.number != 1:
        out.append(f"This run starts at {first.phase}, later in the plan: the chassis must stand at "
                   f"{_place(_place_in(first.seg.base_a))}.")
    out.append(f"Accepted there: within {acc[0] * 100:g} cm and {acc[1]:g} deg. The runner cannot measure where the "
               "robot stands: the operator checks it against a floor mark laid out for THIS plan.")
    return out


def stations(plan: ScoopPlan) -> list[str]:
    """The stations the plan records after the start, in the layout frame."""
    rec = (plan.doc.get("layout") or {}).get("stations_in_deg") or {}
    return [f"{name}: {_place((float(v[0]), float(v[1]), float(v[2])))}" for name, v in rec.items()
            if name != "start" and isinstance(v, (list, tuple)) and len(v) == 3 and all(_finite(x) for x in v)]


def confirm_start_place(plan: ScoopPlan) -> None:
    """A plan that does not start on the default mark (place or heading): the operator types its start place, x and
    y in inches and the heading in degrees. Three finite numbers that are the plan's, or the run ends; nothing
    skips this."""
    if off_default(plan.start_in) is None:
        return
    x, y, deg = plan.start_in
    answer = input(f"This plan does NOT start on the default mark. The runner cannot measure where the robot stands. "
                   f"Check that the floor marks in use are the ones of this plan and type the {START_PLACE} of the "
                   f"plan as x and y in inches and the heading in degrees, as printed above (anything else aborts): ")
    try:
        typed = [float(t) for t in answer.replace(",", " ").split()]
    except ValueError:
        typed = []
    same = (len(typed) == 3 and all(math.isfinite(v) for v in typed)
            and abs(typed[0] - x) <= PLACE_TOL[0] and abs(typed[1] - y) <= PLACE_TOL[0]
            and abs(_turn(typed[2] - deg)) <= PLACE_TOL[1])            # written so that a NaN can only fail
    if not same:
        raise Abort(f"the {START_PLACE} typed ({answer.strip()!r}) is not the plan's x {x:g} in, y {y:g} in, "
                    f"heading {deg:g} deg; nothing was sent")


def _rows(name: str, sync: dict) -> Rows:
    """The bound of one move from the plan, refused unless it is usable and inside the runner's caps."""
    if sync.get("rows") is None:
        if "all_joints_rad" in sync:
            raise Abort(f"{name}: this plan has the earlier kind of in-step tolerance; plan it again with the "
                        "present plan_scoop.py")
        raise Abort(f"{name}: the plan gives no in-step bound for this move ({sync.get('blocked') or 'none stated'}); "
                    "it leaves no room for any joint deviation. Plan it with more clearance")
    rows = sync["rows"]
    if not (isinstance(rows, list) and 1 <= len(rows) <= MAX_ROWS):
        raise Abort(f"{name}: the plan's in-step bound must be 1 to {MAX_ROWS} rows")
    for w in rows:
        if not (isinstance(w, list) and len(w) == len(COMMANDED)):
            raise Abort(f"{name}: a row of the plan's in-step bound does not have one weight per joint")
        if not all(_finite(x) and x >= 0 for x in w):
            raise Abort(f"{name}: the plan's in-step bound has a weight that is not a finite number of 0 or more")
    least = 1.0 / (len(COMMANDED) * ALL_CAP) - 1e-6
    if not any(all(x >= least for x in w) for w in rows):
        raise Abort(f"{name}: the plan's in-step bound has no row that weighs every joint (each at least "
                    f"{least:.3f} per rad): it would let joints be more than {ALL_CAP} rad off the line together, "
                    "above the cap; no plan of plan_scoop.py says that")
    return tuple(tuple(float(x) for x in w) for w in rows)


def load_scoop_plan(path: Path) -> ScoopPlan:
    doc = json.loads(path.read_text())
    if not isinstance(doc, dict) or not doc.get("all_ok"):
        raise Abort(f"{path.name} is not marked all_ok by the simulator; refusing to run it")
    if doc.get("expected_arm") not in ("crs", "crsB"):
        raise Abort(f"{path.name} does not say which arm (crs/crsB) it was planned for")
    tool = doc.get("expected_end_effector")
    if tool not in OPTIONS:
        raise Abort(f"{path.name} was made for {tool!r}: this runner takes plans of plan_scoop.py for "
                    f"{sorted(OPTIONS)} only (run_poc_gdk.py runs the Omnipicker plan)")
    if doc.get("camera", "none") not in CAMERAS:
        raise Abort(f"{path.name} names a camera option this runner does not know ({doc.get('camera')!r}; it knows "
                    f"{', '.join(CAMERAS)}): where its scoops sit on the flange is not known")
    plate = doc.get("camera_plate_m")
    if doc.get("camera", "none") == "flange":
        if not _finite(plate) or plate <= 0:
            raise Abort(f"{path.name} was made with the camera plate on the flange but does not say how thick the "
                        f"plate is (camera_plate_m {plate!r}, needs a length above 0): how far out its scoops sit "
                        "is not known. Plan it again with the present plan_scoop.py")
    elif "camera_plate_m" in doc:
        raise Abort(f"{path.name} carries a camera plate thickness (camera_plate_m {plate!r}) but was made with "
                    f"camera {doc.get('camera', 'none')!r}, which has no plate: the two do not belong together, so "
                    "where its scoops sit on the flange is not known")
    fitted = tuple((doc.get("tools") or {}).get(s, {}).get("option") for s in "rl")
    if fitted != OPTIONS[tool]:
        raise Abort(f"{path.name}: its tools block says right {fitted[0]}, left {fitted[1]}, which is not {tool}")
    timing = doc.get("timing")
    if timing is not None and not isinstance(timing, dict):
        raise Abort(f"{path.name}: its timing block is not one the runner can read")
    flowing = (timing or {}).get("flow") is not None
    if (timing or {}).get("smooth") and not flowing:
        raise Abort(f"{path.name} was planned with smooth timing (plan_scoop.py --fast): its runs of waypoints are "
                    "meant to be driven as one move with rounded corners, which this runner cannot reproduce. "
                    "Plan without --fast")
    top = doc.get("sync")
    if not isinstance(top, dict):
        raise Abort(f"{path.name} does not state how far the joints may leave the in-step line (no sync block): "
                    "its clearances hold only in step, so plan it again with the present plan_scoop.py")
    if top.get("version") != SYNC_VERSION or top.get("joints") != COMMANDED:
        raise Abort(f"{path.name}: its in-step bounds are of another kind (version {top.get('version')!r}) or for "
                    "other joints than the runner commands; plan it again with the present plan_scoop.py")
    sha = plan_hash(doc)
    if top.get("plan_sha256") != sha:
        raise Abort(f"{path.name}: its waypoints or in-step bounds are not the ones the planner wrote (the plan's "
                    "sync.plan_sha256 does not match them). A plan edited by hand has clearances nobody checked; "
                    "plan it again")
    wps, segments = doc["waypoints"], doc.get("segments", [])
    if len(segments) != len(wps) - 1:
        raise Abort(f"{path.name}: {len(wps)} waypoints but {len(segments)} segments")
    for w in wps:
        missing = [n for n in COMMANDED + ["base_x", "base_y", "base_yaw"] if not _finite(w["joints"].get(n))]
        if missing:
            raise Abort(f"waypoint {w['name']} lacks joints {missing} (or they are not finite numbers)")
    _check_wrist(path.name, doc)
    start_in = _start_place(path.name, doc)
    flow = _flow(path.name, doc) if flowing else None
    segs = []
    for a, b, sg in zip(wps[:-1], wps[1:], segments):
        name = b["name"]
        if (sg.get("frm"), sg.get("to")) != (a["name"], name):
            raise Abort(f"{path.name}: segment {sg.get('frm')} -> {sg.get('to')} is not {a['name']} -> {name}")
        sync = sg.get("sync")
        if not isinstance(sync, dict):
            raise Abort(f"{name}: the plan gives no in-step bound for this move")
        rows = _rows(name, sync)
        stop_error = _pose_error(name, sync.get("stop_pose_error"))
        ab = sync.get("at_bound")
        if ab is not None and not (isinstance(ab, dict) and _finite(ab.get("pitch_deg")) and _finite(ab.get("lip_m"))):
            raise Abort(f"{name}: at_bound of the plan is not two finite numbers")
        scale = b.get("speed_scale", 1.0)
        if not (_finite(scale) and 0 < scale <= 1):
            raise Abort(f"{name}: speed_scale {scale} asks for a move faster than the plan's speed (or none); "
                        "the runner only slows moves down")
        qa, qb = (tuple(float(w["joints"][n]) for n in COMMANDED) for w in (a, b))
        moves = any(abs(y - x) > STILL for x, y in zip(qa, qb))
        hold = b.get("hold_s", 0.0)
        if not (_finite(hold) and 0 <= hold <= MAX_HOLD):
            raise Abort(f"{name}: hold_s {hold!r} is not a rest of 0 to {MAX_HOLD:g} s")
        if hold > 0 and (b.get("kind") == "drive" or not moves):
            raise Abort(f"{name}: a rest (hold_s) on a waypoint that no arm move ends at; the runner rests only "
                        "after an arm move")
        rel = None
        if b.get("kind") == "drive":
            if "relative_move" not in b:
                raise Abort(f"drive waypoint {name} has no relative_move")
            r = b["relative_move"]
            rel = (float(r["dx_m"]), float(r["dy_m"]), float(r["dyaw_rad"]))
            if not all(math.isfinite(v) for v in rel):
                raise Abort(f"drive waypoint {name}: relative_move is not finite")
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
        segs.append(Seg(name, b.get("note", ""), kind, qa, qb, base[0], base[1], rel, rows, stop_error, float(scale),
                        bool(a.get("dig") or b.get("dig")),
                        bool(a.get("dig") or b.get("dig") or a.get("loaded") or b.get("loaded")),
                        None if ab is None else (float(ab["pitch_deg"]), float(ab["lip_m"])), float(hold)))
    if flow is not None:
        for k, sg in enumerate(segs):
            share = max(measure(sg.rows, flow.corner_off(j)) for j in (k, k + 1))
            if share > FLOW_CORNER_SHARE + 0.005:
                raise Abort(f"{path.name}: the rounded corners of {wps[k]['name']} -> {sg.name} use {share:.2f} of that "
                            f"move's bound by themselves; the planner rounds a corner inside {FLOW_CORNER_SHARE:g} of it, "
                            "and the runner's limits count on that. Plan it again")
        for k, w in enumerate(wps):
            if abs(flow.hold(k) - float(w.get("hold_s", 0.0) or 0.0)) > 1e-9:
                raise Abort(f"{path.name}: the rest on {w['name']} (hold_s {w.get('hold_s', 0.0)!r}) is not the one of "
                            f"its flowing motion ({flow.hold(k):g} s); plan it again")
    return ScoopPlan(doc, segs, doc["expected_arm"], tool, bool(doc.get("layout", {}).get("measured")), path, sha,
                     _pose_error("the start", top.get("start_pose_error")), start_in, flow)


def _flow(name: str, doc: dict) -> FlowPath:
    """The motion of a flowing plan, refused unless the runner can rebuild it exactly as sim/flow.py drives it and
    it stays inside its own limits and the runner's speed cap."""
    try:
        flow = FlowPath(doc, COMMANDED)
        peaks = flow.peaks()
    except (ValueError, KeyError, TypeError, IndexError, ZeroDivisionError) as exc:
        raise Abort(f"{name} is one flowing motion (plan_scoop.py --flow), but its timing.flow is not one the runner "
                    f"can drive as the planner's flow.py does ({type(exc).__name__}: {exc}). Plan it again with the "
                    "present plan_scoop.py") from None
    lim = flow.limits
    if max(lim["joint_v"], lim["body_v"]) > rp.MAX_SPEED + 1e-9:
        raise Abort(f"{name}: its flowing motion was made for joint speeds up to {max(lim['joint_v'], lim['body_v'])} "
                    f"rad/s, above the runner's cap of {rp.MAX_SPEED} rad/s")
    over = {k: round(v, 4) for k, v in peaks.items() if v > lim[k] * 1.002 + 1e-6}
    if over:
        raise Abort(f"{name}: its flowing motion passes the limits it states ({over}, limits {lim}); plan it again")
    return flow


def _check_wrist(name: str, doc: dict) -> None:
    """A flange plan keeps the wrist roll of both arms inside the bound of the camera mount, and the elbows where
    that bound was measured. The moves are straight in joint space, so the waypoints bound them. That holds for a
    flowing plan too: a rounded corner stays inside the triangle of its three waypoints, so no joint goes past
    the largest and the smallest value it has at them."""
    if "wrist_j7_wide" in doc:
        raise Abort(f"{name} was planned with a wider wrist bound (wrist_j7_wide): this runner takes flange plans "
                    f"inside {math.degrees(FLANGE_J7_MAX):g} deg only, without an exception")
    if doc.get("camera", "none") != "flange":
        return
    for w in doc["waypoints"]:
        for arm in (rp.ARM_R, rp.ARM_L):
            roll = float(w["joints"][arm[6]])
            if abs(roll) > FLANGE_J7_MAX + WRIST_TOL:
                raise Abort(f"{name}: at {w['name']} the wrist roll {arm[6]} is at {math.degrees(abs(roll)):.1f} deg; "
                            f"the camera mount on the flange allows {math.degrees(FLANGE_J7_MAX):g} deg (past it the "
                            "mount is not known to clear its own arm)")
            elbow = float(w["joints"][arm[3]])
            if elbow < FLANGE_J4_MIN - WRIST_TOL:
                raise Abort(f"{name}: at {w['name']} the elbow {arm[3]} is at {math.degrees(elbow):.1f} deg; the wrist "
                            f"bound of the camera mount on the flange was measured down to "
                            f"{math.degrees(FLANGE_J4_MIN):g} deg only (deeper, the mount is not known to clear its "
                            "own arm)")


def check_camera(plan: ScoopPlan, stated: str | None, needed: bool) -> None:
    """The operator states the camera mount on the robot; it must be the one the plan was made with."""
    if stated is None:
        if needed:
            raise Abort(f"state the camera mount on the robot with --camera ({', '.join(CAMERAS)}): the plan was "
                        f"made with {plan.camera} ({CAMERAS[plan.camera]}), and GDK cannot see a mount. The flange "
                        "plate moves the scoop out by its thickness")
        return
    if stated != plan.camera:
        plate = "flange" in (stated, plan.camera)
        raise Abort(f"--camera {stated} is not what {plan.source.name} was made with: {plan.camera} "
                    f"({CAMERAS[plan.camera]}). " + (
                        "With the camera plate the scoop sits one plate thickness further out than without it: a plan "
                        "made without the plate digs that much too deep on a robot that has it, and one made with it "
                        "stops short without it. Plan again for what is bolted on" if plate else
                        "Its clearances were checked with that camera, not with what is on the robot"))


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
    if not (math.isfinite(speed) and speed > 0):
        raise Abort(f"--speed {speed}: must be above 0")
    if speed > rp.MAX_SPEED + 1e-9:
        raise Abort(f"--speed {speed} is above the runner's cap of {rp.MAX_SPEED} rad/s: scoop plans are replayed "
                    "at 0.5 rad/s at most; faster replays are simulation studies")
    return speed


def check_replay_report(path: Path, plan: ScoopPlan) -> None:
    """The plan's physics replay must be one the runner can stand for: this very plan (same hash), no contact,
    0.5 rad/s or less, and it must SAY that it used no velocity feed-forward and no rounded corners."""
    rep = json.loads(path.read_text())
    if not isinstance(rep, dict):
        raise Abort(f"{path.name} is not a replay report")
    bad = []
    if rep.get("plan_sha256") != plan.sha:
        bad.append("it is not the replay of this plan: its plan_sha256 "
                   + ("is missing (replay the plan again with the present replay.py)" if "plan_sha256" not in rep
                      else f"differs from the plan's (it replayed {rep.get('plan')!r} as it was then)"))
    if rep.get("tool") != plan.tool:
        bad.append(f"tool {rep.get('tool')!r}, the plan has {plan.tool}")
    for key in ("max_joint_speed_rad_s", "body_joint_speed_rad_s"):
        if not _finite(rep.get(key)) or rep[key] > rp.MAX_SPEED + 1e-9:
            bad.append(f"{key} = {rep.get(key)} (the runner's cap is {rp.MAX_SPEED})")
    if "arm_velocity_feed_forward" not in rep:
        bad.append("it does not say whether the arm velocity feed-forward was used (arm_velocity_feed_forward)")
    elif rep["arm_velocity_feed_forward"] is not False:
        bad.append("it used the arm velocity feed-forward, which the robot's controller is not known to have")
    if "smooth_timing" not in rep:
        bad.append("it does not say whether smooth timing was used (smooth_timing)")
    elif plan.flow is None:
        if rep["smooth_timing"] is not False:
            bad.append("it used smooth timing (rounded corners)")
    else:
        bad += _flow_report(rep, plan.flow)
    for key in ("robot_workcell_contacts", "robot_self_contacts"):
        if key not in rep:
            bad.append(f"it does not list {key}")
        elif rep[key]:
            bad.append("it has contacts")
    track = rep.get("max_tracking_error_rad")
    if not _finite(track) or track >= REPLAY_TRACKING:
        bad.append(f"tracking error {track} rad (limit {REPLAY_TRACKING})")
    for group, v in (rep.get("least_margin") or {}).items():
        if not (_finite(v.get("distance_m")) and _finite(v.get("required_m"))) or v["distance_m"] < v["required_m"] - REPLAY_SLACK:
            bad.append(f"{group} clearance {v.get('distance_m')} m under the required {v.get('required_m')} m")
    if bad:
        raise Abort(f"{path.name} does not back this run: " + "; ".join(bad))


def _flow_report(rep: dict, flow: FlowPath) -> list[str]:
    """What the replay of a flowing plan must say on top of the rest: that it drove the flowing motion, for the
    plan's own limits, and what speeds and accelerations the physics showed (inside the limits, with
    REPLAY_PEAK_SLACK for the overshoot of the simulated servos)."""
    bad = []
    st = rep["smooth_timing"]
    if not (isinstance(st, dict) and st.get("flow") is True):
        bad.append("the plan is one flowing motion and the report is not the replay of a flowing motion "
                   "(smooth_timing.flow)")
    fl = rep.get("flow")
    if not isinstance(fl, dict) or not isinstance(fl.get("replayed_peaks"), dict):
        return bad + ["it does not give the speeds and accelerations of the replayed flowing motion "
                      "(flow.replayed_peaks)"]
    if fl.get("limits") != {k: v for k, v in flow.limits.items()}:
        bad.append(f"its limits {fl.get('limits')} are not the plan's {flow.limits}")
    for key in ("joint_v", "joint_a", "lin_v", "lin_a", "yaw_v", "yaw_a"):
        v = fl["replayed_peaks"].get(key)
        if not _finite(v) or v > flow.limits[key] * REPLAY_PEAK_SLACK:
            bad.append(f"replayed {key} = {v} (the plan's limit is {flow.limits[key]}, and "
                       f"{(REPLAY_PEAK_SLACK - 1) * 100:.0f} % over it is the most the runner takes)")
    return bad


# ---- the in-step line ----------------------------------------------------------------------------------------------
def measure(rows: Rows, e) -> float:
    """How much of the plan's bound a joint deviation e uses: the largest row sum (and the largest joint against
    JOINT_CAP). 1 is the bound."""
    ae = [abs(x) for x in e]
    m = max(ae) / JOINT_CAP
    for w in rows:
        v = sum(wi * x for wi, x in zip(w, ae))
        if v > m:
            m = v
    return m


class Line:
    """The in-step line a -> b of a move, with the bound's rows: how far a measured posture is off it."""

    def __init__(self, a: tuple[float, ...], b: tuple[float, ...], rows: Rows) -> None:
        self.a, self.rows = a, rows
        self.d = [y - x for x, y in zip(a, b)]
        self.mov = [i for i, di in enumerate(self.d) if abs(di) >= 1e-9]
        self.still = [i for i in range(len(a)) if i not in set(self.mov)]
        self.rows_mov = [[w[i] for i in self.mov] for w in rows]
        self.d_mov = [self.d[i] for i in self.mov]

    def dev(self, q: tuple[float, ...]) -> tuple[float, float]:
        """(measure, progress): the point of the line nearest to q in the bound's measure, and where it is on
        the line (0 at a, 1 at b). Timing does not enter: a robot that is late but on the line deviates by 0."""
        r = [x - y for x, y in zip(q, self.a)]
        if not self.mov:
            return measure(self.rows, r), 1.0
        cap0 = max((abs(r[i]) for i in self.still), default=0.0) / JOINT_CAP
        consts = [sum(w[i] * abs(r[i]) for i in self.still) for w in self.rows]
        r_mov = [r[i] for i in self.mov]

        def off(s: float) -> float:
            ae = [abs(ri - s * di) for ri, di in zip(r_mov, self.d_mov)]
            m = max(cap0, max(ae) / JOINT_CAP)
            for w, c in zip(self.rows_mov, consts):
                v = c + sum(wi * x for wi, x in zip(w, ae))
                if v > m:
                    m = v
            return m

        lo, hi = 0.0, 1.0          # a largest of sums of |linear| is convex in s
        for _ in range(32):
            m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            if off(m1) <= off(m2):
                hi = m2
            else:
                lo = m1
        s = (lo + hi) / 2
        return off(s), s


def deviation(q: tuple[float, ...], a: tuple[float, ...], b: tuple[float, ...], rows: Rows) -> tuple[float, float]:
    return Line(a, b, rows).dev(q)


def worst_joints(rows: Rows, e) -> str:
    """The joints that make most of a deviation's measure, for a message."""
    ae = [abs(x) for x in e]
    w = max(rows, key=lambda w: sum(wi * x for wi, x in zip(w, ae)))
    if max(ae) / JOINT_CAP >= sum(wi * x for wi, x in zip(w, ae)):
        i = max(range(len(ae)), key=ae.__getitem__)
        return f"{COMMANDED[i]} {e[i]:+.4f} rad (the cap for any joint is {JOINT_CAP})"
    top = sorted(range(len(ae)), key=lambda i: -w[i] * ae[i])[:3]
    return ", ".join(f"{COMMANDED[i]} {e[i]:+.4f} rad" for i in top if w[i] * ae[i] > 0)


def dense(seg: Seg, vmax: float) -> Dense | None:
    """Waypoint spacing and speeds of an arm move, from the plan's bound (None: the arms do not move)."""
    delta = [y - x for x, y in zip(seg.qa, seg.qb)]
    far = max(abs(d) for d in delta)
    if far <= STILL:
        return None
    travel = measure(seg.rows, delta)
    n = max(1, math.ceil(travel / SPACING_SHARE), math.ceil(far / MAX_SPACING))
    spacing = far / n
    if spacing < MIN_SPACING:
        raise Abort(f"{seg.name}: the plan's bound for this move needs waypoints {spacing:.5f} rad apart; under "
                    f"{MIN_SPACING} rad the runner does not drive a move. Plan this move with more clearance")
    # the joints travel along the line between two state reads: slow the move where the bound is tight
    speed = min(vmax * seg.scale, READ_SHARE * far / (travel * STATE_PERIOD))
    # exact proportion, so the joints arrive together at any speed; a joint that does not move gets a small speed
    vel = tuple(speed * abs(d) / far if abs(d) > STILL else min(STILL_SPEED, speed) for d in delta)
    return Dense(n, spacing, far / speed, vel, travel)


def plan_steps(plan: ScoopPlan, vmax: float, sequential: bool = False) -> list[Step]:
    steps: list[Step] = []
    for seg in plan.segs:
        d = dense(seg, vmax)
        if seg.kind == "arm":
            if d is not None:
                steps.append(Step(seg, "arm", d))
            continue
        legs = tuple(rp.chassis_legs(seg.name, seg.note, seg.rel))
        if seg.kind == "combo" and sequential:
            # arms first at the start pose, then the leg with the arms still: two edges of the grid of chassis and
            # arm progress that the planner checked
            first = replace(seg, name=f"{seg.name}~arms", note=f"arms before the leg: {seg.note}", kind="arm",
                            base_b=seg.base_a, rel=None)
            then = replace(seg, kind="drive", qa=seg.qb)
            steps += [Step(first, "arm", d), Step(then, "drive", None, legs)]
        else:
            steps.append(Step(seg, seg.kind, d if seg.kind == "combo" else None, legs))
    return [replace(s, number=i + 1) for i, s in enumerate(steps)]


def window(steps: list[Step], start: str | None, until: str | None) -> list[Step]:
    """The steps from the first move of phase `start` up to, not including, the first move of phase `until`,
    each with the bound of the step that follows it in the run."""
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
    run = steps[i0:i1]
    return [replace(s, next_rows=nxt.seg.rows if nxt is not None else ()) for s, nxt in zip(run, run[1:] + [None])]


# ---- a flowing plan: where it rests, what is tight ---------------------------------------------------------------
@dataclass(frozen=True)
class FlowRun:
    """How a flowing plan is driven in this run."""
    path: FlowPath
    mode: str                       # "mixed": rests at the stations too; "full": only where the plan rests
    rate: float                     # the largest time scale (1: the plan's own timing)
    first: int                      # the waypoints the run starts and ends on
    last: int
    stops: tuple[int, ...]          # the waypoints it rests on, first and last included
    stations: tuple[int, ...]       # the chassis stops before arm work (the bin, the hopper), and the plan's end
    lag: float                      # s: how far the arms were checked ahead of and behind the chassis

    @property
    def pieces(self) -> list[tuple[int, int]]:
        return list(zip(self.stops[:-1], self.stops[1:]))


def flow_stations(plan: ScoopPlan) -> tuple[int, ...]:
    """The waypoints at which a chassis leg ends and the arms go on alone (or the plan ends): where the pose of
    the stop decides what the arms meet."""
    n = len(plan.segs)
    return tuple(d + 1 for d, sg in enumerate(plan.segs)
                 if sg.kind != "arm" and (d + 1 == n or plan.segs[d + 1].kind == "arm"))


def flow_run(plan: ScoopPlan, mode: str, vmax: float, start: str | None, until: str | None,
             pose_call: str | None) -> FlowRun:
    path, segs = plan.flow, plan.segs
    checked = (plan.doc["timing"]["flow"].get("checked") or {}).get("arms_ahead_and_behind_the_chassis_s")
    if mode == "full":
        if not pose_call:
            raise Abort("--flow full needs a pose source (--pose-call Class.method, a GDK getter that was read on the "
                        "robot): with no rest at the bin and at the hopper the chassis pose must be read while the "
                        "robot moves, before the arms enter the dig and the tip. The runner has no confirmed pose "
                        "source of its own. Without one, run --flow mixed (the default): it rests at the stations and "
                        "asks there")
        if not (_finite(checked) and checked > 0):
            raise Abort(f"{plan.source.name} does not say how far the arms were checked ahead of and behind the "
                        "chassis (timing.flow.checked): full flow has no limit to hold the two to")
    stations = flow_stations(plan)
    rests = sorted(set(path.run_ends()) | (set(stations) if mode == "mixed" else set()))
    names = [segs[k].phase for k in rests if k < path.n]
    cuts = (f"a flowing plan can be cut only where this run rests: before {', '.join(dict.fromkeys(names))}"
            + ("" if mode == "mixed" else " (--flow mixed rests at the stations too)"))
    i0, i1 = 0, path.n
    if start is not None:
        i0 = next((k for k, sg in enumerate(segs) if sg.phase == start), None)
        if i0 is None or i0 not in rests:
            raise Abort(f"--from {start}: {'no such phase' if i0 is None else 'the motion does not rest there'}; {cuts}")
    if until is not None:
        i1 = next((k for k, sg in enumerate(segs) if sg.phase == until and k > i0), None)
        if i1 is None or i1 not in rests:
            raise Abort(f"--until {until}: {'no such phase after the start' if i1 is None else 'the motion does not rest there'}; {cuts}")
    lim = path.limits
    return FlowRun(path, mode, min(1.0, vmax / max(lim["joint_v"], lim["body_v"])), i0, i1,
                   tuple(k for k in rests if i0 <= k <= i1), stations, float(checked) if _finite(checked) else 0.0)


def flow_steps(plan: ScoopPlan) -> list[Step]:
    """One step per move of a flowing plan, for the gates and the printing the two kinds of plan share."""
    return [Step(sg, sg.kind, None, () if sg.kind == "arm" else tuple(rp.chassis_legs(sg.name, sg.note, sg.rel)), k + 1)
            for k, sg in enumerate(plan.segs)]


def flow_pose_gate(pose_call: str | None) -> None:
    """Real execution of a flowing plan needs a pose source in every mode. In mixed mode the motion does not rest
    at the chassis leg ends inside a run, so the operator cannot confirm those stops as for every stop of other
    plans; only a pose source can."""
    if not pose_call and not FLOW_UNREAD_STOPS:
        raise Abort("--execute of a flowing plan needs --pose-call Class.method (a GDK getter that was read on the "
                    "robot and compared with the floor marks), in --flow mixed too: the motion does not rest at the "
                    "chassis leg ends inside a run, so nobody can confirm those stop poses, and the arm moves after "
                    "them were checked only inside the accepted pose error. With --pose-call every chassis stop is "
                    "read and a stop outside the accepted error aborts the run. The dry run works without it. "
                    "Nothing was sent to the robot")


def flow_gate() -> None:
    """Real execution of a flowing plan: refused while a question about the controller is open."""
    open_ = [f"{k}: {v}" for k, v in FLOW_QUESTIONS.items() if k not in FLOW_ANSWERED]
    if open_:
        raise Abort("a flowing plan (plan_scoop.py --flow) is NOT driven on a robot yet. The streaming runner has run "
                    "on the fake robot only, and what decides whether it is safe on the real controller is not known: "
                    + "; ".join(f"({i + 1}) {q}" for i, q in enumerate(open_))
                    + ". The dry run works; the preparation plan (--prep) and plans made without --flow run as "
                    "before. See docs/SCOOP_CYCLE.md for the tests that answer these")


def corner_share(plan: ScoopPlan, k: int) -> float:
    """The most of move k's bound that the rounded corners at its two ends use by themselves."""
    return max(measure(plan.segs[k].rows, plan.flow.corner_off(j)) for j in (k, k + 1))


def flow_tight(plan: ScoopPlan, fr: FlowRun) -> list[dict]:
    """The moves of the run that a steady error of FLOW_STEADY on every joint takes above FLOW_TIGHT_SHARE of
    their bound; `under`: the bound itself is under that error."""
    out = []
    for k in range(fr.first, fr.last):
        sg = plan.segs[k]
        share = measure(sg.rows, [FLOW_STEADY] * len(COMMANDED))
        if share > FLOW_TIGHT_SHARE:
            frm = plan.doc["waypoints"][k]["name"]
            out.append(dict(move=f"{frm} -> {sg.name}", share=share, corner=corner_share(plan, k), under=share >= 1.0,
                            every=1.0 / max(sum(w) for w in sg.rows)))
    return out


def tight_line(t: dict) -> str:
    return (f"{t['move']}: {FLOW_STEADY * 1e3:g} mrad on every joint uses {t['share']:.2f} of its bound"
            f" (it allows {t['every'] * 1e3:.1f} mrad on every joint), its rounded corners {t['corner']:.2f} more"
            + ("; UNDER the steady error: refused on --execute" if t["under"] else
               f"; aborts in motion above {ABORT_SHARE}" if t["share"] + t["corner"] > ABORT_SHARE else ""))


def refuse_under_steady(plan: ScoopPlan, fr: FlowRun) -> None:
    under = [t for t in flow_tight(plan, fr) if t["under"]]
    if under:
        raise Abort("this run has a move whose bound is under the steady joint error the runner counts with ("
                    f"{FLOW_STEADY * 1e3:g} mrad on every joint): " + "; ".join(tight_line(t) for t in under)
                    + ". In a flowing motion that would be found out with the arms and the chassis under way, so it is "
                    "refused before the start. Plan that move with more room (or cut it out with --from / --until)")


def steady_screen(plan: ScoopPlan, fr: FlowRun, e: list[float]) -> None:
    """The joint error measured at rest on the first posture, laid on every move of the run with its corners: a
    move it takes above FLOW_START_SHARE is refused by name. The error changes with the posture, so this is the
    best the runner can know before it moves, not a promise."""
    worst = None
    for k in range(fr.first, fr.last):
        use = measure(plan.segs[k].rows, e) + corner_share(plan, k)
        if worst is None or use > worst[0]:
            worst = (use, k)
    if worst is not None and worst[0] > FLOW_START_SHARE:
        use, k = worst
        sg = plan.segs[k]
        raise Abort(f"the joint error measured at rest on the first posture ({worst_joints(sg.rows, e)}) would use "
                    f"{measure(sg.rows, e):.2f} of the bound of {plan.doc['waypoints'][k]['name']} -> {sg.name}, and "
                    f"its rounded corners {corner_share(plan, k):.2f} more: above {FLOW_START_SHARE}, so the run would "
                    f"abort there in motion (at {ABORT_SHARE}). Nothing of the flowing motion was sent")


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
        self.anchor: tuple | None = None        # (measured pose, where the chassis then is in the plan's frame)

    def set_anchor(self, plan_pose: tuple[float, float, float], offset: tuple[float, float, float]) -> None:
        """Take the present reading as the chassis standing `offset` (m ahead, m to the left, rad to the left)
        off the plan's pose, so that later stops are compared with the plan and not with where the run began."""
        px, py, pyaw = plan_pose
        c, s = math.cos(pyaw), math.sin(pyaw)
        self.anchor = (self.read(), (px + c * offset[0] - s * offset[1], py + s * offset[0] + c * offset[1],
                                     pyaw + offset[2]))

    def read(self) -> tuple[float, float, float]:
        raw = self.read_raw()
        pose = pose_from(raw)
        if pose is None:
            raise Abort(f"{self.call}() gave nothing with x, y and yaw (or position and orientation): {raw!r}")
        return pose

    def plan_pose(self) -> tuple[float, float, float]:
        """The measured pose in the plan's frame (m, m, rad), by the anchor."""
        (mx, my, myaw), (px, py, pyaw) = self.anchor
        x, y, yaw = self.read()
        c, s = math.cos(pyaw - myaw), math.sin(pyaw - myaw)
        return px + c * (x - mx) - s * (y - my), py + s * (x - mx) + c * (y - my), yaw + pyaw - myaw

    def error(self, plan_pose: tuple[float, float, float]) -> tuple[float, float]:
        """(m, deg) between the measured pose and where the plan has the chassis, both taken from the anchor."""
        (mx, my, myaw), (px, py, pyaw) = self.anchor
        dx, dy = plan_pose[0] - px, plan_pose[1] - py
        c, s = math.cos(myaw - pyaw), math.sin(myaw - pyaw)
        want = (mx + c * dx - s * dy, my + s * dx + c * dy, myaw + plan_pose[2] - pyaw)
        x, y, yaw = self.read()
        dyaw = math.remainder(yaw - want[2], 2 * math.pi)
        return math.hypot(x - want[0], y - want[1]), abs(math.degrees(dyaw))


def _require(answer: str, phrase: str) -> None:
    if answer.strip() != phrase:
        raise Abort(f"the operator did not type {phrase}")


def start_offset(answer: str, accepted: tuple[float, float]) -> tuple[float, float, float]:
    """The operator's measured start offset "ahead_cm left_cm heading_deg" as (m, m, rad); refused unless it is
    three finite numbers inside the pose error the plan accepts at the start."""
    try:
        x, y, deg = (float(v) for v in answer.replace(",", " ").split())
    except ValueError:
        raise Abort(f"the operator did not give the start offset as three numbers (got {answer.strip()!r})") from None
    if not all(math.isfinite(v) for v in (x, y, deg)):
        raise Abort("the start offset must be three finite numbers")
    if math.hypot(x, y) / 100 > accepted[0] + 1e-9 or abs(deg) > accepted[1] + 1e-9:
        raise Abort(f"the chassis is {math.hypot(x, y):.1f} cm and {abs(deg):.1f} deg off its start mark: outside "
                    f"the {accepted[0] * 100:g} cm and {accepted[1]:g} deg the plan accepts there. Put it on the mark")
    return x / 100, y / 100, math.radians(deg)


def check_pose(step: Step, pose: PoseSource | None) -> None:
    """After a chassis leg: the stop pose against the pose error the plan accepts for this stop. Outside it, or
    without a pose source, the run stops and asks the operator."""
    lim_m, lim_deg = step.seg.stop_error
    budget = f"{lim_m * 100:g} cm and {lim_deg:g} deg"
    if pose is None:
        _require(input(f"  {step.name}: the runner has no pose source. Check the chassis against its floor mark "
                          f"for this stop: within {budget}? Type {POSE_PHRASE} (anything else aborts): "), POSE_PHRASE)
        return
    while True:
        off_m, off_deg = pose.error(step.seg.base_b)
        if not (math.isfinite(off_m) and math.isfinite(off_deg)):
            raise Abort(f"{step.name}: {pose.call}() gave a pose that is not finite")
        if off_m <= lim_m and off_deg <= lim_deg:
            LOG.info("  %s: chassis %.1f cm and %.1f deg off the plan (%s), inside the accepted %s", step.name,
                     off_m * 100, off_deg, pose.call, budget)
            return
        LOG.warning("  %s: chassis %.1f cm and %.1f deg off the plan (%s): OUTSIDE the accepted %s", step.name,
                    off_m * 100, off_deg, pose.call, budget)
        _require(input(f"  The next arm moves were checked only inside that. Bring the chassis back onto "
                          f"its mark and type {RECHECK} to read the pose again (anything else aborts): "), RECHECK)


# ---- the robot -----------------------------------------------------------------------------------------------------
class ScoopG2(rp.G2):
    """run_poc_gdk.G2 with in-step arm moves. No method here touches a gripper."""

    def __init__(self, gdk: Any) -> None:
        self.last_good: tuple[float, ...] | None = None     # the last joint reading that passed the checks
        self.commanded = False                               # a joint or chassis request was sent in this run
        self.legs_started = 0                                # chassis legs this run has started
        self.leg_running = False
        self.braked = ""                                     # what an abort in a flowing run did before stop()
        self.cancel_failed = ""                              # the error of the last chassis cancel, if it raised
        self.flow_target: tuple[float, ...] | None = None    # the last target of a flowing run (stop() holds there)
        super().__init__(gdk)

    def read(self) -> tuple[float, ...]:
        """The measured COMMANDED joints, refused unless every one is there and a finite number."""
        try:
            now = self.joint_positions()
        except Exception as exc:
            raise Abort(f"the joint states could not be read ({type(exc).__name__}: {exc})") from None
        missing = [n for n in COMMANDED if n not in now]
        if missing:
            raise Abort(f"the joint states lack {len(missing)} of the {len(COMMANDED)} joints the runner commands "
                        f"({', '.join(missing[:4])}{' ...' if len(missing) > 4 else ''})")
        bad = [n for n in COMMANDED if not (isinstance(now[n], float) and math.isfinite(now[n]))]
        if bad:
            raise Abort(f"the joint state of {', '.join(bad[:4])} is not a finite number ({now[bad[0]]!r}): the "
                        "posture is not known")
        q = tuple(now[n] for n in COMMANDED)
        self.last_good = q
        return q

    def send(self, positions: tuple[float, ...], velocities: tuple[float, ...], life: float, detail: str) -> None:
        if not all(math.isfinite(v) for v in (*positions, *velocities, life)):
            raise Abort(f"{detail}: a joint request with a value that is not finite; not sent")
        req = self.gdk.JointControlReq()
        req.joint_names = list(COMMANDED)
        req.joint_positions = list(positions)
        req.joint_velocities = list(velocities)
        req.life_time = life
        req.detail = detail
        self.commanded = True
        rc = self.robot.joint_control_request(req)
        if rc not in (None, 0):
            raise Abort(f"{detail}: joint_control_request returned {rc}")

    def start_relative_move(self, step: rp.Step) -> None:
        self.commanded = self.leg_running = True
        self.legs_started += 1
        super().start_relative_move(step)

    def begin_leg(self, step: rp.Step) -> int:
        """Send one chassis leg and return at once, with the task id that was there before: the caller polls
        get_task_state for the new one (start_relative_move waits for it, which would starve a joint stream)."""
        if self.pnc is None:
            raise Abort("this GDK build has no Pnc client; cannot drive the chassis")
        old_id, _ = self._task()
        if old_id is None:
            raise Abort("Pnc.get_task_state() reports no task id, so this leg's state cannot be told apart "
                        "from an earlier task's; refusing to drive")
        dx, dy, dyaw = step.rel
        req = self.gdk.NaviReq()
        req.target.position.x, req.target.position.y = dx, dy
        req.target.orientation.z, req.target.orientation.w = math.sin(dyaw / 2), math.cos(dyaw / 2)
        self.commanded = self.leg_running = True
        self.legs_started += 1
        self.pnc.relative_move(req)
        return old_id

    def stop(self) -> str:
        """What every abort does. Returns what was done, for the message. Nothing is sent when this run has not
        asked for any motion yet.

        Stop-and-go plans, and a flowing plan before its first flowing request: ask the arms to hold where they are
        measured (the last good reading if a new one fails) and cancel the chassis task.

        Once a flowing run has sent a request (flow_target), EVERY way out ends with a hold at the last target on
        the planned path: an abort, Ctrl-C or an error, in motion (FlowDriver.brake has brought the target to rest
        along the path first) or at rest, in a hold, at a pose check, between two runs. No hold at a joint reading
        is sent: after a flowing motion nobody can tell whether a reading is fresh, and a stale one is where the
        arms were, behind them and out of step. How far the last reading is from the target is said instead."""
        if self.flow_target is None:
            return self._stop()
        try:
            self.send(self.flow_target, (HOLD_SPEED,) * len(COMMANDED), 2.0, "g2_scoop:HOLD on the path")
            done = ("The arms were asked to hold at the last target on the planned path (after a flowing motion no "
                    "hold at a joint reading is sent: a reading may be stale).")
        except BaseException as exc:
            done = (f"The hold request at the last target on the planned path FAILED ({type(exc).__name__}: {exc}); "
                    "that target is still the last request the arms have.")
        try:
            q, source = self.read(), "The joint reading taken now"
        except BaseException:
            q, source = self.last_good, "A new joint reading could not be had; the last good one"
        if q is None:
            done += " There is no joint reading to compare with it."
        else:
            e = [x - y for x, y in zip(q, self.flow_target)]
            order = sorted(range(len(e)), key=lambda i: -abs(e[i]))[:3]
            done += (f" {source} is up to {max(abs(x) for x in e):.4f} rad from that target ("
                     + ", ".join(f"{COMMANDED[i]} {e[i]:+.4f}" for i in order) + "): if the reading is true and "
                     "does not go to 0, that joint is blocked and still pressed toward the target with this error "
                     "(hardware E-STOP); it may also be a stale reading.")
        return f"{self.braked} {done} {self._chassis_stop()}".strip()

    def cancel_chassis(self) -> None:
        """As rp.G2.cancel_chassis (the same call, the same warning), and it is remembered when the call raised."""
        self.cancel_failed = ""
        if self.pnc is not None and hasattr(self.pnc, "cancel_task"):
            try:
                self.pnc.cancel_task()
            except Exception as exc:
                LOG.warning("cancel_task raised %s", exc)
                self.cancel_failed = f"{type(exc).__name__}: {exc}"

    def _chassis_stop(self) -> str:
        if self.legs_started:
            self.cancel_chassis()
            if self.cancel_failed:
                return (f"The chassis cancel FAILED ({self.cancel_failed}): the chassis task was NOT cancelled"
                        + (" and a leg was under way: hardware E-STOP now." if self.leg_running
                           else " (no leg of this run was under way): hardware E-STOP if the chassis moves."))
            return ("The chassis task was cancelled." if self.leg_running
                    else "A chassis cancel was sent too (no leg of this run was under way).")
        return "No chassis leg had been started in this run."

    def _stop(self) -> str:
        if not self.commanded:
            return "No motion had been requested in this run, so nothing was sent to the robot."
        try:
            q, source = self.read(), "the posture measured now"
        except BaseException:
            q, source = self.last_good, "the last good joint reading (a new one could not be had)"
        if q is None:
            done = "NO hold request could be sent: there is no joint reading at all."
        else:
            try:
                self.send(q, (HOLD_SPEED,) * len(COMMANDED), 2.0, "g2_scoop:HOLD")
                done = f"The arms were asked to hold at {source}."
            except BaseException as exc:
                done = f"The hold request FAILED ({type(exc).__name__}: {exc})."
        return f"{done} {self._chassis_stop()}"

    def settle(self, step: Step) -> None:
        """Bring the joints from within the plan's bound of the first posture onto it."""
        a, rows = step.seg.qa, step.seg.rows
        if measure(rows, [x - y for x, y in zip(self.read(), a)]) <= ARRIVE_SHARE:
            return
        self.send(a, (rp.APPROACH_SPEED,) * len(COMMANDED), SETTLE_TIMEOUT, f"g2_scoop:settle:{step.name}")
        t0 = time.time()
        while True:
            e = [x - y for x, y in zip(self.read(), a)]
            if measure(rows, e) <= ARRIVE_SHARE:
                return
            if time.time() - t0 > SETTLE_TIMEOUT:
                raise Abort(f"the joints did not come onto the first posture in {SETTLE_TIMEOUT:.0f} s (they use "
                            f"{measure(rows, e):.2f} of the first move's bound, {ARRIVE_SHARE} is needed: "
                            f"{worst_joints(rows, e)}): the servo error at rest is too large for this plan")
            time.sleep(POLL)

    def move_in_step(self, step: Step, tick: Callable[[], None] = lambda: None) -> float:
        """Send the move as dense in-step waypoints and watch the measured joints against the line. Returns the
        largest deviation seen, as a share of the plan's bound."""
        seg, d = step.seg, step.dense
        a, b = seg.qa, seg.qb
        line = Line(a, b, seg.rows)
        delta = line.d
        sub = d.duration / d.n                          # s per waypoint
        per_s = d.travel / d.duration                   # measure the joints travel along the line per second
        end_rows = seg.rows + step.next_rows

        def off(q: tuple[float, ...], s: float) -> list[float]:
            return [x - (y + s * dx) for x, y, dx in zip(q, a, delta)]

        q = self.read()
        dev, s = line.dev(q)
        if dev > ABORT_SHARE:
            raise Abort(f"the joints use {dev:.2f} of this move's bound before it starts (limit {ABORT_SHARE}: "
                        f"{worst_joints(seg.rows, off(q, s))}); nothing of this move was sent")
        worst, k, t_start, sent_at, read_at, arrived = dev, 0, time.time(), time.time(), time.time(), None
        changed_at, due = time.time(), time.time()       # last reading that differed; when the sent waypoints end
        while True:
            blocked = 0.0
            target = tuple(x + min(k + 1, d.n) / d.n * dx for x, dx in zip(a, delta))
            if (k < d.n and time.time() - t_start >= k * sub
                    and measure(seg.rows, [x - y for x, y in zip(q, target)]) <= SEND_SHARE):
                k += 1
                t = time.time()
                self.send(target, d.velocities, sub * 1.5 + 2.0, f"g2_scoop:{seg.name}[{k}/{d.n}]")
                sent_at = time.time()
                blocked = sent_at - t                     # a request that blocks is not a slow state read
                due = sent_at + sub
            elif k == d.n and measure(end_rows, [x - y for x, y in zip(q, b)]) <= ARRIVE_SHARE:
                # on the end posture: it counts when the joints have stayed there, at rest, for DWELL, so a joint
                # that passes through it and runs on is not taken for arrived
                if arrived is None or measure(seg.rows, [x - y for x, y in zip(q, arrived[1])]) > REST_SHARE:
                    arrived = (time.time(), q)
                elif time.time() - arrived[0] >= DWELL:
                    return worst
            else:
                arrived = None
            tick()
            time.sleep(POLL)
            now = time.time()
            before, q = q, self.read()
            dev, s = line.dev(q)
            worst = max(worst, dev)
            where = f"at {s * 100:.0f} % of the move, waypoint {k} of {d.n} sent"
            if q != before or blocked or k == 0 or (k == d.n and now > due):
                changed_at = now                          # only a move under way must show new readings
            elif now - changed_at >= FROZEN:
                raise Abort(f"the joint readings have not changed at all for {now - changed_at:.2f} s {where}, "
                            "while the arms are commanded to move: the joint states are frozen (or no joint "
                            "moves); the posture is not known")
            if dev > ABORT_SHARE:
                raise Abort(f"the joints left the in-step line {where}: they use {dev:.2f} of the plan's bound "
                            f"(abort at {ABORT_SHARE}): {worst_joints(seg.rows, off(q, s))}")
            if (now - read_at - blocked) * per_s > READ_SHARE:
                raise Abort(f"{now - read_at - blocked:.3f} s between two joint state reads {where}: in that time "
                            f"the joints travel more than {READ_SHARE} of the plan's bound. The joint states come "
                            f"too slowly for this move (it is sized for reads up to {STATE_PERIOD} s apart)")
            read_at = now
            if now - sent_at > sub * 3 + 2.0:
                if k == d.n:
                    e = [x - y for x, y in zip(q, b)]
                    raise Abort(f"the joints do not come to rest on the end posture, {now - sent_at:.1f} s after the "
                                f"last waypoint: there they use {measure(seg.rows, e):.2f} of this move's bound"
                                + (f" and {measure(step.next_rows, e):.2f} of the next step's" if step.next_rows else "")
                                + f" ({ARRIVE_SHARE} is needed: {worst_joints(end_rows, e)})")
                e = [x - y for x, y in zip(q, target)]
                raise Abort(f"no progress {now - sent_at:.1f} s after the last waypoint, {where}: the joints do not "
                            f"come near enough to the next one to send it ({worst_joints(seg.rows, e)})")

    def rest(self, step: Step) -> None:
        """The rest a plan asks for after an arm move (hold_s, the end of a tip): nothing is sent, the joints are
        watched on the end posture for that long, against the bound of the move that brought them there.

        No frozen-reading check here, on purpose: an arm at rest may report the very same values for the whole
        rest (move_in_step drops its own check once the last waypoint is due, and the hold during a chassis leg
        has none, for the same reason), so such a check would stop a healthy robot. Readings that froze are
        caught by the next arm move, within FROZEN."""
        seg = step.seg
        t0 = time.time()
        while time.time() - t0 < seg.hold:
            time.sleep(POLL)
            e = [x - y for x, y in zip(self.read(), seg.qb)]
            dev = measure(seg.rows, e)
            if dev > ABORT_SHARE:
                raise Abort(f"the arms left the posture they rest on after {seg.name}: they use {dev:.2f} of the "
                            f"move's bound (abort at {ABORT_SHARE}): {worst_joints(seg.rows, e)}")

    def _watch_hold(self, step: Step, when: str) -> None:
        e = [x - y for x, y in zip(self.read(), step.seg.qb)]
        dev = measure(step.seg.rows, e)
        if dev > ABORT_SHARE:
            raise Abort(f"the arms are off the posture they must hold {when}: they use {dev:.2f} of the leg's bound "
                        f"(abort at {ABORT_SHARE}): {worst_joints(step.seg.rows, e)}")

    def drive(self, step: Step) -> None:
        """The chassis legs of a step, the arms holding their posture. The posture is checked against the leg's
        own bound before the leg starts."""
        self._watch_hold(step, "before the chassis leg (the leg was not started)")
        for leg in step.legs:
            self.start_relative_move(leg)
            t0 = time.time()
            while not self._chassis_done(leg):
                self._watch_hold(step, "during the chassis leg")
                if time.time() - t0 > rp.CHASSIS_TIMEOUT:
                    raise Abort(f"relative_move did not finish within {rp.CHASSIS_TIMEOUT:.0f} s")
                time.sleep(0.1)
        self.leg_running = False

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
                raise Abort(f"relative_move did not finish within {rp.CHASSIS_TIMEOUT:.0f} s")

        q = self.read()
        dev, _ = Line(step.seg.qa, step.seg.qb, step.seg.rows).dev(q)
        if dev > ABORT_SHARE:
            raise Abort(f"the joints use {dev:.2f} of this leg's bound before it starts (limit {ABORT_SHARE}); "
                        "the leg was not started")
        self.start_relative_move(state["leg"])
        worst = self.move_in_step(step, tick)
        while not state["done"]:
            tick()
            self._watch_hold(step, "while the chassis finishes its leg")
            time.sleep(0.1)
        self.leg_running = False
        return worst


class FlowDriver:
    """Drives a flowing plan from one rest to the next (see the module text). The state it keeps between two
    pieces is where the chassis is in the plan: which legs have finished, which stop poses were read."""

    def __init__(self, g2: ScoopG2, plan: ScoopPlan, fr: FlowRun, every: list[Step], pose: PoseSource | None,
                 vmax: float) -> None:
        self.g2, self.plan, self.fr, self.every, self.pose, self.vmax = g2, plan, fr, every, pose, vmax
        self.p, self.segs = fr.path, plan.segs
        self.lines = [Line(sg.qa, sg.qb, sg.rows) for sg in plan.segs]
        self.drives = [k for k, sg in enumerate(plan.segs) if sg.kind != "arm"]
        self.leg: dict | None = None                    # the chassis leg under way
        self.done: set[int] = set()                     # drive moves whose leg has finished
        self.confirmed: set[int] = set()                # of those, the ones whose stop pose was read inside its error
        before = max((d for d in self.drives if d < fr.first), default=-1)
        self.rest_lo = max(before + 1, fr.first)        # the earliest move the chassis' present rest pose belongs to
        self.rest_s = self.p.S[self.rest_lo]
        self.rest_at = (plan.segs[fr.first].base_a, plan.start_error if fr.first == 0 else plan.segs[fr.first - 1].stop_error)
        self.next_drive = next((d for d in self.drives if d >= fr.first), None)
        # The TARGET is what the time law drives: self.tau is its plan time and self.rate its time scale. Every
        # request sends the posture at self.tau. The COMMAND (self.cmd), where the joints are expected and what the
        # monitors use, is the target of FLOW_LEAD ago.
        self.tau, self.rate, self.caps = self.p.t_leave(fr.first), 0.0, []
        self.t_piece = self.cmd = self.tau
        self.q_seen: tuple[float, ...] | None = None    # the last joint reading of a run
        self.t_last = time.time()                       # when the time law was last moved on (a request follows it)
        self.vel_was: tuple[float, list[float]] | None = None     # the velocities of the last request, and when
        self.a_max = self.p.limits["joint_a"]
        self.hist: list[tuple[float, float]] = []       # (time, plan time of the target) of the last requests
        self.behind = [0.0] * len(COMMANDED)            # per joint: how far it is behind the command, smoothed
        self.late, self.waited = 0, 0.0                 # requests that came late; s the command stood still inside a piece
        self.span = (0.0, self.p.S[-1], 0.0, self.p.S[-1])    # full flow: where the pose source has the chassis (_span)

    # ---- where things are ------------------------------------------------------------------------------------------
    def where(self) -> str:
        p = self.p
        s = p.s_at(self.cmd)
        k = min(p.segment(max(s - 1e-9, 0.0)), p.n - 1)
        return (f"on the way to {p.names[k + 1]} (move {k + 1} of {p.n}), {100 * (s - p.S[k]) / p.len[k]:.0f} % of it, "
                f"at {self.rate:.2f} of the plan's speed")

    def _valid(self, j: int) -> bool:
        """May the measured joints be judged by the bound of move j, given where the chassis is? In mixed mode a
        leg under way allows its own move only, and a chassis at rest the moves that share its rest pose."""
        if self.fr.mode == "full":
            return True
        if self.leg is not None:
            return j == self.leg["d"]
        return self.rest_lo <= j <= (self.next_drive if self.next_drive is not None else self.p.n - 1)

    def occupancy(self, q: tuple[float, ...], a: int, b: int) -> tuple[float, float, int]:
        """(measure, path position, move): the measured joints against the line of the move the command is on, of
        the moves it was on up to FLOW_TRAIL ago, and of the neighbour inside a rounded corner; the smallest."""
        p = self.p
        s_c = p.s_at(self.cmd)
        s_back = p.s_at(max(self.cmd - FLOW_TRAIL, self.t_piece))
        kb, kc = max(p.segment(s_back), a), min(p.segment(s_c), b - 1)
        cand = set(range(kb, kc + 1))
        if kb > a and s_back - p.S[kb] < p.blend[kb]:
            cand.add(kb - 1)
        if kc + 1 < b and p.S[kc + 1] - s_c < p.blend[kc + 1]:
            cand.add(kc + 1)
        best = None
        for j in sorted(cand):
            if self._valid(j):
                dev, u = self.lines[j].dev(q)
                if best is None or dev < best[0]:
                    best = (dev, p.S[j] + u * p.len[j] if p.arm_moves[j] else s_c, j)
        if best is None:
            raise Abort(f"the command is on a move the chassis is not on ({self.where()}): the runner lost track of "
                        "the chassis")
        return best

    def _off(self, q: tuple[float, ...], j: int) -> list[float]:
        line = self.lines[j]
        u = line.dev(q)[1]
        return [x - (y + u * d) for x, y, d in zip(q, line.a, line.d)]

    # ---- the chassis -----------------------------------------------------------------------------------------------
    def _send_part(self, leg: dict) -> None:
        part = leg["pending"].pop(0)
        leg.update(part=part, old=self.g2.begin_leg(part), t0=time.time(), state="starting")

    def _finished(self, d: int) -> None:
        sg = self.segs[d]
        self.leg, self.g2.leg_running = None, False
        self.done.add(d)
        self.rest_lo, self.rest_s, self.rest_at = d, self.p.S[d + 1], (sg.base_b, sg.stop_error)
        self.next_drive = next((x for x in self.drives if x > d), None)
        if self.pose is None:
            return
        off_m, off_deg = self.pose.error(sg.base_b)
        if not (math.isfinite(off_m) and math.isfinite(off_deg)):
            raise Abort(f"{sg.name}: {self.pose.call}() gave a pose that is not finite")
        if off_m <= sg.stop_error[0] and off_deg <= sg.stop_error[1]:
            self.confirmed.add(d)
            LOG.info("  %s: chassis %.1f cm and %.1f deg off the plan (%s), inside the accepted %g cm and %g deg",
                     sg.name, off_m * 100, off_deg, self.pose.call, sg.stop_error[0] * 100, sg.stop_error[1])
        elif self.fr.mode == "mixed" and d + 1 in self.fr.stops:
            LOG.warning("  %s: chassis %.1f cm and %.1f deg off the plan (%s): the run rests here and asks", sg.name,
                        off_m * 100, off_deg, self.pose.call)
        else:
            raise Abort(f"the chassis stopped {off_m * 100:.1f} cm and {off_deg:.1f} deg off the plan after {sg.name} "
                        f"({self.pose.call}): outside the {sg.stop_error[0] * 100:g} cm and {sg.stop_error[1]:g} deg the "
                        "plan accepts for that stop, and the arms are under way. The moves that follow were checked "
                        "only inside it")

    def chassis(self, q: tuple[float, ...], b: int) -> None:
        """Once per period: follow the leg under way, and start the next one when the command has reached its
        move and the measured joints are inside that move's bound."""
        g2, leg = self.g2, self.leg
        if leg is not None:
            if leg["state"] == "starting":
                tid, _ = g2._task()
                if tid != leg["old"]:
                    g2.task_id, leg["state"] = tid, "running"
                elif time.time() - leg["t0"] > rp.TASK_START_TIMEOUT:
                    raise Abort(f"{leg['part'].name}: get_task_state still shows the earlier task {leg['old']} "
                                f"{rp.TASK_START_TIMEOUT:.0f} s after relative_move")
            if leg["state"] == "running":
                if g2._chassis_done(leg["part"]):
                    if leg["pending"]:
                        self._send_part(leg)
                    else:
                        self._finished(leg["d"])
                elif time.time() - leg["t0"] > rp.CHASSIS_TIMEOUT:
                    raise Abort(f"relative_move did not finish within {rp.CHASSIS_TIMEOUT:.0f} s")
            return
        d = self.next_drive
        if d is not None and d < b and self.p.s_at(self.cmd) >= self.p.S[d] - 1e-9 and self.lines[d].dev(q)[0] <= SEND_SHARE:
            self.leg = dict(d=d, pending=list(self.every[d].legs))
            self._send_part(self.leg)

    def _span(self) -> tuple[float, float, float, float]:
        """Full flow: the stretch of the path (s from, s to) on which the plan has the chassis where the pose
        source sees it, within FLOW_ALONG_SHARE of the accepted pose error along its way; and the stretch (s from,
        s to) of the arms' path that the bound of the chassis' own move covers with the chassis anywhere on it
        (a leg under way: its move; a chassis at rest: the moves that begin or end at that rest pose). A chassis
        off its line by more than the accepted error aborts."""
        p = self.p
        x, y, yaw = self.pose.plan_pose()
        if not all(math.isfinite(v) for v in (x, y, yaw)):
            raise Abort(f"{self.pose.call}() gave a pose that is not finite")
        if self.leg is None:
            (bx, by, byaw), (tol_m, tol_deg) = self.rest_at
            off_m, off_deg = math.hypot(x - bx, y - by), abs(math.degrees(math.remainder(yaw - byaw, 2 * math.pi)))
            if off_m > tol_m or off_deg > tol_deg:
                raise Abort(f"the chassis is {off_m * 100:.1f} cm and {off_deg:.1f} deg off the place the plan has it "
                            f"resting at ({self.pose.call}): outside the accepted {tol_m * 100:g} cm and {tol_deg:g} deg")
            nd = self.next_drive
            return (self.rest_s, p.S[nd] if nd is not None else p.S[-1],
                    p.S[self.rest_lo], p.S[nd + 1] if nd is not None else p.S[-1])
        d = self.leg["d"]
        leg, (tol_m, tol_deg) = p.leg_of(d), self.segs[d].stop_error
        b0, db = leg["B0"], leg["dB"]
        rx, ry, ryaw = x - b0[0], y - b0[1], math.remainder(yaw - b0[2], 2 * math.pi)
        if leg["lin"] > 1e-4:
            ux, uy = db[0] / leg["lin"], db[1] / leg["lin"]
            prog, slack = (rx * ux + ry * uy) / leg["lin"], FLOW_ALONG_SHARE * tol_m / leg["lin"]
            off_m, off_deg = abs(ry * ux - rx * uy), abs(math.degrees(ryaw))
        else:
            prog, slack = ryaw / db[2], FLOW_ALONG_SHARE * math.radians(tol_deg) / abs(db[2])
            off_m, off_deg = math.hypot(rx, ry), 0.0
        if off_m > tol_m or off_deg > tol_deg:
            raise Abort(f"the chassis is {off_m * 100:.1f} cm and {off_deg:.1f} deg beside the line of its leg "
                        f"{self.segs[d].name} ({self.pose.call}): outside the accepted {tol_m * 100:g} cm and {tol_deg:g} deg")
        span = leg["sb"] - leg["sa"]
        lo = self.rest_s if prog - slack <= 0 else leg["sa"] + span * smoothstep_inv(prog - slack)
        hi = p.S[d + 1] if prog + slack >= 1 else leg["sa"] + span * smoothstep_inv(prog + slack)
        return min(lo, hi), min(hi, p.S[d + 1]), p.S[d], p.S[d + 1]

    def lags(self, s_m: float) -> tuple[float, float, float]:
        """Full flow: (arm lag, chassis lag, apart), in seconds of plan time. The lags are behind the command
        (negative: ahead). `apart` is what the plan's check limits: how far the arms are ahead of the chassis
        (negative: behind it) ACROSS a waypoint. While both are on one move it is 0: that move's bound covers
        every combination of the two."""
        p = self.p
        s_c = p.s_at(self.cmd)
        t_c = p.t_at(s_c)
        lo, hi, c_lo, c_hi = self.span

        def lag(a: float, b: float) -> float:
            return t_c - p.t_at(b) if s_c > b else t_c - p.t_at(a) if s_c < a else 0.0

        # the joints at a waypoint are on its rounded corner, off both lines: where they are along the path is known
        # only to the size of that corner there
        slack = [FLOW_DEAD + p.blend[p.segment(x) + (1 if x >= p.S[-1] or abs(x - p.S[p.segment(x)]) > 1e-9 else 0)]
                 for x in (c_lo, c_hi)]
        apart = (0.0 if c_lo - slack[0] <= s_m <= c_hi + slack[1] else
                 p.t_at(s_m) - p.t_at(hi) if s_m > c_hi else p.t_at(s_m) - p.t_at(lo))
        return lag(s_m - FLOW_DEAD, s_m + FLOW_DEAD), lag(lo, hi), apart

    def _may_pass(self, k: int) -> bool:
        """May the command pass waypoint k, where the chassis leg of the move before ends? Mixed: when that leg
        has finished. Full: at a station, when it has finished and its stop pose was read inside the accepted
        error; between two legs, when the first has finished (the next relative_move cannot start before that, and
        arms that ran on into its move would leave the chassis behind)."""
        d, fr, p = k - 1, self.fr, self.p
        if fr.mode == "mixed":
            return d in self.done
        if k in fr.stations:
            return d in self.confirmed
        return d in self.done

    def corner_ahead(self, s_m: float, b: int) -> float:
        """What the arms' lag along the path will cost at the next rounded corner: joints that are behind the
        command by ds when it turns into the next move are off that move's line by about ds times the change of
        direction. As a share of the bound of the two moves that meet there (the next waypoint of the run, however
        far: the lag does not go away by itself)."""
        p = self.p
        s_c = p.s_at(self.cmd)
        k = p.segment(s_c) + 1
        if not 0 < k < b or s_c <= s_m:
            return 0.0
        e = [(s_c - s_m) * abs(x - y) for x, y in zip(p.v[k], p.v[k - 1])]
        return measure(self.segs[k - 1].rows + self.segs[k].rows, e)

    # ---- the stream ------------------------------------------------------------------------------------------------
    def _mark(self, now: float, rest: bool = False) -> None:
        """Note where the target is now and put the command where the target was FLOW_LEAD ago (rest=True: the
        arms have come to rest on the target, the command is on it)."""
        if rest:
            self.hist, self.vel_was = [], None
        self.hist.append((now, self.tau))
        while len(self.hist) > 2 and self.hist[1][0] <= now - FLOW_LEAD:
            del self.hist[0]
        t = now - FLOW_LEAD
        (t0, a), (t1, b) = self.hist[0], self.hist[min(1, len(self.hist) - 1)]
        self.cmd = a if t <= t0 or t1 <= t0 else b if t >= t1 else a + (b - a) * (t - t0) / (t1 - t0)

    def _request(self, q: tuple[float, ...] | None, detail: str) -> float:
        """Send the target: the posture the time law has reached (self.tau), which is where the command will be
        FLOW_LEAD from now under the same caps, ramps and limits, since the command IS the target delayed by
        that. The velocity of each joint is the law's own: the mean speed of the path from the command to the
        target. A joint that is measured behind the command by more than FLOW_NOISE gets what brings it back in
        FLOW_LEAD on top; the error is smoothed over FLOW_CATCH first, so noise in the readings does not show in
        the velocity. Inside the speed of the run and never under STILL_SPEED. Returns how long the request took."""
        p = self.p
        target, here = p.posture(p.s_at(self.tau)), p.posture(p.s_at(self.cmd))
        vel = []
        for i, (x, y) in enumerate(zip(target, here)):
            if q is not None:
                e = (y - q[i]) * (1.0 if x > y else -1.0) if abs(x - y) > 1e-9 else abs(y - q[i])
                self.behind[i] += min(1.0, FLOW_PERIOD / FLOW_CATCH) * (e - self.behind[i])
            extra = max(0.0, self.behind[i] - FLOW_NOISE) / FLOW_LEAD if q is not None else 0.0
            vel.append(min(max(abs(x - y) / FLOW_LEAD + extra, STILL_SPEED), self.vmax))
        t0 = time.time()
        self.g2.flow_target = target       # from here on every way out of the run holds on the path (ScoopG2.stop)
        if self.vel_was is not None:      # a velocity changes no faster than the plan's joint acceleration limit
            step = self.a_max * max(t0 - self.vel_was[0], FLOW_PERIOD)
            vel = [min(max(v, w - step), w + step) for v, w in zip(vel, self.vel_was[1])]
        self.vel_was = (t0, vel)
        self.g2.send(target, tuple(vel), FLOW_LEAD + 2.0, detail)
        return time.time() - t0

    def _advance(self, dt: float, want: float | None, caps: list) -> None:
        """Move the command on by dt of real time: the time scale goes toward `want` no faster than the ramps and
        the plan's joint acceleration limits allow (None: straight to rest), stays under every braking curve in
        `caps`, and the command does not pass the first stop of those."""
        n = max(1, math.ceil(dt / FLOW_SUB))
        for _ in range(n if dt > 0 else 0):
            h = dt / n
            # The range of dr/dt depends on where the step is and on r, and the plan's accelerations jump inside a
            # step (a corner begins, the time law's own steps): it is the range that BOTH ends of the step allow
            # (just inside it), the far end with the r and the place the first guess gives; as brake_curve does.
            lo, hi = self.p.rdot_bounds(self.tau + 1e-9, self.rate, chassis=False)
            for _ in range(2):
                if want is None:                         # an abort: all the deceleration the limits allow
                    step = lo
                else:
                    step = min(max((want - self.rate) / h, max(lo, -FLOW_RAMP_DOWN)), min(hi, FLOW_RAMP_UP))
                new = min(max(self.rate + step * h, 0.0), 1.0)
                far = self.tau + 0.5 * (self.rate + new) * h
                lo2, hi2 = self.p.rdot_bounds(max(far - 1e-9, self.tau), new, chassis=False)
                lo, hi = min(max(lo, lo2), 0.0), max(min(hi, hi2), 0.0)
            t_cap = min(c.t_stop for c in caps)
            for _ in range(3):
                new = min(new, min(c(self.tau + 0.5 * (self.rate + new) * h) for c in caps))
            tau = min(self.tau + 0.5 * (self.rate + new) * h, t_cap)
            if t_cap - tau < FLOW_SNAP:
                tau, new = t_cap, 0.0
            self.tau, self.rate = tau, new

    def piece(self, a: int, b: int) -> float:
        """Drive the motion from its rest on waypoint a to rest on waypoint b. Returns the largest measure seen.
        Whatever ends it early (an abort, Ctrl-C, an error) brakes the arms along the path first."""
        try:
            worst = self._piece(a, b)
            self.rate = 0.0
            return worst
        except BaseException:
            self.g2.braked = self.brake()
            raise

    def _piece(self, a: int, b: int) -> float:
        p, fr, g2 = self.p, self.fr, self.g2
        self.tau, self.rate, self.t_piece = p.t_leave(a), 0.0, p.t_leave(a)
        self.behind, late_row = [0.0] * len(COMMANDED), 0
        self._mark(time.time(), rest=True)
        end = p.brake_curve(p.t_arrive(b), self.tau, chassis=False)
        # the waypoints inside the piece the command may have to wait before: the end of every chassis leg (_may_pass)
        gates = {d + 1: p.brake_curve(p.t_arrive(d + 1), self.tau, chassis=False) for d in self.drives
                 if a <= d and d + 1 < b}
        want, worst, q = fr.rate, 0.0, None
        if p.motion(self.tau)[1] == 0.0:                 # a rest of the plan itself: its own time law starts from rest
            self.rate = fr.rate
        now = time.time()
        last = read_at = changed_at = wait_from = now
        occ_was = grow = 0.0
        lates: list[bool] = []
        blocked = 0.0
        while True:
            now = time.time()
            before, q = q, g2.read()
            self.q_seen = q
            if (now - read_at - blocked) * self.rate > FLOW_READ_GAP:
                raise Abort(f"{now - read_at - blocked:.3f} s between two joint state reads, {self.where()}: the joint "
                            f"states come too slowly to watch a flowing motion (more than {FLOW_READ_GAP} s at the "
                            "plan's speed)")
            read_at = now
            if fr.mode == "full":
                self.span = self._span()
            self.caps = [end] + [c for k, c in gates.items() if c.t_stop >= self.tau and not self._may_pass(k)]
            is_late = now - last > FLOW_LEAD + 0.5 * FLOW_PERIOD
            lates = (lates + [is_late])[-FLOW_LATE_WINDOW:]
            if is_late:
                # the last target ran out before this request: the arms are on it, or coming to rest on it. Go on
                # from there, from rest. Counted whatever the time scale was (a request after a late one finds it 0)
                self.late, late_row = self.late + 1, late_row + 1
                LOG.warning("  a request came %.0f ms after the one before, %s: the motion starts again from the last "
                            "target", (now - last) * 1e3, self.where())
                self.rate = 0.0
                self._mark(now, rest=True)
                slow = (f"more than {FLOW_LEAD * 1e3:.0f} ms after the one before (the last {(now - last) * 1e3:.0f} "
                        f"ms), {self.where()}: reading the joints and sending a request take too long to stream a "
                        f"motion every {FLOW_PERIOD * 1e3:.0f} ms")
                if late_row >= FLOW_LATE_ROW:
                    raise Abort(f"{late_row} requests in a row came {slow}")
                if sum(lates) >= FLOW_LATE_MANY:
                    raise Abort(f"{sum(lates)} of the last {len(lates)} requests (not in a row) came {slow}")
            else:
                late_row = 0
                self._advance(now - last, want, self.caps)
                self._mark(now)
            last = self.t_last = now
            self.chassis(q, b)
            occ, s_m, j = self.occupancy(q, a, b)
            worst = max(worst, occ)
            if occ > ABORT_SHARE:
                raise Abort(f"the joints left the planned path {self.where()}: they use {occ:.2f} of the bound of the "
                            f"move to {self.segs[j].name} (abort at {ABORT_SHARE}): "
                            f"{worst_joints(self.segs[j].rows, self._off(q, j))}")
            # a move with the arms still (the chassis alone under way) shows the same readings in a healthy robot
            moving = self.rate * max(abs(v) for v, _, _ in p.rows(self.cmd)[:len(COMMANDED)]) > STILL_SPEED
            if q != before or not moving or blocked:
                changed_at = now
            elif now - changed_at >= FROZEN:
                raise Abort(f"the joint readings have not changed at all for {now - changed_at:.2f} s {self.where()}, "
                            "while the arms are commanded to move: the joint states are frozen (or no joint moves); "
                            "the posture is not known")
            # slower while the joints use much of the bound, or lag so far along the path that the next corner
            # would take them there
            # ... or are on the way there: the use of the bound FLOW_LOOK from now at the rate it grows (smoothed)
            grow += min(1.0, FLOW_PERIOD / FLOW_CATCH) * (max(0.0, occ - occ_was) / FLOW_PERIOD - grow)
            occ_was = occ
            use = occ + self.corner_ahead(s_m, b) + grow * FLOW_LOOK
            want = fr.rate * min(1.0, max(FLOW_MIN_RATE, 1.0 - (1.0 - FLOW_MIN_RATE) * (use - FLOW_SLOW_SHARE)
                                          / (ABORT_SHARE - FLOW_SLOW_SHARE)))
            if fr.mode == "full":
                arm, cha, apart = self.lags(s_m)          # apart above 0: the chassis is behind the arms
                if abs(apart) > FLOW_LAG_ABORT * fr.lag:
                    raise Abort(f"arms and chassis are {abs(apart):.2f} s of plan time apart across a waypoint "
                                f"{self.where()} (the {'chassis' if apart > 0 else 'arms'} behind; against the command "
                                f"the arms are {arm:+.2f} s and the chassis {cha:+.2f} s behind): the plan was checked "
                                f"for {fr.lag:g} s, and the run aborts at {FLOW_LAG_ABORT:g} of that")
                want *= min(1.0, max(0.0, (FLOW_LAG_STOP * fr.lag - apart) / ((FLOW_LAG_STOP - FLOW_LAG_SLOW) * fr.lag)))
            if self.tau >= end.t_stop and self.rate == 0.0 and self.cmd >= self.tau:
                break
            if self.rate > 0:
                wait_from = now
            elif now - wait_from > rp.CHASSIS_TIMEOUT:
                raise Abort(f"the motion has waited {now - wait_from:.0f} s {self.where()} and cannot go on (the "
                            "chassis leg before it did not finish, or its stop pose was not read)")
            self.waited += FLOW_PERIOD if self.rate == 0.0 and self.tau > self.t_piece else 0.0
            blocked = self._request(q, f"g2_scoop:{p.names[min(j + 1, p.n)]}[flow]")
            time.sleep(max(0.0, FLOW_PERIOD - (time.time() - now)))
        return max(worst, self._arrive(a, b))

    def _arrive(self, a: int, b: int) -> float:
        """At rest on waypoint b: wait for the chassis leg that ends there, then for the joints to stay on the
        posture for DWELL inside ARRIVE_SHARE of the bound of the move before and the move after."""
        p, g2 = self.p, self.g2
        end = p.posture(p.S[b])
        rows = self.segs[b - 1].rows + (self.segs[b].rows if b < self.fr.last else ())
        worst, arrived, t0 = 0.0, None, time.time()
        moved = self.q_seen                  # the last reading while the target moved
        same = moved is not None
        self.caps = [p.brake_curve(self.tau, self.tau, chassis=False)]
        while True:
            now = time.time()
            q = g2.read()
            same = same and q == moved
            busy = self.leg is not None
            self.chassis(q, b)
            occ, _, j = self.occupancy(q, a, b)
            worst = max(worst, occ)
            if occ > ABORT_SHARE:
                raise Abort(f"the joints left the planned path at rest on {p.names[b]}: they use {occ:.2f} of the "
                            f"bound of the move to {self.segs[j].name} (abort at {ABORT_SHARE}): "
                            f"{worst_joints(self.segs[j].rows, self._off(q, j))}")
            legs_done = self.leg is None and all(d in self.done for d in self.drives if a <= d < b)
            e = [x - y for x, y in zip(q, end)]
            if busy and self.leg is None:
                t0 = now
            if legs_done and measure(rows, e) <= ARRIVE_SHARE:
                if arrived is None or measure(rows, [x - y for x, y in zip(q, arrived[1])]) > REST_SHARE:
                    arrived = (now, q)
                elif now - arrived[0] >= DWELL:
                    return worst
            else:
                arrived = None
            if now - t0 > (rp.CHASSIS_TIMEOUT if not legs_done else SETTLE_TIMEOUT):
                if not legs_done:
                    raise Abort(f"the chassis leg that ends on {p.names[b]} did not finish (or was never started: the "
                                f"joints were not inside its bound) {now - t0:.0f} s after the arms came to rest there")
                if same:
                    raise Abort(f"the joint readings have not changed at all since the target was still moving, "
                                f"{now - t0:.1f} s ago, and are off the rest posture on {p.names[b]} "
                                f"({worst_joints(rows, e)}): the joint states are frozen; the posture is not known")
                raise Abort(f"the joints do not come to rest on {p.names[b]}, {now - t0:.1f} s after the command did: "
                            f"there they use {measure(rows, e):.2f} of the bound of the moves that meet there "
                            f"({ARRIVE_SHARE} is needed: {worst_joints(rows, e)})")
            self._mark(now)
            self._request(q, f"g2_scoop:{p.names[b]}[flow rest]")
            time.sleep(max(0.0, FLOW_PERIOD - (time.time() - now)))

    def brake(self) -> str:
        """An abort in motion: cancel the chassis task, then take the time scale to 0 as fast as the plan's
        acceleration limits allow, the command staying on the planned path and before every stop it was held
        to. The hold at that last target is ScoopG2.stop's, which follows. Returns what was done, for the message."""
        g2, p = self.g2, self.p
        try:
            if g2.legs_started:
                g2.cancel_chassis()
            if self.rate <= 0.0:
                return ""
            t0 = time.time()
            s0, caps = p.s_at(self.tau), self.caps or [p.brake_curve(p.duration, chassis=False)]
            while self.rate > 0.0 and time.time() - t0 < FLOW_BRAKE_TIMEOUT:
                # the law goes on from the last request, by the time that has really passed since it
                time.sleep(max(0.0, FLOW_PERIOD - (time.time() - self.t_last)))
                now = time.time()
                if now - self.t_last > FLOW_LEAD + 0.5 * FLOW_PERIOD:
                    self.rate = 0.0                      # the last target ran out: the arms are at rest on it
                    self._mark(now, rest=True)
                    break
                self._advance(now - self.t_last, None, caps)
                self._mark(now)
                self.t_last = now
                try:
                    q = g2.read()
                except BaseException:
                    q = None
                self._request(q, "g2_scoop:flow brake")
            self.cmd = self.tau
            return (f"The arms were braked along the planned path: the command came to rest {time.time() - t0:.2f} s "
                    f"and {p.s_at(self.tau) - s0:.3f} rad of path later, {self.where()}.")
        except BaseException as exc:
            return f"Braking the arms along the planned path FAILED ({type(exc).__name__}: {exc})."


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
def _allows(seg: Seg) -> str:
    every, one = seg.allows
    return f"abort at {every * 1e3:.1f} mrad off on every joint or {one * 1e3:.1f} on the most critical one"


def describe(step: Step, total: int = 0) -> str:
    d = step.dense
    nr = f"{step.number}/{total} " if total else ""
    arm = f"{d.duration:5.1f}s in {d.n} waypoints {d.spacing:.4f} rad apart, {_allows(step.seg)}" if d else ""
    if step.kind == "arm":
        rest = f", then rests {step.seg.hold:g} s" if step.seg.hold > 0 else ""
        return f"{nr}[arms   ] -> {step.name:18s} {arm}{rest}: {step.seg.note}"
    dx, dy, dyaw = step.seg.rel
    leg = f"relative_move dx={dx:+.3f} m dy={dy:+.3f} m dyaw={math.degrees(dyaw):+6.1f} deg in {len(step.legs)} part(s)"
    if step.kind == "combo":
        return f"{nr}[combo  ] {step.name:21s} {leg}, arms meanwhile {arm}: {step.seg.note}"
    return f"{nr}[chassis] {step.name:21s} {leg}, arms hold ({_allows(step.seg)}): {step.seg.note}"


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


def start_error(plan: ScoopPlan, every: list[Step], first: Step) -> tuple[float, float]:
    """The chassis pose error the plan accepts at the place where the run starts."""
    return plan.start_error if first.number == 1 else every[first.number - 2].seg.stop_error


def stops(plan: ScoopPlan, steps: list[Step], every: list[Step]) -> list[str]:
    """The chassis pose error the plan accepts: where the run starts and after each chassis leg."""
    if not steps:
        return []
    here = start_error(plan, every, steps[0])
    return ([f"start: within {here[0] * 100:g} cm and {here[1]:g} deg"]
            + [f"after {s.name}: within {s.seg.stop_error[0] * 100:g} cm and {s.seg.stop_error[1]:g} deg"
               for s in steps if s.legs])


WARNINGS = (
    "The plan's bin height, cutout, sill and product level are the model's: confirm each against the real bin "
    "before any move over the bin. A higher sill or product surface than planned is a collision.",
    "The lip depth holds for joints in step and an empty scoop. In the replay 1 kg in a scoop took it about "
    "20 mm deeper. The in-step bound protects clearances only: inside it the pitch of a loaded scoop and the "
    "height of the lip can still be off by what the table above says, and the runner does not abort for that.",
    "The chassis stop pose is not measured by the runner unless --pose-call is given; the arm moves were checked "
    "only with the chassis inside the pose error listed for each stop.",
    "A steady joint error is not subtracted: it uses up the bound. The plan lists the moves that leave a robot "
    "with 3 mrad on every joint (or 5 mrad on one) too little room (sync.moves_too_tight_for_the_steady_error).",
    "Not checked by the runner: spill, the ceiling above the unfold, people.",
)


def dry_run(plan: ScoopPlan, steps: list[Step], vmax: float, every: list[Step]) -> None:
    total = len(every)
    r, l = OPTIONS[plan.tool]
    LOG.info("DRY RUN: %s, %s (scoop %s on the right arm, %s on the left, no gripper), %s arm, layout measured: %s",
             plan.source.name, plan.tool, r, l, plan.expected_arm, plan.layout_measured)
    LOG.info("Camera mount the plan was made with: %s (%s)%s", plan.camera, CAMERAS[plan.camera],
             f", scoops {plan.doc['camera_plate_m'] * 1000:g} mm further out" if _finite(plan.doc.get("camera_plate_m")) else "")
    LOG.info("plan sha256 %s", plan.sha)
    LOG.info("Speed %.2f rad/s (cap %.1f). Arm moves are sent as in-step waypoints and watched against the line.",
             vmax, rp.MAX_SPEED)
    if not steps:
        LOG.info("No step in this window.")
        return
    LOG.info("The robot must be on the posture where %s starts. Moves %d to %d of %d.", steps[0].phase,
             steps[0].number, steps[-1].number, total)
    LOG.info("Where the robot must stand:")
    for line in start_place(plan, every, steps[0]):
        LOG.info("  %s", line)
    later = stations(plan)
    if later:
        LOG.info("Later stations of the plan (chassis centre, same frame):")
        for line in later:
            LOG.info("  %s", line)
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
        on_all, on_one = min(s.seg.allows[0] for s in g), min(s.seg.allows[1] for s in g)
        text = (f"{sum(d.duration for d in ds):6.1f} s, {sum(d.n for d in ds):5d} waypoints "
                f"{min(d.spacing for d in ds):.4f} to {max(d.spacing for d in ds):.4f} rad apart" if ds
                else "   arms hold") + f", abort at {on_all * 1e3:.1f} mrad on every joint / {on_one * 1e3:.1f} on one"
        for s in legs:
            dx, dy, dyaw = s.seg.rel
            text += (f"; chassis dx={dx:+.3f} m dy={dy:+.3f} m dyaw={math.degrees(dyaw):+.1f} deg"
                     + (" with the arms moving" if s.kind == "combo" else ""))
        rests = sum(s.seg.hold for s in g if s.kind == "arm")
        if rests > 0:
            text += f"; rests {rests:g} s on the end posture"
        flags = " [in the bin]" if any(s.seg.dig for s in g) else ""
        LOG.info("  %-16s %2d move(s) %s%s", g[0].phase, len(g), text, flags)
    ds = [s.dense for s in steps if s.dense]
    LOG.info("arm motion ~%.0f s at %.2f rad/s in %d waypoints (at most %.0f per second), plus %d chassis legs "
             "(%d with the arms moving)", sum(d.duration for d in ds), vmax, sum(d.n for d in ds),
             max((d.n / d.duration for d in ds), default=0.0), sum(1 for s in steps if s.legs),
             sum(1 for s in steps if s.kind == "combo"))
    slowed = [s for s in steps if s.dense and max(s.dense.velocities) < vmax * s.seg.scale - 1e-9]
    if slowed:
        LOG.info("%d move(s) run slower than asked, for joint states up to %.0f ms apart; the slowest: %s at %.3f rad/s",
                 len(slowed), STATE_PERIOD * 1e3, *min(((s.name, max(s.dense.velocities)) for s in slowed), key=lambda v: v[1]))
    LOG.info("Chassis pose error the plan accepts (the arm moves at a stop were checked only inside it):")
    for line in stops(plan, steps, every):
        LOG.info("  %s", line)
    tight = plan.doc["sync"].get("moves_too_tight_for_the_steady_error") or []
    LOG.info("Moves that leave a steady joint error of 3 mrad on every joint (or 5 on one) too little room: %s",
             "; ".join(f"{t.get('move')} ({t.get('limited_by')})" for t in tight) if tight else "none")
    carried = [s for s in steps if s.seg.carries and s.seg.at_bound is not None]
    if carried:
        LOG.info("Scoop loaded or in the product: the most the joints inside the abort limit can change (the runner "
                 "does NOT abort for these):")
        for s in carried:
            LOG.info("  %-18s scoop pitch up to %4.1f deg off, lip height up to %3.0f mm off", s.name,
                     ABORT_SHARE * s.seg.at_bound[0], ABORT_SHARE * s.seg.at_bound[1] * 1e3)
    if any(s.seg.dig for s in steps):
        LOG.info("The plan's bin and dig:")
        for line in bin_facts(plan):
            LOG.info("  %s", line)
    LOG.info("WARNINGS:")
    for wtext in WARNINGS:
        LOG.info("  - %s", wtext)


FLOW_WARNINGS = (
    "A flowing plan has run on the FAKE robot only. --execute on it is refused until the questions listed "
    "here are answered on the robot.",
    "At speed the runner cannot keep a joint that stops by itself inside the bound: it slows the motion when the "
    "joints use much of the bound and brakes along the path above the abort limit, and both take time. Start slow "
    "(--speed 0.05): the whole motion is then scaled down, on the same path.",
    "The acceleration limits the time scale is changed inside are those of the joints (the chassis runs each leg "
    "as one relative_move with the controller's own speed profile). The "
    "limit on the lip of a loaded scoop is kept by the plan's own timing; a change of the time scale adds (rate of "
    "change x lip speed) to it, which the runner cannot compute (it has no model of the robot).",
)


def flow_braked(plan: ScoopPlan, fr: FlowRun) -> list[str]:
    """The chassis leg ends of this run where the plan does not rest and the runner may bring the arms to rest:
    every one in mixed mode (the arms pass only when the leg has finished), the stations in full flow. With the
    fastest joint there and how long before it the brake begins, in plan time."""
    p, out = fr.path, []
    for d in range(fr.first, fr.last):
        k = d + 1
        if plan.segs[d].kind == "arm" or (fr.mode == "full" and k not in fr.stations):
            continue
        curve = p.brake_curve(p.t_arrive(k), p.t_leave(fr.first), chassis=False)
        if not curve.rest:
            fastest = max(abs(v) for v, _, _ in p.rows(p.t_arrive(k) - 1e-6, False))
            out.append(f"{p.names[k]} (joints up to {fastest:.2f} rad/s, braked in the last "
                       f"{p.t_arrive(k) - curve.ts[0]:.2f} s of plan time)")
    return out


def flow_piece_line(plan: ScoopPlan, fr: FlowRun, a: int, b: int) -> str:
    p, names = fr.path, fr.path.names
    plan_s = p.t_arrive(b) - p.t_leave(a)
    legs = [plan.segs[d].name for d in range(a, b) if plan.segs[d].kind != "arm"]
    after = []
    if p.hold(b) > 0:
        after.append(f"rests {p.hold(b):g} s")
    if fr.mode == "mixed" and b in fr.stations:
        after.append("chassis stop pose confirmed")
    return (f"{names[a]} -> {names[b]}: {b - a} move(s), {plan_s:.1f} s at the plan's speed"
            + (f", about {plan_s / fr.rate:.0f} s at this run's" if fr.rate < 1 else "")
            + (f"; chassis legs {', '.join(legs)}" if legs else "") + (f"; then {' and '.join(after)}" if after else ""))


def flow_plunge(plan: ScoopPlan, fr: FlowRun) -> int | None:
    """The move of the run that first plunges into the product."""
    return next((k for k in range(fr.first, fr.last) if plan.segs[k].phase == "PLUNGE"), None)


def flow_dry_run(plan: ScoopPlan, fr: FlowRun, vmax: float, every: list[Step], steps: list[Step],
                 pose_call: str | None = None) -> None:
    p = fr.path
    r, l = OPTIONS[plan.tool]
    LOG.info("DRY RUN of a FLOWING plan: %s, %s (scoop %s on the right arm, %s on the left, no gripper), %s arm, "
             "layout measured: %s", plan.source.name, plan.tool, r, l, plan.expected_arm, plan.layout_measured)
    LOG.info("Camera mount the plan was made with: %s (%s)%s", plan.camera, CAMERAS[plan.camera],
             f", scoops {plan.doc['camera_plate_m'] * 1000:g} mm further out" if _finite(plan.doc.get("camera_plate_m")) else "")
    LOG.info("plan sha256 %s", plan.sha)
    LOG.info("Mode: --flow %s. %s", fr.mode,
             "The motion rests where the plan rests and at the chassis stops before arm work; the stop pose is "
             "confirmed there." if fr.mode == "mixed" else
             "The motion rests only where the plan rests; the chassis pose is read every period (--pose-call).")
    LOG.info("Speed %.2f rad/s (cap %.1f): the plan's motion (%.1f s, joints up to %.2f rad/s) is driven at %.2f of its "
             "speed at most, on the same path.", vmax, rp.MAX_SPEED, p.duration, max(p.limits["joint_v"], p.limits["body_v"]),
             fr.rate)
    if not steps:
        LOG.info("No move in this window.")
        return
    LOG.info("The robot must be at rest on the posture of %s. Moves %d to %d of %d.", p.names[fr.first], fr.first + 1,
             fr.last, p.n)
    LOG.info("Where the robot must stand:")
    for line in start_place(plan, every, steps[0]):
        LOG.info("  %s", line)
    later = stations(plan)
    if later:
        LOG.info("Later stations of the plan (chassis centre, same frame):")
        for line in later:
            LOG.info("  %s", line)
    LOG.info("Runs between two rests (each is sent as one motion; --from / --until cut only here):")
    plunge = flow_plunge(plan, fr)
    for a, b in fr.pieces:
        LOG.info("  %s%s%s", flow_piece_line(plan, fr, a, b), " [in the bin]" if any(plan.segs[k].dig for k in range(a, b)) else "",
                 f" [{DIG_PHRASE} is typed before this run: it plunges]" if plunge is not None and a <= plunge < b else "")
    inner = [plan.segs[d].name for d in range(fr.first, fr.last) if plan.segs[d].kind != "arm" and d + 1 not in fr.stops]
    if fr.mode == "mixed" and inner:
        LOG.info("Inside a run the arms pass the end of a chassis leg only when that leg has finished; while it has "
                 "not, they brake to rest there along the path: %s", ", ".join(inner))
        LOG.info("The chassis stops at those ends cannot be confirmed by the operator (the motion does not rest "
                 "there): --execute needs --pose-call, which reads them and aborts on a stop outside the accepted "
                 "error.")
    if not pose_call:
        LOG.info("This dry run has no --pose-call: --execute would be refused for that alone (a flowing plan needs "
                 "a pose source for the chassis stops inside a run, in --flow mixed too).")
    braked = flow_braked(plan, fr)
    if braked:
        LOG.info("NOT KEPT by a stop the plan did not plan: the plan passes these chassis leg ends with the arms "
                 "moving, and the runner brakes the arms to rest there (inside the joint acceleration limits, on the "
                 "checked path) until it may go on: %s. The limit on the lip acceleration of a loaded scoop is kept "
                 "by the plan's own timing only; a brake this short can be outside it where a scoop is loaded (the runner has no model to compute it). Planner "
                 "change that removes this: make these waypoints rests of the plan (timing.flow.stops).",
                 "; ".join(braked))
    LOG.info("Chassis pose error the plan accepts (the arm moves at a stop were checked only inside it):")
    for line in stops(plan, steps, every):
        LOG.info("  %s", line)
    tight = flow_tight(plan, fr)
    LOG.info("Moves that a steady joint error of %g mrad on every joint takes above %g of their bound: %s",
             FLOW_STEADY * 1e3, FLOW_TIGHT_SHARE, "" if tight else "none")
    for t in tight:
        LOG.info("  %s", tight_line(t))
    carried = [s for s in steps if s.seg.carries and s.seg.at_bound is not None]
    if carried:
        LOG.info("Scoop loaded or in the product: the most the joints inside the abort limit can change (the runner "
                 "does NOT abort for these): scoop pitch up to %.1f deg off, lip height up to %.0f mm off (the largest "
                 "of %d moves)", ABORT_SHARE * max(s.seg.at_bound[0] for s in carried),
                 ABORT_SHARE * max(s.seg.at_bound[1] for s in carried) * 1e3, len(carried))
    if any(s.seg.dig for s in steps):
        LOG.info("The plan's bin and dig:")
        for line in bin_facts(plan):
            LOG.info("  %s", line)
    open_ = [k for k in FLOW_QUESTIONS if k not in FLOW_ANSWERED]
    LOG.info("Real execution of a flowing plan: %s", "open" if not open_ else "REFUSED. Not known about the controller:")
    for k in open_:
        LOG.info("  - %s: %s", k, FLOW_QUESTIONS[k])
    LOG.info("WARNINGS:")
    for wtext in FLOW_WARNINGS + WARNINGS:
        LOG.info("  - %s", wtext)


def bounds_table(plan: ScoopPlan) -> list[str]:
    """Per planned move: the chassis pose error its bound was computed for, what the bound allows, what a steady
    error of 3 mrad on every joint / 5 mrad on one uses of it, and the least true distance the planner measured
    with the joints on the bound."""
    out = ["move | accepted chassis pose error | bound: mrad on every joint / on the most critical one | steady 3 mrad "
           "all / 5 mrad one use | least true distance on the bound (its floor), pair, chassis"]
    for seg, sg in zip(plan.segs, plan.doc["segments"]):
        sync = sg["sync"]
        pe, least, st = sync.get("pose_error") or {}, sync.get("least_true_distance"), sync.get("steady_error_share") or {}
        every = min(1.0 / max(sum(w) for w in seg.rows), JOINT_CAP)
        one = min(1.0 / max(max(w) for w in seg.rows), JOINT_CAP)
        dist = (f"{least['distance_m'] * 1e3:.1f} mm ({least['floor_m'] * 1e3:.0f}), {least['pair']}, {least['chassis']}"
                if least else "nothing near")
        out.append(f"{sg['frm']} -> {sg['to']} | {pe.get('m', 0) * 100:g} cm, {pe.get('deg', 0):g} deg | "
                   f"{every * 1e3:.1f} / {one * 1e3:.1f} | {st.get('all_joints', 0):.2f} / {st.get('one_joint', 0):.2f} | {dist}")
    return out


def _reason(exc: BaseException) -> tuple[str, int]:
    if isinstance(exc, KeyboardInterrupt):
        return "stopped by the operator (Ctrl-C)", 130
    if isinstance(exc, Abort):
        return str(exc), 2
    if isinstance(exc, EOFError):
        return "the input ended at a prompt (no terminal, or Ctrl-D): the runner needs an operator at each prompt", 2
    return f"unexpected error, {type(exc).__name__}: {exc}", 3


def run_flow(g2: ScoopG2, plan: ScoopPlan, fr: FlowRun, every: list[Step], pose: PoseSource | None, vmax: float,
             no_step: bool, first: Step) -> int:
    """The motion of a flowing plan, one run between two rests at a time. An exception leaves with `flow_at`: where
    in the run it was, for the abort message."""
    p, at = fr.path, "before the flowing motion was sent"
    try:
        steady_screen(plan, fr, [x - y for x, y in zip(g2.read(), first.seg.qa)])
        for t in flow_tight(plan, fr):
            LOG.warning("tight for a steady joint error: %s", tight_line(t))
        drv = FlowDriver(g2, plan, fr, every, pose, vmax)
        plunge, worst = flow_plunge(plan, fr), 0.0
        for a, b in fr.pieces:
            run = f"the run {p.names[a]} -> {p.names[b]} (moves {a + 1} to {b} of {p.n})"
            at = f"before {run} was sent"
            LOG.info(flow_piece_line(plan, fr, a, b))
            if plunge is not None and a <= plunge < b:
                _require(input(f"  This run holds the FIRST PLUNGE into the product ({plan.segs[plunge].name}) and does not stop before it. "
                               f"Type {DIG_PHRASE}: "), DIG_PHRASE)
            elif not no_step:
                input("  Enter = send this run (E-STOP to stop it), Ctrl-C = abort before sending ")
            g2.check_ok()
            at, t0 = f"in {run}", time.time()
            dev = drv.piece(a, b)
            worst = max(worst, dev)
            LOG.info("  largest use of the plan's bound: %.0f %% (abort at %.0f %%); %.1f s (the plan's own timing: %.1f s)",
                     100 * dev, 100 * ABORT_SHARE, time.time() - t0, p.t_arrive(b) - p.t_leave(a))
            if p.hold(b) > 0:
                at = f"in the rest after {run}"
                g2.rest(every[b - 1])
            if fr.mode == "mixed" and b in fr.stations:
                at = f"after {run}, at the check of the chassis stop"
                check_pose(every[b - 1], pose)
        LOG.info("done; the largest use of the plan's bound in the run was %.0f %%; %d late request(s); the command "
                 "stood still for %.1f s inside the runs", 100 * worst, drv.late, drv.waited)
        return 0
    except BaseException as exc:
        try:
            exc.flow_at = at
        except Exception:
            pass
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, required=True, help="a plan of plan_scoop.py")
    ap.add_argument("--scoops", choices=list(SCOOPS), help="the scoops on the robot: A, B, or AB (A right, B left)")
    ap.add_argument("--camera", choices=list(CAMERAS),
                    help="the camera mount on the robot: none, forearm, or flange (the plate stacked on the flange)")
    ap.add_argument("--execute", action="store_true", help="move the real robot")
    ap.add_argument("--speed", type=float, default=DEFAULT_SPEED, help="peak joint speed, rad/s (refused above 0.5)")
    ap.add_argument("--replay-report", type=Path, help="replay.py's report of this plan (required with --execute)")
    ap.add_argument("--from", dest="start", metavar="PHASE", help="start at the first move of this phase")
    ap.add_argument("--until", metavar="PHASE", help="stop BEFORE the first move of this phase")
    ap.add_argument("--sequential", action="store_true", help="arms first, then chassis, on legs planned with both")
    ap.add_argument("--flow", choices=["mixed", "full"],
                    help="a flowing plan (plan_scoop.py --flow): mixed (default) rests at the bin and at the hopper and "
                         "confirms the stop pose there; full does not rest there and needs --pose-call")
    ap.add_argument("--pose-call", metavar="Class.method",
                    help="GDK getter of the chassis pose (x, y, yaw), read after every chassis leg")
    ap.add_argument("--bounds", action="store_true", help="dry run: also print the in-step bound of every move")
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
        check_camera(plan, args.camera, needed=args.execute)
        vmax = check_speed(args.speed)
        if args.replay_report is not None:
            check_replay_report(args.replay_report, plan)
        elif args.execute:
            raise Abort("--execute needs --replay-report: the report of this plan's physics replay (replay.py), "
                        "made at 0.5 rad/s or less without the velocity feed-forward")
        fr = None
        if plan.flow is None:
            if args.flow:
                raise Abort(f"--flow {args.flow}: {args.plan.name} is not a flowing plan (plan_scoop.py --flow); it is "
                            "driven move by move, with a stop at every waypoint")
            every = plan_steps(plan, vmax, args.sequential)
            steps, total = window(every, args.start, args.until), len(every)
        else:
            if args.sequential:
                raise Abort("--sequential is for plans driven move by move: a flowing plan moves the arms while the "
                            "chassis drives, and its timing ties the two together")
            fr = flow_run(plan, args.flow or "mixed", vmax, args.start, args.until, args.pose_call)
            every, total = flow_steps(plan), len(plan.segs)
            steps = every[fr.first:fr.last]
            if steps:               # the run starts on the path's own posture there (a rounded corner's middle)
                steps[0] = replace(steps[0], seg=replace(steps[0].seg, qa=fr.path.posture(fr.path.S[fr.first])))
        if args.no_step and not args.i_have_run_this_before:
            raise Abort("--no-step needs --i-have-run-this-before (run step-by-step first)")
        if args.execute and not steps:
            raise Abort("no step between --from and --until")
        if args.execute and fr is not None:
            flow_pose_gate(args.pose_call)
            flow_gate()
            refuse_under_steady(plan, fr)
    except Abort as exc:
        LOG.error("ABORT: %s", exc)
        return 2
    except Exception as exc:               # a plan or report that cannot be read as one
        LOG.error("ABORT: the plan or the replay report could not be read (%s: %s); nothing was sent",
                  type(exc).__name__, exc)
        return 2
    if not args.execute:
        if fr is not None:
            flow_dry_run(plan, fr, vmax, every, steps, args.pose_call)
        else:
            dry_run(plan, steps, vmax, every)
        if args.bounds:
            for line in bounds_table(plan):
                LOG.info(line)
        return 0

    g2, at = None, "before the first move"
    try:
        import agibot_gdk  # only available on the robot / GDK dev PC

        g2 = ScoopG2(agibot_gdk)
        g2.require_control_mode(args.control_mode)
        g2.check_ok()
        rp.verify_arm(g2, plan, args.confirm_arm)
        verify_no_gripper(g2, plan)
        if not plan.layout_measured and not args.accept_assumed_layout:
            raise Abort("plan was made with an ASSUMED layout (bin, destination, start pose); measure, re-plan, "
                        "or pass --accept-assumed-layout")
        first = steps[0]
        e = [x - y for x, y in zip(g2.read(), first.seg.qa)]
        if measure(first.seg.rows, e) > 1.0:
            raise Abort(f"the robot is not on the posture where {first.phase} starts, within the plan's bound for "
                        f"that move ({worst_joints(first.seg.rows, e)}). There is no checked way there from another "
                        "posture")
        pose = PoseSource(agibot_gdk, args.pose_call) if args.pose_call else None
        chassis = any(s.legs for s in steps)
        LOG.info("plan sha256 %s", plan.sha)
        for line in start_place(plan, every, first):
            LOG.info(line)
        confirm_start_place(plan)
        for line in stops(plan, steps, every):
            LOG.info("chassis pose error the plan accepts, %s", line)
        if pose is not None and chassis:
            acc = start_error(plan, every, first)
            off = start_offset(input(
                f"{pose.call} is compared with the plan from here on, so the runner must know where the chassis "
                f"stands now. Measure it against its floor mark for the start of {first.phase} and type the "
                f"{START_OFFSET}: cm ahead, cm to the left, deg to the left (for example 0.5 -1 0.3; within "
                f"{acc[0] * 100:g} cm and {acc[1]:g} deg): "), acc)
            pose.set_anchor(first.seg.base_a, off)
            LOG.info("chassis pose source: %s (now %s), taken as %.1f cm ahead, %.1f cm left and %.1f deg left of "
                     "where %s starts; every later stop is compared with the plan's own place", pose.call,
                     tuple(round(v, 3) for v in pose.anchor[0]), off[0] * 100, off[1] * 100, math.degrees(off[2]),
                     first.phase)
        elif chassis:
            LOG.info("chassis pose source: NONE. After every chassis leg the run stops for the operator to check "
                     "the stop against a floor mark (%s).", POSE_PHRASE)
        if any(s.seg.dig for s in steps):
            LOG.info("This run goes into the bin. The plan assumes:")
            for line in bin_facts(plan):
                LOG.info("  %s", line)
            _require(input(f"Compare each line with the real bin (tape measure). Type {BIN_PHRASE}: "), BIN_PHRASE)
        _require(input(f"A move cannot be cancelled from software once sent. Keep a hand on the hardware "
                          f"E-STOP and type {rp.ESTOP_PHRASE}: "), rp.ESTOP_PHRASE)
        if chassis:
            here = start_error(plan, every, first)
            _require(input(f"Chassis legs follow. Confirm the robot was relocalized on the G02 Pad and stands "
                              f"where {first.phase} starts in the plan, within {here[0] * 100:g} cm and {here[1]:g} deg; "
                              "type RELOCALIZED: "), "RELOCALIZED")
        at = f"while bringing the joints onto the first posture, before move {first.number} of {total} ({first.name})"
        g2.settle(first)
        if fr is not None:
            return run_flow(g2, plan, fr, every, pose, vmax, args.no_step, first)
        plunged, worst = False, 0.0
        for s in steps:
            at = f"before move {s.number} of {total} ({s.name}) was sent"
            LOG.info(describe(s, total))
            if s.phase == "PLUNGE" and not plunged:
                _require(input(f"  The next move is the FIRST PLUNGE into the product. Type {DIG_PHRASE}: "),
                            DIG_PHRASE)
                plunged = True
            elif not args.no_step:
                input("  Enter = send this step (E-STOP to stop it), Ctrl-C = abort before sending ")
            g2.check_ok()
            at = f"in move {s.number} of {total} ({s.name})"
            if s.kind == "arm":
                dev = g2.move_in_step(s)
                if s.seg.hold > 0:
                    at = f"in the rest after move {s.number} of {total} ({s.name})"
                    g2.rest(s)
            elif s.kind == "combo":
                dev = g2.combo(s)
            else:
                g2.drive(s)
                dev = None
            if dev is not None:
                worst = max(worst, dev)
                LOG.info("  largest deviation from the line: %.0f %% of the plan's bound (abort at %.0f %%)",
                         100 * dev, 100 * ABORT_SHARE)
            if s.legs:
                at = f"after move {s.number} of {total} ({s.name}), at the check of the chassis stop"
                check_pose(s, pose)
        LOG.info("done; the largest deviation of the run was %.0f %% of the plan's bound", 100 * worst)
        return 0
    except BaseException as exc:
        if isinstance(exc, (SystemExit, GeneratorExit)):
            raise
        reason, code = _reason(exc)
        at = getattr(exc, "flow_at", at)
        try:
            done = g2.stop() if g2 is not None else "The robot was not connected; nothing was sent."
        except BaseException as exc2:
            done = f"Stopping the robot FAILED ({type(exc2).__name__}: {exc2}): use the hardware E-STOP."
        LOG.error("ABORT %s: %s. %s %s", at, reason, done, NEXT)
        LOG.debug("traceback", exc_info=exc)
        return code
    finally:
        if g2 is not None:
            g2.close()


if __name__ == "__main__":
    sys.exit(main())
