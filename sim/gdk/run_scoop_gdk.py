"""Run a scoop cycle plan of plan_scoop.py (Rev F2 scoops bolted to both arm flanges) on a real G2 via GDK.

It shares the GDK wrapper, the chassis legs and the gates of run_poc_gdk.py, and sends no gripper command at
all. It has not run on a robot. Default is a DRY RUN that prints the phases; real motion needs --execute, and
--execute is REFUSED for every plan until the questions in SERVO_QUESTIONS are answered on the robot (a small
test, written down in docs/SCOOP_CYCLE.md), and for a flowing plan until those in FLOW_QUESTIONS are too.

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

How the arms and the torso are moved: ONE way, for every plan. All joint motion is a stream of position targets
through joint_servo_control, one every SERVO_PERIOD (100 Hz, what that interface expects), in its normal mode.
The low-latency channel has no collision protection and is never asked for. joint_control_request is NOT used
by this runner at all: it is a planned move (slow to start, and a request that arrives while one is being
planned is dropped), so a stream of targets through it does not work.

- A target is a posture on the checked path, all joints at the same fraction of the move: in step by
  construction. No velocity is sent (the interface does not use one), so the timing of the motion is the timing
  of the targets: the time law is integrated in true time, the target of a request is the law's posture at the
  moment it is sent, and so the SENT targets keep the acceleration limits and rest exactly on a stop.
- The time law. A flowing plan (plan_scoop.py --flow) brings its own (timing.flow). A plan driven move by move
  (and a preparation plan) gets one from the runner (flow_path.step_flow): every move a run of its own on the
  plan's straight line, at rest at both ends, the fastest joint at the move's speed (--speed, the plan's
  speed_scale, and slow enough that between two joint state reads STATE_PERIOD apart the joints travel at most
  READ_SHARE of the bound), reached in STEP_RAMP and never above STEP_ACCEL.
- Both are driven at a time scale r <= 1 (FlowDriver): r is lowered while the joints use much of the bound or
  lag along the path, and changes only as fast as the acceleration limits allow. Nothing waits for "arrived"
  inside a run; at its end the joints must stay on the end posture for DWELL, within ARRIVE_SHARE of the bound
  of this move and of the next.
- Pacing. Requests go out on an absolute grid of slots SERVO_PERIOD apart. A slot that is already over is
  skipped, never made up for: two targets never go out in a burst. A request up to SERVO_GAP after the one before
  goes on with the law in true time (the step is larger, the speed is the same). A later one finds the arm at
  rest on the last target: the law starts again from rest there (no jump, no way back). A stream that cannot
  keep its pace is stopped, whatever holds it up: SERVO_LATE_MANY late targets within SERVO_LATE_SPAN abort, and so
  do SERVO_SLOW_MANY gaps above SERVO_SLOW_GAP among the last SERVO_SLOW_WINDOW. One lost slot now and then is
  accepted. No single request may move a joint more than
  SERVO_STEP from the one before (or the first of a stream from the measured posture): it is refused, not sent.
- When the stream stops, the arm is assumed to keep the last target (to be confirmed on the robot). So
  between two runs, at a prompt, in a rest (hold_s) and during a chassis leg with the arms still, nothing is
  sent, and the joints are watched against the bound. Every way out (abort, Ctrl-C, error) brakes the target to
  rest ALONG the checked path as fast as the acceleration limit allows, cancels the chassis task and sends
  nothing more: the last target, which is on the path, stands. No hold at a joint reading is ever sent.
- Before anything moves, every posture of the plan is held against the joint limits of the servo interface
  (SERVO_LIMITS, SERVO_LIMIT_MARGIN inside them): a target outside them makes the request raise. The joints
  must be on the plan's first posture within the first move's bound; they are then brought onto it by a short
  stream that starts at the measured posture.
- Torque guard, always on in --execute (no option turns it off). Every joint state read carries the joint
  effort. Per arm joint it is held against TORQUE_SHARE of the rated torque (--torque-share lowers it; above
  TORQUE_SHARE_MAX is refused): the median of the last TORQUE_FILTER samples above the limit trips (one sample
  alone does not, the delay is two samples), and one sample at TORQUE_HARD of rated trips at once. A trip brakes
  along the path, cancels the chassis and says which joint, how many Nm, and what the effort is at rest; if it
  is still above the limit there, the operator is told to use the E-STOP. There is no automatic way back.
  Effort that is missing, not a number or frozen refuses the start and aborts in motion; so does effort that is
  already above the limit before a run starts.
- The motion control status (error code, mode) is read every STATUS_PERIOD in a thread of its own (StatusWatch),
  which only reads and stores: the stream looks at the last result and never calls the getter, so a slow call
  cannot hold up a target. An error, another mode, a call that raised, or no result newer than STATUS_STALE
  aborts with what it says.
- The effort of one arm joint that is itself commanded to move and stays the very same number for FROZEN_ONE
  aborts and names the joint (beside the rule for all joints at once, FROZEN).
- Every joint reading is checked: a missing joint, a value that is not a finite number, a read that raises, or
  a timestamp that does not move on for STALE aborts at once.
- A chassis leg is one relative_move; the arms may pass the end of a leg only when it has finished.
- Refused: a plan without these bounds, with bounds that are not finite or looser than the caps, a plan whose
  waypoints or bounds were changed after planning (sync.plan_sha256), a plan with smooth timing that is not a
  flowing plan (plan_scoop.py --fast), a move faster than the others, a replay report that is not of this very
  plan (same hash), was made above 0.5 rad/s, with the velocity feed-forward or with another timing than the
  plan's, or does not say; and --speed above 0.5.

A FLOWING plan (plan_scoop.py --flow: one motion through the waypoints on rounded corners, the arms moving while
the chassis drives):
- The commanded posture is the plan's own, FlowPath.at_s(s(tau)) (flow_path.py: sim/flow.py without numpy).
  --speed sets the largest r (speed / the plan's joint speed limit). The chassis is NOT on this time scale:
  every chassis leg is one relative_move with the controller's own speed profile.
- The measured joints are compared with the line of the move the command is on and of the moves it was on up to
  FLOW_TRAIL ago (the command: the target SERVO_LAG earlier); inside a rounded corner the neighbouring move's
  line counts too, and the smaller measure is taken. The corner itself uses up to 0.2 of the bound and nothing is
  subtracted for it. Above ABORT_SHARE: abort.
- --flow mixed (the default, the first mode meant for a robot): the motion rests at every stop of the plan, and at
  the chassis stops before arm work (the bin, the hopper), where the stop pose is confirmed as for other plans
  (POSE-OK, or --pose-call) and DIG is typed before the run that plunges. --execute needs --pose-call in this
  mode too: the chassis stops at the leg ends INSIDE a run are not rested on, so the operator cannot confirm
  them. The dry run works without it, and so do the fake-robot tests (FLOW_UNREAD_STOPS).
- --flow full: no rest at the stations. It needs --pose-call: the pose is read every period and gives where the
  chassis is on its leg; how far arms and chassis are apart across a waypoint is measured in seconds of plan
  time, r is lowered while the chassis is behind, and the run aborts above FLOW_LAG_ABORT of the 0.2 s.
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
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import run_poc_gdk as rp
from flow_path import BASE, FlowPath, smoothstep_inv, step_flow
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
SEND_SHARE = 0.8           # a chassis leg is started only while the measured joints are within this of its move
READ_SHARE = 0.1           # the most the joints may travel along the line between two state reads
ARRIVE_SHARE = 0.7         # on the end posture (of this move and by the next step's bound) within this: done
REST_SHARE = 0.05          # of the bound: the most the joints may move during DWELL to count as arrived
# ---- the servo interface (joint_servo_control) ----
# Every deadline, gap, timeout and age below is measured with time.monotonic(): a correction of the wall clock (NTP)
# during a run must neither make the stream sleep nor make targets count as late. time.time() is not used.
SERVO_PERIOD = 0.010       # s between two targets: the interface expects 100 Hz
SERVO_CONTROL_PERIOD = 0.012   # s, control_period of every request: a little above the send period, as its text asks
SERVO_GAP = 0.025          # s: a target this long after the one before still goes on with the time law (one lost
#                            slot is 0.020); later, the arm is taken to be at rest on the last target: a late request
SERVO_MIN_GAP = 0.004      # s: no target goes out sooner than this after a slot was missed (the slot is skipped)
SERVO_READ_SPARE = SERVO_PERIOD - SERVO_MIN_GAP   # s: a joint state read longer than this costs the next target its
#                            slot. The brake reads the state only while the reads are shorter (FlowDriver.brake)
SERVO_STEP = rp.MAX_SPEED * SERVO_GAP * 1.1    # rad: the largest change of a joint from one request to the next
SERVO_LAG = 0.03           # s the joints are expected behind the target: one control period, the servo, the reading
# A stream that cannot keep its pace is aborted (braked on the path where its last target has not run out), whatever
# the cause:
SERVO_LATE_MANY, SERVO_LATE_SPAN = 3, 2.0      # this many late targets (above SERVO_GAP) within so many s: each one is
#                            a dead stop of the arm from speed and a start from rest, so one may be chance, three are not
SERVO_SLOW_GAP = 0.015     # s: a gap above this is a missed slot (the grid gives 0.010; above the control period)
SERVO_SLOW_MANY, SERVO_SLOW_WINDOW = 20, 100   # this many such gaps among the last so many (about 1 s): one in five
#                            targets not renewed inside its control period. One lost slot now and then (up to 19 of
#                            100) is accepted: the step is larger, the speed and the acceleration limit hold
SERVO_LIMIT_MARGIN = 1e-4  # rad inside the limits (the plan's rounding). Not more: the reset posture has two waist
#                            joints at 0, 0.17 mrad from their limit
# Joint limits of the servo interface, rad, as the vendor's GDK reference gives them for joint_servo_control (a
# target outside them makes the request raise). Waist 1 to 5, head 1 to 3, then the seven joints of either arm.
_BODY_LIMITS = ((-1.082104, 0.000174), (-0.000174, 2.652900), (-1.919862, 1.570970), (-0.436332, 0.436332),
                (-3.045599, 3.045599))
_HEAD_LIMITS = ((-1.570970, 1.570970), (-0.349240, 0.349240), (-0.534773, 0.534773))
_ARM_LIMITS = ((-3.071796, 3.071796), (-2.059505, 2.059505), (-3.071796, 3.071796), (-2.495838, 1.012308),
               (-3.071796, 3.071796), (-1.012308, 1.012308), (-1.535907, 1.535907))
SERVO_LIMITS = dict(zip(rp.BODY + rp.HEAD + rp.ARM_L + rp.ARM_R, _BODY_LIMITS + _HEAD_LIMITS + _ARM_LIMITS * 2))
# ---- the time law of a plan driven move by move ----
STATE_PERIOD = 0.02        # s, the longest gap between two NEW joint states the speed of a move is sized for (the
#                            runner reads every SERVO_PERIOD; how often the robot renews them is not known)
STEP_ACCEL = 3.0           # rad/s^2: the joint acceleration limit of such a plan (replay.py's), what an abort brakes with
STEP_RAMP = 0.2            # s in which a move reaches its speed (so a slow move starts gently, not at STEP_ACCEL)
MIN_MOVE_SPEED = 0.025     # rad/s: a move whose bound allows less than this is refused (re-plan with more room)
SETTLE_SPEED, SETTLE_ACCEL = rp.APPROACH_SPEED, 0.5     # rad/s, rad/s^2: onto the first posture from the measured one
SETTLE_NEAR = 5e-4         # rad: joints this near the first posture are on it; no stream is sent to bring them there
CHASSIS_LAW = dict(lin_v=0.5, lin_a=0.5, yaw_v=1.0, yaw_a=1.0)     # the planner's chassis limits (plan time of a leg)
STILL = 1e-4               # rad: a joint that travels less than this in a move counts as not moving
MOVING_SPEED = 0.01        # rad/s of the fastest joint above which the arms count as commanded to move
SETTLE_TIMEOUT = 5.0       # s
FROZEN = 0.3               # s: joint readings that do not change at all for this long, in a move under way, abort
FROZEN_ONE = 1.0           # s: the effort of ONE arm joint that is itself commanded to move (above MOVING_SPEED) and
#                            stays the very same number for this long aborts. Longer than FROZEN on purpose: a live
#                            sensor shows noise in every sample, but a robot that rounds its effort could repeat a
#                            number for a few samples on a lightly loaded joint; 100 samples in a row it could not
#                            unless the rounding is coarse, which the test on the robot shows (the effort question).
#                            Time in which the joint is not commanded to move does not count
STALE = 0.1                # s: joint states whose timestamp does not move on for this long abort (moving or not)
DWELL = 0.1                # s the joints are watched on the end posture of a move before it counts as done
MAX_HOLD = 10.0            # s, the longest rest on a waypoint a plan may ask for (hold_s)
STATUS_PERIOD = 0.15       # s between two reads of the motion control status, in a thread of its own (StatusWatch)
STATUS_STALE = 0.6         # s: no result newer than this (the call hangs, or takes this long) aborts: four periods
# ---- the torque guard ----
# Nm, arm joints 1 to 7 (either arm): the effort limits of the public official robot model (the crs arm xacro of
# the vendor's simulation model, which g2_model.py clones). Assumed, to be confirmed on the robot; joint 5 above all.
TORQUE_RATED = (108.0, 108.0, 35.0, 35.0, 18.0, 18.0, 18.0)
TORQUE_SHARE = 0.65        # of rated: the limit per joint (--torque-share lowers it). Well under rated on purpose: a
#                            jammed scoop loads the wrist first
TORQUE_SHARE_MAX = 0.80    # --torque-share above this is refused
TORQUE_HARD = 0.90         # of rated: one sample at this trips at once, unfiltered
TORQUE_FILTER = 3          # samples: the median of the last so many is held against the limit (delay: two samples)
TORQUE_START_READS = 30    # readings (0.3 s) at the start: effort there, finite, live, under the limit
TORQUE_REST_READS = 30     # readings (0.3 s) at rest after a trip, for the message
POSE_ERROR_M = 0.03        # the largest chassis pose error a plan may accept at a stop (plan_scoop.py's budget)
POSE_ERROR_DEG = 2.0
REPLAY_TRACKING = 0.05     # rad, replay.py's own limits for REPLAY_OK
REPLAY_PEAK_SLACK = 1.05   # a flowing plan's replayed speeds and accelerations may pass its limits by this (servo overshoot)
# ---- driving a time law (both kinds of plan) ----
FLOW_TRAIL = 0.2           # s of plan time: the measured joints may be on a move the command was on this long ago
FLOW_SLOW_SHARE = 0.6      # of the bound: above it the time scale is lowered, down to FLOW_MIN_RATE at ABORT_SHARE
FLOW_MIN_RATE = 0.1
FLOW_RAMP_UP = 2.0         # 1/s: the time scale rises and falls no faster than this (and than the plan's
FLOW_RAMP_DOWN = 2.0       # acceleration limits allow); a stop at a waypoint and an abort use all the limits allow
FLOW_SNAP = 1e-4           # s of plan time before a stop inside which the command is put on the stop (a small step)
FLOW_SUB = 0.004           # s: the time scale is integrated in steps no longer than this
FLOW_READ_GAP = 0.05       # s between two joint state reads during a chassis leg with the arms still; more aborts
FLOW_DEAD = 0.003          # rad of path: joints this near the command count as not lagging
FLOW_ALONG_SHARE = 0.5     # of the accepted pose error: a chassis this near the command along its leg is not lagging
FLOW_LAG_SLOW, FLOW_LAG_STOP, FLOW_LAG_ABORT = 0.4, 0.7, 0.8     # shares of the lag the plan was checked for
FLOW_STEADY = 0.003        # rad on every joint: a move whose bound is under this is refused before the start
FLOW_TIGHT_SHARE = 0.6     # a move that such an error takes above this is named before the start (the planner's share)
FLOW_START_SHARE = 0.75    # the error measured at rest at the start, laid on a move with its corner, must stay under this
FLOW_BRAKE_TIMEOUT = 5.0   # s
CANCEL_LIMIT = 1.0         # s after Pnc.cancel_task was called (in its own thread): no answer by then is a failed cancel
CANCEL_POLL = 0.005        # s between two looks at whether it has answered, once the arm target is at rest
FLOW_CORNER_SHARE = 0.2    # the most of a move's bound a rounded corner may use by itself (plan_scoop.py's ROUND_SHARE)
FLOW_LOOK = 0.3            # s: the motion is slowed for the use of the bound this far ahead at the rate it grows
FLOW_SMOOTH = 0.1          # s: the rate at which the use of the bound grows is smoothed over this
# What is not known about the real controller and decides whether a stream of servo targets can drive a plan at
# all. Real execution of ANY plan is refused while one of them is not in SERVO_ANSWERED. No argument changes
# that: an answer is written here, with the test that measured it, by whoever read it on the robot. The test is
# small (one wrist joint, small amplitude, slow; then two arms) and is written down in docs/SCOOP_CYCLE.md.
SERVO_QUESTIONS = {
    "follows a stream": "does one wrist joint follow a 100 Hz stream of position targets through "
                        "joint_servo_control (normal mode, control_period 0.012 s, +/-0.05 rad at 0.05 rad/s, at "
                        "rest at both ends) smoothly, how far behind and how far off, and does it do the same with "
                        "all 22 joints named in one request (waist, head, both arms) and with both arms moving",
    "holds and resumes": "does the arm keep the last target when the stream stops, for as long as an operator "
                         "prompt lasts, and go on from it without a jump when the stream starts again; and what does "
                         "it do with the first target of a stream, which is the measured posture and so differs from "
                         "the controller's own reference by the steady error",
    "a late target": "what does the arm do when a target comes 15, 25 and 50 ms after the one before. The runner "
                     "goes on with the time law up to 25 ms. After that it sends NO braking targets: the stream has "
                     "simply stopped while the target was moving at up to 0.5 rad/s, the arm is taken to stop on the "
                     "last target by itself, and the motion starts again from rest there. How hard is that stop",
    "status from a second thread": "may get_motion_control_status be called from a second thread while the first "
                                   "sends joint_servo_control and reads get_joint_states (the runner reads the "
                                   "status in a thread of its own every 150 ms, so that a slow call cannot hold up "
                                   "a target), and how long does that call take. The same for Pnc.cancel_task: an "
                                   "abort in motion calls it once from a short thread of its own while the first "
                                   "thread sends the braking targets; may it be, how long does the call take, and "
                                   "what does it return",
    "effort readings": "is the effort in get_joint_states live for every arm joint, how often is it renewed and does "
                       "the timestamp move with it, how large is it at rest and in the test motion with the scoops "
                       "on, and how large are single-sample spikes (the guard: 65 % of rated, median of three); "
                       "does the robot round the effort (a moving joint whose effort is the very same number for "
                       "1 s aborts the run); and confirm the rated torque of every arm joint, joint 5 above all (the "
                       "guard takes the public robot model's numbers, 18 Nm for joint 5)",
}
SERVO_ANSWERED: frozenset = frozenset()
# On top of those, for a flowing plan. Real execution of a flowing plan is refused while one of them is not in
# FLOW_ANSWERED, in the same way.
FLOW_QUESTIONS = {
    "both arms at the plan's speed": "how far off the targets are the joints at 0.5 rad/s and 3 rad/s^2 with both "
                                     "arms, the torso and two loaded scoops in one stream (the cap is 0.05 rad on any "
                                     "joint), raised in steps from 0.05 rad/s",
    "chassis with a servo stream": "can relative_move run while the stream of joint targets goes on, and how does "
                                   "its own speed profile compare with the plan's chassis limits",
    "pose source rate": "which GDK call gives the chassis pose, in which frame and unit, how exact, and how often "
                        "(full flow reads it every 10 ms)",
    "coast after a cancel": "how far and how long does the chassis coast after cancel_task, and the arms after the "
                            "last target of a stream that was braked along the path",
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
    frm: str = ""                               # the waypoint the move starts on

    @property
    def phase(self) -> str:
        return self.name.split("~")[0]

    @property
    def allows(self) -> tuple[float, float]:
        """rad off the line at the abort limit: on every joint at once, on the most critical joint alone."""
        return (min(ABORT_SHARE / max(sum(w) for w in self.rows), ABORT_SHARE * JOINT_CAP),
                min(ABORT_SHARE / max(max(w) for w in self.rows), ABORT_SHARE * JOINT_CAP))


@dataclass(frozen=True)
class Step:
    seg: Seg
    kind: str                                   # "arm", "drive" or "combo"
    legs: tuple[rp.Step, ...] = ()
    number: int = 0                             # 1.. in the whole plan
    speed: float = 0.0                          # rad/s of the fastest joint in a plan driven move by move (0: arms still)
    accel: float = 0.0                          # rad/s^2 with which that speed is reached and left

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
    check_limits(path.name, doc)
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
                        None if ab is None else (float(ab["pitch_deg"]), float(ab["lip_m"])), float(hold), a["name"]))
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


def move_speed(seg: Seg, vmax: float) -> tuple[float, float] | None:
    """(speed of the farthest joint in rad/s, the acceleration it is reached and left with) of an arm move of a
    plan driven move by move, from the plan's bound. None: the arms do not move. Every joint is at the same
    fraction of the move at every moment, so they arrive together at any speed."""
    delta = [y - x for x, y in zip(seg.qa, seg.qb)]
    far = max(abs(d) for d in delta)
    if far <= STILL:
        return None
    travel = measure(seg.rows, delta)
    # the joints travel along the line between two joint states: slow the move where the bound is tight
    bound = READ_SHARE * far / (travel * STATE_PERIOD)
    if bound < MIN_MOVE_SPEED:
        raise Abort(f"{seg.name}: the plan's bound for this move allows only {bound:.4f} rad/s (the joints may travel "
                    f"{READ_SHARE} of it between two joint states {STATE_PERIOD} s apart); under {MIN_MOVE_SPEED} rad/s "
                    "the runner does not drive a move. Plan this move with more clearance")
    speed = min(vmax * seg.scale, bound)
    return speed, min(STEP_ACCEL, speed / STEP_RAMP)


def plan_steps(plan: ScoopPlan, vmax: float, sequential: bool = False) -> list[Step]:
    """The moves of a plan driven move by move, each with its speed. An arm move in which nothing travels is
    left out."""
    steps: list[Step] = []
    for seg in plan.segs:
        law = move_speed(seg, vmax)
        if seg.kind == "arm":
            if law is not None:
                steps.append(Step(seg, "arm", (), 0, *law))
            continue
        legs = tuple(rp.chassis_legs(seg.name, seg.note, seg.rel))
        if seg.kind == "combo" and sequential:
            # arms first at the start pose, then the leg with the arms still: two edges of the grid of chassis and
            # arm progress that the planner checked
            first = replace(seg, name=f"{seg.name}~arms", note=f"arms before the leg: {seg.note}", kind="arm",
                            base_b=seg.base_a, rel=None)
            then = replace(seg, kind="drive", qa=seg.qb, frm=first.name)
            steps += [Step(first, "arm", (), 0, *law), Step(then, "drive", legs)]
        else:
            steps.append(Step(seg, seg.kind, legs, 0, *(law if seg.kind == "combo" else (0.0, 0.0))))
    return [replace(s, number=i + 1) for i, s in enumerate(steps)]


def window(steps: list[Step], start: str | None, until: str | None) -> tuple[int, int]:
    """(first, end): the steps from the first move of phase `start` up to, not including, the first move of
    phase `until`."""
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
    return i0, i1


# ---- how a plan is driven: where it rests, what is tight ------------------------------------------------------------
@dataclass(frozen=True)
class FlowRun:
    """How a plan is driven in this run."""
    path: FlowPath
    mode: str                       # "step": a plan driven move by move, at rest on every waypoint. A flowing plan:
    #                                 "mixed", rests at the stations too; "full", only where the plan rests
    rate: float                     # the largest time scale (1: the path's own timing)
    first: int                      # the waypoints the run starts and ends on
    last: int
    stops: tuple[int, ...]          # the waypoints it rests on, first and last included
    stations: tuple[int, ...]       # the chassis stops before arm work (the bin, the hopper), and the plan's end
    lag: float                      # s: how far the arms were checked ahead of and behind the chassis
    segs: tuple[Seg, ...]           # the moves, one per move of the path
    start_error: tuple[float, float]    # m, deg: the chassis pose error accepted where the plan starts

    @property
    def pieces(self) -> list[tuple[int, int]]:
        return list(zip(self.stops[:-1], self.stops[1:]))


def step_run(plan: ScoopPlan, every: list[Step], i0: int, i1: int) -> FlowRun:
    """A plan without timing.flow as a path with a time law (flow_path.step_flow): the plan's straight lines, at
    rest on every waypoint, each move at its own speed (move_speed). A chassis leg with the arms still gets the
    plan time the planner's chassis limits give it; nothing is driven by that, the leg is one relative_move."""
    def wp(name: str, q: tuple[float, ...], base: tuple[float, float, float]) -> dict:
        return dict(name=name, joints={**dict(zip(COMMANDED, q)), **dict(zip(BASE, base))})

    q, base = every[0].seg.qa, every[0].seg.base_a
    wps, moves = [wp(every[0].seg.frm or "the start", q, base)], []
    for s in every:
        sg = s.seg
        turn = math.remainder(sg.base_b[2] - sg.base_a[2], 2 * math.pi)
        base = (sg.base_b[0], sg.base_b[1], base[2] + turn)          # no jump of a full turn in the heading
        if s.speed > 0:
            q = sg.qb
            moves.append(dict(v=s.speed, a=s.accel, hold=sg.hold, leg=bool(s.legs)))
        else:
            lin = math.hypot(sg.base_b[0] - sg.base_a[0], sg.base_b[1] - sg.base_a[1]) > 1e-4
            moves.append(dict(v=CHASSIS_LAW["lin_v" if lin else "yaw_v"], a=CHASSIS_LAW["lin_a" if lin else "yaw_a"],
                              leg=True))
        wps.append(wp(sg.name, q, base))
    limits = dict(joint_v=rp.MAX_SPEED, body_v=rp.MAX_SPEED, joint_a=STEP_ACCEL, **CHASSIS_LAW)
    try:
        path = step_flow(wps, COMMANDED, moves, limits)
    except (ValueError, KeyError, TypeError, IndexError, ZeroDivisionError) as exc:
        raise Abort(f"{plan.source.name}: its moves cannot be laid out as a stream of targets "
                    f"({type(exc).__name__}: {exc})") from None
    return FlowRun(path, "step", 1.0, i0, i1, tuple(range(i0, i1 + 1)), (), 0.0, tuple(s.seg for s in every),
                   plan.start_error)


def flow_stations(segs) -> tuple[int, ...]:
    """The waypoints at which a chassis leg ends and the arms go on alone (or the plan ends): where the pose of
    the stop decides what the arms meet."""
    n = len(segs)
    return tuple(d + 1 for d, sg in enumerate(segs) if sg.kind != "arm" and (d + 1 == n or segs[d + 1].kind == "arm"))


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
    stations = flow_stations(segs)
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
                   tuple(k for k in rests if i0 <= k <= i1), stations, float(checked) if _finite(checked) else 0.0,
                   tuple(segs), plan.start_error)


def flow_steps(plan: ScoopPlan) -> list[Step]:
    """One step per move of a flowing plan, for the gates and the printing the two kinds of plan share."""
    return [Step(sg, sg.kind, () if sg.kind == "arm" else tuple(rp.chassis_legs(sg.name, sg.note, sg.rel)), k + 1)
            for k, sg in enumerate(plan.segs)]


def servo_gate() -> None:
    """Real execution of any plan: refused while a question about the servo interface is open."""
    open_ = [f"{k}: {v}" for k, v in SERVO_QUESTIONS.items() if k not in SERVO_ANSWERED]
    if open_:
        raise Abort("no plan is driven on a robot by this runner yet. Every joint motion is a 100 Hz stream of position "
                    "targets through joint_servo_control, and that has run on the fake robot only. Not known about the "
                    "real controller: " + "; ".join(f"({i + 1}) {q}" for i, q in enumerate(open_))
                    + ". A small test on the robot answers these (one wrist joint, small amplitude, slow; then two "
                    "arms): see docs/SCOOP_CYCLE.md. The dry run works. Nothing was sent to the robot")


def check_torque_share(share: float) -> float:
    if not (math.isfinite(share) and 0 < share <= TORQUE_SHARE_MAX + 1e-12):
        raise Abort(f"--torque-share {share}: the torque limit is a share of the rated joint torque above 0 and at "
                    f"most {TORQUE_SHARE_MAX} (the default is {TORQUE_SHARE}); the guard can be made tighter, not "
                    "looser than that, and not turned off")
    return share


def check_limits(name: str, doc: dict) -> None:
    """Every posture of the plan inside the joint limits of the servo interface, SERVO_LIMIT_MARGIN to spare. The
    moves are straight lines between the waypoints and a rounded corner stays inside the triangle of its three
    waypoints, so the waypoints bound every target the runner sends."""
    for w in doc["waypoints"]:
        for n in COMMANDED:
            lo, hi = SERVO_LIMITS[n]
            v = float(w["joints"][n])
            if not lo + SERVO_LIMIT_MARGIN <= v <= hi - SERVO_LIMIT_MARGIN:
                raise Abort(f"{name}: at {w['name']} joint {n} is at {v:+.5f} rad, outside the limits of the servo "
                            f"interface ({lo:+.6f} to {hi:+.6f} rad, {SERVO_LIMIT_MARGIN:g} rad to spare): a target "
                            "there makes the request raise in the middle of a motion. Plan it again inside the limits")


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
                    + ". These come on top of the questions about the servo interface itself, which hold every plan "
                    "back. The dry run works. See docs/SCOOP_CYCLE.md for the tests that answer these")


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


# ---- the torque guard ----------------------------------------------------------------------------------------------
class TorqueTrip(Abort):
    """The torque guard stopped the run."""


ARM_JOINTS = tuple(rp.ARM_L + rp.ARM_R)
RATED = {n: TORQUE_RATED[i] for arm in (rp.ARM_L, rp.ARM_R) for i, n in enumerate(arm)}     # Nm per arm joint


class TorqueGuard:
    """Holds the effort of every arm joint against a share of its rated torque (see the module text). feed() takes
    one joint state reading; it raises TorqueTrip once, and an Abort for effort that is missing, not a number or
    frozen. The waist and the head have no rated torque here: their effort is only noted (peak, Nm)."""

    def __init__(self, share: float = TORQUE_SHARE) -> None:
        self.share = share
        self.limit = {n: share * RATED[n] for n in ARM_JOINTS}
        self.last: list[dict[str, float]] = []      # the last TORQUE_FILTER samples, |Nm| per arm joint
        self.peak = {n: 0.0 for n in ARM_JOINTS}    # the largest single sample, |Nm|
        self.other: dict[str, float] = {}           # the same for the joints without a limit
        self.stamp: Any = None                      # the timestamp of the last sample taken
        self.raw: tuple | None = None               # the last reading as it came
        self.same_since: float | None = None        # since when the readings are the very same, arms commanded to move
        self.same_one = {n: 0.0 for n in ARM_JOINTS}   # s each joint has moved (as commanded) with the very same effort
        self.fed_at: float | None = None
        self.samples = self.changes = 0             # readings taken as samples; of those, how many differed from the one before
        self.stamped = False
        self.tripped = ""

    def feed(self, effort: dict[str, Any], stamp: int | None, now: float, moving: bool,
             movers: frozenset = frozenset()) -> None:
        bad = [n for n in ARM_JOINTS if not _finite(effort.get(n))]
        if bad:
            raise Abort(f"the joint states give no usable effort for {len(bad)} of the {len(ARM_JOINTS)} arm joints "
                        f"({', '.join(bad[:3])}{' ...' if len(bad) > 3 else ''}: {effort.get(bad[0])!r}): the torque "
                        "guard cannot see the load on the arms")
        raw = tuple(float(effort[n]) for n in ARM_JOINTS)
        if stamp is not None:
            self.stamped = True
            if stamp == self.stamp:
                return                              # the same joint state message as last time: not a new sample
            self.stamp = stamp
        if raw == self.raw and moving:
            # the effort of 14 joints that does not change at all while the arms move is not a measurement
            self.same_since = now if self.same_since is None else self.same_since
            if now - self.same_since >= FROZEN:
                raise Abort(f"the effort readings of the arm joints have not changed at all for {now - self.same_since:.2f} "
                            "s while the arms are commanded to move: the effort is frozen; the torque guard cannot "
                            "see the load on the arms")
        else:
            self.same_since = None
        # one joint: its own effort the very same number while it is itself commanded to move
        dt = 0.0 if self.fed_at is None else min(now - self.fed_at, 5 * SERVO_PERIOD)
        self.fed_at = now
        for n, v, was in zip(ARM_JOINTS, raw, self.raw or raw):
            if self.raw is None or v != was:
                self.same_one[n] = 0.0
            elif n in movers:
                self.same_one[n] += dt
                if self.same_one[n] >= FROZEN_ONE:
                    raise Abort(f"the effort reading of {n} has been the very same number ({v!r} Nm) for "
                                f"{self.same_one[n]:.2f} s in which the joint was commanded to move: its effort is "
                                "frozen; the torque guard cannot see the load on that joint")
        self.samples += 1
        self.changes += self.raw is not None and raw != self.raw
        self.raw = raw
        sample = {n: abs(v) for n, v in zip(ARM_JOINTS, raw)}
        for n, v in sample.items():
            if v > self.peak[n]:
                self.peak[n] = v
        for n, v in effort.items():
            if n not in sample and n in SERVO_LIMITS and _finite(v):
                self.other[n] = max(self.other.get(n, 0.0), abs(float(v)))
        self.last = (self.last + [sample])[-TORQUE_FILTER:]
        if self.tripped:
            return
        for n, v in sample.items():
            if v >= TORQUE_HARD * RATED[n]:
                self._trip(n, v, "one sample")
        if len(self.last) == TORQUE_FILTER:
            for n in ARM_JOINTS:
                v = self.level(n)
                if v > self.limit[n]:
                    self._trip(n, v, f"the median of the last {TORQUE_FILTER} samples")

    def level(self, n: str) -> float:
        """The filtered effort of a joint: the median of the last samples (the last one while there are fewer)."""
        vals = sorted(s[n] for s in self.last)
        return vals[len(vals) // 2] if len(vals) == TORQUE_FILTER else (self.last[-1][n] if self.last else 0.0)

    def _trip(self, n: str, v: float, how: str) -> None:
        self.tripped = n
        hard = how == "one sample"
        raise TorqueTrip(f"TORQUE GUARD: {n} at {v:.1f} Nm ({how}; {100 * v / RATED[n]:.0f} % of its rated {RATED[n]:g} Nm), "
                         + (f"at or above {100 * TORQUE_HARD:.0f} % of rated, where one sample is enough" if hard else
                            f"above the limit of {self.limit[n]:.1f} Nm ({100 * self.share:.0f} % of rated)"))

    def forget(self) -> None:
        """Drop the samples: the next ones are not joined to readings taken before a pause."""
        self.last, self.same_since = [], None

    def peaks(self, top: int | None = None) -> str:
        """Peak effort per arm joint as a share of rated (single samples), the largest first."""
        order = sorted(ARM_JOINTS, key=lambda n: -self.peak[n] / RATED[n])[:top]
        text = ", ".join(f"{n} {100 * self.peak[n] / RATED[n]:.0f} % ({self.peak[n]:.1f} Nm)" for n in order)
        if top is None and self.other:
            text += "; without a limit (Nm): " + ", ".join(f"{n} {v:.1f}" for n, v in sorted(self.other.items()))
        return text


class Pacer:
    """The deadlines of a stream: slots SERVO_PERIOD apart on an absolute grid that starts now (or at `start`).
    wait() sleeps to the next slot. A slot that is over already, or less than SERVO_MIN_GAP ahead, is skipped and
    counted, never made up for: two targets never go out in a burst, and the grid does not drift."""

    def __init__(self, start: float | None = None) -> None:
        self.next = time.monotonic() if start is None else start
        self.skipped = self.reset = 0

    def wait(self) -> None:
        now = time.monotonic()
        self.next += SERVO_PERIOD
        if self.next - now < SERVO_MIN_GAP:
            k = math.ceil((now + SERVO_MIN_GAP - self.next) / SERVO_PERIOD)
            self.next += k * SERVO_PERIOD
            self.skipped += k
        if not self.next - now <= SERVO_PERIOD + SERVO_MIN_GAP:
            # cannot happen with a clock that only goes forward (the next slot is never farther than one period and
            # the smallest gap); if it does, the grid starts again here rather than the stream sleeping through it
            self.next, self.reset = now + SERVO_PERIOD, self.reset + 1
        time.sleep(self.next - now)


class StatusWatch:
    """The motion control status, read in a thread of its own every STATUS_PERIOD, so that the call can take as
    long as it likes without holding up a target. The thread only reads and stores (when, mode, error code, text,
    what the call raised); it sends nothing and decides nothing: the stream looks at `last` (ScoopG2.status). It
    is a daemon thread: a call that hangs cannot keep the process alive, and stop() does not wait for it."""

    def __init__(self, call: Any) -> None:
        self.call = call
        self.last: tuple[float, int | None, Any, str, str] | None = None
        self.reads, self.cost = 0, 0.0              # results stored; the longest a call took, s
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="g2_scoop-status", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.thread.join(0.2)                       # a call that hangs is left behind (daemon)

    def _pause(self, seconds: float) -> None:
        self._stop.wait(seconds)

    def _once(self) -> tuple[float, int | None, Any, str, str]:
        try:
            mc = rp._as_dict(self.call())
            mode = next((int(mc[k]) for k in ("mode", "control_mode") if mc.get(k) is not None), None)
            return time.monotonic(), mode, mc.get("error_code"), str(mc.get("error_msg", "")), ""
        except Exception as exc:
            return time.monotonic(), None, None, "", f"{type(exc).__name__}: {exc}"

    def _run(self) -> None:
        while not self._stop.is_set():
            t0 = time.monotonic()
            result = self._once()
            if self._stop.is_set():
                return
            self.last = result                      # one assignment: the stream sees the old result or the new one
            self.reads, self.cost = self.reads + 1, max(self.cost, result[0] - t0)
            self._pause(max(0.0, STATUS_PERIOD - (time.monotonic() - t0)))


class ChassisCancel:
    """One call of Pnc.cancel_task, in a daemon thread of its own: the chassis is told to stop the moment an abort
    begins, and however long the call takes it holds up no braking target of the arms (called in line before the
    first braking target, a call of 15 ms cost all of them). The thread makes this one call, stores how it ended
    and ends; it sends nothing else and decides nothing. The stream looks at `finished` once the arm target is at
    rest (ScoopG2._chassis_stop). A call that never returns is left behind: a daemon thread does not keep the
    process alive."""

    def __init__(self, call: Any) -> None:
        self.call = call
        self.t0 = time.monotonic()                  # when the call was issued
        self.took: float | None = None              # s the call took, once it is over
        self.error = ""                             # what it raised, or what it returned if that says "not done"
        self.finished = threading.Event()
        self.thread = threading.Thread(target=self._run, name="g2_scoop-cancel", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _run(self) -> None:
        try:
            rc = self.call()
            # the call is documented without a result; a result code other than success, or False, is a refusal
            if not (rc is None or rc is True or (not isinstance(rc, bool) and rc == 0)):
                self.error = f"cancel_task returned {rc!r}"
        except BaseException as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            self.took = time.monotonic() - self.t0
            self.finished.set()

    def here(self) -> None:
        """The same call in line, on the calling thread: only for a second try for which no thread could be
        started, with the arms at rest."""
        try:
            self._run()
        except BaseException:
            pass


# ---- the robot -----------------------------------------------------------------------------------------------------
class ScoopG2(rp.G2):
    """run_poc_gdk.G2 with a stream of servo targets for the arms and the torso. No method here touches a gripper,
    and none sends a planned joint move (joint_control_request)."""

    def __init__(self, gdk: Any) -> None:
        self.last_good: tuple[float, ...] | None = None     # the last joint reading that passed the checks
        self.commanded = False                               # a joint or chassis request was sent in this run
        self.legs_started = 0                                # chassis legs this run has started
        self.leg_running = False
        self.braked = ""                                     # what an abort in motion did before stop()
        self.cancel: ChassisCancel | None = None             # the chassis cancel issued since the last leg began
        self.cancel_failed = ""                              # why that cancel could not be issued in its thread
        self.cancel_at: float | None = None                  # when the abort first went to cancel the chassis
        self.last_target: tuple[float, ...] | None = None    # the last servo target sent: what the arms hold
        self.targets = 0                                     # servo targets sent in this run
        self.guard: TorqueGuard | None = None                # armed by start_guard(), then fed by every read
        self.arms_moving = False                             # the arms are commanded to move (for the guard)
        self.movers: frozenset = frozenset()                 # the joints that are commanded to move right now
        self.watch: StatusWatch | None = None                # the thread that reads the motion control status
        self.stamp: tuple[int, float] | None = None          # the timestamp of the joint states, and when it was new
        super().__init__(gdk)

    def move_joints(self, step: rp.Step) -> None:
        raise Abort("the scoop runner sends no planned joint move (joint_control_request): every joint motion is a "
                    "stream of servo targets")

    def require_control_mode(self, required: int | None) -> None:
        """Never switch modes: the operator states which mode the servo targets are meant for."""
        mode = self.control_mode()
        LOG.info("motion control mode: %s; GDK modes: %s", mode, self.mode_names())
        if required is None:
            raise Abort(f"robot is in motion control mode {mode}. Confirm that joint_servo_control is meant to be "
                        f"used in this mode, then pass --control-mode {mode}")
        if mode != required:
            raise Abort(f"robot is in motion control mode {mode}, not {required} (--control-mode); "
                        "this script does not switch modes")
        self.required_mode = required

    def read(self) -> tuple[float, ...]:
        """The measured COMMANDED joints, refused unless every one is there and a finite number and the joint
        states are not stale. With the torque guard armed, the effort of the same reading goes to it."""
        try:
            js = self.robot.get_joint_states()
            states = {s["name"]: s for s in js["states"]}
            now = {n: float(s["motor_position"]) for n, s in states.items()}
            stamp = js.get("timestamp") if isinstance(js, dict) else None
        except Exception as exc:
            raise Abort(f"the joint states could not be read ({type(exc).__name__}: {exc})") from None
        missing = [n for n in COMMANDED if n not in now]
        if missing:
            raise Abort(f"the joint states lack {len(missing)} of the {len(COMMANDED)} joints the runner commands "
                        f"({', '.join(missing[:4])}{' ...' if len(missing) > 4 else ''})")
        bad = [n for n in COMMANDED if not math.isfinite(now[n])]
        if bad:
            raise Abort(f"the joint state of {', '.join(bad[:4])} is not a finite number ({now[bad[0]]!r}): the "
                        "posture is not known")
        t = time.monotonic()
        if isinstance(stamp, int) and not isinstance(stamp, bool):
            if self.stamp is None or stamp != self.stamp[0]:
                self.stamp = (stamp, t)
            elif t - self.stamp[1] > STALE:
                raise Abort(f"the joint states have carried the same timestamp for {t - self.stamp[1]:.2f} s: they are "
                            "stale (frozen); the posture and the effort are not known")
        else:
            stamp = None
        q = tuple(now[n] for n in COMMANDED)
        self.last_good = q
        if self.guard is not None:
            self.guard.feed({n: (s.get("effort") if isinstance(s, dict) else getattr(s, "effort", None))
                             for n, s in states.items()}, stamp, t, self.arms_moving,
                            self.movers if self.arms_moving else frozenset())
        return q

    # ---- the torque guard ------------------------------------------------------------------------------------------
    def start_guard(self, share: float) -> None:
        """Arm the torque guard, before anything is sent: effort there for every arm joint, finite, live and under
        the limit over TORQUE_START_READS readings, or the run is refused."""
        guard = self.guard = TorqueGuard(share)
        try:
            for _ in range(TORQUE_START_READS):
                self.read()
                time.sleep(SERVO_PERIOD)
        except TorqueTrip as exc:
            raise Abort(f"the torque guard refuses to start: {exc}, with the arms at rest and before anything was sent. "
                        "An arm is loaded or pressed against something: free it by hand or with the vendor tools") from None
        if not guard.stamped and guard.changes == 0:
            raise Abort(f"the effort readings of the arm joints did not change at all in {guard.samples} readings and "
                        "the joint states carry no timestamp: the runner cannot tell that the effort is live, so the "
                        "torque guard cannot be trusted; nothing was sent")
        LOG.info("torque guard armed: stop at %.0f %% of rated per arm joint (median of %d samples), at %.0f %% on one "
                 "sample; at rest now: %s", 100 * share, TORQUE_FILTER, 100 * TORQUE_HARD,
                 ", ".join(f"{n[-13:]} {100 * guard.level(n) / RATED[n]:.0f} %" for n in sorted(
                     ARM_JOINTS, key=lambda n: -guard.level(n) / RATED[n])[:3]))

    def prime(self, what: str) -> None:
        """Before a run is sent: TORQUE_FILTER fresh samples (readings from before a prompt are not joined to them).
        Effort that is already above the limit refuses the run; nothing of it is sent."""
        if self.guard is None:
            return
        self.guard.forget()
        n0, t0 = self.guard.samples, time.monotonic()
        try:
            while self.guard.samples - n0 < TORQUE_FILTER:       # new samples: a reading may be the one taken last
                if time.monotonic() - t0 > 1.0:
                    raise Abort(f"no {TORQUE_FILTER} new effort samples in 1 s before {what}: the joint states do not "
                                "come; the torque guard cannot see the load on the arms")
                self.read()
                time.sleep(SERVO_PERIOD)
        except TorqueTrip as exc:
            raise TorqueTrip(f"{exc}, already there BEFORE {what} was sent: the run is not started with an arm loaded "
                             "like that (the runner does not know which way takes the load off)") from None

    def torque_at_rest(self) -> str:
        """After a trip and the stop: what the effort is at rest, for the message."""
        g = self.guard
        n, seen = g.tripped, []
        try:
            for _ in range(TORQUE_REST_READS):
                time.sleep(SERVO_PERIOD)
                self.read()
                seen.append(g.level(n))
        except BaseException as exc:
            if not seen:
                return (f"The effort at rest could NOT be read ({type(exc).__name__}: {exc}): take it that the arm is "
                        "still loaded; hardware E-STOP if it presses against anything.")
        v = sorted(seen[-TORQUE_FILTER:])[len(seen[-TORQUE_FILTER:]) // 2]
        top = max(ARM_JOINTS, key=lambda j: g.level(j) / RATED[j])
        text = (f"At rest {len(seen) * SERVO_PERIOD:.1f} s later {n} is at {v:.1f} Nm ({100 * v / RATED[n]:.0f} % of rated, "
                f"limit {g.limit[n]:.1f} Nm)")
        if top != n:
            text += f"; the highest joint is {top} at {100 * g.level(top) / RATED[top]:.0f} % of rated"
        over = [j for j in ARM_JOINTS if g.level(j) > g.limit[j]]
        if over:
            return (f"{text}. STILL ABOVE THE LIMIT at rest ({', '.join(over)}): press the hardware E-STOP. The arm is "
                    "held against what stopped it, and the runner has no checked way back out.")
        return f"{text}: under the limit again. Find what loaded the arm before anything is started again."

    # ---- the motion control status ---------------------------------------------------------------------------------
    def watch_status(self) -> None:
        """Start the status thread, before the first target, and wait for its first result: without one the run
        is refused. close() ends it."""
        self.watch = StatusWatch(self.robot.get_motion_control_status)
        self.watch.start()
        t0 = time.monotonic()
        while self.watch.last is None and time.monotonic() - t0 < STATUS_STALE:
            time.sleep(SERVO_PERIOD)
        if self.watch.last is None:
            raise Abort(f"the motion control status gave no result in {STATUS_STALE} s (the call hangs or is very slow): "
                        "the runner cannot watch the controller; nothing was sent")
        self.status()

    def status(self) -> None:
        """Look at the last result of the status thread (StatusWatch): no call to the robot is made here, so the
        stream never waits for one. An error code, another mode than the run began in, a call that raised, or no
        result newer than STATUS_STALE aborts."""
        w = self.watch
        if w is None or w.last is None:
            return
        t, mode, code, text, failed = w.last
        if failed:
            raise Abort(f"the motion control status could not be read ({failed})")
        if code:
            raise Abort(f"the motion control reports error {code}: {text}")
        if mode != self.required_mode:
            raise Abort(f"the motion control mode changed to {mode} (the run began in {self.required_mode}): the "
                        "servo targets are not known to be followed in that mode")
        age = time.monotonic() - t
        if age > STATUS_STALE:
            raise Abort(f"no new motion control status for {age:.2f} s (it is read every {STATUS_PERIOD} s in a thread "
                        f"of its own; more than {STATUS_STALE} s aborts): the call hangs or takes that long, and the "
                        "runner cannot see an error of the controller")

    def check_ok(self) -> None:
        """As run_poc_gdk.G2.check_ok. Once the status thread runs, the motion control status is taken from it:
        the getter is then called from that one thread only (whether two may call it at once is not known)."""
        if self.watch is None:
            return super().check_ok()
        wb = rp._as_dict(self.robot.get_whole_body_status())
        errs = {k: v for k, v in wb.items() if k.endswith("_error") and v}
        estop = {k: v for k, v in wb.items() if k.endswith("_estop") and v}
        if errs or estop:
            raise Abort(f"robot not ready: errors={errs} estop={estop}")
        self.status()

    def close(self) -> None:
        if self.watch is not None:
            self.watch.stop()
        super().close()

    # ---- the stream ------------------------------------------------------------------------------------------------
    def servo(self, target: tuple[float, ...], detail: str) -> None:
        """One target of the stream: a posture for all commanded joints, through joint_servo_control in its normal
        mode. Refused, not sent: a value that is not finite, a joint outside the limits of the interface, and a
        jump (a joint more than SERVO_STEP from the target before, or from the measured posture for the first)."""
        if not all(math.isfinite(v) for v in target):
            raise Abort(f"{detail}: a joint target with a value that is not finite; not sent")
        for n, v in zip(COMMANDED, target):
            lo, hi = SERVO_LIMITS[n]
            if not lo <= v <= hi:
                raise Abort(f"{detail}: the target of {n} ({v:+.5f} rad) is outside the limits of the servo interface "
                            f"({lo:+.6f} to {hi:+.6f}); not sent")
        ref, what = (self.last_target, "the target before") if self.last_target is not None else \
            (self.last_good, "the measured posture")
        if ref is None:
            raise Abort(f"{detail}: no joint reading yet to start a stream from; not sent")
        step, i = max((abs(x - y), i) for i, (x, y) in enumerate(zip(target, ref)))
        if step > SERVO_STEP:
            raise Abort(f"{detail}: the target of {COMMANDED[i]} is {step:.4f} rad from {what}: more than {SERVO_STEP:.4f} "
                        "rad in one request is a jump, not a step of a motion; not sent")
        req = self.gdk.JointServoControlReq()
        req.control_period = SERVO_CONTROL_PERIOD
        req.joint_names = list(COMMANDED)
        req.joint_positions = list(target)
        self.commanded = True
        # one argument: the normal mode. The low-latency channel has no collision protection and is never asked for.
        rc = self.robot.joint_servo_control(req)
        if rc not in (None, 0):
            raise Abort(f"{detail}: joint_servo_control returned {rc}")
        self.last_target = tuple(target)
        self.targets += 1

    def start_relative_move(self, step: rp.Step) -> None:
        raise Abort("the scoop runner starts a chassis leg with begin_leg and polls it from the driver: the waits of "
                    "run_poc_gdk.G2 block, and are timed by the wall clock")

    def wait_chassis(self, step: rp.Step) -> None:
        ScoopG2.start_relative_move(self, step)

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
        self.legs_started, self.cancel, self.cancel_failed, self.cancel_at = self.legs_started + 1, None, "", None
        self.pnc.relative_move(req)
        return old_id

    def stop(self) -> str:
        """What every abort does, after the driver has braked the target to rest along the path (FlowDriver.brake,
        whose words are in self.braked). Returns what was done, for the message.

        Nothing more is sent to the arms: with the servo interface the arm keeps the last target when the stream
        stops, and that target is on the checked path. A hold at a joint reading is never sent: nobody can tell
        whether a reading is fresh, and a stale one is where the arms were, behind them and out of step. How far
        the last reading is from the target is said instead. The chassis task is cancelled."""
        if not self.commanded:
            return "No motion had been requested in this run, so nothing was sent to the robot."
        if self.last_target is None:
            return f"No joint target had been sent in this run: the arms were left as they were. {self._chassis_stop()}"
        done = ("No further joint target is sent: the arms keep the last target of the stream, which is on the checked "
                "path (no hold at a joint reading is sent: a reading may be stale).")
        try:
            q, source = self.read(), "The joint reading taken now"
        except BaseException:
            q, source = self.last_good, "A new joint reading could not be had; the last good one"
        if q is None:
            done += " There is no joint reading to compare with it."
        else:
            e = [x - y for x, y in zip(q, self.last_target)]
            order = sorted(range(len(e)), key=lambda i: -abs(e[i]))[:3]
            done += (f" {source} is up to {max(abs(x) for x in e):.4f} rad from that target ("
                     + ", ".join(f"{COMMANDED[i]} {e[i]:+.4f}" for i in order) + "): if the reading is true and "
                     "does not go to 0, that joint is blocked and still pressed toward the target with this error "
                     "(hardware E-STOP); it may also be a stale reading.")
        return f"{self.braked} {done} {self._chassis_stop()}".strip()

    def cancel_chassis(self) -> None:
        """Tell the chassis to stop: Pnc.cancel_task, issued at once from a thread of its own (ChassisCancel), and
        only once from here: a second call does nothing. This returns at once, so it may be called with the arms
        still moving; how the call ended is collected by _chassis_stop when the arm target is at rest (which may
        try once more if this one has definitely failed)."""
        if self.cancel is not None or self.cancel_failed:
            return
        self.cancel_at = time.monotonic()
        if self.pnc is None or not hasattr(self.pnc, "cancel_task"):
            self.cancel_failed = "this GDK build has no Pnc.cancel_task"
            return
        cancel = ChassisCancel(self.pnc.cancel_task)
        try:
            cancel.start()
            self.cancel = cancel
        except Exception as exc:                 # no thread to be had: not called in line here, the arms may be moving
            LOG.warning("the chassis cancel could not be issued in a thread of its own: %s", exc)
            self.cancel_failed = f"its thread could not be started, {type(exc).__name__}: {exc}"

    @staticmethod
    def _cancel_answer(c: ChassisCancel) -> tuple[str, bool]:
        """Wait for the answer of a cancel call, up to CANCEL_LIMIT after it was issued. Returns (why it failed, ""
        if it did not; is the failure definite). No answer in time, or a Ctrl-C before the answer, is a failure
        that is not definite: the call may still be running."""
        try:
            while not c.finished.is_set() and time.monotonic() - c.t0 < CANCEL_LIMIT:
                time.sleep(CANCEL_POLL)
            if c.finished.is_set():
                return c.error, True
            return f"cancel_task has given no answer {time.monotonic() - c.t0:.2f} s after the call", False
        except KeyboardInterrupt:
            if c.finished.is_set():
                return c.error, True
            return (f"the wait for the answer of cancel_task was ended by Ctrl-C {time.monotonic() - c.t0:.2f} s after "
                    "the call, without an answer"), False

    def _chassis_stop(self) -> str:
        """The chassis part of every abort message. The cancel was issued when the brake began if a leg was under
        way then; otherwise it is issued here, with the arms at rest (the same way: a call that hangs must not
        hang the abort). Its answer is waited for up to CANCEL_LIMIT after the call.

        A first cancel that has DEFINITELY failed (it raised, it was refused, its thread could not be started) is
        tried once more here, the arms being at rest: a chassis that drives on is the greater risk. In a thread
        again, with the same time limit; in line if no thread can be had. Not where the first gave no answer (it
        may still be running: never two calls at once), and never more than two calls."""
        if not self.legs_started:
            return "No chassis leg had been started in this run."
        self.cancel_chassis()
        c = self.cancel
        failed, known = self._cancel_answer(c) if c is not None else (self.cancel_failed, True)
        second = ""
        if failed and known and self.pnc is not None and hasattr(self.pnc, "cancel_task"):
            LOG.warning("chassis cancel: %s; trying once more, the arms are at rest", failed)
            first, c = failed, ChassisCancel(self.pnc.cancel_task)
            try:
                c.start()
            except Exception:                    # no thread for this one either: in line, the arms are at rest
                c.here()
            self.cancel = c
            failed, known = self._cancel_answer(c)
            since = time.monotonic() - (self.cancel_at if self.cancel_at is not None else c.t0)
            if failed:
                failed = f"{first}; a second try with the arms at rest, {since:.2f} s after the abort began: {failed}"
            else:
                second = f" at the second try, {since:.2f} s after the abort began (the first cancel failed: {first})"
        if failed:
            LOG.warning("chassis cancel: %s", failed)
            return (f"The chassis cancel FAILED ({failed}): "
                    + ("the chassis task was NOT cancelled" if known else "it is NOT known whether the chassis task was cancelled")
                    + (" and a leg was under way: hardware E-STOP now." if self.leg_running
                       else " (no leg of this run was under way): hardware E-STOP if the chassis moves."))
        took = f" cancel_task answered after {c.took * 1e3:.0f} ms." if c is not None and c.took is not None else ""
        return (f"The chassis task was cancelled{second}." if self.leg_running
                else f"A chassis cancel was sent too{second} (no leg of this run was under way).") + took

    def settle(self, first: Step) -> None:
        """Bring the joints from within the plan's bound of the first posture onto it: a short stream on the
        straight line from the measured posture (put inside the limits of the interface) to the first posture.
        It starts at the measured posture because the controller's own reference is not known; a first target
        anywhere else would be a jump."""
        a, rows = first.seg.qa, first.seg.rows
        q = self.read()
        if max(abs(x - y) for x, y in zip(q, a)) <= SETTLE_NEAR:
            return
        q0 = tuple(min(max(v, SERVO_LIMITS[n][0]), SERVO_LIMITS[n][1]) for n, v in zip(COMMANDED, q))
        seg = Seg(f"the first posture ({first.seg.frm or first.phase})", "onto the first posture", "arm", q0, a,
                  first.seg.base_a, first.seg.base_a, None, rows, first.seg.stop_error)
        far = max(abs(x - y) for x, y in zip(q0, a))
        speed = min(SETTLE_SPEED, max(far / 0.5, 0.01))             # half a second at least: a few mrad are not rushed
        wps = [dict(name=name, joints={**dict(zip(COMMANDED, p)), **dict(zip(BASE, seg.base_a))})
               for name, p in (("the measured posture", q0), (seg.name, a))]
        path = step_flow(wps, COMMANDED, [dict(v=speed, a=min(SETTLE_ACCEL, speed / STEP_RAMP))],
                         dict(joint_v=rp.MAX_SPEED, body_v=rp.MAX_SPEED, joint_a=STEP_ACCEL, **CHASSIS_LAW))
        fr = FlowRun(path, "step", 1.0, 0, 1, (0, 1), (), 0.0, (seg,), first.seg.stop_error)
        FlowDriver(self, fr, [Step(seg, "arm")], None, settling=True).piece(0, 1)

    def rest(self, seg: Seg) -> None:
        """The rest a plan asks for after an arm move (hold_s, the end of a tip): nothing is sent (the arms keep
        the last target), the joints are watched on the end posture for that long, against the bound of the move
        that brought them there; the torque guard and the status watch go on."""
        self.arms_moving = False
        pace, t0 = Pacer(), time.monotonic()
        while time.monotonic() - t0 < seg.hold:
            pace.wait()
            e = [x - y for x, y in zip(self.read(), seg.qb)]
            dev = measure(seg.rows, e)
            if dev > ABORT_SHARE:
                raise Abort(f"the arms left the posture they rest on after {seg.name}: they use {dev:.2f} of the "
                            f"move's bound (abort at {ABORT_SHARE}): {worst_joints(seg.rows, e)}")
            self.status()


class FlowDriver:
    """Drives a path with a time law from one rest to the next as a stream of servo targets (see the module
    text): a flowing plan, a plan driven move by move, the short way onto the first posture. The state it keeps
    between two pieces is where the chassis is in the plan: which legs have finished, which stop poses were read."""

    def __init__(self, g2: ScoopG2, fr: FlowRun, every: list[Step], pose: PoseSource | None,
                 settling: bool = False) -> None:
        self.g2, self.fr, self.every, self.pose, self.settling = g2, fr, every, pose, settling
        self.p, self.segs = fr.path, fr.segs
        self.lines = [Line(sg.qa, sg.qb, sg.rows) for sg in fr.segs]
        self.drives = [k for k, sg in enumerate(fr.segs) if sg.kind != "arm"]
        self.leg: dict | None = None                    # the chassis leg under way
        self.done: set[int] = set()                     # drive moves whose leg has finished
        self.confirmed: set[int] = set()                # of those, the ones whose stop pose was read inside its error
        before = max((d for d in self.drives if d < fr.first), default=-1)
        self.rest_lo = max(before + 1, fr.first)        # the earliest move the chassis' present rest pose belongs to
        self.rest_s = self.p.S[self.rest_lo]
        self.rest_at = (fr.segs[fr.first].base_a, fr.start_error if fr.first == 0 else fr.segs[fr.first - 1].stop_error)
        self.next_drive = next((d for d in self.drives if d >= fr.first), None)
        # The TARGET is what the time law drives: self.tau is its plan time and self.rate its time scale. Every
        # request sends the posture at self.tau. The COMMAND (self.cmd), where the joints are expected and what the
        # monitors use, is the target of SERVO_LAG ago.
        self.tau, self.rate, self.caps = self.p.t_leave(fr.first), 0.0, []
        self.t_piece = self.cmd = self.tau
        self.q_seen: tuple[float, ...] | None = None    # the last joint reading of a run
        self.t_last = time.monotonic()                       # when the time law was last moved on (a request follows it)
        self.v_sent = 0.0                                    # rad/s: the speed of the last target sent (fastest joint)
        self.tau_sent: float | None = None                   # the plan time of the last target this driver sent
        self.ran_out: tuple[float, float, float] | None = None   # the last target that ran out at speed: when, how
        #                                                      old it was by then (s), its speed (rad/s)
        self.read_took = 0.0                                 # s: how long the last joint state read of the stream took
        self.hist: list[tuple[float, float]] = []       # (time, plan time of the target) of the last requests
        self.late, self.waited = 0, 0.0                 # requests that came late; s the command stood still inside a piece
        self.late_at: list[float] = []                  # when the last late targets came
        self.slow: deque = deque(maxlen=SERVO_SLOW_WINDOW)      # of the last targets: was the gap above SERVO_SLOW_GAP
        self.gap_max, self.gaps_over, self.skipped = 0.0, 0, 0     # of the stream: the longest gap between two requests,
        #                                                 gaps longer than the control period, slots skipped
        self.silent = False                             # the piece under way moves no arm joint: nothing of it is sent
        self.span = (0.0, self.p.S[-1], 0.0, self.p.S[-1])    # full flow: where the pose source has the chassis (_span)

    # ---- where things are ------------------------------------------------------------------------------------------
    def where(self) -> str:
        p = self.p
        s = p.s_at(self.cmd)
        k = min(p.segment(max(s - 1e-9, 0.0)), p.n - 1)
        return (f"on the way to {p.names[k + 1]} (move {k + 1} of {p.n}), {100 * (s - p.S[k]) / p.len[k]:.0f} % of it, "
                f"at {self.rate:.2f} of the plan's speed")

    def _valid(self, j: int) -> bool:
        """May the measured joints be judged by the bound of move j, given where the chassis is? Unless the pose
        is read all the time (full flow), a leg under way allows its own move only, and a chassis at rest the
        moves that share its rest pose."""
        if self.fr.mode == "full":
            return True
        if self.leg is not None:
            return j == self.leg["d"]
        return self.rest_lo <= j <= (self.next_drive if self.next_drive is not None else self.p.n - 1)

    def occupancy(self, q: tuple[float, ...], a: int, b: int) -> tuple[float, float, int]:
        """(measure, path position, move): the measured joints against the line of every move from the one the
        command was on FLOW_TRAIL ago to the one the target is on now (the joints are somewhere between the two),
        and of the neighbour inside a rounded corner; the smallest."""
        p = self.p
        s_c, s_t = p.s_at(self.cmd), p.s_at(self.tau)
        s_back = p.s_at(max(self.cmd - FLOW_TRAIL, self.t_piece))
        kb, kc = max(p.segment(s_back), a), min(p.segment(s_t), b - 1)
        cand = set(range(kb, kc + 1))
        if kb > a and s_back - p.S[kb] < p.blend[kb]:
            cand.add(kb - 1)
        if kc + 1 < b and p.S[kc + 1] - s_t < p.blend[kc + 1]:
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

    def _left(self, q: tuple[float, ...], occ: float, j: int, where: str) -> Abort:
        sg = self.segs[j]
        if self.settling:
            return Abort(f"while the joints were brought onto the first posture they use {occ:.2f} of the first move's "
                         f"bound (abort at {ABORT_SHARE}): {worst_joints(sg.rows, self._off(q, j))}: the servo error at "
                         "rest is too large for this plan")
        what = (f"the joints left the planned path {where}: they use {occ:.2f} of the bound of the move to {sg.name}"
                if self.p.arm_moves[j] else
                f"the arms left the posture they must hold during the chassis leg {sg.name} ({where}): they use "
                f"{occ:.2f} of the leg's bound")
        return Abort(f"{what} (abort at {ABORT_SHARE}): {worst_joints(sg.rows, self._off(q, j))}")

    # ---- the chassis -----------------------------------------------------------------------------------------------
    def _send_part(self, leg: dict) -> None:
        part = leg["pending"].pop(0)
        leg.update(part=part, old=self.g2.begin_leg(part), t0=time.monotonic(), state="starting")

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
            if self.fr.mode != "step":                  # a plan driven move by move: check_pose says it, after the move
                LOG.info("  %s: chassis %.1f cm and %.1f deg off the plan (%s), inside the accepted %g cm and %g deg",
                         sg.name, off_m * 100, off_deg, self.pose.call, sg.stop_error[0] * 100, sg.stop_error[1])
        elif self.fr.mode != "full" and d + 1 in self.fr.stops:
            if self.fr.mode != "step":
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
                elif time.monotonic() - leg["t0"] > rp.TASK_START_TIMEOUT:
                    raise Abort(f"{leg['part'].name}: get_task_state still shows the earlier task {leg['old']} "
                                f"{rp.TASK_START_TIMEOUT:.0f} s after relative_move")
            if leg["state"] == "running":
                if g2._chassis_done(leg["part"]):
                    if leg["pending"]:
                        self._send_part(leg)
                    else:
                        self._finished(leg["d"])
                elif time.monotonic() - leg["t0"] > rp.CHASSIS_TIMEOUT:
                    raise Abort(f"relative_move did not finish within {rp.CHASSIS_TIMEOUT:.0f} s")
            return
        d = self.next_drive
        if d is None or d >= b or self.p.s_at(self.cmd) < self.p.S[d] - 1e-9:
            return
        dev = self.lines[d].dev(q)[0]
        if dev <= SEND_SHARE:
            self.leg = dict(d=d, pending=list(self.every[d].legs))
            self._send_part(self.leg)
        elif self.fr.mode == "step":
            # the arms rest on the waypoint the leg starts from: there is nothing to wait for
            raise Abort(f"the arms are off the posture the chassis leg {self.segs[d].name} starts from: they use "
                        f"{dev:.2f} of the leg's bound (limit {SEND_SHARE}: {worst_joints(self.segs[d].rows, self._off(q, d))}); "
                        "the leg was not started")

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
        """May the command pass waypoint k, where the chassis leg of the move before ends? When that leg has
        finished; in full flow at a station, when its stop pose was also read inside the accepted error. (The next
        relative_move cannot start before the leg has finished, and arms that ran on into its move would leave the
        chassis behind.)"""
        d, fr = k - 1, self.fr
        if fr.mode == "full" and k in fr.stations:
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
        if not 0 < k < b or s_c <= s_m or p.blend[k] <= 0:
            return 0.0
        e = [(s_c - s_m) * abs(x - y) for x, y in zip(p.v[k], p.v[k - 1])]
        return measure(self.segs[k - 1].rows + self.segs[k].rows, e)

    # ---- the stream ------------------------------------------------------------------------------------------------
    def _mark(self, now: float, rest: bool = False) -> None:
        """Note where the target is at the moment `now` (rest=True: the arms have come to rest on it, what was
        before does not count)."""
        if rest:
            self.hist = []
        self.hist.append((now, self.tau))
        while len(self.hist) > 2 and self.hist[1][0] <= now - SERVO_LAG - 2 * SERVO_GAP:
            del self.hist[0]

    def _command(self, t: float) -> float:
        """The plan time of the command at the moment t: where the target was SERVO_LAG before."""
        t -= SERVO_LAG
        h = self.hist
        if not h or t <= h[0][0]:
            return h[0][1] if h else self.tau
        for (t0, a), (t1, b) in zip(h, h[1:]):
            if t <= t1:
                return a + (b - a) * (t - t0) / (t1 - t0) if t1 > t0 else b
        return h[-1][1]

    def _request(self, detail: str) -> None:
        """Send the target: the posture the time law has reached (self.tau)."""
        p = self.p
        self.g2.servo(p.posture(p.s_at(self.tau)), detail)
        self.tau_sent = self.tau             # where on the path the last target that went out is
        # the speed of this target (rad/s, its fastest joint): what the stream ends at if no target follows
        self.v_sent = self.rate * max(abs(v) for v, _, _ in p.rows(self.tau, False))

    def _advance(self, dt: float, want: float | None, caps: list) -> None:
        """Move the target on by dt of real time: the time scale goes toward `want` no faster than the ramps and
        the plan's joint acceleration limits allow (None: straight to rest), stays under every braking curve in
        `caps`, and the target does not pass the first stop of those."""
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
        Whatever ends it early (an abort, a torque trip, Ctrl-C, an error) brakes the arms along the path first."""
        try:
            worst = self._piece(a, b)
            self.rate = 0.0
            return worst
        except BaseException:
            self.g2.braked = self.brake()
            raise
        finally:
            self.g2.arms_moving = False

    def _piece(self, a: int, b: int) -> float:
        p, fr, g2 = self.p, self.fr, self.g2
        self.tau, self.rate, self.t_piece = p.t_leave(a), 0.0, p.t_leave(a)
        self.cmd = self.tau
        # a piece in which no arm moves (a chassis leg with the arms still): nothing is sent, the arms keep the
        # target they have; the joints, the effort and the status are watched all the same
        silent = self.silent = not any(p.arm_moves[k] for k in range(a, b))
        g2.prime(f"the run to {p.names[b]}")
        self._mark(time.monotonic(), rest=True)
        end = p.brake_curve(p.t_arrive(b), self.tau, chassis=False)
        # the waypoints inside the piece the command may have to wait before: the end of every chassis leg (_may_pass)
        gates = {d + 1: p.brake_curve(p.t_arrive(d + 1), self.tau, chassis=False) for d in self.drives
                 if a <= d and d + 1 < b}
        self.caps = [end]
        want, worst, q = fr.rate, 0.0, None
        if p.motion(self.tau)[1] <= 1e-6:                # the path rests here: its own time law starts from rest
            self.rate = fr.rate
        pace = Pacer()
        last = read_at = changed_at = wait_from = time.monotonic()
        occ_was = grow = 0.0
        first = True
        while True:
            t = time.monotonic()
            before, q = q, g2.read()                     # the effort of this reading goes to the torque guard
            self.read_took = time.monotonic() - t
            self.q_seen = q
            if silent and (t - read_at) * self.rate > FLOW_READ_GAP:
                # (where the arms move, a gap this long is a late target first: the arms have stopped on the last one)
                raise Abort(f"{t - read_at:.3f} s between two joint state reads, {self.where()}: the joint states come "
                            f"too slowly to watch the arms hold during the leg (more than {FLOW_READ_GAP} s)")
            read_at = t
            self.cmd = self._command(t)
            if fr.mode == "full":
                self.span = self._span()
            self.chassis(q, b)
            occ, s_m, j = self.occupancy(q, a, b)
            worst = max(worst, occ)
            if occ > ABORT_SHARE:
                raise self._left(q, occ, j, self.where())
            # a move with the arms still (the chassis alone under way) shows the same readings in a healthy robot
            moving = self.rate * max(abs(v) for v, _, _ in p.rows(self.cmd, False)) > MOVING_SPEED
            g2.arms_moving = moving
            g2.movers = frozenset(n for n, (v, _, _) in zip(COMMANDED, p.rows(self.cmd, False))
                                  if self.rate * abs(v) > MOVING_SPEED) if moving else frozenset()
            if q != before or not moving:
                changed_at = t
            elif t - changed_at >= FROZEN:
                raise Abort(f"the joint readings have not changed at all for {t - changed_at:.2f} s {self.where()}, "
                            "while the arms are commanded to move: the joint states are frozen (or no joint moves); "
                            "the posture is not known")
            # slower while the joints use much of the bound, lag so far along the path that the next corner would
            # take them there, or are on the way there: the use of the bound FLOW_LOOK from now at the rate it grows
            grow += min(1.0, SERVO_PERIOD / FLOW_SMOOTH) * (max(0.0, occ - occ_was) / SERVO_PERIOD - grow)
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
                wait_from = t
            elif t - wait_from > rp.CHASSIS_TIMEOUT:
                raise Abort(f"the motion has waited {t - wait_from:.0f} s {self.where()} and cannot go on (the "
                            "chassis leg before it did not finish, or its stop pose was not read)")
            self.waited += SERVO_PERIOD if self.rate == 0.0 and self.tau > self.t_piece else 0.0
            self.caps = [end] + [c for k, c in gates.items() if c.t_stop >= self.tau and not self._may_pass(k)]
            # The target is for the moment it is sent: the time law goes on by the true time since the request before.
            now = time.monotonic()
            gap = now - last
            if not first and not silent:
                self.gap_max = max(self.gap_max, gap)
                self.gaps_over += gap > SERVO_CONTROL_PERIOD + 1e-9
            is_late = gap > SERVO_GAP and not silent
            if not first and not silent:
                self.slow.append(gap > SERVO_SLOW_GAP + 1e-9)
            if is_late:
                # the last target ran out long before this request: the arms are at rest on it. Go on from there,
                # from rest. Counted whatever the time scale was (a request after a late one finds it 0)
                self.late += 1
                if self.v_sent > MOVING_SPEED:           # for the message of an abort that finds the target at rest
                    self.ran_out = (now, gap, self.v_sent)
                self.late_at = [x for x in self.late_at if now - x <= SERVO_LATE_SPAN] + [now]
                LOG.warning("  a target came %.0f ms after the one before, %s: the motion starts again from rest on the "
                            "last target", gap * 1e3, self.where())
                self.rate = 0.0
                self._mark(now, rest=True)
                slow = (f"more than {SERVO_GAP * 1e3:.0f} ms after the one before (the last {gap * 1e3:.0f} ms), "
                        f"{self.where()}: reading the joints and sending a target take too long to stream a motion "
                        f"every {SERVO_PERIOD * 1e3:.0f} ms")
                if len(self.late_at) >= SERVO_LATE_MANY:
                    raise Abort(f"{len(self.late_at)} targets within {SERVO_LATE_SPAN:g} s came {slow}")
            else:
                self._advance(gap, want, self.caps)
                self._mark(now)
            last = self.t_last = now
            first = False
            if not silent:
                self._request(f"g2_scoop:{p.names[min(j + 1, p.n)]}")
            # checked after this target has gone out: the brake of the abort then goes on from it, on the grid
            if sum(self.slow) >= SERVO_SLOW_MANY:
                raise Abort(f"{sum(self.slow)} of the last {len(self.slow)} targets came more than "
                            f"{SERVO_SLOW_GAP * 1e3:.0f} ms after the one before (this one {gap * 1e3:.0f} ms, the "
                            f"longest of the run {self.gap_max * 1e3:.0f} ms), {self.where()}: the stream does not "
                            f"keep its pace of a target every {SERVO_PERIOD * 1e3:.0f} ms (reading the joints or "
                            "sending takes too long, or the machine is busy)")
            g2.status()
            pace.wait()
        self.skipped += pace.skipped
        return max(worst, self._arrive(a, b, silent))

    def _arrive(self, a: int, b: int, silent: bool) -> float:
        """At rest on waypoint b: wait for the chassis leg that ends there, then for the joints to stay on the
        posture for DWELL inside ARRIVE_SHARE of the bound of the move before and the move after. The target, at
        rest, is sent on until then."""
        p, g2 = self.p, self.g2
        end = p.posture(p.S[b])
        rows = self.segs[b - 1].rows + (self.segs[b].rows if b < self.fr.last else ())
        worst, arrived, t0 = 0.0, None, time.monotonic()
        moved = self.q_seen                  # the last reading while the target moved
        same = moved is not None
        self.caps = [p.brake_curve(self.tau, self.tau, chassis=False)]
        g2.arms_moving = False
        pace = Pacer()
        while True:
            now = time.monotonic()
            q = g2.read()
            self.cmd = self._command(now)
            same = same and q == moved
            busy = self.leg is not None
            self.chassis(q, b)
            occ, _, j = self.occupancy(q, a, b)
            worst = max(worst, occ)
            if occ > ABORT_SHARE:
                raise self._left(q, occ, j, f"at rest on {p.names[b]}")
            legs_done = self.leg is None and all(d in self.done for d in self.drives if a <= d < b)
            e = [x - y for x, y in zip(q, end)]
            if busy and self.leg is None:
                t0 = now
            if legs_done and measure(rows, e) <= ARRIVE_SHARE:
                if arrived is None or measure(rows, [x - y for x, y in zip(q, arrived[1])]) > REST_SHARE:
                    arrived = (now, q)
                elif now - arrived[0] >= DWELL:
                    self.skipped += pace.skipped
                    return worst
            else:
                arrived = None
            if now - t0 > (rp.CHASSIS_TIMEOUT if not legs_done else SETTLE_TIMEOUT):
                if not legs_done:
                    raise Abort(f"the chassis leg that ends on {p.names[b]} did not finish (or was never started: the "
                                f"joints were not inside its bound) {now - t0:.0f} s after the arms came to rest there")
                if same and not silent:
                    raise Abort(f"the joint readings have not changed at all since the target was still moving, "
                                f"{now - t0:.1f} s ago, and are off the rest posture on {p.names[b]} "
                                f"({worst_joints(rows, e)}): the joint states are frozen; the posture is not known")
                if self.settling:
                    raise Abort(f"the joints did not come onto the first posture in {SETTLE_TIMEOUT:.0f} s (they use "
                                f"{measure(rows, e):.2f} of the first move's bound, {ARRIVE_SHARE} is needed: "
                                f"{worst_joints(rows, e)}): the servo error at rest is too large for this plan")
                raise Abort(f"the joints do not come to rest on {p.names[b]}, {now - t0:.1f} s after the target did: "
                            f"there they use {measure(rows, e):.2f} of the bound of the moves that meet there "
                            f"({ARRIVE_SHARE} is needed: {worst_joints(rows, e)})")
            if not silent:
                self._mark(time.monotonic())
                self._request(f"g2_scoop:{p.names[b]}[rest]")
            g2.status()
            pace.wait()

    def brake(self) -> str:
        """An abort in motion: cancel the chassis leg under way, then take the time scale to 0 as fast as the plan's
        acceleration limits allow, the target staying on the planned path and before every stop it was held to.
        After the last of these targets nothing more is sent (ScoopG2.stop). Returns what was done, for the message.

        The braking targets come first. Each goes out in its slot before anything else is done, and the joint state
        is read after it, only for the record of the torque guard (nothing read here can stop the brake), and only
        while the reads are quick: once one took more than SERVO_READ_SPARE (the last of the stream, or one in the
        brake) there are no more, since a longer read costs the next target its slot and a few of them let the
        target run out at speed. Where the last target had run out already when the brake begins (it is older than
        SERVO_GAP), or a braking target comes that late, the arms have stopped on it by themselves; no braking
        target follows, and the message says that, not "braked"."""
        g2, p = self.g2, self.p
        sent = held = 0
        try:
            if g2.leg_running:
                g2.cancel_chassis()          # at once, and in a thread of its own: it costs no braking target
            if self.silent:                  # no arm moves in this piece and nothing of it was sent: nothing to brake
                self.rate = 0.0
                return ""
            t0 = time.monotonic()
            age, v_end = t0 - self.t_last, self.v_sent
            if age <= SERVO_GAP and self.rate <= 0.0:
                return self._at_rest(t0)     # the last target is at rest
            s0, caps = p.s_at(self.tau), self.caps or [p.brake_curve(p.duration, chassis=False)]
            quick = self.read_took <= SERVO_READ_SPARE
            if age < SERVO_PERIOD - 1e-6:    # the first braking target: one period after the last target, or at
                time.sleep(SERVO_PERIOD - age)       # once when that is over already (never sooner: no burst)
            pace = Pacer()                   # the grid of the brake starts with its first target
            while self.rate > 0.0 or sent == 0:
                now = time.monotonic()
                age = now - self.t_last
                if age > SERVO_GAP or now - t0 >= FLOW_BRAKE_TIMEOUT:
                    break
                rate = self.rate
                self._advance(age, None, caps)
                back = self._inside_step()
                held += back
                if back and self.rate <= 0.0:
                    # the law came to rest in the very step that was held back: the target is short of that rest
                    # and this step is a large one. The brake does not end on it: it goes on from here at half
                    # the rate, until a step of the law's own ends at rest (a last step of about a * dt * dt)
                    self.rate = 0.5 * rate
                self._mark(now)
                self.t_last = now
                self._request("g2_scoop:brake")
                sent += 1
                if self.rate <= 0.0:
                    break
                if quick:                    # the torque guard goes on seeing the effort
                    t = time.monotonic()
                    try:
                        g2.read()
                    except BaseException:
                        pass
                    quick = time.monotonic() - t <= SERVO_READ_SPARE
                pace.wait()
            if self.rate <= 0.0 and sent:
                self.cmd = self.tau
                return (f"The arms were braked along the planned path: the target came to rest "
                        f"{time.monotonic() - t0:.2f} s and {p.s_at(self.tau) - s0:.3f} rad of path later, {self.where()}."
                        + (f" ({held} braking target(s) were put nearer on the path than the time law had them, to stay "
                           "inside the step limit from the last target that went out.)" if held else ""))
            # the stream ended with the target short of rest: the arms stop on the last target by themselves
            v_end = self.v_sent if sent else v_end
            self.rate = 0.0
            self._mark(time.monotonic(), rest=True)
            self.cmd = self.tau
            if not sent and v_end <= MOVING_SPEED:
                return self._at_rest(t0)     # it ran out at rest (the target after a late one starts from rest)
            why = (f"the last target was {age * 1e3:.0f} ms old (a target runs out after {SERVO_GAP * 1e3:.0f} ms)"
                   if age > SERVO_GAP else f"the target was not at rest after {FLOW_BRAKE_TIMEOUT:g} s of braking")
            end = (f"the stream ended with the target at {v_end:.2f} rad/s (its fastest joint), {self.where()}, and "
                   "the arms stopped on that target by themselves")
            if age > SERVO_GAP and g2.cancel is not None and not g2.cancel.finished.is_set():
                # it runs in its own thread and should hold up nothing; if the library lets only one call run at a
                # time, it did
                end += (" (the chassis cancel call was still under way in its thread: if a target waited for it, that "
                        "is the cause)")
            if not sent:
                return f"No braking target was sent: {why} when the brake began, so {end}."
            return (f"Braking along the planned path was cut short after {sent} braking target(s), "
                    f"{p.s_at(self.tau) - s0:.3f} rad of path on: {why}, so {end}.")
        except BaseException as exc:
            why = "Ctrl-C again, during the brake" if isinstance(exc, KeyboardInterrupt) else f"{type(exc).__name__}: {exc}"
            return (f"Braking the arms along the planned path FAILED ({why}) after {sent} braking "
                    "target(s): the stream ended with the target still moving, the arms stop on it by themselves.")

    def _inside_step(self) -> int:
        """Keep a braking target inside the step limit of the interface (ScoopG2.servo refuses a larger step, and
        that would end the brake with the target at speed). The step is counted from the last target that went
        out. After a target was lost in the send call, at gaps of 20 ms, the time law is more than SERVO_STEP
        past that one: the target is then put on the path between the two, as far on as the limit allows, and the
        law brakes on from there. The limit is not widened; the target is never before the last one sent.
        Returns 1 when the target was held back."""
        g2, p = self.g2, self.p
        ref, lo = g2.last_target, self.tau_sent
        limit = SERVO_STEP * 0.999

        def step(tau: float) -> float:
            return max(abs(x - y) for x, y in zip(p.posture(p.s_at(tau)), ref))

        if ref is None or lo is None or lo >= self.tau or step(self.tau) <= limit or step(lo) > limit:
            return 0                         # inside the limit, or the last target is not one of this path
        hi = self.tau
        for _ in range(40):                  # lo is inside the limit, hi is not
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if step(mid) <= limit else (lo, mid)
        self.tau = lo
        return 1

    def _at_rest(self, now: float) -> str:
        """The words of a brake that found the target at rest. Where it is at rest because a late target ended the
        stream at speed shortly before, that is said: this stop was not a brake along the path either."""
        if self.ran_out is None or now - self.ran_out[0] > SERVO_LATE_SPAN:
            return ""
        t, gap, v = self.ran_out
        return (f"Nothing was left to brake, the target was at rest: {now - t:.2f} s before, the stream had ended with the "
                f"target at {v:.2f} rad/s (its fastest joint) when the next target came {gap * 1e3:.0f} ms after it (a "
                f"target runs out after {SERVO_GAP * 1e3:.0f} ms), and the arms stopped on that target by themselves; "
                "the motion started again from rest there.")

    def stream_line(self) -> str:
        return (f"{self.g2.targets} targets sent; the longest gap between two of a stream {self.gap_max * 1e3:.0f} ms, "
                f"{self.gaps_over} gap(s) above the control period of {SERVO_CONTROL_PERIOD * 1e3:.0f} ms, {self.late} late "
                f"(above {SERVO_GAP * 1e3:.0f} ms), {self.skipped} slot(s) skipped; the status read took up to "
                f"{(self.g2.watch.cost if self.g2.watch else 0.0) * 1e3:.0f} ms (in its own thread)")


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


def move_time(fr: FlowRun, step: Step) -> float:
    """s the time law of a plan driven move by move takes for a move."""
    k = step.number - 1
    return fr.path.t_arrive(k + 1) - fr.path.t_leave(k)


def describe(step: Step, total: int = 0, fr: FlowRun | None = None) -> str:
    nr = f"{step.number}/{total} " if total else ""
    arm = ""
    if step.speed > 0:
        arm = (f"{move_time(fr, step):5.1f}s, " if fr is not None else "") + \
            f"fastest joint {step.speed:.3f} rad/s, {_allows(step.seg)}"
    if step.kind == "arm":
        rest = f", then rests {step.seg.hold:g} s" if step.seg.hold > 0 else ""
        return f"{nr}[arms   ] -> {step.name:18s} {arm}{rest}: {step.seg.note}"
    dx, dy, dyaw = step.seg.rel
    leg = f"relative_move dx={dx:+.3f} m dy={dy:+.3f} m dyaw={math.degrees(dyaw):+6.1f} deg in {len(step.legs)} part(s)"
    if step.kind == "combo":
        return f"{nr}[combo  ] {step.name:21s} {leg}, arms meanwhile {arm}: {step.seg.note}"
    return f"{nr}[chassis] {step.name:21s} {leg}, arms hold ({_allows(step.seg)}): {step.seg.note}"


def servo_lines(share: float) -> list[str]:
    """What both dry runs say about the stream, the torque guard and real execution."""
    out = [f"Joint motion: a stream of position targets through joint_servo_control, one every {SERVO_PERIOD * 1e3:.0f} ms "
           f"(control_period {SERVO_CONTROL_PERIOD * 1e3:.0f} ms), normal mode only; joint_control_request is not used. A "
           f"target up to {SERVO_GAP * 1e3:.0f} ms after the one before goes on with the motion; later ones start it again "
           f"from rest (no braking targets are sent for it). {SERVO_LATE_MANY} of those within {SERVO_LATE_SPAN:g} s abort, and so "
           f"do {SERVO_SLOW_MANY} gaps above {SERVO_SLOW_GAP * 1e3:.0f} ms among the last {SERVO_SLOW_WINDOW} targets.",
           f"Torque guard on --execute (always on): stop at {100 * share:.0f} % of the rated torque of an arm joint "
           f"(median of {TORQUE_FILTER} samples; "
           + ", ".join(f"j{i + 1} {share * r:.1f}" for i, r in enumerate(TORQUE_RATED)) + f" Nm), at {100 * TORQUE_HARD:.0f} % "
           "on one sample. The waist and the head have no limit here."]
    open_ = [k for k in SERVO_QUESTIONS if k not in SERVO_ANSWERED]
    out.append("Real execution of any plan: " + ("open" if not open_ else "REFUSED. Not known about the servo interface "
                                                 "(a small test on the robot answers these, docs/SCOOP_CYCLE.md):"))
    return out + [f"  - {k}: {SERVO_QUESTIONS[k]}" for k in open_]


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
    "The torque guard stops a run; it does not free the arm. After a trip the arm holds the last target, possibly "
    "still pressed against what stopped it: the message says what the effort is at rest and when to use the E-STOP.",
    "Not checked by the runner: spill, the ceiling above the unfold, people.",
)


def dry_run(plan: ScoopPlan, steps: list[Step], vmax: float, every: list[Step], fr: FlowRun | None,
            share: float = TORQUE_SHARE) -> None:
    total = len(every)
    r, l = OPTIONS[plan.tool]
    LOG.info("DRY RUN: %s, %s (scoop %s on the right arm, %s on the left, no gripper), %s arm, layout measured: %s",
             plan.source.name, plan.tool, r, l, plan.expected_arm, plan.layout_measured)
    LOG.info("Camera mount the plan was made with: %s (%s)%s", plan.camera, CAMERAS[plan.camera],
             f", scoops {plan.doc['camera_plate_m'] * 1000:g} mm further out" if _finite(plan.doc.get("camera_plate_m")) else "")
    LOG.info("plan sha256 %s", plan.sha)
    LOG.info("Speed %.2f rad/s (cap %.1f). Every arm move is a stream of in-step targets on the plan's line, at rest at "
             "both ends, watched against the line.", vmax, rp.MAX_SPEED)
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
    LOG.info("Phases (moves, arm time, speed of the fastest joint, tightest abort limit, chassis legs):")
    groups: list[list[Step]] = []
    for s in steps:
        if groups and groups[-1][0].phase == s.phase:
            groups[-1].append(s)
        else:
            groups.append([s])
    for g in groups:
        arms = [s for s in g if s.speed > 0]
        legs = [s for s in g if s.legs]
        on_all, on_one = min(s.seg.allows[0] for s in g), min(s.seg.allows[1] for s in g)
        text = (f"{sum(move_time(fr, s) for s in arms):6.1f} s, fastest joint {min(s.speed for s in arms):.3f} to "
                f"{max(s.speed for s in arms):.3f} rad/s" if arms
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
    arms = [s for s in steps if s.speed > 0]
    arm_s = sum(move_time(fr, s) for s in arms)
    LOG.info("arm motion ~%.0f s at %.2f rad/s in about %d targets (%.0f per second), plus %d chassis legs "
             "(%d with the arms moving)", arm_s, vmax, round(arm_s / SERVO_PERIOD), 1.0 / SERVO_PERIOD,
             sum(1 for s in steps if s.legs), sum(1 for s in steps if s.kind == "combo"))
    slowed = [s for s in arms if s.speed < vmax * s.seg.scale - 1e-9]
    if slowed:
        LOG.info("%d move(s) run slower than asked, for joint states up to %.0f ms apart; the slowest: %s at %.3f rad/s",
                 len(slowed), STATE_PERIOD * 1e3, *min(((s.name, s.speed) for s in slowed), key=lambda v: v[1]))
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
    for line in servo_lines(share):
        LOG.info(line)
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


def flow_plunge(fr: FlowRun) -> int | None:
    """The move of the run that first plunges into the product."""
    return next((k for k in range(fr.first, fr.last) if fr.segs[k].phase == "PLUNGE"), None)


def flow_dry_run(plan: ScoopPlan, fr: FlowRun, vmax: float, every: list[Step], steps: list[Step],
                 pose_call: str | None = None, share: float = TORQUE_SHARE) -> None:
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
    plunge = flow_plunge(fr)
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
    for line in servo_lines(share):
        LOG.info(line)
    open_ = [k for k in FLOW_QUESTIONS if k not in FLOW_ANSWERED]
    LOG.info("Real execution of a flowing plan: %s", "open" if not open_ else "REFUSED. On top of those, not known "
             "about the controller:")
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


def run_pieces(g2: ScoopG2, plan: ScoopPlan, fr: FlowRun, every: list[Step], pose: PoseSource | None,
               no_step: bool, first: Step) -> int:
    """The motion of a plan, one run between two rests at a time: a move of a plan driven move by move, a run of a
    flowing plan. An exception leaves with `flow_at`: where in the run it was, for the abort message."""
    p, at, drv = fr.path, "before the first run was sent", None
    step = fr.mode == "step"
    try:
        if not step:
            steady_screen(plan, fr, [x - y for x, y in zip(g2.read(), first.seg.qa)])
            for t in flow_tight(plan, fr):
                LOG.warning("tight for a steady joint error: %s", tight_line(t))
        drv = FlowDriver(g2, fr, every, pose)
        plunge, worst = flow_plunge(fr), 0.0
        for a, b in fr.pieces:
            run = (f"move {b} of {p.n} ({p.names[b]})" if step else
                   f"the run {p.names[a]} -> {p.names[b]} (moves {a + 1} to {b} of {p.n})")
            at = f"before {run} was sent"
            LOG.info(describe(every[a], p.n, fr) if step else flow_piece_line(plan, fr, a, b))
            if plunge is not None and a <= plunge < b:
                _require(input(("  The next move is the FIRST PLUNGE into the product. " if step else
                                f"  This run holds the FIRST PLUNGE into the product ({fr.segs[plunge].name}) and does "
                                "not stop before it. ") + f"Type {DIG_PHRASE}: "), DIG_PHRASE)
            elif not no_step:
                input(f"  Enter = send this {'step' if step else 'run'} (E-STOP to stop it), Ctrl-C = abort before sending ")
            g2.check_ok()
            at, t0 = f"in {run}", time.monotonic()
            dev = drv.piece(a, b)
            worst = max(worst, dev)
            if step:
                if every[a].speed > 0:
                    LOG.info("  largest deviation from the line: %.0f %% of the plan's bound (abort at %.0f %%)",
                             100 * dev, 100 * ABORT_SHARE)
            else:
                LOG.info("  largest use of the plan's bound: %.0f %% (abort at %.0f %%); %.1f s (the plan's own timing: "
                         "%.1f s)", 100 * dev, 100 * ABORT_SHARE, time.monotonic() - t0, p.t_arrive(b) - p.t_leave(a))
            if g2.guard is not None:
                LOG.info("  torque so far, peak share of rated: %s", g2.guard.peaks(3))
            if p.hold(b) > 0:
                at = f"in the rest after {run}"
                g2.rest(fr.segs[b - 1])
            if every[b - 1].legs if step else (fr.mode == "mixed" and b in fr.stations):
                at = f"after {run}, at the check of the chassis stop"
                check_pose(every[b - 1], pose)
        if step:
            LOG.info("done; the largest deviation of the run was %.0f %% of the plan's bound", 100 * worst)
        else:
            LOG.info("done; the largest use of the plan's bound in the run was %.0f %%; %d late target(s); the target "
                     "stood still for %.1f s inside the runs", 100 * worst, drv.late, drv.waited)
        return 0
    except BaseException as exc:
        try:
            exc.flow_at = at
        except Exception:
            pass
        raise
    finally:
        if drv is not None:
            LOG.info("stream: %s", drv.stream_line())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, required=True, help="a plan of plan_scoop.py")
    ap.add_argument("--scoops", choices=list(SCOOPS), help="the scoops on the robot: A, B, or AB (A right, B left)")
    ap.add_argument("--camera", choices=list(CAMERAS),
                    help="the camera mount on the robot: none, forearm, or flange (the plate stacked on the flange)")
    ap.add_argument("--execute", action="store_true", help="move the real robot")
    ap.add_argument("--speed", type=float, default=DEFAULT_SPEED, help="peak joint speed, rad/s (refused above 0.5)")
    ap.add_argument("--torque-share", type=float, default=TORQUE_SHARE,
                    help=f"the torque guard's limit as a share of the rated torque of each arm joint (default "
                         f"{TORQUE_SHARE}; lower is tighter; above {TORQUE_SHARE_MAX} is refused; it cannot be turned off)")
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
        share = check_torque_share(args.torque_share)
        if args.replay_report is not None:
            check_replay_report(args.replay_report, plan)
        elif args.execute:
            raise Abort("--execute needs --replay-report: the report of this plan's physics replay (replay.py), "
                        "made at 0.5 rad/s or less without the velocity feed-forward")
        if plan.flow is None:
            if args.flow:
                raise Abort(f"--flow {args.flow}: {args.plan.name} is not a flowing plan (plan_scoop.py --flow); it is "
                            "driven move by move, with a stop at every waypoint")
            every = plan_steps(plan, vmax, args.sequential)
            i0, i1 = window(every, args.start, args.until)
            steps, total = every[i0:i1], len(every)
            fr = step_run(plan, every, i0, i1) if every else None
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
        if args.execute:
            servo_gate()
        if args.execute and plan.flow is not None:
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
        if plan.flow is not None:
            flow_dry_run(plan, fr, vmax, every, steps, args.pose_call, share)
        else:
            dry_run(plan, steps, vmax, every, fr, share)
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
        g2.watch_status()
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
        g2.start_guard(share)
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
        return run_pieces(g2, plan, fr, every, pose, args.no_step, first)
    except BaseException as exc:
        if isinstance(exc, (SystemExit, GeneratorExit)):
            raise
        reason, code = _reason(exc)
        at = getattr(exc, "flow_at", at)
        try:
            done = g2.stop() if g2 is not None else "The robot was not connected; nothing was sent."
        except BaseException as exc2:
            done = f"Stopping the robot FAILED ({type(exc2).__name__}: {exc2}): use the hardware E-STOP."
        if isinstance(exc, TorqueTrip) and g2 is not None and g2.guard is not None:
            try:
                done += " " + g2.torque_at_rest()
            except BaseException as exc3:
                done += (f" The effort at rest could NOT be read ({type(exc3).__name__}: {exc3}): take it that the arm "
                         "is still loaded.")
        LOG.error("ABORT %s: %s. %s %s", at, reason, done, NEXT)
        LOG.debug("traceback", exc_info=exc)
        return code
    finally:
        if g2 is not None:
            if g2.guard is not None and g2.guard.samples:
                LOG.info("torque, peak share of rated per arm joint over the run: %s", g2.guard.peaks())
            g2.close()


if __name__ == "__main__":
    sys.exit(main())
