"""Tests for the scoop plan runner, on a fake agibot_gdk behind the servo interface: joints that follow the last
target and take time to move, with effort readings (no robot needed)."""
from __future__ import annotations

import gc
import json
import math
import random
import re
import sys
import threading
import types
from pathlib import Path

import pytest

import run_poc_gdk as rp
import run_scoop_gdk as rs
from plan_hash import plan_hash
from test_run_poc_gdk import SERVO_MODE, FakePnc, _navi_req

R1, R2, R4 = "idx61_arm_r_joint1", "idx62_arm_r_joint2", "idx64_arm_r_joint4"
L1, B1, B5 = "idx21_arm_l_joint1", "idx01_body_joint1", "idx05_body_joint5"
NJ = len(rp.COMMANDED)
NO_GRIPPER = dict(left_end_model="", right_end_model="none")
TICK = 0.002               # s, time step of the fake joints
LOOSE = [[1.0 / (NJ * rs.ALL_CAP)] * NJ]      # the loosest bound a plan may state: the caps alone
X0, Y0 = 84 * 0.0254, 60 * 0.0254    # the default start place of plan_scoop.py, m
MAP_START = (5.0, -2.0, 1.0)   # where the fake localization has the robot at the start: not the plan's frame


def _row(**weights: float) -> list[float]:
    """A row of the loosest bound with heavier weights (1/rad) on the named joints."""
    names = dict(R1=R1, R2=R2, R4=R4, L1=L1, B1=B1, B5=B5)
    w = list(LOOSE[0])
    for k, v in weights.items():
        w[rp.COMMANDED.index(names[k])] = v
    return w


def _sync(rows: list | None = None, stop: tuple = (0.03, 2.0), **more) -> dict:
    return dict(rows=rows or LOOSE, pose_error=dict(m=stop[0], deg=stop[1]), stop_pose_error=dict(m=stop[0], deg=stop[1]),
                **more)


def _seal(doc: dict) -> dict:
    if isinstance(doc.get("sync"), dict):
        doc["sync"]["plan_sha256"] = plan_hash(doc)
    return doc


# ---- plans -----------------------------------------------------------------------------------------------------
def _doc(tmp_path: Path, tool: str = "revf2_a", edit=None, name: str = "scoop.json", tamper=None) -> Path:
    """A small scoop cycle: turn, unfold, drive to the bin with the arms moving, hover, plunge, push, back off.
    `edit` changes it as the planner would have written it; `tamper` changes it after the planner's hash."""
    q = {n: 0.0 for n in rp.COMMANDED}
    wps = []

    def wp(name: str, kind: str = "arm", base=(0.0, 0.0, 0.0), dig: bool = False, loaded: bool = False,
           rel: tuple | None = None, group: str | None = None, **joints: float) -> None:
        q.update(joints)
        w = dict(name=name, note=f"note of {name}", kind=kind, ok=True, dig=dig, loaded=loaded,
                 joints={**q, "base_x": X0 + base[0], "base_y": Y0 + base[1], "base_yaw": base[2]})
        if rel:
            w["relative_move"] = dict(dx_m=rel[0], dy_m=rel[1], dyaw_rad=rel[2])
        if group:
            w["combo_group"] = group
        wps.append(w)

    wp("RESET", base=(0.0, 0.0, math.pi / 2))
    wp("TURN_TO_BIN", "drive", rel=(0.0, 0.0, -math.pi / 2))
    wp("UNFOLD~1", **{R1: 0.3, R4: -0.2})
    wp("CARRY", **{R1: 0.6, L1: -0.6, B5: 0.1})
    wp("DRIVE_TO_BIN", "drive", base=(0.5, 0.0, 0.0), rel=(0.5, 0.0, 0.0), group="DRIVE_TO_BIN", **{R2: -0.2})
    wp("HOVER", base=(0.5, 0.0, 0.0), dig=True, **{R4: -0.4})
    wp("PLUNGE", base=(0.5, 0.0, 0.0), dig=True, **{R4: -0.5})
    wp("PUSH", base=(0.5, 0.0, 0.0), dig=True, loaded=True, **{R1: 0.7})
    wp("BACK_OFF", "drive", rel=(-0.5, 0.0, 0.0), loaded=True)
    segments = [dict(frm=a["name"], to=b["name"], kind=b["kind"], ok=True,
                     sync=_sync(**(dict(at_bound=dict(pitch_deg=5.0, lip_m=0.05)) if b["dig"] or b["loaded"] else {})))
                for a, b in zip(wps[:-1], wps[1:])]
    r, l = rs.OPTIONS.get(tool, ("A", "A"))
    doc = dict(task="scoop cycle", expected_arm="crs", expected_end_effector=tool, all_ok=True,
               tools=dict(r=dict(option=r), l=dict(option=l)), layout=dict(measured=True, assumed=dict(
                   bin_height_in=30.0, product_surface_below_rim_m=0.1),
                   stations_in_deg=dict(start=[84.0, 60.0, 90.0], bin=[84.0 + 0.5 / 0.0254, 60.0, 0.0])),
               workcell=dict(bin_height_in=30.0, model=dict(SOURCE_BIN=dict(w=48.0, d=48.0, h=30.0),
                                                            BIN_CUTOUT=dict(w=0.0, sill=24.0, side="w", x=0.0))),
               dig=dict(params=dict(depth=0.08, push=0.14, entry_pitch_deg=-28.0, exit_pitch_deg=-20.0),
                        summary=dict(deepest_lip_below_rim=0.18, deepest_lip_above_floor=0.569)),
               sync=dict(version=rs.SYNC_VERSION, joints=list(rp.COMMANDED), start_pose_error=dict(m=0.03, deg=2.0),
                         moves_too_tight_for_the_steady_error=[]),
               waypoints=wps, segments=segments)
    if edit:
        edit(doc)
    _seal(doc)
    if tamper:
        tamper(doc)
    p = tmp_path / name
    p.write_text(json.dumps(doc))
    return p


def _set_rows(i: int, rows: list):
    return lambda d: d["segments"][i]["sync"].update(rows=rows)


def _one_move(tmp_path: Path, rows: list | None = None, tamper=None) -> Path:
    """One arm move in which four joints travel different distances: the plan for the timing faults."""
    def edit(doc: dict) -> None:
        a = doc["waypoints"][0]
        b = json.loads(json.dumps(a))
        b["name"] = "REACH"
        b["joints"].update({R1: 1.0, L1: -1.0, R2: -0.5, B5: 0.2})
        doc["waypoints"] = [a, b]
        doc["segments"] = [dict(frm="RESET", to="REACH", kind="arm", ok=True, sync=_sync(rows))]
    return _doc(tmp_path, edit=edit, name="one_move.json", tamper=tamper)


def _report(plan: Path, /, drop: tuple = (), **over) -> Path:
    doc = json.loads(plan.read_text())
    rep = dict(plan=plan.name, plan_sha256=plan_hash(doc), tool=doc["expected_end_effector"], max_joint_speed_rad_s=0.5,
               body_joint_speed_rad_s=0.5, arm_velocity_feed_forward=False, smooth_timing=False,
               robot_workcell_contacts=[], robot_self_contacts=[], max_tracking_error_rad=0.04,
               least_margin=dict(env=dict(distance_m=0.0502, required_m=0.05, at="RESET")))
    rep.update(over)
    for key in drop:
        rep.pop(key)
    p = plan.with_name(f"replay_report_{plan.stem}.json")
    p.write_text(json.dumps(rep))
    return p


# ---- the fake robot --------------------------------------------------------------------------------------------
TAU = 0.012                # s, time constant with which a fake joint follows its target
CAP = 2.0                  # rad/s, the fastest a fake joint moves
STIFF = 100.0              # Nm/rad: effort of a fake arm joint per rad between its target and where it is
REST_SHARE = 0.2           # of rated: the effort of a fake arm joint at rest
REAL_SERVO = rs.ScoopG2.servo


class SimRobot:
    """A robot behind the servo interface. Every joint follows the LAST target of joint_servo_control (first order,
    time constant `tau` per joint, no faster than `cap` rad/s per joint; 0: it does not move) and holds it when the
    stream stops; a target outside the limits of the interface raises. Time passes only in time.sleep, in a read
    that costs time and in a request that blocks.

    `offset`: a joint heads for a place beside its targets while a stream runs (it gets there at 0.05 rad/s).
    `drift`: joint -> rad/s it creeps at while a chassis leg runs. `steady`: a constant error of the joint
    READINGS (rad, per joint or one number for all). `fault` breaks the joint states from the moment its
    `when(robot)` is true: kind "nan", "inf", "missing", "text" (for `joint`), "short" (one state only), "raise",
    "frozen" (the same positions and effort under a new timestamp) or "stale" (the same message, timestamp too).
    `lose`: numbers of requests that never arrive; `late`: number -> seconds the request blocks.

    Effort: every arm joint reads REST_SHARE of its rated torque plus `stiff` Nm per rad between its target and
    where it is, plus what `torque(robot)` gives for it (Nm). `effort` breaks it from `when(robot)` on: kind
    "missing" (no such field), "none", "nan" (for `joint`, or all) or "frozen". `stamps=False`: the joint states
    carry no timestamp. `status(robot)` gives (error code, text, mode) of the motion control.

    joint_control_request is the PLANNED interface, which this runner must not use: a request is planned for
    PLAN_TIME before the joints move, and one that arrives meanwhile is dropped. Every call is counted."""
    PLAN_TIME = 0.3

    def __init__(self, cap: dict | None = None, tau: dict | None = None, read_cost=0.0,
                 end_models: dict | None = NO_GRIPPER, arm_type: str | None = "crs", drift: dict | None = None,
                 pose_error: tuple = (0.0, 0.0, 0.0), offset: dict | None = None, steady: dict | float = 0.0,
                 fault: dict | None = None, lose: tuple = (), late: dict | None = None, stamps: bool = True,
                 effort: dict | None = None, torque=None, stiff: dict | None = None, status=None) -> None:
        self.q = {n: 0.0 for n in rp.COMMANDED}
        self.target, self.bias = dict(self.q), {n: 0.0 for n in rp.COMMANDED}
        self.cap, self.tau, self.read_cost = cap or {}, tau or {}, read_cost
        self.offset = offset or {}
        self.steady = steady if isinstance(steady, dict) else {n: steady for n in rp.COMMANDED}
        self.fault, self.faulted = fault, False
        self.drift = drift or {}
        self.end_models, self.arm_type = end_models, arm_type
        self.t, self.log, self.trace = 0.0, [], []
        self.servo_sent: list[tuple[float, str, tuple]] = []      # (send time, what for, positions), lost ones too
        self.detail, self.n_sent, self.last_request = "", 0, -1.0
        self.lose, self.late_by = set(lose), late or {}
        self.gripper_calls, self.driving = 0, False
        self.pose, self.pose_error = list(MAP_START), pose_error
        self.stamps, self.effort_fault, self.torque, self.stiff = stamps, effort, torque, stiff or {}
        self.effort_faulted, self.efforts = False, []             # efforts: (time, {joint: Nm}) as read
        self.status, self.status_reads = status, []
        self.status_cost, self.status_on_main, self.lock = 0.0, 0, None    # s a status call takes (or a callable, inf: hangs)
        self.low_latency, self.planned, self.plan_busy = [], [], -1.0      # what must stay empty
        # the chassis cancel: s the call takes (inf: it never returns; (s, error): it raises after s; a callable of
        # the robot: one of these per call), every call (when, on the streaming thread?), the runner's cancel
        # objects, what lets a call that hangs go at the end, and how many thread starts are still to be refused
        self.cancel_cost, self.cancel_calls, self.cancels, self.lock2 = 0.0, [], [], None
        self.cancel_stop, self.no_thread, self.inline_ok = threading.Event(), 0, False

    def advance(self, dt: float) -> None:
        for _ in range(max(1, round(dt / TICK)) if dt > 0 else 0):
            streaming = self.t - self.last_request <= 0.05
            for n in rp.COMMANDED:
                if streaming and n in self.offset:
                    gap = self.offset[n] - self.bias[n]
                    self.bias[n] += math.copysign(min(abs(gap), 0.05 * TICK), gap)
                if self.driving and n in self.drift:
                    self.bias[n] += self.drift[n] * TICK
                lim = self.cap.get(n, CAP) * TICK
                step = (self.target[n] + self.bias[n] - self.q[n]) * TICK / self.tau.get(n, TAU)
                self.q[n] += max(-lim, min(lim, step))
            self.t += TICK
            self.trace.append(self.measured())
        if self.lock is not None:
            self.lock.tick()
        if self.lock2 is not None and self.lock2.watch is not None:
            self.lock2.tick()

    def measured(self) -> tuple[float, ...]:
        return tuple(self.q[n] + self.steady.get(n, 0.0) for n in rp.COMMANDED)

    def true_effort(self) -> dict[str, float]:
        extra = self.torque(self) if self.torque else {}
        out = {}
        for i, n in enumerate(rp.COMMANDED):
            rest = REST_SHARE * rs.RATED[n] if n in rs.RATED else 5.0
            out[n] = (rest + 0.01 * math.sin(40.0 * self.t + i) + self.stiff.get(n, STIFF) * (self.target[n] - self.q[n])
                      + extra.get(n, 0.0))
        return out

    def get_joint_states(self) -> dict:
        self.advance(self.read_cost(self) if callable(self.read_cost) else self.read_cost)
        effort = self.true_effort()
        self.efforts.append((self.t, effort))
        states = [{"name": n, "motor_position": v, "effort": effort[n], "motor_current": 0.0, "error_code": 0}
                  for n, v in zip(rp.COMMANDED, self.measured())]
        e = self.effort_fault
        if e and (self.effort_faulted or e["when"](self)):
            if e["kind"] == "frozen":
                self.effort_frozen = effort if not self.effort_faulted else self.effort_frozen
            self.effort_faulted = True
            for s in states:
                if e.get("joint") in (None, s["name"]):
                    if e["kind"] == "missing":
                        del s["effort"]
                    else:
                        s["effort"] = dict(none=None, nan=math.nan, frozen=None)[e["kind"]]
                    if e["kind"] == "frozen":
                        s["effort"] = self.effort_frozen[s["name"]]
        msg = {"nums": len(states), "states": states}
        if self.stamps:
            msg["timestamp"] = round(self.t * 1e9)
        f = self.fault
        if f and (self.faulted or f["when"](self)):
            if f["kind"] in ("frozen", "stale"):         # finite, but the same values from now on
                self.frozen = msg if not self.faulted else self.frozen
                self.faulted = True
                return dict(self.frozen, **({} if f["kind"] == "stale" or not self.stamps else {"timestamp": msg["timestamp"]}))
            self.faulted = True
            if f["kind"] == "raise":
                raise RuntimeError("DDS read timed out")
            if f["kind"] == "short":
                return dict(msg, states=states[:1])
            k = rp.COMMANDED.index(f["joint"])
            if f["kind"] == "missing":
                del states[k]
            else:
                states[k]["motor_position"] = dict(nan=math.nan, inf=math.inf, text="n/a")[f["kind"]]
        return msg

    def joint_servo_control(self, req, *args, **kw) -> int:
        if args or kw:
            self.low_latency.append((args, kw))
        assert list(req.joint_names) == rp.COMMANDED and len(req.joint_positions) == len(rp.COMMANDED)
        assert req.control_period == rs.SERVO_CONTROL_PERIOD and not getattr(req, "joint_velocities", None)
        assert all(math.isfinite(v) for v in req.joint_positions)
        self.n_sent += 1
        self.servo_sent.append((self.t, self.detail, tuple(req.joint_positions)))
        if self.n_sent in self.late_by:
            self.advance(self.late_by[self.n_sent])
        if self.n_sent in self.lose:
            self.log.append("lost:" + self.detail)
            return 0
        for n, v in zip(req.joint_names, req.joint_positions):
            if not rs.SERVO_LIMITS[n][0] <= v <= rs.SERVO_LIMITS[n][1]:
                raise RuntimeError(f"joint_servo_control: {n} out of limit")
        self.target.update(zip(req.joint_names, req.joint_positions))
        self.last_request = self.t
        self.log.append(self.detail)
        return 0

    def joint_control_request(self, req) -> int:
        self.planned.append(self.t)
        if self.t < self.plan_busy:
            self.log.append("dropped:planned move")
            return 0
        self.plan_busy = self.t + self.PLAN_TIME
        self.log.append("planned move")
        self.target.update(zip(req.joint_names, req.joint_positions))
        return 0

    def move_ee_pos(self, cmd) -> int:
        self.gripper_calls += 1
        return 0

    def get_end_state(self) -> dict:
        self.gripper_calls += 1
        return {}

    def get_whole_body_status(self) -> dict:
        st = {"right_arm_error": 0, "right_arm_estop": False, **(self.end_models or {})}
        if self.arm_type:
            st["right_arm_type"] = self.arm_type
        return st

    def get_motion_control_status(self):
        """Takes status_cost s of the robot's time, in which the caller is held up and the robot moves on: the
        runner calls this from its status thread, never from the thread that streams."""
        self.status_reads.append(self.t)
        main = threading.current_thread() is threading.main_thread()
        self.status_on_main += main and self.lock is not None and self.lock.watch is not None      # once the thread runs
        cost = self.status_cost(self) if callable(self.status_cost) else self.status_cost
        if cost and self.lock is not None and not main:
            self.lock.wait_until(self.t + cost)
        code, text, mode = self.status(self) if self.status else (0, "", SERVO_MODE)
        return types.SimpleNamespace(error_code=code, error_msg=text, mode=mode)

    def sent(self, name: str) -> list[str]:
        """The targets sent on the way to waypoint `name` (those at rest on it too)."""
        return [e for e in self.log if e in (f"g2_scoop:{name}", f"g2_scoop:{name}[rest]")]

    @property
    def peak_speed(self) -> float:
        return _sent(self)[1]

    def put(self, **joints: float) -> None:
        """Stand on a posture, as if it had always been there."""
        self.q.update(joints)
        self.target = dict(self.q)


def _sent(robot: SimRobot, only: str | None = None) -> tuple[float, float]:
    """What the RECORDED TARGETS say, by the time each was sent: the largest joint acceleration (three-point second
    differences, uneven spacing allowed) and the largest joint speed between two targets. Targets further apart
    than SERVO_GAP are not joined: the arms came to rest on the earlier one (a late request, a rest, a prompt)."""
    gap = rs.SERVO_GAP + 1e-9
    sent = [s for s in robot.servo_sent if only is None or only in s[1]]
    acc = spd = 0.0
    for (t0, _, a), (t1, _, b) in zip(sent, sent[1:]):
        h = t1 - t0
        if 1e-9 < h <= gap:
            spd = max(spd, max(abs(y - x) for x, y in zip(a, b)) / h)
    for (t0, _, a), (t1, _, b), (t2, _, c) in zip(sent, sent[1:], sent[2:]):
        h1, h2 = t1 - t0, t2 - t1
        if 1e-9 < h1 <= gap and 1e-9 < h2 <= gap:
            acc = max(acc, max(abs((z - y) / h2 - (y - x) / h1) for x, y, z in zip(a, b, c)) * 2.0 / (h1 + h2))
    return acc, spd


def cancel_call(robot) -> None:
    """What a fake Pnc.cancel_task does after it has told the chassis: it takes robot.cancel_cost of the robot's
    time before it returns (or raises, or never returns). In the runner's cancel thread that time passes without
    holding up the stream (Lockstep, as for the status thread); on the streaming thread it holds it up."""
    main = threading.current_thread() is threading.main_thread()
    robot.cancel_calls.append((robot.t, main))
    cost = robot.cancel_cost(robot) if callable(robot.cancel_cost) else robot.cancel_cost
    cost, error = cost if isinstance(cost, tuple) else (cost, None)
    if cost and main:
        assert math.isfinite(cost), "a cancel that never returns, called on the streaming thread"
        robot.advance(cost)
    elif cost and robot.lock2 is not None:
        robot.lock2.wait_until(robot.t + cost)
    if error is not None:
        raise error


class PosePnc(FakePnc):
    """FakePnc whose legs move the fake localization pose, off by the robot's pose_error per leg."""

    def cancel_task(self) -> None:
        super().cancel_task()
        cancel_call(self.robot)

    def relative_move(self, req) -> None:
        super().relative_move(req)
        r = self.robot
        dyaw = 2 * math.atan2(req.target.orientation.z, req.target.orientation.w)
        dx, dy = req.target.position.x + r.pose_error[0], req.target.position.y + r.pose_error[1]
        c, s = math.cos(r.pose[2]), math.sin(r.pose[2])
        r.pose = [r.pose[0] + c * dx - s * dy, r.pose[1] + s * dx + c * dy, r.pose[2] + dyaw + r.pose_error[2]]
        r.driving = True

    def get_task_state(self):
        st = super().get_task_state()
        if self.pending is None and self.state == rp.TASK_SUCCESS:
            self.robot.driving = False
        return st


class Operator:
    """Answers the runner's prompts by what they ask; `replies` overrides one kind of prompt."""
    KINDS = ((rs.BIN_PHRASE, "bin"), (rp.ESTOP_PHRASE, "estop"), ("RELOCALIZED", "reloc"), ("FIRST PLUNGE", "dig"),
             (rs.POSE_PHRASE, "pose"), (rs.RECHECK, "recheck"), (rs.START_OFFSET, "offset"),
             (rs.START_PLACE, "place"))
    RIGHT = dict(offset="0 0 0", bin=rs.BIN_PHRASE, estop=rp.ESTOP_PHRASE, reloc="RELOCALIZED", dig=rs.DIG_PHRASE,
                 pose=rs.POSE_PHRASE, recheck=rs.RECHECK, enter="", place="85 60 90")

    def __init__(self, **replies) -> None:
        self.replies, self.asked = replies, []

    def __call__(self, prompt: str = "") -> str:
        kind = next((k for text, k in self.KINDS if text in prompt), "enter")
        self.asked.append(kind)
        reply = self.replies.get(kind, self.RIGHT[kind])
        return reply() if callable(reply) else reply


ROBOTS: list = []          # the fake robots of the test under way


@pytest.fixture(autouse=True)
def free_the_fake_robots():
    """A fake robot keeps every posture it went through, every target and every effort it reported: hundreds of MB
    over a whole stored plan. They are dropped when the test is over, whoever still holds the robot."""
    yield
    for robot in ROBOTS:
        for name in ("trace", "servo_sent", "efforts", "log", "status_reads"):
            getattr(robot, name).clear()
        robot.lock = None
        robot.cancel_stop.set()             # a cancel call that never returns is let go
        robot.lock2 = None
        robot.cancels.clear()
        getattr(robot, "during", {}).clear()
    ROBOTS.clear()
    gc.collect()


class Lockstep:
    """The status thread of the runner on the fake robot's clock. The thread is a real one; time is the robot's,
    which moves only when the streaming thread sleeps or reads. So the two take turns: the status thread waits
    here until the robot's time has come (its pause between two reads, and the time a read takes), and the
    streaming thread, each time it has moved the clock, lets the status thread do all that is due before it goes
    on. What a run does is then the same every time, and a status call takes robot time without taking any from
    the stream, which is what a second thread means."""

    def __init__(self, robot: SimRobot) -> None:
        self.robot, self.cv, self.due, self.watch = robot, threading.Condition(), None, None

    def wait_until(self, due: float) -> None:           # the status thread
        stop = self.watch._stop
        with self.cv:
            self.due = due
            self.cv.notify_all()
            while self.robot.t < due and not stop.is_set():
                self.cv.wait(0.02)
            self.due = None

    def tick(self) -> None:                             # the streaming thread, after the clock has moved
        w, due = self.watch, self.due
        if w is None or (due is not None and due > self.robot.t) or threading.current_thread() is w.thread:
            return
        with self.cv:
            self.cv.notify_all()
            while w.thread.is_alive() and not w._stop.is_set() and (self.due is None or self.due <= self.robot.t):
                self.cv.wait(0.02)


def install_fake(monkeypatch: pytest.MonkeyPatch, robot: SimRobot, operator: Operator, pnc, servo_answered: bool = True) -> None:
    """The fake agibot_gdk, the fake clock and the operator. `servo_answered`: what the FAKE robot answers to the
    questions about the servo interface; the real one has not been asked."""
    class Req:
        pass

    class Slam:
        def get_pose(self):
            x, y, yaw = robot.pose
            return types.SimpleNamespace(pose=types.SimpleNamespace(
                position=types.SimpleNamespace(x=x, y=y, z=0.0),
                orientation=types.SimpleNamespace(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))))

    def servo(self, target, detail):            # the fake robot notes what each target was for
        robot.detail = detail
        return REAL_SERVO(self, target, detail)

    gdk = types.SimpleNamespace(GDKRes=types.SimpleNamespace(kSuccess=0), gdk_init=lambda: 0, gdk_release=lambda: None,
                                Robot=lambda: robot, Pnc=pnc, NaviReq=_navi_req, JointControlReq=Req,
                                JointServoControlReq=Req, Slam=Slam)
    monkeypatch.setitem(sys.modules, "agibot_gdk", gdk)
    monkeypatch.setattr(rs.ScoopG2, "servo", servo)
    lock = robot.lock = Lockstep(robot)
    ROBOTS.append(robot)
    real_start, real_stop = rs.StatusWatch.start, rs.StatusWatch.stop

    def start(self) -> None:
        lock.watch = self
        real_start(self)

    def stop(self) -> None:
        self._stop.set()
        with lock.cv:
            lock.cv.notify_all()
        real_stop(self)
    monkeypatch.setattr(rs.StatusWatch, "start", start)
    monkeypatch.setattr(rs.StatusWatch, "stop", stop)
    monkeypatch.setattr(rs.StatusWatch, "_pause", lambda self, seconds: lock.wait_until(robot.t + seconds))
    # the cancel thread, on the robot's clock in the same way; the stream goes on once the call is under way
    lock2 = robot.lock2 = Lockstep(robot)
    real_cancel = rs.ChassisCancel.start

    def cancel_start(self) -> None:
        if robot.no_thread:
            robot.no_thread -= 1
            raise RuntimeError("can't start new thread")
        lock2.watch = types.SimpleNamespace(thread=self.thread, _stop=robot.cancel_stop)
        robot.cancels.append(self)
        real_cancel(self)
        with lock2.cv:
            while self.thread.is_alive() and lock2.due is None and not self.finished.is_set():
                lock2.cv.wait(0.002)
    monkeypatch.setattr(rs.ChassisCancel, "start", cancel_start)
    monkeypatch.setattr(rs.time, "sleep", robot.advance)
    monkeypatch.setattr(rs.time, "monotonic", lambda: robot.t)
    # the wall clock is another clock, and a test may make it jump (robot.wall): the runner must not read it
    monkeypatch.setattr(rs.time, "time", lambda: 1.8e9 + robot.t + getattr(robot, "wall", 0.0))
    monkeypatch.setattr("builtins.input", operator)
    if servo_answered:
        monkeypatch.setattr(rs, "SERVO_ANSWERED", frozenset(rs.SERVO_QUESTIONS))


def _install(monkeypatch: pytest.MonkeyPatch, robot: SimRobot, operator: Operator, pnc_lag: int = 3,
             pnc_state: int = 9, servo_answered: bool = True) -> None:
    install_fake(monkeypatch, robot, operator, lambda: PosePnc(robot, pnc_state, pnc_lag), servo_answered)


def never_the_wrong_interface(robot: SimRobot) -> None:
    """After every run on the fake robot: the low-latency channel was never asked for (no argument but the request
    went to joint_servo_control), and no planned joint move (joint_control_request) was sent."""
    assert robot.low_latency == [] and robot.planned == []
    assert robot.status_on_main == 0          # the status is read in a thread of its own, never by the stream
    # the chassis cancel: twice at most in a run (a second try at rest after a definite failure), and never on the
    # thread that streams, but for a second try for which there was no thread either
    assert robot.log.count("cancel") <= 2 and (robot.inline_ok or not any(main for _, main in robot.cancel_calls))


def _run(monkeypatch: pytest.MonkeyPatch, plan: Path, robot: SimRobot, *extra: str, operator: Operator | None = None,
         scoops: str | None = "A", report: bool = True, pnc_lag: int = 3, pnc_state: int = 9,
         camera: str | None = "none", servo_answered: bool = True) -> int:
    operator = operator or Operator()
    _install(monkeypatch, robot, operator, pnc_lag, pnc_state, servo_answered)
    args = ["--plan", str(plan), "--execute", "--control-mode", str(SERVO_MODE), *extra]
    if scoops:
        args += ["--scoops", scoops]
    if camera:
        args += ["--camera", camera]
    if report and "--replay-report" not in extra:
        args += ["--replay-report", str(_report(plan))]
    robot.operator = operator
    code = rs.main(args)
    never_the_wrong_interface(robot)
    return code


def _at_carry(robot: SimRobot) -> None:
    """Put the fake robot on the posture where DRIVE_TO_BIN starts."""
    robot.put(**{R1: 0.6, L1: -0.6, B5: 0.1, R4: -0.2})


def _worst(robot: SimRobot, plan: Path) -> float:
    """Largest true deviation of the fake joints from the line of a one-move plan, over every time step, as a
    share of the plan's bound."""
    seg = rs.load_scoop_plan(plan).segs[0]
    line = rs.Line(seg.qa, seg.qb, seg.rows)
    return max(line.dev(q)[0] for q in robot.trace[::3])


def _after(name: str, n: int = 1):
    """True once n targets on the way to `name` have arrived (name "drive:..." : once that leg was sent)."""
    if name.startswith("drive:"):
        return lambda robot: any(e.startswith(name) for e in robot.log)
    return lambda robot: robot.log.count(f"g2_scoop:{name}") >= n


def _stopped(robot: SimRobot, text: str, braked: bool | None = True, settle: float = 2.0) -> None:
    """The one way out of a run: after the abort nothing goes to the arms but the brake along the path (no hold at
    a reading, no planned move), the message says that the last target stands and how far the reading is from it,
    and the fake joints come to rest on that target."""
    arm = [e for e in robot.log if e.startswith("g2_scoop:")]
    if braked is not None:
        assert ("braked along the planned path" in text) == braked and (arm[-1] == "g2_scoop:brake") == braked
    assert "No further joint target is sent" in text and "rad from that target (idx" in text and "E-STOP" in text
    assert "HOLD" not in "".join(robot.log) and tuple(robot.target[n] for n in rp.COMMANDED) == robot.servo_sent[-1][2]
    n = len(robot.log)
    robot.advance(settle)
    assert len(robot.log) == n
    moving = [k for k in rp.COMMANDED if robot.cap.get(k, CAP) > 0]
    assert max(abs(robot.q[k] - robot.target[k] - robot.bias[k]) for k in moving) < 1e-3


# ---- 1. scoop plans only, the operator states the scoops, no gripper command -----------------------------------
def test_loads_a_scoop_plan(tmp_path: Path) -> None:
    plan = rs.load_scoop_plan(_doc(tmp_path))
    assert plan.tool == "revf2_a" and plan.digs and plan.start_error == (0.03, 2.0)
    assert [(s.name, s.kind) for s in plan.segs] == [
        ("TURN_TO_BIN", "drive"), ("UNFOLD~1", "arm"), ("CARRY", "arm"), ("DRIVE_TO_BIN", "combo"), ("HOVER", "arm"),
        ("PLUNGE", "arm"), ("PUSH", "arm"), ("BACK_OFF", "drive")]


@pytest.mark.parametrize("tool, stated, ok", [("revf2_a", "A", True), ("revf2_b", "B", True), ("revf2_ab", "AB", True),
                                              ("revf2_a", "B", False), ("revf2_a", "AB", False),
                                              ("revf2_ab", "A", False), ("revf2_b", "A", False)])
def test_stated_scoops_must_be_the_plans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str, stated: str,
                                         ok: bool) -> None:
    plan = _doc(tmp_path, tool)
    assert rs.main(["--plan", str(plan), "--scoops", stated]) == (0 if ok else 2)      # dry run too
    robot = SimRobot()
    assert _run(monkeypatch, plan, robot, "--until", "CARRY", scoops=stated) == (0 if ok else 2)
    assert bool(robot.log) == ok and not robot.gripper_calls


@pytest.mark.parametrize("made, stated, ok", [
    (None, "none", True), ("none", "none", True), ("forearm", "forearm", True), ("flange", "flange", True),
    (None, "flange", False), ("none", "flange", False), ("forearm", "flange", False),     # a plate the plan lacks
    ("flange", "none", False), ("flange", "forearm", False),                              # a plan with a plate, none on
    (None, "forearm", False), ("forearm", "none", False)])                                # another camera's clearances
def test_stated_camera_must_be_the_plans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         caplog: pytest.LogCaptureFixture, made: str | None, stated: str,
                                         ok: bool) -> None:
    """The camera plate moves the scoop out by its thickness: a plan runs only on what it was made with."""
    edit = None if made is None else (lambda d: d.update(camera=made, **({"camera_plate_m": 0.01} if made == "flange" else {})))
    plan = _doc(tmp_path, edit=edit)
    assert ("camera" in json.loads(plan.read_text())) == (made is not None)
    assert rs.main(["--plan", str(plan), "--camera", stated]) == (0 if ok else 2)      # dry run too
    robot = SimRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--until", "CARRY", camera=stated) == (0 if ok else 2)
    assert bool(robot.log) == ok
    assert ok or "--camera" in caplog.text


@pytest.mark.parametrize("made", [None, "none", "forearm", "flange"])
def test_execute_needs_the_camera_stated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         caplog: pytest.LogCaptureFixture, made: str | None) -> None:
    plan = _doc(tmp_path, edit=None if made is None else (
        lambda d: d.update(camera=made, **({"camera_plate_m": 0.01} if made == "flange" else {}))))
    robot = SimRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, camera=None) == 2
    assert robot.log == [] and "--camera" in caplog.text
    assert rs.main(["--plan", str(plan)]) == 0                      # a dry run does not need it


def test_a_plan_with_an_unknown_camera_option_is_refused(tmp_path: Path) -> None:
    for bad in ("mast", "", 0, ["flange"]):
        assert rs.main(["--plan", str(_doc(tmp_path, edit=lambda d, b=bad: d.update(camera=b)))]) == 2


@pytest.mark.parametrize("camera, plate, ok", [
    ("flange", 0.01, True), ("flange", "absent", False), ("flange", None, False), ("flange", 0.0, False),
    ("flange", -0.01, False), ("flange", float("nan"), False), ("flange", float("inf"), False), ("flange", "0.01", False),
    ("flange", True, False),
    ("none", "absent", True), ("forearm", "absent", True), ("absent", "absent", True),
    ("none", 0.01, False), ("forearm", 0.01, False), ("absent", 0.01, False), ("none", None, False), ("forearm", 0.0, False)])
def test_camera_and_plate_thickness_must_belong_together(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         caplog: pytest.LogCaptureFixture, camera, plate, ok) -> None:
    """A flange plan says how thick its plate is (a finite length above 0); a plan without the plate carries none."""
    def edit(d: dict) -> None:
        if camera != "absent":
            d["camera"] = camera
        if plate != "absent":
            d["camera_plate_m"] = plate

    plan = _doc(tmp_path, edit=edit)
    stated = "none" if camera == "absent" else camera
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert rs.main(["--plan", str(plan)]) == (0 if ok else 2)                       # the dry run refuses it too
        robot = SimRobot()
        assert _run(monkeypatch, plan, robot, "--until", "CARRY", camera=stated) == (0 if ok else 2)
    assert ok or (robot.log == [] and "camera_plate_m" in caplog.text)


R7, L7, L4 = "idx67_arm_r_joint7", "idx27_arm_l_joint7", "idx24_arm_l_joint4"
WIDE = dict(max_deg=80.0, while_elbow_j4_not_deeper_than_deg=-100.0)


def _wrist_plan(tmp_path: Path, j7_deg: float, j4_deg: float = -90.0, joint: str = R7, camera: str = "flange",
                wide: dict | None = None, name: str = "scoop.json") -> Path:
    """The small cycle with one arm's wrist roll (and elbow) set at the last arm waypoints."""
    def edit(d: dict) -> None:
        d["camera"] = camera
        if camera == "flange":
            d["camera_plate_m"] = 0.01
        if wide is not None:
            d["wrist_j7_wide"] = wide
        elbow = joint.replace("joint7", "joint4").replace("67", "64").replace("27", "24")
        for w in d["waypoints"]:
            if w["name"] in ("PUSH", "BACK_OFF"):
                w["joints"][joint], w["joints"][elbow] = math.radians(j7_deg), math.radians(j4_deg)

    return _doc(tmp_path, edit=edit, name=name)


@pytest.mark.parametrize("kw, ok", [
    (dict(j7_deg=72.0), True), (dict(j7_deg=-72.0, joint=L7), True),
    (dict(j7_deg=72.5), False), (dict(j7_deg=-73.0, joint=L7), False),
    (dict(j7_deg=80.0), False),
    (dict(j7_deg=60.0, j4_deg=-114.0), True), (dict(j7_deg=0.0, j4_deg=-114.5), False),      # the elbow, same way
    (dict(j7_deg=0.0, j4_deg=-120.0, joint=L7), False), (dict(j7_deg=0.0, j4_deg=-140.0, camera="forearm"), True),
    (dict(j7_deg=85.0, camera="forearm"), True), (dict(j7_deg=85.0, camera="none"), True),   # no mount on the flange
    (dict(j7_deg=80.0, wide=WIDE), False), (dict(j7_deg=-80.0, joint=L7, wide=WIDE), False),   # no wider bound, stated or not
    (dict(j7_deg=60.0, wide=WIDE), False), (dict(j7_deg=60.0, wide="yes"), False), (dict(j7_deg=60.0, wide={}), False),
    (dict(j7_deg=60.0, camera="forearm", wide=WIDE), False)])
def test_a_flange_plan_keeps_the_wrist_inside_the_mounts_bound(tmp_path: Path, caplog: pytest.LogCaptureFixture,
                                                               kw, ok) -> None:
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert rs.main(["--plan", str(_wrist_plan(tmp_path, **kw))]) == (0 if ok else 2)
    assert ok or "wrist" in caplog.text


def test_a_flange_plan_beyond_the_wrist_bound_moves_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("ERROR", logger="g2_scoop"):
        for plan in (_wrist_plan(tmp_path, 78.0), _wrist_plan(tmp_path, 78.0, wide=WIDE, name="wide.json")):
            robot = SimRobot()
            assert _run(monkeypatch, plan, robot, "--until", "CARRY", camera="flange") == 2 and robot.log == []
    assert "wrist" in caplog.text
    assert _run(monkeypatch, _wrist_plan(tmp_path, 60.0, name="ok.json"), SimRobot(), "--until", "CARRY", camera="flange") == 0
    with pytest.raises(SystemExit):
        rs.main(["--plan", str(_wrist_plan(tmp_path, 60.0, name="ok.json")), "--wide-wrist"])      # no such option


def test_the_dry_run_names_the_camera_mount(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert rs.main(["--plan", str(_doc(tmp_path, edit=lambda d: d.update(camera="flange", camera_plate_m=0.01)))]) == 0
    assert "flange" in caplog.text and "10 mm further out" in caplog.text


def test_execute_needs_the_scoops_stated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         caplog: pytest.LogCaptureFixture) -> None:
    robot = SimRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot, scoops=None) == 2
    assert robot.log == [] and "--scoops" in caplog.text
    assert rs.main(["--plan", str(_doc(tmp_path))]) == 0           # a dry run does not need it


def test_refuses_other_end_effectors_and_a_wrong_tools_block(tmp_path: Path) -> None:
    for tool in ("omnipicker", "reve_s125", "revf2_c"):
        with pytest.raises(rp.Abort, match="this runner takes plans of plan_scoop.py"):
            rs.load_scoop_plan(_doc(tmp_path, edit=lambda d, t=tool: d.update(expected_end_effector=t)))
    with pytest.raises(rp.Abort, match="tools block"):
        rs.load_scoop_plan(_doc(tmp_path, "revf2_ab", edit=lambda d: d["tools"]["l"].update(option="A")))
    with pytest.raises(rp.Abort, match="all_ok"):
        rs.load_scoop_plan(_doc(tmp_path, edit=lambda d: d.update(all_ok=False)))


def test_the_omnipicker_runner_refuses_a_scoop_cycle_plan(tmp_path: Path) -> None:
    with pytest.raises(rp.Abort, match="run_scoop_gdk.py"):
        rp.load_plan(_doc(tmp_path))
    assert rp.main(["--waypoints", str(_doc(tmp_path))]) == 2


@pytest.mark.parametrize("reported", [dict(left_end_model="omnipicker", right_end_model="omnipicker"),
                                      dict(left_end_model="", right_end_model="o10_t2"), dict(right_end_model="")])
def test_refuses_a_robot_that_reports_a_gripper(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reported: dict) -> None:
    robot = SimRobot(end_models=reported)
    assert _run(monkeypatch, _doc(tmp_path), robot) == 2
    assert robot.log == [] and not robot.gripper_calls


def test_whole_run_sends_no_gripper_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for end_models in (NO_GRIPPER, None):
        robot = SimRobot(end_models=end_models)
        assert _run(monkeypatch, _doc(tmp_path), robot) == 0
        assert not robot.gripper_calls
        assert [e for e in robot.log if e.startswith("drive:")] == ["drive:+0.000,+0.000,-90.0", "drive:+0.500,+0.000,+0.0",
                                                                    "drive:-0.500,+0.000,+0.0"]
        assert robot.q[R1] == pytest.approx(0.7, abs=0.002) and robot.q[R4] == pytest.approx(-0.5, abs=0.002)
        assert "g2_scoop:brake" not in robot.log and "cancel" not in robot.log


def test_keeps_the_gates_of_the_omnipicker_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assumed = _doc(tmp_path, edit=lambda d: d["layout"].update(measured=False), name="assumed.json")
    for plan, robot, extra, op in ((assumed, SimRobot(), (), Operator()),
                                   (_doc(tmp_path), SimRobot(arm_type="crsB"), (), Operator()),
                                   (_doc(tmp_path), SimRobot(arm_type=None), (), Operator()),
                                   (_doc(tmp_path), SimRobot(), (), Operator(estop="yes")),
                                   (_doc(tmp_path), SimRobot(), (), Operator(reloc="yes")),
                                   (_doc(tmp_path), SimRobot(), ("--no-step",), Operator())):
        assert _run(monkeypatch, plan, robot, *extra, operator=op) == 2
        assert robot.log == []
    robot = SimRobot()
    _install(monkeypatch, robot, Operator())
    assert rs.main(["--plan", str(_doc(tmp_path)), "--execute", "--scoops", "A", "--camera", "none", "--replay-report",
                    str(_report(_doc(tmp_path)))]) == 2                       # no --control-mode
    assert robot.log == []
    assert _run(monkeypatch, assumed, SimRobot(), "--accept-assumed-layout", "--until", "UNFOLD") == 0


def test_refuses_when_not_on_the_first_posture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               caplog: pytest.LogCaptureFixture) -> None:
    robot = SimRobot()
    robot.put(**{R2: 0.06})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot) == 2
    assert robot.log == [] and "nothing was sent" in caplog.text and R2 in caplog.text


def test_small_start_offset_is_settled_before_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Inside the plan's bound, but not on the first posture: a slow stream brings the joints onto it. It starts
    at the MEASURED posture (no jump), and the first chassis leg comes after it."""
    robot = SimRobot()
    robot.put(**{R2: 0.04})
    assert _run(monkeypatch, _doc(tmp_path), robot, "--until", "CARRY") == 0
    i = next(k for k, e in enumerate(robot.log) if e.startswith("drive:"))
    assert i > 20 and all(e.startswith("g2_scoop:the first posture (RESET)") for e in robot.log[:i])
    r2 = rp.COMMANDED.index(R2)
    first = [p[r2] for _, d, p in robot.servo_sent if "the first posture" in d]
    assert first[0] == pytest.approx(0.04, abs=1e-6) and first[-1] == 0.0
    assert all(b <= a + 1e-12 for a, b in zip(first, first[1:])) and _sent(robot, "the first posture")[1] <= rs.SETTLE_SPEED * (1 + 1e-6)
    assert max(a - b for a, b in zip(first, first[1:])) <= rs.SETTLE_SPEED * rs.SERVO_PERIOD * 1.01


# ---- 2. every arm move is a stream of in-step targets with a time law ---------------------------------------------
def test_deviation_is_measured_against_the_line_not_against_time() -> None:
    a, b = (0.0, 0.0, 0.0), (1.0, -0.5, 0.0)
    rows = ((10.0, 10.0, 10.0), (0.0, 40.0, 0.0))
    dev, s = rs.deviation((0.3, -0.15, 0.0), a, b, rows)            # late or early, but on the line
    assert dev == pytest.approx(0.0, abs=1e-4) and s == pytest.approx(0.3, abs=1e-4)
    assert rs.deviation((0.0, 0.0, 0.02), a, a, rows) == (pytest.approx(0.4), 1.0)     # the cap of 0.05 for any joint
    dev, s = rs.deviation((0.5, -0.25, 0.01), a, b, rows)
    assert dev == pytest.approx(0.2) and 0.48 < s < 0.52          # joint 3 does not move: its error stays
    # the same 0.01 rad counts twice as much on joint 2, which has a heavy row, as on joint 1
    assert rs.measure(rows, (0.0, 0.01, 0.0)) == pytest.approx(0.4) and rs.measure(rows, (0.01, 0.0, 0.0)) == pytest.approx(0.2)
    assert rs.measure(rows, (0.01, -0.02, 0.0)) == pytest.approx(0.8)


def test_the_speed_of_a_move_comes_from_the_plans_bound(tmp_path: Path) -> None:
    seg = rs.load_scoop_plan(_one_move(tmp_path)).segs[0]
    assert rs.move_speed(seg, 0.15) == (pytest.approx(0.15), pytest.approx(0.15 / rs.STEP_RAMP))
    # farthest joint 1.0 rad; by the cap of 0.05 rad per joint the move is 20 bounds long. Between two joint states
    # STATE_PERIOD apart the joints may travel READ_SHARE of the bound: 0.25 rad/s, whatever --speed asks
    assert rs.move_speed(seg, 0.5) == (pytest.approx(rs.READ_SHARE * rs.JOINT_CAP / rs.STATE_PERIOD), pytest.approx(1.25))
    tight = rs.load_scoop_plan(_one_move(tmp_path, [_row(R1=40.0, L1=40.0)])).segs[0]
    v, a = rs.move_speed(tight, 0.15)
    travel = rs.measure(tight.rows, [y - x for x, y in zip(tight.qa, tight.qb)])
    assert travel > 80 and v == pytest.approx(rs.READ_SHARE / (travel * rs.STATE_PERIOD)) and v < 0.07
    assert a == pytest.approx(v / rs.STEP_RAMP) and rs.move_speed(seg, 0.5)[1] <= rs.STEP_ACCEL
    still = rs.load_scoop_plan(_doc(tmp_path)).segs[0]                        # a chassis leg with the arms still
    assert rs.move_speed(still, 0.15) is None


@pytest.mark.parametrize("speed", [0.5, 0.2, 0.15, 0.05, 0.012])
def test_the_time_law_of_a_move_rests_at_both_ends_and_keeps_speed_and_acceleration(tmp_path: Path, speed: float) -> None:
    """The motion the runner lays on a move of a plan without timing: the plan's own straight line, every joint at
    the same fraction of it, from rest to rest, never above the move's speed nor its acceleration."""
    plan = rs.load_scoop_plan(_one_move(tmp_path))
    every = rs.plan_steps(plan, speed)
    fr = rs.step_run(plan, every, 0, len(every))
    p, seg, (v, a) = fr.path, plan.segs[0], (every[0].speed, every[0].accel)
    assert fr.mode == "step" and fr.stops == (0, 1) and p.n == 1 and p.blend == [0.0, 0.0]
    T, h = p.t_arrive(1), 0.001
    assert T >= 1.0 / v + v / a - 0.02
    pos = [p.posture(p.s_at(k * h)) for k in range(int(T / h) + 3)]
    assert pos[0] == seg.qa and pos[-1] == seg.qb
    line = rs.Line(seg.qa, seg.qb, seg.rows)
    assert max(line.dev(q)[0] for q in pos[::7]) < 1e-4                       # on the line
    i = {n: rp.COMMANDED.index(n) for n in (R1, L1, R2, B5)}                  # in step: every joint at the same fraction
    assert max(max(abs(q[i[R1]] + q[i[L1]]), abs(q[i[R1]] + 2 * q[i[R2]]), abs(q[i[R1]] - 5 * q[i[B5]])) for q in pos) < 1e-12
    r1 = rp.COMMANDED.index(R1)
    x = [q[r1] for q in pos]                                                # the farthest joint: 1.0 rad
    vel = [(b - c) / h for c, b in zip(x, x[1:])]
    acc = [(b - c) / h for c, b in zip(vel, vel[1:])]
    assert min(vel) >= -1e-12 and max(vel) <= v * (1 + 1e-6) and max(vel) > 0.97 * v
    assert max(abs(z) for z in acc) <= a * 1.02 and vel[0] < a * h * 1.01 and vel[-1] == 0.0


def test_step_flow_lays_out_one_run_per_move_and_refuses_what_it_cannot(tmp_path: Path) -> None:
    import flow_path as fp
    names = list(rp.COMMANDED)
    wp = lambda name, r1, x=0.0: dict(name=name, joints={**{n: 0.0 for n in names}, R1: r1, "base_x": x, "base_y": 0.0,   # noqa: E731
                                                         "base_yaw": 0.0})
    lim = dict(joint_v=0.5, body_v=0.5, joint_a=3.0, lin_v=0.5, lin_a=0.5, yaw_v=1.0, yaw_a=1.0)
    p = fp.step_flow([wp("A", 0.0), wp("B", 0.4), wp("C", 0.4, 1.0), wp("D", 0.1, 1.0)], names,
                     [dict(v=0.2, a=1.0, hold=0.5), dict(v=0.5, a=0.5, leg=True), dict(v=0.1, a=0.5)], lim)
    assert p.n == 3 and p.run_ends() == [0, 1, 2, 3] and p.hold(1) == 0.5 and p.hold(2) == 0.0
    assert p.arm_moves == [True, False, True] and p.leg_of(1) is not None and p.leg_of(0) is None
    # rest to rest: 0.4 rad at 0.2 rad/s and 1 rad/s^2 takes 0.4 / 0.2 + 0.2 / 1
    assert p.t_arrive(1) - p.t_leave(0) == pytest.approx(2.2, abs=0.02)
    assert p.t_leave(1) - p.t_arrive(1) == pytest.approx(0.5)
    assert p.motion(p.t_leave(0))[1] == 0.0 and p.posture(p.S[3])[names.index(R1)] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="nothing moves"):
        fp.step_flow([wp("A", 0.0), wp("B", 0.0)], names, [dict(v=0.2, a=1.0)], lim)
    with pytest.raises(ValueError, match="above 0"):
        fp.step_flow([wp("A", 0.0), wp("B", 0.1)], names, [dict(v=0.0, a=1.0)], lim)


def test_a_move_too_tight_to_drive_is_refused(tmp_path: Path) -> None:
    with pytest.raises(rp.Abort, match="more clearance"):
        rs.plan_steps(rs.load_scoop_plan(_one_move(tmp_path, [_row(R1=30000.0)])), 0.15)
    with pytest.raises(rp.Abort, match="no room"):
        rs.load_scoop_plan(_doc(tmp_path, edit=lambda d: d["segments"][2]["sync"].update(rows=None, blocked="a x b at 9 mm")))


def test_plan_without_in_step_bounds_is_refused(tmp_path: Path) -> None:
    with pytest.raises(rp.Abort, match="no sync block"):
        rs.load_scoop_plan(_doc(tmp_path, edit=lambda d: d.pop("sync")))
    with pytest.raises(rp.Abort, match="no in-step bound"):
        rs.load_scoop_plan(_doc(tmp_path, edit=lambda d: d["segments"][2].pop("sync")))
    with pytest.raises(rp.Abort, match="earlier kind"):
        rs.load_scoop_plan(_doc(tmp_path, edit=lambda d: d["segments"][2].update(
            sync=dict(all_joints_rad=0.03, one_joint_rad=0.05))))
    with pytest.raises(rp.Abort, match="another kind"):
        rs.load_scoop_plan(_doc(tmp_path, edit=lambda d: d["sync"].update(version=1)))
    with pytest.raises(rp.Abort, match="another kind"):
        rs.load_scoop_plan(_doc(tmp_path, edit=lambda d: d["sync"].update(joints=rp.COMMANDED[::-1])))


@pytest.mark.parametrize("rows, why", [
    ([[0.0] * NJ], "above the cap"),                                   # no bound at all
    ([[0.5] * NJ], "above the cap"),                                   # every joint 0.1 rad off
    ([[34.0] + [0.0] * (NJ - 1)], "no row that weighs every joint"),   # one heavy joint, the others free together
    ([[34.0] + [0.0] * (NJ - 1), [0.0] + [1.0 / (NJ * rs.ALL_CAP)] * (NJ - 1)], "no row that weighs every joint"),
    ([LOOSE[0][:-1] + [0.0]], "no row that weighs every joint"),       # the last joint left out
    ([[math.inf] + [2.0] * (NJ - 1)], "not a finite number"),
    ([[math.nan] + [2.0] * (NJ - 1)], "not a finite number"),
    ([[-5.0] + [2.0] * (NJ - 1)], "not a finite number of 0 or more"),
    ([["2"] * NJ], "not a finite number"),
    ([[2.0] * (NJ - 1)], "one weight per joint"),
    ([], "1 to"),
    ("loose", "1 to")])
def test_bounds_that_are_not_usable_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rows, why: str) -> None:
    """Also when the planner's hash covers them: the caps are the runner's own."""
    plan = _doc(tmp_path, edit=_set_rows(2, rows))
    with pytest.raises(rp.Abort, match=why):
        rs.load_scoop_plan(plan)
    robot = SimRobot()
    assert rs.main(["--plan", str(plan)]) == 2 and _run(monkeypatch, plan, robot, report=False) == 2
    assert robot.log == []


@pytest.mark.parametrize("tamper", [
    lambda d: d["waypoints"][3]["joints"].update({R1: 0.61}),                       # a waypoint moved by 0.01 rad
    lambda d: d["waypoints"][5]["joints"].update(base_x=0.52),
    lambda d: d["waypoints"][4]["relative_move"].update(dx_m=0.52),
    lambda d: d["waypoints"][6].update(speed_scale=0.5),
    lambda d: d["waypoints"][6].update(dig=False),
    _set_rows(2, [[w / 2 for w in LOOSE[0]] + []]),                                # a looser bound
    _set_rows(2, [_row(R1=3.0)]),                                                  # another bound inside the caps
    lambda d: d["segments"][3]["sync"].update(stop_pose_error=dict(m=0.03, deg=1.5)),
    lambda d: d["sync"].update(start_pose_error=dict(m=0.02, deg=2.0)),
    lambda d: d.setdefault("layout", {}).update(measured=not d.get("layout", {}).get("measured")),                 # the assumed-layout gate
    lambda d: d.setdefault("layout", {}).update(assumed=["nothing"]),
    lambda d: d.setdefault("workcell", {}).update(bin_height_in=31.0),             # what the operator checks the bin by
    lambda d: d.setdefault("workcell", {}).update(text="a lower bin"),
    lambda d: d.setdefault("dig", {}).update(product_below_rim_m=0.3),
    lambda d: d.setdefault("timing", {}).update(vmax=0.1),
    lambda d: d.update(note="edited"),
    lambda d: d["waypoints"].append(dict(d["waypoints"][-1])) or d["segments"].append(dict(d["segments"][-1])),
    lambda d: d["sync"].pop("plan_sha256")])
def test_a_plan_changed_after_planning_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                  caplog: pytest.LogCaptureFixture, tamper) -> None:
    """An edited waypoint with the planner's old bounds was checked by nobody."""
    edit = (lambda d: d["waypoints"][6].update(speed_scale=0.8)) if "speed_scale" in tamper.__code__.co_consts else None
    plan = _doc(tmp_path, edit=edit, tamper=tamper)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert rs.main(["--plan", str(plan)]) == 2                                 # dry run too
    assert "not the ones the planner wrote" in caplog.text
    robot = SimRobot()
    assert _run(monkeypatch, plan, robot, report=False) == 2 and robot.log == []


def test_pose_error_of_a_stop_must_be_inside_the_planners_budget(tmp_path: Path) -> None:
    for bad in (dict(m=0.05, deg=2.0), dict(m=0.03, deg=3.0), dict(m=math.inf, deg=1.0), dict(m=0.0, deg=1.0), None):
        with pytest.raises(rp.Abort, match="pose error"):
            rs.load_scoop_plan(_doc(tmp_path, edit=lambda d, b=bad: d["segments"][3]["sync"].update(stop_pose_error=b)))
    with pytest.raises(rp.Abort, match="pose error"):
        rs.load_scoop_plan(_doc(tmp_path, edit=lambda d: d["sync"].pop("start_pose_error")))


def test_an_arm_move_is_a_100_hz_stream_of_in_step_targets_from_rest_to_rest(tmp_path: Path,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    plan, robot = _one_move(tmp_path), SimRobot()
    assert _run(monkeypatch, plan, robot) == 0
    seg = rs.load_scoop_plan(plan).segs[0]
    sent = robot.servo_sent
    what = [d for _, d, _ in sent]
    k = what.index("g2_scoop:REACH[rest]")           # the move, then the target at rest on the end until the joints are there
    assert set(what[:k]) == {"g2_scoop:REACH"} and set(what[k:]) == {"g2_scoop:REACH[rest]"} and robot.log == what
    gaps = [t1 - t0 for (t0, _, _), (t1, _, _) in zip(sent, sent[1:])]
    assert max(abs(g - rs.SERVO_PERIOD) for g in gaps) < 1e-9 and len(sent) > 600          # one every 10 ms
    line = rs.Line(seg.qa, seg.qb, seg.rows)
    on = [line.dev(p) for _, _, p in sent]
    assert max(d for d, _ in on) < 1e-4 and all(b >= a - 1e-9 for (_, a), (_, b) in zip(on, on[1:]))    # on the line, never back
    i = {n: rp.COMMANDED.index(n) for n in (R1, L1, R2, B5)}                    # in step: every joint at the same fraction
    assert max(max(abs(p[i[R1]] + p[i[L1]]), abs(p[i[R1]] + 2 * p[i[R2]]), abs(p[i[R1]] - 5 * p[i[B5]])) for _, _, p in sent) < 1e-12
    assert sent[0][2] == seg.qa and sent[-1][2] == seg.qb                       # from rest on the start to rest ON the end
    acc, spd = _sent(robot)
    assert spd <= 0.15 * (1 + 1e-6) and spd > 0.145 and acc <= (0.15 / rs.STEP_RAMP) * 1.02
    assert robot.q[R1] == pytest.approx(1.0, abs=0.001) and robot.q[B5] == pytest.approx(0.2, abs=0.001)
    assert _worst(robot, plan) < 0.05                                           # joints in step stay on the line


@pytest.mark.parametrize("speed", ["0.5", "0.2", "0.15", "0.05", "0.012"])
def test_a_healthy_robot_runs_the_cycle_at_any_speed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, speed: str) -> None:
    robot = SimRobot()
    assert _run(monkeypatch, _doc(tmp_path), robot, "--speed", speed, "--no-step", "--i-have-run-this-before") == 0
    assert "g2_scoop:brake" not in robot.log and "cancel" not in robot.log
    acc, spd = _sent(robot)
    v = min(float(speed), rs.READ_SHARE * rs.JOINT_CAP / rs.STATE_PERIOD)       # the loosest bound allows 0.25 rad/s
    assert spd <= v * (1 + 1e-6) and spd > 0.95 * v and acc <= min(rs.STEP_ACCEL, v / rs.STEP_RAMP) * 1.02
    assert robot.q[R1] == pytest.approx(0.7, abs=0.002) and robot.q[B5] == pytest.approx(0.1, abs=0.002)


def test_nothing_is_sent_between_two_moves_and_the_arms_keep_the_last_target(tmp_path: Path,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """At a prompt the stream stops; the arms hold the last target for as long as the operator takes."""
    robot = SimRobot()

    def slow_operator() -> str:
        robot.waited = getattr(robot, "waited", [])
        before = len(robot.servo_sent)
        robot.advance(5.0)
        robot.waited.append((before, len(robot.servo_sent), max(abs(robot.q[n] - robot.target[n]) for n in rp.COMMANDED)))
        return ""
    assert _run(monkeypatch, _doc(tmp_path), robot, "--until", "DRIVE_TO_BIN", operator=Operator(enter=slow_operator)) == 0
    assert len(robot.waited) == 3 and all(a == b and off < 1e-6 for a, b, off in robot.waited)
    assert _sent(robot)[0] <= (0.15 / rs.STEP_RAMP) * 1.02                       # each move starts again from rest


@pytest.mark.parametrize("joint, tau", [(R1, 0.08), (L1, 0.08), (R2, 0.15), (B5, 0.3)])
def test_a_joint_that_follows_slowly_slows_the_whole_move(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, joint: str,
                                                          tau: float) -> None:
    """One joint lags its targets: it is off the line by its lag. The runner lowers the time scale for all joints
    while much of the bound is used, so the move takes longer and stays inside the bound."""
    plan = _one_move(tmp_path, [_row(R1=60.0, L1=60.0, R2=60.0, B5=60.0)])
    healthy, robot = SimRobot(), SimRobot(tau={joint: tau})
    assert _run(monkeypatch, plan, healthy) == 0 and _run(monkeypatch, plan, robot) == 0
    assert robot.t >= healthy.t and _worst(robot, plan) <= rs.ABORT_SHARE
    assert _sent(robot)[0] <= rs.STEP_ACCEL * 1.02 and _sent(robot)[1] <= _sent(healthy)[1] * (1 + 1e-6)


@pytest.mark.parametrize("joint, cap", [(R1, 0.08), (R2, 0.04), (B5, 0.015)])
def test_a_joint_that_cannot_keep_the_speed_holds_all_joints_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                  joint: str, cap: float) -> None:
    """A joint that is slower than the move asks (about half): sent in one piece, the others would be there with
    this one half way, far off the line. On the stream the whole motion slows to it."""
    plan = _one_move(tmp_path)
    seg = rs.load_scoop_plan(plan).segs[0]
    k = rp.COMMANDED.index(joint)
    one_piece = tuple(b * 0.5 if i == k else b for i, b in enumerate(seg.qb))
    assert rs.deviation(one_piece, seg.qa, seg.qb, seg.rows)[0] > 1.0
    robot = SimRobot(cap={joint: cap})
    assert _run(monkeypatch, plan, robot) == 0
    assert _worst(robot, plan) <= rs.ABORT_SHARE and robot.t > 2.0 + 1.3 * (1.0 / 0.15)      # 2 s: start-up
    # "arrived" is the plan's bound, not a point: the slow joint may still be on its way, inside ARRIVE_SHARE of it.
    # Nothing more is sent; the arm keeps the last target, the end posture, and the joint gets there
    assert abs(robot.q[joint] - seg.qb[k]) <= rs.ARRIVE_SHARE * rs.JOINT_CAP + 1e-6
    robot.advance(4.0)
    assert robot.q[joint] == pytest.approx(seg.qb[k], abs=0.001)


@pytest.mark.parametrize("joint", [B5, L1, R2])
def test_a_joint_that_stops_ends_the_run_inside_the_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                          caplog: pytest.LogCaptureFixture, joint: str) -> None:
    plan = _one_move(tmp_path)
    robot = SimRobot(cap={joint: 0.0})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == 2
    assert "left the planned path" in caplog.text and joint in caplog.text and "ABORT in move 1 of 1 (REACH)" in caplog.text
    assert _worst(robot, plan) <= 1.0 and len(robot.sent("REACH")) < 400        # early in the move
    _stopped(robot, caplog.text)
    assert _sent(robot)[0] <= rs.STEP_ACCEL * 1.02                              # the brake keeps the acceleration limit


@pytest.mark.parametrize("joint, offset", [(R1, 0.07), (R1, -0.07), (B5, 0.07), (R4, -0.07), (R2, 0.07)])
def test_a_joint_leaving_the_line_is_stopped_inside_the_plans_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                    caplog: pytest.LogCaptureFixture, joint: str,
                                                                    offset: float) -> None:
    """A joint that heads 0.07 rad beside its targets (R4 is not meant to move at all): past the plan's bound if
    nobody stops the stream. The monitor stops it at ABORT_SHARE of the bound."""
    plan = _one_move(tmp_path)
    robot = SimRobot(offset={joint: offset})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == 2
    # R1 lagging by itself is, for the line, the same as all joints a little earlier in the move and R1 0.7 of
    # the bound off: under the abort limit all the way. The run ends at rest, where the joint is not on the end.
    along = (joint, offset) == (R1, -0.07)
    assert ("do not come to rest on REACH" if along else "left the planned path") in caplog.text and joint in caplog.text
    worst = _worst(robot, plan)
    assert (0.65 if along else rs.ABORT_SHARE - 0.01) < worst <= 1.0            # at the abort limit, inside the plan's bound
    _stopped(robot, caplog.text, braked=not along)
    assert _worst(robot, plan) <= 1.0                                           # and it stays inside


def test_a_joint_counts_by_its_weight_in_the_plans_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         caplog: pytest.LogCaptureFixture) -> None:
    """The plan weighs R4 heavily in this move (it holds a part next to something near): 12 mrad off on R4 stops
    the run, the same on B1 does not. Neither joint is meant to move."""
    plan = _one_move(tmp_path, [_row(R4=80.0)])
    robot = SimRobot(offset={B1: 0.012})
    assert _run(monkeypatch, plan, robot) == 0
    robot = SimRobot(offset={R4: 0.012})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == 2
    assert "left the planned path" in caplog.text and R4 in caplog.text and robot.log[-1] == "g2_scoop:brake"
    assert rs.ABORT_SHARE - 0.01 < _worst(robot, plan) <= 1.0 and abs(robot.q[R4]) < 0.0125


def test_a_robot_that_does_not_move_ends_the_run_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         caplog: pytest.LogCaptureFixture) -> None:
    robot = SimRobot(cap={n: 0.0 for n in rp.COMMANDED})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 2
    assert "no joint moves" in caplog.text or "left the planned path" in caplog.text
    sent = robot.servo_sent
    assert sent[-1][0] - sent[0][0] <= rs.FROZEN + 0.5 and max(abs(v) for v in sent[-1][2]) < 0.06
    assert robot.log[-1] == "g2_scoop:brake"


def test_slow_joint_state_reads_stop_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             caplog: pytest.LogCaptureFixture) -> None:
    robot = SimRobot(read_cost=0.05)        # 50 ms per read: no target can follow the one before in time
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 2
    assert ("targets within 2 s came more than" in caplog.text or "too slowly" in caplog.text or "refuses to start" in caplog.text)
    assert max(abs(v) for v in robot.target.values()) < 0.01                    # nothing of the move was driven
    robot = SimRobot(read_cost=0.005)       # 5 ms per read: a target every 10 ms still
    assert _run(monkeypatch, _one_move(tmp_path), robot) == 0


def test_arm_fault_during_a_chassis_leg_cancels_the_chassis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            caplog: pytest.LogCaptureFixture) -> None:
    robot = SimRobot(cap={R2: 0.0})         # R2 is the joint that moves in DRIVE_TO_BIN, the leg with the arms moving
    _at_carry(robot)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot, "--from", "DRIVE_TO_BIN", pnc_state=2) == 2    # 2: still driving
    assert robot.log[0] == "drive:+0.500,+0.000,+0.0" and robot.log.count("cancel") == 1 and not robot.sent("HOVER")
    assert robot.log.index("cancel") < robot.log.index("g2_scoop:brake")       # the chassis first, then the brake
    assert "The chassis task was cancelled" in caplog.text
    _stopped(robot, caplog.text)


def test_arms_that_do_not_hold_during_a_chassis_leg_cancel_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              caplog: pytest.LogCaptureFixture) -> None:
    """A leg with the arms still: nothing is sent to the arms (they keep what they have), they are watched."""
    robot = SimRobot(drift={R4: 0.05})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot, pnc_state=2) == 2                  # 2: still driving
    assert "must hold during the chassis leg" in caplog.text and "No joint target had been sent in this run" in caplog.text
    assert robot.log == ["drive:+0.000,+0.000,-90.0", "cancel"] and robot.servo_sent == []
    assert rs.ABORT_SHARE * rs.JOINT_CAP < abs(robot.q[R4]) <= rs.JOINT_CAP


def test_hold_posture_is_checked_before_a_chassis_leg_starts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                             caplog: pytest.LogCaptureFixture) -> None:
    """BACK_OFF has a tighter bound than the PUSH before it. PUSH ends within BACK_OFF's bound too, so a healthy
    robot goes on; a robot whose steady error does not fit BACK_OFF is stopped in PUSH: the leg never starts."""
    plan = _doc(tmp_path, edit=_set_rows(7, [_row(R4=150.0)]))          # BACK_OFF: 5.3 mrad on R4 is the abort limit
    for steady, code in ((0.004, 0), (0.0062, 2)):
        robot = SimRobot(steady={R4: steady})
        _at_carry(robot)
        robot.put(**{R2: -0.2, R4: -0.5 - steady})                       # the READING is on the posture
        with caplog.at_level("ERROR", logger="g2_scoop"):
            assert _run(monkeypatch, plan, robot, "--from", "PUSH") == code
        assert ("drive:-0.500,+0.000,+0.0" in robot.log) == (code == 0)
        assert "cancel" not in robot.log
    assert "do not come to rest on PUSH" in caplog.text and "of the moves that meet there" in caplog.text
    # an arm that sags while the runner waits for the operator before the leg: the leg is not sent
    robot = SimRobot()
    _at_carry(robot)
    robot.put(**{R2: -0.2, R4: -0.5, R1: 0.7})

    def sag() -> str:
        robot.bias[R4] += 0.006
        return ""
    caplog.clear()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--from", "BACK_OFF", operator=Operator(enter=sag)) == 2
    assert not [e for e in robot.log if e.startswith("drive:")] and "the leg was not started" in caplog.text
    assert "No motion had been requested" in caplog.text and robot.log == []


def test_sequential_drives_arms_first_then_the_chassis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = SimRobot()
    assert _run(monkeypatch, _doc(tmp_path), robot, "--sequential", "--from", "DRIVE_TO_BIN", "--until", "HOVER") == 2
    robot = SimRobot()
    _at_carry(robot)
    assert _run(monkeypatch, _doc(tmp_path), robot, "--sequential", "--from", "DRIVE_TO_BIN", "--until", "HOVER") == 0
    i = robot.log.index("drive:+0.500,+0.000,+0.0")
    assert all(e.startswith("g2_scoop:DRIVE_TO_BIN~arms") for e in robot.log[:i]) and i > 5
    assert not [e for e in robot.log[i + 1:] if e.startswith("g2_scoop:")]
    assert robot.q[R2] == pytest.approx(-0.2, abs=0.002)


def test_combined_leg_starts_the_chassis_then_moves_the_arms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = SimRobot()
    assert _run(monkeypatch, _doc(tmp_path), robot, "--until", "HOVER") == 0
    i = robot.log.index("drive:+0.500,+0.000,+0.0")
    assert robot.log[i + 1] == "g2_scoop:DRIVE_TO_BIN" and "cancel" not in robot.log
    assert robot.q[R2] == pytest.approx(-0.2, abs=0.002)


# ---- steady servo error (never subtracted: it uses up the bound) ---------------------------------------------------
REAL = [_row(R1=25.0, R2=40.0, R4=30.0, L1=25.0, B1=45.0, B5=35.0)]    # 3 mrad on every joint uses 0.67, 5 on B1 0.23


@pytest.mark.parametrize("steady", [0.003, -0.003, {B1: 0.005}, {R1: -0.005}, {R4: 0.005}, {L1: 0.005},
                                    {n: 0.003 * (-1) ** i for i, n in enumerate(rp.COMMANDED)}])
def test_a_steady_error_of_3_mrad_on_every_joint_or_5_on_one_runs_the_cycle(tmp_path: Path,
                                                                            monkeypatch: pytest.MonkeyPatch,
                                                                            steady) -> None:
    def edit(doc: dict) -> None:
        for sg in doc["segments"]:
            sg["sync"]["rows"] = REAL
    robot = SimRobot(steady=steady)
    assert _run(monkeypatch, _doc(tmp_path, edit=edit), robot, "--no-step", "--i-have-run-this-before") == 0
    assert "g2_scoop:brake" not in robot.log and "cancel" not in robot.log


def test_a_steady_error_past_the_bound_is_refused_not_subtracted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                 caplog: pytest.LogCaptureFixture) -> None:
    def edit(doc: dict) -> None:
        for sg in doc["segments"]:
            sg["sync"]["rows"] = REAL
    robot = SimRobot(steady=0.005)                  # 5 mrad on EVERY joint: 1.1 of the bound
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path, edit=edit), robot) == 2
    assert robot.log == [] and "not on the posture" in caplog.text
    robot = SimRobot(steady=0.004)                  # 0.89 of the bound: inside it, but no move could end with it
    caplog.clear()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path, edit=edit), robot) == 2
    assert "servo error at rest is too large" in caplog.text and not [e for e in robot.log if e.startswith("drive:")]


# ---- joint readings that cannot be trusted -------------------------------------------------------------------------
LOOPS = {        # where the reading goes bad -> (plan, extra arguments, when, state of the fake chassis)
    "move": ("one", (), _after("REACH", 20), 9),
    "settle": ("one", (), _after("the first posture (RESET)", 3), 9),
    "chassis leg": ("doc", (), _after("drive:+0.000"), 2),
    "combo": ("doc", ("--from", "DRIVE_TO_BIN"), _after("DRIVE_TO_BIN", 5), 2),
    "at rest after the arms of a combo": ("doc", ("--from", "DRIVE_TO_BIN"), _after("DRIVE_TO_BIN[rest]", 3), 2),
    "before the first move": ("one", (), lambda robot: True, 9),
}


def _bad_reading_run(tmp_path, monkeypatch, caplog, loop: str, fault: dict) -> SimRobot:
    which, extra, when, pnc_state = LOOPS[loop]
    plan = _one_move(tmp_path) if which == "one" else _doc(tmp_path)
    robot = SimRobot(fault=dict(fault, when=when))
    if loop == "settle":
        robot.put(**{R2: 0.04})
    if "DRIVE_TO_BIN" in extra:
        _at_carry(robot)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, *extra, pnc_state=pnc_state) == 2
    assert robot.faulted and caplog.text.count("ABORT") == 1
    return robot


def _nothing_after_a_bad_reading(robot: SimRobot, loop: str, text: str) -> None:
    """No hold at a reading: the arms get the brake along the path at most; the chassis is cancelled."""
    assert "HOLD" not in "".join(robot.log) and all(math.isfinite(v) for v in robot.target.values())
    if loop == "chassis leg":                # the arms were still: nothing was ever sent to them
        assert robot.log == ["drive:+0.000,+0.000,-90.0", "cancel"] and "No joint target had been sent" in text
        return
    assert "No further joint target is sent" in text and "A new joint reading could not be had; the last good one" in text
    if loop in ("combo", "at rest after the arms of a combo"):
        assert robot.log.count("cancel") == 1 and "The chassis task was cancelled" in text
    n = len(robot.log)
    robot.advance(1.0)
    assert len(robot.log) == n and max(abs(robot.q[k] - robot.target[k]) for k in rp.COMMANDED) < 1e-3


@pytest.mark.parametrize("loop", list(LOOPS))
@pytest.mark.parametrize("joint", [rp.COMMANDED[0], rp.COMMANDED[11], B5, rp.COMMANDED[-1]])
@pytest.mark.parametrize("kind", ["nan", "inf", "missing"])
def test_a_joint_reading_that_is_not_a_finite_number_aborts_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                    caplog: pytest.LogCaptureFixture, loop: str,
                                                                    joint: str, kind: str) -> None:
    robot = _bad_reading_run(tmp_path, monkeypatch, caplog, loop, dict(kind=kind, joint=joint))
    assert joint in caplog.text and (("not a finite number" in caplog.text) or ("lack" in caplog.text))
    if loop == "before the first move":
        assert robot.log == [] and "nothing was sent" in caplog.text
        return
    _nothing_after_a_bad_reading(robot, loop, caplog.text)
    if loop == "move":                       # the brake is short: the stream ends within a second of the bad reading
        assert len(robot.sent("REACH")) <= 21 and robot.log.count("g2_scoop:brake") < 60


@pytest.mark.parametrize("kind", ["raise", "short", "text"])
@pytest.mark.parametrize("loop", ["move", "chassis leg", "combo"])
def test_a_read_that_fails_stops_the_stream_on_the_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                        caplog: pytest.LogCaptureFixture, capsys, kind: str,
                                                        loop: str) -> None:
    robot = _bad_reading_run(tmp_path, monkeypatch, caplog, loop, dict(kind=kind, joint=R1))
    _nothing_after_a_bad_reading(robot, loop, caplog.text)
    assert "Traceback" not in caplog.text + "".join(capsys.readouterr())


# ---- every way out of a run stops the robot and says so -----------------------------------------------------------
def test_abort_message_says_which_move_where_what_was_done_and_what_next(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                        caplog: pytest.LogCaptureFixture) -> None:
    plan = _doc(tmp_path)

    class Late(SimRobot):
        def joint_servo_control(self, req, *args, **kw) -> int:
            self.offset = {R1: -0.07} if self.detail == "g2_scoop:PLUNGE" else self.offset
            return super().joint_servo_control(req, *args, **kw)
    robot = Late()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == 2
    text = caplog.text
    assert "ABORT in move 6 of 8 (PLUNGE)" in text and "on the way to PLUNGE (move 6 of 8)" in text and "% of it" in text
    assert "The arms were braked along the planned path" in text and "No chassis leg" not in text and "chassis" in text
    assert "Next:" in text and "E-STOP" in text and "--from PHASE" in text and R1 in text
    assert text.count("ABORT") == 1
    _stopped(robot, text)


def test_end_of_input_at_a_prompt_stops_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                caplog: pytest.LogCaptureFixture) -> None:
    def eof() -> str:
        raise EOFError
    robot = SimRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot, operator=Operator(estop=eof)) == 2
    assert robot.log == [] and "input ended at a prompt" in caplog.text and "nothing was sent" in caplog.text
    caplog.clear()
    robot = SimRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):                    # at the pose check after the first leg
        assert _run(monkeypatch, _doc(tmp_path), robot, operator=Operator(pose=eof)) == 2
    assert robot.log == ["drive:+0.000,+0.000,-90.0", "cancel"]
    assert "input ended at a prompt" in caplog.text and "after move 1 of 8 (TURN_TO_BIN)" in caplog.text
    caplog.clear()
    answers = iter(["", "", ""])

    def enter() -> str:
        try:
            return next(answers)
        except StopIteration:
            raise EOFError from None
    robot = SimRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):                    # at the Enter prompt of the fourth step
        assert _run(monkeypatch, _doc(tmp_path), robot, operator=Operator(enter=enter)) == 2
    assert robot.log[-1] == "cancel" and "before move 4 of 8 (DRIVE_TO_BIN) was sent" in caplog.text
    _stopped(robot, caplog.text, braked=False)                           # at rest already: the last target stands


def test_ctrl_c_and_unexpected_errors_stop_the_robot_without_a_traceback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                         caplog: pytest.LogCaptureFixture, capsys) -> None:
    class Breaks(SimRobot):
        error: BaseException = KeyboardInterrupt()

        def joint_servo_control(self, req, *args, **kw) -> int:
            if self.n_sent == 300 and not getattr(self, "broke", False):
                self.broke = True
                raise self.error
            return super().joint_servo_control(req, *args, **kw)

    for error, code, why in ((KeyboardInterrupt(), 130, "stopped by the operator"),
                             (ZeroDivisionError("division by zero"), 3, "unexpected error, ZeroDivisionError"),
                             (RuntimeError("DDS gone"), 3, "unexpected error, RuntimeError: DDS gone")):
        robot = Breaks()
        robot.error = error
        caplog.clear()
        with caplog.at_level("ERROR", logger="g2_scoop"):
            assert _run(monkeypatch, _one_move(tmp_path), robot) == code
        assert why in caplog.text and "ABORT in move 1 of 1 (REACH)" in caplog.text and "Next:" in caplog.text
        assert "No chassis leg had been started" in caplog.text
        _stopped(robot, caplog.text)
        assert _sent(robot)[0] <= rs.STEP_ACCEL * 1.02
        assert "Traceback" not in caplog.text + "".join(capsys.readouterr())


def test_a_stream_that_cannot_be_sent_any_more_is_said(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                       caplog: pytest.LogCaptureFixture) -> None:
    class Dead(SimRobot):
        def joint_servo_control(self, req, *args, **kw) -> int:
            if self.n_sent >= 300:
                raise RuntimeError("link down")
            return super().joint_servo_control(req, *args, **kw)
    robot = Dead()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 3
    assert "Braking the arms along the planned path FAILED (RuntimeError: link down)" in caplog.text
    assert "E-STOP" in caplog.text and "g2_scoop:brake" not in robot.log
    robot.advance(1.0)                       # the fake arm, like the real one is said to: at rest on the last target it got
    assert max(abs(robot.q[k] - robot.target[k]) for k in rp.COMMANDED) < 1e-3


def test_a_plan_or_report_that_cannot_be_read_is_one_message(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    bad = tmp_path / "bad.json"
    for text in ("{not json", "[1, 2]", json.dumps(dict(all_ok=True, expected_arm="crs", expected_end_effector="revf2_a",
                                                        tools=dict(r=dict(option="A"), l=dict(option="A")),
                                                        sync=dict(version=2, joints=rp.COMMANDED)))):
        bad.write_text(text)
        with caplog.at_level("ERROR", logger="g2_scoop"):
            assert rs.main(["--plan", str(bad)]) == 2
    assert rs.main(["--plan", str(tmp_path / "none.json")]) == 2
    bad.write_text("{not json")
    assert rs.main(["--plan", str(_doc(tmp_path)), "--replay-report", str(bad)]) == 2


# ---- 3. speed -----------------------------------------------------------------------------------------------------
def test_speed_default_cap_and_refusals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        caplog: pytest.LogCaptureFixture) -> None:
    plan = _one_move(tmp_path)
    for speed in ("0.51", "1.0", "0", "-0.1", "nan", "inf"):
        robot = SimRobot()
        assert rs.main(["--plan", str(plan), "--speed", speed]) == 2             # dry run too
        assert _run(monkeypatch, plan, robot, "--speed", speed) == 2 and robot.log == []
    robot = SimRobot()
    assert _run(monkeypatch, plan, robot, "--speed", "0.5") == 0
    # 0.5 is accepted, but no move runs faster than its bound and the joint state period allow: 0.25 rad/s here
    assert robot.peak_speed == pytest.approx(rs.READ_SHARE * rs.JOINT_CAP / rs.STATE_PERIOD, rel=0.02)
    robot = SimRobot()
    assert _run(monkeypatch, plan, robot) == 0 and robot.peak_speed == pytest.approx(rs.DEFAULT_SPEED, rel=0.02)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert rs.main(["--plan", str(plan), "--speed", "1.0"]) == 2
    assert "cap of 0.5" in caplog.text


def test_plan_speed_scale_only_slows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def scale(value: float):
        return lambda d: d["waypoints"][6].update(speed_scale=value)
    with pytest.raises(rp.Abort, match="faster than the plan's speed"):
        rs.load_scoop_plan(_doc(tmp_path, edit=scale(1.5)))
    plan = _doc(tmp_path, edit=scale(0.5))
    steps = rs.plan_steps(rs.load_scoop_plan(plan), 0.15)
    plunge = next(s for s in steps if s.name == "PLUNGE")
    assert plunge.speed == pytest.approx(0.075) and plunge.accel == pytest.approx(0.075 / rs.STEP_RAMP)
    robot = SimRobot()
    assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 0
    assert _sent(robot, "g2_scoop:PLUNGE")[1] == pytest.approx(0.075, rel=0.03)
    assert _sent(robot, "g2_scoop:PUSH")[1] == pytest.approx(0.15, rel=0.03)


def _hold(value, i: int = 6):
    return lambda d: d["waypoints"][i].update(hold_s=value)


def _gap(robot: SimRobot, a: str, b: str) -> float:
    """s between the last target of move a and the first of move b."""
    return (min(t for t, e, _ in robot.servo_sent if e.startswith(f"g2_scoop:{b}"))
            - max(t for t, e, _ in robot.servo_sent if e.startswith(f"g2_scoop:{a}")))


def test_the_arms_rest_on_a_waypoint_as_long_as_the_plan_asks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              caplog: pytest.LogCaptureFixture) -> None:
    """hold_s of a waypoint (the end of a tip): nothing is sent for that long after the move has arrived."""
    gaps = {}
    for hold in (None, 0.5):
        plan = _doc(tmp_path, edit=_hold(hold) if hold else None, name=f"hold_{hold}.json")
        robot = SimRobot()
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 0
        assert "g2_scoop:brake" not in robot.log
        gaps[hold] = _gap(robot, "PLUNGE", "PUSH")
    assert gaps[0.5] - gaps[None] == pytest.approx(0.5, abs=0.03)
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert rs.main(["--plan", str(plan)]) == 0                                # the dry run says it
    assert "rests 0.5 s on the end posture" in caplog.text
    step = next(s for s in rs.plan_steps(rs.load_scoop_plan(plan), 0.15) if s.name == "PLUNGE")
    assert "then rests 0.5 s" in rs.describe(step)


def test_arms_that_leave_the_posture_during_the_rest_stop_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                  caplog: pytest.LogCaptureFixture) -> None:
    class Slipping(SimRobot):
        def get_joint_states(self) -> dict:
            done = [t for t, e, _ in self.servo_sent if e.startswith("g2_scoop:PLUNGE")]
            if done and self.t - done[-1] > 1.0 and not getattr(self, "slipped", False):
                self.bias[R4] += 1.5 * rs.JOINT_CAP             # one second into the rest a joint gives way
                self.slipped = True
            return super().get_joint_states()

    robot = Slipping()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path, edit=_hold(2.0)), robot, "--no-step", "--i-have-run-this-before") != 0
    assert "left the posture they rest on after PLUNGE" in caplog.text and "in the rest after move" in caplog.text
    assert robot.sent("PUSH") == [] and robot.log[-1] == "cancel" and "g2_scoop:brake" not in robot.log
    assert "No further joint target is sent" in caplog.text


@pytest.mark.parametrize("edit, why", [
    (_hold(-0.1), "not a rest of 0 to"), (_hold(rs.MAX_HOLD + 0.1), "not a rest of 0 to"),
    (_hold(float("nan")), "not a rest of 0 to"), (_hold("0.5"), "not a rest of 0 to"),
    (_hold(0.5, i=1), "no arm move ends at"),               # TURN_TO_BIN: a chassis leg
])
def test_a_rest_the_runner_cannot_keep_is_refused(tmp_path: Path, edit, why: str) -> None:
    with pytest.raises(rp.Abort, match=why):
        rs.load_scoop_plan(_doc(tmp_path, edit=edit))


def test_a_rest_added_after_planning_is_refused(tmp_path: Path) -> None:
    with pytest.raises(rp.Abort, match="plan_sha256"):
        rs.load_scoop_plan(_doc(tmp_path, tamper=_hold(0.5)))


def test_a_flowing_plan_is_refused_whatever_else_it_says(tmp_path: Path) -> None:
    """A plan marked as flowing whose timing.flow the runner cannot read as one flowing motion is refused, with or
    without the older smooth mark (what a readable one needs: test_run_scoop_flow.py)."""
    for k, timing in enumerate((dict(smooth=True, flow=dict(runs=[])), dict(flow=dict(runs=[])))):
        plan = _doc(tmp_path, edit=lambda d, timing=timing: d.update(timing=timing), name=f"flow{k}.json")
        with pytest.raises(rp.Abort, match="one flowing motion"):
            rs.load_scoop_plan(plan)
        assert rs.main(["--plan", str(plan)]) == 2


def test_a_preparation_plan_loads_and_dry_runs(tmp_path: Path) -> None:
    """plan_scoop.py --prep: reset pose to CARRY only, no dig, no bin station, the carry place recorded."""
    def edit(d: dict) -> None:
        keep = [w["name"] for w in d["waypoints"]].index("CARRY") + 1
        d["waypoints"], d["segments"] = d["waypoints"][:keep], d["segments"][:keep - 1]
        d.pop("dig")
        d["layout"]["stations_in_deg"] = dict(start=[84.0, 60.0, 90.0], carry=[84.0, 60.0, 0.0])
        d["task"] = "scoop preparation"

    plan = _doc(tmp_path, edit=edit, name="prep.json")
    loaded = rs.load_scoop_plan(plan)
    assert [s.name for s in loaded.segs] == ["TURN_TO_BIN", "UNFOLD~1", "CARRY"] and not loaded.digs
    assert rs.main(["--plan", str(plan), "--scoops", "A"]) == 0


def test_smooth_timing_and_blended_runs_are_refused(tmp_path: Path) -> None:
    smooth = _doc(tmp_path, edit=lambda d: d.update(timing=dict(smooth=True)))
    with pytest.raises(rp.Abort, match="rounded corners"):
        rs.load_scoop_plan(smooth)
    assert rs.main(["--plan", str(smooth)]) == 2
    with pytest.raises(rp.Abort, match="blended run"):
        rs.load_scoop_plan(_doc(tmp_path, edit=lambda d: d["waypoints"][2].update(combo_group="blend1")))


@pytest.mark.parametrize("over, drop, why", [
    (dict(max_joint_speed_rad_s=1.0), (), "max_joint_speed_rad_s = 1.0"),
    (dict(body_joint_speed_rad_s=0.8), (), "body_joint_speed_rad_s"),
    (dict(max_joint_speed_rad_s=math.nan), (), "max_joint_speed_rad_s"),
    (dict(arm_velocity_feed_forward=True), (), "feed-forward"),
    (dict(smooth_timing=dict(on=True)), (), "rounded corners"),
    ({}, ("arm_velocity_feed_forward",), "does not say whether the arm velocity feed-forward"),
    ({}, ("smooth_timing",), "does not say whether smooth timing"),
    (dict(arm_velocity_feed_forward=None), (), "feed-forward"),
    (dict(plan_sha256="0" * 64), (), "not the replay of this plan"),
    ({}, ("plan_sha256",), "plan_sha256 is missing"),
    (dict(tool="revf2_b"), (), "tool"),
    (dict(robot_self_contacts=["a x b"]), (), "contacts"),
    ({}, ("robot_workcell_contacts",), "does not list"),
    (dict(max_tracking_error_rad=0.054), (), "tracking error"),
    (dict(least_margin=dict(env=dict(distance_m=0.04, required_m=0.05))), (), "clearance")])
def test_replay_report_must_back_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         caplog: pytest.LogCaptureFixture, over: dict, drop: tuple, why: str) -> None:
    plan, robot = _doc(tmp_path), SimRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--replay-report", str(_report(plan, drop, **over))) == 2
    assert robot.log == [] and why in caplog.text
    assert rs.main(["--plan", str(plan), "--replay-report", str(_report(plan, drop, **over))]) == 2      # dry run too


def test_the_replay_of_an_earlier_plan_under_the_same_name_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                     caplog: pytest.LogCaptureFixture) -> None:
    report = _report(_doc(tmp_path))                                    # the replay of the plan as it was
    plan = _doc(tmp_path, edit=lambda d: d["waypoints"][3]["joints"].update({R1: 0.65}))     # planned again, same name
    robot = SimRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--replay-report", str(report)) == 2
    assert robot.log == [] and "not the replay of this plan" in caplog.text
    assert _run(monkeypatch, plan, SimRobot(), "--until", "UNFOLD") == 0          # with its own replay it runs


def test_execute_needs_a_replay_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = SimRobot()
    assert _run(monkeypatch, _doc(tmp_path), robot, report=False) == 2
    assert robot.log == []


# ---- 4. chassis pose ------------------------------------------------------------------------------------------------
def test_without_a_pose_source_every_chassis_leg_asks_the_operator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                   caplog: pytest.LogCaptureFixture) -> None:
    robot = SimRobot()
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot) == 0
    assert robot.operator.asked.count("pose") == 3 and "pose source: NONE" in caplog.text
    robot = SimRobot()
    assert _run(monkeypatch, _doc(tmp_path), robot, operator=Operator(pose="no")) == 2
    assert [e for e in robot.log if e.startswith(("g2_scoop:", "drive:"))] == ["drive:+0.000,+0.000,-90.0"]   # no arm move


def test_pose_source_inside_the_accepted_error_does_not_ask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            caplog: pytest.LogCaptureFixture) -> None:
    robot = SimRobot(pose_error=(0.005, -0.005, math.radians(0.3)))     # per leg; three legs stay inside
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot, "--pose-call", "Slam.get_pose") == 0
    assert "pose" not in robot.operator.asked and "recheck" not in robot.operator.asked
    assert "pose source: Slam.get_pose" in caplog.text and caplog.text.count("inside the accepted 3 cm and 2 deg") == 3


@pytest.mark.parametrize("error", [(0.04, 0.0, 0.0), (0.0, -0.035, 0.0), (0.0, 0.0, math.radians(2.5))])
def test_pose_outside_the_accepted_error_stops_and_asks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                        caplog: pytest.LogCaptureFixture, error: tuple) -> None:
    robot = SimRobot(pose_error=error)
    with caplog.at_level("WARNING", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot, "--pose-call", "Slam.get_pose",
                    operator=Operator(recheck="go on")) == 2
    assert "OUTSIDE the accepted" in caplog.text
    assert [e for e in robot.log if e.startswith(("g2_scoop:", "drive:"))] == ["drive:+0.000,+0.000,-90.0"]   # no arm move

    robot = SimRobot(pose_error=error)

    def put_back() -> str:             # the operator moves the chassis onto its mark, then asks for a new reading
        robot.pose, robot.pose_error = [MAP_START[0], MAP_START[1], MAP_START[2] - math.pi / 2], (0.0, 0.0, 0.0)
        return rs.RECHECK
    assert _run(monkeypatch, _doc(tmp_path), robot, "--pose-call", "Slam.get_pose",
                operator=Operator(recheck=put_back)) == 0
    assert robot.operator.asked.count("recheck") == 1


def test_a_stop_with_a_smaller_accepted_pose_error_is_checked_against_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                        caplog: pytest.LogCaptureFixture) -> None:
    """The plan accepts 1.5 cm and 1 deg at the bin stop (a move there is tight); the runner reads it from the
    plan, tells the operator and holds the measured pose against it."""
    def edit(doc: dict) -> None:
        for i in (3, 4, 5, 6):                                          # DRIVE_TO_BIN and the moves at the bin
            doc["segments"][i]["sync"].update(stop_pose_error=dict(m=0.015, deg=1.0))
    plan = _doc(tmp_path, edit=edit)
    robot = SimRobot(pose_error=(0.012, 0.0, 0.0))                      # 1.2 cm per leg: 1.7 cm off at the bin
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--pose-call", "Slam.get_pose", operator=Operator(recheck="stop")) == 2
    assert "after DRIVE_TO_BIN: within 1.5 cm and 1 deg" in caplog.text
    assert "OUTSIDE the accepted 1.5 cm and 1 deg" in caplog.text and not robot.sent("HOVER")
    robot = SimRobot()
    asked = []
    op = Operator()
    monkey_input = lambda prompt="": (asked.append(prompt), op(prompt))[1]      # noqa: E731
    _install(monkeypatch, robot, op)
    monkeypatch.setattr("builtins.input", monkey_input)
    assert rs.main(["--plan", str(plan), "--execute", "--control-mode", str(SERVO_MODE), "--scoops", "A", "--camera", "none",
                    "--replay-report", str(_report(plan))]) == 0
    assert [("within 1.5 cm and 1 deg" in p) for p in asked if rs.POSE_PHRASE in p] == [False, True, False]
    caplog.clear()
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert rs.main(["--plan", str(plan)]) == 0                      # the dry run prints it per stop
    assert "after DRIVE_TO_BIN: within 1.5 cm and 1 deg" in caplog.text and "start: within 3 cm and 2 deg" in caplog.text
    caplog.clear()
    with caplog.at_level("INFO", logger="g2_scoop"):                    # a run that starts at the bin stop
        assert rs.main(["--plan", str(plan), "--from", "HOVER"]) == 0
    assert "start: within 1.5 cm and 1 deg" in caplog.text and "after BACK_OFF: within 3 cm and 2 deg" in caplog.text


def test_recheck_without_moving_the_chassis_asks_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = SimRobot(pose_error=(0.05, 0.0, 0.0))
    answers = iter([rs.RECHECK, rs.RECHECK, "stop"])
    assert _run(monkeypatch, _doc(tmp_path), robot, "--pose-call", "Slam.get_pose",
                operator=Operator(recheck=lambda: next(answers))) == 2
    assert robot.operator.asked.count("recheck") == 3 and robot.log[0] == "drive:+0.000,+0.000,-90.0"
    assert not [e for e in robot.log if e.startswith("g2_scoop:")]


def test_unknown_or_unreadable_pose_call_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for call in ("Slam.get_odom", "Nope.get_pose", "get_pose"):
        robot = SimRobot()
        assert _run(monkeypatch, _doc(tmp_path), robot, "--pose-call", call) == 2
        assert robot.log == []
    assert rs.pose_from(dict(x=1.0, y=2.0, yaw=0.5)) == (1.0, 2.0, 0.5)
    assert rs.pose_from(dict(code=0, data=[dict(theta=0.1, x=3, y=4)])) == (3.0, 4.0, 0.1)
    assert rs.pose_from(dict(x=1.0, y=2.0)) is None and rs.pose_from(dict(state=9)) is None


# ---- 5. the dig -----------------------------------------------------------------------------------------------------
def test_dig_needs_the_bin_confirmed_and_dig_typed_before_the_first_plunge(tmp_path: Path,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    robot = SimRobot()
    assert _run(monkeypatch, _doc(tmp_path), robot, operator=Operator(bin="ok")) == 2
    assert robot.log == []
    robot = SimRobot()
    assert _run(monkeypatch, _doc(tmp_path), robot, operator=Operator(dig="")) == 2      # Enter is not enough
    assert robot.sent("HOVER") and not robot.sent("PLUNGE") and not robot.sent("PUSH")
    robot = SimRobot()
    assert _run(monkeypatch, _doc(tmp_path), robot) == 0
    asked = robot.operator.asked
    assert asked[:3] == ["bin", "estop", "reloc"] and asked.count("dig") == 1 and robot.sent("PLUNGE")


def test_no_step_still_asks_for_the_dig_and_the_pose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = SimRobot()
    assert _run(monkeypatch, _doc(tmp_path), robot, "--no-step", "--i-have-run-this-before") == 0
    assert robot.operator.asked == ["bin", "estop", "reloc", "pose", "pose", "dig", "pose"]


def test_until_stops_before_the_phase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = SimRobot()
    assert _run(monkeypatch, _doc(tmp_path), robot, "--until", "PLUNGE") == 0
    assert robot.sent("HOVER") and not robot.sent("PLUNGE") and "dig" not in robot.operator.asked
    assert "bin" in robot.operator.asked                      # HOVER is over the bin already
    robot = SimRobot()
    assert _run(monkeypatch, _doc(tmp_path), robot, "--until", "UNFOLD") == 0
    assert robot.log == ["drive:+0.000,+0.000,-90.0"] and "bin" not in robot.operator.asked
    robot = SimRobot()
    assert _run(monkeypatch, _doc(tmp_path), robot, "--until", "DRIVE_TO_BIN") == 0
    assert robot.sent("CARRY") and "drive:+0.500,+0.000,+0.0" not in robot.log
    for bad in ("NOPE", "RESET", "HOVER~1"):
        assert rs.main(["--plan", str(_doc(tmp_path)), "--until", bad]) == 2
    assert rs.main(["--plan", str(_doc(tmp_path)), "--from", "NOPE"]) == 2
    assert rs.main(["--plan", str(_doc(tmp_path)), "--from", "PLUNGE", "--until", "HOVER"]) == 2
    robot = SimRobot()
    assert _run(monkeypatch, _doc(tmp_path), robot, "--from", "PLUNGE", "--until", "HOVER") == 2 and robot.log == []


def test_dry_run_prints_phases_durations_lip_depth_and_warnings(tmp_path: Path,
                                                               caplog: pytest.LogCaptureFixture) -> None:
    tight = [dict(move="UNFOLD~1 -> CARRY", limited_by="a x b at 21 mm")]
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert rs.main(["--plan", str(_doc(tmp_path, edit=lambda d: d["sync"].update(
            moves_too_tight_for_the_steady_error=tight))), "--scoops", "A"]) == 0
    text = caplog.text
    for phase in ("TURN_TO_BIN", "UNFOLD", "CARRY", "DRIVE_TO_BIN", "HOVER", "PLUNGE", "PUSH", "BACK_OFF"):
        assert f"  {phase} " in text
    assert "DRY RUN" in text and "no gripper" in text and "targets" in text and " s, " in text
    assert "lip 80 mm under the surface" in text and "deepest lip 0.18 m below the rim" in text
    assert "bin height 30.0 in" in text and "no cutout" in text and "0.1 m below the rim" in text
    assert "WARNINGS" in text and "confirm each against the real bin" in text
    assert "[in the bin]" in text and "with the arms moving" in text
    assert "plan sha256" in text and "Moves 1 to 8 of 8" in text
    assert "too little room: UNFOLD~1 -> CARRY (a x b at 21 mm)" in text
    # per move with a scoop loaded or in the product: what the joints inside the abort limit can still change
    for name in ("HOVER", "PLUNGE", "PUSH", "BACK_OFF"):
        assert f"  {name:18s} scoop pitch up to  4.0 deg off, lip height up to  40 mm off" in text
    assert "does NOT abort for these" in text and "mrad on every joint" in text
    caplog.clear()
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert rs.main(["--plan", str(_doc(tmp_path)), "--until", "DRIVE_TO_BIN"]) == 0
    assert "HOVER" not in caplog.text and "The plan's bin and dig" not in caplog.text
    assert "too little room: none" in caplog.text


def test_dry_run_can_print_the_bound_of_every_move(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    def edit(doc: dict) -> None:
        doc["segments"][2]["sync"].update(rows=[_row(R1=100.0)], steady_error_share=dict(all_joints=0.4, one_joint=0.5),
                                          least_true_distance=dict(distance_m=0.0123, floor_m=0.01, pair="a x b",
                                                                   chassis="1.5 cm and +1 deg off"))
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert rs.main(["--plan", str(_doc(tmp_path, edit=edit)), "--bounds"]) == 0
    assert "UNFOLD~1 -> CARRY | 3 cm, 2 deg | 7.6 / 10.0 | 0.40 / 0.50 | 12.3 mm (10), a x b, 1.5 cm and +1 deg off" in caplog.text
    assert "RESET -> TURN_TO_BIN | 3 cm, 2 deg | 30.0 / 50.0 |" in caplog.text and "nothing near" in caplog.text


# ---- round 2 of the verification: frozen readings, the start offset of a pose source ---------------------------------
@pytest.mark.parametrize("n", [5, 100, 300])
def test_readings_that_stop_changing_in_a_move_abort_within_the_frozen_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                            caplog: pytest.LogCaptureFixture, n: int) -> None:
    """Finite but frozen joint states under a timestamp that moves on: the arm moves on and nobody sees where."""
    robot = SimRobot(fault=dict(kind="frozen", when=_after("REACH", n)))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 2
    assert caplog.text.count("ABORT") == 1 and "have not changed at all" in caplog.text
    t_froze = [t for t, d, _ in robot.servo_sent if d == "g2_scoop:REACH"][n - 1]
    t_brake = next(t for t, d, _ in robot.servo_sent if d == "g2_scoop:brake")
    assert rs.FROZEN - 0.02 <= t_brake - t_froze <= rs.FROZEN + 0.1             # the brake, s after the freeze
    _stopped(robot, caplog.text)


@pytest.mark.parametrize("where", ["move", "chassis leg", "rest of a move"])
def test_joint_states_whose_timestamp_stands_still_abort_wherever_they_are_watched(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, where: str) -> None:
    """A stale message is told by its timestamp, also while the arms are still (where equal readings are normal)."""
    when = dict(move=_after("UNFOLD~1", 50), **{"chassis leg": _after("drive:+0.000"), "rest of a move": _after("UNFOLD~1[rest]", 2)})[where]
    robot = SimRobot(fault=dict(kind="stale", when=when))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot, "--no-step", "--i-have-run-this-before",
                    pnc_state=2 if where == "chassis leg" else 9) == 2
    assert "have carried the same timestamp" in caplog.text and "stale" in caplog.text and robot.log[-1] == "cancel"
    assert not robot.sent("CARRY")


@pytest.mark.parametrize("speed", ["0.15", "0.05", "0.03", "0.012"])
@pytest.mark.parametrize("steady", [0.0, 0.002])
def test_a_healthy_slow_run_never_counts_as_frozen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, speed: str,
                                                   steady: float) -> None:
    robot = SimRobot(steady=steady)
    assert _run(monkeypatch, _doc(tmp_path), robot, "--speed", speed) == 0


def test_an_arm_that_reads_the_same_during_a_chassis_leg_is_not_taken_for_frozen(tmp_path: Path,
                                                                               monkeypatch: pytest.MonkeyPatch,
                                                                               caplog: pytest.LogCaptureFixture) -> None:
    """A still arm may read the same, so readings that freeze under a moving timestamp during a leg are NOT caught
    there (stated in the docs): the leg is finished, and the next arm move stops by it."""
    robot = SimRobot(fault=dict(kind="frozen", when=_after("drive:+0.000")))
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot) == 2
    assert "cancel" not in robot.log[:-1] and robot.sent("UNFOLD~1") and not robot.sent("CARRY")
    assert "have not changed at all" in caplog.text and "(UNFOLD~1)" in caplog.text


def _bin_stop_tight(doc: dict) -> None:
    for i in (3, 4, 5, 6):                                              # DRIVE_TO_BIN and the moves at the bin
        doc["segments"][i]["sync"].update(stop_pose_error=dict(m=0.015, deg=1.0))


def test_the_start_offset_counts_at_every_later_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     caplog: pytest.LogCaptureFixture) -> None:
    """With --pose-call the operator states where the chassis stands at the start. A start 2.5 cm off its mark is
    accepted there (3 cm), but the bin stop accepts 1.5 cm: perfect legs from that start end outside it."""
    plan = _doc(tmp_path, edit=_bin_stop_tight)
    robot = SimRobot()
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--pose-call", "Slam.get_pose",
                    operator=Operator(offset="2.5 0 0", recheck="stop")) == 2
    assert robot.operator.asked.count("offset") == 1 and "2.5 cm ahead" in caplog.text
    assert "chassis 2.5 cm and 0.0 deg off the plan" in caplog.text and "OUTSIDE the accepted 1.5 cm and 1 deg" in caplog.text
    assert not robot.sent("HOVER")
    for offset in ("0 0 0", "1, -0.5, 0.4"):                             # inside every stop's error: the run goes through
        robot = SimRobot()
        assert _run(monkeypatch, plan, robot, "--pose-call", "Slam.get_pose", operator=Operator(offset=offset)) == 0
    caplog.clear()
    robot = SimRobot()                                                   # a heading offset turns into distance down the leg
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot, "--pose-call", "Slam.get_pose",
                    operator=Operator(offset="0 0 1.5")) in (0, 2)
    assert "1.5 deg off the plan" in caplog.text


@pytest.mark.parametrize("answer, why", [("", "three numbers"), ("on the mark", "three numbers"), ("1 2", "three numbers"),
                                         ("nan 0 0", "finite"), ("3.5 0 0", "outside"), ("2 2.5 0", "outside"),
                                         ("0 0 -2.5", "outside")])
def test_a_start_offset_that_is_missing_or_outside_the_accepted_error_aborts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                            caplog: pytest.LogCaptureFixture,
                                                                            answer: str, why: str) -> None:
    robot = SimRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot, "--pose-call", "Slam.get_pose", operator=Operator(offset=answer)) == 2
    assert why in caplog.text and robot.log == []


def test_without_a_pose_source_no_start_offset_is_asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = SimRobot()
    assert _run(monkeypatch, _doc(tmp_path), robot) == 0 and "offset" not in robot.operator.asked


# ---- where the robot must stand ----------------------------------------------------------------------------------
def _moved_start(dx_in: float = 1.0, dyaw_deg: float = 0.0):
    """The plan as plan_scoop.py writes it with another START_POSE_IN: every chassis pose and the record move."""
    def edit(d: dict) -> None:
        for w in d["waypoints"]:
            w["joints"]["base_x"] += dx_in * 0.0254
            w["joints"]["base_yaw"] += math.radians(dyaw_deg)
        st = d["layout"]["stations_in_deg"]
        st["start"] = [84.0 + dx_in, 60.0, 90.0 + dyaw_deg]
    return edit


def test_the_default_start_place_is_the_planners() -> None:
    text = (Path(rs.__file__).resolve().parents[1] / "plan_scoop.py").read_text()
    assert f'"START_POSE_IN", "{",".join(f"{v:g}" for v in rs.DEFAULT_START_IN)}"' in text


def test_the_dry_run_says_where_the_robot_must_stand(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert rs.main(["--plan", str(_doc(tmp_path))]) == 0
    assert "The plan starts at x 84 in, y 60 in (2.134 m, 1.524 m), heading 90 deg." in caplog.text
    assert "lower-left inside corner of the room" in caplog.text and "chassis centre" in caplog.text
    assert "Accepted there: within 3 cm and 2 deg. The runner cannot measure where the robot stands" in caplog.text
    assert "bin: x 103.685 in, y 60 in (2.634 m, 1.524 m), heading 0 deg" in caplog.text      # the later stations
    assert "NOT the default mark" not in caplog.text
    caplog.clear()
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert rs.main(["--plan", str(_doc(tmp_path, edit=_moved_start()))]) == 0
    assert "The plan starts at x 85 in, y 60 in (2.159 m, 1.524 m), heading 90 deg." in caplog.text
    assert ("NOT the default mark: the default start place is x 84 in, y 60 in (2.134 m, 1.524 m), heading 90 deg; "
            "this plan's is 2.54 cm from it. A robot on the default mark is outside") in caplog.text
    caplog.clear()
    with caplog.at_level("INFO", logger="g2_scoop"):                    # a run that starts later in the plan
        assert rs.main(["--plan", str(_doc(tmp_path, edit=_moved_start())), "--from", "HOVER"]) == 0
    assert "This run starts at HOVER, later in the plan: the chassis must stand at x 104.685 in, y 60 in" in caplog.text
    assert "Accepted there: within 3 cm and 2 deg" in caplog.text and "NOT the default mark" in caplog.text
    caplog.clear()
    with caplog.at_level("INFO", logger="g2_scoop"):                    # a start that is only turned
        assert rs.main(["--plan", str(_doc(tmp_path, edit=_moved_start(0.0, 3.0)))]) == 0
    assert "this plan's is 0.00 cm from it and turned 3 deg" in caplog.text


def test_a_run_from_the_default_mark_is_not_asked_for_the_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                caplog: pytest.LogCaptureFixture) -> None:
    robot, op = SimRobot(), Operator()
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot, operator=op) == 0
    assert "place" not in op.asked and "The plan starts at x 84 in, y 60 in" in caplog.text
    assert "The runner cannot measure where the robot stands" in caplog.text


def test_another_start_place_is_typed_by_the_operator_before_anything_moves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                             caplog: pytest.LogCaptureFixture) -> None:
    plan = _doc(tmp_path, edit=_moved_start())
    robot, op = SimRobot(), Operator()
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, operator=op) == 0
    assert op.asked[0] == "place" and op.asked.count("place") == 1              # first prompt, with every other one kept
    assert {"bin", "estop", "reloc", "dig", "pose"} <= set(op.asked)
    assert "NOT the default mark" in caplog.text and "2.54 cm from it" in caplog.text
    for reply in ("84 60 90", "85 60", "85", "", "yes", "60 85 90", "85 61 90", "85 60 0", "85 60 91", "85 60 90 0",
                  "nan nan nan", "85 nan 90", "nan 60 90", "85 60 nan", "inf inf inf", "85 inf 90", "85 60 inf",
                  "-inf 60 90", "85 60 -inf", "NaN 60 90"):          # the old mark, and anything that is not the place
        robot, op = SimRobot(), Operator(place=reply)
        caplog.clear()
        with caplog.at_level("INFO", logger="g2_scoop"):
            assert _run(monkeypatch, plan, robot, operator=op) == 2
        assert op.asked == ["place"] and not robot.log, reply
        assert "is not the plan's x 85 in, y 60 in, heading 90 deg" in caplog.text
    for reply in ("85, 60, 90", " 85.0  60.00 90.0 ", "85 60 450"):
        robot = SimRobot()
        assert _run(monkeypatch, plan, robot, operator=Operator(place=reply)) == 0


@pytest.mark.parametrize("extra", [("--no-step", "--i-have-run-this-before"), ("--from", "HOVER", "--until", "PUSH"),
                                   ("--accept-assumed-layout",), ("--sequential",)])
def test_no_flag_skips_the_start_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: tuple) -> None:
    """Also for a run with no chassis leg in it (HOVER to PUSH): its marks are this plan's too."""
    plan = _doc(tmp_path, edit=_moved_start())
    robot, op = SimRobot(), Operator(place="84 60 90")
    if "--from" in extra:
        _at_hover(robot)
    assert _run(monkeypatch, plan, robot, *extra, operator=op) == 2
    assert op.asked == ["place"] and not robot.log


def _at_hover(robot: SimRobot) -> None:
    """Put the fake robot on the posture where HOVER starts."""
    _at_carry(robot)
    robot.q[R2] = -0.2
    robot.target = dict(robot.q)


def test_a_window_without_a_chassis_leg_runs_once_the_place_is_typed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot, op = SimRobot(), Operator()
    _at_hover(robot)
    assert _run(monkeypatch, _doc(tmp_path, edit=_moved_start()), robot, "--from", "HOVER", "--until", "PUSH", operator=op) == 0
    assert op.asked[0] == "place" and "reloc" not in op.asked and robot.sent("PLUNGE")


@pytest.mark.parametrize("edit, why", [
    (lambda d: d["layout"].pop("stations_in_deg"), "does not record where the robot must stand"),
    (lambda d: d["layout"]["stations_in_deg"].pop("start"), "does not record where the robot must stand"),
    (lambda d: d["layout"]["stations_in_deg"].update(start=[84.0, 60.0]), "does not record where the robot must stand"),
    (lambda d: d["layout"]["stations_in_deg"].update(start=[84.0, "60", 90.0]), "does not record where the robot must stand"),
    (lambda d: d["layout"]["stations_in_deg"].update(start=[85.0, 60.0, 90.0]), "is not the chassis pose of its first waypoint RESET"),
    (lambda d: d["layout"]["stations_in_deg"].update(start=[84.0, 60.0, 0.0]), "is not the chassis pose of its first waypoint RESET"),
    (lambda d: d["waypoints"][0]["joints"].update(base_x=X0 + 0.0254), "is not the chassis pose of its first waypoint RESET"),
])
def test_a_plan_whose_start_place_is_missing_or_not_its_first_pose_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                             caplog: pytest.LogCaptureFixture, edit, why: str) -> None:
    plan = _doc(tmp_path, edit=edit)
    with pytest.raises(rs.Abort, match=why):
        rs.load_scoop_plan(plan)
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert rs.main(["--plan", str(plan)]) == 2                              # the dry run refuses it too
    robot, op = SimRobot(), Operator()
    assert _run(monkeypatch, plan, robot, operator=op) == 2 and not robot.log and not op.asked


def test_a_heading_a_full_turn_away_is_the_same_place(tmp_path: Path) -> None:
    plan = rs.load_scoop_plan(_doc(tmp_path, edit=lambda d: d["layout"]["stations_in_deg"].update(start=[84.0, 60.0, -270.0])))
    assert rs.off_default(plan.start_in) is None


def test_a_start_that_differs_only_in_heading_is_typed_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _doc(tmp_path, edit=_moved_start(0.0, 3.0))                          # x 84, y 60, heading 93
    for reply, code in (("84 60 93", 0), ("84 60 90", 2), ("84 60", 2), ("84 60 nan", 2)):
        robot, op = SimRobot(), Operator(place=reply)
        assert _run(monkeypatch, plan, robot, operator=op) == code, reply
        assert op.asked[0] == "place" and (code == 0 or (op.asked == ["place"] and not robot.log))


def test_a_chassis_cancel_that_raises_is_said_as_failed_in_a_stop_and_go_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                              caplog: pytest.LogCaptureFixture) -> None:
    """The message must not say that the chassis task was cancelled when cancel_task raised."""
    def cancel_task(self):
        self.robot.log.append("cancel")
        raise RuntimeError("PNC is not answering")
    monkeypatch.setattr(PosePnc, "cancel_task", cancel_task)
    robot = SimRobot(drift={R4: 0.05})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot, pnc_state=2) == 2                  # 2: still driving
    assert robot.log == ["drive:+0.000,+0.000,-90.0", "cancel", "cancel"]      # tried once more, the arms at rest
    assert re.search(r"The chassis cancel FAILED \(RuntimeError: PNC is not answering; a second try with the arms at rest, "
                     r"\d\.\d\d s after the abort began: RuntimeError: PNC is not answering\)", caplog.text)
    assert "hardware E-STOP now" in caplog.text and "chassis task was cancelled" not in caplog.text


# ---- the servo interface: which calls, which limits, what is refused ------------------------------------------------
def test_the_runner_never_asks_for_the_low_latency_channel_and_sends_no_planned_move(tmp_path: Path,
                                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """Every target goes to joint_servo_control with the request as the ONLY argument (the normal mode, which has
    the collision protection); joint_control_request is not called at all, in a whole cycle and in an abort."""
    calls = []

    class Strict(SimRobot):
        def joint_servo_control(self, *args, **kw) -> int:
            calls.append((len(args), dict(kw)))
            return super().joint_servo_control(*args, **kw)

        def joint_control_request(self, req) -> int:
            raise AssertionError("the planned interface was called")
    robot = Strict()
    assert _run(monkeypatch, _doc(tmp_path), robot, "--no-step", "--i-have-run-this-before") == 0
    assert len(calls) > 1000 and set(map(str, calls)) == {"(1, {})"} and robot.low_latency == [] and robot.planned == []
    calls.clear()
    robot = Strict(cap={R1: 0.0})
    assert _run(monkeypatch, _one_move(tmp_path), robot) == 2
    assert calls and set(map(str, calls)) == {"(1, {})"} and "g2_scoop:brake" in robot.log
    source = Path(rs.__file__).read_text()
    assert "enable_low_latency" not in source and "joint_control_request(" not in source
    assert "JointControlReq" not in source and source.count("joint_servo_control(req)") == 1
    g2 = rs.ScoopG2(sys.modules["agibot_gdk"])
    with pytest.raises(rp.Abort, match="sends no planned joint move"):
        g2.move_joints(None)


def test_the_fake_planned_interface_drops_a_stream_of_requests() -> None:
    """Why the stream is not sent through joint_control_request: a request that arrives while one is being planned
    is dropped. The fake models that, so a wrong call would show."""
    robot = SimRobot()
    for k in range(10):
        robot.joint_control_request(types.SimpleNamespace(joint_names=[R1], joint_positions=[0.01 * k]))
        robot.advance(0.02)
    assert robot.log.count("dropped:planned move") == 9 and len(robot.planned) == 10
    with pytest.raises(AssertionError):
        never_the_wrong_interface(robot)


def test_the_request_names_all_commanded_joints_in_order_and_carries_no_velocity(tmp_path: Path,
                                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    class Looks(SimRobot):
        def joint_servo_control(self, req, *args, **kw) -> int:
            seen.append((list(req.joint_names), req.control_period, sorted(k for k in vars(req) if not k.startswith("_"))))
            return super().joint_servo_control(req, *args, **kw)
    assert _run(monkeypatch, _one_move(tmp_path), Looks()) == 0
    assert all(s == (rp.COMMANDED, 0.012, ["control_period", "joint_names", "joint_positions"]) for s in seen)
    assert rp.COMMANDED == rp.BODY + rp.HEAD + rp.ARM_L + rp.ARM_R and set(rs.SERVO_LIMITS) == set(rp.COMMANDED)
    assert rs.SERVO_PERIOD == 0.01 and rs.SERVO_PERIOD < rs.SERVO_CONTROL_PERIOD < rs.SERVO_GAP


def _g2(monkeypatch: pytest.MonkeyPatch, robot: SimRobot) -> rs.ScoopG2:
    _install(monkeypatch, robot, Operator())
    g2 = rs.ScoopG2(sys.modules["agibot_gdk"])
    g2.read()
    return g2


def test_a_target_outside_the_limits_or_a_jump_is_refused_before_the_robot_is_called(monkeypatch: pytest.MonkeyPatch) -> None:
    robot = SimRobot()
    g2 = _g2(monkeypatch, robot)
    zero = [0.0] * NJ

    def target(**joints: float) -> tuple:
        return tuple(joints.get(n, 0.0) for n in rp.COMMANDED)
    g2.servo(target(), "g2_scoop:test")
    for bad, why in ((target(idx61_arm_r_joint1=0.02), "is a jump"), (target(idx01_body_joint1=0.001), "outside the limits"),
                     (target(idx02_body_joint2=-0.001), "outside the limits"), (target(idx66_arm_r_joint6=math.nan), "not finite"),
                     (target(idx21_arm_l_joint1=math.inf), "not finite")):
        with pytest.raises(rp.Abort, match=why):
            g2.servo(bad, "g2_scoop:test")
    assert robot.n_sent == 1 and g2.last_target == tuple(zero) and g2.targets == 1
    g2.servo(target(idx61_arm_r_joint1=rs.SERVO_STEP * 0.99), "g2_scoop:test")       # a step of a motion is taken
    # the first target of a run is held against the MEASURED posture
    robot = SimRobot()
    robot.put(**{R1: 0.5})
    g2 = _g2(monkeypatch, robot)
    with pytest.raises(rp.Abort, match="from the measured posture"):
        g2.servo(target(), "g2_scoop:test")
    assert robot.n_sent == 0
    fresh = rs.ScoopG2(sys.modules["agibot_gdk"])
    with pytest.raises(rp.Abort, match="no joint reading yet"):
        fresh.servo(target(), "g2_scoop:test")


def test_a_request_the_robot_refuses_or_answers_with_a_code_stops_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                         caplog: pytest.LogCaptureFixture) -> None:
    class Code(SimRobot):
        def joint_servo_control(self, req, *args, **kw) -> int:
            super().joint_servo_control(req, *args, **kw)
            return 7 if self.n_sent == 100 else 0
    robot = Code()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 2
    assert "joint_servo_control returned 7" in caplog.text and "braked along the planned path" in caplog.text


@pytest.mark.parametrize("joint, value, ok", [
    (R1, 3.08, False), (R1, -3.08, False), (R2, 2.06, False), (R4, 1.02, False), (R4, -2.5, False), (B1, 0.001, False),
    (B1, 0.0001, False), ("idx02_body_joint2", -0.0002, False), ("idx13_head_joint3", 0.54, False),
    ("idx67_arm_r_joint7", 1.54, False), ("idx26_arm_l_joint6", -1.02, False),
    (R1, 3.07, True), (R4, -2.49, True), (B1, 0.0, True), (B1, -1.08, True), ("idx13_head_joint3", 0.53, True)])
def test_a_plan_with_a_posture_outside_the_servo_limits_is_refused_before_anything_moves(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, joint: str, value: float,
        ok: bool) -> None:
    """A target outside the limits makes the request raise in the middle of a motion: the plan is refused at load,
    in the dry run too, with the joint and the waypoint."""
    plan = _doc(tmp_path, edit=lambda d: d["waypoints"][5]["joints"].update({joint: value}))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert rs.main(["--plan", str(plan)]) == (0 if ok else 2)
        robot = SimRobot()
        assert ok or (_run(monkeypatch, plan, robot) == 2 and robot.log == [] and robot.operator.asked == [])
    assert ok or ("outside the limits of the servo interface" in caplog.text and joint in caplog.text and "HOVER" in caplog.text)


def test_the_limit_table_is_the_interfaces_and_the_reset_posture_fits(tmp_path: Path) -> None:
    lim = rs.SERVO_LIMITS
    assert lim[B1] == (-1.082104, 0.000174) and lim["idx02_body_joint2"] == (-0.000174, 2.652900)
    assert lim[R4] == lim["idx24_arm_l_joint4"] == (-2.495838, 1.012308) and lim[R1] == (-3.071796, 3.071796)
    assert lim["idx66_arm_r_joint6"] == (-1.012308, 1.012308) and lim["idx67_arm_r_joint7"] == (-1.535907, 1.535907)
    assert all(lo < 0 < hi or n in (B1, "idx02_body_joint2") for n, (lo, hi) in lim.items())
    assert 0 < rs.SERVO_LIMIT_MARGIN < 0.000174            # two waist joints stand at 0 in the reset posture


# ---- real execution is refused until the servo interface was tried on the robot --------------------------------------
@pytest.mark.parametrize("extra", [(), ("--no-step", "--i-have-run-this-before"), ("--until", "UNFOLD"), ("--speed", "0.05"),
                                   ("--accept-assumed-layout",), ("--sequential",), ("--torque-share", "0.3")])
def test_real_execution_of_any_plan_is_refused_and_names_the_open_questions(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, extra: tuple) -> None:
    assert rs.SERVO_ANSWERED == frozenset() and len(rs.SERVO_QUESTIONS) >= 4     # the constants as they are committed
    robot = SimRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot, *extra, servo_answered=False) == 2
    assert robot.log == [] and robot.operator.asked == [] and robot.status_reads == [] and robot.efforts == []
    assert "no plan is driven on a robot by this runner yet" in caplog.text and "docs/SCOOP_CYCLE.md" in caplog.text
    assert all(q in caplog.text for q in rs.SERVO_QUESTIONS.values()) and "one wrist joint" in caplog.text


def test_one_open_servo_question_is_enough_to_refuse_and_the_dry_run_names_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                              caplog: pytest.LogCaptureFixture) -> None:
    robot = SimRobot()
    _install(monkeypatch, robot, Operator())
    monkeypatch.setattr(rs, "SERVO_ANSWERED", frozenset(k for k in rs.SERVO_QUESTIONS if k != "effort readings"))
    plan = _doc(tmp_path)
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert rs.main(["--plan", str(plan), "--execute", "--control-mode", str(SERVO_MODE), "--scoops", "A", "--camera",
                        "none", "--replay-report", str(_report(plan))]) == 2
        assert robot.log == [] and "is the effort in get_joint_states live" in caplog.text
        assert "does one wrist joint follow" not in caplog.text
        caplog.clear()
        monkeypatch.setattr(rs, "SERVO_ANSWERED", frozenset())
        assert rs.main(["--plan", str(plan)]) == 0
    assert "Real execution of any plan: REFUSED" in caplog.text and all(k in caplog.text for k in rs.SERVO_QUESTIONS)
    assert "joint_servo_control" in caplog.text and "Torque guard" in caplog.text and "65 %" in caplog.text


def test_the_runner_states_the_mode_the_servo_targets_are_meant_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                    caplog: pytest.LogCaptureFixture) -> None:
    robot, plan = SimRobot(), _doc(tmp_path)
    _install(monkeypatch, robot, Operator())
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert rs.main(["--plan", str(plan), "--execute", "--scoops", "A", "--camera", "none", "--replay-report",
                        str(_report(plan))]) == 2
    assert "joint_servo_control is meant to be used in this mode" in caplog.text and robot.log == []
    robot = SimRobot(status=lambda r: (0, "", 2))
    assert _run(monkeypatch, plan, robot) == 2 and robot.log == []


# ---- the torque guard ------------------------------------------------------------------------------------------------
W6 = "idx66_arm_r_joint6"      # a wrist joint: rated 18 Nm, the limit at 65 % is 11.7 Nm, it rests at 3.6 Nm here
LIMIT6 = rs.TORQUE_SHARE * 18.0


W5 = "idx65_arm_r_joint5"      # rated 18 Nm in the public robot model (to be confirmed on the robot)


def _ramp(joint: str, rate: float, when, top: float = 1e9):
    """Extra effort on a joint that grows by `rate` Nm/s from the moment when(robot) is first true."""
    def torque(robot) -> dict:
        if getattr(robot, "ramp_t0", None) is None and when(robot):
            robot.ramp_t0 = robot.t
        t0 = getattr(robot, "ramp_t0", None)
        return {joint: min(top, rate * (robot.t - t0))} if t0 is not None else {}
    return torque


def _crossed(robot: SimRobot, joint: str, limit: float) -> float:
    """When the effort the robot reported for a joint was first above a limit."""
    return next(t for t, e in robot.efforts if abs(e[joint]) > limit)


def test_the_guards_limits_are_shares_of_the_rated_torque(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    assert rs.TORQUE_RATED == (108.0, 108.0, 35.0, 35.0, 18.0, 18.0, 18.0) and rs.TORQUE_SHARE == 0.65
    g = rs.TorqueGuard()
    assert g.limit[W6] == pytest.approx(11.7) and g.limit[R1] == pytest.approx(70.2) and g.limit[R4] == pytest.approx(22.75)
    assert g.limit["idx27_arm_l_joint7"] == pytest.approx(11.7) and set(g.limit) == set(rp.ARM_L + rp.ARM_R)
    assert g.limit[W5] == g.limit["idx25_arm_l_joint5"] == pytest.approx(11.7)       # joint 5: 65 % of 18, not of 35
    plan = _doc(tmp_path)
    for bad in ("0.81", "1.0", "0", "-0.5", "nan", "inf"):
        with caplog.at_level("ERROR", logger="g2_scoop"):
            assert rs.main(["--plan", str(plan), "--torque-share", bad]) == 2
    assert "not turned off" in caplog.text and "at most 0.8" in caplog.text
    for ok in ("0.8", "0.65", "0.3"):
        assert rs.main(["--plan", str(plan), "--torque-share", ok]) == 0
    assert not [a for a in ("--no-torque-guard", "--torque-off") if a in Path(rs.__file__).read_text()]


def test_a_torque_that_rises_slowly_stops_the_run_along_the_path_and_says_what_is_left(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    robot = SimRobot(torque=_ramp(W6, 4.0, _after("REACH", 150), top=9.0))       # 3.6 Nm at rest + up to 9: 12.6 Nm
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 2
    text = caplog.text
    assert f"TORQUE GUARD: {W6} at 11.7 Nm" in text and "65 % of its rated 18 Nm" in text and "above the limit of 11.7 Nm" in text
    assert "ABORT in move 1 of 1 (REACH)" in text and "braked along the planned path" in text
    # what is left at rest, and what to do about it: the torque did not go away, so the E-STOP is asked for
    assert f"later {W6} is at 12.6 Nm (70 % of rated, limit 11.7 Nm)" in text and "STILL ABOVE THE LIMIT at rest" in text
    assert "press the hardware E-STOP" in text and "no checked way back out" in text
    # caught within three samples of the first reading above the limit (the median of three needs two above)
    t_brake = next(t for t, d, _ in robot.servo_sent if d == "g2_scoop:brake")
    assert 0.0 < t_brake - _crossed(robot, W6, LIMIT6) <= 0.03 + 1e-9
    _stopped(robot, text)                                                         # no way back: the last target stands
    assert _sent(robot)[0] <= rs.STEP_ACCEL * 1.02
    assert "torque, peak share of rated per arm joint over the run" in text and f"{W6} 70 % (12.6 Nm)" in text


def test_a_torque_that_goes_away_at_rest_is_said_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    caplog: pytest.LogCaptureFixture) -> None:
    """The load came with the motion: at rest the joint is under its limit again, and no E-STOP is asked for it."""
    def torque(robot) -> dict:
        moving = robot.servo_sent and robot.servo_sent[-1][1] == "g2_scoop:REACH" and robot.n_sent > 200
        return {W6: 9.0} if moving and robot.t - robot.servo_sent[-1][0] < 0.02 else {}
    robot = SimRobot(torque=torque)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 2
    assert "TORQUE GUARD" in caplog.text and "under the limit again" in caplog.text and "STILL ABOVE" not in caplog.text


@pytest.mark.parametrize("extra, samples, trips", [(8.5, 1, False), (11.0, 1, False), (8.5, 2, True), (13.0, 1, True)])
def test_one_sample_above_the_limit_is_filtered_two_are_not_and_a_very_high_one_trips_at_once(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, extra: float, samples: int,
        trips: bool) -> None:
    """3.6 Nm at rest: +8.5 is 12.1 Nm (67 % of rated), +11 is 14.6 Nm (81 %), +13 is 16.6 Nm (92 %: above the 90 %
    at which one sample is enough)."""
    class Spike(SimRobot):
        left = None

        def true_effort(self) -> dict:
            e = super().true_effort()
            if self.left is None and self.log.count("g2_scoop:REACH") >= 200:
                self.left = samples
            if self.left:
                self.left -= 1
                e[W6] += extra
            return e
    robot = Spike()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == (2 if trips else 0)
    assert ("TORQUE GUARD" in caplog.text) == trips
    assert ("one sample" in caplog.text and "at or above 90 % of rated" in caplog.text) == (extra == 13.0)
    if trips:
        _stopped(robot, caplog.text)


def test_a_scoop_that_jams_in_the_dig_trips_the_guard_before_the_joints_leave_the_path(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """In PUSH the scoop meets something that does not give: R1 stops, and its effort grows with the distance to
    its target. The guard stops the stream at 65 % of rated, long before the bound of the move is used."""
    class Jams(SimRobot):
        def joint_servo_control(self, req, *args, **kw) -> int:
            if self.log.count("g2_scoop:PUSH") >= 40:
                self.cap[R1], self.stiff[R1] = 0.0, 8000.0
            return super().joint_servo_control(req, *args, **kw)
    robot, plan = Jams(), _doc(tmp_path)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 2
    text = caplog.text
    assert f"TORQUE GUARD: {R1}" in text and "ABORT in move 7 of 8 (PUSH)" in text and "left the planned path" not in text
    assert "braked along the planned path" in text and "STILL ABOVE THE LIMIT at rest" in text and "E-STOP" in text
    seg = rs.load_scoop_plan(plan).segs[6]
    line = rs.Line(seg.qa, seg.qb, seg.rows)
    assert max(line.dev(q)[0] for q in robot.trace[-300:]) < 0.3              # far inside the path bound
    assert not [e for e in robot.log if e.startswith("drive:-0.5")] and robot.log[-1] == "cancel"
    # the arm is NOT backed out: after the brake nothing more is sent, the target stays ahead of the jammed joint
    n = len(robot.servo_sent)
    robot.advance(2.0)
    assert len(robot.servo_sent) == n and robot.target[R1] - robot.q[R1] > 0.005


def test_a_tighter_limit_trips_earlier_and_a_looser_one_than_80_percent_cannot_be_asked(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    plan = _one_move(tmp_path)
    at = {}
    for share in ("0.5", "0.65", "0.8"):
        robot = SimRobot(torque=_ramp(W6, 4.0, _after("REACH", 150)))
        assert _run(monkeypatch, plan, robot, "--torque-share", share) == 2
        at[share] = next(t for t, d, _ in robot.servo_sent if d == "g2_scoop:brake")
    assert at["0.5"] < at["0.65"] < at["0.8"]
    assert at["0.65"] - at["0.5"] == pytest.approx(0.15 * 18.0 / 4.0, abs=0.03)
    robot = SimRobot()
    assert _run(monkeypatch, plan, robot, "--torque-share", "0.85") == 2 and robot.log == [] and robot.efforts == []


def test_a_torque_trip_during_a_chassis_leg_cancels_the_chassis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                caplog: pytest.LogCaptureFixture) -> None:
    """The arms are still in this leg and nothing is sent to them; their effort is read all the same."""
    robot = SimRobot(torque=_ramp(W6, 10.0, _after("drive:-0.500")))
    _at_carry(robot)
    robot.put(**{R2: -0.2, R4: -0.5, R1: 0.7})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot, "--from", "BACK_OFF", pnc_state=2) == 2
    assert f"TORQUE GUARD: {W6}" in caplog.text and "ABORT in move 8 of 8 (BACK_OFF)" in caplog.text
    assert robot.log == ["drive:-0.500,+0.000,+0.0", "cancel"] and "The chassis task was cancelled" in caplog.text
    assert "STILL ABOVE THE LIMIT at rest" in caplog.text


def test_a_torque_trip_in_a_combined_leg_cancels_the_chassis_and_brakes_the_arms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                                caplog: pytest.LogCaptureFixture) -> None:
    robot = SimRobot(torque=_ramp(W6, 10.0, _after("DRIVE_TO_BIN", 60)))
    _at_carry(robot)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot, "--from", "DRIVE_TO_BIN", pnc_state=2) == 2
    assert "TORQUE GUARD" in caplog.text and robot.log.index("cancel") < robot.log.index("g2_scoop:brake")
    assert robot.log.count("cancel") == 1 and not robot.sent("HOVER")


def test_effort_above_the_limit_before_anything_moves_refuses_the_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                       caplog: pytest.LogCaptureFixture) -> None:
    robot = SimRobot(torque=lambda r: {W6: 9.0})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot) == 2
    assert "the torque guard refuses to start" in caplog.text and W6 in caplog.text and "12.6 Nm" in caplog.text
    assert "nothing was sent" in caplog.text and robot.log == [] and robot.operator.asked == []


def test_effort_that_rose_while_the_runner_waited_refuses_the_next_move(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                       caplog: pytest.LogCaptureFixture) -> None:
    """Already above the limit at the start of a move: the move is not started (the runner does not know which
    way takes the load off). Nothing of it is sent."""
    robot = SimRobot()
    presses = []

    def enter() -> str:
        presses.append(1)
        if len(presses) == 3:                  # before the third move (CARRY) something leans on the arm
            robot.torque = lambda r: {W6: 9.0}
        return ""
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot, operator=Operator(enter=enter)) == 2
    assert "TORQUE GUARD" in caplog.text and "already there BEFORE the run to CARRY was sent" in caplog.text
    assert "ABORT in move 3 of 8 (CARRY)" in caplog.text and robot.sent("UNFOLD~1") and not robot.sent("CARRY")
    assert "g2_scoop:brake" not in robot.log and "STILL ABOVE THE LIMIT at rest" in caplog.text


@pytest.mark.parametrize("kind", ["missing", "none", "nan"])
@pytest.mark.parametrize("joint", [None, W6, "idx21_arm_l_joint1"])
def test_effort_that_is_missing_or_not_a_number_refuses_the_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                  caplog: pytest.LogCaptureFixture, kind: str,
                                                                  joint: str | None) -> None:
    robot = SimRobot(effort=dict(kind=kind, joint=joint, when=lambda r: True))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot) == 2
    assert "no usable effort" in caplog.text and "the torque guard cannot see the load" in caplog.text
    assert robot.log == [] and robot.operator.asked == [] and "nothing was sent" in caplog.text


@pytest.mark.parametrize("kind", ["missing", "nan", "frozen"])
def test_effort_that_goes_missing_or_freezes_in_motion_aborts_and_brakes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                        caplog: pytest.LogCaptureFixture, kind: str) -> None:
    robot = SimRobot(effort=dict(kind=kind, when=_after("REACH", 100)))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 2
    assert ("the effort is frozen" in caplog.text) if kind == "frozen" else ("no usable effort" in caplog.text)
    t_bad = [t for t, d, _ in robot.servo_sent if d == "g2_scoop:REACH"][99]
    t_brake = next(t for t, d, _ in robot.servo_sent if d == "g2_scoop:brake")
    assert t_brake - t_bad <= (rs.FROZEN + 0.05 if kind == "frozen" else 0.03)
    _stopped(robot, caplog.text)


def test_effort_that_cannot_be_told_to_be_live_refuses_the_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                caplog: pytest.LogCaptureFixture) -> None:
    """No timestamp and effort that never changes: nothing says the readings are new."""
    robot = SimRobot(stamps=False, effort=dict(kind="frozen", when=lambda r: True))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot) == 2
    assert "cannot tell that the effort is live" in caplog.text and robot.log == [] and robot.operator.asked == []
    assert _run(monkeypatch, _doc(tmp_path), SimRobot(stamps=False), "--until", "CARRY") == 0     # live effort, no stamp: fine


def test_the_peak_share_per_joint_is_printed_after_a_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         caplog: pytest.LogCaptureFixture) -> None:
    robot = SimRobot(torque=lambda r: {W6: 5.0} if 300 < r.n_sent < 320 else {})
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 0
    assert "torque guard armed: stop at 65 % of rated per arm joint" in caplog.text
    assert "torque, peak share of rated per arm joint over the run: " + f"{W6} 48 % (8.6 Nm)" in caplog.text
    assert "torque so far, peak share of rated" in caplog.text and "without a limit (Nm): idx01_body_joint1 5.0" in caplog.text
    assert all(n in caplog.text for n in rp.ARM_L + rp.ARM_R)


# ---- the motion control status ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("status, said", [((4711, "servo overheated", SERVO_MODE), "error 4711: servo overheated"),
                                          ((0, "", 2), "mode changed to 2 (the run began in 5)")])
@pytest.mark.parametrize("where", ["move", "chassis leg", "rest"])
def test_a_motion_control_error_or_a_change_of_mode_aborts_with_what_it_says(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, status: tuple, said: str,
        where: str) -> None:
    when = dict(move=_after("UNFOLD~1", 80), rest=lambda r: any(d == "g2_scoop:PLUNGE[rest]" and r.t - t > 0.5 for t, d, _ in r.servo_sent), **{"chassis leg": _after("drive:+0.000")})[where]
    robot = SimRobot(status=lambda r: status if when(r) else (0, "", SERVO_MODE))
    plan = _doc(tmp_path, edit=_hold(2.0))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before",
                    pnc_state=2 if where == "chassis leg" else 9) == 2
    assert said in caplog.text and caplog.text.count("ABORT") == 1 and robot.log[-1] == "cancel"
    assert ("braked along the planned path" in caplog.text) == (where == "move")
    if where == "move":                          # seen within one status period, plus the brake
        t_bad = [t for t, d, _ in robot.servo_sent if d == "g2_scoop:UNFOLD~1"][79]
        assert next(t for t, d, _ in robot.servo_sent if d == "g2_scoop:brake") - t_bad <= rs.STATUS_PERIOD + 0.03



def _gaps(robot: SimRobot) -> list[float]:
    """The times between two targets of one move (not across a rest, a prompt or a chassis leg)."""
    sent = robot.servo_sent
    return [b[0] - a[0] for a, b in zip(sent, sent[1:]) if a[1] == b[1] and "[rest]" not in a[1]]


def same_stream(robot: SimRobot, plain: SimRobot) -> None:
    """The same targets, for the same moves, the same time apart (the first result of a slow status call comes
    later, so the run as a whole starts that much later: times are compared from the first target on)."""
    assert robot.log == plain.log and len(robot.servo_sent) == len(plain.servo_sent)
    assert [d for _, d, _ in robot.servo_sent] == [d for _, d, _ in plain.servo_sent]
    assert max(abs(x - y) for a, b in zip(robot.servo_sent, plain.servo_sent) for x, y in zip(a[2], b[2])) < 1e-9
    t0, u0 = robot.servo_sent[0][0], plain.servo_sent[0][0]
    assert max(abs((a[0] - t0) - (b[0] - u0)) for a, b in zip(robot.servo_sent, plain.servo_sent)) < 1e-9


@pytest.mark.parametrize("cost", [0.0, 0.004, 0.010, 0.020, 0.050])
def test_a_status_call_of_any_length_never_delays_a_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cost: float) -> None:
    """The call takes 0 to 50 ms of the robot's time, in the status thread: the targets leave exactly as with a
    call that takes no time, and the status is read every 150 ms (or as often as the call allows)."""
    plain, robot = SimRobot(), SimRobot()
    robot.status_cost = cost
    assert _run(monkeypatch, _doc(tmp_path), plain, "--until", "HOVER") == 0
    assert _run(monkeypatch, _doc(tmp_path), robot, "--until", "HOVER") == 0
    same_stream(robot, plain)
    assert max(_gaps(robot)) <= rs.SERVO_PERIOD + 1e-9 and len(robot.servo_sent) > 500
    reads = [t for t in robot.status_reads if t > robot.servo_sent[0][0]]        # those of the thread, in the run
    gaps = [b - a for a, b in zip(reads, reads[1:])]
    assert len(reads) > 30 and 0.15 - 1e-9 <= min(gaps) and max(gaps) <= 0.15 + 0.011
    assert rs.STATUS_PERIOD == 0.15 and rs.STATUS_STALE == 0.6


def _slow_after(n: int, cost: float):
    return lambda robot: cost if robot.n_sent >= n else 0.0


@pytest.mark.parametrize("cost, said", [(0.7, "no new motion control status for 0.6"), (math.inf, "no new motion control status for 0.6")])
def test_a_status_call_of_700_ms_or_one_that_hangs_aborts_and_holds_up_no_target(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, cost: float, said: str) -> None:
    """From the 200th target on the status call takes 700 ms, or never returns. The stream goes on at its pace;
    the run is aborted when the last result is older than STATUS_STALE, and braked along the path."""
    robot = SimRobot()
    robot.status_cost = _slow_after(200, cost)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 2
    assert said in caplog.text and "the call hangs or takes that long" in caplog.text
    assert max(_gaps(robot)) <= rs.SERVO_PERIOD + 1e-9
    t_slow = robot.servo_sent[199][0]
    t_brake = next(t for t, d, _ in robot.servo_sent if d == "g2_scoop:brake")
    # the last good result is up to one status period older than the first slow call
    assert rs.STATUS_STALE - rs.STATUS_PERIOD - 0.02 <= t_brake - t_slow <= rs.STATUS_STALE + 0.05
    _stopped(robot, caplog.text)
    assert _sent(robot)[0] <= rs.STEP_ACCEL * 1.02


def test_a_status_call_that_raises_aborts_and_holds_up_no_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                 caplog: pytest.LogCaptureFixture) -> None:
    def status(robot):
        if robot.n_sent >= 200:
            raise RuntimeError("bus gone")
        return (0, "", SERVO_MODE)
    robot = SimRobot(status=status)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 2
    assert "the motion control status could not be read (RuntimeError: bus gone)" in caplog.text
    assert max(_gaps(robot)) <= rs.SERVO_PERIOD + 1e-9
    t_brake = next(t for t, d, _ in robot.servo_sent if d == "g2_scoop:brake")
    assert t_brake - robot.servo_sent[199][0] <= rs.STATUS_PERIOD + 0.03
    _stopped(robot, caplog.text)


@pytest.mark.parametrize("cost", [math.inf, 0.7])
def test_a_status_call_that_gives_nothing_at_the_start_refuses_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                       caplog: pytest.LogCaptureFixture, cost: float) -> None:
    robot = SimRobot()
    robot.status_cost = cost
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 2
    assert "the motion control status gave no result in 0.6 s" in caplog.text and "nothing was sent" in caplog.text
    assert robot.servo_sent == [] and robot.log == [] and robot.operator.asked == []


def _ctrl_c() -> str:
    raise KeyboardInterrupt


def test_the_status_thread_sends_nothing_and_ends_in_every_way_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """It starts before the first target, calls nothing but the status getter, and is over after a good run, an
    abort, a Ctrl-C and a refusal; it is a daemon thread, so a call that hangs cannot keep the process alive."""
    seen, real = [], rs.StatusWatch.__init__

    def init(self, call):
        real(self, call)
        seen.append(self)
    monkeypatch.setattr(rs.StatusWatch, "__init__", init)
    ways = [(SimRobot(), {}, 0), (SimRobot(fault=dict(kind="nan", joint=R1, when=_after("REACH", 100))), {}, 2),
            (SimRobot(), dict(operator=Operator(enter=_ctrl_c)), 130), (SimRobot(), dict(scoops="B"), 2)]
    hang = SimRobot()
    hang.status_cost = _slow_after(200, math.inf)
    for robot, kw, code in ways + [(hang, {}, 2)]:
        before = len(seen)
        assert _run(monkeypatch, _one_move(tmp_path), robot, **kw) == code
        for w in seen[before:]:
            assert w.thread.daemon and w._stop.is_set()
            w.thread.join(1.0)
            assert not w.thread.is_alive()
            assert robot.status_reads and (not robot.servo_sent or robot.status_reads[0] < robot.servo_sent[0][0])
    assert len(seen) >= 4
    src = Path(rs.__file__).read_text()
    body = src[src.index("class StatusWatch:"):src.index("class ChassisCancel:")]
    assert "servo" not in body.split('"""')[2] and "cancel" not in body and "relative_move" not in body
    # the cancel thread: the one call it was given, nothing else of the robot
    body = src[src.index("class ChassisCancel:"):src.index("# ---- the robot ----")].split('"""')[2]
    assert body.count("self.call()") == 1 and not [w for w in ("servo", "relative_move", "robot", "pnc", "gdk") if w in body]


def test_the_status_watch_itself_in_real_time() -> None:
    """Without the fake clock: a call of 30 ms, one that raises, one that hangs. stop() returns at once."""
    import time as real
    calls = {"n": 0}
    gate = threading.Event()

    def call():
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("no answer")
        if calls["n"] >= 4:
            gate.wait(5.0)
        else:
            gate.wait(0.03)
        return types.SimpleNamespace(error_code=0, error_msg="", mode=5)
    w = rs.StatusWatch(call)
    period = rs.STATUS_PERIOD
    try:
        rs.STATUS_PERIOD = 0.05
        w.start()
        deadline, seen = real.monotonic() + 3.0, []
        while real.monotonic() < deadline and calls["n"] < 4:
            if w.last is not None and (not seen or seen[-1] is not w.last):
                seen.append(w.last)
            gate.wait(0.002)
        assert calls["n"] == 4 and [bool(r[4]) for r in seen] == [False, True, False]
        assert seen[1][4] == "OSError: no answer" and seen[0][1] == 5 and 0.02 < w.cost < 1.0
        t0 = real.monotonic()
        w.stop()                                    # the fourth call hangs: stop does not wait for it
        assert real.monotonic() - t0 < 0.5 and w.thread.daemon
    finally:
        rs.STATUS_PERIOD = period
        gate.set()
    w.thread.join(1.0)
    assert not w.thread.is_alive() and w.reads == 3          # the result of the call that hung is not stored


# ---- pacing: jitter, a late target, a lost one -------------------------------------------------------------------------
def _jitter(seed: int, top: float):
    import random
    rng = random.Random(seed)
    return lambda robot: rng.choice((0.0, 0.0, 0.002, 0.004, top)) if robot.servo_sent else 0.0


def _now_and_then(seed: int, top: float, share: float = 0.1):
    """Reads of 0 to 5 ms, and one of `top` s before every eighth target: a slot lost now and then."""
    rng = random.Random(seed)
    return lambda robot: 0.0 if not robot.servo_sent else top if robot.n_sent % 8 == 0 else rng.choice((0.0, 0.002, 0.005))



@pytest.mark.parametrize("speed", ["0.05", "0.2", "0.5"])
@pytest.mark.parametrize("top", [0.005, 0.012, 0.014])
def test_with_jitter_the_targets_keep_speed_and_acceleration_by_the_time_they_were_sent(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, speed: str, top: float) -> None:
    """Reads that take 0 to 5 ms, and every eighth one 12 or 14 ms: targets leave 10 to 24 ms apart, each for
    the moment it is sent. A slot that is over is skipped, never made up for: no two targets in a burst. A slot
    lost now and then is accepted."""
    plan = _doc(tmp_path)
    robot = SimRobot(read_cost=_now_and_then(7, top))
    assert _run(monkeypatch, plan, robot, "--speed", speed, "--no-step", "--i-have-run-this-before") == 0
    sent = [t for t, _, _ in robot.servo_sent]
    gaps = [b - a for a, b in zip(sent, sent[1:])]
    assert min(gaps) >= rs.SERVO_MIN_GAP - 1e-9 and (top <= 0.006 or max(g for g in gaps if g < 0.05) > 0.011)
    v = min(float(speed), rs.READ_SHARE * rs.JOINT_CAP / rs.STATE_PERIOD)
    acc, spd = _sent(robot)
    assert spd <= v * (1 + 1e-6) and acc <= min(rs.STEP_ACCEL, v / rs.STEP_RAMP) * 1.05
    assert robot.q[R1] == pytest.approx(0.7, abs=0.002)


@pytest.mark.parametrize("late", [0.008, 0.014, 0.03, 0.1, 0.4])
def test_a_late_target_stretches_the_motion_and_never_sends_the_arms_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                         caplog: pytest.LogCaptureFixture, late: float) -> None:
    """Up to SERVO_GAP after the one before, the next target goes on with the time law in true time. Later, the arm
    has come to rest on the last target: the motion starts again from rest there."""
    plan, robot = _one_move(tmp_path), SimRobot(late={150: late, 250: late})
    with caplog.at_level("WARNING", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == 0
    assert ("starts again from rest on the last target" in caplog.text) == (late + 0.01 > rs.SERVO_GAP)
    assert caplog.text.count("starts again from rest") in (0, 2)       # two late targets within 2 s: accepted
    r1 = rp.COMMANDED.index(R1)
    x = [p[r1] for _, _, p in robot.servo_sent]
    assert all(b >= a - 1e-12 for a, b in zip(x, x[1:]))                         # never back
    acc, spd = _sent(robot)
    assert spd <= 0.15 * (1 + 1e-6) and acc <= rs.STEP_ACCEL * 1.02 and _worst(robot, plan) < 0.2
    # no step of a target larger than the speed over the true time since the one before
    steps = [(b - a, t1 - t0) for (t0, _, _), (t1, _, _), a, b in zip(robot.servo_sent, robot.servo_sent[1:], x, x[1:])]
    assert all(dx <= 0.15 * dt * (1 + 1e-6) + 1e-12 for dx, dt in steps)


def test_a_lost_target_leaves_the_arms_on_the_one_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, robot = _one_move(tmp_path), SimRobot(lose=(60, 200, 201, 500))
    assert _run(monkeypatch, plan, robot) == 0
    assert sum(e.startswith("lost:") for e in robot.log) == 4 and _worst(robot, plan) < 0.2
    assert robot.q[R1] == pytest.approx(1.0, abs=0.001)



def _every(n: int, cost: float, start: int = 100):
    """A read that takes `cost` s before every nth target (from the `start`th on)."""
    return lambda robot: cost if robot.n_sent >= start and robot.n_sent % n == 0 else 0.0


@pytest.mark.parametrize("late, code", [
    ({300: 0.03, 301: 0.03, 302: 0.03}, 2),              # three in a row
    ({300: 0.03, 350: 0.03, 400: 0.03}, 2),              # three within about 1.1 s
    ({300: 0.03, 301: 0.03}, 0),                         # two: accepted
    ({200: 0.03, 320: 0.03, 440: 0.03, 560: 0.03}, 0),   # any three of these span more than 2 s
])
def test_three_late_targets_within_two_seconds_abort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     caplog: pytest.LogCaptureFixture, late: dict, code: int) -> None:
    """A late target (more than 25 ms after the one before) is a dead stop of the arm and a start from rest. One
    or two may be chance; the third within SERVO_LATE_SPAN aborts. The target is at rest then: nothing to brake."""
    assert (rs.SERVO_LATE_MANY, rs.SERVO_LATE_SPAN) == (3, 2.0)
    plan, robot = _one_move(tmp_path), SimRobot(late=late)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == code
    assert ("3 targets within 2 s came more than 25 ms after the one before" in caplog.text) == (code == 2)
    if code:
        assert "braked along" not in caplog.text and "No further joint target is sent" in caplog.text
        assert "by themselves" in caplog.text      # every one of these ended the stream at speed: the message says it
        _stopped(robot, caplog.text, braked=False)


@pytest.mark.parametrize("n, code", [(6, 0), (5, 2)])
def test_a_stream_that_cannot_keep_its_pace_is_aborted_just_over_the_limit(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, n: int, code: int) -> None:
    """A read of 12 ms before every nth target loses that slot (a gap of 20 ms). Every sixth: 17 of 100 gaps, just
    under the limit of 20, the run goes on. Every fifth: 20 of 100, the run is aborted and braked on the path."""
    assert (rs.SERVO_SLOW_GAP, rs.SERVO_SLOW_MANY, rs.SERVO_SLOW_WINDOW) == (0.015, 20, 100)
    plan, robot = _one_move(tmp_path), SimRobot(read_cost=_every(n, 0.012))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == code
    gaps = _gaps(robot)
    window = max(sum(g > 0.015 for g in gaps[i:i + 100]) for i in range(0, len(gaps), 5))
    assert _sent(robot)[0] <= rs.STEP_ACCEL * 1.02 and _sent(robot)[1] <= 0.15 * (1 + 1e-6)
    if code:
        assert "20 of the last 100 targets came more than 15 ms after the one before" in caplog.text
        assert "does not keep its pace" in caplog.text and "braked along the planned path" in caplog.text
        _stopped(robot, caplog.text)
    else:
        assert 15 <= window < 20 and robot.q[R1] == pytest.approx(1.0, abs=0.002)


@pytest.mark.parametrize("what", ["a 20 ms call every 14th cycle", "state reads of 8 to 15 ms", "state reads of 12 ms"])
def test_a_slow_loop_does_not_go_unseen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        caplog: pytest.LogCaptureFixture, what: str) -> None:
    """The cases that ran to the end unseen: something in the loop that takes 20 ms every 14th cycle (each time a
    late target: a dead stop and a restart), and joint state reads so slow that every slot or most are lost."""
    rng = random.Random(5)
    cost = {"a 20 ms call every 14th cycle": _every(14, 0.02), "state reads of 12 ms": _every(1, 0.012),
            "state reads of 8 to 15 ms": lambda robot: rng.uniform(0.008, 0.015) if robot.n_sent >= 100 else 0.0}[what]
    plan, robot = _doc(tmp_path), SimRobot(read_cost=cost)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 2
    assert ("3 targets within 2 s came" in caplog.text) == (what == "a 20 ms call every 14th cycle")
    assert ("targets came more than 15 ms after the one before" in caplog.text) == (what != "a 20 ms call every 14th cycle")
    late = sum(b[0] - a[0] > rs.SERVO_GAP for a, b in zip(robot.servo_sent, robot.servo_sent[1:]) if a[1] == b[1])
    assert late <= 3 and len(robot.servo_sent) < 100 + 2 * rs.SERVO_SLOW_WINDOW + 100       # stopped early, not at the end
    assert _sent(robot)[0] <= rs.STEP_ACCEL * 1.02


def stream_end(robot: SimRobot, text: str, braked: bool, accel: float = rs.STEP_ACCEL) -> float:
    """What was sent, the speed of the target at the end of the stream and the message tell ONE story. Braked: the
    last targets are braking targets, one every 10 ms from the last target of the motion on, down to rest inside the
    acceleration limit, and the message says braked. Not braked: no braking target was sent, the message does not
    say braked, and it gives the speed the target had when the stream ended and how late the next one was, as the
    recorded targets show them. Returns the speed of the target (fastest joint) when the stream ended."""
    sent = robot.servo_sent

    def speed(i: int) -> float:
        (t0, _, a), (t1, _, b) = sent[i - 1], sent[i]
        return max(abs(y - x) for x, y in zip(a, b)) / (t1 - t0)

    brakes = [i for i, x in enumerate(sent) if x[1] == "g2_scoop:brake"]
    said = re.search(r"the stream (?:had )?ended with the\s+target at ([0-9.]+) rad/s", text)
    assert _sent(robot)[0] <= accel * 1.02
    assert ("braked along the planned path" in text) == braked == bool(brakes) and "FAILED" not in text
    if braked:
        assert brakes == list(range(brakes[0], len(sent))) and not said
        assert all(abs(sent[i][0] - sent[i - 1][0] - rs.SERVO_PERIOD) < 1e-9 for i in brakes)   # on time, every one
        assert speed(len(sent) - 1) <= accel * rs.SERVO_PERIOD * 1.5                            # down to rest
        steps = [speed(i) for i in range(brakes[0] - 1, len(sent))]
        assert all(b <= a + 1e-9 for a, b in zip(steps, steps[1:]))                             # slower and slower
        return speed(brakes[0] - 1)
    late = next(i for i in range(1, len(sent)) if sent[i][0] - sent[i - 1][0] > rs.SERVO_GAP and sent[i][1] == sent[i - 1][1]
                and "[rest]" not in sent[i][1] and speed(i - 1) > rs.MOVING_SPEED)
    gap = re.search(r"the next target came (\d+) ms after it", text)
    assert said and gap and "the arms stopped on that target by themselves" in text
    assert float(said.group(1)) == pytest.approx(speed(late - 1), abs=0.011)
    assert int(gap.group(1)) == pytest.approx((sent[late][0] - sent[late - 1][0]) * 1e3, abs=1)
    assert sent[late][2] == sent[late - 1][2] and sent[-1][2] == sent[-2][2]         # from rest again; at rest at the end
    return speed(late - 1)


SLOW_READS = [(0.008, True), (0.014, True), (0.015, True), (0.020, False), (0.024, False), (0.030, False), (0.100, False)]


@pytest.mark.parametrize("speed", ["0.25", "0.5"])
@pytest.mark.parametrize("cost, braked", SLOW_READS)
def test_slow_state_reads_do_not_take_the_braking_targets_away(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              caplog: pytest.LogCaptureFixture, cost: float, braked: bool,
                                                              speed: str) -> None:
    """From the 100th target on every joint state read takes `cost`. Up to 15 ms a slot is lost each time, the
    stream is aborted for its pace and the brake sends its targets on time, without reading the state again (a read
    of 15 ms between two braking targets used to let the first one come too late: none was sent, and the message
    said braked all the same). From 20 ms on every target is late: the stream ends at speed with the first of them,
    which the abort says, and it does not say braked. (A read of 15 ms makes the first gap 25 ms and a little, one
    late target, and gaps of 20 ms after it.)"""
    plan, robot = _one_move(tmp_path), SimRobot(read_cost=lambda r: cost if r.n_sent >= 100 else 0.0)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--speed", speed) == 2
    v = stream_end(robot, caplog.text, braked)
    top = min(float(speed), 0.25)             # a step plan's bound allows 0.25 rad/s at most, whatever --speed says
    # the stream was at speed: at full speed, or (15 ms: the first slow read made one late target) on the way back to it
    assert v == pytest.approx(top, rel=0.02) if cost != 0.015 else 0.5 * top < v <= top
    assert ("does not keep its pace" in caplog.text) == braked
    assert ("3 targets within 2 s came" in caplog.text) == (not braked)
    _stopped(robot, caplog.text, braked=braked)


def test_a_target_that_ran_out_before_the_brake_is_not_called_braked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                    caplog: pytest.LogCaptureFixture) -> None:
    """The third late target comes with the stream at speed again: it is not sent, the last target is 40 ms old when
    the brake begins. No braking target goes out, and the message says how old the last target was, at what speed
    the stream ended and that the arms stopped by themselves."""
    plan, robot = _one_move(tmp_path), SimRobot(late={300: 0.03, 350: 0.03, 400: 0.03})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--speed", "0.25") == 2
    sent = robot.servo_sent
    v = max(abs(y - x) for x, y in zip(sent[-2][2], sent[-1][2])) / (sent[-1][0] - sent[-2][0])
    said = re.search(r"No braking target was sent: the last target was (\d+) ms old \(a target runs out after 25 ms\) when the "
                     r"brake began, so the stream ended with the target at ([0-9.]+) rad/s", caplog.text)
    assert said and int(said.group(1)) == 40 and float(said.group(2)) == pytest.approx(v, abs=0.011) and v > 0.2
    assert "the arms stopped on that target by themselves" in caplog.text and "braked along" not in caplog.text
    _stopped(robot, caplog.text, braked=False)


def test_a_slow_read_inside_the_brake_ends_it_and_the_message_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                     caplog: pytest.LogCaptureFixture) -> None:
    """The reads were quick, so the brake reads the state after its first target, and that read takes 100 ms: the
    target ran out. One braking target was sent; the message does not say the arms were braked to rest."""
    class Breaks(SimRobot):
        def joint_servo_control(self, req, *args, **kw) -> int:
            if self.n_sent == 300 and not getattr(self, "broke", False):
                self.broke = True
                raise KeyboardInterrupt
            return super().joint_servo_control(req, *args, **kw)

    robot = Breaks(read_cost=lambda r: 0.1 if r.servo_sent and r.servo_sent[-1][1] == "g2_scoop:brake" else 0.0)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot, "--speed", "0.5") == 130
    sent = robot.servo_sent
    v = max(abs(y - x) for x, y in zip(sent[-2][2], sent[-1][2])) / (sent[-1][0] - sent[-2][0])
    said = re.search(r"Braking along the planned path was cut short after 1 braking target\(s\), [0-9.]+ rad of path on: the "
                     r"last target was (\d+) ms old .*so the stream ended with the target at ([0-9.]+) rad/s", caplog.text)
    assert [d for _, d, _ in sent].count("g2_scoop:brake") == 1 and sent[-1][1] == "g2_scoop:brake"
    assert said and int(said.group(1)) >= 100 and float(said.group(2)) == pytest.approx(v, abs=0.02) and v > 0.2
    assert "braked along the planned path" not in caplog.text and "stopped on that target by themselves" in caplog.text
    _stopped(robot, caplog.text, braked=None)


def test_the_stream_report_says_what_jitter_there_was(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      caplog: pytest.LogCaptureFixture) -> None:
    robot = SimRobot(late={150: 0.012, 300: 0.05})
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 0
    assert re.search(r"stream: \d+ targets sent; the longest gap between two of a stream 60 ms, 2 gap\(s\) above the control "
                     r"period of 12 ms, 1 late \(above 25 ms\), \d+ slot\(s\) skipped", caplog.text)


# ---- joint 5: the lower rated torque ------------------------------------------------------------------------------
@pytest.mark.parametrize("joint", [W5, "idx25_arm_l_joint5"])
def test_arm_joint_5_trips_at_65_percent_of_18_nm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                  caplog: pytest.LogCaptureFixture, joint: str) -> None:
    """3.6 Nm at rest and a ramp to 12.6 Nm: the guard stops at 11.7 Nm, 65 % of 18."""
    robot = SimRobot(torque=_ramp(joint, 4.0, _after("REACH", 150), top=9.0))
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 2
    text = caplog.text
    assert f"TORQUE GUARD: {joint} at 11.7 Nm" in text and "65 % of its rated 18 Nm" in text and "above the limit of 11.7 Nm" in text
    t_brake = next(t for t, d, _ in robot.servo_sent if d == "g2_scoop:brake")
    assert 0.0 < t_brake - _crossed(robot, joint, 11.7) <= 0.03 + 1e-9
    _stopped(robot, text)


def test_arm_joint_5_under_65_percent_of_18_nm_goes_through(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = SimRobot(torque=_ramp(W5, 4.0, _after("REACH", 150), top=7.5))          # up to 11.1 Nm: 62 % of 18
    assert _run(monkeypatch, _one_move(tmp_path), robot) == 0


# ---- the clock ----------------------------------------------------------------------------------------------------
def test_the_runner_never_reads_the_wall_clock() -> None:
    """Deadlines, gaps, timeouts and ages are all on time.monotonic()."""
    src = Path(rs.__file__).read_text()
    code = "\n".join(line.split("#")[0] for line in src.splitlines())
    assert "time.time(" not in code and "datetime" not in code and code.count("time.monotonic()") > 20
    for name in ("start_relative_move", "wait_chassis"):       # the waits of run_poc_gdk.G2 are on the wall clock
        with pytest.raises(rp.Abort, match="begin_leg"):
            getattr(rs.ScoopG2, name)(None, None)


class WallJump(SimRobot):
    """The wall clock jumps by `jump` s when `when(robot)` is first true, in the middle of a move."""

    def __init__(self, jump: float, when, **kw) -> None:
        super().__init__(**kw)
        self.wall, self.jump, self.jump_when, self.jumped_at = 0.0, jump, when, None

    def advance(self, dt: float) -> None:
        super().advance(dt)
        if self.jumped_at is None and self.jump_when(self):
            self.wall, self.jumped_at = self.jump, self.t


@pytest.mark.parametrize("jump", [+1.0, -1.0])
def test_a_jump_of_the_wall_clock_in_motion_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                            caplog: pytest.LogCaptureFixture, jump: float) -> None:
    """An NTP correction of +/- 1 s while the arms move and while the chassis drives: the very same targets at the
    very same moments as without it, no late target, no long sleep."""
    plain = SimRobot()
    assert _run(monkeypatch, _doc(tmp_path), plain, "--until", "HOVER") == 0
    for when in (_after("UNFOLD~1", 120), _after("drive:")):
        robot = WallJump(jump, when)
        with caplog.at_level("WARNING", logger="g2_scoop"):
            assert _run(monkeypatch, _doc(tmp_path), robot, "--until", "HOVER") == 0
        assert robot.jumped_at is not None and robot.jumped_at < robot.t - 1.0       # the jump came in the run
        assert robot.servo_sent == plain.servo_sent and robot.log == plain.log and robot.t == plain.t
        assert "starts again from rest" not in caplog.text and "late" not in caplog.text
        gaps = [b[0] - a[0] for a, b in zip(robot.servo_sent, robot.servo_sent[1:])]
        moving = [g for g, a, b in zip(gaps, robot.servo_sent, robot.servo_sent[1:]) if a[1] == b[1] and "[rest]" not in a[1]]
        assert max(moving) <= rs.SERVO_PERIOD + 1e-9


def test_the_pacer_never_sleeps_longer_than_about_one_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whatever the clock does (reads that take 0 to 300 ms, and even a clock that steps back, which the
    monotonic one does not): no sleep is longer than one period and the smallest gap, none is negative, and no
    slot is made up for with a burst."""
    clock, sleeps = {"t": 50.0}, []

    def sleep(dt: float) -> None:
        sleeps.append(dt)
        clock["t"] += dt
    monkeypatch.setattr(rs.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(rs.time, "sleep", sleep)
    pace, rnd, wakes = rs.Pacer(), random.Random(3), []
    for i in range(4000):
        clock["t"] += rnd.choice([0.0, 0.001, 0.004, 0.009, 0.012, 0.03, 0.3]) if i % 7 else 0.0
        if i in (500, 1500, 2500):
            clock["t"] -= (1.0, 0.05, 30.0)[i // 1000]              # a clock that steps back
        pace.wait()
        wakes.append(clock["t"])
    top = rs.SERVO_PERIOD + rs.SERVO_MIN_GAP
    assert 0.0 <= min(sleeps) and max(sleeps) <= top + 1e-12 and pace.reset == 3 and pace.skipped > 100
    assert min(b - a for a, b in zip(wakes, wakes[1:]) if b > a) >= rs.SERVO_MIN_GAP - 1e-12
    steady = rs.Pacer()                                             # nothing in the way: exactly one period, no drift
    t0 = clock["t"]
    for _ in range(1000):
        steady.wait()
    assert clock["t"] - t0 == pytest.approx(10.0, abs=1e-9) and steady.skipped == steady.reset == 0


# ---- the effort of one joint that is frozen -----------------------------------------------------------------------
class OneFrozen(SimRobot):
    """From the moment `when` is true, the effort of `joint` is the very same number in every reading; all other
    joints go on."""

    def __init__(self, joint: str, when, **kw) -> None:
        super().__init__(**kw)
        self.frozen_joint, self.frozen_when, self.frozen_at, self.frozen_value = joint, when, None, None

    def true_effort(self) -> dict[str, float]:
        e = super().true_effort()
        if self.frozen_at is None and self.frozen_when(self):
            self.frozen_at, self.frozen_value = self.t, e[self.frozen_joint]
        if self.frozen_at is not None:
            e[self.frozen_joint] = self.frozen_value
        return e


@pytest.mark.parametrize("joint", [R1, R2, L1])
def test_the_effort_of_one_moving_joint_that_is_frozen_aborts_and_names_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, joint: str) -> None:
    assert rs.FROZEN_ONE == 1.0
    robot = OneFrozen(joint, _after("REACH", 100))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 2
    assert f"the effort reading of {joint} has been the very same number" in caplog.text
    assert "its effort is frozen" in caplog.text and "braked along the planned path" in caplog.text
    t_brake = next(t for t, d, _ in robot.servo_sent if d == "g2_scoop:brake")
    assert rs.FROZEN_ONE - 0.02 <= t_brake - robot.frozen_at <= rs.FROZEN_ONE + 0.05
    _stopped(robot, caplog.text)


@pytest.mark.parametrize("joint", [W6, "idx27_arm_l_joint7", "idx23_arm_l_joint3"])
def test_the_frozen_effort_of_a_joint_that_does_not_move_is_no_fault(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                    joint: str) -> None:
    """Only joints that are themselves commanded to move are judged: a joint at rest may show the same number
    (a rounded reading), for the whole run."""
    robot = OneFrozen(joint, lambda r: True)
    assert _run(monkeypatch, _doc(tmp_path), robot, "--until", "HOVER") == 0
    assert robot.frozen_at is not None and robot.q[R1] != 0.0


def test_time_at_rest_does_not_count_and_a_changed_number_starts_again() -> None:
    """The rule itself: 1 s of commanded motion with the very same number, in pieces; a rest between them does not
    count, a reading that changes starts the count again."""
    g, t = rs.TorqueGuard(), [0.0]
    base = {n: 1.0 for n in rs.ARM_JOINTS}

    def feed(seconds: float, movers=frozenset(), wobble: bool = True, **over) -> None:
        for _ in range(round(seconds / 0.01)):
            t[0] += 0.01
            e = {n: v + (1e-3 * math.sin(50 * t[0]) if wobble and n not in over else 0.0) for n, v in base.items()}
            e.update(over)
            g.feed(e, None, t[0], bool(movers), movers)
    feed(0.6, frozenset({W6}), **{W6: 2.0})
    feed(5.0, **{W6: 2.0})                              # at rest: not counted
    feed(0.3, frozenset({W6}), **{W6: 2.0})             # 0.9 s of motion so far
    feed(0.05, frozenset({W6}), **{W6: 2.5})            # the number changed: from 0 again
    feed(0.9, frozenset({W6}), **{W6: 2.5})
    with pytest.raises(rp.Abort, match=f"effort reading of {W6} has been the very same number"):
        feed(0.2, frozenset({W6}), **{W6: 2.5})


# ---- what the operator is told to type ----------------------------------------------------------------------------
GATES = {"place": f"type the {rs.START_PLACE}", "bin": f"Type {rs.BIN_PHRASE}: ", "estop": f"type {rp.ESTOP_PHRASE}: ",
         "reloc": "type RELOCALIZED: ", "dig": f"Type {rs.DIG_PHRASE}: ", "pose": f"type {rs.POSE_PHRASE}",
         "recheck": f"type {rs.RECHECK}", "offset": f"type the {rs.START_OFFSET}: "}


class Prompts(Operator):
    """An operator that keeps the full text of every prompt."""

    def __init__(self, **replies) -> None:
        super().__init__(**replies)
        self.texts: dict[str, list[str]] = {}

    def __call__(self, prompt: str = "") -> str:
        reply = super().__call__(prompt)
        self.texts.setdefault(self.asked[-1], []).append(prompt)
        return reply


def every_typed_gate_says_what_to_type(op: Prompts, kinds: set) -> None:
    """For each gate that takes a typed phrase: the prompt names the phrase, in the words 'type ...', and ends as a
    prompt does (colon or the phrase, then a space)."""
    assert kinds <= set(op.texts), (kinds, set(op.texts))
    for kind, texts in op.texts.items():
        for text in texts:
            if kind == "enter":
                assert "Enter = send this" in text and "Ctrl-C = abort" in text
            else:
                assert GATES[kind].lower() in text.lower(), (kind, text)
                assert text.endswith(" ") and len(text) > 40


def test_every_typed_gate_of_a_plan_driven_move_by_move_says_what_to_type(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    op = Prompts()
    assert _run(monkeypatch, _doc(tmp_path), SimRobot(), operator=op) == 0
    every_typed_gate_says_what_to_type(op, {"bin", "estop", "reloc", "dig", "pose", "enter"})
    assert op.texts["dig"] == [f"  The next move is the FIRST PLUNGE into the product. Type {rs.DIG_PHRASE}: "]
    answers = iter([rs.RECHECK, "stop"])                # with a pose source: the start offset, and a stop to recheck
    op = Prompts(recheck=lambda: next(answers))
    robot = SimRobot(pose_error=(0.05, 0.0, 0.0))
    assert _run(monkeypatch, _doc(tmp_path), robot, "--pose-call", "Slam.get_pose", operator=op) == 2
    every_typed_gate_says_what_to_type(op, {"offset", "recheck"})
    op = Prompts()                                     # a plan that does not start on the default mark
    assert _run(monkeypatch, _doc(tmp_path, edit=_moved_start()), SimRobot(), operator=op) == 0
    every_typed_gate_says_what_to_type(op, {"place"})

