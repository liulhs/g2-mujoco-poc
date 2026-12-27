"""The scoop runner on a FLOWING plan (plan_scoop.py --flow), against a fake robot behind the servo interface whose
joints and chassis take time to move. Nothing here touches a robot. The plans are small ones made here with the
planner's own sim/flow.py (its robot model is not needed: only the joint names); the stored plans of the real
cycle, of both kinds, are driven too when the environment variable G2_FLOW_PLANS names their folders."""
from __future__ import annotations

import importlib.util
import json
import math
import random
import os
import re
import sys
import time
import types
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

import flow_path as fp
import run_poc_gdk as rp
import run_scoop_gdk as rs
from plan_hash import plan_hash
from test_run_poc_gdk import SERVO_MODE, _navi_req
from test_run_scoop_gdk import _run as _run_step
from test_run_scoop_gdk import (B5, L1, LOOSE, NJ, R1, R2, R4, SLOW_READS, TICK, X0, Y0, OneFrozen, Operator, Prompts,
                                SimRobot, _at_carry, _doc, _every, cancel_call, stream_end,
                                _gaps, _jitter, _now_and_then, _row, _sent, _slow_after, _sync, free_the_fake_robots, same_stream,  # noqa: F401 (the fixture)
                                every_typed_gate_says_what_to_type, install_fake, never_the_wrong_interface)

# The stored plans are not in the repo: G2_FLOW_PLANS names their folders (several: separated like PATH; a plan is
# taken from the first that has it, its replay report from beside it); without it those tests are skipped.
STORED = [Path(d) for d in os.environ.get("G2_FLOW_PLANS", "").split(os.pathsep) if d]
NO_STORED = "set G2_FLOW_PLANS to the folders with the stored plans to run this test"
LIMITS = dict(joint_v=0.5, body_v=0.5, joint_a=3.0, lin_v=0.5, lin_a=0.5, yaw_v=1.0, yaw_a=1.0)
RUNNING = 3                # a task state of the fake chassis that is neither success, failure nor cancelled


def _planner_flow():
    """sim/flow.py as the planner uses it, loaded with the joint names in place of the robot model (ik)."""
    stub = types.ModuleType("ik")
    stub.BASE, stub.BODY, stub.HEAD, stub.ARM_L, stub.ARM_R = fp.BASE, rp.BODY, rp.HEAD, rp.ARM_L, rp.ARM_R
    spec = importlib.util.spec_from_file_location("_planner_flow", Path(__file__).resolve().parents[1] / "flow.py")
    mod = importlib.util.module_from_spec(spec)
    had = sys.modules.get("ik")
    sys.modules["ik"] = stub
    try:
        spec.loader.exec_module(mod)
    finally:
        if had is None:
            del sys.modules["ik"]
        else:
            sys.modules["ik"] = had
    return mod


FLOW = _planner_flow()


# ---- a small flowing plan ---------------------------------------------------------------------------------------
def _flow_doc(tmp_path: Path, edit=None, name: str = "flow.json", rows: dict | None = None, blend: float = 0.03,
              stop: dict | None = None) -> Path:
    """CARRY, drive to the bin with the arms moving, hover, plunge, push, clear, back off and turn with the arms
    moving, dock with the arms still, tip (rest 0.5 s), level, return. `rows`: bound per move index; `stop`:
    accepted pose error (m, deg) per move index."""
    q = {n: 0.0 for n in rp.COMMANDED}
    q.update({R1: 0.2, L1: -0.2})
    wps = []

    def wp(name: str, kind: str = "arm", base=(0.0, 0.0, 0.0), dig: bool = False, loaded: bool = False,
           rel: tuple | None = None, group: bool = False, hold: float = 0.0, **joints: float) -> None:
        q.update(joints)
        w = dict(name=name, note=f"note of {name}", kind=kind, ok=True, dig=dig, loaded=loaded,
                 joints={**q, "base_x": X0 + base[0], "base_y": Y0 + base[1], "base_yaw": base[2]})
        if rel:
            w["relative_move"] = dict(dx_m=rel[0], dy_m=rel[1], dyaw_rad=rel[2])
        if group:
            w["combo_group"] = name
        if hold:
            w["hold_s"] = hold
        wps.append(w)

    half = math.pi / 2
    wp("CARRY")
    wp("DRIVE_TO_BIN", "drive", (0.4, 0, 0), rel=(0.4, 0, 0), group=True, **{R2: -0.6, R1: 0.5})
    wp("HOVER", base=(0.4, 0, 0), dig=True, **{R4: -0.4})
    wp("PLUNGE", base=(0.4, 0, 0), dig=True, **{R4: -0.7, R1: 0.7})
    wp("PUSH", base=(0.4, 0, 0), dig=True, loaded=True, **{R1: 1.0})
    wp("CLEAR", base=(0.4, 0, 0), dig=True, loaded=True, **{R4: -0.3, R2: -0.3})
    wp("BACK_OFF", "drive", (0, 0, 0), loaded=True, rel=(-0.4, 0, 0), group=True, **{R2: -0.1, L1: -0.5})
    wp("TURN_TO_HOPPER", "drive", (0, 0, half), loaded=True, rel=(0, 0, half), group=True, **{L1: -0.9, B5: 0.2})
    wp("DOCK", "drive", (0, 0.3, half), loaded=True, rel=(0.3, 0, 0))
    wp("DUMP_L", base=(0, 0.3, half), loaded=True, hold=0.5, **{L1: -0.3})
    wp("LEVEL", base=(0, 0.3, half), **{L1: -0.9})
    wp("RETURN", "drive", (0, 0, half), rel=(-0.3, 0, 0), group=True, **{L1: -0.5, B5: 0.0})
    n = len(wps) - 1
    W = [[w["joints"][d] for d in FLOW.DOFS] for w in wps]
    blends = [0.0] + [blend] * (n - 1) + [0.0]
    blends[9] = 0.0                                                   # the tip ends in a rest
    F = FLOW.Flow(W, blends, FLOW.chassis_legs(wps), names=[w["name"] for w in wps])
    for k in range(1, n):                     # as the planner: a corner uses at most 0.2 of the bound of its two moves
        off = [float(x) for x in F.corner_deviation(k)]
        share = max(rs.measure(tuple(map(tuple, (rows or {}).get(j) or LOOSE)), off) for j in (k - 1, k))
        if share > 0.19:
            blends[k] *= 0.19 / share
    F = FLOW.Flow(W, blends, FLOW.chassis_legs(wps), names=[w["name"] for w in wps])
    lim = dict(v=np.full(NJ, 0.5), a=np.full(NJ, 3.0), lin_v=0.5, lin_a=0.5, yaw_v=1.0, yaw_a=1.0)
    for r in FLOW.time_law(F, {9: 0.5}, lim):
        F._add_run(r)
    segments = [dict(frm=a["name"], to=b["name"], kind=b["kind"], ok=True,
                     sync=_sync((rows or {}).get(k), (stop or {}).get(k, (0.03, 2.0)),
                                **(dict(at_bound=dict(pitch_deg=5.0, lip_m=0.05)) if b["dig"] or b["loaded"] else {})))
                for k, (a, b) in enumerate(zip(wps[:-1], wps[1:]))]
    doc = dict(task="scoop cycle, flowing", expected_arm="crs", expected_end_effector="revf2_a", all_ok=True,
               tools=dict(r=dict(option="A"), l=dict(option="A")),
               layout=dict(measured=True, assumed=dict(bin_height_in=30.0, product_surface_below_rim_m=0.1),
                           stations_in_deg=dict(start=[84.0, 60.0, 0.0], bin=[84.0 + 0.4 / 0.0254, 60.0, 0.0])),
               workcell=dict(bin_height_in=30.0, model=dict(SOURCE_BIN=dict(w=48.0, d=48.0, h=30.0),
                                                            BIN_CUTOUT=dict(w=0.0, sill=24.0, side="w", x=0.0))),
               dig=dict(params=dict(depth=0.08, push=0.14, entry_pitch_deg=-28.0, exit_pitch_deg=-20.0),
                        summary=dict(deepest_lip_below_rim=0.18, deepest_lip_above_floor=0.569)),
               timing=dict(smooth=True, flow=dict(json.loads(json.dumps(F.written())), limits=dict(LIMITS), checked=dict(
                   every_s=0.01, arms_ahead_and_behind_the_chassis_s=0.2))),
               sync=dict(version=rs.SYNC_VERSION, joints=list(rp.COMMANDED), start_pose_error=dict(m=0.03, deg=2.0),
                         moves_too_tight_for_the_steady_error=[]),
               waypoints=wps, segments=segments)
    if edit:
        edit(doc)
    doc["sync"]["plan_sha256"] = plan_hash(doc)
    p = tmp_path / name
    p.write_text(json.dumps(doc))
    return p


def _flow_report(plan: Path, /, drop: tuple = (), **over) -> Path:
    doc = json.loads(plan.read_text())
    rep = dict(plan=plan.name, plan_sha256=plan_hash(doc), tool=doc["expected_end_effector"], max_joint_speed_rad_s=0.5,
               body_joint_speed_rad_s=0.5, arm_velocity_feed_forward=False, smooth_timing=dict(on=True, flow=True),
               robot_workcell_contacts={}, robot_self_contacts={}, max_tracking_error_rad=0.04,
               least_margin=dict(env=dict(distance_m=0.0502, required_m=0.05, at="CARRY")),
               flow=dict(limits=dict(LIMITS), replayed_peaks=dict(joint_v=0.4997, joint_a=3.05, lin_v=0.5018, lin_a=0.504,
                                                                  yaw_v=0.998, yaw_a=0.97)))
    rep.update(over)
    for key in drop:
        rep.pop(key)
    p = plan.with_name(f"replay_report_{plan.stem}.json")
    p.write_text(json.dumps(rep))
    return p


# ---- the fake robot: joints of test_run_scoop_gdk.py, and a chassis that takes time -----------------------------
class FlowRobot(SimRobot):
    """SimRobot whose chassis moves through each relative_move in time (rest to rest, at `chassis` times the speed
    the plan's limits would give; 0: it never moves). `stall`: joint -> time from which it does not move.
    `read_lag`: the joint states are this old, but still change."""

    def __init__(self, chassis: float = 1.0, stall: dict | None = None, coast: float = 0.0, read_lag: float = 0.0,
                 **kw) -> None:
        self.job, self.read_lag = None, 0.0
        self.lagging = read_lag
        super().__init__(**kw)
        self.chassis, self.stall, self.coast = chassis, stall or {}, coast
        self.during, self.legs_done_at, self.cancelled_at = {}, [], None

    @property
    def flow_sent(self) -> list[tuple[float, str, tuple]]:
        """(send time, what for, positions) of the targets of the runs: not those that bring the joints onto the
        first posture."""
        return [s for s in self.servo_sent if "the first posture" not in s[1]]

    @property
    def n_flow(self) -> int:
        return len(self.flow_sent)

    @property
    def pose(self):
        j = self.job
        if j is None:
            return self._pose
        x = 0.0 if j["T"] is None else min(1.0, (self.t - j["t0"]) / j["T"])
        x = min(x, j.get("stop_at", 1.0))
        f = fp.smoothstep(x)
        x0, y0, yaw0 = j["from"]
        c, s = math.cos(yaw0), math.sin(yaw0)
        dx, dy, dyaw = (v + e for v, e in zip(j["rel"], self.pose_error))
        return [x0 + (c * dx - s * dy) * f, y0 + (s * dx + c * dy) * f, yaw0 + dyaw * f]

    @pose.setter
    def pose(self, value) -> None:
        self._pose, self.job = list(value), None

    def advance(self, dt: float) -> None:
        lag, self.read_lag = self.read_lag, 0.0        # the trace keeps the true joints
        self._advance(dt)
        self.read_lag = lag

    def _advance(self, dt: float) -> None:
        for n, t in self.stall.items():
            if self.t >= t:
                self.cap[n] = 0.0
        super().advance(dt)
        if self.job is not None and not self.job.get("over"):
            self.during.setdefault(self.job["n"], []).append(self.measured())

    def measured(self) -> tuple[float, ...]:
        back = round(self.read_lag / TICK)             # read_lag: the joint states are this old, but still change
        return self.trace[-back] if back and len(self.trace) >= back else super().measured()


class FlowPnc:
    """The chassis of FlowRobot: a new task id `lag` polls after relative_move; the task succeeds when the chassis
    has arrived."""

    def __init__(self, robot: FlowRobot, lag: int = 1) -> None:
        self.robot, self.lag = robot, lag
        self.id, self.state, self.pending, self.count = 1498285016, rp.TASK_CANCELED, None, 0

    def relative_move(self, req) -> None:
        r = self.robot
        dyaw = 2 * math.atan2(req.target.orientation.z, req.target.orientation.w)
        rel = (req.target.position.x, req.target.position.y, dyaw)
        r.log.append(f"drive:{rel[0]:+.3f},{rel[1]:+.3f},{math.degrees(dyaw):+.1f}")
        lin, yaw = math.hypot(rel[0], rel[1]), abs(dyaw)
        T = max(1.5 * lin / 0.5, math.sqrt(6 * lin / 0.5)) if lin > 1e-6 else max(1.5 * yaw / 1.0, math.sqrt(6 * yaw / 1.0))
        r.pose = r.pose                                  # the earlier leg is over: the chassis rests where it is
        r.job = {"from": list(r._pose), "rel": rel, "t0": r.t, "T": T / r.chassis if r.chassis > 0 else None, "n": self.count}
        self.count += 1
        self.pending = self.lag

    def get_task_state(self):
        r = self.robot
        if self.pending is not None:
            if self.pending == 0:
                self.id, self.state, self.pending = self.id + 1, RUNNING, None
            else:
                self.pending -= 1
        j = r.job
        if self.pending is None and self.state == RUNNING and j is not None and j["T"] is not None and r.t - j["t0"] >= j["T"]:
            self.state = rp.TASK_SUCCESS
            j["over"] = True
            r.legs_done_at.append((r.t, r.measured()))
        return types.SimpleNamespace(id=self.id, state=self.state, type=3)

    def cancel_task(self) -> None:
        r = self.robot
        r.log.append("cancel")
        if r.job is not None and not r.job.get("over"):
            r.cancelled_at = r.t
            r.pose = r.pose
        self.state = rp.TASK_CANCELED
        cancel_call(r)


def _install(monkeypatch: pytest.MonkeyPatch, robot: FlowRobot, operator: Operator, answered: bool = True,
             unread: bool = True, servo_answered: bool = True) -> None:
    install_fake(monkeypatch, robot, operator, lambda: FlowPnc(robot), servo_answered)
    monkeypatch.setattr(rs, "FLOW_UNREAD_STOPS", unread)    # the fake robot may run without a pose source
    if answered:           # what the FAKE robot answers to the controller questions; the real one has not been asked
        monkeypatch.setattr(rs, "FLOW_ANSWERED", frozenset(rs.FLOW_QUESTIONS))


def _on_start(robot: FlowRobot, plan: Path) -> FlowRobot:
    first = json.loads(plan.read_text())["waypoints"][0]["joints"]
    robot.put(**{n: first[n] for n in rp.COMMANDED})
    return robot


def _run(monkeypatch: pytest.MonkeyPatch, plan: Path, robot: FlowRobot, *extra: str, operator: Operator | None = None,
         answered: bool = True, speed: str = "0.5", camera: str = "none", place: str = "84 60 0", start: bool = True,
         unread: bool = True, servo_answered: bool = True) -> int:
    operator = operator or Operator()
    operator.replies.setdefault("place", place)
    _install(monkeypatch, robot, operator, answered, unread, servo_answered)
    if start:
        _on_start(robot, plan)
    robot.operator = operator
    args = ["--plan", str(plan), "--execute", "--control-mode", str(SERVO_MODE), "--scoops", "A", "--camera", camera,
            "--speed", speed, *extra]
    if "--replay-report" not in extra:
        args += ["--replay-report", str(_flow_report(plan))]
    code = rs.main(args)
    never_the_wrong_interface(robot)
    return code


def _lines(plan: Path) -> list[rs.Line]:
    return [rs.Line(sg.qa, sg.qb, sg.rows) for sg in rs.load_scoop_plan(plan).segs]


def _true_use(robot: FlowRobot, plan: Path, every: int = 5) -> float:
    """The largest true use of the bound over the run: every posture the fake joints went through, against the
    nearest line of the plan (any move: a check of its own, coarser than the runner's)."""
    lines = _lines(plan)
    return max(min(line.dev(q)[0] for line in lines) for q in robot.trace[::every])


def _sent_accel(robot: FlowRobot) -> float:
    """The largest joint acceleration of the targets, by the time each was sent (_sent of test_run_scoop_gdk.py)."""
    return _sent(robot)[0]


def _accel(robot: FlowRobot) -> float:
    """The largest acceleration of the fake joints over the run: second differences of their positions, 60 ms
    apart (the fake joints follow their targets with a lag, in steps of one target)."""
    step = round(0.06 / TICK)
    tr = robot.trace[::step]
    return max(max(abs(x - 2 * y + z) for x, y, z in zip(a, b, c)) for a, b, c in zip(tr, tr[1:], tr[2:])) / (step * TICK) ** 2


def _end(plan: Path) -> dict:
    return json.loads(plan.read_text())["waypoints"][-1]["joints"]


# ---- 1. the runner's path is the planner's ----------------------------------------------------------------------
def _same_as_planner(doc: dict) -> None:
    path, F = fp.FlowPath(doc, rp.COMMANDED), FLOW.Flow.from_doc(doc)
    assert abs(path.duration - F.duration) < 1e-9
    ts = np.linspace(0.0, F.duration, 1201)
    ref_q, ref_s = F.at(ts), F.s_at(ts)
    for i, t in enumerate(ts):
        s = path.s_at(float(t))
        q, base, *_ = path.at_s(s)
        assert abs(s - ref_s[i]) < 1e-9 and np.max(np.abs(np.array(base + q) - ref_q[i])) < 1e-9
    for s in np.linspace(0.0, F.S[-1], 300):
        assert abs(path.t_at(float(s)) - F.t_at(float(s))) < 1e-9
    # derivatives by s, against differences of the planner's postures
    for s in np.linspace(0.01, F.S[-1] - 0.01, 60):
        q, base, dq, dbase, *_ = path.at_s(float(s))
        num = (F.at_s(s + 1e-6)[0] - F.at_s(s - 1e-6)[0])[0] / 2e-6
        assert np.max(np.abs(np.array(dbase + dq) - num)) < 1e-4


def test_the_runners_path_and_time_law_are_the_planners(tmp_path: Path) -> None:
    _same_as_planner(json.loads(_flow_doc(tmp_path).read_text()))


@pytest.mark.parametrize("name", ["scoop_flow_revf2_a_bin30_flange.json", "scoop_flow_revf2_a_bin48_flange.json"])
def test_the_stored_plans_give_the_planners_motion(name: str) -> None:
    doc = json.loads(_stored(name).read_text())
    _same_as_planner(doc)
    path = fp.FlowPath(doc, rp.COMMANDED)
    reached = doc["timing"]["flow"]["reached"]
    assert all(abs(v - reached[k]) < 2e-3 for k, v in path.peaks().items())


def test_a_slower_time_scale_and_a_stop_stay_inside_the_acceleration_limits(tmp_path: Path) -> None:
    """rdot_bounds and brake_curve by themselves: follow a braking curve to a waypoint the plan passes at speed."""
    path = fp.FlowPath(json.loads(_flow_doc(tmp_path).read_text()), rp.COMMANDED)
    t_stop = path.t_arrive(3)
    curve = path.brake_curve(t_stop)
    assert curve(t_stop) == 0.0 and curve(curve.ts[0] - 0.1) == 1.0 and 0.05 < t_stop - curve.ts[0] < 2.0
    tau, r, dt, pos = curve.ts[0] - 0.2, 1.0, 0.002, []
    while tau < t_stop - 1e-4:
        r = min(r, curve(tau + r * dt))
        tau = min(tau + r * dt, t_stop)
        pos.append(path.posture(path.s_at(tau)))
        if r < 1e-3:
            break
    acc = max(abs(x - 2 * y + z) for a, b, c in zip(pos, pos[1:], pos[2:]) for x, y, z in zip(a, b, c)) / dt ** 2
    assert acc <= 3.0 and r < 0.05 and t_stop - tau < 2e-3


# ---- 2. what a flowing plan must be -----------------------------------------------------------------------------
TIGHT = [_row(R1=30.0, R2=30.0, R4=30.0, L1=30.0, B5=30.0)]        # one joint 20 mrad off uses 0.6


def test_a_flowing_plan_loads_and_dry_runs(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    plan = _flow_doc(tmp_path)
    loaded = rs.load_scoop_plan(plan)
    assert loaded.flow is not None and loaded.digs and rs.flow_stations(loaded.segs) == (1, 8, 11)
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert rs.main(["--plan", str(plan), "--scoops", "A", "--replay-report", str(_flow_report(plan))]) == 0
    text = caplog.text
    assert "FLOWING plan" in text and "--flow mixed" in text and "REFUSED" in text
    assert "CARRY -> DRIVE_TO_BIN" in text and "DIG is typed before this run" in text
    assert all(q in text for q in rs.FLOW_QUESTIONS)


@pytest.mark.parametrize("edit, why", [
    (lambda d: d["segments"][3]["sync"].update(rows=TIGHT), "use 0.[3-9][0-9] of that move.s bound by themselves"),
    (lambda d: d["timing"].update(flow=dict(runs=[])), "timing.flow is not one the runner can drive"),
    (lambda d: d["timing"]["flow"]["runs"][0]["sdot"].pop(5), "not on this path's grid"),
    (lambda d: d["timing"]["flow"]["blend"].__setitem__(3, 5.0), "overlap"),
    (lambda d: d["timing"]["flow"].pop("limits"), "does not state its limits"),
    (lambda d: d["timing"]["flow"]["limits"].update(joint_v=0.8), "above the runner's cap"),
    (lambda d: d["timing"]["flow"]["limits"].update(joint_a=1.0), "passes the limits it states"),
    (lambda d: d["timing"]["flow"]["runs"][0].update(hold_s=0.0), "is not the one of its flowing motion"),
    (lambda d: d["waypoints"][4].update(hold_s=1.0), "is not the one of its flowing motion"),
    (lambda d: d["timing"]["flow"].update(dofs=d["timing"]["flow"]["dofs"][::-1]), "other joints"),
])
def test_a_flow_the_runner_cannot_drive_as_planned_is_refused(tmp_path: Path, edit, why: str) -> None:
    plan = _flow_doc(tmp_path, edit=edit)
    with pytest.raises(rp.Abort, match=why):
        rs.load_scoop_plan(plan)
    assert rs.main(["--plan", str(plan)]) == 2


def test_a_flow_changed_after_planning_is_refused(tmp_path: Path) -> None:
    plan = _flow_doc(tmp_path)
    doc = json.loads(plan.read_text())
    doc["timing"]["flow"]["blend"][2] = 0.02
    plan.write_text(json.dumps(doc))
    with pytest.raises(rp.Abort, match="plan_sha256"):
        rs.load_scoop_plan(plan)


def test_flow_options_on_other_plans_and_other_options_on_a_flow_are_refused(tmp_path: Path,
                                                                           caplog: pytest.LogCaptureFixture) -> None:
    from test_run_scoop_gdk import _doc
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert rs.main(["--plan", str(_doc(tmp_path)), "--flow", "mixed"]) == 2
        assert rs.main(["--plan", str(_flow_doc(tmp_path)), "--sequential"]) == 2
    assert "is not a flowing plan" in caplog.text and "--sequential is for plans driven move by move" in caplog.text


@pytest.mark.parametrize("args, ok, why", [
    (("--until", "HOVER"), True, ""), (("--from", "HOVER", "--until", "DUMP_L"), True, ""),
    (("--from", "LEVEL"), True, ""), (("--until", "PLUNGE"), False, "does not rest there"),
    (("--from", "BACK_OFF"), False, "does not rest there"), (("--until", "NOWHERE"), False, "no such phase"),
    (("--flow", "full", "--pose-call", "Slam.get_pose", "--until", "HOVER"), False, "does not rest there"),
])
def test_a_flowing_plan_is_cut_only_where_the_run_rests(tmp_path: Path, caplog: pytest.LogCaptureFixture, args: tuple,
                                                       ok: bool, why: str) -> None:
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert rs.main(["--plan", str(_flow_doc(tmp_path)), *args]) == (0 if ok else 2)
    assert why in caplog.text


# ---- 3. real execution is refused; full flow needs a pose source ------------------------------------------------
@pytest.mark.parametrize("extra", [(), ("--no-step", "--i-have-run-this-before"), ("--flow", "mixed"),
                                   ("--flow", "full", "--pose-call", "Slam.get_pose"), ("--until", "HOVER"),
                                   ("--accept-assumed-layout",)])
def test_real_execution_of_a_flowing_plan_is_refused_and_names_the_open_questions(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, extra: tuple) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    assert rs.FLOW_ANSWERED == frozenset()                   # the constant as it is committed
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, *extra, answered=False) == 2
    assert robot.log == [] and robot.operator.asked == []
    assert "NOT driven on a robot yet" in caplog.text and all(q in caplog.text for q in rs.FLOW_QUESTIONS.values())


def test_one_open_question_is_enough_to_refuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                               caplog: pytest.LogCaptureFixture) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    _install(monkeypatch, robot, Operator())
    monkeypatch.setattr(rs, "FLOW_ANSWERED", frozenset(k for k in rs.FLOW_QUESTIONS if k != "coast after a cancel"))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert rs.main(["--plan", str(plan), "--execute", "--control-mode", str(SERVO_MODE), "--scoops", "A", "--camera",
                        "none", "--replay-report", str(_flow_report(plan))]) == 2
    assert robot.log == [] and "coast" in caplog.text and "can relative_move run" not in caplog.text


def test_full_flow_without_a_pose_source_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    caplog: pytest.LogCaptureFixture) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--flow", "full") == 2
        assert rs.main(["--plan", str(plan), "--flow", "full"]) == 2                      # the dry run too
    assert robot.log == [] and "--flow full needs a pose source" in caplog.text and "--flow mixed" in caplog.text


def test_full_flow_needs_the_plans_checked_lag(tmp_path: Path) -> None:
    plan = _flow_doc(tmp_path, edit=lambda d: d["timing"]["flow"].pop("checked"))
    assert rs.main(["--plan", str(plan)]) == 0
    assert rs.main(["--plan", str(plan), "--flow", "full", "--pose-call", "Slam.get_pose"]) == 2


@pytest.mark.parametrize("over, drop, why", [
    (dict(smooth_timing=False), (), "not the replay of a flowing motion"),
    (dict(smooth_timing=dict(on=True)), (), "not the replay of a flowing motion"),
    ({}, ("flow",), "flow.replayed_peaks"),
    (dict(flow=dict(limits=dict(LIMITS, joint_a=6.0), replayed_peaks=dict(joint_v=0.4, joint_a=3.0, lin_v=0.4, lin_a=0.4,
                                                                          yaw_v=0.9, yaw_a=0.9))), (), "are not the plan's"),
    (dict(flow=dict(limits=dict(LIMITS), replayed_peaks=dict(joint_v=0.4, joint_a=3.4, lin_v=0.4, lin_a=0.4, yaw_v=0.9,
                                                             yaw_a=0.9))), (), "replayed joint_a"),
    (dict(flow=dict(limits=dict(LIMITS), replayed_peaks=dict(joint_v=0.4, joint_a=3.0, lin_v=0.4, lin_a=0.4))), (),
     "replayed yaw_v"),
    (dict(plan_sha256="0" * 64), (), "not the replay of this plan"),
    (dict(robot_self_contacts={"a x b": 3}), (), "contacts"),
    (dict(max_joint_speed_rad_s=0.8), (), "max_joint_speed_rad_s"),
    (dict(arm_velocity_feed_forward=True), (), "feed-forward"),
])
def test_the_replay_report_of_a_flowing_plan_must_back_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              caplog: pytest.LogCaptureFixture, over: dict, drop: tuple,
                                                              why: str) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--replay-report", str(_flow_report(plan, drop, **over))) == 2
    assert robot.log == [] and why in caplog.text


def test_the_replay_of_a_flowing_motion_does_not_back_a_plan_driven_move_by_move(tmp_path: Path) -> None:
    from test_run_scoop_gdk import _doc, _report
    plan = _doc(tmp_path)
    assert rs.main(["--plan", str(plan), "--replay-report", str(_report(plan, smooth_timing=dict(on=True, flow=True)))]) == 2


# ---- 4. mixed mode on a healthy robot ---------------------------------------------------------------------------
def test_mixed_mode_flows_between_the_stations_and_rests_at_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                caplog: pytest.LogCaptureFixture) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == 0
    # the gates of every scoop plan, then one prompt per run; DIG in place of Enter before the run that plunges;
    # the stop pose confirmed at the bin, at the hopper and at the end
    assert robot.operator.asked == ["place", "bin", "estop", "reloc", "enter", "pose", "dig", "pose", "enter", "enter",
                                    "pose"]
    assert [e for e in robot.log if e.startswith("drive")] == [
        "drive:+0.400,+0.000,+0.0", "drive:-0.400,+0.000,+0.0", "drive:+0.000,+0.000,+90.0", "drive:+0.300,+0.000,+0.0",
        "drive:-0.300,+0.000,+0.0"]
    assert "cancel" not in robot.log and robot.gripper_calls == 0
    end = _end(plan)
    assert all(abs(robot.q[n] - end[n]) < 2e-3 for n in rp.COMMANDED)
    assert robot.peak_speed <= 0.5 * (1 + 1e-6) and _true_use(robot, plan) < rs.ABORT_SHARE
    assert _sent_accel(robot) <= 3.0 * 1.02 and _accel(robot) <= 3.0 * 1.25
    path = rs.load_scoop_plan(plan).flow
    assert path.duration < robot.t - 2.0 < 1.6 * path.duration        # it flows: no stop at the inner waypoints
    assert "largest use of the plan's bound" in caplog.text


def test_inside_a_run_nothing_waits_for_arrived(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """HOVER -> PLUNGE -> PUSH -> CLEAR is one run: the joints pass the inner waypoints at speed."""
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 0
    r4 = rp.COMMANDED.index(R4)
    sent = robot.flow_sent
    names = [d.split(":")[1].split("[")[0] for _, d, _ in sent]
    i0, i1 = names.index("PUSH"), len(names) - 1 - names[::-1].index("PUSH")
    speeds = [max(abs(y - x) for x, y in zip(a, b)) / (t1 - t0) for (t0, _, a), (t1, _, b) in zip(sent[i0 - 10:], sent[i0 - 9:i1 + 10])]
    assert min(speeds) > 0.1                                           # around PLUNGE and PUSH no joint set comes to rest
    assert min(q[r4] for q in robot.trace) < -0.69                     # and the plunge was reached (rounded corner)


@pytest.mark.parametrize("speed, rate", [("0.25", 0.5), ("0.1", 0.2), ("0.05", 0.1)])
def test_speed_scales_the_whole_motion_on_the_same_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, speed: str,
                                                        rate: float) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    assert _run(monkeypatch, plan, robot, "--until", "HOVER", speed=speed) == 0
    path = rs.load_scoop_plan(plan).flow
    assert robot.peak_speed <= float(speed) * (1 + 1e-6)
    assert robot.t - 2.0 > 0.9 * path.t_arrive(1) / rate and _true_use(robot, plan) < 0.5


def test_from_a_station_starts_on_the_paths_own_posture_there(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _flow_doc(tmp_path)
    robot = FlowRobot()
    assert _run(monkeypatch, plan, robot, "--until", "HOVER") == 0
    again = FlowRobot()
    again.q.update(robot.q)
    again.target = dict(again.q)
    assert _run(monkeypatch, plan, again, "--from", "HOVER", "--until", "DUMP_L", start=False) == 0
    assert again.operator.asked.count("dig") == 1 and again.operator.asked.count("pose") == 1


# ---- 5. faults of the joints ------------------------------------------------------------------------------------


@pytest.mark.parametrize("joint, cap", [(R1, 0.3), (R2, 0.3), (L1, 0.25)])
def test_a_joint_that_lags_slows_the_whole_motion_instead_of_being_waited_for(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, joint: str, cap: float) -> None:
    """A joint that cannot go faster than `cap` rad/s where the plan asks 0.5 of it."""
    plan = _flow_doc(tmp_path, rows={k: TIGHT for k in range(11)})
    healthy, robot = FlowRobot(), FlowRobot(cap={joint: cap})
    assert _run(monkeypatch, plan, healthy, "--no-step", "--i-have-run-this-before") == 0
    assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 0
    assert robot.t >= healthy.t                           # never faster; slower where the lag would cost at a corner
    assert _true_use(robot, plan) < 1.0 and _sent_accel(robot) <= 3.0 * 1.02
    end = _end(plan)
    assert all(abs(robot.q[n] - end[n]) < 2e-3 for n in rp.COMMANDED)


@pytest.mark.parametrize("joint, at", [(R2, 3.3), (R4, 5.3), (L1, 11.3)])
def test_a_joint_that_stops_aborts_by_name_and_the_arms_brake_along_the_path(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, joint: str, at: float) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot(stall={joint: at})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 2
    text = caplog.text
    assert ("left the planned path" in text or "frozen (or no joint moves)" in text or "do not come to rest" in text)
    assert "on the way to" in text or "do not come to rest" in text
    assert rs.NEXT in text and "No further joint target is sent" in text
    assert _true_use(robot, plan) < 1.0                   # stopped inside the plan's bound
    assert "HOLD" not in "".join(robot.log)
    if "braked along the planned path" in text:
        assert [e for e in robot.log if e.startswith("g2_scoop")][-1] == "g2_scoop:brake"
    robot.advance(1.0)
    assert max(abs(a - b) for a, b in zip(robot.trace[-1], robot.trace[-200])) < 1e-6      # at rest afterwards


def test_readings_that_stop_changing_in_a_run_abort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    caplog: pytest.LogCaptureFixture) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot(fault=dict(kind="frozen", when=lambda r: r.t > 4.0))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == 2
    assert "frozen" in caplog.text or "left the planned path" in caplog.text
    # the stale reading is where the arms WERE: no hold is sent there. The last request is the hold on the path
    _held_on_the_path(robot, plan, caplog.text)


def _held_on_the_path(robot: FlowRobot, plan: Path, text: str, off: float = 2e-3) -> None:
    """The one way out of a flowing run: nothing goes to the arms after the brake along the path (no hold at a
    reading, no planned move): the last target the run sent, which is on the planned path, stands; the message
    says so and how far the reading is from it; and the true joints come to rest there, inside the bound."""
    assert "HOLD" not in "".join(robot.log)
    assert tuple(robot.target[n] for n in rp.COMMANDED) == robot.servo_sent[-1][2]
    assert "No further joint target is sent" in text and "the last target of the stream, which is on the checked path" in text
    assert "measured now" not in text and "rad from that target (idx" in text and "hardware E-STOP" in text
    assert min(line.dev(robot.servo_sent[-1][2])[0] for line in _lines(plan)) < 0.25
    n = len(robot.servo_sent)
    robot.advance(3.0)
    assert len(robot.servo_sent) == n
    assert max(abs(robot.q[n] - robot.target[n]) for n in rp.COMMANDED) < off and _true_use(robot, plan) < rs.ABORT_SHARE


def test_an_abort_with_healthy_readings_holds_on_the_path_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              caplog: pytest.LogCaptureFixture) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    _interrupt(monkeypatch, _in_corner(3))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 130
    assert "braked along the planned path" in caplog.text
    _held_on_the_path(robot, plan, caplog.text)


def test_frozen_readings_then_late_requests_abort_at_rest_and_hold_on_the_path(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """The time scale is 0 when the abort comes (the late targets put it there), so nothing is braked; the stale
    reading is far behind the true joints, and nothing is sent at it."""
    plan = _flow_doc(tmp_path)
    robot = FlowRobot(late={n: 0.08 for n in range(300, 303)})
    robot.fault = dict(kind="frozen", when=lambda r: r.n_sent >= 292)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 2
    assert "3 targets within 2 s came" in caplog.text and "braked along" not in caplog.text
    _held_on_the_path(robot, plan, caplog.text)


def test_readings_frozen_just_before_a_rest_are_named_and_the_hold_is_on_the_path(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    plan = _flow_doc(tmp_path)
    path = rs.load_scoop_plan(plan).flow
    seen = []

    def near_the_rest(r) -> bool:           # 0.2 s before the first run's target rests on DRIVE_TO_BIN
        seen.append(r.t)
        return r.t > 2.0 + path.t_arrive(1) - 0.2
    robot = FlowRobot(fault=dict(kind="frozen", when=near_the_rest))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 2
    assert "the joint states are frozen" in caplog.text and "do not come to rest" not in caplog.text
    _held_on_the_path(robot, plan, caplog.text)


def test_a_reading_that_lags_but_still_changes_is_not_held_either(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                  caplog: pytest.LogCaptureFixture) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    real = rs.FlowDriver._request

    def request(self, detail):           # from the middle of the back-off leg the joint states are 0.4 s old
        if _mid_leg(5)(self):
            robot.read_lag = 0.4
        return real(self, detail)
    monkeypatch.setattr(rs.FlowDriver, "_request", request)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 2
    assert robot.read_lag == 0.4
    _held_on_the_path(robot, plan, caplog.text)


@pytest.mark.parametrize("where", ["a rest", "a hold", "between two runs"])
def test_every_other_way_out_of_a_flowing_run_holds_on_the_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                caplog: pytest.LogCaptureFixture, where: str) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    if where == "a rest":                    # Ctrl-C while the target rests on a waypoint and the joints settle
        real, n = rs.FlowDriver._request, []

        def request(self, detail):
            n.append(detail)
            if "[rest]" in detail and "HOVER" not in detail and sum("[rest]" in d for d in n) > 3 and len(n) > 800:
                raise KeyboardInterrupt
            return real(self, detail)
        monkeypatch.setattr(rs.FlowDriver, "_request", request)
    elif where == "a hold":                  # in the rest the plan asks for at the end of the tip
        def rest(self, step):
            raise KeyboardInterrupt
        monkeypatch.setattr(rs.ScoopG2, "rest", rest)
    else:                                    # after the first run, before the next is sent
        real_ok, calls = rs.ScoopG2.check_ok, []

        def check_ok(self):
            calls.append(1)
            if robot.flow_sent:
                raise rp.Abort("the robot reports a fault")
            return real_ok(self)
        monkeypatch.setattr(rs.ScoopG2, "check_ok", check_ok)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") in (2, 130)
    assert robot.flow_sent and "braked along" not in caplog.text
    _held_on_the_path(robot, plan, caplog.text)


def test_before_the_first_flowing_request_an_abort_leaves_the_arms_on_the_first_posture(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """The joints were brought onto the first posture by the short stream; nothing of the run has been sent."""
    plan, robot = _flow_doc(tmp_path), FlowRobot()

    def check_ok(self):
        if robot.servo_sent:
            raise rp.Abort("the robot reports a fault")
    monkeypatch.setattr(rs.ScoopG2, "check_ok", check_ok)
    _on_start(robot, plan)
    robot.put(**{R1: robot.q[R1] + 0.004})    # off the first posture: the joints are brought onto it
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before", start=False) == 2
    assert robot.servo_sent and not robot.flow_sent and "No further joint target is sent" in caplog.text
    assert robot.servo_sent[-1][2] == rs.load_scoop_plan(plan).segs[0].qa


@pytest.mark.parametrize("late, code", [
    ({n: 0.08 for n in range(300, 303)}, 2),             # three in a row
    ({300: 0.08, 350: 0.03, 420: 0.05}, 2),              # three within 2 s
    ({300: 0.08, 301: 0.08}, 0),                         # two: accepted
    ({200: 0.03, 320: 0.03, 440: 0.03, 560: 0.03}, 0),   # any three of these span more than 2 s
])
def test_late_requests_are_counted_as_they_come(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                caplog: pytest.LogCaptureFixture, late: dict, code: int) -> None:
    """Three late targets within SERVO_LATE_SPAN abort a flowing run too, across its moves and corners; the target
    is at rest then (the late target put it there), so nothing is braked."""
    plan, robot = _flow_doc(tmp_path), FlowRobot(late=late)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == code
    assert ("3 targets within 2 s came more than 25 ms after the one before" in caplog.text) == (code == 2)
    if code:
        assert "braked along" not in caplog.text
        _held_on_the_path(robot, plan, caplog.text)


def test_no_local_path_and_no_missing_test_file_is_named_in_the_runner_files() -> None:
    here = Path(__file__).parent
    for f in sorted(here.glob("*.py")):
        text = f.read_text()
        assert ".cache/" + "g2-chief" not in text and "/Us" + "ers/" not in text, f.name
        for name in set(re.findall(r"\btest_\w+\.py\b", text)):
            assert (here / name).exists() or (here.parent / name).exists(), f"{f.name} names {name}"


def test_the_stored_plan_tests_skip_with_the_reason_when_the_folder_is_not_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys.modules[__name__], "STORED", [])
    with pytest.raises(pytest.skip.Exception, match="set G2_FLOW_PLANS"):
        _stored("scoop_flow_revf2_a_bin30_flange.json")


@pytest.mark.parametrize("kind", ["nan", "missing", "raise"])
def test_a_bad_joint_reading_in_a_run_brakes_without_readings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              caplog: pytest.LogCaptureFixture, kind: str) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot(fault=dict(kind=kind, joint=R1, when=lambda r: r.t > 3.5))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == 2
    assert "braked along the planned path" in caplog.text and "A new joint reading could not be had" in caplog.text
    _held_on_the_path(robot, plan, caplog.text)
    assert robot.log.count("cancel") == 1 and _true_use(robot, plan) < rs.ABORT_SHARE
    assert _sent_accel(robot) <= 3.0 * 1.02 and _accel(robot) <= 3.0 * 1.25


def test_slow_joint_state_reads_stop_a_flowing_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                   caplog: pytest.LogCaptureFixture) -> None:
    ok = FlowRobot(read_cost=0.005)                         # 5 ms per read: a target every 10 ms still
    assert _run(monkeypatch, _flow_doc(tmp_path), ok, "--until", "HOVER") == 0
    plan, robot = _flow_doc(tmp_path), FlowRobot(read_cost=0.08)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == 2
    assert ("targets within 2 s came more than" in caplog.text or "too slowly to watch" in caplog.text) and robot.t < 20.0


# ---- 6. requests that are late or lost --------------------------------------------------------------------------
def test_one_lost_request_leaves_the_arms_a_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot(lose=(60, 200, 201 + 40, 500))
    assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 0
    assert sum(e.startswith("lost:") for e in robot.log) == 4 and _true_use(robot, plan) < rs.ABORT_SHARE


@pytest.mark.parametrize("late", [0.008, 0.015, 0.03, 0.1, 0.4])
def test_a_late_request_stretches_the_motion_and_never_sends_the_arms_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                         caplog: pytest.LogCaptureFixture, late: float) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot(late={80: late, 300: late})
    with caplog.at_level("WARNING", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--until", "HOVER") == 0
    assert ("starts again from rest on the last target" in caplog.text) == (late >= 0.03)
    r2 = rp.COMMANDED.index(R2)                              # R2 only falls in this run: its targets never rise
    targets = [p[r2] for _, _, p in robot.flow_sent]
    assert all(b <= a + 1e-9 for a, b in zip(targets, targets[1:]))
    assert _true_use(robot, plan) < rs.ABORT_SHARE and _sent_accel(robot) <= 3.0 * 1.02


# ---- 7. the chassis ---------------------------------------------------------------------------------------------
def _legs_stay_in_their_move(robot: FlowRobot, plan: Path) -> float:
    """While a chassis leg ran, the joints were inside the bound of that leg's own move: arms and chassis were only
    ever combined inside one move. Returns the largest use."""
    lines, drives = _lines(plan), [k for k, sg in enumerate(rs.load_scoop_plan(plan).segs) if sg.kind != "arm"]
    worst = 0.0
    for n, postures in robot.during.items():
        worst = max(worst, max(lines[drives[n]].dev(q)[0] for q in postures[::5]))
    return worst


@pytest.mark.parametrize("chassis", [1.0, 0.5, 0.2, 3.0])
def test_mixed_mode_the_arms_pass_the_end_of_a_leg_only_when_it_has_finished(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                           chassis: float) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot(chassis=chassis)
    assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 0
    assert len(robot.during) == 5 and _legs_stay_in_their_move(robot, plan) < rs.ABORT_SHARE
    assert _sent_accel(robot) <= 3.0 * 1.02 and _accel(robot) <= 3.0 * 1.25
    end = _end(plan)
    assert all(abs(robot.q[n] - end[n]) < 2e-3 for n in rp.COMMANDED)


def test_a_slow_chassis_makes_the_arms_wait_at_the_end_of_its_leg_on_the_path(tmp_path: Path,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _flow_doc(tmp_path)
    fast, slow = FlowRobot(chassis=3.0), FlowRobot(chassis=0.2)
    assert _run(monkeypatch, plan, fast, "--no-step", "--i-have-run-this-before") == 0
    assert _run(monkeypatch, plan, slow, "--no-step", "--i-have-run-this-before") == 0
    assert slow.t > fast.t + 5.0
    # when BACK_OFF (the second leg) finished, the arms stood on the path at the end of that move, not beyond
    seg = rs.load_scoop_plan(plan).segs[5]
    t, q = slow.legs_done_at[1]
    dev, u = rs.Line(seg.qa, seg.qb, seg.rows).dev(q)
    assert dev < 0.3 and u > 0.97


def test_a_chassis_that_never_finishes_ends_the_run_with_the_arms_at_rest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                         caplog: pytest.LogCaptureFixture) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot(chassis=0.0)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == 2
    assert "did not finish" in caplog.text and "cancel" in robot.log
    assert _legs_stay_in_their_move(robot, plan) < rs.ABORT_SHARE


def test_a_failed_chassis_task_aborts_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              caplog: pytest.LogCaptureFixture) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    _install(monkeypatch, robot, Operator(place="84 60 0"))
    pnc = FlowPnc(robot)
    real = pnc.get_task_state

    def failing():
        st = real()
        return types.SimpleNamespace(id=st.id, state=rp.TASK_FAIL if robot.t > 3.0 and st.state == RUNNING else st.state, type=3)

    pnc.get_task_state = failing
    sys.modules["agibot_gdk"].Pnc = lambda: pnc
    _on_start(robot, plan)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert rs.main(["--plan", str(plan), "--execute", "--control-mode", str(SERVO_MODE), "--scoops", "A", "--camera",
                        "none", "--speed", "0.5", "--replay-report", str(_flow_report(plan))]) == 2
    assert "relative_move ended with task state" in caplog.text and "braked along the planned path" in caplog.text


# ---- 8. the pose of a stop --------------------------------------------------------------------------------------
def test_mixed_mode_a_station_the_operator_does_not_confirm_ends_the_run_before_the_dig(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, operator=Operator(pose="no, 5 cm off")) == 2
    assert "at the check of the chassis stop" in caplog.text and rs.POSE_PHRASE in caplog.text
    assert not any("HOVER" in d for _, d, _ in robot.flow_sent) and "dig" not in robot.operator.asked


@pytest.mark.parametrize("error", [(0.04, 0.0, 0.0), (0.0, 0.0, math.radians(2.5))])
def test_mixed_mode_with_a_pose_call_a_station_outside_the_accepted_error_stops_and_asks(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, error: tuple) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot(pose_error=error)
    with caplog.at_level("WARNING", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--pose-call", "Slam.get_pose", operator=Operator(recheck="leave it")) == 2
    assert "OUTSIDE the accepted" in caplog.text and "recheck" in robot.operator.asked
    assert not any("HOVER" in d for _, d, _ in robot.flow_sent) and "pose" not in robot.operator.asked
    _held_on_the_path(robot, plan, caplog.text)          # the way out at a pose check


def test_mixed_mode_with_a_pose_call_a_leg_end_between_the_stations_is_read_too(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """BACK_OFF ends between the stations: nobody is asked there, but a pose source is read, and a stop outside the
    accepted error (here a smaller one for that stop) aborts the run."""
    plan = _flow_doc(tmp_path, stop={5: (0.005, 0.5)})
    robot = FlowRobot(pose_error=(0.004, 0.0, 0.0))            # per leg: inside at the bin, 8 mm after the second leg
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--pose-call", "Slam.get_pose", "--no-step", "--i-have-run-this-before") == 2
    assert "off the plan after BACK_OFF" in caplog.text
    assert not any(e.startswith("drive:+0.000,+0.000,+90.0") for e in robot.log)        # the next leg was not sent


def test_full_flow_does_not_rest_at_the_stations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot(chassis=1.5)
    assert _run(monkeypatch, plan, robot, "--flow", "full", "--pose-call", "Slam.get_pose") == 0
    # the start offset for the pose source; DIG before the only run that reaches the tip; nobody confirms a pose
    assert robot.operator.asked == ["place", "offset", "bin", "estop", "reloc", "dig", "enter"]
    assert len([e for e in robot.log if e.startswith("drive")]) == 5 and "cancel" not in robot.log
    assert _true_use(robot, plan) < rs.ABORT_SHARE and _sent_accel(robot) <= 3.0 * 1.02 and _accel(robot) <= 3.0 * 1.25
    end = _end(plan)
    assert all(abs(robot.q[n] - end[n]) < 2e-3 for n in rp.COMMANDED)


@pytest.mark.parametrize("error", [(0.04, 0.0, 0.0), (0.0, 0.035, 0.0)])
def test_full_flow_a_station_outside_the_accepted_error_stops_the_arms_before_the_dig(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, error: tuple) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot(pose_error=error)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--flow", "full", "--pose-call", "Slam.get_pose") == 2
    assert ("off the plan after DRIVE_TO_BIN" in caplog.text or "beside the line of its leg" in caplog.text
            or "apart" in caplog.text)
    r4 = rp.COMMANDED.index(R4)                              # HOVER is the first move of R4: the arms never began it
    assert max(abs(q[r4]) for q in robot.trace) < 0.01
    robot.advance(1.0)
    assert max(abs(a - b) for a, b in zip(robot.trace[-1], robot.trace[-200])) < 1e-6


def test_full_flow_a_chassis_that_lags_slows_the_arms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _flow_doc(tmp_path)
    fast, slow = FlowRobot(chassis=1.5), FlowRobot(chassis=0.6)
    assert _run(monkeypatch, plan, fast, "--flow", "full", "--pose-call", "Slam.get_pose", "--until", "LEVEL") == 0
    assert _run(monkeypatch, plan, slow, "--flow", "full", "--pose-call", "Slam.get_pose", "--until", "LEVEL") == 0
    assert slow.t > fast.t + 1.0 and _true_use(slow, plan) < rs.ABORT_SHARE and _sent_accel(slow) <= 3.0 * 1.02


def test_full_flow_arms_and_chassis_too_far_apart_abort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                        caplog: pytest.LogCaptureFixture) -> None:
    """The limit itself, a backstop: with the wait at a leg end and the slowing for a chassis that is behind both
    taken away, the arms run on past the end of a leg the chassis has not finished, and the run ends at
    FLOW_LAG_ABORT of the lag the plan was checked for."""
    monkeypatch.setattr(rs, "FLOW_LAG_SLOW", 50.0)
    monkeypatch.setattr(rs, "FLOW_LAG_STOP", 100.0)
    monkeypatch.setattr(rs.FlowDriver, "_may_pass", lambda self, k: True)
    plan, robot = _flow_doc(tmp_path), FlowRobot(chassis=0.4)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--flow", "full", "--pose-call", "Slam.get_pose") == 2
    assert "s of plan time apart across a waypoint" in caplog.text and "the chassis behind" in caplog.text
    assert "braked along the planned path" in caplog.text and "cancel" in robot.log


# ---- 9. an abort in the middle of a leg and in a rounded corner -------------------------------------------------
def _interrupt(monkeypatch: pytest.MonkeyPatch, when) -> None:
    """Ctrl-C at the first request for which when(driver) is true."""
    real = rs.FlowDriver._request
    fired = []

    def request(self, detail):
        if not fired and "brake" not in detail and when(self):
            fired.append(1)
            raise KeyboardInterrupt
        return real(self, detail)

    monkeypatch.setattr(rs.FlowDriver, "_request", request)


def _in_corner(k: int):
    return lambda d: abs(d.p.s_at(d.tau) - d.p.S[k]) < 0.3 * d.p.blend[k] and d.rate > 0.5


def _mid_leg(k: int):
    return lambda d: d.leg is not None and d.leg["d"] == k and d.leg["state"] == "running" and d.rate > 0.5 \
        and d.p.S[k] + 0.3 * d.p.len[k] < d.p.s_at(d.tau)


@pytest.mark.parametrize("where, leg", [(_in_corner(3), False), (_in_corner(4), False), (_mid_leg(0), True),
                                        (_mid_leg(5), True), (_mid_leg(6), True)])
def test_an_abort_in_motion_brakes_along_the_path_and_cancels_the_chassis(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, where, leg: bool) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot(chassis=3.0 if not leg else 1.0)
    _interrupt(monkeypatch, where)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 130
    assert "stopped by the operator (Ctrl-C)" in caplog.text and "braked along the planned path" in caplog.text
    assert robot.log.count("cancel") == 1 and (robot.cancelled_at is not None) == leg
    brakes = [(t, p) for t, d, p in robot.flow_sent if "brake" in d]
    assert len(brakes) >= 2 and [e for e in robot.log if e.startswith("g2_scoop")][-1] == "g2_scoop:brake"
    # the brake targets are on the planned path: inside the corner's own share of the nearest lines
    lines = _lines(plan)
    assert max(min(line.dev(p)[0] for line in lines) for _, p in brakes) < 0.25
    # the steps of the target shrink to nothing, inside the acceleration limit; a leg under way is cancelled first
    steps = [max(abs(a - b) for a, b in zip(p0, p1)) for (_, p0), (_, p1) in zip(brakes, brakes[1:])]
    assert steps[-1] < 1e-3 and _sent_accel(robot) <= 3.0 * 1.02 and _accel(robot) <= 3.0 * 1.25
    first_brake = next(i for i, e in enumerate(robot.log) if "brake" in e)
    assert (robot.log.index("cancel") < first_brake) == leg and (leg or robot.log[-1] == "cancel")
    _held_on_the_path(robot, plan, caplog.text)


def test_an_abort_while_braking_to_a_leg_end_does_not_pass_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The chassis is slow, so the arms are braking to the end of BACK_OFF; Ctrl-C then: the command still stops
    before that waypoint."""
    plan, robot = _flow_doc(tmp_path), FlowRobot(chassis=0.3)
    seen = {}

    def when(d) -> bool:
        seen["d"] = d
        return d.leg is not None and d.leg["d"] == 6 and 0.2 < d.rate < 0.9 and d.p.S[7] - d.p.s_at(d.tau) < 0.1

    _interrupt(monkeypatch, when)
    assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 130
    d = seen["d"]
    assert d.p.s_at(d.tau) <= d.p.S[7] + 1e-9 and d.rate == 0.0
    assert _legs_stay_in_their_move(robot, plan) < rs.ABORT_SHARE


# ---- 10. time scaling and the acceleration limits, on the stream ------------------------------------------------
@pytest.mark.parametrize("kw, extra", [
    (dict(), ()), (dict(chassis=0.3), ()), (dict(cap={R1: 0.3}), ()), (dict(late={100: 0.03, 400: 0.03}), ()),
    (dict(chassis=0.7), ("--flow", "full", "--pose-call", "Slam.get_pose")), (dict(steady=0.002), ())])
def test_every_change_of_the_time_scale_stays_inside_the_acceleration_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                            kw: dict, extra: tuple) -> None:
    plan, robot = _flow_doc(tmp_path, rows={k: TIGHT for k in range(11)}), FlowRobot(**kw)
    assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before", *extra) == 0
    assert _sent_accel(robot) <= 3.0 * 1.02 and robot.peak_speed <= 0.5 * (1 + 1e-6)
    # the joints themselves: not where the fake joint is the one that cannot follow, and not after a late target,
    # where the arm has stopped on the last target by itself (the interface's own stop, outside any limit of ours)
    assert "cap" in kw or "late" in kw or _accel(robot) <= 3.0 * 1.25


# ---- 11. tight moves are named before the start -----------------------------------------------------------------
UNDER = [_row(R1=70.0, R2=70.0, R4=70.0, L1=70.0, B5=70.0)]        # 3 mrad on every joint uses more than 1


def test_a_move_whose_bound_is_under_the_steady_error_is_refused_by_name_before_the_start(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    plan, robot = _flow_doc(tmp_path, rows={0: UNDER}), FlowRobot()
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == 2
        assert "CARRY -> DRIVE_TO_BIN" in caplog.text and "refused before the start" in caplog.text
        assert robot.log == [] and robot.operator.asked == []
        caplog.clear()
        assert rs.main(["--plan", str(plan)]) == 0                  # the dry run names it
        assert "CARRY -> DRIVE_TO_BIN" in caplog.text and "UNDER the steady error: refused on --execute" in caplog.text
    caplog.clear()                                 # a window without that move is not refused for it
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, FlowRobot(), "--from", "HOVER", "--until", "DUMP_L", start=False) == 2
    assert "refused before the start" not in caplog.text and "not on the posture where" in caplog.text


def test_the_error_measured_at_rest_names_the_move_it_would_stop_in_before_anything_flows(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """The first move is loose, PLUNGE -> PUSH is tight: with 4 mrad on the joints the run would abort there, in
    the bin. It is refused at the start, by name."""
    tight = [_row(R1=40.0, R2=40.0, R4=40.0, L1=40.0, B5=40.0)]
    plan, robot = _flow_doc(tmp_path, rows={4: tight}), FlowRobot(steady=0.004)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == 2
    assert "measured at rest on the first posture" in caplog.text and "PUSH -> CLEAR" in caplog.text
    assert not robot.flow_sent and not any(e.startswith("drive") for e in robot.log)
    ok = FlowRobot(steady=0.001)
    assert _run(monkeypatch, plan, ok, "--no-step", "--i-have-run-this-before") == 0


@pytest.mark.parametrize("steady", [0.002, -0.002, {R1: 0.005}, {B5: -0.005}])
def test_a_steady_error_inside_the_bound_runs_the_cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, steady) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot(steady=steady)
    assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 0
    assert _true_use(robot, plan) < rs.ABORT_SHARE


# ---- 12. the gates of every scoop plan hold for a flowing one ---------------------------------------------------
@pytest.mark.parametrize("extra, why", [
    (("--scoops", "B"), "--scoops B is not what"), (("--camera", "flange"), "--camera flange is not what"),
    (("--speed", "0.6"), "above the runner's cap")])
def test_scoops_camera_and_speed_statements_hold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                 caplog: pytest.LogCaptureFixture, extra: tuple, why: str) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    _install(monkeypatch, robot, Operator())
    args = {"--scoops": "A", "--camera": "none", "--speed": "0.5", extra[0]: extra[1]}
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert rs.main(["--plan", str(plan), "--execute", "--control-mode", str(SERVO_MODE), "--replay-report",
                        str(_flow_report(plan)), *[x for kv in args.items() for x in kv]]) == 2
    assert why in caplog.text and robot.log == []


@pytest.mark.parametrize("reply, why", [(dict(place="84 60 90"), "START PLACE"), (dict(bin="yes"), rs.BIN_PHRASE),
                                        (dict(estop="ok"), rp.ESTOP_PHRASE), (dict(reloc="yes"), "RELOCALIZED"),
                                        (dict(dig="go"), rs.DIG_PHRASE)])
def test_the_operators_statements_hold(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
                                       reply: dict, why: str) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, operator=Operator(**reply)) == 2
    assert why in caplog.text
    assert not any("HOVER" in d or "PLUNGE" in d for _, d, _ in robot.flow_sent)      # nothing went into the bin
    if "dig" not in reply:
        assert robot.log == []


def test_no_step_still_asks_for_the_dig_and_the_pose(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 0
    assert robot.operator.asked == ["place", "bin", "estop", "reloc", "pose", "dig", "pose", "pose"]


def test_a_flange_flow_keeps_the_wrist_bound(tmp_path: Path) -> None:
    def edit(d: dict) -> None:
        d.update(camera="flange", camera_plate_m=0.01)
        d["waypoints"][3]["joints"]["idx67_arm_r_joint7"] = math.radians(75.0)

    with pytest.raises((rp.Abort, ValueError), match="wrist roll|nothing moves|inside chassis leg"):
        rs.load_scoop_plan(_flow_doc(tmp_path, edit=edit))


def test_not_on_the_first_posture_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             caplog: pytest.LogCaptureFixture) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, start=False) == 2
    assert "not on the posture where" in caplog.text and robot.log == []


# ---- 13. plans driven move by move are not touched --------------------------------------------------------------
def test_a_plan_driven_move_by_move_is_not_held_back_by_the_questions_of_flowing_plans(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """Both kinds of plan are driven by the same stream, and each has its own questions: a plan driven move by
    move waits for those about the servo interface only; a flowing plan for both lists."""
    from test_run_scoop_gdk import _doc, _run as run_stop_and_go

    def never(*a, **k):
        raise AssertionError("code for flowing plans on a plan without timing.flow")

    for name in ("flow_run", "flow_gate", "flow_pose_gate", "flow_dry_run", "refuse_under_steady", "steady_screen"):
        monkeypatch.setattr(rs, name, never)
    plan = _doc(tmp_path)
    assert rs.load_scoop_plan(plan).flow is None and rs.FLOW_ANSWERED == frozenset()
    assert rs.main(["--plan", str(plan), "--scoops", "A"]) == 0
    robot = SimRobot()
    assert run_stop_and_go(monkeypatch, plan, robot, "--until", "HOVER") == 0
    assert robot.sent("UNFOLD~1") and robot.sent("DRIVE_TO_BIN")
    monkeypatch.undo()
    flow, robot = _flow_doc(tmp_path), FlowRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):       # a flowing plan with only its own questions answered
        assert _run(monkeypatch, flow, robot, servo_answered=False) == 2
    assert "no plan is driven on a robot by this runner yet" in caplog.text and robot.log == [] and robot.operator.asked == []


# ---- 14. the stored plans of the real cycle ---------------------------------------------------------------------
def _stored(name: str) -> Path:
    """A stored plan by its file name: the first of the folders in G2_FLOW_PLANS that has it."""
    if not STORED:
        pytest.skip(NO_STORED)
    found = next((d / name for d in STORED if (d / name).exists()), None)
    if found is None:
        pytest.skip(f"{name} is not in G2_FLOW_PLANS ({', '.join(map(str, STORED))})")
    return found


@pytest.mark.parametrize("name", ["scoop_prep_revf2_a_flange.json"])
def test_the_stored_preparation_plan_is_driven_move_by_move(name: str, caplog: pytest.LogCaptureFixture) -> None:
    plan = _stored(name)
    loaded = rs.load_scoop_plan(plan)
    assert loaded.flow is None and all(s.speed > 0 or s.legs for s in rs.plan_steps(loaded, 0.15))
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert rs.main(["--plan", str(plan), "--scoops", "A", "--camera", "flange", "--replay-report",
                        str(plan.with_name(f"replay_report_{plan.stem}.json"))]) == 0
    assert "FLOWING" not in caplog.text and "Every arm move is a stream of in-step targets" in caplog.text


def test_the_stored_bin_30_cycle_runs_in_mixed_mode_on_the_fake_robot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                      caplog: pytest.LogCaptureFixture) -> None:
    plan = _stored("scoop_flow_revf2_a_bin30_flange.json")
    report = plan.with_name(f"replay_report_{plan.stem}.json")
    assert rs.main(["--plan", str(plan), "--scoops", "A", "--camera", "flange", "--replay-report", str(report)]) == 0
    robot = FlowRobot()
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--replay-report", str(report), "--accept-assumed-layout", "--no-step",
                    "--i-have-run-this-before", camera="flange", place="85 60 0") == 0
    assert robot.operator.asked == ["place", "bin", "estop", "reloc", "pose", "dig", "pose", "pose", "pose"]
    assert len([e for e in robot.log if e.startswith("drive")]) == 9 and robot.peak_speed <= 0.5 * (1 + 1e-6)
    assert _sent_accel(robot) <= 3.0 * 1.02 and _accel(robot) <= 3.0 * 1.25 and _legs_stay_in_their_move(robot, plan) < rs.ABORT_SHARE
    end = _end(plan)
    assert all(abs(robot.q[n] - end[n]) < 2e-3 for n in rp.COMMANDED)


def test_the_stored_bin_48_cycle_is_refused_by_the_name_of_its_tight_move(monkeypatch: pytest.MonkeyPatch,
                                                                         caplog: pytest.LogCaptureFixture) -> None:
    """The EARLIER bin 48 plan (straight lines beside the bin wall), which has a move under the steady error. The
    present plan under the same file name has none: with a folder that holds that one the test is skipped."""
    plan = _stored("scoop_flow_revf2_a_bin48_flange.json")
    loaded = rs.load_scoop_plan(plan)
    if not any(t["under"] for t in rs.flow_tight(loaded, rs.flow_run(loaded, "mixed", 0.5, None, None, None))):
        pytest.skip(f"the bin 48 plan in G2_FLOW_PLANS has no move under the steady error (the present "
                    "plan): this test needs the earlier plan with the straight lines beside the bin wall")
    report = plan.with_name(f"replay_report_{plan.stem}.json")
    robot = FlowRobot()
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert rs.main(["--plan", str(plan), "--scoops", "A", "--camera", "flange", "--replay-report", str(report)]) == 0
        assert "CARRY -> DRIVE_TO_BIN" in caplog.text and "UNDER the steady error" in caplog.text
        caplog.clear()
        assert _run(monkeypatch, plan, robot, "--replay-report", str(report), "--accept-assumed-layout",
                    camera="flange", place="85 60 0") == 2
    assert "CARRY -> DRIVE_TO_BIN" in caplog.text and "refused before the start" in caplog.text
    assert robot.log == [] and robot.operator.asked == []


def test_execute_of_a_flowing_plan_needs_a_pose_call_in_mixed_mode_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                       caplog: pytest.LogCaptureFixture) -> None:
    """The leg ends inside a run are not rested on, so only a pose source can confirm them: without one --execute is
    refused before any call to the robot, even with every controller question answered. The dry run still works
    and says so; with --pose-call the run goes on."""
    assert rs.FLOW_UNREAD_STOPS is False                      # the module's own setting refuses
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before", unread=False) == 2
    assert "needs --pose-call" in caplog.text and "in --flow mixed too" in caplog.text
    assert robot.log == [] and robot.flow_sent == [] and robot.operator.asked == []
    caplog.clear()
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert rs.main(["--plan", str(plan), "--scoops", "A", "--camera", "none",
                        "--replay-report", str(_flow_report(plan))]) == 0
    assert "--execute would be refused for that alone" in caplog.text
    ok = FlowRobot()
    assert _run(monkeypatch, plan, ok, "--pose-call", "Slam.get_pose", "--no-step", "--i-have-run-this-before",
                unread=False) == 0


# ---- 10. the recorded requests of the stored plans ---------------------------------------------------------------
def _moving_leg(d) -> bool:
    return d.leg is not None and d.leg["state"] == "running" and d.rate > 0.5 * d.fr.rate \
        and d.p.S[d.leg["d"]] + 0.02 * d.p.len[d.leg["d"]] < d.p.s_at(d.tau)


def _moving_corner(d) -> bool:
    s = d.p.s_at(d.tau)
    return d.rate > 0.5 * d.fr.rate and any(d.p.blend[k] > 0 and abs(s - d.p.S[k]) < 0.3 * d.p.blend[k]
                                            for k in range(2, d.p.n))


SCENES = {                  # name: (what the fake robot does, Ctrl-C when, exit code)
    "healthy": (dict(), None, 0),
    "chassis lags": (dict(chassis=0.7), None, 0),
    "late and lost requests": (dict(late={150: 0.1, 400: 0.03, 700: 0.25}, lose=(300, 301, 550)), None, 0),
    "abort in a leg": (dict(), _moving_leg, 130),
    "abort in a blend": (dict(), _moving_corner, 130),
}


@pytest.mark.parametrize("scene", list(SCENES))
@pytest.mark.parametrize("speed", ["0.05", "0.2", "0.5"])
@pytest.mark.parametrize("mode", ["mixed", "full"])
@pytest.mark.parametrize("name", ["bin30", "bin48"])
def test_the_requests_sent_for_a_stored_plan_keep_the_limits(name: str, mode: str, speed: str, scene: str,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """Judged by what was SENT, by send time: the targets' acceleration inside the plan's joint limit and no target
    faster than --speed; also through the brake to a leg end, an abort, and the restart after a late target. The
    window ends at the hopper (bounded in time)."""
    plan = _stored(f"scoop_flow_revf2_a_{name}_flange.json")
    kw, when, code = SCENES[scene]
    # bin 48: CARRY -> DRIVE_TO_BIN is refused for the steady error (tested above); this fake robot has none
    monkeypatch.setattr(rs, "refuse_under_steady", lambda *a: None)
    if when is not None:
        _interrupt(monkeypatch, when)
    robot = FlowRobot(**kw)
    extra = ("--flow", "full", "--pose-call", "Slam.get_pose", "--until", "LEVEL_L_PART") if mode == "full" \
        else ("--until", "DUMP_L")
    assert _run(monkeypatch, plan, robot, "--replay-report", str(plan.with_name(f"replay_report_{plan.stem}.json")),
                "--accept-assumed-layout", "--no-step", "--i-have-run-this-before", *extra, camera="flange",
                place="85 60 0", speed=speed) == code
    acc, spd = _sent(robot)
    assert len(robot.flow_sent) > 10 and robot.t < 600.0
    assert acc <= 3.0 * 1.02 and spd <= float(speed) * (1 + 1e-6)
    if when is not None:
        assert any("brake" in d for _, d, _ in robot.flow_sent)


# ---- 11. the abort moment swept -------------------------------------------------------------------------------------
def _brake_sweep(monkeypatch: pytest.MonkeyPatch, plan: Path, robot: FlowRobot, *extra: str, **kw) -> list[tuple]:
    """Drive the run once and note the state of the time law at every target; then, for every one of those
    moments, what the brake would send from there (FlowDriver._advance itself, the same steps as FlowDriver.brake
    on a robot that answers in time). Returns (plan time, time scale, largest joint acceleration of the targets
    over the brake, second differences that begin with the two targets sent before it)."""
    real, seen = rs.FlowDriver._request, []

    def request(self, detail):
        seen.append((self.p, self.tau, self.rate, list(self.caps), self.p.posture(self.p.s_at(self.tau)), time.monotonic()))
        return real(self, detail)
    every = kw.pop("every", 1)
    monkeypatch.setattr(rs.FlowDriver, "_request", request)
    assert _run(monkeypatch, plan, robot, *extra, **kw) == 0
    monkeypatch.setattr(rs.FlowDriver, "_request", real)
    out, P = [], rs.SERVO_PERIOD
    for i, ((_, _, _, _, q0, t0), (p, tau, rate, caps, q1, t1)) in enumerate(zip(seen, seen[1:])):
        if rate <= 0.0 or abs((t1 - t0) - P) > 1e-6 or i % every:
            continue
        law = types.SimpleNamespace(p=p, tau=tau, rate=rate)
        caps = caps or [p.brake_curve(p.duration, chassis=False)]
        a, b, worst = q0, q1, 0.0
        for _ in range(400):
            rs.FlowDriver._advance(law, P, None, caps)
            c = p.posture(p.s_at(law.tau))
            worst = max(worst, max(abs(x - 2 * y + z) for x, y, z in zip(a, b, c)) / P ** 2)
            a, b = b, c
            if law.rate <= 0.0 and a == b:
                break
        out.append((tau, rate, worst))
    return out


@pytest.mark.parametrize("mode", ["mixed", "full"])
def test_a_brake_from_any_moment_keeps_the_acceleration_limit(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every third request of the whole bin 30 cycle as the moment of an abort: the targets the brake would send
    from there, joined to the two sent before, stay inside the joint acceleration limit (3.22 before the time
    scale's range was taken at both ends of a step)."""
    plan = _stored("scoop_flow_revf2_a_bin30_flange.json")
    out = _brake_sweep(monkeypatch, plan, FlowRobot(), "--replay-report", str(plan.with_name(f"replay_report_{plan.stem}.json")),
                       "--accept-assumed-layout", "--no-step", "--i-have-run-this-before", "--flow", mode,
                       "--pose-call", "Slam.get_pose", camera="flange", place="85 60 0", every=3)
    assert len(out) > 500 and max(a for _, _, a in out) <= 3.0


def _at_time(name: str, dt: float, end: bool = False):
    """The first request at which the target is dt past the start (end=True: dt before the end) of the move `name`."""
    def when(d) -> bool:
        k = d.p.names.index(name)
        return d.rate > 0 and (d.tau >= d.p.t_arrive(k) - dt if end else d.tau >= d.p.t_leave(k - 1) + dt)
    return when


@pytest.mark.parametrize("mode, when", [("full", _at_time("DUMP_L", 0.04, end=True)), ("full", _at_time("BACK_OFF", 0.02)),
                                        ("mixed", _at_time("TURN~1", 0.1)), ("full", _at_time("TURN~1", 0.1))])
def test_the_first_request_of_a_brake_keeps_the_limit_at_the_three_moments_found(mode: str, when,
                                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """Real aborts on the fake robot at the moments the verification found above the limit: just before the rest
    on DUMP_L, at the start of BACK_OFF, in the dig."""
    plan = _stored("scoop_flow_revf2_a_bin30_flange.json")
    _interrupt(monkeypatch, when)
    robot = FlowRobot()
    assert _run(monkeypatch, plan, robot, "--replay-report", str(plan.with_name(f"replay_report_{plan.stem}.json")),
                "--accept-assumed-layout", "--no-step", "--i-have-run-this-before", "--flow", mode,
                "--pose-call", "Slam.get_pose", camera="flange", place="85 60 0") == 130
    acc, spd = _sent(robot)
    assert any("brake" in d for _, d, _ in robot.flow_sent) and acc <= 3.0 * 1.005 and spd <= 0.5 * (1 + 1e-6)


def test_a_chassis_cancel_that_raises_is_said_as_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                        caplog: pytest.LogCaptureFixture) -> None:
    """Message only: the requests are the same, but the abort must not say the chassis task was cancelled."""
    def cancel_task(self):
        self.robot.log.append("cancel")
        raise RuntimeError("PNC is not answering")
    monkeypatch.setattr(FlowPnc, "cancel_task", cancel_task)
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    _interrupt(monkeypatch, _mid_leg(0))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 130
    assert "The chassis cancel FAILED (RuntimeError: PNC is not answering; a second try" in caplog.text
    assert "hardware E-STOP now" in caplog.text
    assert "chassis task was cancelled" not in caplog.text and robot.log.count("cancel") == 2     # tried once more, at rest


# ---- 15. the torque guard and the status watch in a flowing run -------------------------------------------------
W6 = "idx66_arm_r_joint6"      # a wrist joint: rated 18 Nm, 3.6 Nm at rest on the fake robot


def _when_then(monkeypatch: pytest.MonkeyPatch, when, then) -> None:
    """Call then() at the first target for which when(driver) is true."""
    real, fired = rs.FlowDriver._request, []

    def request(self, detail):
        if not fired and "brake" not in detail and when(self):
            fired.append(1)
            then()
        return real(self, detail)
    monkeypatch.setattr(rs.FlowDriver, "_request", request)


@pytest.mark.parametrize("where, leg", [(_in_corner(3), False), (_in_corner(4), False), (_mid_leg(0), True), (_mid_leg(6), True)])
def test_a_torque_trip_in_a_flowing_run_brakes_along_the_path_and_cancels_the_leg(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, where, leg: bool) -> None:
    """In a rounded corner in the dig, and in the middle of a chassis leg with the arms moving."""
    plan, robot = _flow_doc(tmp_path), FlowRobot(chassis=3.0 if not leg else 1.0)
    load = {}
    robot.torque = lambda r: load
    _when_then(monkeypatch, where, lambda: load.update({W6: 9.0}))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 2
    text = caplog.text
    assert f"TORQUE GUARD: {W6} at 12.6 Nm" in text and "braked along the planned path" in text
    assert "STILL ABOVE THE LIMIT at rest" in text and "press the hardware E-STOP" in text
    assert robot.log.count("cancel") == 1 and (robot.cancelled_at is not None) == leg
    brakes = [p for _, d, p in robot.flow_sent if "brake" in d]
    assert len(brakes) >= 2 and max(min(line.dev(p)[0] for line in _lines(plan)) for p in brakes) < 0.25
    assert _sent_accel(robot) <= 3.0 * 1.02 and _accel(robot) <= 3.0 * 1.25
    # two samples above the limit and the next slot: the first brake target within 30 ms of the first high reading
    t_high = next(t for t, e in robot.efforts if e[W6] > 11.7)
    assert next(t for t, d, _ in robot.flow_sent if "brake" in d) - t_high <= 0.03 + 1e-9
    _held_on_the_path(robot, plan, text)


def test_a_scoop_that_jams_in_the_dig_of_a_flowing_run_trips_the_guard_inside_the_bound(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot()

    def jam() -> None:
        robot.cap[R1], robot.stiff[R1] = 0.0, 8000.0
    _when_then(monkeypatch, lambda d: d.p.s_at(d.tau) > d.p.S[3] + 0.3 * d.p.len[3], jam)       # in PLUNGE -> PUSH
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 2
    assert f"TORQUE GUARD: {R1}" in caplog.text and "left the planned path" not in caplog.text
    assert "braked along the planned path" in caplog.text and "STILL ABOVE THE LIMIT at rest" in caplog.text
    assert _true_use(robot, plan) < 0.5 and not any(e.startswith("drive:-0.4") for e in robot.log)
    n = len(robot.servo_sent)
    robot.advance(2.0)                               # no way back out: nothing more is sent
    assert len(robot.servo_sent) == n and "HOLD" not in "".join(robot.log)


@pytest.mark.parametrize("status, said", [((17, "arm overload", SERVO_MODE), "error 17: arm overload"),
                                          ((0, "", 1), "mode changed to 1 (the run began in 5)")])
def test_a_motion_control_error_in_a_flowing_run_brakes_along_the_path(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, status: tuple, said: str) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    now = {"status": (0, "", SERVO_MODE)}
    robot.status = lambda r: now["status"]
    _when_then(monkeypatch, _mid_leg(5), lambda: now.update(status=status))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 2
    assert said in caplog.text and "braked along the planned path" in caplog.text and robot.cancelled_at is not None
    assert _sent_accel(robot) <= 3.0 * 1.02
    _held_on_the_path(robot, plan, caplog.text)


# ---- 16. every stored plan, both kinds, as a stream --------------------------------------------------------------
PLANS = ["scoop_flow_rests_revf2_a_bin30_flange.json", "scoop_flow_rests_revf2_a_bin48_flange.json",
         "scoop_flow_rests_inside_revf2_a_bin48_flange.json", "scoop_prep_revf2_a_bin48_flange.json",
         "scoop_plan_revf2_a_bin30_flange_trim_dig45_100_180_pruned.json"]


def _stored_run(monkeypatch: pytest.MonkeyPatch, name: str, robot: FlowRobot, *extra: str, speed: str = "0.5"):
    plan = _stored(name)
    loaded = rs.load_scoop_plan(plan)
    monkeypatch.setattr(rs, "refuse_under_steady", lambda *a: None)      # this fake robot has no steady error
    code = _run(monkeypatch, plan, robot, "--replay-report", str(plan.with_name(f"replay_report_{plan.stem}.json")),
                "--accept-assumed-layout", "--no-step", "--i-have-run-this-before", *extra, camera=loaded.camera,
                place=" ".join(f"{v:g}" for v in loaded.start_in), speed=speed)
    return code, plan, loaded


def _limit(loaded) -> float:
    return loaded.flow.limits["joint_a"] if loaded.flow is not None else rs.STEP_ACCEL


@pytest.mark.parametrize("speed", ["0.05", "0.2", "0.5"])
@pytest.mark.parametrize("name", PLANS)
def test_the_targets_sent_for_every_stored_plan_keep_speed_and_acceleration(name: str, speed: str,
                                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole plan on the fake robot: by the time each target was SENT, no joint faster than --speed and no
    joint acceleration above the plan's limit; the run ends on the plan's last posture with nothing cancelled."""
    robot = FlowRobot()
    code, plan, loaded = _stored_run(monkeypatch, name, robot, speed=speed)
    assert code == 0 and "cancel" not in robot.log and "g2_scoop:brake" not in robot.log
    acc, spd = _sent(robot)
    assert spd <= float(speed) * (1 + 1e-6) and acc <= _limit(loaded) * 1.02 and len(robot.servo_sent) > 1000
    end = _end(plan)
    assert all(abs(robot.q[n] - end[n]) < 2e-3 for n in rp.COMMANDED)
    gaps = [b[0] - a[0] for a, b in zip(robot.servo_sent, robot.servo_sent[1:])]
    assert min(gaps) >= rs.SERVO_PERIOD - 1e-9                       # never two targets in a burst


@pytest.mark.parametrize("speed", ["0.2", "0.5"])
@pytest.mark.parametrize("name", PLANS)
def test_with_jitter_a_late_and_a_lost_target_the_stored_plans_keep_the_limits(name: str, speed: str,
                                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """Reads that take 0 to 5 ms and every eighth one 12 ms (a slot lost now and then: targets 5 to 22 ms apart),
    targets that block 30 and 100 ms (far apart), and lost ones."""
    robot = FlowRobot(read_cost=_now_and_then(11, 0.012), late={400: 0.03, 1500: 0.1, 2600: 0.03}, lose=(700, 701, 2000))
    code, plan, loaded = _stored_run(monkeypatch, name, robot, speed=speed)
    acc, spd = _sent(robot)
    assert code == 0 and spd <= float(speed) * (1 + 1e-6) and acc <= _limit(loaded) * 1.02
    gaps = [b[0] - a[0] for a, b in zip(robot.servo_sent, robot.servo_sent[1:])]
    assert min(gaps) >= rs.SERVO_MIN_GAP - 1e-9 and sum(e.startswith("lost:") for e in robot.log) == 3


def _moving(d) -> bool:
    return d.rate > 0.5 * d.fr.rate and max(abs(v) for v, _, _ in d.p.rows(d.tau, False)) > 0.05


@pytest.mark.parametrize("name", PLANS)
def test_a_brake_from_any_moment_of_a_stored_plan_keeps_the_acceleration_limit(name: str,
                                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    """Every fifth target of the whole plan as the moment of an abort (at rest, in a leg, in a corner, in a ramp):
    the targets the brake would send from there, joined to the two sent before, stay inside the limit."""
    plan = _stored(name)
    loaded = rs.load_scoop_plan(plan)
    monkeypatch.setattr(rs, "refuse_under_steady", lambda *a: None)
    out = _brake_sweep(monkeypatch, plan, FlowRobot(), "--replay-report", str(plan.with_name(f"replay_report_{plan.stem}.json")),
                       "--accept-assumed-layout", "--no-step", "--i-have-run-this-before", camera=loaded.camera,
                       place=" ".join(f"{v:g}" for v in loaded.start_in), every=5)
    assert len(out) > 300 and max(a for _, _, a in out) <= _limit(loaded) * 1.001


@pytest.mark.parametrize("what", ["Ctrl-C", "torque"])
@pytest.mark.parametrize("nth", [1, 4, 7])
@pytest.mark.parametrize("name", PLANS)
def test_an_abort_or_a_torque_trip_in_a_stored_plan_stops_on_the_path(name: str, nth: int, what: str,
                                                                      monkeypatch: pytest.MonkeyPatch,
                                                                      caplog: pytest.LogCaptureFixture) -> None:
    """Real aborts on the fake robot while the arms move: in the nth run of the plan (a move, a leg, a corner)."""
    robot, load, runs = FlowRobot(), {}, []
    robot.torque = lambda r: load

    def when(d) -> bool:
        if not runs or runs[-1] != d.t_piece:
            runs.append(d.t_piece)
        return len(runs) >= nth and _moving(d) and d.tau - d.t_piece > 0.3

    if what == "Ctrl-C":
        _interrupt(monkeypatch, when)
    else:
        _when_then(monkeypatch, when, lambda: load.update({W6: 9.0}))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        code, plan, loaded = _stored_run(monkeypatch, name, robot)
    assert code == (130 if what == "Ctrl-C" else 2) and "braked along the planned path" in caplog.text
    assert ("TORQUE GUARD" in caplog.text) == (what == "torque") and robot.log.count("cancel") <= 1
    acc, spd = _sent(robot)
    assert acc <= _limit(loaded) * 1.02 and spd <= 0.5 * (1 + 1e-6)
    brakes = [p for _, d, p in robot.servo_sent if "brake" in d]
    assert len(brakes) >= 2 and max(min(line.dev(p)[0] for line in _lines(plan)) for p in brakes) < 0.3
    n = len(robot.servo_sent)
    robot.advance(2.0)
    assert len(robot.servo_sent) == n and max(abs(robot.q[k] - robot.target[k]) for k in rp.COMMANDED) < 2e-3


@pytest.mark.parametrize("name", PLANS)
def test_every_stored_plan_dry_runs_and_is_refused_on_execute(name: str, monkeypatch: pytest.MonkeyPatch,
                                                              caplog: pytest.LogCaptureFixture) -> None:
    plan = _stored(name)
    loaded = rs.load_scoop_plan(plan)
    report = str(plan.with_name(f"replay_report_{plan.stem}.json"))
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert rs.main(["--plan", str(plan), "--scoops", "A", "--camera", loaded.camera, "--replay-report", report]) == 0
    assert "Real execution of any plan: REFUSED" in caplog.text and "joint_servo_control" in caplog.text
    robot = FlowRobot()
    assert _run(monkeypatch, plan, robot, "--replay-report", report, "--accept-assumed-layout", "--pose-call", "Slam.get_pose",
                camera=loaded.camera, answered=False, servo_answered=False) == 2
    assert robot.log == [] and robot.operator.asked == [] and robot.efforts == []


# ---- 17. the wall clock -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("jump", [+1.0, -1.0])
@pytest.mark.parametrize("where", [_in_corner(3), _mid_leg(5)])
def test_a_jump_of_the_wall_clock_in_a_flowing_run_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                   caplog: pytest.LogCaptureFixture, where, jump: float) -> None:
    """An NTP correction of +/- 1 s in a rounded corner and in a chassis leg with the arms moving: the same targets
    at the same moments as without it."""
    plan, plain, robot = _flow_doc(tmp_path), FlowRobot(), FlowRobot()
    assert _run(monkeypatch, plan, plain, "--no-step", "--i-have-run-this-before") == 0
    _when_then(monkeypatch, where, lambda: setattr(robot, "wall", jump))
    with caplog.at_level("WARNING", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 0
    assert robot.wall == jump and robot.servo_sent == plain.servo_sent and robot.log == plain.log and robot.t == plain.t
    assert "starts again from rest" not in caplog.text



# ---- 18. the status thread, the pace of the stream, one frozen effort and the prompts, in a flowing run ----------
@pytest.mark.parametrize("cost", [0.010, 0.020, 0.050])
def test_a_status_call_of_any_length_never_delays_a_target_of_a_flowing_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                           cost: float) -> None:
    """The case that ran 388 s instead of 50 with a 20 ms status call inside the loop: the targets now leave exactly
    as with a call that takes no time."""
    plan, plain, robot = _flow_doc(tmp_path), FlowRobot(), FlowRobot()
    robot.status_cost = cost
    assert _run(monkeypatch, plan, plain, "--no-step", "--i-have-run-this-before") == 0
    assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 0
    same_stream(robot, plain)
    assert max(_gaps(robot)) <= rs.SERVO_PERIOD + 1e-9 and len(robot.status_reads) > 50


@pytest.mark.parametrize("cost", [0.7, math.inf])
@pytest.mark.parametrize("where", [_in_corner(3), _mid_leg(5)])
def test_a_status_call_that_hangs_in_a_flowing_run_aborts_and_is_braked_on_the_path(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, where, cost: float) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    slow = {}
    robot.status_cost = lambda r: slow.get("cost", 0.0)
    _when_then(monkeypatch, where, lambda: slow.update(cost=cost, at=robot.t))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 2
    assert "no new motion control status for 0.6" in caplog.text
    assert max(_gaps(robot)) <= rs.SERVO_PERIOD + 1e-9 and _sent_accel(robot) <= 3.0 * 1.02
    if "braked along the planned path" in caplog.text:
        t_brake = next(t for t, d, _ in robot.flow_sent if "brake" in d)
        assert rs.STATUS_STALE - rs.STATUS_PERIOD - 0.02 <= t_brake - slow["at"] <= rs.STATUS_STALE + 0.05
    _held_on_the_path(robot, plan, caplog.text)


@pytest.mark.parametrize("what", ["a 20 ms call every 14th cycle", "state reads of 8 to 15 ms", "every fifth slot lost"])
def test_a_slow_loop_in_a_flowing_run_does_not_go_unseen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         caplog: pytest.LogCaptureFixture, what: str) -> None:
    rng = random.Random(5)
    cost = {"a 20 ms call every 14th cycle": _every(14, 0.02), "every fifth slot lost": _every(5, 0.012),
            "state reads of 8 to 15 ms": lambda robot: rng.uniform(0.008, 0.015) if robot.n_sent >= 100 else 0.0}[what]
    plan, robot = _flow_doc(tmp_path), FlowRobot(read_cost=cost)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 2
    late = what == "a 20 ms call every 14th cycle"
    assert ("3 targets within 2 s came" in caplog.text) == late
    assert ("targets came more than 15 ms after the one before" in caplog.text) == (not late)
    assert ("braked along the planned path" in caplog.text) == (not late)
    assert len(robot.servo_sent) < 100 + 2 * rs.SERVO_SLOW_WINDOW + 100 and _sent_accel(robot) <= 3.0 * 1.02
    _held_on_the_path(robot, plan, caplog.text)


@pytest.mark.parametrize("speed", ["0.25", "0.5"])
@pytest.mark.parametrize("cost, braked", SLOW_READS)
def test_slow_state_reads_in_a_flowing_run_do_not_take_the_braking_targets_away(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, cost: float, braked: bool,
        speed: str) -> None:
    """As for the step plans: reads of up to 15 ms end in an abort that is braked on time along the path; from 20 ms
    on the stream ends at speed with the first late target, and the message says that and not braked."""
    plan, robot = _flow_doc(tmp_path), FlowRobot(read_cost=lambda r: cost if r.n_sent >= 100 else 0.0)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before", speed=speed) == 2
    v = stream_end(robot, caplog.text, braked, accel=3.0)
    assert 0.5 * float(speed) < v <= float(speed) * (1 + 1e-6)                        # the stream was at speed
    assert ("does not keep its pace" in caplog.text) == braked
    _held_on_the_path(robot, plan, caplog.text)


# ---- 19. the chassis cancel of an abort in motion costs no braking target ---------------------------------------------
NEVER = math.inf
CANCELS = [0.0, 0.005, 0.015, 0.020, 0.030, 0.100, 0.600, "raises", NEVER]


def _leg_at_speed(v: float):
    """A chassis leg is under way and the arms are at speed: the target moves at v rad/s or more."""
    return lambda d: d.leg is not None and d.leg["state"] == "running" and d.v_sent >= v


def _abort_in_a_leg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, robot, kind: str, cause: str, when=None,
                    cancel=0.0) -> tuple[int, Path]:
    """One run that is aborted in a chassis leg with the arms at speed. kind: "full" / "mixed" (the flowing plan,
    0.5 rad/s) or "step" (the plan driven move by move, in its leg with the arms moving, 0.25 rad/s). cause:
    "Ctrl-C", "torque" (a torque trip) or "status" (a motion control error). Returns the exit code and the plan."""
    robot.cancel_cost = (0.01, RuntimeError("PNC is not answering")) if cancel == "raises" else cancel
    when = when or _leg_at_speed(0.24 if kind == "step" else 0.4)
    if cause == "Ctrl-C":
        _interrupt(monkeypatch, when)
    elif cause == "torque":
        load = {}
        robot.torque = lambda r: load
        _when_then(monkeypatch, when, lambda: load.update({W6: 9.0}))
    else:
        now = {"status": (0, "", SERVO_MODE)}
        robot.status = lambda r: now["status"]
        _when_then(monkeypatch, when, lambda: now.update(status=(17, "arm overload", SERVO_MODE)))
    if kind == "step":
        plan = _doc(tmp_path)
        _at_carry(robot)
        return _run_step(monkeypatch, plan, robot, "--from", "DRIVE_TO_BIN", "--speed", "0.25", pnc_state=2), plan
    plan = _flow_doc(tmp_path)
    return _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before", "--flow", kind,
                *(("--pose-call", "Slam.get_pose") if kind == "full" else ())), plan


def _robot_for(kind: str):
    return SimRobot() if kind == "step" else FlowRobot()


def _braked_to_rest(robot, text: str, accel: float, first_gap: float = rs.SERVO_PERIOD) -> list[int]:
    """The braking targets as the fake robot got them: the last targets of the run, one every 10 ms (the first
    `first_gap` after the last target that went out), each step no larger than the one before, down to rest,
    inside the acceleration limit; and the message says braked. Returns their indices."""
    sent = robot.servo_sent
    brakes = [i for i, x in enumerate(sent) if x[1] == "g2_scoop:brake"]
    assert "braked along the planned path" in text and "No braking target" not in text and "cut short" not in text
    assert len(brakes) >= 3 and brakes == list(range(brakes[0], len(sent)))
    gaps = [sent[i][0] - sent[i - 1][0] for i in brakes]
    assert gaps[0] == pytest.approx(first_gap, abs=1e-9) and all(abs(g - rs.SERVO_PERIOD) < 1e-9 for g in gaps[1:])
    speed = [max(abs(y - x) for x, y in zip(sent[i - 1][2], sent[i][2])) / (sent[i][0] - sent[i - 1][0])
             for i in range(brakes[0] - 1, len(sent))]
    assert all(b <= a + 1e-9 for a, b in zip(speed, speed[1:])) and speed[-1] <= accel * rs.SERVO_PERIOD * 1.5
    assert _sent(robot)[0] <= accel * 1.02
    return brakes


def _cancel_said(robot, text: str, cancel) -> None:
    """One cancel call, from the cancel thread, issued before the first braking target; and the message says how
    it ended: answered after so many ms, or FAILED with the E-STOP advice (it raised, or gave no answer in 1 s)."""
    t_brake = next(t for t, d, _ in robot.servo_sent if d == "g2_scoop:brake")
    n = 2 if cancel == "raises" else 1       # a cancel that raised is tried once more, after the last braking target
    assert robot.log.count("cancel") == n and len(robot.cancel_calls) == n and len(robot.cancels) == n
    t_call, on_main = robot.cancel_calls[0]
    assert not on_main and t_call <= t_brake and robot.log.index("cancel") < robot.log.index("g2_scoop:brake")
    c = robot.cancels[-1]
    assert all(x.thread.daemon and x.thread.name == "g2_scoop-cancel" for x in robot.cancels)
    if cancel == "raises":
        assert robot.log[-1] == "cancel" and robot.cancel_calls[1] == (pytest.approx(robot.cancel_calls[1][0]), False)
        assert robot.cancel_calls[1][0] >= robot.servo_sent[-1][0] and robot.cancels[0].finished.is_set()
        assert re.search(r"The chassis cancel FAILED \(RuntimeError: PNC is not answering; a second try with the arms at "
                         r"rest, 0\.\d\d s after the abort began: RuntimeError: PNC is not answering\): the chassis task was "
                         r"NOT cancelled and a leg was under way: hardware E-STOP now\.", text)
    elif cancel == NEVER:
        assert re.search(r"The chassis cancel FAILED \(cancel_task has given no answer 1\.0\d s after the call\): it is NOT "
                         r"known whether the chassis task was cancelled and a leg was under way: hardware E-STOP now\.", text)
        assert not c.finished.is_set() and c.thread.is_alive()       # left behind: a daemon thread
    else:
        # the fake clock moves in the steps of the stream: the answer is seen at the next of them (10 ms at most)
        took = re.search(r"The chassis task was cancelled\. cancel_task answered after (\d+) ms\.", text)
        assert took and cancel * 1e3 - 0.5 <= int(took.group(1)) <= cancel * 1e3 + 12
    if cancel in ("raises", NEVER):
        assert "The chassis task was cancelled" not in text
    else:
        assert "FAILED" not in text and c.finished.is_set()


@pytest.mark.parametrize("cancel", CANCELS)
@pytest.mark.parametrize("cause, code", [("Ctrl-C", 130), ("torque", 2), ("status", 2)])
@pytest.mark.parametrize("kind", ["full", "mixed", "step"])
def test_a_chassis_cancel_of_any_length_costs_no_braking_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              caplog: pytest.LogCaptureFixture, kind: str, cause: str,
                                                              code: int, cancel) -> None:
    """An abort in a chassis leg with the arms at speed. The cancel call takes 0 to 600 ms, raises, or never
    returns: it is issued at once, in its own thread, and the braking targets go out every 10 ms down to rest all
    the same (called in line, a call of 15 ms cost every one of them and the arms stopped dead from 0.5 rad/s).
    The message says how the cancel ended. Nothing is sent after the brake, also while the answer is waited for."""
    robot = _robot_for(kind)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        got, plan = _abort_in_a_leg(monkeypatch, tmp_path, robot, kind, cause, cancel=cancel)
    assert got == code
    text = caplog.text
    # the request that Ctrl-C interrupted did not go out: the first braking target is one slot later
    brakes = _braked_to_rest(robot, text, rs.STEP_ACCEL if kind == "step" else 3.0,
                             first_gap=(2 if cause == "Ctrl-C" else 1) * rs.SERVO_PERIOD)
    sent = robot.servo_sent
    v = max(abs(y - x) for x, y in zip(sent[brakes[0] - 2][2], sent[brakes[0] - 1][2])) / (sent[brakes[0] - 1][0] - sent[brakes[0] - 2][0])
    assert v > (0.2 if kind == "step" else 0.3)                      # the arms were at speed
    _cancel_said(robot, text, cancel)
    if kind != "step":
        assert robot.cancelled_at is not None and robot.cancelled_at <= sent[brakes[0]][0]
        _held_on_the_path(robot, plan, text)
    else:
        n = len(sent)
        robot.advance(2.0)
        assert len(robot.servo_sent) == n and "No further joint target is sent" in text


def test_a_second_ctrl_c_while_the_cancel_is_waited_for_is_said(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                caplog: pytest.LogCaptureFixture) -> None:
    """The cancel call does not return; the operator presses Ctrl-C again 0.3 s after the brake. The arms were
    braked, the abort message is whole, the exit code is that of the first Ctrl-C, and the cancel is said as not
    answered."""
    class Again(FlowRobot):
        def advance(self, dt: float) -> None:
            super().advance(dt)
            if self.cancel_calls and self.t > self.cancel_calls[0][0] + 0.4 and not getattr(self, "again", False):
                self.again = True
                raise KeyboardInterrupt

    robot = Again()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        got, plan = _abort_in_a_leg(monkeypatch, tmp_path, robot, "mixed", "Ctrl-C", cancel=NEVER)
    assert got == 130 and robot.again
    _braked_to_rest(robot, caplog.text, 3.0, first_gap=2 * rs.SERVO_PERIOD)
    assert re.search(r"The chassis cancel FAILED \(the wait for the answer of cancel_task was ended by Ctrl-C 0\.4\d s after "
                     r"the call, without an answer\): it is NOT known whether the chassis task was cancelled and a leg was "
                     r"under way: hardware E-STOP now\.", caplog.text)
    assert robot.log.count("cancel") == 1 and len(robot.cancels) == 1 and "second try" not in caplog.text
    _held_on_the_path(robot, plan, caplog.text)


def test_a_second_ctrl_c_in_the_brake_is_said_and_the_cancel_is_still_collected(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """Ctrl-C again at the third braking target, with a cancel call of 100 ms under way: the brake ends there and
    says so (not "braked"), the cancel is not issued again, and its answer is still waited for and said."""
    class Again(FlowRobot):
        def joint_servo_control(self, req, *args, **kw) -> int:
            if self.detail == "g2_scoop:brake" and self.log.count("g2_scoop:brake") == 2 and not getattr(self, "again", False):
                self.again = True
                raise KeyboardInterrupt
            return super().joint_servo_control(req, *args, **kw)

    robot = Again()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        got, plan = _abort_in_a_leg(monkeypatch, tmp_path, robot, "mixed", "Ctrl-C", cancel=0.1)
    assert got == 130 and robot.again
    assert "Braking the arms along the planned path FAILED (Ctrl-C again, during the brake) after 2 braking target(s)" in caplog.text
    assert "braked along the planned path" not in caplog.text and robot.log.count("g2_scoop:brake") == 2
    assert robot.log.count("cancel") == 1 and re.search(r"The chassis task was cancelled\. cancel_task answered after 1[01]\d ms\.",
                                                        caplog.text)
    n = len(robot.servo_sent)
    robot.advance(2.0)
    assert len(robot.servo_sent) == n


def test_no_thread_for_the_cancel_is_said_as_failed_and_the_arms_are_braked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                           caplog: pytest.LogCaptureFixture) -> None:
    """The cancel thread cannot be started: the call is not made in line (it could hold up the brake or hang the
    abort); the arms are braked and the message says that the chassis was NOT cancelled."""
    robot = FlowRobot()
    robot.no_thread = 1
    with caplog.at_level("ERROR", logger="g2_scoop"):
        got, plan = _abort_in_a_leg(monkeypatch, tmp_path, robot, "mixed", "torque")
    assert got == 2 and robot.log.count("cancel") == 1 and robot.log[-1] == "cancel"      # after the last braking target
    assert robot.cancel_calls[0][1] is False and robot.cancel_calls[0][0] >= robot.servo_sent[-1][0]
    _braked_to_rest(robot, caplog.text, 3.0)
    assert re.search(r"The chassis task was cancelled at the second try, 0\.\d\d s after the abort began \(the first cancel "
                     r"failed: its thread could not be started, RuntimeError: can't start new thread\)\. cancel_task "
                     r"answered after \d+ ms\.", caplog.text)
    assert "FAILED" not in caplog.text


def test_no_thread_for_the_second_try_either_calls_it_in_line_with_the_arms_at_rest(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """Neither thread can be started: the chassis is still told to stop, by one call in line after the last
    braking target (a chassis that drives on is the greater risk)."""
    robot = FlowRobot()
    robot.no_thread, robot.inline_ok, robot.cancel_cost = 2, True, 0.03
    with caplog.at_level("ERROR", logger="g2_scoop"):
        got, plan = _abort_in_a_leg(monkeypatch, tmp_path, robot, "mixed", "torque", cancel=0.03)
    assert got == 2 and robot.log.count("cancel") == 1 and robot.log[-1] == "cancel"
    assert robot.cancel_calls[0][1] is True and robot.cancel_calls[0][0] >= robot.servo_sent[-1][0]     # in line, at rest
    _braked_to_rest(robot, caplog.text, 3.0)
    assert "The chassis task was cancelled at the second try" in caplog.text and "FAILED" not in caplog.text
    _held_on_the_path(robot, plan, caplog.text)


@pytest.mark.parametrize("first", ["raises", "refused"])
def test_a_cancel_that_definitely_failed_is_tried_once_more_at_rest_and_said(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, first: str) -> None:
    """The first cancel raises after 20 ms, or is refused; the second, sent when the arm target is at rest, is
    accepted. Two calls, one after the other, both from a cancel thread; the message gives the first failure, that
    the second try cancelled the task, and how long after the abort began."""
    answers = []

    def cancel_task(self):
        r = self.robot
        r.log.append("cancel")
        answers.append(r.t)
        if len(answers) == 1:
            cancel_call(r)
            return False if first == "refused" else None
        r.cancelled_at, self.state = r.t, rp.TASK_CANCELED
        r.cancel_cost = 0.0
        cancel_call(r)
    monkeypatch.setattr(FlowPnc, "cancel_task", cancel_task)
    robot = FlowRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        got, plan = _abort_in_a_leg(monkeypatch, tmp_path, robot, "mixed", "torque",
                                    cancel="raises" if first == "raises" else 0.02)
    text, why = caplog.text, "RuntimeError: PNC is not answering" if first == "raises" else "cancel_task returned False"
    assert got == 2 and robot.log.count("cancel") == 2 and len(robot.cancels) == 2
    _braked_to_rest(robot, text, 3.0)
    t_brake = [t for t, d, _ in robot.servo_sent if d == "g2_scoop:brake"]
    assert answers[0] <= t_brake[0] and answers[1] >= t_brake[-1] and robot.log[-1] == "cancel" and robot.cancels[0].finished.is_set()
    assert not any(main for _, main in robot.cancel_calls)
    said = re.search(r"The chassis task was cancelled at the second try, (\d\.\d\d) s after the abort began \(the first "
                     r"cancel failed: " + re.escape(why) + r"\)\. cancel_task answered after \d+ ms\.", text)
    assert said and float(said.group(1)) == pytest.approx(answers[1] - answers[0], abs=0.02) and "FAILED" not in text
    _held_on_the_path(robot, plan, text)


def test_a_cancel_without_an_answer_is_not_tried_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                       caplog: pytest.LogCaptureFixture) -> None:
    """No answer within the limit is not a definite failure: the call may still be running, and a second one would
    run beside it. One call only; and a Ctrl-C while waiting starts none either."""
    robot = FlowRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        got, _ = _abort_in_a_leg(monkeypatch, tmp_path, robot, "mixed", "status", cancel=NEVER)
    assert got == 2 and robot.log.count("cancel") == 1 and len(robot.cancels) == 1
    assert "has given no answer" in caplog.text and "second try" not in caplog.text


@pytest.mark.parametrize("rc, ok", [(None, True), (0, True), (True, True), (False, False), (7, False), ("busy", False)])
def test_a_cancel_that_is_refused_is_said_as_failed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    caplog: pytest.LogCaptureFixture, rc, ok: bool) -> None:
    """What cancel_task returns: nothing, or a success code, is a cancel; False or another code is a refusal."""
    def cancel_task(self):
        self.robot.log.append("cancel")
        return rc
    monkeypatch.setattr(FlowPnc, "cancel_task", cancel_task)
    robot = FlowRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        got, plan = _abort_in_a_leg(monkeypatch, tmp_path, robot, "mixed", "torque")
    assert got == 2 and robot.log.count("cancel") == (1 if ok else 2)
    assert ("The chassis task was cancelled." in caplog.text) == ok
    assert ok or re.search(r"The chassis cancel FAILED \(cancel_task returned " + re.escape(repr(rc)) + r"; a second try with the "
                           r"arms at rest, 0\.\d\d s after the abort began: cancel_task returned " + re.escape(repr(rc))
                           + r"\): the chassis task was NOT cancelled and a leg was under way: hardware E-STOP now\.", caplog.text)


def test_an_abort_at_rest_cancels_once_and_does_not_hang_on_a_call_that_never_returns(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """No leg under way when the run is aborted (a wrong answer at the pose check after the first leg): the cancel is issued once,
    in its thread as well, and a call that never returns ends in the message after 1 s, not in a hang."""
    robot = SimRobot()
    robot.cancel_cost = NEVER
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run_step(monkeypatch, _doc(tmp_path), robot, operator=Operator(pose="no")) == 2    # after the first leg
    assert robot.log == ["drive:+0.000,+0.000,-90.0", "cancel"] and robot.cancel_calls[0][1] is False
    assert re.search(r"The chassis cancel FAILED \(cancel_task has given no answer 1\.0\d s after the call\): it is NOT "
                     r"known whether the chassis task was cancelled \(no leg of this run was under way\): hardware E-STOP "
                     r"if the chassis moves\.", caplog.text)


@pytest.mark.parametrize("cost, held", [(0.0, False), (0.008, True), (0.012, True), (0.014, True)])
def test_the_brake_after_a_target_lost_in_the_send_call_stays_inside_the_step_limit(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, cost: float, held: bool) -> None:
    """The servo call raises with the stream at 0.5 rad/s: that target did not go out. With a target every 10 ms the
    first braking target is 10 mrad from the last that went out; with reads of 8 to 14 ms (gaps of 20 ms) the time
    law is 15 mrad on, above the step limit of 13.75, and the brake used to be refused there and end with the
    target at speed. The braking target is now put on the path inside the limit and the brake goes on to rest."""
    class Breaks(FlowRobot):
        slow_from = broke = None

        def joint_servo_control(self, req, *args, **kw) -> int:
            if self.slow_from is not None and self.n_sent >= self.slow_from + 4 and not self.broke:
                self.broke = True
                raise RuntimeError("link down")
            return super().joint_servo_control(req, *args, **kw)

    robot = Breaks(read_cost=lambda r: cost if r.slow_from is not None else 0.0)
    plan = _flow_doc(tmp_path)
    _when_then(monkeypatch, lambda d: d.v_sent >= 0.48, lambda: setattr(robot, "slow_from", robot.n_sent))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 3
    text, sent = caplog.text, robot.servo_sent
    assert "unexpected error, RuntimeError: link down" in text and "braked along the planned path" in text
    assert "FAILED" not in text and "is a jump" not in text
    assert ("put nearer on the path than the time law had them, to stay inside the step limit" in text) == held
    brakes = [i for i, x in enumerate(sent) if x[1] == "g2_scoop:brake"]
    assert len(brakes) >= 5 and brakes == list(range(brakes[0], len(sent)))
    steps = [max(abs(y - x) for x, y in zip(sent[i - 1][2], sent[i][2])) for i in brakes]
    assert max(steps) <= rs.SERVO_STEP and (steps[0] > 0.013) == held              # at the limit, not over it
    assert all(b <= a + 1e-9 for a, b in zip(steps[1:], steps[2:])) and steps[-1] <= 3.0 * rs.SERVO_PERIOD ** 2 * 1.5
    assert all(abs(sent[i][0] - sent[i - 1][0] - rs.SERVO_PERIOD) < 1e-9 for i in brakes[1:])
    # never backwards: every braking target is further along the path than the one before
    r2 = [x[2][rp.COMMANDED.index(R2)] for x in sent[brakes[0] - 1:]]
    assert all(b <= a + 1e-12 for a, b in zip(r2, r2[1:]))
    _held_on_the_path(robot, plan, text)


@pytest.mark.parametrize("limit", [0.0002, 0.0015, 0.004])
def test_a_brake_whose_steps_are_held_back_ends_at_rest_and_not_on_a_large_step(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, limit: float) -> None:
    """The step limit is made so small for the brake (0.2 to 4 mrad; the true one is 13.75) that braking targets are
    held back all the time and the law comes to rest in a step that is held back. The brake does not end there, on
    a step at the limit with nothing after it: it goes on until a step of the law's own ends at rest. Every step
    is inside the limit, forward, and the last one is small (the speed at the end about 0)."""
    real = rs.FlowDriver.brake

    def brake(self):
        monkeypatch.setattr(rs, "SERVO_STEP", limit)
        return real(self)
    monkeypatch.setattr(rs.FlowDriver, "brake", brake)
    plan, robot = _flow_doc(tmp_path), FlowRobot()
    _interrupt(monkeypatch, lambda d: d.v_sent >= 0.48)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 130
    text, sent = caplog.text, robot.servo_sent
    assert "braked along the planned path" in text and "put nearer on the path" in text and "FAILED" not in text
    brakes = [i for i, x in enumerate(sent) if x[1] == "g2_scoop:brake"]
    assert len(brakes) >= 5 and brakes == list(range(brakes[0], len(sent)))
    steps = [max(abs(y - x) for x, y in zip(sent[i - 1][2], sent[i][2])) for i in brakes]
    assert max(steps) <= limit and sum(s > 0.9 * limit for s in steps) >= 3           # held at the limit, never over it
    # the last step is the law's own last one (about a * dt * dt = 0.3 mrad), not one at the limit
    assert steps[-1] <= 3.0 * rs.SERVO_PERIOD ** 2 * 1.5 and (limit < 0.001 or steps[-1] < 0.5 * limit)
    r2 = [x[2][rp.COMMANDED.index(R2)] for x in sent[brakes[0] - 1:]]
    assert all(b <= a + 1e-12 for a, b in zip(r2, r2[1:])) or all(b >= a - 1e-12 for a, b in zip(r2, r2[1:]))
    _held_on_the_path(robot, plan, text)


def test_a_slot_lost_now_and_then_in_a_flowing_run_is_accepted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, robot = _flow_doc(tmp_path), FlowRobot(read_cost=_every(6, 0.012))        # 17 of 100 gaps are 20 ms
    assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 0
    assert _sent_accel(robot) <= 3.0 * 1.02 and robot.peak_speed <= 0.5 * (1 + 1e-6)


class FrozenFlow(OneFrozen, FlowRobot):
    pass


def test_the_effort_of_one_joint_frozen_in_a_flowing_run_aborts_and_names_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                             caplog: pytest.LogCaptureFixture) -> None:
    plan = _flow_doc(tmp_path)
    robot = FrozenFlow(R1, lambda r: r.n_sent > 50)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 2
    assert f"the effort reading of {R1} has been the very same number" in caplog.text
    _held_on_the_path(robot, plan, caplog.text)


def test_every_typed_gate_of_a_flowing_plan_says_what_to_type(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan, op = _flow_doc(tmp_path), Prompts()
    assert _run(monkeypatch, plan, FlowRobot(), operator=op) == 0
    every_typed_gate_says_what_to_type(op, {"place", "bin", "estop", "reloc", "dig", "pose", "enter"})
    assert len(op.texts["dig"]) == 1 and op.texts["dig"][0].startswith("  This run holds the FIRST PLUNGE into the product (")
    assert op.texts["dig"][0].endswith(f"and does not stop before it. Type {rs.DIG_PHRASE}: ")
    answers = iter([rs.RECHECK, "stop"])
    op = Prompts(recheck=lambda: next(answers))
    assert _run(monkeypatch, plan, FlowRobot(pose_error=(0.05, 0.0, 0.0)), "--pose-call", "Slam.get_pose", operator=op) == 2
    every_typed_gate_says_what_to_type(op, {"offset", "recheck"})
