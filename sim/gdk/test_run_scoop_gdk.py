"""Tests for the scoop plan runner, on a fake agibot_gdk whose joints take time to move (no robot needed)."""
from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import pytest

import run_poc_gdk as rp
import run_scoop_gdk as rs
from test_run_poc_gdk import SERVO_MODE, FakePnc, _navi_req

R1, R2, R4 = "idx61_arm_r_joint1", "idx62_arm_r_joint2", "idx64_arm_r_joint4"
L1, B5 = "idx21_arm_l_joint1", "idx05_body_joint5"
NO_GRIPPER = dict(left_end_model="", right_end_model="none")
TICK = 0.002               # s, time step of the fake joints
BOUND = (0.03, 0.05)       # rad, the test plans' deviation bounds (all joints, one joint)
MAP_START = (5.0, -2.0, 1.0)   # where the fake localization has the robot at the start: not the plan's frame


# ---- plans -----------------------------------------------------------------------------------------------------
def _doc(tmp_path: Path, tool: str = "revf2_a", edit=None, name: str = "scoop.json") -> Path:
    """A small scoop cycle: turn, unfold, drive to the bin with the arms moving, hover, plunge, push, back off."""
    q = {n: 0.0 for n in rp.COMMANDED}
    wps = []

    def wp(name: str, kind: str = "arm", base=(0.0, 0.0, 0.0), dig: bool = False, loaded: bool = False,
           rel: tuple | None = None, group: str | None = None, **joints: float) -> None:
        q.update(joints)
        w = dict(name=name, note=f"note of {name}", kind=kind, ok=True, dig=dig, loaded=loaded,
                 joints={**q, "base_x": base[0], "base_y": base[1], "base_yaw": base[2]})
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
                     sync=dict(all_joints_rad=BOUND[0], one_joint_rad=BOUND[1], all_joints_limited_by="",
                               one_joint_limited_by="")) for a, b in zip(wps[:-1], wps[1:])]
    r, l = rs.OPTIONS.get(tool, ("A", "A"))
    doc = dict(task="scoop cycle", expected_arm="crs", expected_end_effector=tool, all_ok=True,
               tools=dict(r=dict(option=r), l=dict(option=l)), layout=dict(measured=True, assumed=dict(
                   bin_height_in=30.0, product_surface_below_rim_m=0.1)),
               workcell=dict(bin_height_in=30.0, model=dict(SOURCE_BIN=dict(w=48.0, d=48.0, h=30.0),
                                                            BIN_CUTOUT=dict(w=0.0, sill=24.0, side="w", x=0.0))),
               dig=dict(params=dict(depth=0.08, push=0.14, entry_pitch_deg=-28.0, exit_pitch_deg=-20.0),
                        summary=dict(deepest_lip_below_rim=0.18, deepest_lip_above_floor=0.569)),
               sync=dict(keep_fraction=0.5, tightest={}), waypoints=wps, segments=segments)
    if edit:
        edit(doc)
    p = tmp_path / name
    p.write_text(json.dumps(doc))
    return p


def _one_move(tmp_path: Path, bound: tuple = BOUND) -> Path:
    """One arm move in which four joints travel different distances: the plan for the timing faults."""
    def edit(doc: dict) -> None:
        a = doc["waypoints"][0]
        b = json.loads(json.dumps(a))
        b["name"] = "REACH"
        b["joints"].update({R1: 1.0, L1: -1.0, R2: -0.5, B5: 0.2})
        doc["waypoints"] = [a, b]
        doc["segments"] = [dict(frm="RESET", to="REACH", kind="arm", ok=True,
                                sync=dict(all_joints_rad=bound[0], one_joint_rad=bound[1]))]
    return _doc(tmp_path, edit=edit, name="one_move.json")


def _report(plan: Path, /, **over) -> Path:
    doc = json.loads(plan.read_text())
    rep = dict(plan=plan.name, tool=doc["expected_end_effector"], max_joint_speed_rad_s=0.5, body_joint_speed_rad_s=0.5,
               arm_velocity_feed_forward=False, smooth_timing=False, robot_workcell_contacts=[], robot_self_contacts=[],
               max_tracking_error_rad=0.04, least_margin=dict(env=dict(distance_m=0.0502, required_m=0.05, at="RESET")))
    rep.update(over)
    p = plan.with_name(f"replay_report_{plan.stem}.json")
    p.write_text(json.dumps(rep))
    return p


# ---- the fake robot --------------------------------------------------------------------------------------------
class SimRobot:
    """Joints move toward the last requested targets at the requested speeds; time passes only in time.sleep
    (and in a blocking request). `factor` makes a joint faster or slower than asked: early or late. `offset`
    makes a joint head for a place beside each waypoint (not for a hold request): off the line."""

    def __init__(self, factor: dict | None = None, blocking: bool = False, read_cost: float = 0.0,
                 end_models: dict | None = NO_GRIPPER, arm_type: str | None = "crs", drift: dict | None = None,
                 pose_error: tuple = (0.0, 0.0, 0.0), offset: dict | None = None) -> None:
        self.q = {n: 0.0 for n in rp.COMMANDED}
        self.target, self.vel = dict(self.q), {n: 0.0 for n in rp.COMMANDED}
        self.factor, self.blocking, self.read_cost = factor or {}, blocking, read_cost
        self.offset = offset or {}
        self.drift = drift or {}                 # joint -> rad/s it creeps at while a chassis leg runs
        self.end_models, self.arm_type = end_models, arm_type
        self.t, self.log, self.trace = 0.0, [], []
        self.gripper_calls, self.peak_speed, self.driving = 0, 0.0, False
        self.pose, self.pose_error = list(MAP_START), pose_error

    def advance(self, dt: float) -> None:
        for _ in range(max(1, round(dt / TICK)) if dt > 0 else 0):
            for n in rp.COMMANDED:
                step = self.vel[n] * self.factor.get(n, 1.0) * TICK
                gap = self.target[n] - self.q[n]
                self.q[n] += math.copysign(min(abs(gap), step), gap)
                if self.driving:
                    self.q[n] += self.drift.get(n, 0.0) * TICK
            self.t += TICK
            self.trace.append(tuple(self.q[n] for n in rp.COMMANDED))

    def get_joint_states(self) -> dict:
        self.advance(self.read_cost)
        return {"states": [{"name": n, "motor_position": v} for n, v in self.q.items()]}

    def joint_control_request(self, req) -> int:
        assert req.life_time > 0 and list(req.joint_names) == rp.COMMANDED
        assert len(req.joint_positions) == len(req.joint_velocities) == len(rp.COMMANDED)
        assert max(req.joint_velocities) <= rp.MAX_SPEED + 1e-9
        if "HOLD" not in req.detail and "settle" not in req.detail:
            self.peak_speed = max(self.peak_speed, max(req.joint_velocities))
        self.target.update(zip(req.joint_names, req.joint_positions))
        self.vel.update(zip(req.joint_names, req.joint_velocities))
        if "HOLD" not in req.detail:
            for n, off in self.offset.items():
                self.target[n] += off
                self.vel[n] = max(self.vel[n], 0.05)
        self.log.append(req.detail)
        if self.blocking:      # as documented for GDK: returns when the joints are there
            for _ in range(5000):
                if all(abs(self.target[n] - self.q[n]) < 1e-9 for n in rp.COMMANDED):
                    break
                self.advance(TICK)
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
        return types.SimpleNamespace(error_code=0, error_msg="", mode=SERVO_MODE)

    def sent(self, name: str) -> list[str]:
        return [e for e in self.log if e.startswith(f"g2_scoop:{name}[")]


class PosePnc(FakePnc):
    """FakePnc whose legs move the fake localization pose, off by the robot's pose_error per leg."""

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
             (rs.POSE_PHRASE, "pose"), (rs.RECHECK, "recheck"))
    RIGHT = dict(bin=rs.BIN_PHRASE, estop=rp.ESTOP_PHRASE, reloc="RELOCALIZED", dig=rs.DIG_PHRASE,
                 pose=rs.POSE_PHRASE, recheck=rs.RECHECK, enter="")

    def __init__(self, **replies) -> None:
        self.replies, self.asked = replies, []

    def __call__(self, prompt: str = "") -> str:
        kind = next((k for text, k in self.KINDS if text in prompt), "enter")
        self.asked.append(kind)
        reply = self.replies.get(kind, self.RIGHT[kind])
        return reply() if callable(reply) else reply


def _install(monkeypatch: pytest.MonkeyPatch, robot: SimRobot, operator: Operator, pnc_lag: int = 3,
             pnc_state: int = 9) -> None:
    class Obj:
        pass

    class Slam:
        def get_pose(self):
            x, y, yaw = robot.pose
            return types.SimpleNamespace(pose=types.SimpleNamespace(
                position=types.SimpleNamespace(x=x, y=y, z=0.0),
                orientation=types.SimpleNamespace(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))))

    gdk = types.SimpleNamespace(GDKRes=types.SimpleNamespace(kSuccess=0), gdk_init=lambda: 0, gdk_release=lambda: None,
                                Robot=lambda: robot, Pnc=lambda: PosePnc(robot, pnc_state, pnc_lag), NaviReq=_navi_req,
                                JointControlReq=Obj, Slam=Slam)
    monkeypatch.setitem(sys.modules, "agibot_gdk", gdk)
    monkeypatch.setattr(rs.time, "sleep", robot.advance)
    monkeypatch.setattr(rs.time, "time", lambda: robot.t)
    monkeypatch.setattr("builtins.input", operator)


def _run(monkeypatch: pytest.MonkeyPatch, plan: Path, robot: SimRobot, *extra: str, operator: Operator | None = None,
         scoops: str | None = "A", report: bool = True, pnc_lag: int = 3, pnc_state: int = 9) -> int:
    operator = operator or Operator()
    _install(monkeypatch, robot, operator, pnc_lag, pnc_state)
    args = ["--plan", str(plan), "--execute", "--control-mode", str(SERVO_MODE), *extra]
    if scoops:
        args += ["--scoops", scoops]
    if report and "--replay-report" not in extra:
        args += ["--replay-report", str(_report(plan))]
    robot.operator = operator
    return rs.main(args)


def _at_carry(robot: SimRobot) -> None:
    """Put the fake robot on the posture where DRIVE_TO_BIN starts."""
    robot.q.update({R1: 0.6, L1: -0.6, B5: 0.1, R4: -0.2})
    robot.target = dict(robot.q)


def _worst(robot: SimRobot, plan: Path, norm: str) -> float:
    """Largest true deviation of the fake joints from the line of a one-move plan, over every time step."""
    seg = rs.load_scoop_plan(plan).segs[0]
    return max(rs.deviation(q, seg.qa, seg.qb, norm)[0] for q in robot.trace)


# ---- 1. scoop plans only, the operator states the scoops, no gripper command -----------------------------------
def test_loads_a_scoop_plan(tmp_path: Path) -> None:
    plan = rs.load_scoop_plan(_doc(tmp_path))
    assert plan.tool == "revf2_a" and plan.digs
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
    assert rs.main(["--plan", str(_doc(tmp_path)), "--execute", "--scoops", "A", "--replay-report",
                    str(_report(_doc(tmp_path)))]) == 2                       # no --control-mode
    assert robot.log == []
    assert _run(monkeypatch, assumed, SimRobot(), "--accept-assumed-layout", "--until", "UNFOLD") == 0


def test_refuses_when_not_on_the_first_posture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = SimRobot()
    robot.q[R2] = robot.target[R2] = 0.04
    assert _run(monkeypatch, _doc(tmp_path), robot) == 2
    assert robot.log == []


def test_small_start_offset_is_settled_before_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = SimRobot()
    robot.q[R2] = robot.target[R2] = 0.02          # inside the plan's bound, outside half the abort limit
    assert _run(monkeypatch, _doc(tmp_path), robot, "--until", "CARRY") == 0
    assert robot.log[0] == "g2_scoop:settle:TURN_TO_BIN" and robot.log[1].startswith("drive:")


# ---- 2. dense waypoints in step, watched against the line ---------------------------------------------------------
def test_deviation_is_measured_against_the_line_not_against_time() -> None:
    a, b = (0.0, 0.0, 0.0), (1.0, -0.5, 0.0)
    for norm in ("max", "sum"):
        dev, s = rs.deviation((0.3, -0.15, 0.0), a, b, norm)        # late or early, but on the line
        assert dev == pytest.approx(0.0, abs=1e-6) and s == pytest.approx(0.3, abs=1e-4)
        assert rs.deviation((0.0, 0.0, 0.02), a, a, norm) == (pytest.approx(0.02), 1.0)
    dev, s = rs.deviation((0.5, -0.19, 0.0), a, b, "max")           # joint 2 is 0.06 behind its place at s = 0.5
    assert dev == pytest.approx(0.04, abs=1e-4) and s == pytest.approx(0.46, abs=1e-3)
    dev, s = rs.deviation((0.5, -0.19, 0.01), a, b, "sum")
    assert dev == pytest.approx(0.07, abs=1e-6) and s == pytest.approx(0.5)


def test_spacing_and_limit_come_from_the_plans_bounds(tmp_path: Path) -> None:
    seg = rs.load_scoop_plan(_one_move(tmp_path)).segs[0]
    d = rs.dense(seg, 0.15)
    # farthest joint 1.0 rad, 2.7 rad in sum: "max" needs 1.0 / (0.03 / 4) = 134 waypoints, "sum" 2.7 / (0.05 / 4) = 216
    assert (d.norm, d.n) == ("max", 134) and d.limit == pytest.approx(0.015)
    assert d.spacing == pytest.approx(rs.SPACING_SHARE * d.limit, rel=0.01)
    assert max(d.velocities) == pytest.approx(0.15) and d.duration == pytest.approx(1.0 / 0.15)
    v = dict(zip(rp.COMMANDED, d.velocities))
    assert v[R2] == pytest.approx(0.075) and v[B5] == pytest.approx(0.03)        # in proportion: they arrive together
    one = rs.dense(rs.load_scoop_plan(_one_move(tmp_path, (0.004, 0.05))).segs[0], 0.15)
    assert (one.norm, one.n) == ("sum", 216) and one.limit == pytest.approx(0.025)       # the coarser of the two
    wide = rs.dense(rs.load_scoop_plan(_one_move(tmp_path, (0.3, 0.5))).segs[0], 0.15)
    assert wide.spacing <= rs.MAX_SPACING                                  # never coarser than this, whatever the plan
    slow = rs.dense(rs.load_scoop_plan(_one_move(tmp_path, (0.016, 0.017))).segs[0], 0.5)
    assert max(slow.velocities) == pytest.approx(rs.READ_SHARE * slow.limit / rs.STATE_PERIOD)     # 0.1, not 0.5


def test_a_move_too_tight_to_watch_is_refused(tmp_path: Path) -> None:
    with pytest.raises(rp.Abort, match="more clearance"):
        rs.plan_steps(rs.load_scoop_plan(_one_move(tmp_path, (0.004, 0.006))), 0.15)
    with pytest.raises(rp.Abort, match="no room"):
        rs.load_scoop_plan(_one_move(tmp_path, (0.0, 0.01)))


def test_plan_without_in_step_bounds_is_refused(tmp_path: Path) -> None:
    with pytest.raises(rp.Abort, match="no sync block"):
        rs.load_scoop_plan(_doc(tmp_path, edit=lambda d: d.pop("sync")))
    with pytest.raises(rp.Abort, match="no in-step tolerance"):
        rs.load_scoop_plan(_doc(tmp_path, edit=lambda d: d["segments"][2].pop("sync")))


@pytest.mark.parametrize("blocking", [False, True])
def test_in_step_move_is_sent_as_dense_waypoints_in_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         blocking: bool) -> None:
    """With a controller that returns at once and with one that blocks until the joints are there."""
    plan, robot = _one_move(tmp_path), SimRobot(blocking=blocking)
    assert _run(monkeypatch, plan, robot) == 0
    assert robot.sent("REACH") == [f"g2_scoop:REACH[{k}/134]" for k in range(1, 135)]
    assert robot.q[R1] == pytest.approx(1.0, abs=0.002) and robot.q[B5] == pytest.approx(0.2, abs=0.002)
    assert robot.peak_speed == pytest.approx(0.15)                      # the default speed
    assert _worst(robot, plan, "max") < 1e-3                            # joints in step stay on the line


@pytest.mark.parametrize("joint, factor", [(R1, 2.5), (L1, 2.5), (R2, 3.0), (B5, 4.0)])
def test_a_joint_arriving_early_cannot_get_far_off_the_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           joint: str, factor: float) -> None:
    """A fast joint reaches each waypoint early and waits there: at most 1.5 spacings ahead, by construction."""
    plan = _one_move(tmp_path)
    seg = rs.load_scoop_plan(plan).segs[0]
    limit = rs.dense(seg, 0.15).limit
    # sent as ONE request, this joint would be at its goal with the others at 1 / factor of the way: far off
    k = rp.COMMANDED.index(joint)
    one_piece = tuple(b if i == k else b / factor for i, b in enumerate(seg.qb))
    assert rs.deviation(one_piece, seg.qa, seg.qb, "max")[0] > 2 * BOUND[0]
    robot = SimRobot(factor={joint: factor})
    assert _run(monkeypatch, plan, robot) == 0
    assert _worst(robot, plan, "max") <= 0.5 * limit                    # a quarter of the plan's bound


@pytest.mark.parametrize("joint, factor", [(R2, 0.4), (R1, 0.5), (B5, 0.25)])
def test_a_slow_joint_is_waited_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, joint: str, factor: float) -> None:
    """Watched by the largest joint deviation, the progress of the move is where the joints fit the line best, so
    one slow joint holds the next waypoint back: the others wait for it instead of arriving first."""
    plan = _one_move(tmp_path)
    limit = rs.dense(rs.load_scoop_plan(plan).segs[0], 0.15).limit
    seg = rs.load_scoop_plan(plan).segs[0]
    k = rp.COMMANDED.index(joint)
    one_piece = tuple(b * factor if i == k else b for i, b in enumerate(seg.qb))     # the others there, this one not
    assert rs.deviation(one_piece, seg.qa, seg.qb, "max")[0] > BOUND[0]
    robot = SimRobot(factor={joint: factor})
    assert _run(monkeypatch, plan, robot) == 0
    assert _worst(robot, plan, "max") <= 0.5 * limit
    assert robot.t > 2.0 + 1.3 * (1.0 / 0.15)                           # the whole move took longer (2 s: start-up)


@pytest.mark.parametrize("joint", [B5, L1, R2])
def test_a_joint_that_stops_ends_the_run_on_the_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     caplog: pytest.LogCaptureFixture, joint: str) -> None:
    plan = _one_move(tmp_path)
    limit = rs.dense(rs.load_scoop_plan(plan).segs[0], 0.15).limit
    robot = SimRobot(factor={joint: 0.0})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == 2
    assert ("no progress" in caplog.text or "off the in-step line" in caplog.text) and robot.log[-1] == "g2_scoop:HOLD"
    assert len(robot.sent("REACH")) < 134 * 0.2                         # early in the move
    assert _worst(robot, plan, "max") <= BOUND[0]


@pytest.mark.parametrize("joint, offset", [(R1, 0.04), (R1, -0.04), (B5, 0.04), (R4, -0.04), (R2, 0.04)])
def test_a_joint_leaving_the_line_is_stopped_inside_the_plans_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                    caplog: pytest.LogCaptureFixture, joint: str,
                                                                    offset: float) -> None:
    """A joint that heads 0.04 rad beside its waypoints (R4 is not meant to move at all): past the plan's bound
    of 0.03 if nobody stops it. The monitor stops it at half of that."""
    plan = _one_move(tmp_path)
    limit = rs.dense(rs.load_scoop_plan(plan).segs[0], 0.15).limit
    robot = SimRobot(offset={joint: offset})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == 2
    assert "off the in-step line" in caplog.text
    assert robot.log[-1] == "g2_scoop:HOLD"                             # nothing more of the path after the stop
    worst = _worst(robot, plan, "max")
    assert limit < worst <= limit + 0.25 * BOUND[0] <= BOUND[0]         # past the abort limit, inside the plan's bound
    robot.advance(2.0)                                                  # and it stays there
    assert _worst(robot, plan, "max") == pytest.approx(worst)


def test_watched_by_the_sum_a_late_joint_stops_the_run_inside_the_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                        caplog: pytest.LogCaptureFixture) -> None:
    """Where the plan's bound on the sum of the deviations is the one in use, the progress is the median joint's
    and a late joint does not hold the others back: it is caught as a deviation."""
    plan = _one_move(tmp_path, (0.004, 0.05))
    d = rs.dense(rs.load_scoop_plan(plan).segs[0], 0.15)
    assert d.norm == "sum"
    robot = SimRobot(factor={R2: 0.4})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == 2
    assert "off the in-step line" in caplog.text and robot.log[-1] == "g2_scoop:HOLD"
    assert len(robot.sent("REACH")) < d.n * 0.35
    assert d.limit < _worst(robot, plan, "sum") <= 0.05


def test_a_robot_that_does_not_move_times_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              caplog: pytest.LogCaptureFixture) -> None:
    robot = SimRobot(factor={n: 0.0 for n in rp.COMMANDED})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 2
    assert "no progress" in caplog.text and robot.sent("REACH") == ["g2_scoop:REACH[1/134]"]
    assert robot.log[-1] == "g2_scoop:HOLD"


def test_slow_joint_state_reads_stop_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             caplog: pytest.LogCaptureFixture) -> None:
    robot = SimRobot(read_cost=0.05)        # 0.05 s per read: a joint at 0.15 rad/s moves half the abort limit
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 2
    assert "too slowly" in caplog.text and len(robot.sent("REACH")) <= 2


def test_arm_fault_during_a_chassis_leg_cancels_the_chassis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = SimRobot(factor={R2: 0.0})      # R2 is the joint that moves in DRIVE_TO_BIN, the leg with the arms moving
    _at_carry(robot)
    assert _run(monkeypatch, _doc(tmp_path), robot, "--from", "DRIVE_TO_BIN", pnc_state=2) == 2    # 2: still driving
    assert robot.log[0] == "drive:+0.500,+0.000,+0.0" and robot.log[-2:] == ["g2_scoop:HOLD", "cancel"]
    assert not robot.sent("HOVER")


def test_arms_that_do_not_hold_during_a_chassis_leg_cancel_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              caplog: pytest.LogCaptureFixture) -> None:
    robot = SimRobot(drift={R4: 0.05})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot, pnc_state=2) == 2                  # 2: still driving
    assert "must hold" in caplog.text and robot.log == ["drive:+0.000,+0.000,-90.0", "cancel"]
    assert rs.ABORT_SHARE * BOUND[0] < abs(robot.q[R4]) <= BOUND[0]


def test_sequential_drives_arms_first_then_the_chassis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = SimRobot()
    assert _run(monkeypatch, _doc(tmp_path), robot, "--sequential", "--from", "DRIVE_TO_BIN", "--until", "HOVER") == 2
    robot = SimRobot()
    _at_carry(robot)
    assert _run(monkeypatch, _doc(tmp_path), robot, "--sequential", "--from", "DRIVE_TO_BIN", "--until", "HOVER") == 0
    i = robot.log.index("drive:+0.500,+0.000,+0.0")
    assert all(e.startswith("g2_scoop:DRIVE_TO_BIN~arms[") for e in robot.log[:i]) and i > 5
    assert not [e for e in robot.log[i + 1:] if e.startswith("g2_scoop:")]


def test_combined_leg_starts_the_chassis_then_moves_the_arms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = SimRobot()
    assert _run(monkeypatch, _doc(tmp_path), robot, "--until", "HOVER") == 0
    i = robot.log.index("drive:+0.500,+0.000,+0.0")
    assert robot.log[i + 1].startswith("g2_scoop:DRIVE_TO_BIN[1/") and "cancel" not in robot.log


# ---- 3. speed -----------------------------------------------------------------------------------------------------
def test_speed_default_cap_and_refusals(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        caplog: pytest.LogCaptureFixture) -> None:
    plan = _one_move(tmp_path)
    for speed in ("0.51", "1.0", "0", "-0.1"):
        robot = SimRobot()
        assert rs.main(["--plan", str(plan), "--speed", speed]) == 2             # dry run too
        assert _run(monkeypatch, plan, robot, "--speed", speed) == 2 and robot.log == []
    robot = SimRobot()
    assert _run(monkeypatch, _one_move(tmp_path, (0.3, 0.5)), robot, "--speed", "0.5") == 0
    assert robot.peak_speed == pytest.approx(0.5)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert rs.main(["--plan", str(plan), "--speed", "1.0"]) == 2
    assert "cap of 0.5" in caplog.text


def test_plan_speed_scale_only_slows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def scale(value: float):
        return lambda d: d["waypoints"][6].update(speed_scale=value)
    with pytest.raises(rp.Abort, match="faster than the plan's speed"):
        rs.load_scoop_plan(_doc(tmp_path, edit=scale(1.5)))
    steps = rs.plan_steps(rs.load_scoop_plan(_doc(tmp_path, edit=scale(0.5))), 0.15)
    plunge = next(s for s in steps if s.name == "PLUNGE")
    assert max(plunge.dense.velocities) == pytest.approx(0.075)


def test_smooth_timing_and_blended_runs_are_refused(tmp_path: Path) -> None:
    smooth = _doc(tmp_path, edit=lambda d: d.update(timing=dict(smooth=True)))
    with pytest.raises(rp.Abort, match="rounded corners"):
        rs.load_scoop_plan(smooth)
    assert rs.main(["--plan", str(smooth)]) == 2
    with pytest.raises(rp.Abort, match="blended run"):
        rs.load_scoop_plan(_doc(tmp_path, edit=lambda d: d["waypoints"][2].update(combo_group="blend1")))


@pytest.mark.parametrize("over, why", [
    (dict(max_joint_speed_rad_s=1.0), "max_joint_speed_rad_s = 1.0"),
    (dict(body_joint_speed_rad_s=0.8), "body_joint_speed_rad_s"),
    (dict(arm_velocity_feed_forward=True), "feed-forward"),
    (dict(smooth_timing=dict(on=True)), "rounded corners"),
    (dict(plan="another_plan.json"), "not of scoop.json"),
    (dict(tool="revf2_b"), "tool"),
    (dict(robot_self_contacts=["a x b"]), "contacts"),
    (dict(max_tracking_error_rad=0.054), "tracking error"),
    (dict(least_margin=dict(env=dict(distance_m=0.04, required_m=0.05))), "clearance")])
def test_replay_report_must_back_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         caplog: pytest.LogCaptureFixture, over: dict, why: str) -> None:
    plan, robot = _doc(tmp_path), SimRobot()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, "--replay-report", str(_report(plan, **over))) == 2
    assert robot.log == [] and why in caplog.text
    assert rs.main(["--plan", str(plan), "--replay-report", str(_report(plan, **over))]) == 2      # dry run too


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
    assert robot.log == ["drive:+0.000,+0.000,-90.0"]                  # stopped after the first leg, no arm move


def test_pose_source_inside_the_budget_does_not_ask(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    caplog: pytest.LogCaptureFixture) -> None:
    robot = SimRobot(pose_error=(0.005, -0.005, math.radians(0.3)))     # per leg; three legs stay inside
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot, "--pose-call", "Slam.get_pose") == 0
    assert "pose" not in robot.operator.asked and "recheck" not in robot.operator.asked
    assert "pose source: Slam.get_pose" in caplog.text and caplog.text.count("inside the budget") == 3


@pytest.mark.parametrize("error", [(0.04, 0.0, 0.0), (0.0, -0.035, 0.0), (0.0, 0.0, math.radians(2.5))])
def test_pose_outside_the_budget_stops_and_asks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                caplog: pytest.LogCaptureFixture, error: tuple) -> None:
    robot = SimRobot(pose_error=error)
    with caplog.at_level("WARNING", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot, "--pose-call", "Slam.get_pose",
                    operator=Operator(recheck="go on")) == 2
    assert "OUTSIDE the budget" in caplog.text
    assert robot.log == ["drive:+0.000,+0.000,-90.0"]                  # no arm move after the bad stop

    robot = SimRobot(pose_error=error)

    def put_back() -> str:             # the operator moves the chassis onto its mark, then asks for a new reading
        robot.pose, robot.pose_error = [MAP_START[0], MAP_START[1], MAP_START[2] - math.pi / 2], (0.0, 0.0, 0.0)
        return rs.RECHECK
    assert _run(monkeypatch, _doc(tmp_path), robot, "--pose-call", "Slam.get_pose",
                operator=Operator(recheck=put_back)) == 0
    assert robot.operator.asked.count("recheck") == 1


def test_recheck_without_moving_the_chassis_asks_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = SimRobot(pose_error=(0.05, 0.0, 0.0))
    answers = iter([rs.RECHECK, rs.RECHECK, "stop"])
    assert _run(monkeypatch, _doc(tmp_path), robot, "--pose-call", "Slam.get_pose",
                operator=Operator(recheck=lambda: next(answers))) == 2
    assert robot.operator.asked.count("recheck") == 3 and robot.log == ["drive:+0.000,+0.000,-90.0"]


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


def test_dry_run_prints_phases_durations_lip_depth_and_warnings(tmp_path: Path,
                                                               caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert rs.main(["--plan", str(_doc(tmp_path)), "--scoops", "A"]) == 0
    text = caplog.text
    for phase in ("TURN_TO_BIN", "UNFOLD", "CARRY", "DRIVE_TO_BIN", "HOVER", "PLUNGE", "PUSH", "BACK_OFF"):
        assert f"  {phase} " in text
    assert "DRY RUN" in text and "no gripper" in text and "waypoints" in text and " s, " in text
    assert "lip 80 mm under the surface" in text and "deepest lip 0.18 m below the rim" in text
    assert "bin height 30.0 in" in text and "no cutout" in text and "0.1 m below the rim" in text
    assert "WARNINGS" in text and "confirm each against the real bin" in text
    assert "[in the bin]" in text and "with the arms moving" in text
    caplog.clear()
    with caplog.at_level("INFO", logger="g2_scoop"):
        assert rs.main(["--plan", str(_doc(tmp_path)), "--until", "DRIVE_TO_BIN"]) == 0
    assert "HOVER" not in caplog.text and "The plan's bin and dig" not in caplog.text
