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
class SimRobot:
    """Joints move toward the last requested targets at the requested speeds; time passes only in time.sleep
    (and in a blocking request). `factor` makes a joint faster or slower than asked: early or late. `offset`
    makes a joint head for a place beside each waypoint (not for a hold request): off the line. `steady` is a
    constant error of the joints against what they are asked (rad, per joint or one number for all): what a real
    arm under gravity shows. `fault` breaks the joint states from the moment its `when(robot)` is true: kind
    "nan", "inf", "missing", "text" (for `joint`), "short" (one state only) or "raise"."""

    def __init__(self, factor: dict | None = None, blocking: bool = False, read_cost: float = 0.0,
                 end_models: dict | None = NO_GRIPPER, arm_type: str | None = "crs", drift: dict | None = None,
                 pose_error: tuple = (0.0, 0.0, 0.0), offset: dict | None = None, steady: dict | float = 0.0,
                 fault: dict | None = None) -> None:
        self.q = {n: 0.0 for n in rp.COMMANDED}
        self.target, self.vel = dict(self.q), {n: 0.0 for n in rp.COMMANDED}
        self.factor, self.blocking, self.read_cost = factor or {}, blocking, read_cost
        self.offset = offset or {}
        self.steady = steady if isinstance(steady, dict) else {n: steady for n in rp.COMMANDED}
        self.fault, self.faulted = fault, False
        self.drift = drift or {}                 # joint -> rad/s it creeps at while a chassis leg runs
        self.end_models, self.arm_type = end_models, arm_type
        self.t, self.log, self.trace, self.sent_at = 0.0, [], [], []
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
            self.trace.append(self.measured())

    def measured(self) -> tuple[float, ...]:
        return tuple(self.q[n] + self.steady.get(n, 0.0) for n in rp.COMMANDED)

    def get_joint_states(self) -> dict:
        self.advance(self.read_cost)
        states = [{"name": n, "motor_position": v} for n, v in zip(rp.COMMANDED, self.measured())]
        f = self.fault
        if f and (self.faulted or f["when"](self)):
            if f["kind"] == "frozen":            # finite, but the same values from now on
                self.frozen = states if not self.faulted else self.frozen
                self.faulted = True
                return {"states": self.frozen}
            self.faulted = True
            if f["kind"] == "raise":
                raise RuntimeError("DDS read timed out")
            if f["kind"] == "short":
                return {"states": states[:1]}
            k = rp.COMMANDED.index(f["joint"])
            if f["kind"] == "missing":
                del states[k]
            else:
                states[k]["motor_position"] = dict(nan=math.nan, inf=math.inf, text="n/a")[f["kind"]]
        return {"states": states}

    def joint_control_request(self, req) -> int:
        assert req.life_time > 0 and list(req.joint_names) == rp.COMMANDED
        assert len(req.joint_positions) == len(req.joint_velocities) == len(rp.COMMANDED)
        assert all(math.isfinite(v) for v in (*req.joint_positions, *req.joint_velocities))
        assert max(req.joint_velocities) <= rp.MAX_SPEED + 1e-9
        if "HOLD" not in req.detail and "settle" not in req.detail:
            self.peak_speed = max(self.peak_speed, max(req.joint_velocities))
        self.target.update((n, p - self.steady.get(n, 0.0) * ("HOLD" in req.detail))
                           for n, p in zip(req.joint_names, req.joint_positions))
        self.vel.update(zip(req.joint_names, req.joint_velocities))
        if "HOLD" not in req.detail:
            for n, off in self.offset.items():
                self.target[n] += off
                self.vel[n] = max(self.vel[n], 0.05)
        self.log.append(req.detail)
        self.sent_at.append((self.t, req.detail))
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
         scoops: str | None = "A", report: bool = True, pnc_lag: int = 3, pnc_state: int = 9,
         camera: str | None = "none") -> int:
    operator = operator or Operator()
    _install(monkeypatch, robot, operator, pnc_lag, pnc_state)
    args = ["--plan", str(plan), "--execute", "--control-mode", str(SERVO_MODE), *extra]
    if scoops:
        args += ["--scoops", scoops]
    if camera:
        args += ["--camera", camera]
    if report and "--replay-report" not in extra:
        args += ["--replay-report", str(_report(plan))]
    robot.operator = operator
    return rs.main(args)


def _at_carry(robot: SimRobot) -> None:
    """Put the fake robot on the posture where DRIVE_TO_BIN starts."""
    robot.q.update({R1: 0.6, L1: -0.6, B5: 0.1, R4: -0.2})
    robot.target = dict(robot.q)


def _worst(robot: SimRobot, plan: Path) -> float:
    """Largest true deviation of the fake joints from the line of a one-move plan, over every time step, as a
    share of the plan's bound."""
    seg = rs.load_scoop_plan(plan).segs[0]
    line = rs.Line(seg.qa, seg.qb, seg.rows)
    return max(line.dev(q)[0] for q in robot.trace[::3])


def _first(text: str):
    return lambda robot: any(text in e for e in robot.log)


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
    (dict(j7_deg=120.0, camera="forearm"), True), (dict(j7_deg=120.0, camera="none"), True),   # no mount on the flange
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
        assert "g2_scoop:HOLD" not in robot.log and "cancel" not in robot.log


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
    robot.q[R2] = robot.target[R2] = 0.06
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot) == 2
    assert robot.log == [] and "nothing was sent" in caplog.text and R2 in caplog.text


def test_small_start_offset_is_settled_before_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = SimRobot()
    robot.q[R2] = robot.target[R2] = 0.04          # inside the plan's bound, but more than a move may end with
    assert _run(monkeypatch, _doc(tmp_path), robot, "--until", "CARRY") == 0
    assert robot.log[0] == "g2_scoop:settle:TURN_TO_BIN" and robot.log[1].startswith("drive:")


# ---- 2. dense waypoints in step, watched against the line ---------------------------------------------------------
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


def test_spacing_and_speeds_come_from_the_plans_bound(tmp_path: Path) -> None:
    seg = rs.load_scoop_plan(_one_move(tmp_path)).segs[0]
    d = rs.dense(seg, 0.15)
    # farthest joint 1.0 rad; by the cap of 0.05 rad per joint the move is 20 bounds long: 200 waypoints
    assert d.travel == pytest.approx(20.0) and d.n == 200 and d.spacing == pytest.approx(0.005)
    assert max(d.velocities) == pytest.approx(0.15) and d.duration == pytest.approx(1.0 / 0.15)
    v = dict(zip(rp.COMMANDED, d.velocities))
    assert v[R2] == pytest.approx(0.075) and v[B5] == pytest.approx(0.03)        # in proportion: they arrive together
    tight = rs.dense(rs.load_scoop_plan(_one_move(tmp_path, [_row(R1=40.0, L1=40.0)])).segs[0], 0.15)
    assert tight.travel > 80 and tight.n == math.ceil(tight.travel / rs.SPACING_SHARE)
    # a tight move is slowed: between two joint state reads the joints travel READ_SHARE of the bound at most
    assert tight.travel / tight.duration * rs.STATE_PERIOD == pytest.approx(rs.READ_SHARE)
    assert max(tight.velocities) < 0.07
    vt = dict(zip(rp.COMMANDED, tight.velocities))
    assert vt[R2] == pytest.approx(vt[R1] / 2) and vt[B5] == pytest.approx(vt[R1] / 5)
    assert rs.dense(seg, 0.5).duration == pytest.approx(1.0 / 0.25)       # the cap for any joint slows it too


@pytest.mark.parametrize("speed", [0.15, 0.1, 0.05, 0.03, 0.012, 0.005])
def test_speeds_stay_in_proportion_at_any_speed(tmp_path: Path, speed: float) -> None:
    d = rs.dense(rs.load_scoop_plan(_one_move(tmp_path)).segs[0], speed)
    v = dict(zip(rp.COMMANDED, d.velocities))
    assert v[R1] == pytest.approx(speed) and v[R2] == pytest.approx(speed / 2) and v[B5] == pytest.approx(speed / 5)
    assert v[R4] <= speed                                                  # a joint that does not move


def test_a_move_too_tight_to_drive_is_refused(tmp_path: Path) -> None:
    with pytest.raises(rp.Abort, match="more clearance"):
        rs.plan_steps(rs.load_scoop_plan(_one_move(tmp_path, [_row(R1=30000.0)])), 0.15)
    with pytest.raises(rp.Abort, match="no room"):
        rs.load_scoop_plan(_one_move(tmp_path, tamper=None, rows=None) if False else _doc(
            tmp_path, edit=lambda d: d["segments"][2]["sync"].update(rows=None, blocked="a x b at 9 mm")))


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


@pytest.mark.parametrize("blocking", [False, True])
def test_in_step_move_is_sent_as_dense_waypoints_in_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         blocking: bool) -> None:
    """With a controller that returns at once and with one that blocks until the joints are there."""
    plan, robot = _one_move(tmp_path), SimRobot(blocking=blocking)
    assert _run(monkeypatch, plan, robot) == 0
    assert robot.sent("REACH") == [f"g2_scoop:REACH[{k}/200]" for k in range(1, 201)]
    assert robot.q[R1] == pytest.approx(1.0, abs=0.002) and robot.q[B5] == pytest.approx(0.2, abs=0.002)
    assert robot.peak_speed == pytest.approx(0.15)                      # the default speed
    assert _worst(robot, plan) < 0.05                                   # joints in step stay on the line
    assert robot.log[-1] == "g2_scoop:REACH[200/200]"


@pytest.mark.parametrize("speed", ["0.15", "0.1", "0.05", "0.03", "0.012"])
def test_a_healthy_robot_runs_the_cycle_at_low_speeds_too(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                          speed: str) -> None:
    robot = SimRobot()
    assert _run(monkeypatch, _doc(tmp_path), robot, "--speed", speed, "--no-step", "--i-have-run-this-before") == 0
    assert "g2_scoop:HOLD" not in robot.log and "cancel" not in robot.log
    assert robot.peak_speed == pytest.approx(float(speed))
    assert robot.q[R1] == pytest.approx(0.7, abs=0.002) and robot.q[B5] == pytest.approx(0.1, abs=0.002)


@pytest.mark.parametrize("joint, factor", [(R1, 2.5), (L1, 2.5), (R2, 3.0), (B5, 4.0)])
def test_a_joint_arriving_early_cannot_get_far_off_the_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                           joint: str, factor: float) -> None:
    """A fast joint reaches each waypoint early and waits there: it cannot be farther off the line than the
    waypoint is ahead."""
    plan = _one_move(tmp_path)
    seg = rs.load_scoop_plan(plan).segs[0]
    # sent as ONE request, this joint would be at its goal with the others at 1 / factor of the way: far off
    k = rp.COMMANDED.index(joint)
    one_piece = tuple(b if i == k else b / factor for i, b in enumerate(seg.qb))
    assert rs.deviation(one_piece, seg.qa, seg.qb, seg.rows)[0] > 1.5
    robot = SimRobot(factor={joint: factor})
    assert _run(monkeypatch, plan, robot) == 0
    assert _worst(robot, plan) <= 0.2


@pytest.mark.parametrize("joint, factor", [(R2, 0.4), (R1, 0.5), (B5, 0.25)])
def test_a_slow_joint_is_waited_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, joint: str, factor: float) -> None:
    """A waypoint is sent only while the measured joints are near it, so one slow joint holds the stream back:
    the others wait for it instead of arriving first."""
    plan = _one_move(tmp_path)
    seg = rs.load_scoop_plan(plan).segs[0]
    k = rp.COMMANDED.index(joint)
    one_piece = tuple(b * factor if i == k else b for i, b in enumerate(seg.qb))     # the others there, this one not
    assert rs.deviation(one_piece, seg.qa, seg.qb, seg.rows)[0] > 1.0
    robot = SimRobot(factor={joint: factor})
    assert _run(monkeypatch, plan, robot) == 0
    assert _worst(robot, plan) <= rs.SEND_SHARE
    assert robot.t > 2.0 + 1.3 * (1.0 / 0.15)                           # the whole move took longer (2 s: start-up)


@pytest.mark.parametrize("joint", [B5, L1, R2])
def test_a_joint_that_stops_ends_the_run_inside_the_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                          caplog: pytest.LogCaptureFixture, joint: str) -> None:
    plan = _one_move(tmp_path)
    robot = SimRobot(factor={joint: 0.0})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == 2
    # the only joint of this move that travels stands still: no reading changes, which ends the run first
    assert ("no progress" in caplog.text or "left the in-step line" in caplog.text or "no joint moves" in caplog.text)
    assert robot.log[-1] == "g2_scoop:HOLD"
    assert len(robot.sent("REACH")) < 200 * 0.2                         # early in the move
    assert _worst(robot, plan) <= 1.0


@pytest.mark.parametrize("joint, offset", [(R1, 0.07), (R1, -0.07), (B5, 0.07), (R4, -0.07), (R2, 0.07)])
def test_a_joint_leaving_the_line_is_stopped_inside_the_plans_bound(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                    caplog: pytest.LogCaptureFixture, joint: str,
                                                                    offset: float) -> None:
    """A joint that heads 0.07 rad beside its waypoints (R4 is not meant to move at all): past the plan's bound
    if nobody stops it. The monitor stops it at ABORT_SHARE of the bound."""
    plan = _one_move(tmp_path)
    robot = SimRobot(offset={joint: offset})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == 2
    assert "left the in-step line" in caplog.text and joint in caplog.text
    assert robot.log[-1] == "g2_scoop:HOLD"                             # nothing more of the path after the stop
    worst = _worst(robot, plan)
    assert rs.ABORT_SHARE - 0.01 < worst <= rs.ABORT_SHARE + rs.READ_SHARE     # at the abort limit, inside the plan's bound
    robot.advance(2.0)                                                  # and it stays there
    assert _worst(robot, plan) == pytest.approx(worst, abs=0.02)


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
    assert "left the in-step line" in caplog.text and R4 in caplog.text and robot.log[-1] == "g2_scoop:HOLD"
    assert rs.ABORT_SHARE - 0.01 < _worst(robot, plan) <= 1.0 and abs(robot.q[R4]) < 0.0125


def test_a_robot_that_does_not_move_times_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              caplog: pytest.LogCaptureFixture) -> None:
    robot = SimRobot(factor={n: 0.0 for n in rp.COMMANDED})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 2
    # waypoints are sent only while the joints are within SEND_SHARE of them: the stream stops after a few
    assert "no joint moves" in caplog.text and 1 <= len(robot.sent("REACH")) <= rs.SEND_SHARE / rs.SPACING_SHARE + 1
    assert robot.sent_at[-1][0] - robot.sent_at[0][0] <= rs.FROZEN + 0.2  # held 0.3 s after the first waypoint
    assert robot.log[-1] == "g2_scoop:HOLD"


def test_slow_joint_state_reads_stop_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                             caplog: pytest.LogCaptureFixture) -> None:
    robot = SimRobot(read_cost=0.05)        # 0.05 s per read: at 0.15 rad/s the joints travel 0.15 of the bound
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 2
    assert "too slowly" in caplog.text and len(robot.sent("REACH")) <= 2 and robot.log[-1] == "g2_scoop:HOLD"
    robot = SimRobot(read_cost=0.008)       # 18 ms between reads with the runner's own pause: fine
    assert _run(monkeypatch, _one_move(tmp_path), robot) == 0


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
    assert "must hold during the chassis leg" in caplog.text
    assert robot.log == ["drive:+0.000,+0.000,-90.0", "g2_scoop:HOLD", "cancel"]
    assert rs.ABORT_SHARE * rs.JOINT_CAP < abs(robot.q[R4]) <= rs.JOINT_CAP


def test_hold_posture_is_checked_before_a_chassis_leg_starts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                             caplog: pytest.LogCaptureFixture) -> None:
    """BACK_OFF has a tighter bound than the PUSH before it. PUSH ends within BACK_OFF's bound too, so a healthy
    robot goes on; a robot whose steady error does not fit BACK_OFF is stopped in PUSH: the leg never starts."""
    plan = _doc(tmp_path, edit=_set_rows(7, [_row(R4=150.0)]))          # BACK_OFF: 5.3 mrad on R4 is the abort limit
    for steady, code in ((0.004, 0), (0.0062, 2)):
        robot = SimRobot(steady={R4: steady})
        _at_carry(robot)
        robot.q.update({R2: -0.2, R4: -0.5})
        robot.target = dict(robot.q)
        with caplog.at_level("ERROR", logger="g2_scoop"):
            assert _run(monkeypatch, plan, robot, "--from", "PUSH") == code
        assert ("drive:-0.500,+0.000,+0.0" in robot.log) == (code == 0)
        assert "cancel" not in robot.log
    assert "do not come to rest on the end posture" in caplog.text and "of the next step's" in caplog.text
    # an arm that sags while the runner waits for the operator before the leg: the leg is not sent
    robot = SimRobot()
    _at_carry(robot)
    robot.q.update({R2: -0.2, R4: -0.5, R1: 0.7})
    robot.target = dict(robot.q)

    def sag() -> str:
        robot.q[R4] += 0.006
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
    assert all(e.startswith("g2_scoop:DRIVE_TO_BIN~arms[") for e in robot.log[:i]) and i > 5
    assert not [e for e in robot.log[i + 1:] if e.startswith("g2_scoop:")]


def test_combined_leg_starts_the_chassis_then_moves_the_arms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    robot = SimRobot()
    assert _run(monkeypatch, _doc(tmp_path), robot, "--until", "HOVER") == 0
    i = robot.log.index("drive:+0.500,+0.000,+0.0")
    assert robot.log[i + 1].startswith("g2_scoop:DRIVE_TO_BIN[1/") and "cancel" not in robot.log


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
    assert "g2_scoop:HOLD" not in robot.log and "cancel" not in robot.log and not robot.log[0].startswith("g2_scoop:settle")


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
    "move": ("one", (), _first("REACH[20/"), 9),
    "settle": ("one", (), _first("settle"), 9),
    "chassis leg": ("doc", (), _first("drive:+0.000"), 2),
    "combo": ("doc", ("--from", "DRIVE_TO_BIN"), _first("DRIVE_TO_BIN[5/"), 2),
    "hold watch after the arms of a combo": ("doc", ("--from", "DRIVE_TO_BIN"), _first("DRIVE_TO_BIN[40/"), 2),
    "before the first move": ("one", (), lambda robot: True, 9),
}


@pytest.mark.parametrize("loop", list(LOOPS))
@pytest.mark.parametrize("joint", [rp.COMMANDED[0], rp.COMMANDED[11], B5, rp.COMMANDED[-1]])
@pytest.mark.parametrize("kind", ["nan", "inf", "missing"])
def test_a_joint_reading_that_is_not_a_finite_number_aborts_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                    caplog: pytest.LogCaptureFixture, loop: str,
                                                                    joint: str, kind: str) -> None:
    which, extra, when, pnc_state = LOOPS[loop]
    plan = _one_move(tmp_path) if which == "one" else _doc(tmp_path)
    robot = SimRobot(fault=dict(kind=kind, joint=joint, when=when))
    if loop == "settle":
        robot.q[R2] = robot.target[R2] = 0.04
    if "DRIVE_TO_BIN" in extra:
        _at_carry(robot)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, *extra, pnc_state=pnc_state) == 2
    assert robot.faulted and caplog.text.count("ABORT") == 1 and joint in caplog.text
    assert ("not a finite number" in caplog.text) or ("lack" in caplog.text)
    n = len(robot.log)
    if loop == "before the first move":
        assert robot.log == [] and "nothing was sent" in caplog.text
        return
    # nothing of the path after the bad reading: a hold at the last good reading, the chassis cancelled
    assert "last good joint reading" in caplog.text
    assert robot.log[-1:] == ["g2_scoop:HOLD"] if which == "one" else robot.log[-2:] == ["g2_scoop:HOLD", "cancel"]
    assert all(math.isfinite(v) for v in robot.target.values())
    sent_after = [e for e in robot.log[:-2] if "[" in e]
    if loop == "move":
        assert len(sent_after) <= 21
    assert n == len(robot.log)


@pytest.mark.parametrize("kind", ["raise", "short", "text"])
@pytest.mark.parametrize("loop", ["move", "chassis leg", "combo"])
def test_a_read_that_fails_holds_at_the_last_good_reading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                          caplog: pytest.LogCaptureFixture, capsys, kind: str,
                                                          loop: str) -> None:
    which, extra, when, pnc_state = LOOPS[loop]
    plan = _one_move(tmp_path) if which == "one" else _doc(tmp_path)
    robot = SimRobot(fault=dict(kind=kind, joint=R1, when=when))
    if "DRIVE_TO_BIN" in extra:
        _at_carry(robot)
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot, *extra, pnc_state=pnc_state) == 2
    assert "last good joint reading" in caplog.text
    assert robot.log[-1:] == ["g2_scoop:HOLD"] if which == "one" else robot.log[-2:] == ["g2_scoop:HOLD", "cancel"]
    assert "Traceback" not in caplog.text + "".join(capsys.readouterr())


# ---- every way out of a run stops the robot and says so -----------------------------------------------------------
def test_abort_message_says_which_move_where_what_was_done_and_what_next(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                        caplog: pytest.LogCaptureFixture) -> None:
    plan = _doc(tmp_path)

    class Late(SimRobot):
        def joint_control_request(self, req) -> int:
            self.offset = {R1: -0.07} if "PLUNGE[" in req.detail else {}
            return super().joint_control_request(req)
    robot = Late()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, plan, robot) == 2
    text = caplog.text
    assert "ABORT in move 6 of 8 (PLUNGE)" in text and "% of the move, waypoint" in text
    assert "The arms were asked to hold at the posture measured now" in text and "chassis" in text
    assert "Next:" in text and "E-STOP" in text and "--from PHASE" in text and R1 in text
    assert text.count("ABORT") == 1 and robot.log[-2] == "g2_scoop:HOLD"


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
    assert robot.log == ["drive:+0.000,+0.000,-90.0", "g2_scoop:HOLD", "cancel"]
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
    assert robot.log[-2:] == ["g2_scoop:HOLD", "cancel"] and "before move 4 of 8 (DRIVE_TO_BIN) was sent" in caplog.text


def test_ctrl_c_and_unexpected_errors_stop_the_robot_without_a_traceback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                         caplog: pytest.LogCaptureFixture, capsys) -> None:
    class Breaks(SimRobot):
        error: BaseException = KeyboardInterrupt()

        def joint_control_request(self, req) -> int:
            if "REACH[30/" in req.detail:
                raise self.error
            return super().joint_control_request(req)

    for error, code, why in ((KeyboardInterrupt(), 130, "stopped by the operator"),
                             (ZeroDivisionError("division by zero"), 3, "unexpected error, ZeroDivisionError"),
                             (RuntimeError("DDS gone"), 3, "unexpected error, RuntimeError: DDS gone")):
        robot = Breaks()
        robot.error = error
        caplog.clear()
        with caplog.at_level("ERROR", logger="g2_scoop"):
            assert _run(monkeypatch, _one_move(tmp_path), robot) == code
        assert why in caplog.text and "ABORT in move 1 of 1 (REACH)" in caplog.text and "Next:" in caplog.text
        assert robot.log[-1] == "g2_scoop:HOLD" and "No chassis leg had been started" in caplog.text
        assert "Traceback" not in caplog.text + "".join(capsys.readouterr())


def test_a_hold_that_cannot_be_sent_is_said(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                            caplog: pytest.LogCaptureFixture) -> None:
    class Dead(SimRobot):
        def joint_control_request(self, req) -> int:
            if "REACH[30/" in req.detail or "HOLD" in req.detail:
                raise RuntimeError("link down")
            return super().joint_control_request(req)
    robot = Dead()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 3
    assert "The hold request FAILED" in caplog.text and "E-STOP" in caplog.text and "g2_scoop:HOLD" not in robot.log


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
    assert robot.peak_speed == pytest.approx(rs.READ_SHARE * rs.JOINT_CAP / rs.STATE_PERIOD)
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


def _hold(value, i: int = 6):
    return lambda d: d["waypoints"][i].update(hold_s=value)


def _gap(robot: SimRobot, a: str, b: str) -> float:
    """s between the last waypoint sent of move a and the first of move b."""
    return (min(t for t, e in robot.sent_at if e.startswith(f"g2_scoop:{b}["))
            - max(t for t, e in robot.sent_at if e.startswith(f"g2_scoop:{a}[")))


def test_the_arms_rest_on_a_waypoint_as_long_as_the_plan_asks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              caplog: pytest.LogCaptureFixture) -> None:
    """hold_s of a waypoint (the end of a tip): nothing is sent for that long after the move has arrived."""
    gaps = {}
    for hold in (None, 0.5):
        plan = _doc(tmp_path, edit=_hold(hold) if hold else None, name=f"hold_{hold}.json")
        robot = SimRobot()
        assert _run(monkeypatch, plan, robot, "--no-step", "--i-have-run-this-before") == 0
        assert "g2_scoop:HOLD" not in robot.log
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
            done = [t for t, e in self.sent_at if e.startswith("g2_scoop:PLUNGE[")]
            if done and self.t - done[-1] > 1.0 and not getattr(self, "slipped", False):
                self.q[R4] += 1.5 * rs.JOINT_CAP            # one second into the rest a joint gives way
                self.target[R4], self.slipped = self.q[R4], True
            return super().get_joint_states()

    robot = Slipping()
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path, edit=_hold(2.0)), robot, "--no-step", "--i-have-run-this-before") != 0
    assert "left the posture they rest on after PLUNGE" in caplog.text and "in the rest after move" in caplog.text
    assert robot.sent("PUSH") == [] and robot.log[-2:] == ["g2_scoop:HOLD", "cancel"]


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
    assert [e for e in robot.log if "[" in e or e.startswith("drive:")] == ["drive:+0.000,+0.000,-90.0"]   # no arm move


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
    assert [e for e in robot.log if "[" in e or e.startswith("drive:")] == ["drive:+0.000,+0.000,-90.0"]   # no arm move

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
    assert not [e for e in robot.log if "[" in e]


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
    assert "DRY RUN" in text and "no gripper" in text and "waypoints" in text and " s, " in text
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
@pytest.mark.parametrize("at", ["REACH[5/", "REACH[20/", "REACH[60/"])
def test_readings_that_stop_changing_in_a_move_abort_within_the_frozen_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                            caplog: pytest.LogCaptureFixture, at: str) -> None:
    """Finite but frozen joint states: the arm moves on and nobody sees where."""
    robot = SimRobot(fault=dict(kind="frozen", when=_first(at)))
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _one_move(tmp_path), robot) == 2
    assert caplog.text.count("ABORT") == 1 and "have not changed at all" in caplog.text
    froze = next(i for i, e in enumerate(robot.log) if at in e)
    t_froze = next(t for t, e in robot.sent_at if at in e)
    assert robot.log[-1] == "g2_scoop:HOLD"
    assert rs.FROZEN <= robot.sent_at[-1][0] - t_froze <= rs.FROZEN + 0.1          # the hold, s after the freeze
    assert len(robot.log) - froze < 40


@pytest.mark.parametrize("speed", ["0.15", "0.05", "0.03", "0.012"])
@pytest.mark.parametrize("steady", [0.0, 0.002])
def test_a_healthy_slow_run_never_counts_as_frozen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, speed: str,
                                                   steady: float) -> None:
    robot = SimRobot(steady=steady)
    assert _run(monkeypatch, _doc(tmp_path), robot, "--speed", speed) == 0


def test_an_arm_that_reads_the_same_during_a_chassis_leg_is_not_taken_for_frozen(tmp_path: Path,
                                                                               monkeypatch: pytest.MonkeyPatch,
                                                                               caplog: pytest.LogCaptureFixture) -> None:
    """A still arm may read the same, so a reading that freezes during a leg is NOT caught there (stated in the
    docs): the leg is finished, and the next arm move stops by it."""
    robot = SimRobot(fault=dict(kind="frozen", when=_first("drive:+0.000")))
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
    """The same requests as before (hold, then the cancel call); only the message changes: it must not say that the
    chassis task was cancelled when cancel_task raised."""
    def cancel_task(self):
        self.robot.log.append("cancel")
        raise RuntimeError("PNC is not answering")
    monkeypatch.setattr(PosePnc, "cancel_task", cancel_task)
    robot = SimRobot(drift={R4: 0.05})
    with caplog.at_level("ERROR", logger="g2_scoop"):
        assert _run(monkeypatch, _doc(tmp_path), robot, pnc_state=2) == 2                  # 2: still driving
    assert robot.log == ["drive:+0.000,+0.000,-90.0", "g2_scoop:HOLD", "cancel"]
    assert "The chassis cancel FAILED (RuntimeError: PNC is not answering)" in caplog.text
    assert "hardware E-STOP now" in caplog.text and "chassis task was cancelled" not in caplog.text
