"""Physics replay of waypoints.json in MuJoCo.

Mimics how GDK will execute it: joint-space moves between waypoints, every joint
synchronised, peak joint speed capped (default 0.3 rad/s, the GDK examples' value),
gripper moved between waypoints. Logs robot<->workcell contacts, self contacts,
tracking error, and records a video.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

import flow
import g2_model
import ik
import render
from gdk.plan_hash import plan_hash

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
MAX_JOINT_SPEED = float(os.environ.get("MAX_JOINT_SPEED", "0.5"))   # rad/s
BASE_LIN_SPEED = float(os.environ.get("BASE_LIN_SPEED", "0.5"))    # m/s, chassis translation
BASE_YAW_SPEED = float(os.environ.get("BASE_YAW_SPEED", "1.0"))     # rad/s, chassis rotation
BODY_JOINT_SPEED = float(os.environ.get("BODY_JOINT_SPEED", "0.5"))  # rad/s, legs/waist carry the upper body
BASE_LIN_ACCEL = float(os.environ.get("BASE_LIN_ACCEL", "0.5"))   # m/s^2, chassis ramp
BASE_YAW_ACCEL = float(os.environ.get("BASE_YAW_ACCEL", "1.0"))   # rad/s^2
MIN_MOVE_TIME = 0.5     # s, shortest move
GRIPPER_TIME = 1.0      # s per open/close
SETTLE_TIME = 0.15      # s hold at each waypoint (longer where the waypoint has hold_s)
KP, KV = 30000.0, 2500.0  # waist/leg servo gains (stiff high-ratio actuators)
MOTION_OUT = os.environ.get("MOTION_OUT", "")
# SIMULATION ONLY, off by default: lead the arm servos' targets by kv / kp times the planned joint speed. Together
# with MAX_JOINT_SPEED above 0.5 rad/s it is for studies in this replay; the GDK runner keeps its own 0.5 rad/s.
ARM_VELOCITY_FF = os.environ.get("ARM_VELOCITY_FF", "0") == "1"
MAX_JOINT_ACCEL = float(os.environ.get("MAX_JOINT_ACCEL", "3.0"))   # rad/s^2, smooth runs (plans with timing.smooth)
CORNER = 0.4                    # share of the shorter neighbouring leg over which a waypoint corner is rounded
VIDEO_FPS = 30
# kg of product in each scoop of a scoop plan, held from the start to the end (the worst case: the real load
# is there only between the dig and the dump). It sits at the centroid of a struck-full bowl and, unlike the
# robot's own links, is not gravity compensated: the servos have to hold it.
PAYLOAD_KG = float(os.environ.get("PAYLOAD_KG", "0"))


def add_servos(spec: mujoco.MjSpec, joints: list[str]) -> None:
    for name in joints:
        a = spec.add_actuator()
        a.name = f"pos_{name}"
        a.target = name
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        if name in ("base_x", "base_y", "base_yaw"):
            kp, kv = 40000.0, 4000.0       # chassis servo (driven as a whole)
        elif "gripper" in name:
            kp, kv = 20.0, 1.0
        elif "body" in name:
            kp, kv = KP, KV
        elif name[-1] in "567" or "head" in name:   # wrist / head joints
            kp, kv = 1000.0, 60.0
        else:                                         # shoulder / elbow
            kp, kv = 4000.0, 300.0
        a.gainprm[0] = kp
        a.biasprm[:3] = [0.0, -kp, -kv]


def build() -> tuple[mujoco.MjModel, list[str]]:
    model = g2_model.build_model()
    spec = mujoco.MjSpec.from_string(Path(g2_model.BUILD / "g2_workcell.xml").read_text())
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    for b in spec.bodies:
        if b.name not in ("world",):
            b.gravcomp = 1.0  # the real controller compensates gravity
    for j in spec.joints:
        if j.name.startswith("idx"):
            j.armature = 0.05 if "gripper" in j.name else 0.2   # geared-motor rotor inertia
            j.damping = [0.05 if "gripper" in j.name else 1.0, 0, 0]
    if PAYLOAD_KG > 0:
        if g2_model.HAS_GRIPPER:
            raise ValueError("PAYLOAD_KG needs a scoop tool (G2_TOOL)")
        for side in ("r", "l"):
            doc = g2_model.load_tool_proxy(side)
            b = spec.body(f"arm_{side}_end_link").add_body()
            b.name = f"payload_{side}"
            b.mass = PAYLOAD_KG
            b.ipos = g2_model.tool_side_map(doc, side) @ np.array(doc["payload_for_the_sim"]["struck_centroid_m"], float)
            b.inertia = [PAYLOAD_KG * 0.05**2] * 3      # a lump about 0.1 m across
            b.explicitinertial = True
            b.gravcomp = 0.0
    joints = ik.BASE + ik.BODY + ik.ARM_R + ik.ARM_L + ik.HEAD + ([ik.GRIP_R, ik.GRIP_L] if g2_model.HAS_GRIPPER else [])
    add_servos(spec, joints)
    return spec.compile(), joints


def _smooth(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)  # smoothstep: zero velocity at both ends


def _smooth_inv(y: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _smooth(mid) < y else (lo, mid)
    return 0.5 * (lo + hi)


def schedule(wps: list[dict], joints: list[str], smooth: bool = False) -> list[tuple]:
    """Piecewise timing: duration of each move = max joint travel / speed (min MIN_MOVE_TIME).

    Waypoints sharing a ``combo_group`` (arms moving during a chassis leg) form ONE smooth move:
    a single smoothstep over the group drives both the chassis and the arm path through its
    via-points, so nothing stops at the inner via-points. Such keys carry a 4th element
    (T0, T1, s0, s1) used by target_at.
    """
    keys: list[tuple] = []
    t = 0.0
    q_prev = np.array([wps[0]["joints"][n] for n in joints])
    keys.append((0.0, q_prev, wps[0]["name"]))
    arm_idx = [i for i, n in enumerate(joints) if "gripper" not in n and n not in ik.BASE and n not in ik.BODY]
    body_idx = [i for i, n in enumerate(joints) if n in ik.BODY]
    xy_idx = [joints.index("base_x"), joints.index("base_y")] if "base_x" in joints else []
    yaw_idx = joints.index("base_yaw") if "base_yaw" in joints else None

    def joint_time(q0: np.ndarray, q1: np.ndarray) -> float:
        return max(float(np.max(np.abs(q1[arm_idx] - q0[arm_idx]))) / MAX_JOINT_SPEED,
                   float(np.max(np.abs(q1[body_idx] - q0[body_idx]))) / BODY_JOINT_SPEED if body_idx else 0.0)

    def base_time(q0: np.ndarray, q1: np.ndarray) -> float:
        lin = float(np.linalg.norm(q1[xy_idx] - q0[xy_idx])) if xy_idx else 0.0
        rot = abs(float(q1[yaw_idx] - q0[yaw_idx])) if yaw_idx is not None else 0.0
        # 1.5 / 6: smoothstep peak-speed and peak-accel factors, expressed as an "average speed" time
        t_speed = max(lin / BASE_LIN_SPEED, rot / BASE_YAW_SPEED)
        t_accel = max(np.sqrt(6 * lin / BASE_LIN_ACCEL), np.sqrt(6 * rot / BASE_YAW_ACCEL)) / 1.5
        return max(t_speed, t_accel)

    i = 1
    while i < len(wps):
        group = wps[i].get("combo_group")
        j = i + 1
        while group and j < len(wps) and wps[j].get("combo_group") == group:
            j += 1
        qs = [np.array([w["joints"][n] for n in joints]) for w in wps[i:j]]
        arm_t = [joint_time(q0, q1) for q0, q1 in zip([q_prev] + qs[:-1], qs)]
        busy = max(sum(arm_t), base_time(q_prev, qs[-1]))
        if busy < 1e-4 and len(qs) == 1:
            dur = GRIPPER_TIME
        else:
            dur = max(MIN_MOVE_TIME, 1.5 * busy)   # 1.5: smoothstep peak-speed factor
        dur /= min(float(w.get("speed_scale", 1.0)) for w in wps[i:j])   # a plan may slow a move (scoop dig)
        if len(qs) == 1:
            if smooth:       # ease-in / ease-out peak acceleration 6 dq / T^2 stays under the limit
                dur = max(dur, float(np.sqrt(6.0 * np.max(np.abs(qs[0] - q_prev)) / MAX_JOINT_ACCEL)))
            t += dur
            keys.append((t, qs[0], wps[i]["name"]))
        else:
            t0, total = t, sum(arm_t) or 1.0

            def group_keys(dur: float) -> list[tuple]:
                out, s0 = [], 0.0
                for k, (q, w) in enumerate(zip(qs, wps[i:j])):
                    s1 = 1.0 if k == len(qs) - 1 else s0 + arm_t[k] / total
                    key = (t0 + dur * _smooth_inv(s1), q, w["name"], (t0, t0 + dur, s0, s1))
                    out.append(key + (True,) if smooth else key)
                    s0 = s1
                return out

            gk = group_keys(dur)
            if smooth:       # rounded corners (target_at): measure the joint acceleration and stretch the run to the limit
                for _ in range(2):
                    probe = [(t0, q_prev, "")] + gk
                    ts = np.arange(t0, t0 + dur + 1e-9, 0.004)
                    qq = np.array([target_at(probe, float(x))[0] for x in ts])
                    acc = float(np.max(np.abs(qq[2:] - 2 * qq[1:-1] + qq[:-2])) / 0.004 ** 2) if len(qq) > 2 else 0.0
                    if acc <= MAX_JOINT_ACCEL:
                        break
                    dur *= float(np.sqrt(acc / MAX_JOINT_ACCEL)) * 1.02
                    gk = group_keys(dur)
            keys.extend(gk)
            t = t0 + dur
        t += max(SETTLE_TIME, float(wps[j - 1].get("hold_s", 0.0)))     # a plan may ask for a longer rest (end of a tip)
        keys.append((t, qs[-1], wps[j - 1]["name"]))
        q_prev = qs[-1]
        i = j
    return keys


def scoop_views(model, wps: list[dict], cam) -> tuple[dict, dict, list, float]:
    """Camera views of a scoop plan's video and which one each waypoint is filmed with: a close view into the
    bin for the dig, the robot's front at the destination, the overview elsewhere. A view is (lookat, distance,
    azimuth, elevation)."""
    IN = 0.0254
    sb, op = g2_model.SOURCE_BIN, g2_model.dest_opening()
    bin_near = (sb["x0"] * IN + 0.35, (sb["y0"] + sb["d"] / 2) * IN, sb["h"] * IN - 0.15)
    dest = (op["centre"][0] * IN, op["centre"][1] * IN - 0.55, op["rim"] * IN)       # seen from the robot's front-side
    views = dict(overview=(tuple(cam.lookat), cam.distance, cam.azimuth, cam.elevation),
                 dig=(bin_near, 3.0, 150.0, -40.0), dest=(dest, 3.3, -150.0, -22.0))
    names = [w["name"] for w in wps]
    view_of = {}

    def mark(first: str, last: str, view: str) -> None:
        if first in names and last in names:
            for n in names[names.index(first) + 1: names.index(last) + 1]:
                view_of[n] = view

    mark("DRIVE_TO_BIN", "BACK_OFF", "dig")
    mark("TURN_TO_HOPPER", "UNDOCK", "dest")
    return views, view_of, [], 0.0


def _corner_q(keys: list, i: int, sg: float) -> np.ndarray:
    """Posture at path parameter sg on the leg into keys[i] of a smooth run: the straight joint line between
    the two waypoints, with the corner at each inner waypoint rounded by a parabola over CORNER of the shorter
    neighbouring leg, so that the joint velocity has no step there. The rounded path stays inside the triangle
    of the three waypoints."""
    k0, k1 = keys[i - 1], keys[i]
    g, q0, q1 = k1[3], k0[1], k1[1]
    s0, s1 = g[2], g[3]
    ds = s1 - s0
    if ds < 1e-9:
        return q1
    sg = min(max(sg, s0), s1)
    v = (q1 - q0) / ds
    if i + 1 < len(keys) and len(keys[i + 1]) > 4 and keys[i + 1][3][:2] == g[:2]:      # corner at the leg's end
        ds2 = keys[i + 1][3][3] - s1
        b, u = CORNER * min(ds, ds2), sg - s1
        if b > 1e-9 and u > -b:
            return q1 + v * u + ((keys[i + 1][1] - q1) / ds2 - v) * (u + b) ** 2 / (4 * b)
    if len(k0) > 4 and k0[3][:2] == g[:2] and i >= 2:                                   # corner at its start
        dsp = s0 - k0[3][2]
        b, u = CORNER * min(dsp, ds), sg - s0
        if b > 1e-9 and u < b:
            vp = (q0 - keys[i - 2][1]) / dsp
            return q0 + vp * u + (v - vp) * (u + b) ** 2 / (4 * b)
    return q0 + v * (sg - s0)


def target_at(keys: list, t: float) -> tuple[np.ndarray, str]:
    for i in range(1, len(keys)):
        k0, k1 = keys[i - 1], keys[i]
        t0, q0, t1, q1, n1 = k0[0], k0[1], k1[0], k1[1], k1[2]
        if t0 <= t <= t1:
            if len(k1) > 3:   # inside a combined arm+chassis move: global smoothstep over the group
                g0, g1, s0, s1 = k1[3]
                sg = _smooth((t - g0) / (g1 - g0))
                if len(k1) > 4:
                    return _corner_q(keys, i, sg), n1
                s = (sg - s0) / max(s1 - s0, 1e-9)
                s = min(1.0, max(0.0, s))
            else:
                s = 0.0 if t1 == t0 else _smooth((t - t0) / (t1 - t0))
            return q0 + s * (q1 - q0), n1
    return keys[-1][1], keys[-1][2]


def flow_of(doc: dict) -> "flow.Flow | None":
    """The one flowing motion of a plan made with plan_scoop.py --flow (None for any other plan). Refused when the
    plan was made for limits above the ones this replay drives every other plan with, and when the motion the plan
    stores (the speeds on its grid) is above the limits the plan itself names: the limits are what the plan says,
    the stored speeds are what gets driven. Also refused, with what is wrong: a motion without limits, with a rest
    outside 0 to flow.MAX_REST, or one that cannot be rebuilt (speeds that are not on the path's grid or not finite).
    Every refusal is a SystemExit with a message."""
    timing = doc.get("timing")
    fl = timing.get("flow") if isinstance(timing, dict) else None
    if not fl:
        return None
    mine = dict(joint_v=MAX_JOINT_SPEED, body_v=BODY_JOINT_SPEED, joint_a=MAX_JOINT_ACCEL, lin_v=BASE_LIN_SPEED,
                lin_a=BASE_LIN_ACCEL, yaw_v=BASE_YAW_SPEED, yaw_a=BASE_YAW_ACCEL)

    def number(x) -> bool:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and bool(np.isfinite(x))

    limits = fl.get("limits") if isinstance(fl, dict) else None
    if not isinstance(limits, dict) or not all(number(limits.get(k)) and limits[k] > 0 for k in mine):
        raise SystemExit(f"the plan's flowing motion does not state its limits (timing.flow.limits: {', '.join(mine)}, "
                         "each a number above 0): nothing says what the stored motion was made for")
    above = {k: (limits[k], v) for k, v in mine.items() if not limits[k] <= v + 1e-9}
    if above:
        raise SystemExit(f"the plan's flowing motion was made for limits above this replay's (plan, replay): {above}")
    runs = fl.get("runs")
    if not isinstance(runs, list) or not runs or not all(isinstance(r, dict) for r in runs):
        raise SystemExit("the plan's flowing motion has no runs (timing.flow.runs): there is nothing to drive")
    for r in runs:
        hold = r.get("hold_s", 0.0)
        if not number(hold) or not 0.0 <= hold <= flow.MAX_REST:
            raise SystemExit(f"the plan's flowing motion rests {hold!r} s after the run to waypoint {r.get('to')!r}: a "
                             f"rest is 0 to {flow.MAX_REST:g} s (the longest plan_scoop.py writes)")
    try:
        F = flow.Flow.from_doc(doc)
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        what = f"{exc} is missing" if isinstance(exc, KeyError) else str(exc)
        raise SystemExit(f"the flowing motion stored in the plan cannot be rebuilt: {what}") from None
    if F.runs[-1]["i1"] != len(F.W) - 1:
        raise SystemExit(f"the plan's flowing motion ends at {F.names[F.runs[-1]['i1']]}, not at the plan's last waypoint")
    if not np.isfinite(F.duration):
        raise SystemExit("the flowing motion stored in the plan has no finite duration")
    reached = flow.peaks(F)
    over = flow.above(reached, limits)
    if over or not all(np.isfinite(v) for v in reached.values()):
        raise SystemExit("the motion stored in the plan is above the limits the plan names (reached, limit): "
                         f"{ {k: (v, limits[k]) for k, v in (over or reached).items()} }")
    return F


def flow_report(F: "flow.Flow", doc: dict, t: np.ndarray, qpos: np.ndarray, bowls: np.ndarray, names: list[str]) -> dict:
    """What the replayed flowing motion did (t, the robot's joints in flow.DOFS order and the bowls at every
    physics step: lip x y z and floor pitch, right then left): its peaks, its halts, and the lips of loaded scoops."""
    fl = doc["timing"]["flow"]
    keep = t <= F.duration                      # the replay runs on a little after the motion has ended
    t, qpos, bowls = t[keep], qpos[keep], bowls[keep]
    planned = F.at(t)
    r_plan, r_real = flow.rates(t, planned), flow.rates(t, qpos)
    dt = float(t[1] - t[0])
    cell = F.segment(np.maximum(F.s_at(t) - 1e-9, 0.0))
    rate = np.gradient(bowls, dt, axis=0)
    acc = np.gradient(rate, dt, axis=0)
    loaded = dict(lip_accel_m_s2=0.0, lip_accel_at="", tilt_rate_deg_s=0.0, tilt_rate_at="")
    for j, side in enumerate("rl"):
        on = np.array([side in fl["loaded"]["moves"][k] for k in cell])
        if not on.any():
            continue
        a_lip, tilt = np.linalg.norm(acc[:, 4 * j:4 * j + 3], axis=1) * on, np.abs(rate[:, 4 * j + 3]) * on
        i, i2 = int(np.argmax(a_lip)), int(np.argmax(tilt))
        if a_lip[i] > loaded["lip_accel_m_s2"]:
            loaded.update(lip_accel_m_s2=round(float(a_lip[i]), 3), lip_accel_at=f"{side} scoop, on the way to {names[cell[i] + 1]}, {t[i]:.1f} s")
        if tilt[i2] > loaded["tilt_rate_deg_s"]:
            loaded.update(tilt_rate_deg_s=round(float(tilt[i2]), 2), tilt_rate_at=f"{side} scoop, on the way to {names[cell[i2] + 1]}, {t[i2]:.1f} s")
    peaks = lambda r: {k: round(float(r[k].max()), 4) for k in ("joint_v", "joint_a", "lin_v", "lin_a", "yaw_v", "yaw_a")}      # noqa: E731
    name = lambda h: dict(h, heading_to=F.heading_to(0.5 * (h["t_start_s"] + h["t_end_s"])))      # noqa: E731
    return dict(limits=fl["limits"], planned_peaks=peaks(r_plan), replayed_peaks=peaks(r_real),
                halt_is=dict(slower_than_share_of_peak=flow.HALT_SHARE, longer_than_s=flow.HALT_S),
                halts_planned=[name(h) for h in flow.halts(t, planned)], halts_replayed=[name(h) for h in flow.halts(t, qpos)],
                stops=fl["stops"], loaded_scoops_replayed=loaded)


def main() -> int:
    plan = OUT / os.environ.get("PLAN_FILE", "bimanual_plan.json")
    tag = plan.stem.replace("waypoints_", "") + (f"_payload{PAYLOAD_KG:g}kg" if PAYLOAD_KG > 0 else "")
    doc = json.loads(plan.read_text())
    wps = doc["waypoints"]
    if doc.get("expected_end_effector", "omnipicker") != g2_model.TOOL:
        raise SystemExit(f"{plan.name} was planned for {doc.get('expected_end_effector')}, the model is built for "
                         f"{g2_model.TOOL}: set G2_TOOL (and G2_CAMERA) as for the planner")
    camera_error = g2_model.plan_camera_error(doc)
    if camera_error:
        raise SystemExit(f"{plan.name}: {camera_error}")
    cell = doc.get("workcell")
    if cell:      # a scoop plan names the workcell variant it was planned in; build the same one
        g2_model.SOURCE_BIN["h"] = float(cell["bin_height_in"])
        g2_model.BAIL["on"], g2_model.JIB["on"] = bool(cell["bail"]), bool(cell["jib"])
        g2_model.JIB["corner"] = cell.get("jib_corner") or g2_model.JIB["corner"]
        for name, values in cell.get("model", {}).items():     # bin footprint, cutout, carton: as planned
            getattr(g2_model, name).update(values)
    model, joints = build()
    chk = ik.Checker(model)            # same geoms; used for distance-based clearance on the live state
    # a scoop plan marks its digging waypoints: on the way to one the scoop may come as near the bin floor as
    # the plan says (ik.dig_relax); everything else keeps its own requirement
    dig_names = {w["name"] for w in wps if w.get("dig")}
    relax = ik.dig_relax(float(doc["dig"]["floor_clearance_m"])) if dig_names else None
    scoop = not g2_model.HAS_GRIPPER
    groups = ("env", "self") + (("hand",) if scoop else ())
    low = {g: dict(margin=1.0, distance=1.0, required=0.0, at="") for g in groups}
    data = mujoco.MjData(model)
    qadr = [model.jnt_qposadr[model.joint(n).id] for n in joints]
    data.qpos[qadr] = [wps[0]["joints"][n] for n in joints]
    data.ctrl[:] = data.qpos[qadr]
    mujoco.mj_forward(model, data)

    smooth = bool(doc.get("timing", {}).get("smooth"))     # a plan asks for it (plan_scoop.py --fast)
    F = flow_of(doc)
    if F is not None:
        # one flowing motion (plan_scoop.py --flow): the plan carries the path and its time law. The phases are its
        # moves (and rests), as (end time, posture, name) like the keys of a scheduled plan
        order = [flow.DOFS.index(n) for n in joints]
        ticks = np.arange(0.0, F.duration + 1.0 + model.opt.timestep, model.opt.timestep)
        refs = F.at(ticks)[:, order]
        heading = [F.heading_to(float(x)) for x in ticks[::5]]
        keys = [(0.0, refs[0], wps[0]["name"])] + [(t1, None, n) for n, _, t1 in F.phases()]
        flow_log = dict(q=np.zeros((len(ticks), len(flow.DOFS))), bowls=np.zeros((len(ticks), 8)), n=0)
        flow_adr = [model.jnt_qposadr[model.joint(n).id] for n in flow.DOFS]

        def target(t: float) -> tuple[np.ndarray, str]:
            i = min(int(round(t / model.opt.timestep)), len(ticks) - 1)
            return refs[i], heading[min(i // 5, len(heading) - 1)]
    else:
        keys = schedule(wps, joints, smooth)

        def target(t: float) -> tuple[np.ndarray, str]:
            return target_at(keys, t)
    t_end = keys[-1][0] + 1.0
    env_geoms = {g for g in range(model.ngeom) if model.geom_bodyid[g] == 0}
    robot_col = {g for g in range(model.ngeom) if model.geom_bodyid[g] != 0 and model.geom_contype[g] != 0}
    arm_idx = [i for i, n in enumerate(joints) if "gripper" not in n and n not in ik.BASE]
    base_idx = [i for i, n in enumerate(joints) if n in ik.BASE]
    max_base_err = 0.0
    # ARM_VELOCITY_FF=1: velocity feed-forward for the arm servos (kv / kp of each, times the planned joint speed)
    ff_idx = np.array([i for i, n in enumerate(joints) if "arm_" in n and "gripper" not in n], dtype=int)
    ff_gain = np.array([-model.actuator_biasprm[i, 2] / -model.actuator_biasprm[i, 1] for i in ff_idx])

    contacts_env, contacts_self = {}, {}
    max_err, max_err_at = 0.0, ""
    next_frame = 0.0
    video = OUT / f"poc_replay_{tag}.mp4"
    OUT.mkdir(exist_ok=True)
    writer = imageio.get_writer(video, fps=VIDEO_FPS, macro_block_size=8)   # frames go to the encoder as they come
    renderer = mujoco.Renderer(model, height=540, width=960)
    cam = render.make_camera("overview")
    cam.lookat[:] = (2.4, 2.2, 0.8)
    cam.distance, cam.azimuth, cam.elevation = 5.2, -70.0, -35.0
    views, view_of, path_rows, next_path = scoop_views(model, wps, cam) if scoop else ({}, {}, [], 0.0)
    # MOTION_OUT=<file.npz>: the replayed motion for other simulations: t, qpos and the world pose of every moving
    # body at each physics step, the body names, the joint names of qpos and the phases (name, t_start, t_end)
    moving = np.arange(1, model.nbody)
    n_max = int(np.ceil(t_end / model.opt.timestep)) + 2
    motion = (dict(n=0, t=np.zeros(n_max), qpos=np.zeros((n_max, model.nq), np.float32),
                   pos=np.zeros((n_max, len(moving), 3), np.float32), quat=np.zeros((n_max, len(moving), 4), np.float32))
              if MOTION_OUT else None)
    while data.time < t_end:
        q_ref, seg = target(data.time)
        data.ctrl[:] = q_ref
        if ARM_VELOCITY_FF:      # the servo's damping term acts against the planned speed too: lead the target by it
            q_next, _ = target(data.time + model.opt.timestep)
            data.ctrl[ff_idx] += ff_gain * (q_next[ff_idx] - q_ref[ff_idx]) / model.opt.timestep
        mujoco.mj_step(model, data)
        if motion is not None:                                    # every physics step: 500 Hz
            k = motion["n"]
            if k < n_max:
                motion["t"][k], motion["qpos"][k] = data.time, data.qpos
                motion["pos"][k], motion["quat"][k] = data.xpos[moving], data.xquat[moving]
                motion["n"] = k + 1
        if F is not None and flow_log["n"] < len(ticks):          # the motion as it came out, for flow_report
            k = flow_log["n"]
            flow_log["q"][k] = data.qpos[flow_adr]
            flow_log["bowls"][k] = [v for side in "rl" for v in (*data.site_xpos[model.site(f"tcp_{side}").id],
                                                                 np.degrees(np.arcsin(np.clip(data.site_xmat[model.site(f"tcp_{side}").id][6], -1, 1))))]
            flow_log["n"] = k + 1
        err = float(np.max(np.abs(data.qpos[qadr][arm_idx] - q_ref[arm_idx])))
        max_base_err = max(max_base_err, float(np.max(np.abs(data.qpos[qadr][base_idx] - q_ref[base_idx]))))
        if err > max_err:
            max_err, max_err_at = err, f"{seg}@{data.time:.1f}s"
        for c in data.contact[: data.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in env_geoms) != (g2 in env_geoms) and (g1 in robot_col or g2 in robot_col):
                rg = g2 if g1 in env_geoms else g1
                eg = g1 if g1 in env_geoms else g2
                if model.geom(eg).name == "floor":
                    continue
                k = f"{model.body(model.geom_bodyid[rg]).name}<->{model.geom(eg).name}"
                contacts_env.setdefault(k, f"{seg}@{data.time:.1f}s")
        if int(round(data.time / model.opt.timestep)) % 10 == 0:   # every 20 ms of sim time
            chk.data.qpos[:] = data.qpos
            mujoco.mj_kinematics(model, chk.data)
            for g in groups:
                c = chk.clearance(g, 0.2, relax if g == "env" and seg in dig_names else None)
                if c.pair[0] >= 0 and c.margin < low[g]["margin"]:
                    a, b = c.pair
                    other = model.geom(b).name if g == "env" else model.body(model.geom_bodyid[b]).name
                    low[g] = dict(margin=c.margin, distance=c.distance, required=c.required,
                                  at=f"{model.body(model.geom_bodyid[a]).name}<->{other} {seg}@{data.time:.1f}s")
                    if g != "env" and c.distance < 0:
                        contacts_self.setdefault(low[g]["at"], "penetration")
        if scoop and data.time >= next_path:                      # the planned bowl path against time, every 0.1 s
            chk.data.qpos[:] = data.qpos
            chk.data.qpos[qadr] = q_ref
            mujoco.mj_kinematics(model, chk.data)
            row = dict(t_s=round(data.time, 2), heading_to=seg)
            for side in "rl":
                b = chk.bowl(side)
                row.update({f"{side}_lip_{a}_m": round(float(v), 4) for a, v in zip("xyz", b["lip"])})
                row[f"{side}_floor_pitch_deg"] = round(float(b["pitch_deg"]), 2)
            path_rows.append(row)
            next_path += 0.1
        if data.time >= next_frame:
            if scoop:
                lookat, cam.distance, cam.azimuth, cam.elevation = views[view_of.get(seg, "overview")]
                cam.lookat[:] = lookat
            renderer.update_scene(data, camera=cam)
            writer.append_data(renderer.render())
            next_frame += 1.0 / VIDEO_FPS
    renderer.close()

    if motion is not None:
        out = Path(MOTION_OUT)
        out.parent.mkdir(parents=True, exist_ok=True)
        jn = [""] * model.nq
        for j in range(model.njnt):
            jn[model.jnt_qposadr[j]] = model.joint(j).name
        np.savez_compressed(
            out, t=motion["t"][:motion["n"]], qpos=motion["qpos"][:motion["n"]], body_pos=motion["pos"][:motion["n"]],
            body_quat=motion["quat"][:motion["n"]], body_names=np.array([model.body(int(b)).name for b in moving]),
            qpos_names=np.array(jn), phase_names=np.array([k[2] for k in keys[1:]]),
            phase_t_start=np.array([k[0] for k in keys[:-1]]), phase_t_end=np.array([k[0] for k in keys[1:]]),
            timestep=model.opt.timestep, plan=plan.name)
        try:
            mujoco.mj_saveLastXML(str(out.with_suffix(".xml")), model)
        except Exception as e:                                    # the build command rebuilds it as well
            print("model xml not saved:", e)
        print("motion ->", out)
    writer.close()
    result = dict(duration_s=round(keys[-1][0], 1), max_joint_speed_rad_s=MAX_JOINT_SPEED, body_joint_speed_rad_s=BODY_JOINT_SPEED,
                  max_tracking_error_rad=round(max_err, 4), max_tracking_error_at=max_err_at,
                  max_chassis_tracking_error=round(max_base_err, 4),
                  chassis_speed=dict(linear_m_s=BASE_LIN_SPEED, yaw_rad_s=BASE_YAW_SPEED,
                                     linear_accel_m_s2=BASE_LIN_ACCEL, yaw_accel_rad_s2=BASE_YAW_ACCEL),
                  arm_velocity_feed_forward=bool(ARM_VELOCITY_FF),
                  smooth_timing=(dict(on=True, flow=True) if F is not None else
                                 dict(on=smooth, max_joint_accel_rad_s2=MAX_JOINT_ACCEL, corner=CORNER) if smooth else False),
                  plan=plan.name, plan_sha256=plan_hash(doc), arm=g2_model.ARM, frame_beam_in=g2_model.FRAME_SLAB_IN,
                  robot_workcell_contacts=contacts_env, robot_self_contacts=contacts_self,
                  min_env_clearance_m=round(low["env"]["distance"], 4), min_env_at=low["env"]["at"],
                  min_self_clearance_m=round(low["self"]["distance"], 4), min_self_at=low["self"]["at"],
                  video=str(video.relative_to(ROOT)))
    if scoop:      # a scoop plan: each pair has its own requirement, so say which one was nearest
        path_file = OUT / f"{plan.stem}_bowl_path_time.csv"
        with path_file.open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(path_rows[0]))
            wr.writeheader()
            wr.writerows(path_rows)
        # the first arrival at the carry posture ends the one-time setup (out of the reset pose); the rest repeats
        t_of = {k[2]: k[0] for k in keys}
        setup = 0.0 if F is not None else t_of.get("CARRY", 0.0)     # a flowing cycle starts in CARRY
        result.update(setup_s=round(setup, 1), repeating_cycle_s=round(keys[-1][0] - setup, 1),
                      bowl_path=str(path_file.relative_to(ROOT)),
                      tool=g2_model.TOOL, payload_kg_per_scoop=PAYLOAD_KG,
                      least_margin={g: dict(distance_m=round(v["distance"], 4), required_m=round(v["required"], 4),
                                            at=v["at"]) for g, v in low.items()})
    if F is not None:
        k = flow_log["n"]
        result["flow"] = flow_report(F, doc, (np.arange(k) + 1) * model.opt.timestep, flow_log["q"][:k], flow_log["bowls"][:k],
                                     [w["name"] for w in wps])
    (OUT / f"replay_report_{tag}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    # 5 mm of slack on every requirement, as before (the servos lag the planned path a little)
    ok = (not contacts_env and not contacts_self and max_err < 0.05
          and all(v["margin"] >= -0.005 for v in low.values()))
    print("REPLAY_OK", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
