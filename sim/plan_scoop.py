"""Plan one full scoop cycle with the flange-mounted Rev F2 scoops.

    G2_TOOL=revf2_a G2_CAMERA=forearm .venv/bin/python plan_scoop.py [--bin 30] [--below-rim 0.10] ...

Sequence: the robot's reset pose, scoops to the carry posture, turn to the bin, drive up to it with the scoops
moving above it, the dig of scoop_skill.dig() (plunge, push, loaded lift clear of the rim), back off, turn,
slide to the FRONT of the destination (its -y side), raise the scoops, dock, dump, level, undock and slide back
to the start. The destination is the model's (g2_model.dest_opening()): the hopper, dumped over the near half of
the drum with both scoops, or an open carton (DEST=box). Where two scoops do not fit the opening side by side
they pour one after the other, the chassis sliding across in between (POUR=auto|together|one); auto does that too
when no posture ends the dump with both side by side (the wrist bound of the camera mount on the flange).

--still-torso pours with the torso still: only the pouring arm moves between level and the end of the dump, and
every pour starts from one level posture. --pour-hold writes how long the robot rests at the end of each tip.

RESET to the first CARRY is a one-time setup leg (the arms unfold one at a time on a searched path that keeps the
scoops below UNFOLD_MAX_Z when one exists); the cycle repeats from CARRY.

Rules, as plan_bimanual.py where they are the same: every chassis leg is a pure turn or a pure translation (one
GDK relative_move); robot to workcell 50 mm, each self pair at its own requirement, scoop to scoop 20 mm, coupled
joint limits, torso tilt and waist shift; arm moves are checked for all joints in step and for independent
arrival; arms that move during a chassis leg are checked for every combination of chassis and arm progress; the
arm moves at the two stations are measured again with the chassis 3 cm and 2 deg off (reported, as in
plan_bimanual.py). On top of that: with a load the pitch of the flat floor stays within 5 deg of the carry
pitch except in the dig exit and the dump; nothing crosses the bail's plane; and with the hopper the whole plan is
checked with the jib post at the front-right AND at the rear-right corner.

The workcell comes from g2_model's options (bin height, footprint, cutout, destination), so by environment; the
product level (--below-rim) and the dig parameters are inputs of a cycle.

Output: out/scoop_plan_<tool>_bin<height>.json (PLAN_OUT or --out to change), never the tracked Omnipicker
plan, and next to it the bowl path per waypoint (<name>_bowl_path.csv). replay.py adds the bowl path against
time (<name>_bowl_path_time.csv).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

import body_load
import flow
import g2_model
import ik
import scoop_skill as ss
import sync_margin
from gdk.plan_hash import plan_hash
from plan_bimanual import (GRID, POSE_BUDGET_DEG, POSE_BUDGET_M, _arm_profiles, _combo_profile, _drive_profile,
                           _offset, relative_move)
from scoop_skill import ArmTarget, Ctx, DigParams, Rig

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
IN = g2_model.IN

# chassis poses (x in, y in, yaw deg), room frame of the layout drawing
START = tuple(float(v) for v in os.environ.get("START_POSE_IN", "84,60,90").split(","))   # in, in, deg: the robot's reset place
BACKOFF = 0.55                 # m the chassis backs away from the bin station before it turns
SOLVE_SPARE = (1.5, 0.012)     # deg, m: see plan()
CHAIN_MARGIN = 0.015           # m, the planner's own waypoints are solved with this much to spare on every clearance
FAR_BACKOFF = 1.25             # m, the same when the scoops must stay at the bin's height until they are clear of it
HOP_X_SHIFT = -0.10            # m, chassis left of the drum centre line at the front dock (away from the jib post)
CARRY_AHEAD, CARRY_Z = 0.70, 1.10          # m, lip ahead of the chassis centre and above the floor when carrying
if g2_model.CAMERA == "flange":
    # with the camera mount's wrist bound (72 deg) the carry posture above folds the elbow to the end of the range
    # the bound was measured for and still misses the carry pitch by 1.4 deg; 0.1 m further out and up it keeps
    # the pitch with the elbow at -91 deg and 8 deg of wrist roll to spare (centre of mass 4 mm further forward)
    CARRY_AHEAD, CARRY_Z = 0.80, 1.20
DUMP_PITCHES = (-67.0, -66.0, -65.3)   # deg, tried in this order
DUMP_ENDS = ((0.22, 0.06), (0.22, 0.03), (0.22, 0.0), (0.28, 0.0), (0.28, 0.08), (0.16, 0.06), (0.16, 0.0), (0.16, -0.03),
             (0.22, -0.03))   # m: (past the near rim, above the rim)
# ... and after those, for one scoop pouring alone: its lip further down inside the opening. With the wrist roll held
# to the camera mount's bound the shoulder is too low for the dump pitch with the lip at the rim's height.
DUMP_ENDS_ONE = ((0.22, -0.06), (0.22, -0.09), (0.22, -0.12), (0.28, -0.09))
# Hopper, one scoop at a time: the pouring lip from the drum centre line. The left scoop pours first, as far left as
# its lip can still go down inside the drum, with the loaded right scoop held short of the jib; then the chassis
# slides left, away from the jib, and the right scoop pours on the centre line.
POUR_ONE_X = {"l": -0.16, "r": 0.0}
POUR_ONE_WAIT = (0.10, 0.30)   # m, where both scoops are level before a pour and the other one waits: (past the near rim, above the rim)
DIG_SPEED = 1.0                # set by --dig-speed
LIFT_SPEED = 1.0               # set by --lift-speed
FAST = False                   # set by --fast
FLOW = False                   # set by --flow: the cycle from CARRY to CARRY as one flowing motion (flow.py)
PREP = False                   # set by --prep: only the way from the reset pose to the first CARRY, as a plan of its own
# --flow. No limit is above what replay.py drives a plan with today (its MAX_JOINT_SPEED, BODY_JOINT_SPEED,
# MAX_JOINT_ACCEL, BASE_*); replay.py refuses a flowing plan that says otherwise.
FLOW_RESTS = "none"            # --flow-rests: the chassis leg ends the flowing motion comes to rest at by itself (REST_RULES)
FLOW_RESTS_INSIDE = False      # --flow-rests-inside: the same at the waypoints inside a chassis leg
REST_RULES = dict(
    none="no rest at a chassis leg end",
    stations="where a chassis leg ends and the arms go on alone",
    loaded="every chassis leg end a scoop carries product through",
    legs="every chassis leg end")
FLOW_LIMITS = dict(joint_v=0.5, body_v=0.5, joint_a=3.0, lin_v=0.5, lin_a=0.5, yaw_v=1.0, yaw_a=1.0)
ROUND_SHARE = 0.2              # of a move's in-step bound: what the rounded corner at its end may use
FLOW_LAG = 0.2                 # s: the driven path is checked with the arms this far ahead of and behind the chassis
FLOW_STEP = 0.01               # s between the postures of the driven path that are checked
LIP_ACCEL = 0.7                # m/s^2 along each axis: a lip with a load is not accelerated harder (--lip-accel)
TILT_RATE = 30.0               # deg/s: nor is its flat floor tilted faster (--tilt-rate)
DIG_LIP_SPEED = 0.45           # m/s: a lip in the bin is not faster than the stop-and-go replay had it (--dig-lip-speed)
DIG_REFERENCE = None           # --dig-reference: a plan whose bowl path from HOVER to CLEAR this one must follow
DIG_PATH_TOL = (0.005, 1.0)    # m, deg: how far the driven bowl path may be off that path (and off this plan's own)
DIRECT_POUR = False            # set by --direct-pour
STILL_TORSO = False            # set by --still-torso
POUR_HOLD = 0.0                # s, set by --pour-hold
MAX_POUR_HOLD = flow.MAX_REST           # s, the longest rest a plan may ask for (the runner refuses more)
HALVINGS = 3                   # --still-torso: how often a straight move to or from the pour posture is halved
VIA_SHARES = (0.5, 0.7, 0.85)  # --flow: where on the arms' joint line, from its end at the bin, a leg over the wall may have its one posture
# The steps between level and the end of a dump are held to their targets. Not with the flange camera: its elbow
# bound keeps some of them a few degrees off the interpolated pitch, and only the rules, the pitch band of each
# move and the end of the dump count there.
HOLD_POUR_STEPS = g2_model.CAMERA != "flange"
RULE_OVERRIDES: dict = {}      # set by --camera-above / --arm-above / --adapter-above
UNFOLD_MAX_Z = 1.9             # m, the scoops stay below this on the way out of the reset pose when a path allows
POUR = os.environ.get("POUR", "auto")       # auto, together, one
POUR_MARGIN = 0.02             # m, between a scoop's side and the inside of the opening when pouring
DOCK_GAP = 17.4 * IN           # m, chassis centre from the front of what stands on the floor at the destination
DOCK_DRUM_GAP = 15.4 * IN      # m, ... and at least this far from the front of the drum's wall (what it is in the built-in cell)
DOCK_APPROACH = 20.6 * IN      # m, the standoff is this far behind the dock
if g2_model.CAMERA == "flange":
    DOCK_APPROACH += 0.10      # the scoops are carried 0.1 m further out: they slide past the hopper as far off as before
NAMES = {"r": "right", "l": "left"}
DUMP_MIN_PITCH = -65.0         # the task's requirement
DUMP_INSET = (0.36, 0.22)      # m, lip inside the near rim: level, and at the end of the dump
DUMP_DZ = (0.16, 0.06)         # m, lip above the rim: level, and at the end of the dump

BODY_LOAD: dict | None = None  # set by --com-limit / --torque-share: the balance and torque gate (body_load.check)
DEFAULT_DIG = ss.DEFAULT_DIG      # the default dig and why: scoop_skill.py
DEFAULT_BELOW_RIM = 0.10       # m, product surface below the rim for the default plan


def base_q(pose: tuple[float, float, float], yaw_rad: float | None = None) -> dict:
    return {"base_x": pose[0] * IN, "base_y": pose[1] * IN, "base_yaw": np.deg2rad(pose[2]) if yaw_rad is None else yaw_rad}


def pose_in(q: dict) -> list[float]:
    return [round(q["base_x"] / IN, 2), round(q["base_y"] / IN, 2), round(float(np.rad2deg(q["base_yaw"])), 1)]


def rel_targets(rig: Rig, base: dict, ahead: float, z: float, pitch: dict | None = None) -> dict:
    """Both lips `ahead` of the chassis centre at height z, LAT to each side, at the given (default: carry) pitch."""
    yaw = base["base_yaw"]
    fwd, left = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    c = np.array([base["base_x"], base["base_y"], 0.0]) + ahead * fwd
    return {s: ArmTarget(tuple(c + (ss.LAT if s == "l" else -ss.LAT) * left + [0, 0, z]),
                         (pitch or {}).get(s, rig.tools[s]["carry_pitch_deg"])) for s in "rl"}


class Planner:
    def __init__(self, rig: Rig, other: Rig | None, active: tuple[str, ...]):
        self.rig, self.other, self.active = rig, other, active
        self.wps: list[dict] = []
        self.ok = True
        self.carry = {s: rig.tools[s]["carry_pitch_deg"] for s in "rl"}
        self.empty: tuple[str, ...] = ()      # sides that have poured (one scoop after the other): no pitch band for them

    # ---- checks -------------------------------------------------------------------------------------------------
    def carry_band(self, empty: tuple = ()) -> dict:
        b = self.rig.rules.carry_band_deg
        return {s: (self.carry[s] - b, self.carry[s] + b) for s in self.active if s not in empty}

    def leg(self, qa: dict, qb: dict, kind: str, ctx: Ctx, stage: str, postures: list | None = None) -> dict:
        """One move against the rules, in both workcell variants. kind: arm, drive or combo. With `postures`
        ((label, posture) pairs) those are checked instead of the profiles of the kind."""
        gen = {"drive": _drive_profile, "combo": _combo_profile}.get(kind, _arm_profiles)
        if postures is not None:
            gen = lambda *_: postures      # noqa: E731
        out = None
        for rig in (self.rig, self.other):
            if rig is None:
                continue
            plane = rig.bail_plane() if ctx.plane is not None else None
            sw = rig.sweep(qa, qb, gen(qa, qb), replace(ctx, plane=plane), stage)
            pc = dict(closest=sw.get("env_pair", ""), min_env_clearance_m=sw["env_m"], env_required_m=sw["env_required"],
                      min_self_clearance_m=sw["self_m"], self_required_m=sw["self_required"],
                      min_scoop_gap_m=sw["scoops_m"], max_coupled_violation=sw["coupled"],
                      max_torso_tilt_deg=sw["tilt"], max_waist_shift_m=sw["shift"], pitch_range_deg=sw["pitch_range_deg"],
                      jib_post=rig.jib_corner, ok=sw["refusal"] is None,
                      **({"min_camera_above_product_m": sw["food_m"], "min_arm_above_product_m": sw["wrist_m"]}
                         if "food_m" in sw else {}),
                      **({"min_adapter_above_product_m": sw["adapter_m"]} if "adapter_m" in sw else {}),
                      **({"min_behind_bail_plane_m": sw["plane_m"]} if "plane_m" in sw else {}),
                      **({"failed": str(sw["refusal"])} if sw["refusal"] is not None else {}))
            if out is None:
                out = pc
            elif not pc["ok"] or pc["min_env_clearance_m"] - pc["env_required_m"] < out["min_env_clearance_m"] - out["env_required_m"]:
                out = {**pc, "ok": pc["ok"] and out["ok"]} if out["ok"] else out
        return out

    def posture(self, q: dict, tg: dict | None, ctx: Ctx, stage: str) -> tuple[dict, bool]:
        rep = None
        for rig in (self.rig, self.other):
            if rig is None:
                continue
            plane = rig.bail_plane() if ctx.plane is not None else None
            r = rig.report(q, tg, replace(ctx, plane=plane), stage)
            if rep is None or (r["refusal"] is not None and rep["refusal"] is None):
                rep = r
        return rep, rep["refusal"] is None

    def fits(self, qa: dict, qb: dict, mc: Ctx, name: str) -> bool:
        """--flow: whether a chassis leg with moving arms leaves the runner room: a healthy robot's steady error
        may use at most sync_margin.ABORT_SHARE of its in-step bound (where the runner aborts). The move check
        takes every mix of chassis and arm progress inside the leg at the planned postures; the bound has to hold
        for every mix as well, with the joints off their line and the chassis off its mark, so a leg that passes
        the first beside a wall can leave next to nothing for the second. mc: the rules of the move (move_ctx).
        The postures are taken as the plan writes them, so the plan's own bounds are these (sync_margin.bound_once).
        Without --flow nothing is computed: True."""
        if not FLOW:
            return True
        written = lambda q: {n: round(float(q[n]), 5) for n in ik.BASE + ik.BODY + ik.ARM_L + ik.ARM_R + ik.HEAD}   # noqa: E731
        share = sync_margin.steady_share([r for r in (self.rig, self.other) if r is not None], written(qa), written(qb),
                                         lambda r: replace(mc, plane=r.bail_plane() if mc.plane is not None else None), True)
        if share > sync_margin.ABORT_SHARE:
            print(f"      {name}: a steady error would use {share:.2f} of the in-step bound (at most "
                  f"{sync_margin.ABORT_SHARE:g}): not taken", flush=True)
        return share <= sync_margin.ABORT_SHARE

    # ---- waypoints ----------------------------------------------------------------------------------------------
    def add(self, name: str, note: str, kind: str, q: dict, ctx: Ctx, tg: dict | None = None, loaded: bool = False,
            extra: dict | None = None, pitch_free: bool = False) -> dict:
        rep, ok = self.posture(q, tg, ctx, name)
        self.rig.set(q)
        lips = {s: self.rig.bowl(s)[0] for s in "rl"}
        check = {k: v for k, v in rep.items() if k not in ("refusal", "lip", "pitch_deg", "roll_deg", "yaw_deg", "lip_err")}
        w = dict(name=name, note=note, kind=kind, ok=bool(ok), loaded=bool(loaded), dig=bool(ctx.dig),
                 tcp_l_world_m=np.round(lips["l"], 4).tolist(), tcp_r_world_m=np.round(lips["r"], 4).tolist(),
                 floor_pitch_deg=rep["pitch_deg"], check=check,
                 joints={n: round(float(q[n]), 5) for n in ik.BASE + ik.BODY + ik.ARM_L + ik.ARM_R + ik.HEAD},
                 **({"refused": str(rep["refusal"])} if not ok else {}), **(extra or {}))
        w["_ctx"], w["_pitch_free"], w["_empty"] = ctx, pitch_free, self.empty
        self.wps.append(w)
        self.ok &= ok
        c = w["check"]
        print(f"{kind:5s} {name:18s} ok={ok} env={c['env_m']:.3f} self={c['self_m']:.3f} scoops={c['scoops_m']:.3f} "
              f"pitch={rep['pitch_deg']['r']:6.1f}/{rep['pitch_deg']['l']:6.1f} tilt={c['tilt']:.1f}"
              + ("" if ok else f"  REFUSED {rep['refusal']}"), flush=True)
        return w

    def q(self) -> dict:
        return dict(self.wps[-1]["joints"])

    def move_ctx(self, a: dict, b: dict) -> Ctx:
        """The rules of the move a -> b: the digging exemption if either end digs, and with a load the pitch band."""
        ca, cb = a["_ctx"], b["_ctx"]
        ctx = cb if cb.dig or cb.plane is not None else ca if ca.plane is not None else cb
        band = None
        empty = a.get("_empty", ())           # a scoop that was empty when the move began carries nothing to spill
        if a["loaded"] and b["loaded"] and not (a["_pitch_free"] or b["_pitch_free"]):
            band = self.carry_band(empty)
        elif a["loaded"] and b["loaded"]:
            R = self.rig.rules
            band = {s: (min(a["floor_pitch_deg"][s], b["floor_pitch_deg"][s]) - R.load_band_deg,
                        max(a["floor_pitch_deg"][s], b["floor_pitch_deg"][s]) + R.load_band_deg)
                    for s in self.active if s not in empty}
        return replace(ctx, band=band)

    def arm_to(self, name: str, note: str, q: dict, ctx: Ctx, tg: dict | None, loaded: bool, depth: int = 0,
               pitch_free: bool = False) -> None:
        """Arm move to q with the chassis still; when the straight joint move breaks a rule, via-points."""
        a = self.wps[-1]
        probe = dict(_ctx=ctx, loaded=loaded, _pitch_free=pitch_free, floor_pitch_deg=self._pitch(q))
        mc = self.move_ctx(a, probe)
        if depth < 4 and not self.leg(a["joints"], q, "arm", mc, name)["ok"]:
            mid = {n: 0.5 * (a["joints"][n] + q[n]) for n in q}
            mid = self.rig.repair(mid, replace(mc, band=None))
            self.arm_to(f"{name}~via", "via-point", mid, ctx, None, loaded, depth + 1, pitch_free)
            self.arm_to(name, note, q, ctx, tg, loaded, depth + 1, pitch_free)
            return
        self.add(name, note, "arm", q, ctx, tg, loaded, pitch_free=pitch_free)

    def _pitch(self, q: dict) -> dict:
        self.rig.set(q)
        return {s: self.rig.pitch_deg(s) for s in "rl"}

    def unfold(self, name: str, note: str, q_goal: dict, tg: dict | None) -> None:
        """From the present posture (the robot's reset pose) to q_goal, which is far away in joint space (the
        upper arm turns half a circle). Tried in a fixed order, the first sequence in which every move keeps
        the rules is taken: torso first, in three parts; elbows to a straighter angle; then the twist joints
        (3, 5, 6, 7) and the shoulder joints (1, 2) in either order; elbows to their goal. A straight joint move
        with via-points if none passes."""
        here = self.q()
        goal = {**here, **{n: q_goal[n] for n in ik.BODY + ik.ARM_L + ik.ARM_R}}
        both = lambda idx: [a[i - 1] for a in (ik.ARM_L, ik.ARM_R) for i in idx]      # noqa: E731
        to_goal = lambda names: (lambda q: {**q, **{n: goal[n] for n in names}})       # noqa: E731
        def torso_steps(parts: int) -> list:
            return [(f"torso {k}/{parts}", lambda q, f=k / parts: {**q, **{n: here[n] + f * (goal[n] - here[n]) for n in ik.BODY}})
                    for k in range(1, parts + 1)]

        torso = torso_steps(3)
        twist, shoulder = ("twist", to_goal(both((3, 5, 6, 7)))), ("shoulder", to_goal(both((1, 2))))

        def elbow(angle_r: float):
            return (f"elbow {angle_r:+.1f}", lambda q: {**q, ik.ARM_R[3]: angle_r, ik.ARM_L[3]: float(ss.MIRROR[3] * angle_r)})

        seqs = [torso + [elbow(j4)] + mid + [("elbow", to_goal(both((4,))))]
                for j4 in (-0.6, -0.9, -0.3, 0.0, -1.2) for mid in ([twist, shoulder], [shoulder, twist])]
        for seq in seqs:
            steps, q, ok = [], here, True
            for label, fn in seq:
                nxt = fn(q)
                ok = self.rig.move(q, nxt, Ctx(), "", n=31, line=False)["refusal"] is None
                if not ok:
                    break
                steps.append((label, nxt))
                q = nxt
            if ok and all(self.leg(a, b, "arm", Ctx(), "")["ok"] for a, b in zip([here] + [s[1] for s in steps[:-1]],
                                                                                 [s[1] for s in steps])):
                for k, (label, qq) in enumerate(steps):
                    last = k == len(steps) - 1
                    self.add(name if last else f"UNFOLD~{k + 1}", note if last else f"out of the reset pose: {label}",
                             "arm", qq, Ctx(), tg if last else None, False)
                return
        # no simple sequence: search a path for one arm at a time, the torso already in place
        # ... in three parts, or in more when a part passes the torso caps with the joints not arriving together
        parts = 3
        while parts < 24 and not all(self.leg(fa(here), fb(here), "arm", Ctx(), "")["ok"] for (_, fa), (_, fb) in
                                     zip([("", lambda q: q)] + torso_steps(parts)[:-1], torso_steps(parts))):
            parts *= 2
        q = here
        for k, (label, fn) in enumerate(torso_steps(parts)):
            q = fn(q)
            self.add(f"UNFOLD~t{k + 1}", f"out of the reset pose: {label}", "arm", q, Ctx(), None, False)
        for side, tag in (("r", "right"), ("l", "left")):
            target = {**q, **{n: goal[n] for n in ss.ARMS[side]}}
            check = lambda x, y: self.leg(x, y, "arm", Ctx(), "")["ok"]      # noqa: E731
            # first a path that keeps the scoops below UNFOLD_MAX_Z (not swung over the head); any path if none
            way = arm_path(self.rig, q, target, side, check=check, max_z=UNFOLD_MAX_Z, tries=1500)
            if way is None:
                print(f"      no path for the {tag} arm keeps the scoop below {UNFOLD_MAX_Z} m; taking one without that limit", flush=True)
                way = arm_path(self.rig, q, target, side, check=check)
            if way is None:
                print(f"      no path found for the {tag} arm; straight move with via-points", flush=True)
                self.arm_to(name, note, q_goal, Ctx(), tg, False)
                return
            # more room where a move inside the path leaves the joints too little (the first move starts from a
            # posture that is given): the carry posture has less to spare than the pad on one pair of the robot's
            # own parts, which made the search above drop the pad for every pair, the two scoops too. Search again
            # with the pad kept per kind of clearance, in a fixed order, and take the first path that mends it
            def inner_tight(path: list) -> bool:
                pts = [q] + path
                return any(sync_margin.too_tight(sync_margin.as_plan(
                    sync_margin.bound(self.rig, x, y, Ctx(), pose_error=sync_margin.POSE_ERRORS[-1]), sync_margin.POSE_ERRORS[-1]))
                    for x, y in list(zip(pts[:-1], pts[1:]))[1:])

            if inner_tight(way):
                for pad in (0.025, 0.018, 0.012):
                    wider = (arm_path(self.rig, q, target, side, pad=pad, check=check, max_z=UNFOLD_MAX_Z, tries=1500,
                                      pad_by_group=True)
                             or arm_path(self.rig, q, target, side, pad=pad, check=check, pad_by_group=True))
                    if wider is not None and not inner_tight(wider):
                        print(f"      {tag} arm: a path with {pad * 1e3:.0f} mm to spare, the first left too little room "
                              "for the joints to be off the in-step line", flush=True)
                        way = wider
                        break
            for k, qq in enumerate(way):
                last = side == "l" and k == len(way) - 1
                self.add(name if last else f"UNFOLD~{side}{k + 1}", note if last else f"out of the reset pose: {tag} arm",
                         "arm", qq, Ctx(), tg if last else None, False)
            q = target

    def rel_lips(self, q: dict) -> dict:
        """side -> (ahead, left, z) of the lip in the chassis frame, and the floor pitch."""
        self.rig.set(q)
        yaw = q["base_yaw"]
        fwd, left = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        out = {}
        for s in "rl":
            d = self.rig.bowl(s)[0] - np.array([q["base_x"], q["base_y"], 0.0])
            out[s] = (np.array([d @ fwd, d @ left, d[2]]), self.rig.pitch_deg(s))
        return out

    def to_carry(self, q_from: dict, base: dict, ctx: Ctx) -> list[dict]:
        """Postures that take the lips in straight lines (chassis frame) from posture q_from to the carry
        posture, the pitch going evenly to the carry pitch; the last one is the carry posture itself. The
        chassis is at `base` in all of them. Reversed, the same postures lead from the carry posture to q_from."""
        a = self.rel_lips({**q_from, **base})
        b = self.rel_lips({**q_from, **self.carry_arms, **base})
        n = max(1, *(int(np.ceil(np.linalg.norm(b[s][0] - a[s][0]) / 0.08)) for s in "rl"),
                *(int(np.ceil(abs(b[s][1] - a[s][1]) / 6.0)) for s in "rl"))
        yaw = base["base_yaw"]
        fwd, left = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        origin = np.array([base["base_x"], base["base_y"], 0.0])
        out, q = [], {**q_from, **base}
        for k in range(1, n):
            tg = {}
            for s in "rl":
                p = a[s][0] + (b[s][0] - a[s][0]) * k / n
                tg[s] = ArmTarget(tuple(origin + p[0] * fwd + p[1] * left + [0, 0, p[2]]), a[s][1] + (b[s][1] - a[s][1]) * k / n)
            q = self.rig.solve_arms(base, tg, q, replace(ctx, band=None), mg=CHAIN_MARGIN)
            out.append(q)
        return out + [{**q, **self.carry_arms, **base}]

    def chain_ok(self, q_from: dict, qs: list[dict], base: dict, ctx: Ctx, loaded: bool) -> bool:
        """Whether the arm moves q_from -> qs[0] -> ... keep the rules with the chassis at `base` (a trial: nothing
        is added to the plan)."""
        mc = replace(ctx, band=self.carry_band() if loaded else None)
        prev = {**q_from, **base}
        for q in qs:
            q = {**q, **base}
            if not self.posture(q, None, ctx, "")[1] or not self.leg(prev, q, "arm", mc, "")["ok"]:
                return False
            prev = q
        return True

    def halved(self, qa: dict, qb: dict, ctx: Ctx, depth: int) -> list[dict] | None:
        """Joint mid-points to put between qa and qb so that every piece of the straight joint move keeps the
        rules (a trial: nothing is added to the plan). [] when the move passes as it is; None when `depth`
        halvings do not mend it. The pieces lie on the in-step line of the whole move, so halving only takes
        away what the joints stray from it when they do not arrive together."""
        if self.leg(qa, qb, "arm", ctx, "")["ok"]:
            return []
        if depth == 0:
            return None
        mid = {n: 0.5 * (qa[n] + qb[n]) for n in qb}
        first = self.halved(qa, mid, ctx, depth - 1)
        second = None if first is None else self.halved(mid, qb, ctx, depth - 1)
        return None if second is None else first + [mid] + second

    def path(self, name: str, note: str, qs: list[dict], base: dict, ctx: Ctx, loaded: bool, tg: dict | None = None) -> None:
        """Arm waypoints qs with the chassis at `base`; the last one gets the name, the others name~k."""
        for k, q in enumerate(qs):
            last = k == len(qs) - 1
            self.goto(name if last else f"{name}~{k + 1}", note if last else f"on the way to {name}", {**q, **base},
                      ctx, tg if last else None, loaded)

    def goto(self, name: str, note: str, q: dict, ctx: Ctx, tg: dict | None, loaded: bool, pitch_free: bool = False,
             depth: int = 0) -> None:
        """Arm move to q. When the straight joint move breaks a rule, a waypoint is put in its middle: lips and
        pitch half way, solved from the joint mid-point (twice at most; after that the move is added as it is
        and fails the plan)."""
        a = self.wps[-1]
        probe = dict(_ctx=ctx, loaded=loaded, _pitch_free=pitch_free, floor_pitch_deg=self._pitch(q))
        mc = self.move_ctx(a, probe)
        if depth < 6 and not self.leg(a["joints"], q, "arm", mc, name)["ok"]:
            rig = self.rig
            ends = []
            for qq in (a["joints"], q):
                rig.set(qq)
                ends.append({s: (rig.bowl(s)[0], rig.pitch_deg(s)) for s in "rl"})
            mid_tg = {s: ArmTarget(tuple(0.5 * (ends[0][s][0] + ends[1][s][0])), 0.5 * (ends[0][s][1] + ends[1][s][1]))
                      for s in "rl"}
            base = {n: q[n] for n in ik.BASE}
            solve_ctx = replace(ctx, band=None, plane=rig.bail_plane() if ctx.plane is not None else None)
            alike = abs(mid_tg["r"].pitch_deg - mid_tg["l"].pitch_deg) < 0.5      # else one scoop tips alone
            q_mid = {n: 0.5 * (a["joints"][n] + q[n]) for n in q}
            near = depth >= 4 or all(np.linalg.norm(ends[0][s][0] - ends[1][s][0]) < 0.04
                                     and abs(ends[0][s][1] - ends[1][s][1]) < 2.0 for s in "rl")
            # ends that differ in posture but hardly in lip and pitch (the last step into the carry posture), or a
            # move that new postures did not mend: the joint mid-point, so that each half is the same move at half
            # the size; else a new posture half way
            mid = q_mid if near else rig.solve_arms(base, mid_tg, q_mid, solve_ctx, mg=CHAIN_MARGIN,
                                                    mirror=None if alike else False)
            stem = name.split("~")[0]
            self.goto(f"{stem}~m", f"on the way to {stem}", mid, ctx, None, loaded, pitch_free, depth + 1)
            self.goto(name, note, q, ctx, tg, loaded, pitch_free, depth + 1)
            return
        self.add(name, note, "arm", q, ctx, tg, loaded, pitch_free=pitch_free)

    def combo(self, name: str, note: str, pose_q: dict, ctx: Ctx, arms: dict, arms_name: str, loaded: bool = False) -> bool:
        """A chassis leg with the arms going straight to the joint posture `arms` during it, added only when it
        passes for every combination of chassis and arm progress. False: nothing added, the caller does the
        two one after the other."""
        a = self.wps[-1]
        prev = a["joints"]
        q_end = {**prev, **arms, **{n: pose_q[n] for n in ik.BASE}}
        probe = dict(_ctx=ctx, loaded=loaded, _pitch_free=False, floor_pitch_deg=self._pitch(q_end))
        pc = self.leg(prev, q_end, "combo", self.move_ctx(a, probe), name)
        if not pc["ok"]:
            print(f"      combo {name} + {arms_name} rejected ({pc.get('failed')})", flush=True)
            return False
        if not self.fits(prev, q_end, self.move_ctx(a, probe), f"combo {name} + {arms_name}"):
            return False
        self.add(name, f"{note} [{arms_name} during the leg]", "drive", q_end, ctx, None, loaded,
                 dict(combo_group=name, leg_check=pc, relative_move=relative_move(prev, q_end), arms_during_drive=arms_name))
        print(f"      combo {name} + {arms_name} ok: env {pc['min_env_clearance_m']:.3f} {pc['closest']}", flush=True)
        return True

    def flow_leg(self, name: str, note: str, pose_q: dict, ctx: Ctx, qs: list[dict], arms_name: str, loaded: bool = False,
                 tg: dict | None = None) -> bool:
        """--flow: ONE chassis leg with the arms passing through the postures qs during it. Where the chassis is
        when the arms pass each posture is what flow.py drives: smoothstep of the share of the joint path done.
        Every piece is checked as a chassis leg with moving arms (every combination of chassis and arm progress
        inside the piece), and must leave the runner room (fits). tg: the targets of the last posture.
        False: nothing added."""
        a = self.wps[-1]
        prev, moving = a["joints"], ik.BODY + ik.ARM_L + ik.ARM_R + ik.HEAD
        pts = [prev] + [{n: q[n] for n in moving} for q in qs]
        lens = [max(abs(y[n] - x[n]) for n in moving) for x, y in zip(pts[:-1], pts[1:])]
        if min(lens) <= 1e-4:
            return False
        done, cells, q_from, w_from = np.cumsum(lens) / sum(lens), [], prev, a
        for k, arm in enumerate(pts[1:]):
            share = 1.0 if k == len(qs) - 1 else float(flow.smoothstep(done[k]))
            q_end = {**q_from, **arm, **{n: prev[n] + share * (pose_q[n] - prev[n]) for n in ik.BASE}}
            probe = dict(_ctx=ctx, loaded=loaded, _pitch_free=False, floor_pitch_deg=self._pitch(q_end), _empty=self.empty)
            pc = self.leg(q_from, q_end, "combo", self.move_ctx(w_from, probe), name)
            if not pc["ok"] or not self.posture(q_end, None, ctx, name)[1]:
                print(f"      {name} with {arms_name} in {len(qs)} pieces rejected at piece {k + 1} ({pc.get('failed')})", flush=True)
                return False
            cells.append((q_from, q_end, pc, self.move_ctx(w_from, probe)))
            q_from, w_from = q_end, probe
        if not all(self.fits(q0, q1, mc, f"{name} with {arms_name}, piece {k + 1} of {len(cells)}")
                   for k, (q0, q1, _pc, mc) in enumerate(cells)):
            return False
        for k, (q0, q1, pc, _mc) in enumerate(cells):
            last = k == len(cells) - 1
            self.add(name if last else f"{name}~{k + 1}", f"{note} [{arms_name} during the leg]", "drive", q1, ctx,
                     tg if last else None, loaded,
                     dict(combo_group=name, chassis_leg=name, leg_check=pc, relative_move=relative_move(q0, q1),
                          arms_during_drive=arms_name))
        print(f"      {name} with {arms_name} in {len(qs)} pieces ok", flush=True)
        return True

    def over_wall(self, name: str, note: str, pose_q: dict, ctx: Ctx, arms: dict, arms_name: str, loaded: bool = False,
                  tg: dict | None = None, to_bin: bool = False) -> bool:
        """--flow: ONE chassis leg to the bin (to_bin) or away from it on which the scoops are as high as they are
        over the bin for as long as they are near its wall: the arms pass one posture more on the way to the joint
        posture `arms`, and the raise (to the bin) or the lowering (away from it) is done between that posture and
        the end of the leg that is away from the bin. The straight joint line would do the two together and bring
        the scoops down between the walls of the cutout (or leave them there on the way in) with the chassis not
        yet where it stops.

        The posture is a point of the straight joint line, a share of VIA_SHARES from its end at the bin, raised
        by the solver from that very point until the scoops are as high as at that end (lip ahead and pitch as
        on the line, lips as far apart as at the ends). Tried shortest joint path first and, of equal paths, the
        one nearest the far end first; the first that passes flow_leg is taken. False: nothing added."""
        a = self.wps[-1]
        prev, rig, moving = a["joints"], self.rig, ik.BODY + ik.ARM_L + ik.ARM_R + ik.HEAD
        base = {n: prev[n] for n in ik.BASE}
        ends = {**prev, **arms}, prev                        # the arms' postures at the bin and away from it
        if not to_bin:
            ends = ends[::-1]
        tools = rig.tool["r"] + rig.tool["l"]

        def low(q: dict) -> float:
            rig.set({**q, **base})
            return rig.low_point(tools)

        rel = [self.rel_lips({**q, **base}) for q in ends]
        yaw = base["base_yaw"]
        fwd, across = np.array([np.cos(yaw), np.sin(yaw), 0.0]), np.array([-np.sin(yaw), np.cos(yaw), 0.0])
        origin = np.array([base["base_x"], base["base_y"], 0.0])
        tries = []
        for share in VIA_SHARES:
            seed = {**prev, **{n: ends[0][n] + share * (ends[1][n] - ends[0][n]) for n in moving}}
            on_line, up = self.rel_lips(seed), low(ends[0]) - low(seed)
            tgs = {}
            for s in "rl":
                (ahead, _left, z), pitch = on_line[s]
                left = rel[0][s][0][1] + share * (rel[1][s][0][1] - rel[0][s][0][1])
                tgs[s] = ArmTarget(tuple(origin + ahead * fwd + left * across + [0, 0, z + up]), pitch)
            via = rig.solve_arms(base, tgs, seed, replace(ctx, band=None), mg=CHAIN_MARGIN)
            via = {n: via[n] for n in moving}
            pts = [prev, via, arms]
            tries.append((round(sum(max(abs(y[n] - x[n]) for n in moving) for x, y in zip(pts[:-1], pts[1:])), 2),
                          -share, via))
        for length, far, via in sorted(tries, key=lambda v: v[:2]):
            print(f"      {name} over the wall: one posture more, {-far:g} of the joint line from its end at the bin "
                  f"(joint path {length:g} rad)", flush=True)
            if self.flow_leg(name, note, pose_q, ctx, [via, arms], arms_name, loaded, tg):
                return True
        return False

    def across(self, first: tuple, second: tuple, ctx: Ctx, arms: dict, arms_name: str, loaded: bool = False) -> bool:
        """--flow: two chassis legs in a row, (name, note, pose) each, with the arms going straight to the joint
        posture `arms` during both: the joint line is cut where the first leg ends, by the time each leg takes.
        False: nothing added."""
        a = self.wps[-1]
        prev = a["joints"]
        t1, t2 = leg_time(prev, first[2]), leg_time(first[2], second[2])
        f = t1 / (t1 + t2)
        mid = {n: prev[n] + f * (arms[n] - prev[n]) for n in arms}
        n0, ok0 = len(self.wps), self.ok
        if (self.combo(first[0], first[1], first[2], ctx, mid, f"{arms_name}, first part", loaded)
                and self.combo(second[0], second[1], second[2], ctx, arms, arms_name, loaded)
                and all(w["ok"] for w in self.wps[n0:])):
            return True
        del self.wps[n0:]
        self.ok = ok0
        return False

    def late(self, name: str, note: str, pose_q: dict, ctx: Ctx, arms: dict, arms_name: str, loaded: bool = False) -> bool:
        """--flow: the arms start on their straight way to the joint posture `arms` with the chassis still and
        finish it during the chassis leg; the part done before the leg is the smallest of a quarter, a half and
        three quarters that passes. False: nothing added."""
        a = self.wps[-1]
        prev = a["joints"]
        for share in (0.25, 0.5, 0.75):
            mid = {**prev, **{n: prev[n] + share * (arms[n] - prev[n]) for n in arms}}
            probe = dict(_ctx=ctx, loaded=loaded, _pitch_free=loaded, floor_pitch_deg=self._pitch(mid))
            if not self.leg(prev, mid, "arm", self.move_ctx(a, probe), name)["ok"]:
                continue
            n0, ok0 = len(self.wps), self.ok
            self.add(f"{arms_name}_PART", f"{arms_name}: the part before the chassis moves", "arm", mid, ctx, None, loaded,
                     pitch_free=loaded)
            if self.wps[-1]["ok"] and self.combo(name, note, pose_q, ctx, arms, arms_name, loaded):
                return True
            del self.wps[n0:]
            self.ok = ok0
        return False

    def drive(self, name: str, note: str, pose_q: dict, ctx: Ctx = Ctx(), arms: dict | None = None,
              arms_name: str = "", arms_tg: dict | None = None, loaded: bool = False) -> None:
        """A chassis leg. With `arms` (joint posture at the end) the arms move during the leg, if that passes
        for every combination of chassis and arm progress; else arms first (or last), then the plain leg."""
        a = self.wps[-1]
        prev = a["joints"]
        end_base = {n: pose_q[n] for n in ik.BASE}
        probe = dict(_ctx=ctx, loaded=loaded, _pitch_free=False, floor_pitch_deg=a["floor_pitch_deg"])
        mc = self.move_ctx(a, probe)
        if arms is not None:
            q_end = {**prev, **arms, **end_base}
            pc = self.leg(prev, q_end, "combo", mc, name)
            if pc["ok"] and self.fits(prev, q_end, mc, f"combo {name}"):
                self.add(name, f"{note} [{arms_name} during the leg]", "drive", q_end, ctx, arms_tg, loaded,
                         dict(combo_group=name, leg_check=pc, relative_move=relative_move(prev, q_end),
                              arms_during_drive=arms_name))
                print(f"      combo ok: env {pc['min_env_clearance_m']:.3f} {pc['closest']}", flush=True)
                return
            print(f"      combo {name} rejected ({pc.get('failed', 'no room for a steady error')}); arms and chassis one after the other", flush=True)
            q_first = {**prev, **arms}                      # arms first at the present chassis pose ...
            first_ok = (self.leg(prev, q_first, "arm", mc, name)["ok"]
                        and self.leg(q_first, {**q_first, **end_base}, "drive", mc, name)["ok"])
            if first_ok:
                self.arm_to(arms_name, f"{arms_name} before the leg", q_first, ctx, None, loaded)
                prev = self.q()
            else:                                           # ... or the plain leg, then the arms
                q_drive = {**prev, **end_base}
                pc = self.leg(prev, q_drive, "drive", mc, name)
                self.add(name, note, "drive", q_drive, ctx, None, loaded,
                         dict(leg_check=pc, relative_move=relative_move(prev, q_drive)))
                self.ok &= pc["ok"]
                self.arm_to(arms_name, f"{arms_name} after the leg", {**q_drive, **arms}, ctx, arms_tg, loaded)
                return
        q_end = {**prev, **end_base}
        pc = self.leg(prev, q_end, "drive", mc, name)
        self.add(name, note, "drive", q_end, ctx, arms_tg if arms is not None else None, loaded,
                 dict(leg_check=pc, relative_move=relative_move(prev, q_end)))
        self.ok &= pc["ok"]
        if not pc["ok"]:
            print(f"  FAIL leg {name}: {pc.get('failed')}", flush=True)


LEAST_POSE_ERROR = None        # --least-pose-error: (m, deg), the accepted chassis pose error no stop may go under


def least_pose_error(m: float, deg: float) -> None:
    """Keep only the accepted chassis pose errors of sync_margin that are at least (m, deg): a move that needs a
    smaller one is then too tight as it stands, so the planner does not take a leg that needs it and a plan that
    cannot do without fails. The plan says so (sync.least_pose_error)."""
    global LEAST_POSE_ERROR
    kept = tuple(pe for pe in sync_margin.POSE_ERRORS if pe[0] >= m - 1e-12 and pe[1] >= deg - 1e-12)
    if not kept:
        raise SystemExit(f"--least-pose-error {m:g} {deg:g}: the largest accepted pose error is "
                         f"{sync_margin.POSE_ERRORS[0][0]:g} m / {sync_margin.POSE_ERRORS[0][1]:g} deg")
    sync_margin.POSE_ERRORS, LEAST_POSE_ERROR = kept, (float(m), float(deg))


def body_gate(doc: dict) -> bool:
    """--com-limit / --torque-share: the whole-body centre of mass and the arm joint torques of the finished plan,
    at every waypoint and along the path it drives, empty and loaded (body_load.py). Written into the plan as
    `body_load`, with the declared product per scoop as `payload_kg_per_scoop`; False when a limit is passed at
    the declared payload. The reference payload (body_load.REFERENCE_KG) is computed and written as a result of
    its own. Without those options nothing is computed or written: True."""
    if BODY_LOAD is None:
        return True
    doc["payload_kg_per_scoop"] = float(BODY_LOAD["load_kg"])       # declared: what the gates decide at
    rep = json.loads(json.dumps(body_load.check(doc, **BODY_LOAD)))
    doc["body_load"] = rep
    for text in body_load.said(rep):
        print(f"      body load, {text.strip()}" if not text.startswith("  FAIL") else text.replace("  FAIL", "  FAIL body load,"), flush=True)
    return bool(rep["ok"])


def dock_line(wc: dict) -> float:
    """y (m) of the chassis centre at the front dock: DOCK_GAP short of what stands on the floor at the destination,
    and with the hopper also DOCK_DRUM_GAP short of the drum's wall. In the built-in cell the two are the same line
    (the base front decides, as before); where the drum stands further out over its base than there, the drum
    decides, so the robot is as far from the drum and its rim as the pour was worked out for."""
    by_base = g2_model.dest_footprint()[1] * IN - DOCK_GAP
    if wc["dest_kind"] != "hopper":
        return by_base
    hp = g2_model.HOPPER
    by_drum = (hp["cy"] - hp["inner_r"] - hp["wall"]) * IN - DOCK_DRUM_GAP
    return by_drum if by_drum < by_base - 1e-9 else by_base


def cutout_entry_y() -> float:
    """Where the dig's centre line is across the bin, from the bin's middle (m, robot's left positive): the middle
    of the cutout when the wall that faces the bin station has one, so that the arms pass the opening with the
    same room on both sides; else the bin's middle. Read from the model's own cutout (the one the rig was built
    with), so a cutout in the wall's middle gives exactly 0."""
    cut = g2_model.bin_cutout()
    return float(cut["x"]) * IN if cut and cut["side"] == "w" else 0.0


def leg_time(qa: dict, qb: dict) -> float:
    """s a chassis leg takes at the chassis limits of FLOW_LIMITS, from rest to rest."""
    L = FLOW_LIMITS

    def ramp(d: float, v: float, a: float) -> float:
        return d / v + v / a if d >= v * v / a else 2.0 * float(np.sqrt(d / a))

    return max(ramp(float(np.hypot(qb["base_x"] - qa["base_x"], qb["base_y"] - qa["base_y"])), L["lin_v"], L["lin_a"]),
               ramp(abs(qb["base_yaw"] - qa["base_yaw"]), L["yaw_v"], L["yaw_a"]))


def arm_path(rig: Rig, qa: dict, qb: dict, side: str, pad: float = 0.012, step: float = 0.35, tries: int = 4000,
             seed: int = 0, check=None, max_z: float | None = None, pad_by_group: bool = False) -> list[dict] | None:
    """Joint-space path for one arm from qa to qb (everything else as in qa): two trees grown toward each other
    from a fixed random sequence (so the result is the same every time), then shortened. Every posture keeps the
    clearances with `pad` to spare and the coupled joint limits. Returns the postures after qa, qb last.
    An end posture with less to spare than the pad: the plain rules for the whole path, or with pad_by_group each
    kind of clearance keeps what both ends have of the pad (so one near pair at an end does not cost the others
    their room)."""
    names = ss.ARMS[side]
    lo, hi = ik.bounds(rig.model, names)
    rng = np.random.default_rng(seed)
    vec = lambda q: np.array([q[n] for n in names])                 # noqa: E731
    full = lambda x: {**qa, **dict(zip(names, map(float, x)))}       # noqa: E731

    def free(x) -> bool:
        rig.set(full(x))
        if rig.chk.coupled_violation() > 0 or rig.wrist_excess() > 0:
            return False
        if max_z is not None and tool_top(rig, side) > max_z:
            return False
        return all(d >= req + pads.get(g, pad) for g, (d, req, _) in rig._margins(Ctx(), 0.12).items())

    def edge(x, y) -> bool:
        n = max(2, int(np.ceil(np.max(np.abs(y - x)) / 0.04)))
        return all(free(x + (y - x) * t) for t in np.linspace(0, 1, n + 1)[1:])

    a, b = vec(qa), vec(qb)
    pads: dict = {}
    if not (free(a) and free(b)):
        if pad_by_group:
            for x in (a, b):
                rig.set(full(x))
                for g, (d, req, _) in rig._margins(Ctx(), 0.12).items():
                    pads[g] = max(0.0, min(pads.get(g, pad), d - req))
        else:
            pad = 0.0                            # an end posture has less to spare than the pad: plain rules then
    trees = [([a], [-1]), ([b], [-1])]

    def extend(tree, x):
        pts, par = tree
        i = int(np.argmin([np.max(np.abs(p - x)) for p in pts]))
        d = x - pts[i]
        new = pts[i] + d * min(1.0, step / max(np.max(np.abs(d)), 1e-9))
        if edge(pts[i], new):
            pts.append(new)
            par.append(i)
            return len(pts) - 1
        return None

    def trace(tree, i):
        out = []
        while i >= 0:
            out.append(tree[0][i])
            i = tree[1][i]
        return out

    path = None
    for k in range(tries):
        ta, tb = trees[k % 2], trees[1 - k % 2]
        i = extend(ta, rng.uniform(lo, hi))
        if i is None:
            continue
        x = ta[0][i]
        while True:                              # pull the other tree toward the new point
            j = extend(tb, x)
            if j is None:
                break
            if np.max(np.abs(tb[0][j] - x)) < 1e-9:
                pa, pb = trace(ta, i), trace(tb, j)
                path = (pa[::-1] + pb[1:]) if k % 2 == 0 else (pb[::-1] + pa[1:])
                break
        if path:
            break
    if path is None:
        return None
    def move_ok(x, y) -> bool:                   # the planner's own move check: in step and independent arrival
        n = max(5, int(np.ceil(np.max(np.abs(y - x)) / 0.05)) + 1)
        if not edge(x, y):
            return False
        if check is not None:
            return bool(check(full(x), full(y)))
        return rig.move(full(x), full(y), Ctx(), "", n=n, line=False)["refusal"] is None

    i = 0                                        # shorten: from each point jump to the farthest one in direct reach
    short = [path[0]]
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not move_ok(path[i], path[j]):
            j -= 1
        short.append(path[j])
        i = j

    def split(x, y, depth: int) -> list:         # a short move the two arrival profiles disagree on: halve it
        if depth == 0 or move_ok(x, y):
            return [y]
        m = 0.5 * (x + y)
        return split(x, m, depth - 1) + split(m, y, depth - 1)

    out = []
    for x, y in zip(short[:-1], short[1:]):
        out += split(x, y, 4)
    return [full(x) for x in out]


def blend(wps: list[dict]) -> int:
    """Mark runs of arm waypoints to be driven as ONE smooth move through all of them (no stop at the inner ones):
    they get a common `combo_group`, which replay.py times with a single ease-in / ease-out over the run, at the
    same joint speed limits. A run ends at a chassis leg, where the digging flag or the speed scale changes, and
    at the end of a dump (the pour gets its pause). The joint path itself, straight from waypoint to waypoint,
    is the one the plan checked. Returns the number of runs."""
    runs, run = 0, []

    def close() -> None:
        nonlocal runs, run
        if len(run) > 1:
            runs += 1
            for w in run:
                w["combo_group"] = f"blend{runs}"
        run = []

    for w in wps[1:]:
        same = run and (run[-1].get("dig"), run[-1].get("speed_scale", 1.0)) == (w.get("dig"), w.get("speed_scale", 1.0))
        if w["kind"] != "arm" or w.get("combo_group"):
            close()
            continue
        if run and not same:
            close()
        run.append(w)
        if w["name"].split("~")[0].startswith("DUMP") and "~" not in w["name"]:
            close()
    close()
    return runs


def same_posture(qa: dict, qb: dict) -> bool:
    """Whether two postures are the same as a plan file writes them (joints to 1e-5)."""
    return all(abs(qa[n] - qb[n]) < 1e-5 for n in qb)


def tool_top(rig: Rig, side: str) -> float:
    """Height of the highest point of a scoop in the posture the rig is in (bounding spheres of its geoms)."""
    return max(float(rig.data.geom_xpos[g][2] + rig.model.geom_rbound[g]) for g in rig.tool[side])


def tool_half_width(rig: Rig, q: dict, side: str) -> float:
    """Half the width of a scoop across the robot, from the boxes around its collision geoms at posture q."""
    rig.set(q)
    m, d = rig.model, rig.data
    left = np.array([-np.sin(q["base_yaw"]), np.cos(q["base_yaw"]), 0.0])
    lip, ext = rig.bowl(side)[0], 0.0
    for g in rig.tool[side]:
        c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
        R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        for sign in np.array(np.meshgrid(*[(-1, 1)] * 3)).T.reshape(-1, 3):
            ext = max(ext, abs(float((p + R @ (c + h * sign) - lip) @ left)))
    return ext


def pose_budget(rig: Rig, qa: dict, qb: dict, ctx: Ctx) -> dict:
    """Least workcell margin of an arm move when the chassis stopped up to the budget off its pose."""
    worst = None
    b, y = POSE_BUDGET_M, np.deg2rad(POSE_BUDGET_DEG)
    for dx in (-b, 0.0, b):
        for dy in (-b, 0.0, b):
            for dyaw in (-y, 0.0, y):
                if dx == dy == dyaw == 0.0:
                    continue
                qa2, qb2 = _offset(qa, dx, dy, dyaw), _offset(qb, dx, dy, dyaw)
                sw = rig.move(qa2, qb2, replace(ctx, band=None, surface_z=None, plane=None), "", n=9, line=False)
                if worst is None or sw["env_margin"] < worst[0]:
                    worst = (sw["env_margin"], sw["env_m"], sw["env_required"], sw["env_pair"],
                             f"({dx * 100:+.0f} cm, {dy * 100:+.0f} cm, {np.rad2deg(dyaw):+.0f} deg)")
    return dict(budget=f"+-{POSE_BUDGET_M * 100:.0f} cm, +-{POSE_BUDGET_DEG:.0f} deg", min_env_clearance_m=round(worst[1], 4),
                env_required_m=worst[2], closest=worst[3], offset=worst[4], meets_requirement=bool(worst[0] >= 0),
                no_contact=bool(worst[1] > 0))


def carry_end(q_reset: dict, q_carry: dict, facing: dict) -> dict:
    """The posture the way out of the reset pose ends in (Planner.unfold) and the flowing cycle starts in: torso
    and arms of the carry posture, the rest as in the reset pose, the chassis facing the bin."""
    return {**q_reset, **facing, **{n: q_carry[n] for n in ik.BODY + ik.ARM_L + ik.ARM_R}}


def lower_on_the_slide(P: Planner, away: tuple, home: tuple, carry_arms: dict) -> bool:
    """--flow: turn away from the destination with the scoops still, then lower them to the carry posture during
    the slide home. False: nothing added."""
    n0, ok0, here = len(P.wps), P.ok, P.q()
    if P.leg(here, {**here, **{n: away[2][n] for n in ik.BASE}}, "drive", P.move_ctx(P.wps[-1], dict(
            _ctx=Ctx(), loaded=False, _pitch_free=False, floor_pitch_deg=P.wps[-1]["floor_pitch_deg"])), "")["ok"]:
        P.drive(*away)
        if P.combo(*home, Ctx(), carry_arms, "CARRY_EMPTY") and all(w["ok"] for w in P.wps[n0:]):
            return True
    del P.wps[n0:]
    P.ok = ok0
    return False


def speed_scale(w: dict) -> float:
    """Share of the speed a plan drives the move into waypoint w with (--dig-speed, --lift-speed)."""
    stage = w["name"].split("~")[0]
    if w["dig"] and w["kind"] == "arm" and DIG_SPEED != 1.0 and stage in ("PLUNGE", "PUSH", "TURN"):
        return DIG_SPEED
    if w["dig"] and w["kind"] == "arm" and LIFT_SPEED != 1.0 and stage in ("LIFT", "TURN_UP", "CLEAR"):
        return LIFT_SPEED
    return 1.0


def flange_block(rig: Rig, wps: list[dict]) -> dict:
    """What a plan says of the camera mount on the flange ({} without it): the scoops sit one plate further out and
    the wrist roll is held to the bound. The bound was measured for an elbow down to FLANGE_CAMERA_J4_VALID; deeper
    than that only the clearance pairs keep the plug off the arm (they are checked on every posture and move), so
    the plan says where that is."""
    if g2_model.CAMERA != "flange":
        return {}
    j4 = {w["name"]: min(w["joints"][ik.ARM_R[3]], w["joints"][ik.ARM_L[3]]) for w in wps}
    deeper = sorted(n for n, v in j4.items() if v < ik.FLANGE_CAMERA_J4_VALID - 1e-4)    # joints are written to 1e-5
    flange = dict(camera_plate_m=g2_model.flange_mount()["plate_t_m"],
                  wrist_j7_max_deg=round(float(np.rad2deg(ik.FLANGE_CAMERA_J7_MAX)), 3),
                  wrist=dict(largest_abs_j7_deg=round(float(np.rad2deg(max(abs(w["joints"][n]) for w in wps for n in ik.WRIST_J7))), 2),
                             deepest_elbow_j4_deg=round(float(np.rad2deg(min(j4.values()))), 2),
                             bound_measured_down_to_j4_deg=round(float(np.rad2deg(ik.FLANGE_CAMERA_J4_VALID)), 1),
                             waypoints_with_a_deeper_elbow=deeper))
    print(f"      wrist roll at most {flange['wrist']['largest_abs_j7_deg']} deg (bound {flange['wrist_j7_max_deg']:g}); "
          f"deepest elbow {flange['wrist']['deepest_elbow_j4_deg']} deg"
          + (f"; deeper than the {flange['wrist']['bound_measured_down_to_j4_deg']:g} deg the bound was measured for at "
             f"{deeper}: there only the clearance pairs keep the plug off the arm" if deeper else ""), flush=True)
    return flange


def plan(tool: str, bin_in: float, params: DigParams, out: Path) -> int:
    rules = replace(ss.RULES, **RULE_OVERRIDES)
    rig = Rig(bin_height_in=bin_in, jib_corner="front_right", rules=rules)
    other = Rig(bin_height_in=bin_in, jib_corner="rear_right", rules=rules) if rig.jib_corner else None    # the carton has no jib
    wc = rig.wc
    active = {"both": ("r", "l"), "right": ("r",), "left": ("l",)}[params.arms]
    if params.entry_y is None:           # not given: the dig is centred on the cutout, or on the bin without one
        params = replace(params, entry_y=cutout_entry_y())
    P = Planner(rig, other, active)
    carry = P.carry
    free = Ctx()
    if PREP:
        return _prep(P, tool, out)

    # ---- the dig first: it fixes the bin station -------------------------------------------------------------------
    res = ss.dig(rig, params, moves_n=25)
    if not res.ok:
        print(f"DIG REFUSED {res.refusal}")
        for t in res.tried:
            print("   ", t)
        OUT.mkdir(exist_ok=True)
        out.write_text(json.dumps(dict(task="scoop cycle", expected_end_effector=tool, all_ok=False,
                                       dig=dict(params=params.written(), refused=str(res.refusal), tried=res.tried)), indent=2))
        print("ALL_OK False ->", out.name)
        return 1
    chain = ss.prune(rig, res.waypoints, active)
    # pruning joins short moves into longer ones; when one of those fails the planner's own move check (it samples
    # the two arrival profiles more finely than the skill), the chain is taken as the skill made it and pruned
    # again below, piece by piece and by that check (_prune_dig)
    by_piece = not all(P.leg(a["q"], b["q"], "arm", replace(b["ctx"], band=None), "")["ok"] for a, b in zip(chain[:-1], chain[1:]))
    if by_piece:
        chain = list(res.waypoints)
    station = res.station
    print(f"dig ok: {len(res.waypoints)} waypoints, {len(chain)} after pruning; chassis {pose_in(station)}; {res.summary}", flush=True)

    # ---- postures used on the way ----------------------------------------------------------------------------------
    start = base_q(START)
    tg_carry = rel_targets(rig, start, CARRY_AHEAD, CARRY_Z)
    # every posture the planner itself solves (not the dig chain, which has its own move checks) stays inside the
    # torso caps by SOLVE_SPARE: the moves between them then keep the caps also when the torso joints do not
    # arrive together
    rig.solve_spare = SOLVE_SPARE
    q_carry = rig.solve_arms(start, tg_carry, ss.seed_q("carry"), free)
    arms_of = lambda q: {n: q[n] for n in ik.BODY + ik.ARM_L + ik.ARM_R + ik.HEAD}     # noqa: E731
    carry_arms = arms_of(q_carry)
    P.carry_arms = carry_arms

    # 1. reset pose, carry posture, turn to the bin
    q_reset = {**rig.head, **start, **{n: 0.0 for n in ik.BODY}, **ik.RESET_POSE}
    if FLOW:
        # the cycle starts where the preparation plan (--prep) ends: the carry posture at the start place, facing the bin
        facing = base_q((START[0], START[1], 0.0))
        P.add("CARRY", "both scoops in front of the chest at the carry pitch, empty: the cycle starts and ends here",
              "arm", carry_end(q_reset, q_carry, facing), free, rel_targets(rig, facing, CARRY_AHEAD, CARRY_Z))
    else:
        P.add("RESET", "robot reset pose (both arms j2 = -1.571), as read on the robot", "arm", q_reset, free)
        P.drive("TURN_TO_BIN", "turn in place to face the source bin, arms still in the reset pose",
                base_q((START[0], START[1], 0.0)))
        P.unfold("CARRY", "both scoops in front of the chest at the carry pitch, empty", q_carry,
                 rel_targets(rig, base_q((START[0], START[1], 0.0)), CARRY_AHEAD, CARRY_Z))

    # 2. to the bin, scoops above it. Near way: drive up with the scoops moving (or drive, then move them).
    #    Far way (a bin taller than the carry height): raise the scoops well before the bin, then drive in.
    above, clear = chain[0], chain[-1]
    far = {**station, "base_x": station["base_x"] - FAR_BACKOFF}
    to_above = list(reversed(P.to_carry(above["q"], station, free)))        # carry -> ... -> last point before ABOVE
    here = P.q()
    if (P.leg(here, {**here, **arms_of(above["q"]), **station}, "combo", free, "DRIVE_TO_BIN")["ok"]
            and P.fits(here, {**here, **arms_of(above["q"]), **station}, free, "combo DRIVE_TO_BIN")):
        P.drive("DRIVE_TO_BIN", "drive to the bin station, scoops moving above the bin", station, free,
                arms_of(above["q"]), "ABOVE", above["targets"])
    elif FLOW and P.over_wall("DRIVE_TO_BIN", "drive to the bin station, scoops raised before they reach its wall", station, free,
                              arms_of(above["q"]), "ABOVE", tg=above["targets"], to_bin=True):
        pass
    elif P.chain_ok({**here, **station}, to_above[1:] + [above["q"]], station, free, False) \
            and P.leg(here, {**here, **station}, "drive", free, "")["ok"]:
        P.drive("DRIVE_TO_BIN", "drive to the bin station", station)
        P.path("ABOVE", "scoops above the bin at the entry pitch", to_above[1:] + [above["q"]], station, above["ctx"], False,
               above["targets"])
    else:
        P.drive("DRIVE_NEAR_BIN", "drive toward the bin and stop short of it", far)
        P.path("ABOVE", "scoops to the height and pitch they enter the bin with", to_above[1:] + [above["q"]], far, free, False)
        P.drive("DRIVE_TO_BIN", "drive up to the bin, scoops still", station, above["ctx"])

    # 3. the dig
    notes = dict(HOVER="down to just above the product", PLUNGE="plunge along the flat floor to the dig depth",
                 PUSH="level push: the scoops fill", TURN="turn to the exit pitch about the rear of the flat floor",
                 LIFT="lift out at the exit pitch", TURN_UP="turn up to the carry pitch",
                 CLEAR="scoops above the rim at the carry pitch")
    def halves(qa: dict, qb: dict, ctx: Ctx, depth: int) -> list[dict]:
        """Joint mid-points to put between qa and qb where the planner's move check fails (it samples the two
        arrival profiles more finely than the skill did): a shorter move strays less from the checked path."""
        if depth == 0 or P.leg(qa, qb, "arm", replace(ctx, band=None), "")["ok"]:
            return []
        mid = {n: 0.5 * (qa[n] + qb[n]) for n in qb}
        return halves(qa, mid, ctx, depth - 1) + [mid] + halves(mid, qb, ctx, depth - 1)

    dig_from = len(P.wps) - 1                         # the waypoint with the scoops above the bin
    for w in chain[1:]:
        stage = w["name"].split("~")[0]
        free_pitch = stage in ("PUSH", "TURN", "LIFT", "TURN_UP")
        for k, mid in enumerate(halves(P.q(), w["q"], w["ctx"], 2)):
            P.add(f"{w['name']}~h{k + 1}", f"on the way to {stage}", "arm", mid, w["ctx"], None, w["loaded"], pitch_free=free_pitch)
        P.add(w["name"], notes.get(stage, ""), "arm", w["q"], w["ctx"], w["targets"], w["loaded"], pitch_free=free_pitch)
    dig_pruned = _prune_dig(P, dig_from) if by_piece else None

    # 4. scoops back to the carry posture, back off, turn, slide to the hopper's front
    over = replace(clear["ctx"], dig=False)          # above the rim again: the digging exemption has ended
    to_carry = P.to_carry(clear["q"], station, over)
    near_back = {**station, "base_x": station["base_x"] - BACKOFF}
    if (FAST or FLOW) and P.combo("BACK_OFF", "back away from the bin", near_back, over, carry_arms, "CARRY_LOADED", loaded=True):
        back = near_back
    elif FLOW and P.over_wall("BACK_OFF", "back away from the bin, scoops lowered once they are past its wall", near_back, over,
                              carry_arms, "CARRY_LOADED", loaded=True):
        back = near_back
    elif (FAST or FLOW) and P.combo("BACK_OFF", "back away from the bin", far, over, carry_arms, "CARRY_LOADED", loaded=True):
        back = far
    elif FLOW and P.flow_leg("BACK_OFF", "back away from the bin", near_back, over, to_carry, "CARRY_LOADED", loaded=True):
        back = near_back
    elif FLOW and P.flow_leg("BACK_OFF", "back away from the bin", far, over, to_carry, "CARRY_LOADED", loaded=True):
        back = far
    elif P.chain_ok(P.q(), to_carry, station, over, True):
        P.path("CARRY_LOADED", "scoops back to the carry posture, over the bin", to_carry, station, over, True)
        back = {**station, "base_x": station["base_x"] - BACKOFF}
        P.drive("BACK_OFF", "back away from the bin", back, free, loaded=True)
    else:
        back = far
        P.drive("BACK_OFF", "back away from the bin, scoops still", back, over, loaded=True)
        P.path("CARRY_LOADED", "scoops back to the carry posture", to_carry, back, free, True)
    # the destination: the hopper (front dock, near half, nothing past the bail plane) or an open carton
    box = wc["dest_kind"] == "box"
    cx, near_rim_y = wc["hop_c"][0], wc["hop_c"][1] - wc["hop_r"]
    dock_y = dock_line(wc)
    standoff_y = dock_y - DOCK_APPROACH
    plane_ctx = Ctx(plane=rig.bail_plane())
    # both scoops pour at once when they fit the opening side by side, else one after the other, each centred
    half = max(tool_half_width(rig, q_carry, s) for s in "rl")
    span, clear_x = 2 * (ss.LAT + half) + 2 * POUR_MARGIN, 2 * wc["dest_half_x"]
    together = (not box) or span <= clear_x
    if POUR in ("together", "one"):
        together = POUR == "together"
    print(f"      destination {wc['dest_kind']}: opening {clear_x * 1e3:.0f} mm across, two scoops side by side need "
          f"{span * 1e3:.0f} mm (scoop {2 * half * 1e3:.0f} mm wide, lips {2 * ss.LAT * 1e3:.0f} mm apart, "
          f"{POUR_MARGIN * 1e3:.0f} mm each side): pour {'together' if together else 'one after the other'}", flush=True)
    pours_one = ([("_R", ("r",), cx - ss.LAT), ("_L", ("l",), cx + ss.LAT)] if box else
                 [("_L", ("l",), cx + ss.LAT + POUR_ONE_X["l"]), ("_R", ("r",), cx - ss.LAT + POUR_ONE_X["r"])])
    pours = [("", ("r", "l"), cx + (0.0 if box else HOP_X_SHIFT))] if together else pours_one
    as_docks = lambda ps: [{"base_x": x, "base_y": dock_y, "base_yaw": np.pi / 2} for _, _, x in ps]     # noqa: E731
    docks = as_docks(pours)

    # 5. raise the scoops, dock, dump
    n_dump = 8

    pour_torso: dict = {}          # --still-torso: the torso of the first dump end, kept through every pour

    def dump_chain(dock: dict, sides: tuple, q_level: dict | None = None) -> tuple:
        """Targets and postures of one pour at `dock`: the scoops in `sides` tip, the other stays level. The end
        of the dump is the steepest of DUMP_PITCHES that a lip position of DUMP_ENDS reaches (the wrist limit sits
        a few degrees lower for a scoop with a higher carry pitch), in that fixed order."""
        end = dict(inset=DUMP_INSET[1], dz=DUMP_DZ[1], pitch=DUMP_PITCHES[0])

        def targets(f: float, wish: bool = False) -> dict:
            out = {}
            for s in "rl":
                g = f if s in sides else 0.0                    # 0: level over the opening; 1: the end of the dump
                # hopper, one scoop at a time: both start level nearer the robot and higher, short of the jib, and
                # the one that does not pour waits there; where exactly it waits is a wish (it gives way to the jib
                # and the drum wall), its pitch is not
                wait = s not in sides and not box
                inset0, dz0 = POUR_ONE_WAIT if len(sides) == 1 and not box else (DUMP_INSET[0], DUMP_DZ[0])
                y = near_rim_y + inset0 + g * (end["inset"] - inset0)
                z = wc["hop_rim_z"] + dz0 + g * (end["dz"] - dz0)
                out[s] = ArmTarget((dock["base_x"] + (ss.LAT if s == "r" else -ss.LAT), y, z),
                                   carry[s] + g * (end["pitch"] - carry[s]), hold=wait or wish)
            return out

        def reached(q: dict) -> bool:
            ok = rig.report(q, targets(1.0), plane_ctx)["refusal"] is None
            rig.set(q)                           # the pitch really reached counts, not the target within its tolerance
            return ok and max(rig.pitch_deg(s) for s in sides) <= DUMP_MIN_PITCH - 0.3

        kw = {} if len(sides) == 2 else dict(lead=sides[0], mirror=False)
        q_end, found = None, False
        still = STILL_TORSO and bool(pour_torso) and q_level is not None
        if still:
            # the torso where the first pour left it, the other arm where it is: only the pouring arm is solved
            for pitch in DUMP_PITCHES:
                for inset, dz in DUMP_ENDS + (DUMP_ENDS_ONE if len(sides) == 1 else ()):
                    end.update(inset=inset, dz=dz, pitch=pitch)
                    q_end = {**q_level, **dock}
                    for s in sides:
                        q_end = rig.solve(dock, {s: targets(1.0)[s]}, q_end, (s,), plane_ctx, torso=False, mg=0.012)
                    found = reached(q_end)
                    if found:
                        break
                if found:
                    break
            if not found:
                print(f"      dump end {'+'.join(sides)}: out of reach with the torso of the pour before; torso free", flush=True)
                still = False
        for pitch in (() if found else DUMP_PITCHES):
            for inset, dz in DUMP_ENDS + (DUMP_ENDS_ONE if len(sides) == 1 else ()):
                end.update(inset=inset, dz=dz, pitch=pitch)
                for seed in (ss.seed_q("dump_max"), ss.seed_q("dump_40")):
                    q_end = rig.solve_arms(dock, targets(1.0), seed, plane_ctx, mg=0.012, **kw)
                    found = reached(q_end)
                    if found:
                        break
                if found:
                    break
            if found:
                break
        print(f"      dump end {'+'.join(sides)}: pitch {end['pitch']}, lip {end['inset'] * 1e3:.0f} mm past the near rim, "
              f"{end['dz'] * 1e3:.0f} mm above it{'' if found else ' (NOT reached)'}", flush=True)
        # the steps between level and the end are points on the way (held to their targets or not: HOLD_POUR_STEPS)
        steps, qk = [], q_end
        if STILL_TORSO and found:
            # only the pouring arm moves in the pour: the torso and the other arm stay as the end of the dump has
            # them, so no move of the pour can tilt the torso or disturb the scoop that waits, however the joints
            # arrive. Level is then where that torso lets the scoop be level (a wish, not a point to reach); a
            # later pour starts from the level posture it was given.
            if not pour_torso:
                pour_torso.update({n: q_end[n] for n in ik.BODY})
            for k in range(n_dump - 1, -1, -1):
                tg = targets(k / n_dump, wish=k == 0)
                if k == 0 and still:
                    qk = {**q_level, **dock}
                else:
                    for s in sides:
                        qk = rig.solve(dock, {s: tg[s]}, qk, (s,), plane_ctx, torso=False, mg=CHAIN_MARGIN)
                steps.insert(0, (k, qk, tg))
            return steps + [(n_dump, q_end, targets(1.0))], dict(end), found
        for k in range(n_dump - 1, -1, -1):      # walk back from the end of the dump to level
            tg = targets(k / n_dump)
            qk = rig.solve_arms(dock, tg, qk, plane_ctx, mg=CHAIN_MARGIN, **kw)
            steps.insert(0, (k, qk, tg))
        return steps + [(n_dump, q_end, targets(1.0))], dict(end), found

    chains = {}
    if together:
        chains[""] = dump_chain(docks[0], ("r", "l"))
        if not chains[""][2] and POUR == "auto":
            # no posture ends the dump with both scoops side by side (with the camera mount on the flange: the wrist
            # bound): one at a time, each lip further down inside the opening
            print("      the dump end is out of reach with both scoops side by side: pour one after the other", flush=True)
            together, pours, chains = False, pours_one, {}
            docks = as_docks(pours)
    standoff0 = {"base_x": docks[0]["base_x"], "base_y": standoff_y, "base_yaw": 0.0}
    standoff = {**standoff0, "base_yaw": np.pi / 2}
    dump_names, dump_ends = {}, {}
    q_pre, levelled, shifted = None, False, False
    for i, ((tag, sides, _), dock) in enumerate(zip(pours, docks)):
        steps, dump_ends[tag or "both"], _ = chains.get(tag) or dump_chain(dock, sides, q_pre)
        last_pour = i == len(pours) - 1
        if i == 0:
            q_pre = steps[0][1]
            slide = ("SLIDE_TO_HOPPER", "slide across to the front of the destination, well short of it", standoff0)
            turn = ("TURN_TO_HOPPER", "turn in place to face the destination", standoff)
            # --flow: the scoops rise while the chassis slides and turns, else while it turns, else after it
            if not (FLOW and P.across(slide, turn, free, arms_of(q_pre), "OVER_HOPPER", loaded=True)):
                P.drive(*slide, free, loaded=True)
                if not ((FAST or FLOW) and P.combo(*turn, free, arms_of(q_pre), "OVER_HOPPER", loaded=True)):
                    P.drive(*turn, free, loaded=True)
                    # --still-torso: the straight joint move, halved where the joints may not arrive on their own
                    mids = (P.halved(P.q(), {**q_pre, **standoff}, replace(free, band=P.carry_band()), HALVINGS)
                            if STILL_TORSO else None)
                    if mids is None:
                        lower = P.to_carry(q_pre, standoff, free)       # level over the opening -> ... -> carry, at the standoff
                        mids = list(reversed(lower))[1:]
                    P.path("OVER_HOPPER", "raise the scoops above the rim of the destination, level",
                           mids + [q_pre], standoff, free, True)
            P.drive("DOCK", "move up to the destination, scoops over the opening", dock, plane_ctx, loaded=True)
        else:
            if not shifted:
                P.drive(f"SHIFT{tag}", "slide across: the other scoop over the opening, scoops still", dock, plane_ctx, loaded=True)
            if not (STILL_TORSO and same_posture(P.q(), {**steps[0][1], **dock})):
                P.goto(f"DUMP{tag}~0", "tipping", {**steps[0][1], **dock}, plane_ctx, steps[0][2], True, pitch_free=True)
        # --fast: straight to the end of the dump and straight back (the planner still splits a move that fails)
        for k, qd, tg in (steps[-1:] if FAST or DIRECT_POUR else steps[1:]):
            last = k == n_dump
            P.goto(f"DUMP{tag}" if last else f"DUMP{tag}~{k}",
                   f"tip the {'scoops' if len(sides) == 2 else NAMES[sides[0]] + ' scoop'} nose down: dump" if last else "tipping",
                   qd, plane_ctx, tg if last or HOLD_POUR_STEPS else None, loaded=not (last and last_pour), pitch_free=True)
        for s in sides:
            dump_names[s] = f"DUMP{tag}"
        if POUR_HOLD > 0:
            P.wps[-1]["hold_s"] = POUR_HOLD      # the robot rests this long at the end of the tip: the last pieces slide out
        P.empty += sides
        # --flow: the emptied scoop comes level while the chassis slides across to the next pour
        # (from the start of the slide, or from part of the way to level on)
        across = (f"SHIFT{pours[i + 1][0]}", "slide across: the other scoop over the opening", docks[i + 1]) if not last_pour else None
        shifted = (FLOW and DIRECT_POUR and not last_pour
                   and (P.combo(*across, plane_ctx, arms_of(steps[0][1]), f"LEVEL{tag}", loaded=True)
                        or P.late(*across, plane_ctx, arms_of(steps[0][1]), f"LEVEL{tag}", loaded=True)))
        if shifted:
            continue
        if (FAST or FLOW) and last_pour:
            back_q = {**standoff, "base_x": dock["base_x"]}
            levelled = (P.combo("UNDOCK", "back off from the destination", back_q, plane_ctx, arms_of(q_pre), "LEVEL")
                        or (FLOW and P.late("UNDOCK", "back off from the destination", back_q, plane_ctx, arms_of(q_pre), "LEVEL")))
            if not levelled:
                P.goto("LEVEL", "level again", {**steps[0][1], **dock}, plane_ctx, steps[0][2], False)
            continue
        for k, qd, tg in reversed(steps[:1] if DIRECT_POUR else steps[:-1]):     # the same way back
            P.goto(f"LEVEL{tag}" if k == 0 else f"LEVEL{tag}~{n_dump - k}", "level again" if k == 0 else "levelling",
                   qd, plane_ctx, tg if k == 0 or HOLD_POUR_STEPS else None, not last_pour, pitch_free=not last_pour)
        if not last_pour and not (STILL_TORSO and same_posture(P.q(), {**q_pre, **dock})):
            P.goto(f"HOLD{tag}", "both scoops level, one still loaded", {**q_pre, **dock}, plane_ctx, None, True, pitch_free=True)
    dock = docks[-1]

    # 6. back to the start
    standoff_back = {**standoff, "base_x": dock["base_x"]}
    if not ((FAST or FLOW) and levelled):
        P.drive("UNDOCK", "back off from the destination, scoops still", standoff_back, plane_ctx)
    face = base_q((START[0], START[1], 0.0))
    turn_first = False
    away = ("FACE_BIN", "turn in place, away from the destination, to the heading of the first CARRY",
            {**standoff_back, "base_yaw": 0.0})
    home = ("RETURN", "slide back to the start: the pose of the first CARRY", face)
    if FLOW and (P.across(away, home, free, carry_arms, "CARRY_EMPTY") or lower_on_the_slide(P, away, home, carry_arms)):
        turn_first = True       # --flow: the scoops come down while the chassis turns and slides, or while it slides
    elif not (FAST and P.combo("RETURN", "slide back to the start", start, free, carry_arms, "CARRY_EMPTY")):
        q_low = {**P.q(), **carry_arms, **standoff_back}
        mids = P.halved(P.q(), q_low, free, HALVINGS) if STILL_TORSO else None
        P.path("CARRY_EMPTY", "lower the empty scoops to the carry posture",
               P.to_carry(P.q(), standoff_back, free) if mids is None else mids + [q_low], standoff_back, free, False)
        here = P.q()
        # the straight slide to the start passes the destination's corner with the scoops pointing at it: when that
        # is too near, turn to face the bin at the standoff first and slide with the scoops pointing away
        turn_first = (not P.leg(here, {**here, **start}, "drive", free, "")["ok"]
                      and P.leg(here, {**here, **standoff_back, "base_yaw": 0.0}, "drive", free, "")["ok"])
        if turn_first:
            P.drive("FACE_BIN", "turn in place, away from the destination, to the heading of the first CARRY",
                    {**standoff_back, "base_yaw": 0.0})
            P.drive("RETURN", "slide back to the start: the pose of the first CARRY", face)
        else:
            P.drive("RETURN", "slide back to the start", start)
    # the cycle repeats from the first CARRY, which faces the bin: the turn back to it belongs to the cycle
    if not turn_first:
        P.drive("FACE_BIN", "turn in place to face the bin again: the pose of the first CARRY", face)

    # ---- prune the dump chain, then every segment ------------------------------------------------------------------
    wps = _prune_named(P, ("ABOVE", "CARRY_LOADED", "OVER_HOPPER", "CARRY_EMPTY")
                       + tuple(f"{k}{tag}" for k in ("DUMP", "LEVEL") for tag, _, _ in pours))
    segments, all_ok = [], P.ok
    stations = {"bin": station, **{f"hopper{tag}": d for (tag, _, _), d in zip(pours, docks)}}

    def at_station(q: dict) -> str | None:
        for k, sq in stations.items():
            if all(abs(q[n] - sq[n]) < 1e-4 for n in ("base_x", "base_y")) and abs(np.angle(np.exp(1j * (q["base_yaw"] - sq["base_yaw"])))) < 1e-4:
                return k
        return None

    for a, b in zip(wps[:-1], wps[1:]):
        if b["kind"] == "drive":
            pc = dict(b["leg_check"])
        else:
            mc = P.move_ctx(a, b)
            pc = P.leg(a["joints"], b["joints"], "arm", mc, f"{a['name']} -> {b['name']}")
            if at_station(a["joints"]):
                pbs = [pose_budget(r, a["joints"], b["joints"], mc) for r in (rig, other) if r is not None]   # both jib corners
                pc["pose_budget"] = min(pbs, key=lambda p: p["min_env_clearance_m"] - p["env_required_m"])    # reported, not gating
        all_ok &= pc["ok"]
        segments.append(dict(frm=a["name"], to=b["name"], kind=b["kind"], **pc))
        if not pc["ok"]:
            print(f"  FAIL {a['name']} -> {b['name']} ({b['kind']}): {pc.get('failed')}", flush=True)
    for w in wps:
        if not w["ok"]:
            all_ok = False
            print(f"  FAIL waypoint {w['name']}: {w.get('refused')}", flush=True)
    # how far the joints may leave the in-step line of each move (or the posture held during a chassis leg) before
    # a clearance is used up, with the chassis anywhere in the accepted pose error of its stop: what the robot
    # runner spaces and watches its waypoints by (sync_margin.py)
    moves = []
    for a, b in zip(wps[:-1], wps[1:]):
        mc = P.move_ctx(a, b)
        ctx_for = lambda r, mc=mc: replace(mc, plane=r.bail_plane() if mc.plane is not None else None)   # noqa: E731
        moves.append((a["joints"], b["joints"], ctx_for, b["kind"], b["kind"] == "drive" and bool(b.get("combo_group")),
                      bool(a["loaded"] or b["loaded"] or a["dig"] or b["dig"])))
    t_bounds = time.time()
    entries, stops = sync_margin.plan_bounds([r for r in (rig, other) if r is not None], moves)
    print(f"      in-step bounds of {len(moves)} moves: {time.time() - t_bounds:.0f} s, "
          f"{sum(e.get('true_distance_tests', 0) for e in entries)} true distances measured", flush=True)
    for sg, entry in zip(segments, entries):
        sg["sync"] = entry
    tight = [dict(move=f"{sg['frm']} -> {sg['to']}", blocked=sg["sync"].get("blocked"), allows_rad=sg["sync"].get("allows_rad"),
                  steady_error_share=sg["sync"].get("steady_error_share"), limited_by=sg["sync"].get("limited_by"),
                  pose_error=sg["sync"]["pose_error"]) for sg in segments if sync_margin.too_tight(sg["sync"])]
    for t in tight:
        print(f"  TIGHT {t['move']}: {t['blocked'] or t['allows_rad']} ({t['limited_by']}), pose error {t['pose_error']}", flush=True)
    if FLOW:
        # the flowing cycle is for a runner that follows it within these bounds and aborts at ABORT_SHARE of one:
        # a move that a healthy robot's steady error takes past that cannot be driven at all
        for t in tight:
            if t["blocked"] or max(t["steady_error_share"].values()) > sync_margin.ABORT_SHARE:
                all_ok = False
                print(f"  FAIL {t['move']}: a steady error uses {t['blocked'] or t['steady_error_share']} of the in-step bound "
                      f"(at most {sync_margin.ABORT_SHARE:g})", flush=True)
    off_branch = [w["name"] for w in wps if not ik.on_robot_branch(w["joints"])]
    if off_branch:
        all_ok = False
        print(f"  FAIL shoulder branch differs from the robot's (j2 >= 0) at {off_branch}", flush=True)
    over_wrist = [w["name"] for w in wps if ik.wrist_excess(rig.model, w["joints"]) > 1e-4]      # joints are written to 1e-5
    if over_wrist:
        all_ok = False
        print(f"  FAIL wrist roll beyond what the camera mount allows at {over_wrist}", flush=True)
    dump_w = {s: next(w for w in wps if w["name"] == dump_names[s]) for s in "rl"}
    dump_pitch = max(dump_w[s]["floor_pitch_deg"][s] for s in active)
    far_y = wc["hop_c"][1] + (wc["hop_r"] - 0.05 if box else 0.0)       # hopper: the near half only (the bail)
    lips_ok = all(near_rim_y + 0.05 < dump_w[s][f"tcp_{s}_world_m"][1] < far_y
                  and abs(dump_w[s][f"tcp_{s}_world_m"][0] - cx) + half <= wc["dest_half_x"] for s in "rl")
    if dump_pitch > DUMP_MIN_PITCH or not lips_ok:
        all_ok = False
        print(f"  FAIL dump: pitch {dump_pitch:.1f} deg (needs {DUMP_MIN_PITCH} or steeper), lips over the opening: {lips_ok}")
    # a scoop that waits loaded while the other pours stays at its carry pitch
    wait_dev = 0.0
    if not together:
        hold = f"HOLD{pours[0][0]}"       # --still-torso: no such waypoint when level is already that posture
        ends = [n for n in (hold, f"LEVEL{pours[0][0]}", f"SHIFT{pours[1][0]}") if any(w["name"] == n for w in wps)]
        i0, i1 = (next(k for k, w in enumerate(wps) if w["name"] == n) for n in ("DOCK", ends[0]))
        waiting = pours[1][1][0]
        wait_dev = max(abs(v - carry[waiting]) for sg in segments[i0:i1] for v in sg["pitch_range_deg"][waiting])
        if wait_dev > rig.rules.carry_band_deg:
            all_ok = False
            print(f"  FAIL the waiting {NAMES[waiting]} scoop leaves its carry pitch by {wait_dev:.1f} deg", flush=True)
    loaded_carry = [s for s in segments if s["kind"] == "drive" and next(w for w in wps if w["name"] == s["to"])["loaded"]]
    carry_dev = max((max(abs(v - carry[s]) for v in sg["pitch_range_deg"][s]) for sg in loaded_carry for s in active), default=0.0)

    # ---- write -----------------------------------------------------------------------------------------------------
    setup_peak = 0.0                                             # highest scoop point on the way out of the reset pose
    i_carry = next(k for k, w in enumerate(wps) if w["name"] == "CARRY")
    for a, b in zip(wps[:i_carry], wps[1:i_carry + 1]):
        for f in np.linspace(0.0, 1.0, 11):
            rig.set({n: a["joints"][n] + f * (b["joints"][n] - a["joints"][n]) for n in b["joints"]})
            setup_peak = max(setup_peak, *(tool_top(rig, s) for s in "rl"))
    rows = ss.bowl_path_rows(rig, [dict(name=w["name"], q=w["joints"], loaded=w["loaded"]) for w in wps])
    flowing = None
    if FLOW:
        flowing, flow_ok = _flow(P, wps, segments)
        all_ok &= flow_ok
    for w in wps:
        w.pop("_ctx"), w.pop("_pitch_free"), w.pop("_empty")
        # the quick, short moves in the product: the torso servo lags at full speed; the loaded lift out of the
        # product: keeps the lip's acceleration down
        if speed_scale(w) != 1.0:
            w["speed_scale"] = speed_scale(w)
    if FAST:
        print(f"      blended runs of arm waypoints: {blend(wps)}", flush=True)
    R = rig.rules
    flange = flange_block(rig, wps)
    doc = dict(
        task="scoop cycle: dig, lift out, drive, dump, return", robot=f"AgiBot G2, {g2_model.ARM} arms, Rev F2 scoops ({tool})",
        expected_arm=g2_model.ARM, expected_end_effector=tool, camera=g2_model.CAMERA or "none",
        **flange,
        tools={s: dict(option=rig.tools[s]["option"], carry_pitch_deg=carry[s], mass_kg=rig.tools[s]["mass_kg"]) for s in "rl"},
        robot_reset_pose=ik.RESET_POSE,
        model_source=dict(repo="github.com/AgibotTech/genie_sim_robot_model", commit=g2_model.OFFICIAL_COMMIT,
                          xacro=f"robots/genie/g2/g2_{g2_model.ARM}_no_gripper.urdf.xacro", collision_type="fine"),
        units=dict(joints="rad", base_x_y="m (world, room origin)", base_yaw="rad",
                   floor_pitch_deg="flat floor of the bowl, lip up positive"),
        workcell=dict(bin_height_in=rig.bin_height_in, bail=bool(rig.bail_geoms), jib=rig.jib_corner is not None,
                      jib_corner=rig.jib_corner, also_checked_with_jib_corner=other.jib_corner if other else None,
                      model={**{n: dict(getattr(g2_model, n)) for n in ("SOURCE_BIN", "BIN_CUTOUT", "DEST_BOX")},
                             **g2_model.cell_options()}),
        layout=dict(measured=os.environ.get("LAYOUT_MEASURED", "0") == "1",
                    stations_in_deg=dict(start=pose_in(wps[0]["joints"]) if FLOW else START, bin=pose_in(station), bin_backoff=pose_in(back), hopper_standoff=pose_in(standoff),
                                         **{f"hopper_dock{tag}": pose_in(d) for (tag, _, _), d in zip(pours, docks)}),
                    assumed=dict(bin_height_in=rig.bin_height_in, product_surface_below_rim_m=round(
                        wc["bin_rim_z"] - wc["bin_floor_z"] - params.surface_h, 3)),
                    hopper_overhead_in=rig.overhead),
        clearance_required_m=dict(env=R.env, self=R.self_, scoops=R.scoops, scoop_to_bin_floor_digging=R.floor,
                                  camera_above_product=R.food, arm_above_product=R.wrist,
                                  **({"adapter_above_product": R.adapter} if R.adapter is not None else {})),
        setup=(dict(note="the cycle starts and ends in CARRY at the start place, facing the bin; the way there from the "
                         "robot's reset pose is a plan of its own (plan_scoop.py --prep), run once before the cycle",
                    reset_place_in_deg=START) if FLOW else
               dict(note="RESET to the first CARRY is a one-time setup leg; the cycle repeats from CARRY",
                    highest_scoop_point_m=round(setup_peak, 3), preferred_below_m=UNFOLD_MAX_Z)),
        dig=dict(params=params.written(), floor_clearance_m=R.floor, standoff_m=res.summary["standoff"],
                 summary=res.summary, tried=res.tried, **({"pruned_by_piece": dig_pruned} if dig_pruned else {})),
        dump=dict(destination=wc["dest_kind"], pour="together" if together else "one after the other",
                  opening_across_m=round(clear_x, 4), two_scoops_side_by_side_need_m=round(span, 4),
                  floor_pitch_deg={s: dump_w[s]["floor_pitch_deg"][s] for s in "rl"}, required_deg=DUMP_MIN_PITCH,
                  end=dump_ends, lips_over_the_opening=bool(lips_ok),
                  waiting_scoop_pitch_deviation_deg=round(wait_dev, 2)),
        carry=dict(pitch_deg=carry, largest_deviation_on_loaded_chassis_legs_deg=round(carry_dev, 2),
                   allowed_deg=R.carry_band_deg),
        chassis_pose_budget=dict(m=POSE_BUDGET_M, deg=POSE_BUDGET_DEG,
                                 note="station arm moves are measured again with the chassis this far off (reported, "
                                      "not gating, as in plan_bimanual.py); the runner must verify the stop pose"),
        **({"timing": dict(smooth=True, note="runs of waypoints with one combo_group are driven as one move with "
                                            "rounded corners and bounded joint acceleration (replay.py)")} if FAST else {}),
        **({"timing": dict(smooth=True, flow=flowing,
                           note="the waypoints are driven as ONE motion (flow.py): corners rounded inside the in-step "
                                "bounds, the chassis legs tied to the joint path, at rest only at timing.flow.stops. "
                                "The segments are the straight pieces between the waypoints, each checked as before; "
                                "segments[].driven is the check of the rounded, timed path itself")} if FLOW else {}),
        sync=dict(sync_margin.describe(),
                  start_pose_error=dict(zip(("m", "deg"), stops[(round(wps[0]["joints"]["base_x"], 4), round(wps[0]["joints"]["base_y"], 4),
                                                                round(float(np.arctan2(np.sin(wps[0]["joints"]["base_yaw"]), np.cos(wps[0]["joints"]["base_yaw"]))), 4))])),
                  stops_with_a_smaller_pose_error=sorted({(sg["to"], sg["sync"]["stop_pose_error"]["m"], sg["sync"]["stop_pose_error"]["deg"])
                                                          for sg in segments if sg["kind"] == "drive"
                                                          and sg["sync"]["stop_pose_error"]["m"] < sync_margin.POSE_ERRORS[0][0]}),
                  moves_too_tight_for_the_steady_error=tight,
                  **({"least_pose_error": dict(zip(("m", "deg"), LEAST_POSE_ERROR))} if LEAST_POSE_ERROR else {})),
        all_ok=bool(all_ok), waypoints=wps, segments=segments)
    OUT.mkdir(exist_ok=True)
    doc = json.loads(json.dumps(doc))                 # as it will be read back: the hash is over that
    if not body_gate(doc):
        all_ok = doc["all_ok"] = False
    doc["sync"]["plan_sha256"] = plan_hash(doc)
    out.write_text(json.dumps(doc, indent=2))
    path_file = out.with_name(out.stem + "_bowl_path.csv")
    with path_file.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"      in-step bounds: {len(tight)} move(s) too tight for the steady error; smaller pose error at "
          f"{doc['sync']['stops_with_a_smaller_pose_error']}; start {doc['sync']['start_pose_error']}", flush=True)
    print("ALL_OK", all_ok, "->", out.name, f"({len(wps)} waypoints; bowl path {path_file.name})")
    return 0 if all_ok else 1


def _prep(P: Planner, tool: str, out: Path) -> int:
    """--prep: the way from the robot's reset pose to the CARRY a --flow cycle starts in, as a plan of its own. The
    same moves, checks and in-step bounds as the first moves of a plan made without --flow; every move ends in a
    stop, so the robot runner takes it as it is."""
    rig, other, free = P.rig, P.other, Ctx()
    start, facing = base_q(START), base_q((START[0], START[1], 0.0))
    rig.solve_spare = SOLVE_SPARE
    q_carry = rig.solve_arms(start, rel_targets(rig, start, CARRY_AHEAD, CARRY_Z), ss.seed_q("carry"), free)
    q_reset = {**rig.head, **start, **{n: 0.0 for n in ik.BODY}, **ik.RESET_POSE}
    P.add("RESET", "robot reset pose (both arms j2 = -1.571), as read on the robot", "arm", q_reset, free)
    P.drive("TURN_TO_BIN", "turn in place to face the source bin, arms still in the reset pose", facing)
    P.unfold("CARRY", "both scoops in front of the chest at the carry pitch, empty: the cycle starts here", q_carry,
             rel_targets(rig, facing, CARRY_AHEAD, CARRY_Z))
    wps, segments, all_ok, moves = P.wps, [], P.ok, []
    if not same_posture(wps[-1]["joints"], {k: round(float(v), 5) for k, v in carry_end(q_reset, q_carry, facing).items()}):
        all_ok = False
        print("  FAIL the preparation does not end in the posture the cycle starts in", flush=True)
    for a, b in zip(wps[:-1], wps[1:]):
        mc = P.move_ctx(a, b)
        pc = dict(b["leg_check"]) if b["kind"] == "drive" else P.leg(a["joints"], b["joints"], "arm", mc, f"{a['name']} -> {b['name']}")
        all_ok &= pc["ok"]
        segments.append(dict(frm=a["name"], to=b["name"], kind=b["kind"], **pc))
        if not pc["ok"]:
            print(f"  FAIL {a['name']} -> {b['name']} ({b['kind']}): {pc.get('failed')}", flush=True)
        moves.append((a["joints"], b["joints"], lambda r, mc=mc: replace(mc, plane=r.bail_plane() if mc.plane is not None else None),
                      b["kind"], False, False))
    for w in wps:
        if not w["ok"] or not ik.on_robot_branch(w["joints"]) or ik.wrist_excess(rig.model, w["joints"]) > 1e-4:
            all_ok = False
            print(f"  FAIL waypoint {w['name']}: {w.get('refused', 'shoulder branch or wrist roll')}", flush=True)
    entries, stops = sync_margin.plan_bounds([r for r in (rig, other) if r is not None], moves)
    for sg, entry in zip(segments, entries):
        sg["sync"] = entry
    tight = [dict(move=f"{sg['frm']} -> {sg['to']}", blocked=sg["sync"].get("blocked"), allows_rad=sg["sync"].get("allows_rad"),
                  steady_error_share=sg["sync"].get("steady_error_share"), limited_by=sg["sync"].get("limited_by"),
                  pose_error=sg["sync"]["pose_error"]) for sg in segments if sync_margin.too_tight(sg["sync"])]
    for t in tight:
        print(f"  TIGHT {t['move']}: {t['blocked'] or t['allows_rad']} ({t['limited_by']}), pose error {t['pose_error']}", flush=True)
    peak = 0.0                                                   # highest scoop point on the way
    for a, b in zip(wps[:-1], wps[1:]):
        for f in np.linspace(0.0, 1.0, 11):
            rig.set({n: a["joints"][n] + f * (b["joints"][n] - a["joints"][n]) for n in b["joints"]})
            peak = max(peak, *(tool_top(rig, s) for s in "rl"))
    for w in wps:
        w.pop("_ctx"), w.pop("_pitch_free"), w.pop("_empty")
    R, key = rig.rules, lambda q: (round(q["base_x"], 4), round(q["base_y"], 4), round(float(np.arctan2(np.sin(q["base_yaw"]), np.cos(q["base_yaw"]))), 4))   # noqa: E731
    doc = dict(
        task="scoop preparation: from the robot's reset pose to the carry posture the cycle starts in",
        robot=f"AgiBot G2, {g2_model.ARM} arms, Rev F2 scoops ({tool})",
        expected_arm=g2_model.ARM, expected_end_effector=tool, camera=g2_model.CAMERA or "none", **flange_block(rig, wps),
        tools={s: dict(option=rig.tools[s]["option"], carry_pitch_deg=P.carry[s], mass_kg=rig.tools[s]["mass_kg"]) for s in "rl"},
        robot_reset_pose=ik.RESET_POSE,
        model_source=dict(repo="github.com/AgibotTech/genie_sim_robot_model", commit=g2_model.OFFICIAL_COMMIT,
                          xacro=f"robots/genie/g2/g2_{g2_model.ARM}_no_gripper.urdf.xacro", collision_type="fine"),
        units=dict(joints="rad", base_x_y="m (world, room origin)", base_yaw="rad",
                   floor_pitch_deg="flat floor of the bowl, lip up positive"),
        workcell=dict(bin_height_in=rig.bin_height_in, bail=bool(rig.bail_geoms), jib=rig.jib_corner is not None,
                      jib_corner=rig.jib_corner, also_checked_with_jib_corner=other.jib_corner if other else None,
                      model={**{n: dict(getattr(g2_model, n)) for n in ("SOURCE_BIN", "BIN_CUTOUT", "DEST_BOX")},
                             **g2_model.cell_options()}),
        layout=dict(measured=os.environ.get("LAYOUT_MEASURED", "0") == "1",
                    stations_in_deg=dict(start=START, carry=pose_in(wps[-1]["joints"])),
                    assumed=dict(bin_height_in=rig.bin_height_in), hopper_overhead_in=rig.overhead),
        clearance_required_m=dict(env=R.env, self=R.self_, scoops=R.scoops),
        setup=dict(note="run once, before the cycle plan (plan_scoop.py --flow), which starts in this plan's last posture and place",
                   highest_scoop_point_m=round(peak, 3), preferred_below_m=UNFOLD_MAX_Z),
        sync=dict(sync_margin.describe(), start_pose_error=dict(zip(("m", "deg"), stops[key(wps[0]["joints"])])),
                  stops_with_a_smaller_pose_error=sorted({(sg["to"], sg["sync"]["stop_pose_error"]["m"], sg["sync"]["stop_pose_error"]["deg"])
                                                          for sg in segments if sg["kind"] == "drive"
                                                          and sg["sync"]["stop_pose_error"]["m"] < sync_margin.POSE_ERRORS[0][0]}),
                  moves_too_tight_for_the_steady_error=tight,
                  **({"least_pose_error": dict(zip(("m", "deg"), LEAST_POSE_ERROR))} if LEAST_POSE_ERROR else {})),
        all_ok=bool(all_ok), waypoints=wps, segments=segments)
    OUT.mkdir(exist_ok=True)
    doc = json.loads(json.dumps(doc))
    if not body_gate(doc):
        all_ok = doc["all_ok"] = False
    doc["sync"]["plan_sha256"] = plan_hash(doc)
    out.write_text(json.dumps(doc, indent=2))
    print(f"      highest scoop point {peak:.3f} m; start {doc['sync']['start_pose_error']}; {len(tight)} move(s) too tight "
          "for the steady error", flush=True)
    print("ALL_OK", all_ok, "->", out.name, f"({len(wps)} waypoints, preparation)")
    return 0 if all_ok else 1


def flow_rests(wps: list[dict], legs: list[tuple], gentle: list[str], rule: str, inside: bool = False) -> list[int]:
    """--flow-rests: the inner waypoints the flowing motion comes to rest at. legs: flow.chassis_legs(wps); gentle:
    per move, the scoops that carry product through it. The rule picks among the ends of the chassis legs (REST_RULES);
    `inside` adds the waypoints inside a leg the same rule would pick if a leg ended there (never a station: the
    chassis goes on). The two ends of the plan are at rest anyway and are not listed."""
    if rule not in REST_RULES:
        raise ValueError(f"--flow-rests {rule}: one of {', '.join(REST_RULES)}")
    n = len(wps) - 1
    ends = {i1 for _, i1, _ in legs}
    within = {k for i0, i1, _ in legs for k in range(i0 + 1, i1)} if inside else set()
    out = []
    for k in sorted((ends | within) - {0, n}):
        alone = k in ends and wps[k + 1]["kind"] != "drive"
        if rule == "legs" or (rule == "stations" and alone) or (rule == "loaded" and bool(gentle[k - 1] or gentle[k])):
            out.append(k)
    return out


def _bowl_rows(rig: Rig, gentle: list[str], in_bin: list[bool]):
    """--flow: what the time law needs about the scoops. gentle: per move, the scoops (r, l) that carry product
    through it; in_bin: per move, whether the scoops are in the bin. Returns bowls(q) and more_rows(F)."""
    def bowls(q: np.ndarray) -> np.ndarray:
        """[n, 8]: lip x y z and floor pitch of the right scoop, then of the left, at the postures q ([n, D])."""
        out = np.zeros((len(q), 8))
        for i, row in enumerate(q):
            rig.set(dict(zip(flow.DOFS, map(float, row))))
            out[i] = [v for s in "rl" for v in (*rig.bowl(s)[0], rig.pitch_deg(s))]
        return out

    def more_rows(F: flow.Flow):
        """The rows and caps of the time law that are about the scoops (flow.time_law's `extra`)."""
        def at(s: np.ndarray):
            m = len(s)
            c, d, a, cap = np.zeros((m, 6)), np.zeros((m, 6)), np.full((m, 6), 1e9), np.full(m, np.inf)
            seg = F.segment(s)
            pick = np.array([bool(gentle[k]) or in_bin[k] for k in seg])
            if not pick.any():
                return c, d, a, cap
            q, dq, ddq = (x[pick] for x in F.at_s(s))
            h = 1e-3       # along the path as it goes on from each point (a corner or a leg may begin right there)
            lo, mid, hi = (bowls(q + t * dq + 0.5 * t * t * ddq) for t in (-h, 0.0, h))
            d1, d2 = (hi - lo) / (2 * h), (hi - 2 * mid + lo) / h ** 2
            idx = np.flatnonzero(pick)
            for j, side in enumerate("rl"):
                on = np.array([side in gentle[k] for k in seg[idx]])
                c[idx, 3 * j:3 * j + 3], d[idx, 3 * j:3 * j + 3] = d2[:, 4 * j:4 * j + 3], d1[:, 4 * j:4 * j + 3]
                a[idx[on], 3 * j:3 * j + 3] = LIP_ACCEL
                with np.errstate(divide="ignore"):
                    tilt = (TILT_RATE / np.abs(d1[:, 4 * j + 3])) ** 2
                    fast = (DIG_LIP_SPEED / np.linalg.norm(d1[:, 4 * j:4 * j + 3], axis=1)) ** 2
                cap[idx[on]] = np.minimum(cap[idx[on]], tilt[on])
                dug = np.array([in_bin[k] for k in seg[idx]])
                cap[idx[dug]] = np.minimum(cap[idx[dug]], fast[dug])
            return c, d, a, cap
        return at
    return bowls, more_rows


def _flow(P: Planner, wps: list[dict], segments: list[dict]) -> tuple[dict, bool]:
    """--flow: the plan's waypoints as one motion (flow.py), and the check of that motion.

    1. Corners. The corner at each inner waypoint is rounded as far as ROUND_SHARE of the in-step bounds of its two
       moves allows (and flow.CORNER of the shorter one): the rounded path then uses that share of what the joints
       may be off the checked lines, and the true distances measured on the bounds cover it.
    2. Time. The fastest law inside FLOW_LIMITS; a lip with a load is not accelerated above LIP_ACCEL nor its floor
       tilted above TILT_RATE, and no lip in the bin is faster than DIG_LIP_SPEED.
    3. The driven path. Every FLOW_STEP seconds the posture really driven is checked against every rule of the
       move it belongs to, in both workcell variants, and again with the arms where they are up to FLOW_LAG
       earlier and later while the chassis moves. A corner that fails is made smaller, then taken out (a stop).
    4. The bowls from HOVER to CLEAR stay within DIG_PATH_TOL of this plan's own waypoint path and of --dig-reference.
    Returns what the plan records (timing.flow) and whether everything held."""
    rig, n = P.rig, len(wps) - 1
    names = [w["name"] for w in wps]
    assert flow.DOFS[flow.NB:] == sync_margin.JOINTS
    W = np.array([[w["joints"][j] for j in flow.DOFS] for w in wps])       # as the plan file writes them
    legs = flow.chassis_legs(wps)
    geo = flow.Flow(W, np.zeros(n + 1), legs, names=names)
    stops = {i: float(w["hold_s"]) for i, w in enumerate(wps) if w.get("hold_s") and 0 < i < n}
    why = {i: "the rest at the end of the tip (--pour-hold)" for i in stops}
    rows = [None if sg["sync"].get("rows") is None else np.array(sg["sync"]["rows"]) for sg in segments]
    L = FLOW_LIMITS
    joints = flow.DOFS[flow.NB:]
    lim = dict(v=np.array([L["body_v"] if j in ik.BODY else L["joint_v"] for j in joints]), a=np.full(len(joints), L["joint_a"]),
               lin_v=L["lin_v"], lin_a=L["lin_a"], yaw_v=L["yaw_v"], yaw_a=L["yaw_a"],
               scale=np.array([speed_scale(w) for w in wps[1:]]))

    def has_load(w: dict, s: str) -> bool:
        tipped = w["name"].split("~")[0].startswith("DUMP") and w["floor_pitch_deg"][s] < P.carry[s] - 20.0
        return bool(w["loaded"]) and s in P.active and s not in w["_empty"] and not tipped

    gentle = ["".join(s for s in "rl" if has_load(a, s) and has_load(b, s)) for a, b in zip(wps[:-1], wps[1:])]
    in_bin = [bool(a["dig"] or b["dig"]) for a, b in zip(wps[:-1], wps[1:])]
    # --flow-rests: a runner that lets the arms pass the end of a chassis leg only when the leg is done brakes them
    # there with all the joint limits allow, which a loaded lip does not bear. The motion comes to rest there itself
    # (inside every limit of the time law), and the path has no rounded corner through a rest.
    rested = flow_rests(wps, legs, gentle, FLOW_RESTS, FLOW_RESTS_INSIDE)
    for k in rested:
        if k not in stops:
            stops[k], why[k] = 0.0, f"a chassis leg end the motion rests at (--flow-rests {FLOW_RESTS}: {REST_RULES[FLOW_RESTS]})"

    bowls, more_rows = _bowl_rows(rig, gentle, in_bin)

    shrink: dict = {}                    # waypoint -> share of its corner that is left after a failed check
    use = np.zeros(n + 1)                # share of the in-step bound a corner uses per unit of blend

    def build() -> flow.Flow:
        blend = np.zeros(n + 1)
        for k in range(1, n):
            if k in stops:
                continue
            room = flow.CORNER * min(geo.len[k - 1], geo.len[k])
            per = np.abs(geo.v[k] - geo.v[k - 1]) / 4.0          # off the two lines per unit of blend, per joint
            if per.max() < 1e-9:
                blend[k] = round(room, 6)                        # a straight pass: nothing to round
                continue
            if rows[k - 1] is None or rows[k] is None:
                stops[k], why[k] = 0.0, "a move at this waypoint has no in-step bound, so no room to round its corner"
                continue
            use[k] = max(sync_margin.measure(rows[k - 1], per), sync_margin.measure(rows[k], per))
            blend[k] = round(min(room, ROUND_SHARE / use[k]) * shrink.get(k, 1.0), 6)
            if blend[k] < 1e-4:
                blend[k] = 0.0
                stops[k] = 0.0
                why.setdefault(k, "its corner cannot be rounded inside the in-step bound")
        F0 = flow.Flow(W, blend, legs, names=names)
        return flow.Flow(W, blend, legs, flow.time_law(F0, stops, lim, more_rows(F0)), names)

    def driven(F: flow.Flow) -> list[dict]:
        """The check of the driven path, one entry per move."""
        t = np.arange(0.0, F.duration + FLOW_STEP, FLOW_STEP)
        s = F.s_at(t)
        Q = F.at_s(s)[0]
        cell = F.segment(np.maximum(s - 1e-9, 0.0))
        groups: dict = {k: [] for k in range(n)}
        for i in range(len(t)):
            groups[int(cell[i])].append(("driven", dict(zip(flow.DOFS, map(float, Q[i])))))
        for lag in (-FLOW_LAG, -0.5 * FLOW_LAG, 0.5 * FLOW_LAG, FLOW_LAG):
            sa = F.s_at(np.clip(t + lag, 0.0, F.duration))
            Qa = F.at_s(sa)[0]
            ka = F.segment(np.maximum(sa - 1e-9, 0.0))
            for i in np.flatnonzero(np.max(np.abs(Qa[:, :flow.NB] - Q[:, :flow.NB]), axis=1) > 1e-6):
                q = np.concatenate([Q[i, :flow.NB], Qa[i, flow.NB:]])     # the chassis as at t, the arms as at t + lag
                groups[int(ka[i])].append((f"arms {lag:+.2f} s", dict(zip(flow.DOFS, map(float, q)))))
        out = []
        for k, (a, b) in enumerate(zip(wps[:-1], wps[1:])):
            pc = P.leg(a["joints"], b["joints"], "arm", P.move_ctx(a, b), f"{a['name']} -> {b['name']} as driven", groups[k])
            out.append(dict(pc, postures=len(groups[k])))
        return out

    t0 = time.time()
    for attempt in range(8):
        F = build()
        checks = driven(F)
        bad = [k for k, pc in enumerate(checks) if not pc["ok"]]
        if not bad:
            break
        for k in bad:
            print(f"      driven path fails in {segments[k]['frm']} -> {segments[k]['to']}: {checks[k].get('failed')}", flush=True)
            for c in (k, k + 1):                 # its two corners: half as large, then none (a stop)
                if 0 < c < n and c not in stops and geo.turn(c) > 1e-9:
                    shrink[c] = 0.5 * shrink.get(c, 1.0)
                    if shrink[c] < 0.2:
                        stops[c], why[c] = 0.0, f"the rounded corner here breaks a rule: {checks[k].get('failed')}"
    ok = not bad

    # the bowls in the bin: against this plan's own waypoint path, and against the reference plan's
    dig_path = {}
    if "HOVER" in names and "CLEAR" in names:
        iH, iC = names.index("HOVER"), names.index("CLEAR")
        again = False
        for attempt in range(16):
            new = bowls(F.at_s(np.arange(F.S[iH], F.S[iC], 0.001))[0])
            paths = {"this plan's waypoints": np.vstack([ss.bowl_poses(rig, wps[k]["joints"], wps[k + 1]["joints"]) for k in range(iH, iC)])}
            if DIG_REFERENCE is not None:
                ref = json.loads(DIG_REFERENCE.read_text())
                rw = ref["waypoints"]
                rn = [w["name"] for w in rw]
                paths[f"{DIG_REFERENCE.name} ({ref['sync']['plan_sha256'][:12]})"] = np.vstack(
                    [ss.bowl_poses(rig, rw[k]["joints"], rw[k + 1]["joints"]) for k in range(rn.index("HOVER"), rn.index("CLEAR"))])
            dig_path = {k: {m: (round(v, 5) if m != "within" else v) for m, v in ss.path_deviation(new, old, DIG_PATH_TOL).items()}
                        for k, old in paths.items()}
            if all(v["within"] for v in dig_path.values()):
                break
            for c in range(iH, iC + 1):          # smaller corners in the bin, as little smaller as will do
                shrink[c] = 0.85 * shrink.get(c, 1.0)
            F, again = build(), True
        if again:                                # the path changed: the whole check again
            checks = driven(F)
            ok = all(pc["ok"] for pc in checks)
        ok &= all(v["within"] for v in dig_path.values())
        for k, v in dig_path.items():
            print(f"      bowls from HOVER to CLEAR against {k}: lip {v['lip_m'] * 1e3:.2f} mm, pitch {v['pitch_deg']:.2f} deg "
                  f"(allowed {DIG_PATH_TOL[0] * 1e3:g} mm, {DIG_PATH_TOL[1]:g} deg)", flush=True)
    for sg, pc in zip(segments, checks):
        sg["driven"] = pc

    # what the motion does: peaks against the limits, the loaded scoops, the halts
    t = np.arange(0.0, F.duration + 0.002, 0.002)
    s = F.s_at(t)
    Q = F.at_s(s)[0]
    peaks = flow.peaks(F)
    over = flow.above(peaks, L)
    if over:
        ok = False
        print(f"  FAIL the flowing motion is above its limits: {over} (limits {L})", flush=True)
    B = bowls(Q)
    cell = F.segment(np.maximum(s - 1e-9, 0.0))
    acc = np.gradient(np.gradient(B, 0.002, axis=0), 0.002, axis=0)
    rate = np.gradient(B, 0.002, axis=0)
    loaded = dict(lip_accel_m_s2=0.0, lip_accel_at="", tilt_rate_deg_s=0.0, tilt_rate_at="", lip_speed_m_s=0.0)
    for j, side in enumerate("rl"):
        on = np.array([side in gentle[k] for k in cell])
        if not on.any():
            continue
        a_lip, tilt = np.linalg.norm(acc[:, 4 * j:4 * j + 3], axis=1) * on, np.abs(rate[:, 4 * j + 3]) * on
        v_lip = np.linalg.norm(rate[:, 4 * j:4 * j + 3], axis=1) * on
        i, i2 = int(np.argmax(a_lip)), int(np.argmax(tilt))
        if a_lip[i] > loaded["lip_accel_m_s2"]:
            loaded.update(lip_accel_m_s2=round(float(a_lip[i]), 3), lip_accel_at=f"{NAMES[side]} scoop, {names[cell[i]]} -> {names[cell[i] + 1]}, {t[i]:.1f} s")
        if tilt[i2] > loaded["tilt_rate_deg_s"]:
            loaded.update(tilt_rate_deg_s=round(float(tilt[i2]), 2), tilt_rate_at=f"{NAMES[side]} scoop, {names[cell[i2]]} -> {names[cell[i2] + 1]}, {t[i2]:.1f} s")
        loaded["lip_speed_m_s"] = max(loaded["lip_speed_m_s"], round(float(v_lip.max()), 3))
    dug = np.array([in_bin[k] for k in cell])
    in_bin_speed = float(max(np.linalg.norm(rate[:, 4 * j:4 * j + 3], axis=1)[dug].max() for j in range(2))) if dug.any() else 0.0
    halts = [dict(h, heading_to=F.heading_to(0.5 * (h["t_start_s"] + h["t_end_s"]))) for h in flow.halts(t, Q)]
    corners = [dict(at=names[k], blend=float(F.blend[k]), off_the_lines_rad=round(float(F.corner_deviation(k).max()), 5),
                    share_of_the_bound=round(float(use[k] * F.blend[k]), 3)) for k in range(1, n) if F.turn(k) > 1e-9 and F.blend[k] > 0]
    stop_list = [dict(at=names[k], rest_s=stops[k], why=why[k]) for k in sorted(stops)]
    arm_rests = [dict(during=names[k + 1], s=round(F.t_at(F.S[k + 1]) - F.t_at(F.S[k]), 2)) for k in range(n) if not F.arm_moves[k]]
    print(f"      flowing motion: {F.duration:.1f} s, {len(corners)} rounded corners (largest {max((c['off_the_lines_rad'] for c in corners), default=0) * 1e3:.1f} mrad "
          f"off the lines, at most {max((c['share_of_the_bound'] for c in corners), default=0):.2f} of a bound), {len(stop_list)} stops "
          f"{[(x['at'], x['rest_s']) for x in stop_list]}; driven path {'ok' if ok else 'NOT ok'} ({sum(pc['postures'] for pc in checks)} postures, "
          f"{time.time() - t0:.0f} s)", flush=True)
    print(f"      loaded scoops: lip acceleration at most {loaded['lip_accel_m_s2']} m/s^2 ({loaded['lip_accel_at']}), tilt rate "
          f"{loaded['tilt_rate_deg_s']} deg/s ({loaded['tilt_rate_at']}); lips in the bin at most {in_bin_speed:.3f} m/s; halts {halts}", flush=True)
    return dict(F.written(), duration_s=round(F.duration, 2), limits=dict(L), reached={k: round(v, 4) for k, v in peaks.items()},
                round_share=ROUND_SHARE, checked=dict(every_s=FLOW_STEP, arms_ahead_and_behind_the_chassis_s=FLOW_LAG,
                                                      postures=int(sum(pc["postures"] for pc in checks))),
                corners=corners, stops=stop_list,
                **({"rests": dict(rule=FLOW_RESTS, at=REST_RULES[FLOW_RESTS], inside_chassis_legs=FLOW_RESTS_INSIDE,
                                  waypoints=[names[k] for k in rested])} if FLOW_RESTS != "none" else {}),
                arms_at_rest_while_the_chassis_moves=arm_rests, halts=halts,
                halt_is=dict(slower_than_share_of_peak=flow.HALT_SHARE, longer_than_s=flow.HALT_S),
                loaded=dict(loaded, limit_lip_accel_per_axis_m_s2=LIP_ACCEL, limit_tilt_rate_deg_s=TILT_RATE,
                            moves=gentle, note="per move: the scoops (r, l) that carry product through it"),
                lips_in_the_bin=dict(fastest_m_s=round(in_bin_speed, 3), limit_m_s=DIG_LIP_SPEED),
                dig_path=dict(allowed=dict(lip_m=DIG_PATH_TOL[0], pitch_deg=DIG_PATH_TOL[1]), against=dig_path)), bool(ok)


def _prune_dig(P: Planner, first: int) -> dict:
    """The dig chain as the skill made it (P.wps[first:], just added), pruned one piece at a time: an inner
    waypoint (`STAGE~k`) goes only when the joined move passes the check every move of the plan gets in the end
    (P.leg with the rules of that move: in step and with independent arrival, both workcell variants) and
    keeps the bowls on the path of the pieces it replaces within ss.PATH_TOL, so what was found for the dig's
    path (fill, spill) still holds. Named points (HOVER, PLUNGE, PUSH, ...) stay. Returns what the plan records."""
    wps = P.wps[first:]
    def joined_ok(i: int, k: int) -> bool:
        return (all(w["_ctx"] == wps[k]["_ctx"] for w in wps[i + 1:k])          # one set of rules along the pieces
                and P.leg(wps[i]["joints"], wps[k]["joints"], "arm", P.move_ctx(wps[i], wps[k]), "")["ok"])

    kept, dev = ss.prune_pieces(P.rig, [w["joints"] for w in wps], [k == 0 or "~" not in w["name"] for k, w in enumerate(wps)],
                                joined_ok)
    P.wps[first:] = [wps[i] for i in kept]
    out = dict(waypoints_before=len(wps), waypoints=len(kept), largest_lip_deviation_m=round(dev["lip_m"], 4),
               largest_pitch_deviation_deg=round(dev["pitch_deg"], 2),
               allowed=dict(lip_m=ss.PATH_TOL[0], pitch_deg=ss.PATH_TOL[1]))
    print(f"      dig chain pruned piece by piece: {len(wps)} -> {len(kept)} waypoints "
          f"({[w['name'] for w in P.wps[first:]]}); the bowls stay within {dev['lip_m'] * 1e3:.1f} mm and "
          f"{dev['pitch_deg']:.2f} deg of the chain's path (allowed {ss.PATH_TOL[0] * 1e3:g} mm, {ss.PATH_TOL[1]:g} deg)", flush=True)
    return out


def _prune_named(P: Planner, prefixes: tuple[str, ...]) -> list[dict]:
    """Drop the inner waypoints of the planner's own chains (names `prefix~k`) that the direct move does not
    need. The dig's waypoints are not touched: scoop_skill.prune() or _prune_dig() has done that, with the lip
    held to its path."""
    wps = P.wps
    out, i = [], 0
    inner = lambda w: "~" in w["name"] and w["name"].split("~")[0] in prefixes and "via" not in w["name"]   # noqa: E731
    while i < len(wps):
        out.append(wps[i])
        if i + 1 < len(wps) and inner(wps[i + 1]):
            j = i + 1
            while inner(wps[j]):
                j += 1                                   # j: the chain's last waypoint (named `prefix`)
            k = j
            while k > i + 1 and not P.leg(wps[i]["joints"], wps[k]["joints"], "arm", P.move_ctx(wps[i], wps[k]), "")["ok"]:
                k -= 1
            i = k
            continue
        i += 1
    return out


def main() -> int:
    global FLOW, PREP, LIP_ACCEL, TILT_RATE, DIG_LIP_SPEED, DIG_REFERENCE, FLOW_RESTS, FLOW_RESTS_INSIDE
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bin", type=float, default=float(os.environ.get("BIN_HEIGHT_IN", "30")), help="bin height, in")
    ap.add_argument("--below-rim", type=float, default=DEFAULT_BELOW_RIM, help="product surface below the rim, m")
    ap.add_argument("--arms", default="both", choices=("both", "right", "left"))
    for k, v in DEFAULT_DIG.items():
        if k == "entry_y":
            ap.add_argument("--entry-y", type=float, default=None,
                            help="the dig's centre line across the bin, m from the bin's middle (robot's left "
                                 "positive); default: the middle of the cutout in the wall the robot faces, "
                                 "else the bin's middle")
            continue
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, default=v)
    ap.add_argument("--fast", action="store_true",
                    help="arms move during chassis legs where the combined check passes, and runs of arm waypoints "
                         "are driven as one smooth move (combo_group, see blend())")
    ap.add_argument("--flow", action="store_true",
                    help="the cycle as one flowing motion (flow.py): it starts and ends in CARRY at the start place, "
                         "facing the bin; the arms pass the waypoints on rounded corners without stopping and move "
                         "during chassis legs where the checks allow; the rounded, timed path is checked itself. "
                         "For replay.py; the robot runner refuses such a plan")
    ap.add_argument("--prep", action="store_true",
                    help="only the preparation: from the robot's reset pose to the CARRY a --flow cycle starts in, as "
                         "a plan of its own with stops at every waypoint (the runner takes it)")
    ap.add_argument("--flow-rests", default="none", choices=tuple(REST_RULES),
                    help="--flow: the motion comes to rest by itself, inside the limits of a loaded lip, at the end of "
                         "chassis legs (no rounded corner there; listed in timing.flow.stops). "
                         + "; ".join(f"{k}: {v}" for k, v in REST_RULES.items())
                         + ". For a runner that lets the arms pass a leg end only when the leg is done")
    ap.add_argument("--flow-rests-inside", action="store_true",
                    help="--flow-rests: also at the waypoints inside a chassis leg that the rule would pick (for a "
                         "runner that sends one chassis move per waypoint); the chassis then halts on its way")
    ap.add_argument("--lip-accel", type=float, default=LIP_ACCEL, help="--flow: m/s^2 along each axis a loaded lip is accelerated with at most")
    ap.add_argument("--tilt-rate", type=float, default=TILT_RATE, help="--flow: deg/s the flat floor of a loaded scoop is tilted with at most")
    ap.add_argument("--dig-lip-speed", type=float, default=DIG_LIP_SPEED, help="--flow: m/s of a lip while the scoops are in the bin, at most")
    ap.add_argument("--dig-reference", default=None,
                    help="--flow: a plan file; the bowls of this plan must stay within 5 mm and 1 deg of its bowl path "
                         "from HOVER to CLEAR (what was found for that path, fill and spill, then holds for this one)")
    ap.add_argument("--camera-above", type=float, default=None, help="camera and bracket above the product, m (rule, default 0.05)")
    ap.add_argument("--arm-above", type=float, default=None,
                    help="arm links above the product, m (rule, default 0.01; negative lets the flange dip in)")
    ap.add_argument("--adapter-above", type=float, default=None,
                    help="the scoop's flange adapter above the product, m (rule; default 0 with G2_CAMERA=flange, "
                         "not checked otherwise)")
    ap.add_argument("--direct-pour", action="store_true",
                    help="tip straight to the end of the dump and straight back to level (the planner splits a move "
                         "that fails) instead of through the eight steps of the dump chain: fewer stops")
    ap.add_argument("--still-torso", action="store_true",
                    help="pour with the torso still: only the pouring arm moves between level and the end of the "
                         "dump, every pour from one level posture, and the scoops are raised to it and lowered "
                         "from it by straight joint moves. Far fewer stops at the destination")
    ap.add_argument("--pour-hold", type=float, default=0.0,
                    help="s the robot rests at the end of each tip (hold_s of the DUMP waypoints, kept by replay.py "
                         "and the runner); 0: the pause every waypoint gets")
    ap.add_argument("--lift-speed", type=float, default=1.0, help="speed of the loaded lift out of the product against the others")
    ap.add_argument("--dig-speed", type=float, default=1.0,
                    help="speed of the dig moves against the others (speed_scale of those waypoints, read by replay.py)")
    ap.add_argument("--com-limit", type=float, nargs=2, default=None, metavar=("X", "Y"),
                    help="balance gate: the whole-body centre of mass (scoops, mounts and product included) stays "
                         "within +-X m forward and +-Y m sideways of the chassis centre at every waypoint and along "
                         "the driven path, empty and loaded (body_load.py). The plan fails otherwise")
    ap.add_argument("--torque-share", type=float, default=None,
                    help="torque gate: gravity and motion ask at most this share of its rated torque of every arm "
                         "joint along the driven path, empty and loaded, with no force at the lip (body_load.py)")
    ap.add_argument("--least-pose-error", type=float, nargs=2, default=None, metavar=("M", "DEG"),
                    help="the accepted chassis pose error no stop may go under (m, deg). Without it a stop beside a "
                         "wall may get a smaller one (sync.stops_with_a_smaller_pose_error); with it such a leg is "
                         "not taken and a plan that needs one fails")
    ap.add_argument("--payload-kg", type=float, default=None,
                    help="the two gates: the product each scoop carries, kg. Declared by the plan "
                         "(payload_kg_per_scoop); the gates decide at this payload, and 1 kg per scoop is computed "
                         "and written next to it as a result of its own")
    ap.add_argument("--mass-model", default=None,
                    help="the two gates: an MJCF or URDF of the robot with other link masses; the gates must hold "
                         "with those too")
    ap.add_argument("--rated-nm", type=float, nargs=7, default=None, help="the torque gate: rated torque of arm joints 1 to 7, Nm (default: the official URDF's)")
    ap.add_argument("--stop-share", type=float, default=1.0,
                    help="share of rated at which the robot stops a joint: the force left at the lip in the bin is counted up to it (reported)")
    ap.add_argument("--out", default=os.environ.get("PLAN_OUT"))
    a = ap.parse_args()
    tool = g2_model.TOOL
    if g2_model.HAS_GRIPPER:
        raise SystemExit("plan_scoop.py needs G2_TOOL=revf2_a, revf2_b or revf2_ab (and G2_CAMERA=forearm or flange)")
    if a.prep and a.flow:
        raise SystemExit("--prep and --flow are two plans: make them one after the other")
    if (a.flow_rests != "none" or a.flow_rests_inside) and not a.flow:
        raise SystemExit("--flow-rests is about the flowing cycle: add --flow")
    if a.flow_rests_inside and a.flow_rests == "none":
        raise SystemExit("--flow-rests-inside adds to a rule: name one with --flow-rests")
    if a.flow and a.fast:
        raise SystemExit("--flow already moves the arms during chassis legs and through the waypoints; leave --fast out")
    global BODY_LOAD
    if a.least_pose_error is not None:
        least_pose_error(*a.least_pose_error)
    if a.com_limit is not None or a.torque_share is not None:
        if a.payload_kg is None or a.payload_kg < 0:
            raise SystemExit("the balance and torque gates decide at a declared payload: give --payload-kg (kg per scoop, 0 or more)")
        BODY_LOAD = dict(load_kg=a.payload_kg, mass_model=Path(a.mass_model) if a.mass_model else None,
                         com_limit=tuple(a.com_limit) if a.com_limit is not None else None, torque_share=a.torque_share,
                         rated=tuple(a.rated_nm) if a.rated_nm else body_load.RATED_NM, stop_share=a.stop_share)
    elif a.mass_model is not None or a.payload_kg is not None:
        raise SystemExit("--payload-kg and --mass-model are for the balance and torque gates: add --com-limit or --torque-share")
    out = OUT / (a.out or (f"scoop_prep_{tool}.json" if a.prep else f"scoop_plan_{tool}_bin{a.bin:g}.json"))
    if out.name == "bimanual_plan.json":
        raise SystemExit("refusing to overwrite the tracked Omnipicker plan")
    inner = (a.bin - g2_model.SOURCE_BIN["wall"]) * IN
    global DIG_SPEED, FAST, LIFT_SPEED, DIRECT_POUR, STILL_TORSO, POUR_HOLD
    FLOW, PREP, LIP_ACCEL, TILT_RATE, DIG_LIP_SPEED = a.flow, a.prep, a.lip_accel, a.tilt_rate, a.dig_lip_speed
    DIG_REFERENCE = Path(a.dig_reference) if a.dig_reference else None
    FLOW_RESTS, FLOW_RESTS_INSIDE = a.flow_rests, a.flow_rests_inside
    DIG_SPEED, FAST, LIFT_SPEED, DIRECT_POUR = a.dig_speed, a.fast, a.lift_speed, a.direct_pour
    if not 0.0 <= a.pour_hold <= MAX_POUR_HOLD:
        raise SystemExit(f"--pour-hold must be 0 to {MAX_POUR_HOLD:g} s")
    STILL_TORSO, POUR_HOLD = a.still_torso, a.pour_hold
    if a.camera_above is not None:
        RULE_OVERRIDES["food"] = a.camera_above
    if a.adapter_above is not None:
        RULE_OVERRIDES["adapter"] = a.adapter_above
    if a.arm_above is not None:
        RULE_OVERRIDES["wrist"] = a.arm_above
    params = DigParams(surface_h=inner - a.below_rim, arms=a.arms, **{k: getattr(a, k) for k in DEFAULT_DIG})
    return plan(tool, a.bin, params, out)


if __name__ == "__main__":
    sys.exit(main())
