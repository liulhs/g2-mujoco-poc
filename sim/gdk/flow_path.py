"""The flowing motion of a scoop plan (plan_scoop.py --flow) for the robot runner: the same path and time law as
sim/flow.py, rebuilt from the plan file alone with the standard library (this file ships with the runner, which
has neither numpy nor the robot model), and what the runner needs on top of it to drive the motion SLOWER than
planned without leaving anything the planner checked.

- FlowPath.at_s(s): the commanded posture, chassis pose and their derivatives by the path parameter s. The
  corners are the parabolas of sim/flow.py; a chassis leg is at smoothstep(share of its stretch of s).
- FlowPath.s_at(t), t_at(s): the plan's time law (timing.flow.runs). test_run_scoop_flow.py compares all of this
  with sim/flow.py on the same plans.
- Time scaling. The runner drives the path at tau(t) with d tau / dt = r, 0 <= r <= 1, in place of the plan's
  time. Posture and chassis are functions of s alone, so every clearance check of the plan holds at any r. Speeds
  are r times the planned ones. Accelerations are r^2 * planned + (dr/dt) * planned speed: rdot_bounds() gives
  the range of dr/dt that keeps every joint and the chassis inside the plan's acceleration limits, and
  brake_curve() the highest r at each moment from which the motion can still come to rest at a given moment of
  the plan (a station, the end of a run, a waypoint it may not pass yet) inside those limits.

- step_flow(): the same kind of time law for a plan WITHOUT timing.flow (a plan driven move by move, a
  preparation plan): every move is a run of its own, at rest at both ends, with a speed and an acceleration the
  runner gives it, on the plan's straight line. The runner drives both kinds of plan through one FlowPath.

Nothing here talks to a robot.
"""
from __future__ import annotations

import bisect
import math

BASE = ["base_x", "base_y", "base_yaw"]
NB = len(BASE)
STILL = 1e-6               # as sim/flow.py
RDOT_MAX = 10.0            # 1/s: the fastest change of the time scale, where no limit of the plan says less
ACCEL_SHARE = 0.985        # the time scale is changed inside this share of the plan's acceleration limits
BRAKE_SHARE = 0.95         # a braking curve is laid out for this share, so that following it in steps stays inside
REST_SDOT = 1e-6           # rad/s of path speed under which the plan is at rest
BRAKE_STEP = 0.004         # s of plan time, the grid of a braking curve
LIMIT_KEYS = ("joint_v", "body_v", "joint_a", "lin_v", "lin_a", "yaw_v", "yaw_a")


def smoothstep(x: float) -> float:
    return x * x * (3.0 - 2.0 * x)


def smoothstep_inv(y: float) -> float:
    """The x in [0, 1] with smoothstep(x) = y."""
    y = min(1.0, max(0.0, y))
    return 0.5 - math.sin(math.asin(1.0 - 2.0 * y) / 3.0)


class FlowPath:
    """timing.flow of a plan, with the waypoints it runs through. Raises ValueError when the plan's flow is not
    one this code can drive exactly as sim/flow.py does."""

    def __init__(self, doc: dict, joints: list[str]) -> None:
        fl = doc["timing"]["flow"]
        if fl.get("dofs") != BASE + list(joints):
            raise ValueError("the flow is for other joints, or another order of them, than the runner commands")
        wps = doc["waypoints"]
        self.names = [w["name"] for w in wps]
        self.W = [[float(w["joints"][n]) for n in joints] for w in wps]
        self.B = [[float(w["joints"][n]) for n in BASE] for w in wps]
        self.nj = len(joints)
        n = self.n = len(wps) - 1
        if n < 1:
            raise ValueError("a flow needs two waypoints at least")
        self.ds = float(fl["ds"])
        if not (math.isfinite(self.ds) and self.ds > 0):
            raise ValueError("the grid step of the flow is not a length above 0")
        self.len, self.v, self.arm_moves = [], [], []
        for k in range(n):
            d = [b - a for a, b in zip(self.W[k], self.W[k + 1])]
            far = max(abs(x) for x in d)
            db = [b - a for a, b in zip(self.B[k], self.B[k + 1])]
            moves = far > STILL
            length = far if moves else max(math.hypot(db[0], db[1]), abs(db[2]))
            if not length > STILL:
                raise ValueError(f"nothing moves between {self.names[k]} and {self.names[k + 1]}")
            self.len.append(length)
            self.arm_moves.append(moves)
            self.v.append([x / length for x in d] if moves else [0.0] * self.nj)
        self.S = [0.0]
        for length in self.len:
            self.S.append(self.S[-1] + length)
        self.blend = [float(b) for b in fl["blend"]]
        if (len(self.blend) != n + 1 or self.blend[0] != 0 or self.blend[-1] != 0
                or not all(math.isfinite(b) and b >= 0 for b in self.blend)):
            raise ValueError("one blend per waypoint, none at the ends, none negative")
        if any(self.blend[k] + self.blend[k + 1] > self.len[k] + 1e-12 for k in range(n)):
            raise ValueError("the blends of two neighbouring waypoints overlap")
        self.legs, in_leg = [], [False] * n
        for g in fl["chassis_legs"]:
            i0, i1 = int(g["frm"]), int(g["to"])
            if not 0 <= i0 < i1 <= n:
                raise ValueError(f"chassis leg {g.get('name')} does not run between two waypoints of the plan")
            b0, b1 = self.B[i0], self.B[i1]
            db = [y - x for x, y in zip(b0, b1)]
            lin, yaw = math.hypot(db[0], db[1]), abs(db[2])
            if lin > 1e-4 and yaw > 1e-4:
                raise ValueError(f"chassis leg {g.get('name')} is neither a pure translation nor a pure turn")
            leg = dict(i0=i0, i1=i1, name=g.get("name"), sa=self.S[i0], sb=self.S[i1], B0=b0, dB=db, lin=lin, yaw=yaw)
            for k in range(i0, i1):
                in_leg[k] = True
            for k in range(i0 + 1, i1):
                x = smoothstep((self.S[k] - leg["sa"]) / (leg["sb"] - leg["sa"]))
                if max(abs(self.B[k][i] - (b0[i] + db[i] * x)) for i in range(NB)) > 1e-4:
                    raise ValueError(f"waypoint {self.names[k]} inside chassis leg {g.get('name')} is not where the "
                                     "leg has the chassis at that point of the path")
            self.legs.append(leg)
        for k in range(n):
            if max(abs(y - x) for x, y in zip(self.B[k], self.B[k + 1])) > STILL and not in_leg[k]:
                raise ValueError(f"the chassis moves into {self.names[k + 1]} outside every chassis leg")
        lim = fl.get("limits")
        if not (isinstance(lim, dict) and all(isinstance(lim.get(key), (int, float)) and not isinstance(lim.get(key), bool)
                                              and math.isfinite(lim[key]) and lim[key] > 0 for key in LIMIT_KEYS)):
            raise ValueError(f"the flow does not state its limits ({', '.join(LIMIT_KEYS)})")
        self.limits = {key: float(lim[key]) for key in LIMIT_KEYS}
        self.runs, self.duration = [], 0.0
        for r in fl["runs"]:
            self._add_run(r)
        if not self.runs or self.runs[-1]["i1"] != n:
            raise ValueError("the runs of the flow do not reach the last waypoint")
        self._t0 = [r["t0"] for r in self.runs]

    # ---- the path --------------------------------------------------------------------------------------------------
    def segment(self, s: float) -> int:
        """Index of the move (waypoint k -> k + 1) that s lies on."""
        return min(max(bisect.bisect_right(self.S, s) - 1, 0), self.n - 1)

    def at_s(self, s: float) -> tuple[list[float], list[float], list[float], list[float], list[float], list[float]]:
        """Joints, chassis pose, and the first and second derivatives of both by s: q, B, dq, dB, ddq, ddB."""
        s = min(max(s, 0.0), self.S[-1])
        k = self.segment(s)
        u0, u1 = s - self.S[k], s - self.S[k + 1]
        v = self.v[k]
        q = [w + x * u0 for w, x in zip(self.W[k], v)]
        dq, ddq = list(v), [0.0] * self.nj
        b = self.blend[k + 1]
        if b > 0 and u1 > -b:                          # the corner at the move's end
            nxt = self.v[k + 1] if k + 1 < self.n else [0.0] * self.nj
            q, dq, ddq = self._corner(self.W[k + 1], v, nxt, u1, b)
        b = self.blend[k]
        if b > 0 and u0 < b:                           # the corner at its start
            prev = self.v[k - 1] if k > 0 else [0.0] * self.nj
            q, dq, ddq = self._corner(self.W[k], prev, v, u0, b)
        base, dbase, ddbase = list(self.B[k]), [0.0] * NB, [0.0] * NB
        for leg in self.legs:
            if leg["sa"] <= s <= leg["sb"]:
                span = leg["sb"] - leg["sa"]
                x = (s - leg["sa"]) / span
                f, f1, f2 = smoothstep(x), 6 * x * (1 - x) / span, (6 - 12 * x) / span ** 2
                base = [b0 + d * f for b0, d in zip(leg["B0"], leg["dB"])]
                dbase, ddbase = [d * f1 for d in leg["dB"]], [d * f2 for d in leg["dB"]]
        return q, base, dq, dbase, ddq, ddbase

    @staticmethod
    def _corner(w: list[float], va: list[float], vb: list[float], u: float, b: float):
        """The parabola that leaves the line of slope va at u = -b and joins the line of slope vb at u = +b."""
        q, dq, ddq = [], [], []
        for wi, a, c in zip(w, va, vb):
            dv = c - a
            q.append(wi + a * u + dv * (u + b) ** 2 / (4 * b))
            dq.append(a + dv * (u + b) / (2 * b))
            ddq.append(dv / (2 * b))
        return q, dq, ddq

    def posture(self, s: float) -> tuple[float, ...]:
        return tuple(self.at_s(s)[0])

    def corner_off(self, k: int) -> list[float]:
        """How far the rounded corner at waypoint k is off the two lines, per joint (rad), as sim/flow.py."""
        if not 0 < k < self.n:
            return [0.0] * self.nj
        return [abs(a - b) * self.blend[k] / 4.0 for a, b in zip(self.v[k], self.v[k - 1])]

    def leg_of(self, k: int) -> dict | None:
        """The chassis leg that move k is a part of."""
        return next((leg for leg in self.legs if leg["i0"] <= k < leg["i1"]), None)

    # ---- the plan's time law ---------------------------------------------------------------------------------------
    def grid(self, i0: int, i1: int, ds: float | None = None) -> list[float]:
        """The grid of s of a run, as sim/flow.py lays it out: every waypoint, the start and the end of every
        corner, and even steps no longer than ds between two of those points (ds: the flow's, or the run's own
        where a run states one, which only the runner's own time laws do: step_flow)."""
        ds = self.ds if ds is None else ds
        marks = set()
        for k in range(i0, i1 + 1):
            for m in (self.S[k], self.S[k] - self.blend[k], self.S[k] + self.blend[k]):
                marks.add(min(max(m, self.S[i0]), self.S[i1]))
        marks = sorted(marks)
        kept = [marks[0]]
        for m in marks[1:]:
            if m - kept[-1] > 1e-9:
                kept.append(m)
        kept[-1] = self.S[i1]
        out: list[float] = []
        for a, b in zip(kept[:-1], kept[1:]):
            steps = max(1, math.ceil((b - a) / ds - 1e-9))
            out += [a + (b - a) * j / steps for j in range(steps)]
        return out + [self.S[i1]]

    def _add_run(self, r: dict) -> None:
        i0, i1 = int(r["frm"]), int(r["to"])
        if not 0 <= i0 < i1 <= self.n:
            raise ValueError("a run of the flow does not go from one waypoint to a later one")
        if (self.runs and self.runs[-1]["i1"] != i0) or (not self.runs and i0 != 0):
            raise ValueError("the runs do not follow one another from the first waypoint")
        sdot = [float(x) for x in r["sdot"]]
        ds = r.get("ds")
        if ds is not None and not (isinstance(ds, (int, float)) and not isinstance(ds, bool) and math.isfinite(ds) and ds > 0):
            raise ValueError("the grid step of a run is not a length above 0")
        sg = self.grid(i0, i1, ds)
        if len(sdot) != len(sg):
            raise ValueError("the speeds of a run are not on this path's grid")
        if sdot[0] != 0 or sdot[-1] != 0 or not all(math.isfinite(x) and x > 0 for x in sdot[1:-1]):
            raise ValueError("a run is at rest at its two ends and nowhere between")
        hold = float(r.get("hold_s", 0.0))
        if not (math.isfinite(hold) and hold >= 0):
            raise ValueError("the rest after a run is not a time of 0 or more")
        T = [0.0]
        for j in range(len(sg) - 1):
            T.append(T[-1] + 2 * (sg[j + 1] - sg[j]) / (sdot[j] + sdot[j + 1]))
        self.runs.append(dict(i0=i0, i1=i1, sg=sg, sdot=sdot, T=T, t0=self.duration, hold=hold))
        self.duration += T[-1] + hold

    def run_ends(self) -> list[int]:
        """The waypoints the plan's own motion rests on: the first one and the end of every run."""
        return [0] + [r["i1"] for r in self.runs]

    def hold(self, k: int) -> float:
        """Seconds the plan rests on waypoint k (0 where it only stops, or passes)."""
        return next((r["hold"] for r in self.runs if r["i1"] == k), 0.0)

    def _run_at(self, t: float) -> dict:
        return self.runs[min(max(bisect.bisect_right(self._t0, t) - 1, 0), len(self.runs) - 1)]

    def motion(self, t: float) -> tuple[float, float, float]:
        """(s, ds/dt, d2s/dt2) of the plan's time law at plan time t; constant acceleration between grid points."""
        if t <= 0:
            return 0.0, 0.0, 0.0
        if t >= self.duration:
            return self.S[-1], 0.0, 0.0
        r = self._run_at(t)
        tau = t - r["t0"]
        if tau >= r["T"][-1]:
            return r["sg"][-1], 0.0, 0.0                 # the rest after the run
        j = min(max(bisect.bisect_right(r["T"], tau) - 1, 0), len(r["T"]) - 2)
        v0, v1, dt = r["sdot"][j], r["sdot"][j + 1], tau - r["T"][j]
        acc = (v1 ** 2 - v0 ** 2) / (2 * (r["sg"][j + 1] - r["sg"][j]))
        return r["sg"][j] + v0 * dt + 0.5 * acc * dt ** 2, v0 + acc * dt, acc

    def s_at(self, t: float) -> float:
        return self.motion(t)[0]

    def t_at(self, s: float) -> float:
        """The first plan time at which the path is at s."""
        for r in self.runs:
            if s <= r["sg"][-1] + 1e-12:
                j = min(max(bisect.bisect_right(r["sg"], s) - 1, 0), len(r["T"]) - 2)
                v0, v1 = r["sdot"][j], r["sdot"][j + 1]
                acc = (v1 ** 2 - v0 ** 2) / (2 * (r["sg"][j + 1] - r["sg"][j]))
                d = max(0.0, s - r["sg"][j])
                if abs(acc) < 1e-12:
                    dt = d / v0 if v0 > 0 else 0.0
                else:
                    dt = (math.sqrt(max(v0 ** 2 + 2 * acc * d, 0.0)) - v0) / acc
                return r["t0"] + r["T"][j] + dt
        return self.duration

    def t_arrive(self, k: int) -> float:
        """Plan time at which the motion reaches waypoint k (its rounded corner's middle when it has one)."""
        return self.t_at(self.S[k])

    def t_leave(self, k: int) -> float:
        """Plan time at which the motion goes on from waypoint k: after the rest, where the plan rests there."""
        return self.t_arrive(k) + self.hold(k)

    # ---- speeds and accelerations of the planned motion ------------------------------------------------------------
    def rows(self, t: float, chassis: bool = True) -> list[tuple[float, float, float]]:
        """(speed, acceleration, acceleration limit) at plan time t of every joint, then (chassis=True) of the
        chassis along its line and about its axis, as the plan drives them."""
        s, sd, sdd = self.motion(t)
        _, _, dq, db, ddq, ddb = self.at_s(s)
        lim = self.limits
        out = [(d * sd, dd * sd * sd + d * sdd, lim["joint_a"]) for d, dd in zip(dq, ddq)]
        if not chassis:
            return out
        lin1 = math.hypot(db[0], db[1])
        if lin1 > 1e-12:                               # the chassis moves along one line: a scalar along it
            lin2 = (db[0] * ddb[0] + db[1] * ddb[1]) / lin1
            out.append((lin1 * sd, lin2 * sd * sd + lin1 * sdd, lim["lin_a"]))
        out.append((db[2] * sd, ddb[2] * sd * sd + db[2] * sdd, lim["yaw_a"]))
        return out

    def peaks(self, every: int = 1) -> dict:
        """The largest joint speed and acceleration and chassis speeds and accelerations of the planned motion, on
        its own grid (just inside every `every`-th step)."""
        out = dict(joint_v=0.0, joint_a=0.0, lin_v=0.0, lin_a=0.0, yaw_v=0.0, yaw_a=0.0)
        for r in self.runs:
            sg, sdot = r["sg"], r["sdot"]
            for j in range(0, len(sg) - 1, every):
                acc = (sdot[j + 1] ** 2 - sdot[j] ** 2) / (2 * (sg[j + 1] - sg[j]))
                step = sg[j + 1] - sg[j]
                for s, sd in ((sg[j] + 1e-6 * step, sdot[j]), (sg[j + 1] - 1e-6 * step, sdot[j + 1])):
                    _, _, dq, db, ddq, ddb = self.at_s(s)
                    out["joint_v"] = max(out["joint_v"], max(abs(d) for d in dq) * sd)
                    out["joint_a"] = max(out["joint_a"], max(abs(dd * sd * sd + d * acc) for d, dd in zip(dq, ddq)))
                    lin1 = math.hypot(db[0], db[1])
                    out["lin_v"] = max(out["lin_v"], lin1 * sd)
                    if lin1 > 1e-12:
                        out["lin_a"] = max(out["lin_a"], abs((db[0] * ddb[0] + db[1] * ddb[1]) / lin1 * sd * sd + lin1 * acc))
                    out["yaw_v"] = max(out["yaw_v"], abs(db[2]) * sd)
                    out["yaw_a"] = max(out["yaw_a"], abs(ddb[2] * sd * sd + db[2] * acc))
        return out

    # ---- time scaling ----------------------------------------------------------------------------------------------
    def rdot_bounds(self, t: float, r: float, share: float = ACCEL_SHARE, chassis: bool = True) -> tuple[float, float]:
        """The range (lo <= 0 <= hi) of dr/dt at plan time t and time scale r that keeps every joint, and the
        chassis when it is driven by the same time scale (chassis=True), inside `share` of the plan's acceleration
        limits: |r^2 * a + dr/dt * v| <= limit."""
        lo, hi = -RDOT_MAX, RDOT_MAX
        for v, a, limit in self.rows(t, chassis):
            if abs(v) < 1e-9:
                continue
            x, y = (-share * limit - r * r * a) / v, (share * limit - r * r * a) / v
            lo, hi = max(lo, min(x, y)), min(hi, max(x, y))
        return min(lo, 0.0), max(hi, 0.0)

    def brake_curve(self, t_stop: float, t_from: float = 0.0, chassis: bool = True) -> "BrakeCurve":
        """The highest time scale at each plan time before t_stop from which the motion can still be brought to
        rest AT t_stop inside the acceleration limits (d(r^2)/d tau = 2 dr/dt, integrated backwards). Where the
        plan itself rests at t_stop its own time law brings the motion to rest there at any time scale: the curve
        is 1 up to the stop."""
        if self.motion(t_stop)[1] <= REST_SDOT:
            return BrakeCurve([t_stop], [1.0], rest=True)
        ts, xs = [t_stop], [0.0]
        t, x = t_stop, 0.0
        while x < 1.0 and t > t_from:
            t_prev = max(t - BRAKE_STEP, t_from)
            step = t - t_prev
            # The range depends on r, and the plan's accelerations jump where a corner begins: the deceleration of
            # a step is the least of what its two ends allow (just inside it), with the r of the later point and
            # with the r that gives.
            ends = (t_prev + 1e-9, t - 1e-9)
            first = x - 2.0 * max(self.rdot_bounds(e, math.sqrt(x), BRAKE_SHARE, chassis)[0] for e in ends) * step
            r = math.sqrt(min(first, 1.0))
            second = x - 2.0 * max(self.rdot_bounds(e, r, BRAKE_SHARE, chassis)[0] for e in ends) * step
            t, x = t_prev, min(first, second)
            ts.append(t)
            xs.append(min(x, 1.0))
        return BrakeCurve(ts[::-1], xs[::-1])


class BrakeCurve:
    """r(tau) of a braking curve: 1 before it begins, 0 at and after its stop."""

    def __init__(self, ts: list[float], xs: list[float], rest: bool = False) -> None:
        self.ts, self.xs, self.rest = ts, xs, rest
        self.t_stop = ts[-1]

    def __call__(self, t: float) -> float:
        if self.rest:
            return 1.0
        if t >= self.t_stop:
            return 0.0
        if t <= self.ts[0]:
            return 1.0 if self.xs[0] >= 1.0 else math.sqrt(self.xs[0])
        j = min(bisect.bisect_right(self.ts, t) - 1, len(self.ts) - 2)
        f = (t - self.ts[j]) / (self.ts[j + 1] - self.ts[j])
        return math.sqrt(max(0.0, self.xs[j] + (self.xs[j + 1] - self.xs[j]) * f))


def step_flow(waypoints: list[dict], joints: list[str], moves: list[dict], limits: dict) -> FlowPath:
    """The motion of a plan that is driven move by move, as a FlowPath: no rounded corner, one run per move, at
    rest at both ends of every move. `waypoints` are name and joints (the commanded joints and the chassis pose),
    one more than `moves`; a move gives the speed `v` and the acceleration `a` of its path parameter (rad of its
    farthest joint, or m or rad of the chassis where the arms hold still), `hold` s of rest after it, and `leg`
    (True: the chassis moves in it). The speed along a move is the fastest that stays under v, reaches it from
    rest with a and comes to rest with a at the end: constant acceleration between grid points, never above a."""
    n = len(moves)
    if len(waypoints) != n + 1:
        raise ValueError("one waypoint more than moves")
    doc = dict(waypoints=waypoints, timing=dict(flow=dict(
        dofs=BASE + list(joints), ds=1.0, blend=[0.0] * (n + 1), limits=dict(limits), runs=[],
        chassis_legs=[dict(name=waypoints[k + 1]["name"], frm=k, to=k + 1) for k, m in enumerate(moves) if m.get("leg")])))
    runs = doc["timing"]["flow"]["runs"]
    for k, m in enumerate(moves):                      # the lengths are the path's own: laid out below, from the same numbers
        d = [float(waypoints[k + 1]["joints"][j]) - float(waypoints[k]["joints"][j]) for j in joints]
        far = max(abs(x) for x in d)
        db = [float(waypoints[k + 1]["joints"][j]) - float(waypoints[k]["joints"][j]) for j in BASE]
        length = far if far > STILL else max(math.hypot(db[0], db[1]), abs(db[2]))
        if not length > STILL:
            raise ValueError(f"nothing moves between {waypoints[k]['name']} and {waypoints[k + 1]['name']}")
        v, a = float(m["v"]), float(m["a"])
        if not (math.isfinite(v) and v > 0 and math.isfinite(a) and a > 0):
            raise ValueError(f"the speed and the acceleration of the move to {waypoints[k + 1]['name']} must be above 0")
        # a grid fine enough for the ramps: 8 steps in the distance the speed is reached in, 4 steps at least
        ds = min(length / 4.0, max(v * v / (2.0 * a) / 8.0, length / 2000.0))
        steps = max(1, math.ceil(length / ds - 1e-9))
        sdot = []
        for j in range(steps + 1):
            x = length * j / steps
            sdot.append(0.0 if j in (0, steps) else min(v, math.sqrt(2.0 * a * x), math.sqrt(2.0 * a * (length - x))))
        # the run's grid step, stated so that FlowPath.grid() lays out these very steps whatever the rounding
        runs.append(dict(frm=k, to=k + 1, sdot=sdot, ds=length / (steps - 0.5), hold_s=float(m.get("hold", 0.0))))
    return FlowPath(doc, joints)
