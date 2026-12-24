"""One flowing motion through the waypoints of a scoop plan (plan_scoop.py --flow, replay.py).

A plan's waypoints are postures; its moves are straight joint lines between them, each checked on its own and each
ending in a stop. This module drives the same waypoints as ONE path with no stop at the inner ones:

- the path parameter s runs along the joint polyline (rad of the joint that travels most in each move; a chassis
  leg with the arms still counts by the metres or radians of the chassis);
- the corner at an inner waypoint is rounded by a parabola that leaves the line `blend` before the waypoint and
  joins the next line `blend` after it. The rounded path stays inside the triangle of the three waypoints and is
  at most |change of direction| * blend / 4 off the lines (corner_deviation), so the joint velocity has no step;
- a chassis leg (a pure translation or a pure turn, as before) is tied to the stretch of s between two waypoints:
  the chassis is at smoothstep(share of that stretch) of its leg. It starts and ends each leg at rest whatever
  the arms do, and where the chassis is when the arms pass a waypoint inside the leg is fixed by geometry alone;
- the time law s(t) is the fastest one that keeps every joint and the chassis inside their speed and acceleration
  limits, and whatever more the caller asks (rows on the acceleration of a loaded lip, caps on speed), computed
  on a grid of s by reachability (backward: the highest speed from which the rest can still be driven; forward:
  the highest acceleration that stays under it). It is at rest only at the ends of a run; runs are separated by
  the stops the plan names (the rest at the end of a tip, a corner that may not be rounded).

The plan stores the blends and the speed on the grid (timing.flow); Flow.from_doc() rebuilds the motion from the
plan file alone, and that one object is what the planner checks and what the replay drives.
"""
from __future__ import annotations

import numpy as np

import ik

DOFS = ik.BASE + ik.BODY + ik.HEAD + ik.ARM_L + ik.ARM_R      # chassis first, then the joints in the runner's order
NB = len(ik.BASE)
STILL = 1e-6               # rad or m: less than this is no motion (plan files write joints to 1e-5)
DS = 0.002                 # grid of the time law, in s
CORNER = 0.4               # a blend is at most this share of the shorter move at its waypoint
SAFETY = 0.97              # the time law is made for this share of every acceleration limit (the grid is finite)
SPEED_SAFETY = 0.999       # and for this share of every speed limit (the plan file rounds the speeds)
MAX_REST = 10.0            # s, the longest rest at a stop a plan may ask for (plan_scoop.py --pour-hold; the runner refuses more)
HALT_SHARE, HALT_S = 0.05, 0.1     # a halt: everything slower than this share of its peak for longer than this


def smoothstep(x):
    return x * x * (3.0 - 2.0 * x)


class Flow:
    def __init__(self, W, blend, legs, runs=None, names=None, ds: float = DS):
        """W: [N+1, D] postures in the order of DOFS. blend: [N+1], s before and after each waypoint over which
        its corner is rounded (0 at the ends). legs: (first waypoint, last waypoint, name) of each chassis leg.
        runs: dict(first waypoint, last waypoint, sdot on the run's grid, hold_s after it)."""
        self.W = np.asarray(W, float)
        self.ds = float(ds)
        if self.W.ndim != 2 or len(self.W) < 2 or self.W.shape[1] != len(DOFS) or not np.all(np.isfinite(self.W)):
            raise ValueError(f"the waypoints are not two or more postures of {len(DOFS)} finite numbers each")
        if not (np.isfinite(self.ds) and self.ds > 0):
            raise ValueError("the grid step of the time law is not a length above 0")
        self.names = list(names) if names is not None else [str(i) for i in range(len(self.W))]
        n = len(self.W) - 1
        d = np.diff(self.W[:, NB:], axis=0)
        far = np.max(np.abs(d), axis=1)
        db = np.diff(self.W[:, :NB], axis=0)
        self.arm_moves = far > STILL
        self.len = np.where(self.arm_moves, far, np.maximum(np.hypot(db[:, 0], db[:, 1]), np.abs(db[:, 2])))
        if np.any(self.len <= STILL):
            k = int(np.argmin(self.len))
            raise ValueError(f"nothing moves between waypoints {self.names[k]} and {self.names[k + 1]}")
        self.S = np.concatenate([[0.0], np.cumsum(self.len)])
        self.v = np.where(self.arm_moves[:, None], d / self.len[:, None], 0.0)       # d arm / d s of each move
        self.blend = np.asarray(blend, float).copy()
        if (self.blend.ndim != 1 or len(self.blend) != n + 1 or not np.all(np.isfinite(self.blend)) or self.blend[0] != 0
                or self.blend[-1] != 0 or np.any(self.blend < 0)):
            raise ValueError("one blend per waypoint, none at the ends, none negative")
        if np.any(self.blend[:-1] + self.blend[1:] > self.len + 1e-12):
            raise ValueError("the blends of two neighbouring waypoints overlap")
        self.legs = []
        in_leg = np.zeros(n, bool)
        for i0, i1, name in legs:
            B0, B1 = self.W[i0, :NB], self.W[i1, :NB]
            lin, yaw = float(np.hypot(*(B1 - B0)[:2])), float(abs(B1[2] - B0[2]))
            if lin > 1e-4 and yaw > 1e-4:
                raise ValueError(f"chassis leg {name} is neither a pure translation nor a pure turn")
            self.legs.append(dict(i0=int(i0), i1=int(i1), name=name, sa=self.S[i0], sb=self.S[i1], B0=B0, dB=B1 - B0,
                                  lin=lin, yaw=yaw))
            in_leg[i0:i1] = True
            for k in range(i0 + 1, i1):               # where the chassis is at a waypoint inside the leg: by geometry
                want = B0 + (B1 - B0) * smoothstep((self.S[k] - self.S[i0]) / (self.S[i1] - self.S[i0]))
                if np.max(np.abs(self.W[k, :NB] - want)) > 1e-4:
                    raise ValueError(f"waypoint {self.names[k]} inside chassis leg {name} is not where the leg has "
                                     "the chassis at that point of the path")
        moved = np.max(np.abs(db), axis=1) > STILL
        if np.any(moved & ~in_leg):
            k = int(np.argmax(moved & ~in_leg))
            raise ValueError(f"the chassis moves into {self.names[k + 1]} outside every chassis leg")
        self.runs = []
        self.duration = 0.0
        for r in (runs or []):
            self._add_run(r)

    # ---- geometry: posture against s ------------------------------------------------------------------------------
    def segment(self, s) -> np.ndarray:
        """Index of the move (waypoint k -> k + 1) that s lies on."""
        return np.clip(np.searchsorted(self.S, np.atleast_1d(s), side="right") - 1, 0, len(self.len) - 1)

    def at_s(self, s):
        """Posture, its first and its second derivative by s: three [n, D] arrays (DOFS order)."""
        s = np.clip(np.atleast_1d(np.asarray(s, float)), 0.0, self.S[-1])
        k = self.segment(s)
        u0, u1 = s - self.S[k], s - self.S[k + 1]
        v = self.v[k]
        q = self.W[k, NB:] + v * u0[:, None]
        dq, ddq = v.copy(), np.zeros_like(v)
        v_next = np.vstack([self.v[1:], np.zeros((1, self.v.shape[1]))])[k]
        v_prev = np.vstack([np.zeros((1, self.v.shape[1])), self.v[:-1]])[k]
        b = self.blend[k + 1]
        m = (b > 0) & (u1 > -b)                        # the corner at the move's end
        if m.any():
            bb, uu, dv = b[m][:, None], u1[m][:, None], (v_next - v)[m]
            q[m] = self.W[k[m] + 1, NB:] + v[m] * uu + dv * (uu + bb) ** 2 / (4 * bb)
            dq[m], ddq[m] = v[m] + dv * (uu + bb) / (2 * bb), dv / (2 * bb)
        b = self.blend[k]
        m = (b > 0) & (u0 < b)                         # the corner at its start
        if m.any():
            bb, uu, dv = b[m][:, None], u0[m][:, None], (v - v_prev)[m]
            q[m] = self.W[k[m], NB:] + v_prev[m] * uu + dv * (uu + bb) ** 2 / (4 * bb)
            dq[m], ddq[m] = v_prev[m] + dv * (uu + bb) / (2 * bb), dv / (2 * bb)
        B, dB, ddB = self.W[k, :NB].copy(), np.zeros((len(s), NB)), np.zeros((len(s), NB))
        for leg in self.legs:
            m = (s >= leg["sa"]) & (s <= leg["sb"])
            if m.any():
                span = leg["sb"] - leg["sa"]
                x = (s[m] - leg["sa"]) / span
                B[m] = leg["B0"] + leg["dB"] * smoothstep(x)[:, None]
                dB[m] = leg["dB"] * (6 * x * (1 - x) / span)[:, None]
                ddB[m] = leg["dB"] * ((6 - 12 * x) / span ** 2)[:, None]
        return np.hstack([B, q]), np.hstack([dB, dq]), np.hstack([ddB, ddq])

    def corner_deviation(self, k: int, blend: float | None = None) -> np.ndarray:
        """How far the rounded corner at waypoint k is off the two lines, per joint (rad; the largest is at the
        waypoint itself, and both lines are equally far there)."""
        b = self.blend[k] if blend is None else blend
        return np.abs(self.v[k] - self.v[k - 1]) * b / 4.0

    def turn(self, k: int) -> float:
        """How much the direction of the joint path changes at inner waypoint k (0: a straight pass)."""
        return float(np.max(np.abs(self.v[k] - self.v[k - 1])))

    # ---- the time law --------------------------------------------------------------------------------------------
    def grid(self, i0: int, i1: int) -> np.ndarray:
        """The grid of s of the run from waypoint i0 to i1: every waypoint, the start and the end of every
        corner, and between two of those points even steps no longer than self.ds. So nothing begins inside a step."""
        k = np.arange(i0, i1 + 1)
        marks = np.concatenate([self.S[k], self.S[k] - self.blend[k], self.S[k] + self.blend[k]])
        marks = np.unique(np.clip(marks, self.S[i0], self.S[i1]))
        marks = marks[np.concatenate([[True], np.diff(marks) > 1e-9])]
        marks[-1] = self.S[i1]
        parts = [np.linspace(a, b, max(1, int(np.ceil((b - a) / self.ds - 1e-9))) + 1)[:-1] for a, b in zip(marks[:-1], marks[1:])]
        return np.concatenate(parts + [[self.S[i1]]])

    def _add_run(self, r: dict) -> None:
        sdot = np.asarray(r["sdot"], float)
        i0, i1 = int(r["from"]), int(r["to"])
        if not 0 <= i0 < i1 < len(self.W):
            raise ValueError(f"a run from waypoint {i0} to waypoint {i1} is not on this path")
        sg = self.grid(i0, i1)
        if sdot.ndim != 1 or len(sdot) != len(sg):
            raise ValueError(f"the speeds of the run from {self.names[i0]} to {self.names[i1]} are not on this path's grid "
                             f"({sdot.size} speeds for {len(sg)} grid points)")
        if not np.all(np.isfinite(sdot)):
            raise ValueError(f"a speed of the run from {self.names[i0]} to {self.names[i1]} is not a finite number")
        if sdot[0] != 0 or sdot[-1] != 0 or np.any(sdot[1:-1] <= 0):
            raise ValueError("a run is at rest at its two ends and nowhere between")
        if self.runs and self.runs[-1]["i1"] != i0 or not self.runs and i0 != 0:
            raise ValueError("the runs do not follow one another from the first waypoint")
        T = np.concatenate([[0.0], np.cumsum(2 * np.diff(sg) / (sdot[:-1] + sdot[1:]))])
        hold = float(r.get("hold_s", 0.0))
        if not (np.isfinite(hold) and hold >= 0):
            raise ValueError(f"the rest after the run to {self.names[i1]} is not a time of 0 s or more ({hold:g})")
        self.runs.append(dict(i0=i0, i1=i1, s0=sg[0], s1=sg[-1], sg=sg, sdot=sdot, T=T, t0=self.duration, hold=hold))
        self.duration += float(T[-1]) + hold

    def s_at(self, t) -> np.ndarray:
        """Path parameter at time t (constant acceleration between two grid points of a run)."""
        t = np.atleast_1d(np.asarray(t, float))
        out = np.full(len(t), self.S[-1] if self.runs else 0.0)
        for r in self.runs:
            m = (t >= r["t0"]) & (t < r["t0"] + r["T"][-1] + r["hold"])
            if not m.any():
                continue
            tau = np.minimum(t[m] - r["t0"], r["T"][-1])
            j = np.clip(np.searchsorted(r["T"], tau, side="right") - 1, 0, len(r["T"]) - 2)
            v0, v1, dt = r["sdot"][j], r["sdot"][j + 1], tau - r["T"][j]
            acc = (v1 ** 2 - v0 ** 2) / (2 * (r["sg"][j + 1] - r["sg"][j]))
            out[m] = r["sg"][j] + v0 * dt + 0.5 * acc * dt ** 2
        out[t < 0] = 0.0
        return out

    def t_at(self, s: float) -> float:
        """The first time the path is at s."""
        for r in self.runs:
            if s <= r["s1"] + 1e-12:
                j = int(np.clip(np.searchsorted(r["sg"], s, side="right") - 1, 0, len(r["T"]) - 2))
                v0, v1 = r["sdot"][j], r["sdot"][j + 1]
                acc, d = (v1 ** 2 - v0 ** 2) / (2 * (r["sg"][j + 1] - r["sg"][j])), max(0.0, s - r["sg"][j])
                dt = d / v0 if abs(acc) < 1e-12 else (np.sqrt(max(v0 ** 2 + 2 * acc * d, 0.0)) - v0) / acc
                return float(r["t0"] + r["T"][j] + dt)
        return self.duration

    def at(self, t):
        """Posture at time t: [n, D]."""
        return self.at_s(self.s_at(t))[0]

    def heading_to(self, t: float) -> str:
        """Name of the waypoint the motion is on its way to at time t (the one it rests at during a rest)."""
        s = float(self.s_at(t)[0])
        k = int(np.searchsorted(self.S, s - 1e-9, side="right") - 1)
        return self.names[min(max(k, 0) + 1, len(self.names) - 1)]

    def phases(self) -> list[tuple[str, float, float]]:
        """(waypoint headed to, t start, t end) of every move, and (waypoint, start, end) of every rest."""
        out, t0 = [], 0.0
        for k in range(len(self.len)):
            t1 = self.t_at(self.S[k + 1])
            out.append((self.names[k + 1], t0, t1))
            t0 = t1
            for r in self.runs:
                if r["i1"] == k + 1 and r["hold"] > 0:
                    out.append((self.names[k + 1], t1, t1 + r["hold"]))
                    t0 = t1 + r["hold"]
        return out

    # ---- to and from a plan file ---------------------------------------------------------------------------------
    def written(self) -> dict:
        return dict(dofs=DOFS, ds=self.ds, blend=[round(float(b), 6) for b in self.blend],
                    chassis_legs=[dict(name=leg["name"], frm=leg["i0"], to=leg["i1"]) for leg in self.legs],
                    runs=[dict(frm=r["i0"], to=r["i1"], hold_s=r["hold"], sdot=[round(float(v), 6) for v in r["sdot"]])
                          for r in self.runs])

    @classmethod
    def from_doc(cls, doc: dict) -> "Flow":
        fl = doc["timing"]["flow"]
        if fl["dofs"] != DOFS:
            raise ValueError("the plan's flow is for other joints than this model's")
        wps = doc["waypoints"]
        W = [[w["joints"][n] for n in DOFS] for w in wps]
        return cls(W, fl["blend"], [(g["frm"], g["to"], g["name"]) for g in fl["chassis_legs"]],
                   [dict(r, **{"from": r["frm"]}) for r in fl["runs"]], [w["name"] for w in wps], fl["ds"])


def chassis_legs(wps: list[dict]) -> list[tuple[int, int, str]]:
    """The chassis legs of a plan's waypoints: a drive waypoint ends one; several in a row that name the same
    `chassis_leg` are one leg with the arms passing waypoints on the way."""
    out, k = [], 1
    while k < len(wps):
        if wps[k]["kind"] != "drive":
            k += 1
            continue
        name, j = wps[k].get("chassis_leg", wps[k]["name"]), k
        while j + 1 < len(wps) and wps[j + 1]["kind"] == "drive" and wps[j + 1].get("chassis_leg") == name:
            j += 1
        out.append((k - 1, j, name))
        k = j + 1
    return out


# ---- the fastest time law inside the limits -----------------------------------------------------------------------
def _reach(c0, d0, c1, d1, a, xmax, ds: np.ndarray) -> np.ndarray:
    """Squared path speed x = sdot^2 on a grid of s (M + 1 points), from rest to rest, as high as the rows allow.
    A step from one grid point to the next has one acceleration sddot; every row is kept at both of its ends:
    -a <= c0 * x + d0 * sddot <= a at its start and -a <= c1 * (x + 2 ds sddot) + d1 * sddot <= a at its end
    (c0, d0, c1, d1, a: [M, R], the rows just inside each step; ds: [M], its length), and x <= xmax ([M + 1])."""
    M = len(xmax) - 1
    xmax = xmax.copy()
    for cc, dd, sl in ((c0, d0, slice(0, M)), (c1, d1, slice(1, M + 1))):
        dead = (np.abs(dd) <= 1e-9) & (np.abs(cc) > 1e-12)      # a row no acceleration along the path changes: a cap on x
        if dead.any():
            xmax[sl] = np.minimum(xmax[sl], np.min(np.where(dead, a / np.where(dead, np.abs(cc), 1.0), np.inf), axis=1))
    c = np.hstack([c0, c1])
    d = np.hstack([d0, d1 + 2 * ds[:, None] * c1])
    a = np.hstack([a, a])
    live = np.abs(d) > 1e-9
    inv = np.where(live, 1.0 / np.where(live, np.abs(d), 1.0), 0.0)
    slope = np.where(live, -np.sign(d) * c * inv, 0.0)
    hi0 = np.where(live, a * inv, np.inf)             # sddot <= min(hi0 + slope * x)
    lo0 = np.where(live, -a * inv, -np.inf)           # sddot >= max(lo0 + slope * x)
    K = np.zeros(M + 1)                               # the highest x from which the end can still be reached at rest
    part = np.linspace(0.0, 1.0, 33)[1:]
    for j in range(M - 1, 0, -1):
        lo, hi = 0.0, float(xmax[j])
        for _ in range(12):
            if hi - lo <= 1e-12 + 1e-6 * lo:
                break
            xs = lo + (hi - lo) * part
            uhi = np.min(hi0[j] + np.outer(xs, slope[j]), axis=1)
            ulo = np.max(lo0[j] + np.outer(xs, slope[j]), axis=1)
            ok = (ulo <= uhi) & (ulo <= (K[j + 1] - xs) / (2 * ds[j])) & (uhi >= -xs / (2 * ds[j]))
            i = int(np.argmin(ok)) if not ok.all() else len(xs)
            if i == len(xs):
                lo = hi
                break
            lo, hi = (lo if i == 0 else float(xs[i - 1])), float(xs[i])
        K[j] = lo
    x = np.zeros(M + 1)
    for j in range(M):
        uhi = float(np.min(hi0[j] + slope[j] * x[j]))
        ulo = float(np.max(lo0[j] + slope[j] * x[j]))
        u = max(min(uhi, (K[j + 1] - x[j]) / (2 * ds[j])), ulo, -x[j] / (2 * ds[j]))
        x[j + 1] = min(K[j + 1], max(0.0, x[j] + 2 * ds[j] * u))
    return x


def time_law(F: Flow, stops: dict, limits: dict, extra=None) -> list[dict]:
    """The runs of F between its stops, each with the speed on its grid.

    stops: waypoint index -> seconds of rest there (0: a stop without a rest); the two ends are stops anyway.
    limits: v, a: [D - 3] per joint in the order of DOFS; lin_v, lin_a (m/s, m/s^2), yaw_v, yaw_a (rad/s, rad/s^2);
    scale: [N] share of the joint speed limits on each move (a plan may slow one down).
    extra(s) -> (c, d, a, xmax): more rows and a cap on sdot^2 at the path points s (None: nothing more)."""
    n = len(F.len)
    cut = sorted({0, n, *[k for k in stops if 0 < k < n]})
    scale = np.asarray(limits.get("scale", np.ones(n)), float)
    out = []
    for i0, i1 in zip(cut[:-1], cut[1:]):
        for k in range(i0 + 1, i1):
            if F.blend[k] <= 0 and F.turn(k) > 1e-9:
                raise ValueError(f"the motion cannot pass {F.names[k]} without a stop: the corner there is not rounded")
        s = F.grid(i0, i1)
        m, step = len(s) - 1, np.diff(s)
        sides = []
        for at in (s[:-1] + 1e-6 * step, s[1:] - 1e-6 * step):      # just inside each step: a corner or a leg may begin at a grid point
            _, dq, ddq = F.at_s(at)
            seg = F.segment(at)
            lin1, lin2 = np.hypot(dq[:, 0], dq[:, 1]), np.hypot(ddq[:, 0], ddq[:, 1])
            # the chassis moves along a line (or turns): its speed and acceleration along that line are scalars
            sign = np.where((dq[:, 0] * ddq[:, 0] + dq[:, 1] * ddq[:, 1]) < 0, -1.0, 1.0)
            c = np.hstack([ddq[:, NB:], (sign * lin2)[:, None], ddq[:, 2:3]])
            d = np.hstack([dq[:, NB:], lin1[:, None], dq[:, 2:3]])
            a = np.tile(np.concatenate([limits["a"], [limits["lin_a"], limits["yaw_a"]]]) * SAFETY, (m, 1))
            vlim = SPEED_SAFETY * np.hstack([limits["v"][None, :] * scale[seg][:, None],
                                             np.full((m, 1), limits["lin_v"]), np.full((m, 1), limits["yaw_v"])])
            with np.errstate(divide="ignore"):
                cap = np.min(np.where(np.abs(d) > 1e-9, (vlim / np.abs(d)) ** 2, np.inf), axis=1)
            if extra is not None:
                c2, d2, a2, x2 = extra(at)
                c, d, a, cap = np.hstack([c, c2]), np.hstack([d, d2]), np.hstack([a, a2 * SAFETY]), np.minimum(cap, x2)
            sides.append((c, d, a, cap))
        xmax = np.full(m + 1, 1e6)
        xmax[:-1], xmax[1:] = np.minimum(xmax[:-1], sides[0][3]), np.minimum(xmax[1:], sides[1][3])
        x = _reach(sides[0][0], sides[0][1], sides[1][0], sides[1][1], np.minimum(sides[0][2], sides[1][2]), xmax, step)
        seg = F.segment(np.clip(s, None, F.S[i1] - 1e-9))
        if np.any(x[1:-1] <= 1e-10):
            j = int(np.argmin(x[1:-1])) + 1
            raise ValueError(f"the motion cannot pass s = {s[j]:.4f} (on the way to {F.names[int(seg[j]) + 1]}) without "
                             "a stop: a corner there is not rounded")
        out.append({"from": i0, "to": i1, "sdot": np.round(np.sqrt(x), 6), "hold_s": float(stops.get(i1, 0.0))})
    return out


# ---- what the timed motion does -----------------------------------------------------------------------------------
def rates(t: np.ndarray, q: np.ndarray) -> dict:
    """Speeds and accelerations of a sampled motion (q: [n, D] in DOFS order, evenly sampled): per joint, and the
    chassis along its way and about its axis."""
    dt = float(t[1] - t[0])
    v = np.gradient(q, dt, axis=0)
    acc = np.gradient(v, dt, axis=0)
    return dict(v=v, a=acc, joint_v=np.abs(v[:, NB:]), joint_a=np.abs(acc[:, NB:]), lin_v=np.hypot(v[:, 0], v[:, 1]),
                lin_a=np.hypot(acc[:, 0], acc[:, 1]), yaw_v=np.abs(v[:, 2]), yaw_a=np.abs(acc[:, 2]))


PEAK_STEP = 0.002          # s between the samples the peaks of a motion are taken from
OVER = 1.002               # a peak counts as above its limit from this share of it on (the samples are finite differences)


def peaks(F: Flow) -> dict:
    """The highest speeds and accelerations of the timed motion F, from its postures every PEAK_STEP seconds: of the
    arm and head joints (joint_v), of the body joints (body_v), of any joint (joint_a), and of the chassis along
    its way and about its axis. The keys are those of a plan's timing.flow.limits."""
    t = np.arange(0.0, F.duration + PEAK_STEP, PEAK_STEP)
    r = rates(t, F.at_s(F.s_at(t))[0])
    body = np.array([j in ik.BODY for j in DOFS[NB:]])
    return dict(joint_v=float(r["joint_v"][:, ~body].max()), body_v=float(r["joint_v"][:, body].max()), joint_a=float(r["joint_a"].max()),
                lin_v=float(r["lin_v"].max()), lin_a=float(r["lin_a"].max()), yaw_v=float(r["yaw_v"].max()), yaw_a=float(r["yaw_a"].max()))


def above(reached: dict, limits: dict) -> dict:
    """The peaks that are above their limits (by more than the samples can be off): name -> peak."""
    return {k: round(v, 4) for k, v in reached.items() if v > limits[k] * OVER + 1e-6}


def halts(t: np.ndarray, q: np.ndarray, share: float = HALT_SHARE, longer_than: float = HALT_S) -> list[dict]:
    """The moments at which the eye sees a halt: every joint slower than `share` of the fastest joint speed of the
    motion, the chassis slower than that share of its own peak along its way and about its axis, for longer than
    `longer_than` seconds. (t start, t end) of each, in the order of time."""
    r = rates(t, q)
    slow = np.ones(len(t), bool)
    for speed in (np.max(r["joint_v"], axis=1), r["lin_v"], r["yaw_v"]):
        peak = float(np.max(speed))
        if peak > 1e-6:
            slow &= speed < share * peak
    out, i = [], 0
    while i < len(t):
        if not slow[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(t) and slow[j + 1]:
            j += 1
        if t[j] - t[i] > longer_than:
            out.append(dict(t_start_s=round(float(t[i]), 2), t_end_s=round(float(t[j]), 2), s=round(float(t[j] - t[i]), 2)))
        i = j + 1
    return out
