"""How far the joints may leave the in-step line of a planned move before a clearance is used up.

The planner checks an arm move with all joints in step (and at one common speed). The robot runner
(gdk/run_scoop_gdk.py) drives the in-step line as dense waypoints and compares the measured joints with that
line. This module gives it the bound of each move, from the collision model, as ROWS of weights:

    the joints are inside the bound while, for every row w:   sum over the joints of w_i * |e_i|  <=  1

(e_i: how far joint i is off the line, rad; w_i in 1/rad). A row is one near pair of parts at one posture of the
move: w_i = |d distance / d joint i| / (distance - floor). So a deviation inside the bound brings no measured
pair under its floor, to first order, and a joint counts only by what it does to the pairs that are near: a
wrist joint far from everything may be far off, the joint that swings a scoop past a wall may not.

Floors:
- with the chassis on its planned stop: KEEP (half) of the pair's own required distance, every pair;
- with the chassis anywhere inside the ACCEPTED pose error of that stop (pose_error: m and deg; taken at 8
  directions x 3 headings on its edge): FLOOR_POSE (10 mm), robot to workcell pairs. Pairs between the robot's own
  parts do not move with the chassis and keep the first floor.
One more row covers the pairs that are farther than CUTOFF and not measured: each joint weighted by the longest
lever it has on any part it carries (cap_row).

The rows are first order. bound() therefore measures the TRUE distances with the joints on the bound in the
worst directions (and the chassis at the pose error that made the row) and tightens the rows of the move until
no true distance is under its floor; the least one is reported with the move. The worst directions come from
the gradients on the line, and 50 mrad off it the gradients have turned: so from the worst deviation of every
tested pair, and from the deviations of a round that came nearest a floor, the search walks on, each time to the
corner of the bound that the gradient AT the deviated posture points to (_walk), until no corner is nearer. A
pair that was once found under its floor stays under test however heavy its row has become: its row was wrong
once, so what the row says of it is not taken as true again.

What is guaranteed is the floors, not the rows: a cut makes one row heavier, the rows are then merged down
differently, and the bound of a move can come out wider in some direction than it was before a stricter search.

The bail plane (when the move has one) and a raised bin bottom are rows too, with gradients by finite
difference, chassis on its mark. Not covered: the product rules (camera and arm links above the product: no
collision), the torso tilt and the coupled joint limits. The pitch of a loaded scoop and the height of the lip
are not bounded either; at_bound gives how far each can go at the bound, for the runner's dry run.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np
from scipy.optimize import linprog

import ik
from scoop_skill import Ctx, Rig

JOINTS = ik.BODY + ik.HEAD + ik.ARM_L + ik.ARM_R      # what the runner commands and measures, in its order
KEEP = 0.5                 # chassis on its mark: share of each pair's required distance a deviation may not use
FLOOR_POSE = 0.010         # m, chassis anywhere in the accepted pose error: least distance robot to workcell
CUTOFF = 0.30              # m, pairs farther apart than this are not measured (the cap row stands for them)
STEP = 0.02                # rad of the largest joint motion between sampled postures
BASE_STEP = 0.03           # m or rad of the chassis between sampled postures of a move with the chassis driving
GRID = 11                  # chassis x arm progress samples per axis of a move with the chassis driving
FD = 1e-4                  # rad, finite-difference step
JOINT_CAP = 0.05           # rad: no joint may be farther off the line than this, whatever the rows say
ALL_CAP = 0.03             # rad: nor all joints at once farther than this (a uniform share in the cap row)
MAX_ROWS = 12              # rows kept per move (others are merged into them, which only tightens)
POSE_ERRORS = ((0.03, 2.0), (0.02, 1.0), (0.015, 1.0))    # m, deg: accepted chassis pose error, tried in this order
STEADY_ALL, STEADY_ONE = 0.003, 0.005     # rad: a healthy robot may show this much steady error on every joint / on one
STEADY_SHARE = 0.6         # of the bound: what that steady error may use (the runner aborts at 0.8)
ABORT_SHARE = 0.8          # of the bound: where the runner aborts. A move whose steady error uses more cannot be driven
NEAR = 0.020               # m: a pair the bound can bring this near its floor (first order) is tested for true
PAD = 0.0005               # m over its floor that every tested true distance must keep
CLOSE = 0.006              # m: a pair this near its floor at its worst deviation is also tested joint by joint
RANDOM = 6                 # postures with random deviations per test round of a move
ROUNDS = 40                # test rounds of a move at most
DESCENTS = 4               # deviations of a test round (those nearest a floor, one per pair) walked on to a corner
PAIR_WALKS = True          # every tested pair is walked on from its worst deviation, on its mark and off it
DESCENT_STEPS = 8          # corners per walk at most
MOVED = 1e-3               # m per rad: a pair no joint moves more than this is not walked toward


def _dofs(rig: Rig) -> np.ndarray:
    m = rig.model
    return np.array([m.jnt_dofadr[m.joint(n).id] for n in JOINTS])


def pose_offsets(pose_error: tuple[float, float]) -> list[tuple[float, float, float]]:
    """(dx, dy, dyaw) around the accepted pose error: the 8 corners of the octagon that holds its circle x
    (-, 0, +) heading, so that a distance that changes evenly with the chassis is least at one of them."""
    r, yaw = pose_error[0] / math.cos(math.pi / 8), math.radians(pose_error[1])      # the octagon around the circle
    return [(r * math.cos(a), r * math.sin(a), y) for a in np.arange(8) * math.pi / 4 for y in (-yaw, 0.0, yaw)]


def shifted(q: dict, off: tuple[float, float, float]) -> dict:
    return {**q, "base_x": q["base_x"] + off[0], "base_y": q["base_y"] + off[1], "base_yaw": q["base_yaw"] + off[2]}


def sensitivities(rig: Rig, ctx: Ctx, groups: tuple[str, ...] = ("env", "self", "hand")) -> list[tuple]:
    """(distance, required, gradient by JOINTS, what) of every pair nearer than CUTOFF in the rig's posture."""
    m, d, chk = rig.model, rig.data, rig.chk
    dofs = _dofs(rig)
    relax = ik.dig_relax(rig.rules.floor) if ctx.dig else None
    out = []
    fromto, ja, jb = np.zeros(6), np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for group in groups:
        pa, lim, _ = chk._group(group, relax if group == "env" else None)
        if not len(pa):
            continue
        gap = (np.linalg.norm(d.geom_xpos[pa[:, 0]] - d.geom_xpos[pa[:, 1]], axis=1)
               - m.geom_rbound[pa[:, 0]] - m.geom_rbound[pa[:, 1]])
        for i in np.flatnonzero(gap < CUTOFF):
            a, b = int(pa[i, 0]), int(pa[i, 1])
            dist = mujoco.mj_geomDistance(m, d, a, b, CUTOFF, fromto)
            if dist >= CUTOFF:
                continue
            if abs(dist) < 1e-9:                    # touching: no direction to take a gradient along
                out.append((0.0, float(lim[i]), np.full(len(JOINTS), np.inf), chk.pair_names((a, b))))
                continue
            n = (fromto[3:] - fromto[:3]) / dist
            mujoco.mj_jac(m, d, ja, None, fromto[:3], int(m.geom_bodyid[a]))
            mujoco.mj_jac(m, d, jb, None, fromto[3:], int(m.geom_bodyid[b]))
            out.append((float(dist), float(lim[i]), (n @ (jb - ja))[dofs], chk.pair_names((a, b))))
    return out


def _scalar_rules(rig: Rig, ctx: Ctx) -> list[tuple[str, float, object]]:
    """(what, required, function of the rig's posture) of the rules that are not pairs of geoms."""
    rules = []
    if ctx.plane is not None:
        rules.append(("robot to the bail plane", rig.rules.env, lambda: -rig.beyond_plane(ctx.plane)))
    if rig.bin_bottom is not None:
        tools = rig.tool["r"] + rig.tool["l"]
        rules.append(("scoop above the raised bin bottom", rig.rules.floor,
                      lambda: rig.low_point(tools) - rig.bin_bottom))
    return rules


def _fd(rig: Rig, q: dict, fn) -> np.ndarray:
    g = np.zeros(len(JOINTS))
    for k, n in enumerate(JOINTS):
        rig.set({**q, n: q[n] + FD})
        hi = float(fn())
        rig.set({**q, n: q[n] - FD})
        g[k] = (hi - float(fn())) / (2 * FD)
    rig.set(q)
    return g


def _scalar_sensitivities(rig: Rig, q: dict, ctx: Ctx) -> list[tuple]:
    out = []
    for what, req, fn in _scalar_rules(rig, ctx):
        rig.set(q)
        d0 = float(fn())
        if d0 < CUTOFF:
            out.append((d0, float(req), _fd(rig, q, fn), what))
    rig.set(q)
    return out


def cap_row(rig: Rig) -> np.ndarray:
    """The row for what is not measured (pairs beyond CUTOFF): joint i can move a part it carries by at most its
    lever (joint to the farthest point of any geom it carries, by bounding spheres) per radian, and a pair needs
    CUTOFF less its floor to matter. For the rig's present posture."""
    m, d = rig.model, rig.data
    if not hasattr(rig, "_carried"):
        rig._carried = {}
        for n in JOINTS:
            root = int(m.jnt_bodyid[m.joint(n).id])
            bodies = {b for b in range(m.nbody) if _under(m, b, root)}
            rig._carried[n] = np.array([g for g in rig.chk.robot_geoms if int(m.geom_bodyid[g]) in bodies], int)
    room = CUTOFF - KEEP * rig.rules.env
    row = np.zeros(len(JOINTS))
    for k, n in enumerate(JOINTS):
        g = rig._carried[n]
        if len(g):
            anchor = d.xanchor[m.joint(n).id]
            row[k] = float(np.max(np.linalg.norm(d.geom_xpos[g] - anchor, axis=1) + m.geom_rbound[g])) / room
    return np.maximum(row, 1.0 / (len(JOINTS) * ALL_CAP))


def _under(m, body: int, root: int) -> bool:
    while body > 0:
        if body == root:
            return True
        body = int(m.body_parentid[body])
    return False


def postures(qa: dict, qb: dict, combo: bool):
    """Postures of the move qa -> qb with the arm joints in step; with the arms moving while the chassis drives
    (combo), every pair of chassis and arm progress (their relative timing is free, as the planner checked)."""
    keys = [k for k in qa if k in qb]
    a, b = np.array([qa[k] for k in keys]), np.array([qb[k] for k in keys])
    base = np.array([k in ik.BASE for k in keys])
    far = float(np.max(np.abs((b - a)[~base]))) if (~base).any() else 0.0
    travel = float(np.max(np.abs((b - a)[base]))) if base.any() else 0.0      # m or rad of the chassis
    if not combo:
        for s in np.linspace(0.0, 1.0, int(np.clip(np.ceil(max(far, travel) / STEP) + 1, 3, 121))):
            yield dict(zip(keys, a + s * (b - a)))
        return
    for sb in np.linspace(0.0, 1.0, int(np.clip(np.ceil(travel / BASE_STEP) + 1, GRID, 4 * GRID))):
        for sa in np.linspace(0.0, 1.0, int(np.clip(np.ceil(far / STEP) + 1, GRID, 2 * GRID))):
            yield dict(zip(keys, a + np.where(base, sb, sa) * (b - a)))


# ---- rows ----------------------------------------------------------------------------------------------------------
def measure(rows: np.ndarray, e: np.ndarray) -> float:
    """The largest row sum of a deviation e (and its largest joint against JOINT_CAP): 1 on the bound."""
    e = np.abs(e)
    return float(max(np.max(rows @ e), np.max(e) / JOINT_CAP))


def steady(rows: np.ndarray) -> dict:
    """Share of the bound used by a steady error of STEADY_ALL on every joint, and of STEADY_ONE on the worst one."""
    return dict(all_joints=round(float(max(np.max(rows.sum(axis=1)) * STEADY_ALL, STEADY_ALL / JOINT_CAP)), 3),
                one_joint=round(float(max(np.max(rows) * STEADY_ONE, STEADY_ONE / JOINT_CAP)), 3))


def reduce_rows(rows: np.ndarray, keep: int = MAX_ROWS) -> np.ndarray:
    """Drop rows another row covers; merge the rest down to `keep` rows (a merged row is the larger weight of
    each joint: it covers both, so the bound only gets tighter)."""
    rows = rows[np.argsort(-rows.sum(axis=1), kind="stable")]
    kept: list[np.ndarray] = []
    for w in rows:
        if any(np.all(k >= w - 1e-12) for k in kept):
            continue
        kept.append(w.copy())
    while len(kept) > keep:
        w = kept.pop()                              # the lightest row goes into the row it enlarges least
        i = int(np.argmin([np.sum(np.maximum(k, w) - k) for k in kept]))
        kept[i] = np.maximum(kept[i], w)
    return np.array(kept)


def _collect(rig: Rig, qa: dict, qb: dict, ctx: Ctx, combo: bool, pose_error: tuple[float, float]):
    """Every near pair of the move as a row (weights, sign of each gradient) with where it came from: (posture
    index, chassis offset, what, distance, floor); the postures; the cap row."""
    W, S, meta, qs = [], [], [], []
    cap = np.zeros(len(JOINTS))
    offsets = pose_offsets(pose_error)
    for q in postures(qa, qb, combo):
        qs.append(dict(q))
        rig.set(q)
        cap = np.maximum(cap, cap_row(rig))
        found = [(None, s, KEEP * s[1]) for s in sensitivities(rig, ctx) + _scalar_sensitivities(rig, q, ctx)]
        for off in offsets:
            rig.set(shifted(q, off))
            found += [(off, s, FLOOR_POSE) for s in sensitivities(rig, ctx, ("env",))]
        for off, (dist, req, g, what), floor in found:
            room = dist - floor
            if room > NEAR and np.all(np.abs(g) <= cap * (room - NEAR)):
                continue                            # the cap row keeps it NEAR and more above its floor
            W.append(np.abs(g) / room if room > 1e-6 else np.full(len(JOINTS), np.inf))
            S.append(np.sign(g).astype(np.int8))
            meta.append((len(qs) - 1, off, what, dist, floor))
    return (np.array(W).reshape(-1, len(JOINTS)), np.array(S, np.int8).reshape(-1, len(JOINTS)), meta, qs, cap)


def _score(W: np.ndarray) -> np.ndarray:
    """What a healthy robot's steady error uses of each row."""
    return np.maximum(W.sum(axis=1) * STEADY_ALL, W.max(axis=1) * STEADY_ONE) if len(W) else np.zeros(0)


def _condense(W: np.ndarray, cap: np.ndarray, top: int = 60) -> np.ndarray:
    """All rows of a move as a few: the `top` heaviest as they are, the others merged by the joint they weigh
    most (the larger weight of each joint: covers every merged row), then reduce_rows."""
    W = W[~np.all(W <= cap, axis=1)] if len(W) else W
    if not len(W):
        return cap[None, :]
    order = np.argsort(-_score(W), kind="stable")
    head, rest = W[order[:top]], W[order[top:]]
    merged = [rest[rest.argmax(axis=1) == k].max(axis=0) for k in range(W.shape[1]) if np.any(rest.argmax(axis=1) == k)]
    return reduce_rows(np.vstack([head, *merged, cap]))


def _use_limit(W: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """For each row of W an upper limit of what a deviation inside `rows` can use of it (cheap: per row of the
    bound the best single joint, the least over the rows)."""
    out = np.empty(len(W))
    for i in range(0, len(W), 4096):
        w = W[i:i + 4096, None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(w > 1e-12, w / np.maximum(rows[None, :, :], 1e-300), 0.0)
        out[i:i + 4096] = np.minimum(ratio.max(axis=2).min(axis=1), (W[i:i + 4096] * JOINT_CAP).sum(axis=1))
    return out


def _corner(w: np.ndarray, rows: np.ndarray):
    """(u, use): the |deviation| inside the bound that uses the most of the row w, and how much (a small linear
    programme; None when it fails)."""
    res = linprog(-w, A_ub=rows, b_ub=np.ones(len(rows)), bounds=[(0.0, JOINT_CAP)] * len(w), method="highs")
    return (res.x, float(-res.fun)) if res.success else (None, None)


def _floors(rig: Rig, ctx: Ctx, off) -> dict:
    """group -> (true distance, floor, pair) in the rig's posture; off: the chassis offset it was set with."""
    out = {}
    for grp, (dist, req, pair) in rig._margins(ctx, CUTOFF).items():
        if grp in ("env", "self", "scoops", "plane", "floor"):
            out[grp] = (float(dist), FLOOR_POSE if (off is not None and grp == "env") else KEEP * req, pair)
    return out


def _at(q: dict, off, e) -> dict:
    """The posture q with the chassis `off` its mark and the joints e off the line."""
    base = shifted(q, off) if off is not None else q
    return {**base, **{n: base[n] + float(e[k]) for k, n in enumerate(JOINTS)}}


def _put(rig: Rig, q: dict, off, e) -> None:
    rig.set(_at(q, off, e))


def _pairs_at(rig: Rig, q: dict, ctx: Ctx, off) -> list[tuple]:
    """(distance, floor, gradient by JOINTS, what) of every near pair and scalar rule in posture q, each against
    the floor _floors gives its group; off: the chassis offset q was made with."""
    rig.set(q)
    out = []
    for group in ("env", "self", "hand"):
        fl = FLOOR_POSE if (off is not None and group == "env") else None
        out += [(d, KEEP * req if fl is None else fl, g, what) for d, req, g, what in sensitivities(rig, ctx, (group,))]
    out += [(d, KEEP * req, g, what) for d, req, g, what in _scalar_sensitivities(rig, q, ctx)]
    return out


def _between(qs: list, i: int, t: float) -> dict:
    j = min(i + 1, len(qs) - 1)
    return {k: qs[i][k] + t * (qs[j][k] - qs[i][k]) for k in qs[i]}


def _grid(qs: list, combo: bool) -> tuple[int, int]:
    """(chassis postures, arm postures) of the sampled move: postures() gives a move with the arms moving during
    a chassis leg as every pair of the two, arm progress running fastest; any other move as one row."""
    if not combo:
        return 1, len(qs)
    na = next((k for k in range(1, len(qs)) if any(qs[k][n] != qs[0][n] for n in ik.BASE if n in qs[0])), len(qs))
    return len(qs) // na, na


def _on_grid(qs: list, shape: tuple[int, int], place: tuple[float, float]) -> dict:
    """The posture at `place` = (chassis index, arm index) of the sampled move, either one between two samples."""
    nb, na = shape
    pb, pa = place
    ia = min(int(pa), na - 1)
    ja, ta = min(ia + 1, na - 1), pa - ia
    q = {k: qs[ia][k] + ta * (qs[ja][k] - qs[ia][k]) for k in qs[ia]}
    if nb > 1:
        ib = min(int(pb), nb - 1)
        jb, tb = min(ib + 1, nb - 1), pb - ib
        q.update({k: qs[ib * na][k] + tb * (qs[jb * na][k] - qs[ib * na][k]) for k in ik.BASE if k in q})
    return q


def _place(shape: tuple[int, int], qi: int, t: float) -> tuple[float, float]:
    """The grid place of _between(qs, qi, t) (at the end of a row of a chassis leg: the row's last posture)."""
    ib, ia = divmod(qi, shape[1])
    return float(ib), min(ia + t, shape[1] - 1.0)


def _samples(rows: np.ndarray, rng) -> list[np.ndarray]:
    """Deviations on the bound that no pair chose: all joints with random signs, a random split, two joints."""
    n = rows.shape[1]
    two = np.zeros(n)
    two[rng.choice(n, 2, replace=False)] = rng.choice([-1.0, 1.0], 2)
    T = [rng.choice([-1.0, 1.0], n), rng.dirichlet(np.ones(n) * 0.3) * rng.choice([-1.0, 1.0], n), two]
    return [t / measure(rows, t) for t in T]


def _walk(pairs, shape: tuple[int, int], place: tuple[float, float], off, e: np.ndarray, rows: np.ndarray,
          what: str | None = None):
    """From the deviation e at `place` of the sampled move (_on_grid), to the corner of the bound where a pair is
    nearest its floor. Each step takes the pair `what` (None, or once it is out of sight: the pair nearest its
    floor, of those a joint moves) at the DEVIATED posture, its gradient there, and the deviation inside the rows
    that takes the most from it by that gradient (a corner of the bound; also the point half way to it, on the
    bound), here and half a sample along the move either way (arm and chassis progress each, where the arms move
    during a chassis leg); it goes on from the nearest of them and ends when none is nearer.
    On a corner it still tries the neighbours along the move with the deviation it has.
    pairs(place, off, e) gives (distance, floor, gradient, what) of every near pair.

    None, or the first true distance found under its floor (by PAD), of any pair: ((distance, floor, what), place, e)."""
    nb, na = shape

    def live(found):
        return [v for v in found if not np.all(np.isfinite(v[2])) or np.max(np.abs(v[2])) > MOVED]

    def aim(found):
        mine = [v for v in found if v[3] == what] if what is not None else []
        return min(mine or live(found), key=lambda v: v[0] - v[1], default=None)

    def under(found):
        v = min(live(found), key=lambda v: v[0] - v[1], default=None)
        return v if v is not None and v[0] < v[1] + PAD else None

    found = pairs(place, off, e)
    for _ in range(DESCENT_STEPS):
        bad = under(found)
        if bad is not None:
            return (bad[0], bad[1], bad[3]), place, e
        now = aim(found)
        if now is None or not np.all(np.isfinite(now[2])):
            return None
        u, _use = _corner(np.abs(now[2]), rows)
        if u is None:
            return None
        corner = -np.sign(now[2]) * u
        half = 0.5 * (e + corner)
        pb, pa = place
        along = [place] + [(pb, p) for p in (pa - 0.5, pa + 0.5) if 0.0 <= p <= na - 1]
        along += [(p, pa) for p in (pb - 0.5, pb + 0.5) if nb > 1 and 0.0 <= p <= nb - 1]
        best = None
        tried = []
        for cand in (corner, half / max(measure(rows, half), 1e-12)):
            if any(np.allclose(cand, c, atol=1e-7) for c in tried):
                continue
            tried.append(cand)
            for pl in along:
                if pl == place and np.allclose(cand, e, atol=1e-7):
                    continue                         # where the walk stands; its neighbours along the move still count
                got = pairs(pl, off, cand)
                bad = under(got)
                if bad is not None:
                    return (bad[0], bad[1], bad[3]), pl, cand
                v = aim(got)
                if v is not None and (best is None or v[0] - v[1] < best[0][0] - best[0][1]):
                    best = (v, pl, cand, got)
        if best is None or best[0][0] - best[0][1] >= now[0] - now[1] - 1e-6:
            return None
        _v, place, e, found = best
    bad = under(found)
    return ((bad[0], bad[1], bad[3]), place, e) if bad is not None else None


def bound(rig: Rig, qa: dict, qb: dict, ctx: Ctx, combo: bool = False, pose_error: tuple[float, float] = POSE_ERRORS[0]) -> dict:
    """The rows of the move qa -> qb for an accepted chassis pose error (m, deg), tightened until the TRUE
    distances with the joints on the bound keep their floors.

    Every pair that the bound can bring within NEAR of its floor (to first order), at every chassis offset, is
    tested: at the two postures of the move where it comes nearest, with the joint deviation inside the rows that
    takes the most from it (_corner), also half a step along the move. A true distance under its floor makes that
    pair's row heavier and the test starts again. Then random deviations on the bound (all joints, a random
    split, two joints) at postures between the sampled ones and chassis offsets between the corners; a miss
    there makes every row heavier. Walks to the corners of the bound (_walk) start from the worst deviation of
    every pair tested (on its mark and off it, aimed at that pair) and from the DESCENTS deviations of the round
    that came nearest a floor (one per pair); a true distance under its floor there is cut off like the first
    kind, and the test starts again. A pair once found under its floor is tested in every later round, whatever
    its row then says.

    Keys: rows (array, or None when blocked), blocked (a pair under its floor already on the line), least (the
    least true distance found on the bound: distance, floor, pair, chassis), limited_by, tightened (the largest
    factor on a row), tests (true distances measured)."""
    W, S, meta, qs, cap = _collect(rig, qa, qb, ctx, combo, pose_error)
    bad = np.flatnonzero(~np.all(np.isfinite(W), axis=1)) if len(W) else []
    if len(bad):
        _, off, what, dist, floor = meta[int(bad[0])]
        text = f"{what} at {dist * 1e3:.0f} mm with the chassis {_where(off)} (floor {floor * 1e3:.0f} mm)"
        return dict(rows=None, blocked=text, least=None, limited_by=text, tightened=None, by_pose=off is not None, tests=0)
    room = np.array([m[3] - m[4] for m in meta])
    f = np.ones(len(W))                              # factor on each pair's row
    rng = np.random.default_rng(len(W) + 7919 * len(qs))
    yaw = math.radians(pose_error[1])
    tests, least, start, more = 0, None, {}, []      # more: rows added to cut a deviation another row let through
    seen: dict = {}                                  # (pair, chassis off or on its mark) -> its nearest deviation of the round
    shape = _grid(qs, combo)
    names = sorted({m[2] for m in meta})
    name_id = np.array([names.index(m[2]) for m in meta], int) if len(W) else np.zeros(0, int)
    hot = np.zeros(len(names), bool)                 # pairs found under a floor in this search: tested every round

    def note(q, off, e, at=None):
        """The true distances at posture q with deviation e; at = (posture index, share of the step to the next
        one) when q is _between them: the deviation is then kept as a start for _walk."""
        nonlocal tests, least
        tests += 1
        _put(rig, q, off, e)
        got = _floors(rig, ctx, off)
        for dist, fl, pair in got.values():
            if least is None or dist - fl < least[0] - least[1]:
                least = (dist, fl, pair, _where(off))
            key = (pair, off is None)
            if at is not None and pair and (key not in seen or dist - fl < seen[key][0]):
                seen[key] = (dist - fl, _place(shape, *at), off, e)
        return got

    def pairs(place, off, e):
        nonlocal tests, least
        tests += 1
        found = _pairs_at(rig, _at(_on_grid(qs, shape, place), off, e), ctx, off)
        for dist, fl, _g, what in found:
            if least is None or dist - fl < least[0] - least[1]:
                least = (dist, fl, what, _where(off))
        return found

    def cut_off(i, e, rows, worst) -> None:
        """Make the bound exclude the deviation e, which must shrink to `worst` of itself: by the row of pair i
        (None: the pair has no row), or by the row that holds e now, whichever costs a healthy robot less."""
        cut = 1.03 / max(worst, 0.5)
        held = rows[int(np.argmax(rows @ np.abs(e)))] * cut
        if i is not None:
            use = float((W[i] * f[i]) @ np.abs(e))
            grow = min(cut / max(use, 0.05), 4.0)
            if use > 0.95 or _score((W[i] * f[i] * grow)[None])[0] <= _score(held[None])[0]:
                f[i] *= grow
                return
        more.append(held)

    def walked(place, off, e, rows, what=None) -> bool:
        """Walk on from e; True when a pair came under its floor and the bound was cut for it."""
        under = _walk(pairs, shape, place, off, e, rows, what)
        if under is None:
            return False
        (dist, fl, name), place, e = under
        d0 = max(next((d_ for d_, _fl, _g, w_ in pairs(place, off, np.zeros(len(JOINTS))) if w_ == name), CUTOFF),
                 fl + PAD + 1e-4, dist + 1e-6)
        own = [i for i, m in enumerate(meta) if m[2] == name and m[1] == off]
        cut_off(max(own, key=lambda i: float((W[i] * f[i]) @ np.abs(e))) if own else None, e, rows,
                (d0 - fl - PAD) / (d0 - dist))
        if name in names:
            hot[names.index(name)] = True
        return True

    for _ in range(ROUNDS):
        rows = _condense(np.vstack([W * f[:, None], *[m[None] for m in more]]), cap) if len(W) else cap[None, :]
        least, missed = None, 0
        seen.clear()
        # every pair and chassis offset that can come within NEAR of its floor: its two nearest postures
        pick: dict = {}
        by_room: dict = {}
        if len(W):
            for i in np.flatnonzero((room * (1.0 - _use_limit(W, rows)) < NEAR) | hot[name_id]):
                u, use = _corner(W[i], rows)
                if u is None:
                    u, use = np.minimum(1.0 / np.maximum(rows.max(axis=0), 1e-9), JOINT_CAP) * (W[i] > 0), 1.0
                    u = u / measure(rows, u)
                left = room[i] * (1.0 - use)
                if left < NEAR or hot[name_id[i]]:
                    if (meta[i][2], meta[i][1]) not in by_room or room[i] < by_room[(meta[i][2], meta[i][1])][0]:
                        by_room[(meta[i][2], meta[i][1])] = (float(room[i]), int(i), u)
                    best = pick.setdefault((meta[i][2], meta[i][1]), [])
                    best.append((left, int(i), u))
                    best.sort(key=lambda v: v[0])
                    del best[2:]
        for best in pick.values():
            for _left, i, u in best:
                qi, off, _what, _dist, _floor = meta[i]
                key = (qi, off)
                if key not in start:
                    start[key] = note(qs[qi], off, np.zeros(len(JOINTS)))
                trials, spare, grow, first = [-S[i] * u], 9.0, 1.0, True
                while trials:
                    e = trials.pop(0)
                    worst = 1.0
                    for t_ in (0.0, 0.5):
                        for grp, (dist, fl, _pair) in note(_between(qs, qi, t_), off, e, (qi, t_)).items():
                            spare = min(spare, dist - fl)
                            if dist < fl + PAD:
                                if _pair in names:
                                    hot[names.index(_pair)] = True
                                d0 = max(start[key][grp][0], fl + PAD + 1e-4)
                                worst = min(worst, (d0 - fl - PAD) / (d0 - dist))
                    if worst < 1.0:                  # the deviation must be cut down to `worst` of it
                        cut = 1.03 / max(worst, 0.5)
                        use = float((W[i] * f[i]) @ np.abs(e))
                        mine = W[i] * f[i] * min(cut / max(use, 0.05), 4.0)       # by this pair's own row, or
                        held = rows[int(np.argmax(rows @ np.abs(e)))] * cut      # by the row that holds it now:
                        if use > 0.95 or _score(mine[None])[0] <= _score(held[None])[0]:   # whichever costs less
                            grow = max(grow, min(cut / max(use, 0.05), 4.0))
                        else:
                            more.append(held)
                            missed += 1
                    if first and spare < CLOSE:      # near a floor at its corner: other deviations that use this
                        live = W[i] > 1e-9             # pair as much or nearly (the corner is one of several)
                        for _n in range(3):
                            u2, _use = _corner(W[i] * rng.uniform(0.8, 1.25, len(JOINTS)), rows)
                            if u2 is not None:
                                trials.append(-S[i] * u2)
                        t = -S[i] * live
                        trials.append(t / measure(rows, t))
                        steep = [k for k in np.argsort(-W[i])[:4] if W[i][k] > 1e-9]
                        for n_, k in enumerate(steep):
                            for k2 in [None, *steep[n_ + 1:]]:
                                t = np.zeros(len(JOINTS))
                                t[k] = -S[i][k]
                                if k2 is not None:
                                    t[k2] = -S[i][k2]
                                trials.append(t / measure(rows, t))
                    first = False
                if grow > 1.0:
                    f[i] *= grow
                    missed += 1
        if missed:
            continue
        # every tested pair, on its mark and off it: from its worst deviation on to the corners of the bound
        if PAIR_WALKS:
            first_of: dict = {}                    # per pair, on its mark / off it: where the rows leave it least,
            for key_, best in pick.items():          # and where it is nearest on the line
                for kind, (v, i, u) in (("left", best[0]), ("room", by_room[key_])):
                    key = (meta[i][2], meta[i][1] is None, kind)
                    if key not in first_of or v < first_of[key][0]:
                        first_of[key] = (v, i, u)
            for i, u in {i: u for _v, i, u in first_of.values()}.items():
                missed += walked(_place(shape, meta[i][0], 0.0), meta[i][1], -S[i] * u, rows, meta[i][2])
            if missed:
                continue
        # what no pair chose: random deviations, postures between the sampled ones, chassis between the corners
        for _n in range(RANDOM):
            qi, t_ = int(rng.integers(len(qs))), float(rng.random())
            q = _between(qs, qi, t_)
            a = rng.random() * 2 * math.pi
            for off in (None, (pose_error[0] * math.cos(a), pose_error[0] * math.sin(a), float(rng.choice([-yaw, 0.0, yaw, rng.uniform(-yaw, yaw)])))):
                for e in _samples(rows, rng):
                    missed += any(dist < fl + PAD for dist, fl, _pair in note(q, off, e, (qi, t_)).values())
        if missed:
            f *= 1.05
            continue
        # the deviations that came nearest a floor, walked on to the corners of the bound
        for _spare, place, off, e in sorted(seen.values(), key=lambda v: v[0])[:DESCENTS]:
            if np.any(e):
                missed += walked(place, off, e, rows)
        if not missed:
            break
    else:
        return dict(rows=None, blocked="the true distances stay under their floors however small the bound",
                    least=None, limited_by="", tightened=round(float(f.max()), 3) if len(f) else None, by_pose=True, tests=tests)
    top = meta[int(np.argmax(_score(W * f[:, None])))] if len(W) else None
    return dict(rows=rows, blocked=None, tightened=round(float(f.max()), 3) if len(f) else 1.0, tests=tests,
                by_pose=top is not None and top[1] is not None,
                least=None if least is None else dict(distance_m=round(least[0], 4), floor_m=round(least[1], 4),
                                                      pair=least[2], chassis=least[3]),
                limited_by="" if top is None else f"{top[2]} at {top[3] * 1e3:.0f} mm with the chassis {_where(top[1])}")


def _where(off) -> str:
    if off is None:
        return "on its mark"
    return f"{math.hypot(off[0], off[1]) * 100:.1f} cm and {math.degrees(off[2]):+.0f} deg off"


def _most(h: np.ndarray, rows: np.ndarray) -> float:
    """The largest |h . e| over the bound: a small linear programme in u = |e| (each e_i takes the sign of h_i)."""
    h = np.abs(h)
    if not np.any(h > 1e-12):
        return 0.0
    res = linprog(-h, A_ub=rows, b_ub=np.ones(len(rows)), bounds=[(0.0, JOINT_CAP)] * len(h), method="highs")
    if res.success:
        return float(-res.fun)
    with np.errstate(divide="ignore", invalid="ignore"):          # an upper limit, should the solver fail
        per_row = np.max(np.where(h > 1e-12, h / np.maximum(rows, 1e-12), 0.0), axis=1)
    return float(min(np.min(per_row), h.sum() * JOINT_CAP))


def at_bound(rig: Rig, qa: dict, qb: dict, rows: np.ndarray) -> dict:
    """How far the pitch of a scoop (deg) and the height of a lip (m) can be off with the joints on the bound, to
    first order: the largest over both scoops and the start, middle and end of the move."""
    out = {"pitch_deg": 0.0, "lip_m": 0.0}
    keys = [k for k in qa if k in qb]
    for s in (0.0, 0.5, 1.0):
        q = {k: qa[k] + s * (qb[k] - qa[k]) for k in keys}
        for side in "rl":
            for key, fn in (("pitch_deg", lambda: rig.pitch_deg(side)), ("lip_m", lambda: rig.bowl(side)[0][2])):
                out[key] = max(out[key], _most(_fd(rig, q, fn), rows))
    return {k: round(v, 4) for k, v in out.items()}


def merge(bounds: list[dict]) -> dict:
    """One bound from the workcell variants (the jib post at either corner): all their rows."""
    bad = next((b for b in bounds if b["rows"] is None), None)
    if bad is not None:
        return bad
    least = min((b["least"] for b in bounds if b["least"]), key=lambda v: v["distance_m"] - v["floor_m"], default=None)
    worst = max(bounds, key=lambda b: max(b["rows"].sum(axis=1)))
    return dict(rows=reduce_rows(np.vstack([b["rows"] for b in bounds])), blocked=None, least=least,
                limited_by=worst["limited_by"], tightened=max(b["tightened"] for b in bounds), by_pose=worst["by_pose"],
                tests=sum(b.get("tests", 0) for b in bounds))


def as_plan(b: dict, pose_error: tuple[float, float], extra: dict | None = None) -> dict:
    """The `sync` entry of a plan segment."""
    out = dict(pose_error=dict(m=pose_error[0], deg=pose_error[1]), limited_by_the_pose_error=bool(b["by_pose"]))
    if b["rows"] is None:
        return dict(out, rows=None, blocked=b["blocked"])
    rows = np.ceil(b["rows"] * 1e3) / 1e3           # rounded up: never looser than computed
    st = steady(rows)
    return dict(out, rows=rows.tolist(), steady_error_share=st,
                allows_rad=dict(every_joint=round(float(min(1.0 / np.max(rows.sum(axis=1)), JOINT_CAP)), 5),
                                one_joint=round(float(min(1.0 / np.max(rows), JOINT_CAP)), 5)),
                limited_by=b["limited_by"], least_true_distance=b["least"], tightened=b["tightened"],
                true_distance_tests=int(b.get("tests", 0)), **(extra or {}))


def describe() -> dict:
    """The plan's `sync` block: what the per-move numbers mean."""
    return dict(version=2, joints=JOINTS, joint_cap_rad=JOINT_CAP, all_joints_cap_rad=ALL_CAP, keep_fraction=KEEP, floor_with_pose_error_m=FLOOR_POSE, cutoff_m=CUTOFF,
                steady_error_rad=dict(every_joint=STEADY_ALL, one_joint=STEADY_ONE, share=STEADY_SHARE),
                note="per move (segments[].sync.rows, one weight per joint in the order of `joints`): the joints are "
                     "inside the bound while sum(w_i * |deviation_i|) <= 1 for every row and no joint is more than joint_cap_rad off. Inside it no pair of parts is "
                     "nearer than keep_fraction of its requirement with the chassis on its mark, and nothing of the "
                     "robot is nearer than floor_with_pose_error_m to the workcell with the chassis anywhere inside "
                     "pose_error. Both hold for the true distances ON the bound: every pair the bound can bring near its "
                     "floor was measured at the joint deviation inside the rows that takes the most from it, at every "
                     "corner of the pose error, and its row made heavier until it held (least_true_distance, "
                     "true_distance_tests per move). The plan is safe only when driven in step within these bounds "
                     "(gdk/run_scoop_gdk.py).")


_MEMO: dict = {}


def bound_once(rig: Rig, qa: dict, qb: dict, ctx: Ctx, combo: bool, pose_error: tuple[float, float]) -> dict:
    """bound(), computed once per rig, move, rules and pose error: the planner asks for the bound of a chassis leg
    with moving arms before it takes the leg (steady_share), and plan_bounds asks again for the plan's moves.
    Of the rules of a move a bound reads the digging exemption and the bail plane, nothing else."""
    key = (id(rig), tuple(sorted(qa.items())), tuple(sorted(qb.items())), bool(ctx.dig), repr(ctx.plane), bool(combo), tuple(pose_error))
    if key not in _MEMO:
        _MEMO[key] = (rig, bound(rig, qa, qb, ctx, combo, pose_error))      # the rig is kept: its id stays its own
    return _MEMO[key][1]


def steady_share(rigs: list, qa: dict, qb: dict, ctx_for, combo: bool) -> float:
    """What a healthy robot's steady error uses of the bound of ONE move (the larger of every joint at STEADY_ALL
    and one joint at STEADY_ONE; inf when the move has no bound), at the accepted chassis pose error plan_bounds
    ends with for this move on its own: the largest, and the next smaller one while the move is too_tight because
    of the pose error. ctx_for(rig) gives the rules of the move in that workcell variant."""
    entry = None
    for pe in POSE_ERRORS:
        entry = as_plan(merge([bound_once(r, qa, qb, ctx_for(r), combo, pe) for r in rigs]), pe)
        if not (too_tight(entry) and entry["limited_by_the_pose_error"]):
            break
    return math.inf if entry.get("rows") is None else float(max(entry["steady_error_share"].values()))


def too_tight(entry: dict) -> bool:
    """Whether a segment's sync entry leaves a healthy robot's steady error no room (or no bound at all)."""
    return entry.get("rows") is None or max(entry["steady_error_share"].values()) > STEADY_SHARE


def plan_bounds(rigs: list, moves: list[tuple], log=print) -> tuple[list[dict], dict]:
    """The sync entry of every move of a plan, and the accepted pose error of every chassis stop.

    moves: (qa, qb, ctx_for(rig), kind, combo, extras) per segment; kind "arm" or "drive". A stop is a chassis pose.
    Every stop starts at the largest accepted pose error; a stop with a move that is too_tight because of the
    chassis pose error (its heaviest row is one with the chassis off its mark) gets the next smaller one, until
    nothing changes. A chassis leg is computed with the larger error of its two stops."""
    key = lambda q: (round(q["base_x"], 4), round(q["base_y"], 4), round(float(np.arctan2(np.sin(q["base_yaw"]), np.cos(q["base_yaw"]))), 4))   # noqa: E731
    level: dict = {}
    for qa, qb, *_ in moves:
        level.setdefault(key(qa), 0), level.setdefault(key(qb), 0)
    done: dict = {}
    entries: list = [None] * len(moves)
    while True:
        for i, (qa, qb, ctx_for, kind, combo, extras) in enumerate(moves):
            lv = level[key(qb)] if kind == "arm" else min(level[key(qa)], level[key(qb)])
            if done.get(i) == lv:
                continue
            pe = POSE_ERRORS[lv]
            b = merge([bound_once(r, qa, qb, ctx_for(r), combo, pe) for r in rigs])
            extra = dict(stop_pose_error=dict(zip(("m", "deg"), POSE_ERRORS[level[key(qb)]])))
            if b["rows"] is not None and extras:
                extra["at_bound"] = at_bound(rigs[0], qa, qb, np.ceil(b["rows"] * 1e3) / 1e3)
            entries[i], done[i] = as_plan(b, pe, extra), lv
        changed = False
        for i, (qa, qb, _, kind, *_r) in enumerate(moves):
            if not (too_tight(entries[i]) and entries[i]["limited_by_the_pose_error"]):
                continue
            ka, kb = key(qa), key(qb)
            low = [kb] if kind == "arm" else [k for k in {ka, kb} if level[k] == min(level[ka], level[kb])]
            for k in low:
                if level[k] < len(POSE_ERRORS) - 1 and done[i] == (level[kb] if kind == "arm" else min(level[ka], level[kb])):
                    level[k] += 1
                    changed = True
        if not changed:
            break
        log(f"      accepted chassis pose error made smaller at {sum(1 for v in level.values() if v)} stop(s); bounds again")
    for i, (qa, qb, *_r) in enumerate(moves):             # the stop's final error, also where the move was not redone
        entries[i]["stop_pose_error"] = dict(zip(("m", "deg"), POSE_ERRORS[level[key(qb)]]))
    return entries, {k: POSE_ERRORS[v] for k, v in level.items()}
