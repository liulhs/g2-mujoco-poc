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
no true distance is under its floor; the least one is reported with the move.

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
GRID = 11                  # chassis x arm progress samples per axis of a move with the chassis driving
FD = 1e-4                  # rad, finite-difference step
JOINT_CAP = 0.05           # rad: no joint may be farther off the line than this, whatever the rows say
ALL_CAP = 0.03             # rad: nor all joints at once farther than this (a uniform share in the cap row)
MAX_ROWS = 12              # rows kept per move (others are merged into them, which only tightens)
POSE_ERRORS = ((0.03, 2.0), (0.02, 1.0), (0.015, 1.0))    # m, deg: accepted chassis pose error, tried in this order
STEADY_ALL, STEADY_ONE = 0.003, 0.005     # rad: a healthy robot may show this much steady error on every joint / on one
STEADY_SHARE = 0.6         # of the bound: what that steady error may use (the runner aborts at 0.8)
TIGHTEN = 1.1              # factor on the rows per round when a true distance is under its floor
ROUNDS = 12


def _dofs(rig: Rig) -> np.ndarray:
    m = rig.model
    return np.array([m.jnt_dofadr[m.joint(n).id] for n in JOINTS])


def pose_offsets(pose_error: tuple[float, float]) -> list[tuple[float, float, float]]:
    """(dx, dy, dyaw) on the edge of the accepted pose error: 8 directions x (-, 0, +) heading."""
    r, yaw = pose_error[0], math.radians(pose_error[1])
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
    for sb in np.linspace(0.0, 1.0, GRID):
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
    """Rows of the move (weights, sign of each gradient) with where each came from: (posture index, chassis
    offset, what, distance, floor); the postures; the cap row."""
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
            w = np.abs(g) / room if room > 1e-6 else np.full(len(JOINTS), np.inf)
            if np.all(w <= cap):                    # the cap row covers it
                continue
            W.append(w)
            S.append(np.sign(g).astype(np.int8))
            meta.append((len(qs) - 1, off, what, dist, floor))
    return (np.array(W).reshape(-1, len(JOINTS)), np.array(S, np.int8).reshape(-1, len(JOINTS)), meta, qs, cap)


def _score(W: np.ndarray) -> np.ndarray:
    """What a healthy robot's steady error uses of each row."""
    return np.maximum(W.sum(axis=1) * STEADY_ALL, W.max(axis=1) * STEADY_ONE) if len(W) else np.zeros(0)


def _condense(W: np.ndarray, cap: np.ndarray, top: int = 60) -> np.ndarray:
    """All rows of a move as a few: the `top` heaviest as they are, the others merged by the joint they weigh
    most (the larger weight of each joint: covers every merged row), then reduce_rows."""
    if not len(W):
        return cap[None, :]
    order = np.argsort(-_score(W), kind="stable")
    head, rest = W[order[:top]], W[order[top:]]
    merged = [rest[rest.argmax(axis=1) == k].max(axis=0) for k in range(W.shape[1]) if np.any(rest.argmax(axis=1) == k)]
    return reduce_rows(np.vstack([head, *merged, cap]))


def bound(rig: Rig, qa: dict, qb: dict, ctx: Ctx, combo: bool = False, pose_error: tuple[float, float] = POSE_ERRORS[0]) -> dict:
    """The rows of the move qa -> qb for an accepted chassis pose error (m, deg), tightened until the true
    distances on the bound keep their floors. Keys: rows (array, or None when blocked), blocked (a pair under its
    floor already on the line), least (true distance at the bound: distance, floor, pair, chassis), limited_by,
    tightened (factor)."""
    W, S, meta, qs, cap = _collect(rig, qa, qb, ctx, combo, pose_error)
    bad = np.flatnonzero(~np.all(np.isfinite(W), axis=1)) if len(W) else []
    if len(bad):
        _, off, what, dist, floor = meta[int(bad[0])]
        text = f"{what} at {dist * 1e3:.0f} mm with the chassis {_where(off)} (floor {floor * 1e3:.0f} mm)"
        return dict(rows=None, blocked=text, least=None, limited_by=text, tightened=None, by_pose=off is not None)
    base_rows = _condense(W, cap)
    tight, seen = [], set()                          # the rows that bind, one per pair and chassis offset
    for i in np.argsort(-_score(W), kind="stable"):
        key = (meta[i][2], meta[i][1])
        if key not in seen:
            seen.add(key)
            tight.append(int(i))
        if len(tight) == 6:
            break
    factor, least = 1.0, None
    for _ in range(ROUNDS):
        scaled, least, ok = base_rows * factor, None, True
        for i in tight:
            qi, off, what, _, floor = meta[i]
            base = shifted(qs[qi], off) if off is not None else qs[qi]
            w = W[i] * factor
            live = w > 1e-9
            trials = [np.where(live, 1.0, 0.0), np.where(live, 1.0 / np.maximum(w, 1e-9), 0.0)]      # even, even loss
            for k in np.argsort(-w)[:5]:
                one = np.zeros(len(JOINTS))
                one[k] = 1.0
                trials.append(one)
            for t in trials:
                e = -S[i] * t / measure(scaled, t)                   # on the bound, toward the pair
                rig.set({**base, **{n: base[n] + float(e[k]) for k, n in enumerate(JOINTS)}})
                for grp, (dist, req, pair) in rig._margins(ctx, CUTOFF).items():
                    if grp not in ("env", "self", "scoops", "plane", "floor"):
                        continue
                    fl = FLOOR_POSE if (off is not None and grp == "env") else KEEP * req
                    if least is None or dist - fl < least[0] - least[1]:
                        least = (float(dist), float(fl), pair, _where(off))
                    ok &= dist >= fl
        if ok:
            break
        factor *= TIGHTEN
    else:
        return dict(rows=None, blocked="the true distances stay under their floors however small the bound",
                    least=None, limited_by="", tightened=factor, by_pose=True)
    top = meta[tight[0]] if tight else None
    return dict(rows=base_rows * factor, blocked=None, tightened=round(factor, 3),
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
                limited_by=worst["limited_by"], tightened=max(b["tightened"] for b in bounds), by_pose=worst["by_pose"])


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
                limited_by=b["limited_by"], least_true_distance=b["least"], tightened=b["tightened"], **(extra or {}))


def describe() -> dict:
    """The plan's `sync` block: what the per-move numbers mean."""
    return dict(version=2, joints=JOINTS, joint_cap_rad=JOINT_CAP, all_joints_cap_rad=ALL_CAP, keep_fraction=KEEP, floor_with_pose_error_m=FLOOR_POSE, cutoff_m=CUTOFF,
                steady_error_rad=dict(every_joint=STEADY_ALL, one_joint=STEADY_ONE, share=STEADY_SHARE),
                note="per move (segments[].sync.rows, one weight per joint in the order of `joints`): the joints are "
                     "inside the bound while sum(w_i * |deviation_i|) <= 1 for every row and no joint is more than joint_cap_rad off. Inside it no pair of parts is "
                     "nearer than keep_fraction of its requirement with the chassis on its mark, and nothing of the "
                     "robot is nearer than floor_with_pose_error_m to the workcell with the chassis anywhere inside "
                     "pose_error. The plan is safe only when driven in step within these bounds (gdk/run_scoop_gdk.py).")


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
            b = merge([bound(r, qa, qb, ctx_for(r), combo, pe) for r in rigs])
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
