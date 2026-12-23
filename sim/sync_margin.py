"""How far the joints may leave the in-step line of a planned move before a clearance is used up.

The planner checks an arm move with all joints in step (and at one common speed). The robot runner
(gdk/run_scoop_gdk.py) drives the in-step line as dense waypoints and compares the measured joints with
that line. This module gives it the two numbers it needs per move, from the collision model:

    all_joints_rad   every commanded joint may be this far off the line, in any combination of signs
    one_joint_rad    the SUM of the joint deviations may be this large (so: one joint alone this far off)

Either bound is enough on its own. Both are first order: at each sampled posture of the line, for every
pair of geoms nearer than CUTOFF, the distance d and its gradient g by joint are taken from the witness
points of the distance query (d' = n . (J_b - J_a)). A deviation e changes d by g . e, at most
max|e| * sum|g| and at most sum|e| * max|g|. The deviation is allowed to use up the distance down to
KEEP of the pair's own requirement:

    all_joints_rad = min over postures and pairs of (d - KEEP * required) / sum|g|
    one_joint_rad  = min over postures and pairs of (d - KEEP * required) / max|g|

The bail plane (when the move has one) and a raised bin bottom are handled the same way, with gradients by
finite difference. Not covered: the product rules (camera and arm links above the product: no collision),
the pitch of a loaded scoop, the torso tilt and the coupled joint limits; and the chassis pose, which has
its own budget. verify() measures the true distances at the worst corner of the allowed deviation, to show
what the first-order numbers leave.
"""
from __future__ import annotations

import mujoco
import numpy as np

import ik
from scoop_skill import Ctx, Rig

JOINTS = ik.BODY + ik.HEAD + ik.ARM_L + ik.ARM_R      # what the runner commands and measures
KEEP = 0.5                 # share of each pair's required distance that a deviation may not use
CUTOFF = 0.30              # m, pairs farther apart than this are not measured
ALL_CAP = 0.03             # rad, the most all_joints_rad is ever reported as
ONE_CAP = 0.05             # rad, the same for one_joint_rad
# A pair beyond CUTOFF is not measured, so a cap is only right while (CUTOFF - KEEP * required) / gradient stays
# above it: up to sum|g| = 9 m/rad and max|g| = 5.5 m/rad. Where a measured gradient is larger, the cap of that
# move is lowered to match (_caps).
STEP = 0.02                # rad of the largest joint motion between sampled postures
GRID = 11                  # chassis x arm progress samples per axis of a move with the chassis driving
FD = 1e-4                  # rad, finite-difference step of the plane and floor gradients


def _dofs(rig: Rig) -> np.ndarray:
    m = rig.model
    return np.array([m.jnt_dofadr[m.joint(n).id] for n in JOINTS])


def sensitivities(rig: Rig, ctx: Ctx) -> list[tuple[float, float, np.ndarray, str]]:
    """(distance, required, gradient by JOINTS, what) of everything nearer than CUTOFF in the rig's posture."""
    m, d, chk = rig.model, rig.data, rig.chk
    dofs = _dofs(rig)
    relax = ik.dig_relax(rig.rules.floor) if ctx.dig else None
    out = []
    fromto, ja, jb = np.zeros(6), np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for group in ("env", "self", "hand"):
        pa, lim, _ = chk._group(group, relax if group == "env" else None)
        if not len(pa):
            continue
        gap = (np.linalg.norm(d.geom_xpos[pa[:, 0]] - d.geom_xpos[pa[:, 1]], axis=1)
               - m.geom_rbound[pa[:, 0]] - m.geom_rbound[pa[:, 1]])
        for i in np.flatnonzero(gap < CUTOFF):
            a, b = int(pa[i, 0]), int(pa[i, 1])
            dist = mujoco.mj_geomDistance(m, d, a, b, CUTOFF, fromto)
            if dist >= CUTOFF or abs(dist) < 1e-9:
                if dist < CUTOFF:                   # touching: no direction to take a gradient along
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


def _scalar_sensitivities(rig: Rig, q: dict, ctx: Ctx) -> list[tuple[float, float, np.ndarray, str]]:
    out = []
    for what, req, fn in _scalar_rules(rig, ctx):
        rig.set(q)
        d0 = float(fn())
        if d0 >= CUTOFF:
            continue
        g = np.zeros(len(JOINTS))
        for k, n in enumerate(JOINTS):
            rig.set({**q, n: q[n] + FD})
            hi = float(fn())
            rig.set({**q, n: q[n] - FD})
            g[k] = (hi - float(fn())) / (2 * FD)
        out.append((d0, float(req), g, what))
    rig.set(q)
    return out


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


def _caps(l1_max: float, linf_max: float, req_max: float) -> tuple[float, float]:
    room = CUTOFF - KEEP * req_max
    return (min(ALL_CAP, room / l1_max) if l1_max > 0 else ALL_CAP,
            min(ONE_CAP, room / linf_max) if linf_max > 0 else ONE_CAP)


def segment_tolerance(rig: Rig, qa: dict, qb: dict, ctx: Ctx, combo: bool = False) -> dict:
    """The two deviation bounds of the move qa -> qb (see the module text), each with what limits it. A move
    of the chassis alone gets them too: how far the joints may be off the posture they hold."""
    best = {"all": (np.inf, "", None), "one": (np.inf, "", None)}
    l1_max = linf_max = 0.0
    for q in postures(qa, qb, combo):
        rig.set(q)
        for dist, req, g, what in sensitivities(rig, ctx) + _scalar_sensitivities(rig, q, ctx):
            budget = max(0.0, dist - KEEP * req)
            l1, linf = float(np.sum(np.abs(g))), float(np.max(np.abs(g)))
            if np.isfinite(l1):
                l1_max, linf_max = max(l1_max, l1), max(linf_max, linf)
            for key, norm in (("all", l1), ("one", linf)):
                tol = budget / norm if norm > 1e-9 else np.inf
                if tol < best[key][0]:
                    best[key] = (tol, f"{what} at {dist * 1e3:.0f} mm (needs {req * 1e3:.0f})", (dict(q), g.copy()))
    caps = _caps(l1_max, linf_max, rig.rules.env)
    out = {}
    for (key, name), cap in zip((("all", "all_joints"), ("one", "one_joint")), caps):
        tol, why, _ = best[key]
        out[f"{name}_rad"] = round(float(min(tol, cap)), 5)
        out[f"{name}_limited_by"] = why if tol < cap else ""
    out["_worst"] = best["all"][2] if best["all"][0] < caps[0] else None
    return out


def verify(rig: Rig, tol: dict, ctx: Ctx, cutoff: float = CUTOFF) -> dict | None:
    """True least distances of each group with every joint all_joints_rad off the line in the direction that
    brings the limiting pair nearest (the posture where the first-order bound is tightest). None when the
    move is not limited by anything (the caps apply)."""
    if tol.get("_worst") is None:
        return None
    q, g = tol["_worst"]
    g = np.where(np.isfinite(g), g, 0.0)
    off = {n: q[n] - tol["all_joints_rad"] * float(np.sign(g[k])) for k, n in enumerate(JOINTS)}
    rig.set({**q, **off})
    out = {k: (round(float(d), 4), req) for k, (d, req, _) in rig._margins(ctx, cutoff).items()
           if k in ("env", "self", "scoops", "plane", "floor")}
    rig.set(q)
    return out


def merge(tols: list[dict]) -> dict:
    """The tighter of each bound over workcell variants (the jib post at either corner)."""
    out = {}
    for key, why in (("all_joints_rad", "all_joints_limited_by"), ("one_joint_rad", "one_joint_limited_by")):
        t = min(tols, key=lambda x: x[key])
        out[key], out[why] = t[key], t[why]
    return out


def describe() -> dict:
    """The plan's `sync` block: what the per-move numbers mean."""
    return dict(keep_fraction=KEEP, cutoff_m=CUTOFF, caps_rad=dict(all_joints=ALL_CAP, one_joint=ONE_CAP),
                joints=JOINTS,
                note="per move (segments[].sync): the joints may leave the in-step line by all_joints_rad each, or "
                     "by one_joint_rad in sum, before any pair of parts is nearer than keep_fraction of its "
                     "required distance; first order, from sync_margin.py. The plan is safe only when driven in "
                     "step within these bounds (gdk/run_scoop_gdk.py).")
