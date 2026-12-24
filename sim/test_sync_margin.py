"""Tests of the in-step bound (sync_margin.py): its gradients against the collision model, and the true distances on the bound.

    G2_CAMERA=forearm .venv/bin/python -m pytest -q test_sync_margin.py
    G2_CAMERA=flange .venv/bin/python -m pytest -q test_sync_margin.py      # also the case next to the head

Like test_scoop_skill.py they need the scoop files of G2/cad (not in git), are skipped without them, and run on
their own (the model module reads G2_TOOL when it is imported).
"""
from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("G2_TOOL", "revf2_a")
os.environ.setdefault("G2_CAMERA", "forearm")

import g2_model  # noqa: E402

try:
    g2_model.load_tool_proxy("r")
except (FileNotFoundError, ValueError) as exc:          # no G2/cad here, or another tool selected
    pytest.skip(f"scoop files not available: {exc}", allow_module_level=True)

import ik  # noqa: E402
import scoop_skill as ss  # noqa: E402
import sync_margin as sm  # noqa: E402
from scoop_skill import Ctx  # noqa: E402


@pytest.fixture(scope="module")
def rig():
    return ss.Rig(bin_height_in=30)


@pytest.fixture(scope="module")
def reset(rig):
    """The robot's reset pose at the start place: the scoops are folded next to the body and the jib post."""
    return {**rig.head, "base_x": 84 * g2_model.IN, "base_y": 60 * g2_model.IN, "base_yaw": np.pi / 2,
            **{n: 0.0 for n in ik.BODY}, **ik.RESET_POSE}


def _raised(q: dict) -> dict:
    """A posture a little away from q on several joints: the end of a short move."""
    return {**q, ik.ARM_R[0]: q[ik.ARM_R[0]] + 0.15, ik.ARM_L[3]: q[ik.ARM_L[3]] + 0.10, ik.BODY[1]: q[ik.BODY[1]] + 0.05}


def test_gradients_match_the_collision_model(rig, reset) -> None:
    """Moving every joint by e against the gradient of a pair changes its distance by e * sum|g|, to first order."""
    rig.set(reset)
    near = sorted((s for s in sm.sensitivities(rig, Ctx()) if np.isfinite(s[2]).all()), key=lambda s: s[0])[:8]
    assert len(near) >= 4 and all(0 < s[0] < sm.CUTOFF for s in near)
    e = 0.002
    for dist, _, g, what in near:
        if np.sum(np.abs(g)) < 0.05:
            continue
        rig.set({**reset, **{n: reset[n] - e * float(np.sign(g[k])) for k, n in enumerate(sm.JOINTS)}})
        after = [s[0] for s in sm.sensitivities(rig, Ctx()) if s[3] == what]
        assert after, what
        assert dist - min(after) == pytest.approx(e * float(np.sum(np.abs(g))), rel=0.2, abs=2e-4), what


def _pairs(rig, q: dict, off, e=None) -> list[tuple]:
    """(true distance less its floor, distance gradient by joint, pair) of every near pair, the chassis `off` its
    mark and the joints e off q. Pair by pair: the nearest pair of a group is often one no joint moves (chassis
    to a wall), which would hide the pairs that do."""
    base = sm.shifted(q, off) if off is not None else q
    rig.set(base if e is None else {**base, **{n: base[n] + float(e[k]) for k, n in enumerate(sm.JOINTS)}})
    out = [(d - sm.KEEP * req, g, what) for d, req, g, what in sm.sensitivities(rig, Ctx())] if off is None else \
          [(d - sm.FLOOR_POSE, g, what) for d, req, g, what in sm.sensitivities(rig, Ctx(), ("env",))]
    return [v for v in out if np.all(np.isfinite(v[1]))]


def _true_least(rig, q: dict, rows: np.ndarray, pose_error, seed: int = 1) -> tuple[float, str]:
    """(least true distance less its floor, where) with the joints ON the bound (measure = 1). The deviations are
    not the planner's: the chassis stands on its mark and at 16 directions x 3 headings on the edge of the
    accepted pose error (the planner's rows use 8 others); for each of the pairs nearest their floor that a joint
    moves, the deviation inside the rows that takes the most from it (this test's own linear programme), all
    joints evenly toward it, its steepest joints one by one and two at a time; and random ones."""
    from scipy.optimize import linprog
    rng = np.random.default_rng(seed)
    nj = len(sm.JOINTS)
    r, yaw = pose_error[0], np.radians(pose_error[1])
    edge = [(r * np.cos(a), r * np.sin(a), y) for a in (np.arange(16) + 0.5) * np.pi / 8 for y in (-yaw, 0.0, yaw)]
    moved = lambda pairs: [v for v in pairs if np.max(np.abs(v[1])) > 1e-3]      # noqa: E731
    near = lambda off: min((v[0] for v in moved(_pairs(rig, q, off))), default=9.0)      # noqa: E731
    least = (9.0, "")
    for off in [None, *sorted(edge, key=near)[:4]]:
        trials = []
        for _spare, g, _what in sorted(moved(_pairs(rig, q, off)), key=lambda v: v[0])[:6]:
            h = np.abs(g)
            res = linprog(-h, A_ub=rows, b_ub=np.ones(len(rows)), bounds=[(0.0, sm.JOINT_CAP)] * nj, method="highs")
            assert res.success
            trials += [-np.sign(g) * res.x, -np.sign(g)]
            steep = np.argsort(-h)[:3]
            for i in steep:
                for j in steep:
                    if j >= i:
                        t = np.zeros(nj)
                        t[i], t[j] = -np.sign(g[i]), -np.sign(g[j])
                        trials.append(t)
        for _ in range(8):
            trials += [rng.normal(size=nj) * (rng.random(nj) < 0.5), rng.choice([-1.0, 1.0], nj)]
        for e in trials:
            if not np.any(e):
                continue
            e = e / sm.measure(rows, e)
            assert sm.measure(rows, e) == pytest.approx(1.0)
            for spare, _g, what in _pairs(rig, q, off, e):
                if spare < least[0]:
                    least = (spare, f"{what}, chassis {'on its mark' if off is None else np.round(off, 3)}")
    return least


def test_bound_of_a_move_and_the_true_distances_on_it(rig, reset) -> None:
    """At the reset pose the scoops are folded next to the body, 50 mm from the jib post."""
    end = _raised(reset)
    pe = sm.POSE_ERRORS[-1]
    b = sm.bound(rig, reset, end, Ctx(), pose_error=pe)
    assert b["rows"] is not None and b["limited_by"] and b["least"]["distance_m"] >= b["least"]["floor_m"]
    rows = b["rows"]
    assert rows.shape[1] == len(sm.JOINTS) and 1 <= len(rows) <= sm.MAX_ROWS and np.all(rows >= 0)
    assert np.max(rows.sum(axis=1)) >= 1.0 / sm.ALL_CAP - 1e-9                 # never looser than the cap for all joints
    # true distances with the joints anywhere on the bound and the chassis anywhere on the edge of the pose error
    # true distances with the joints ON the bound, at the ends of the move and between the planner's samples, with
    # the chassis on its mark and on the edge of the pose error: no floor is undercut, by any amount
    for t in (0.0, 0.31, 0.5, 0.77, 1.0):
        q = {k: reset[k] + t * (end[k] - reset[k]) for k in reset}
        spare, where = _true_least(rig, q, rows, pe, seed=int(t * 100))
        assert spare >= 0.0, (t, spare, where)
    again = sm.bound(rig, reset, end, Ctx(), pose_error=pe)                    # the same every time
    assert np.array_equal(again["rows"], rows) and again["limited_by"] == b["limited_by"]


# Two neighbouring waypoints of the dump of the revf2_a cycle plan (bin 30 in): the right scoop turns over under the
# jib arm while the left one is next to a hopper wall.
DUMP_FROM = {"base_x": 1.17, "base_y": 1.79324, "base_yaw": 1.5708, "idx01_body_joint1": -0.12287, "idx02_body_joint2":
    0.05099, "idx03_body_joint3": -0.06595, "idx04_body_joint4": 0.0, "idx05_body_joint5": 0.0,
    "idx21_arm_l_joint1": -1.40496, "idx22_arm_l_joint2": -1.80486, "idx23_arm_l_joint3": 1.48419,
    "idx24_arm_l_joint4": -1.90097, "idx25_arm_l_joint5": -1.82086, "idx26_arm_l_joint6": 0.00528,
    "idx27_arm_l_joint7": -0.17864, "idx61_arm_r_joint1": 1.40496, "idx62_arm_r_joint2": -1.80486,
    "idx63_arm_r_joint3": -1.48419, "idx64_arm_r_joint4": -1.90097, "idx65_arm_r_joint5": 1.82086,
    "idx66_arm_r_joint6": 0.00528, "idx67_arm_r_joint7": 0.17864, "idx11_head_joint1": 0.0, "idx12_head_joint2":
    0.0, "idx13_head_joint3": 0.0}
DUMP_TO = {"base_x": 1.17, "base_y": 1.79324, "base_yaw": 1.5708, "idx01_body_joint1": -0.07971, "idx02_body_joint2":
    0.0327, "idx03_body_joint3": -0.07945, "idx04_body_joint4": 0.0, "idx05_body_joint5": 0.0, "idx21_arm_l_joint1":
    -1.50726, "idx22_arm_l_joint2": -1.80725, "idx23_arm_l_joint3": 1.49862, "idx24_arm_l_joint4": -1.84821,
    "idx25_arm_l_joint5": -1.81859, "idx26_arm_l_joint6": 0.00449, "idx27_arm_l_joint7": -0.48405,
    "idx61_arm_r_joint1": 1.50726, "idx62_arm_r_joint2": -1.80725, "idx63_arm_r_joint3": -1.49862,
    "idx64_arm_r_joint4": -1.84821, "idx65_arm_r_joint5": 1.81859, "idx66_arm_r_joint6": 0.00449,
    "idx67_arm_r_joint7": 0.48405, "idx11_head_joint1": 0.0, "idx12_head_joint2": 0.0, "idx13_head_joint3": 0.0}


def test_true_distances_on_the_bound_at_the_hopper_with_the_jib() -> None:
    """The case the earlier bound got wrong: it measured true distances for its six heaviest rows only, and with
    the joints on it and the chassis on the edge of the accepted pose error the right scoop came within 5 mm of
    the jib arm (floor 10 mm). This test fails on that bound by those 5 mm."""
    rig = ss.Rig(bin_height_in=30, jib_corner="front_right")
    pe = sm.POSE_ERRORS[0]
    b = sm.bound(rig, DUMP_FROM, DUMP_TO, Ctx(), pose_error=pe)
    assert b["rows"] is not None and b["tests"] > 500 and b["least"]["distance_m"] >= b["least"]["floor_m"]
    for t in (0.0, 0.31, 0.5, 0.77, 1.0):
        q = {k: DUMP_FROM[k] + t * (DUMP_TO[k] - DUMP_FROM[k]) for k in DUMP_FROM}
        spare, where = _true_least(rig, q, b["rows"], pe, seed=int(t * 100))
        assert spare >= 0.0, (t, spare, where)


# Two neighbouring waypoints of the raise at the hopper's standoff in a revf2_a cycle plan with the camera mount on
# the flange and the torso still in the pour (bin 30 in): the right wrist passes next to the robot's head.
RAISE_FROM = {"base_x": 1.28, "base_y": 1.17, "base_yaw": 1.5708, "idx01_body_joint1": -0.10773, "idx02_body_joint2":
    0.15391, "idx03_body_joint3": -0.06116, "idx04_body_joint4": 0.0, "idx05_body_joint5": 0.0, "idx21_arm_l_joint1":
    -2.17297, "idx22_arm_l_joint2": -1.67013, "idx23_arm_l_joint3": 1.40834, "idx24_arm_l_joint4": -1.89025,
    "idx25_arm_l_joint5": -1.73645, "idx26_arm_l_joint6": 0.12669, "idx27_arm_l_joint7": -0.36062,
    "idx61_arm_r_joint1": 2.19655, "idx62_arm_r_joint2": -1.72892, "idx63_arm_r_joint3": -1.44312,
    "idx64_arm_r_joint4": -1.86464, "idx65_arm_r_joint5": 1.76886, "idx66_arm_r_joint6": 0.07911,
    "idx67_arm_r_joint7": 0.4084, "idx11_head_joint1": 0.0, "idx12_head_joint2": 0.0, "idx13_head_joint3": 0.0}
RAISE_TO = {"base_x": 1.28, "base_y": 1.17, "base_yaw": 1.5708, "idx01_body_joint1": -0.06882, "idx02_body_joint2":
    0.11064, "idx03_body_joint3": -0.03507, "idx04_body_joint4": 0.0, "idx05_body_joint5": 0.0, "idx21_arm_l_joint1":
    -2.49222, "idx22_arm_l_joint2": -1.64613, "idx23_arm_l_joint3": 1.38224, "idx24_arm_l_joint4": -1.9394,
    "idx25_arm_l_joint5": -1.72348, "idx26_arm_l_joint6": 0.14784, "idx27_arm_l_joint7": -0.60796,
    "idx61_arm_r_joint1": 2.51974, "idx62_arm_r_joint2": -1.71472, "idx63_arm_r_joint3": -1.42282,
    "idx64_arm_r_joint4": -1.90952, "idx65_arm_r_joint5": 1.7613, "idx66_arm_r_joint6": 0.09233,
    "idx67_arm_r_joint7": 0.6637, "idx11_head_joint1": 0.0, "idx12_head_joint2": 0.0, "idx13_head_joint3": 0.0}
# the deviation an independent check found on the bound the earlier search wrote for this move, mrad
RAISE_CORNER = {"idx12_head_joint2": 50.0, "idx61_arm_r_joint1": -13.22, "idx62_arm_r_joint2": -44.27,
                "idx63_arm_r_joint3": 50.0, "idx64_arm_r_joint4": 50.0, "idx65_arm_r_joint5": 50.0}


def _least_at_the_corners(rig, q: dict, rows: np.ndarray, pairs_n: int = 4, steps: int = 10) -> tuple[float, str]:
    """(least true distance less its floor, pair) with the joints on the bound and the chassis on its mark, by
    this test's own search: for each of the pairs nearest their floor, the deviation inside the rows that takes
    the most from it by its gradient on the line, then again and again by its gradient AT that deviation (the
    signed linear programme, not the planner's)."""
    from scipy.optimize import linprog
    nj = len(sm.JOINTS)
    A = np.hstack([rows, rows])
    least = (9.0, "")
    for _spare, g, what in sorted((v for v in _pairs(rig, q, None) if np.max(np.abs(v[1])) > 1e-3), key=lambda v: v[0])[:pairs_n]:
        for _ in range(steps):
            res = linprog(np.concatenate([g, -g]), A_ub=A, b_ub=np.ones(len(rows)), bounds=[(0.0, sm.JOINT_CAP)] * (2 * nj), method="highs")
            assert res.success
            e = res.x[:nj] - res.x[nj:]
            assert sm.measure(rows, e) <= 1.0 + 1e-9
            there = _pairs(rig, q, None, e)
            least = min([least, *((v[0], v[2]) for v in there)], key=lambda v: v[0])
            g = next((v[1] for v in there if v[2] == what), None)
            if g is None:
                break
    return least


@pytest.mark.skipif(g2_model.CAMERA != "flange", reason="the postures are of a plan with the camera mount on the flange")
def test_true_distances_at_the_corners_of_the_bound_next_to_the_head(monkeypatch) -> None:
    """The case the sampled search got wrong: with the joints on the bound it wrote (head joint 2 and right arm
    joints 3, 4, 5 at the 50 mrad cap) the right wrist link was 9.67 mm from the head (floor 10 mm), while the
    bound said 10.7 mm. The gradients on the line do not point to that corner; those at the deviated posture do."""
    rig = ss.Rig(bin_height_in=30, jib_corner="front_right")
    pe = sm.POSE_ERRORS[0]
    corner = np.array([RAISE_CORNER.get(n, 0.0) * 1e-3 for n in sm.JOINTS])
    monkeypatch.setattr(sm, "DESCENTS", 0)                                      # the earlier search: no walk
    monkeypatch.setattr(sm, "PAIR_WALKS", False)
    before = sm.bound(rig, RAISE_FROM, RAISE_TO, Ctx(), pose_error=pe)
    assert before["least"]["distance_m"] > before["least"]["floor_m"]           # it found nothing under the floor ...
    spare, pair = _least_at_the_corners(rig, RAISE_TO, before["rows"])
    assert spare < 0.0 and "link7" in pair and "head" in pair                   # ... and there is something
    assert sm.measure(before["rows"], corner) <= 1.0 + 1e-6
    monkeypatch.undo()
    b = sm.bound(rig, RAISE_FROM, RAISE_TO, Ctx(), pose_error=pe)
    assert b["rows"] is not None and b["tightened"] > before["tightened"]
    assert b["least"]["distance_m"] >= b["least"]["floor_m"] and "head" in b["least"]["pair"]
    assert sm.measure(b["rows"], corner) > 1.0                                   # that deviation is outside the bound now
    for t in (0.0, 0.31, 0.5, 0.77, 1.0):
        q = {k: RAISE_FROM[k] + t * (RAISE_TO[k] - RAISE_FROM[k]) for k in RAISE_FROM}
        spare, pair = _least_at_the_corners(rig, q, b["rows"])
        assert spare >= 0.0, (t, spare, pair)
        spare, where = _true_least(rig, q, b["rows"], pe, seed=int(t * 100))
        assert spare >= 0.0, (t, spare, where)
    # What holds is the floors, not the rows: after a cut the rows are merged down differently, and a deviation
    # inside the new bound may use more than 1 of an earlier row (seen: 1.124 on this move). Nothing is asserted
    # about that.


# The chassis leg to the bin with the scoops moving to the posture above it, of the same plan.
TO_BIN_FROM = {"base_x": 2.1336, "base_y": 1.524, "base_yaw": 0.0, "idx01_body_joint1": -0.34119, "idx02_body_joint2":
    0.41352, "idx03_body_joint3": -0.21768, "idx04_body_joint4": 0.0, "idx05_body_joint5": 0.0, "idx21_arm_l_joint1":
    -0.25746, "idx22_arm_l_joint2": -1.81412, "idx23_arm_l_joint3": 1.56495, "idx24_arm_l_joint4": -1.59536,
    "idx25_arm_l_joint5": -1.81422, "idx26_arm_l_joint6": -0.00023, "idx27_arm_l_joint7": 1.12343,
    "idx61_arm_r_joint1": 0.25746, "idx62_arm_r_joint2": -1.81412, "idx63_arm_r_joint3": -1.56495,
    "idx64_arm_r_joint4": -1.59536, "idx65_arm_r_joint5": 1.81422, "idx66_arm_r_joint6": -0.00023,
    "idx67_arm_r_joint7": -1.12343, "idx11_head_joint1": 0.0, "idx12_head_joint2": 0.0, "idx13_head_joint3": 0.0}
TO_BIN_TO = {"base_x": 2.9078, "base_y": 1.6256, "base_yaw": 0.0, "idx01_body_joint1": -0.87297, "idx02_body_joint2":
    1.52171, "idx03_body_joint3": -0.82027, "idx04_body_joint4": 0.0, "idx05_body_joint5": 0.0, "idx21_arm_l_joint1":
    -0.26133, "idx22_arm_l_joint2": -1.8238, "idx23_arm_l_joint3": 1.88452, "idx24_arm_l_joint4": -0.69721,
    "idx25_arm_l_joint5": -1.97118, "idx26_arm_l_joint6": 4e-05, "idx27_arm_l_joint7": -0.73579,
    "idx61_arm_r_joint1": 0.26133, "idx62_arm_r_joint2": -1.8238, "idx63_arm_r_joint3": -1.88452,
    "idx64_arm_r_joint4": -0.69721, "idx65_arm_r_joint5": 1.97118, "idx66_arm_r_joint6": 4e-05,
    "idx67_arm_r_joint7": 0.73579, "idx11_head_joint1": 0.0, "idx12_head_joint2": 0.0, "idx13_head_joint3": 0.0}
# the deviation an independent check found on the bound of this leg (arms arrived, chassis at 0.4615 of its way), mrad
TO_BIN_CORNER = {"idx02_body_joint2": 50.0, "idx03_body_joint3": 27.47, "idx04_body_joint4": -50.0,
                 "idx05_body_joint5": 50.0, "idx22_arm_l_joint2": 50.0, "idx24_arm_l_joint4": -4.26}


@pytest.mark.skipif(g2_model.CAMERA != "flange", reason="the postures are of a plan with the camera mount on the flange")
def test_a_pair_whose_row_was_made_heavier_stays_under_test() -> None:
    """The left scoop's ramp passes over the bin wall 117 mm up on the line. Its row was made heavier once, after
    which the rows said the pair was safe and it was not tested again: on that bound it came to 23.4 mm (floor
    25 mm) with four joints at the 50 mrad cap, the arms arrived and the chassis under way. Now the pair stays
    under test, and is walked on from its worst deviation over arm and chassis progress."""
    rig = ss.Rig(bin_height_in=30, jib_corner="front_right")
    b = sm.bound(rig, TO_BIN_FROM, TO_BIN_TO, Ctx(), combo=True)
    assert b["rows"] is not None and b["least"]["distance_m"] >= b["least"]["floor_m"]
    corner = np.array([TO_BIN_CORNER.get(n, 0.0) * 1e-3 for n in sm.JOINTS])
    on_bound = corner / sm.measure(b["rows"], corner)
    for sb in (0.40, 0.4615, 0.50):
        q = {k: TO_BIN_FROM[k] + (sb if k in ik.BASE else 1.0) * (TO_BIN_TO[k] - TO_BIN_FROM[k]) for k in TO_BIN_FROM}
        there = _pairs(rig, q, None, on_bound)
        assert min(v[0] for v in there) >= 0.0, (sb, min(there, key=lambda v: v[0])[2])
        spare, pair = _least_at_the_corners(rig, q, b["rows"])
        assert spare >= 0.0, (sb, spare, pair)


def test_a_chassis_leg_with_moving_arms_is_a_grid_of_both_progresses(reset) -> None:
    far = {**reset, "base_x": reset["base_x"] + 1.0, ik.ARM_R[0]: reset[ik.ARM_R[0]] + 0.3}
    qs = list(sm.postures(reset, far, combo=True))
    nb, na = sm._grid(qs, True)
    assert nb * na == len(qs) and nb >= sm.GRID and na >= sm.GRID
    assert sm._grid(qs, False) == (1, len(qs))
    q = sm._on_grid(qs, (nb, na), (0.5 * (nb - 1), na - 1.0))               # chassis half way, arms arrived
    assert q["base_x"] == pytest.approx(reset["base_x"] + 0.5) and q[ik.ARM_R[0]] == pytest.approx(far[ik.ARM_R[0]])
    q = sm._on_grid(qs, (nb, na), (nb - 1.0, 0.25 * (na - 1)))              # chassis arrived, arms a quarter
    assert q["base_x"] == pytest.approx(far["base_x"]) and q[ik.ARM_R[0]] == pytest.approx(reset[ik.ARM_R[0]] + 0.075)
    assert sm._place((nb, na), 2 * na + 3, 0.5) == (2.0, 3.5) and sm._place((nb, na), 3 * na - 1, 0.5) == (2.0, na - 1.0)


def test_the_walk_goes_to_the_corner_the_deviated_gradient_points_to() -> None:
    """One pair whose distance falls with joint 0, and with joint 1 only once joint 0 is off the line: on the line
    joint 1 has no gradient, so the corner taken from there leaves it at zero and the pair above its floor. The
    walk from that corner finds the one with both joints off, where the pair is under its floor."""
    nj = len(sm.JOINTS)
    rows = np.full((1, nj), 0.1)                                               # only the cap of each joint binds
    floor = 0.010

    def pairs_of(mixed: float):
        def pairs(place, off, e):
            dist = 0.020 - 0.1 * e[0] - mixed * e[0] * e[1]
            g = np.zeros(nj)
            g[0], g[1] = -0.1 - mixed * e[1], -mixed * e[0]
            return [(dist, floor, g, "a x b"), (0.012, floor, np.zeros(nj), "chassis x wall")]     # the second: no joint moves it
        return pairs

    start = np.zeros(nj)
    start[0] = sm.JOINT_CAP                                                    # the corner by the gradient on the line: 15 mm
    assert sm._walk(pairs_of(0.0), (1, 3), (0.0, 1.0), None, start, rows) is None      # distance linear in the joints: nothing nearer
    (dist, fl, what), place, e = sm._walk(pairs_of(4.0), (1, 3), (0.0, 1.0), None, start, rows)
    assert what == "a x b" and fl == floor and dist == pytest.approx(0.005)    # 5 mm, under the floor
    assert e[0] == pytest.approx(sm.JOINT_CAP) and e[1] == pytest.approx(sm.JOINT_CAP) and not np.any(e[2:])
    assert sm.measure(rows, e) <= 1.0 + 1e-9


def test_the_walk_is_aimed_at_its_pair_and_goes_along_both_progresses() -> None:
    """Two pairs. "far" starts 40 mm over its floor and comes under it only with joints 2 and 3 off and the chassis
    a sample further; "near" is nearer its floor everywhere and never under it. A walk without an aim follows
    "near" and finds nothing; the walk aimed at "far" finds it, half-steps along the chassis progress."""
    nj = len(sm.JOINTS)
    rows = np.full((1, nj), 0.1)
    floor = 0.010

    def pairs(place, off, e):
        g_near, g_far = np.zeros(nj), np.zeros(nj)
        g_near[0] = -0.1
        g_far[2], g_far[3] = -0.5 - 4.0 * e[3], -4.0 * e[2]
        far = 0.050 - 0.008 * place[0] - 0.5 * e[2] - 4.0 * e[2] * e[3]
        return [(0.020 - 0.1 * e[0], floor, g_near, "near"), (far, floor, g_far, "far")]

    start = np.zeros(nj)
    start[2] = sm.JOINT_CAP
    assert sm._walk(pairs, (5, 3), (0.0, 2.0), None, start, rows) is None
    (dist, _fl, what), place, e = sm._walk(pairs, (5, 3), (0.0, 2.0), None, start, rows, "far")
    assert what == "far" and dist < floor + sm.PAD and place[0] >= 1.0 and place[1] == 2.0
    assert e[2] == pytest.approx(sm.JOINT_CAP) and e[3] == pytest.approx(sm.JOINT_CAP)


def test_a_larger_pose_error_leaves_the_joints_less(rig, reset) -> None:
    """Next to the jib post: the more the chassis may be off, the tighter the rows (or no bound at all)."""
    end = _raised(reset)
    shares = []
    for pe in sm.POSE_ERRORS[::-1]:
        b = sm.bound(rig, reset, end, Ctx(), pose_error=pe)
        shares.append(np.inf if b["rows"] is None else max(sm.steady(b["rows"]).values()))
        if b["rows"] is None:
            assert "chassis" in b["blocked"] and b["by_pose"]
    assert shares == sorted(shares) and shares[-1] > shares[0]


def test_a_joint_counts_by_what_it_does_to_the_near_pairs(rig) -> None:
    """Away from the workcell only the robot's own parts are near; the head joints move nothing near anything, so
    they carry no more than the cap row gives them, while some arm joint weighs more."""
    q = {**rig.head, "base_x": 60 * g2_model.IN, "base_y": 60 * g2_model.IN, "base_yaw": 0.0, **ss.seed_q("carry")}
    b = sm.bound(rig, q, {**q, ik.ARM_R[5]: q[ik.ARM_R[5]] + 0.05}, Ctx())
    rows = b["rows"]
    assert "bin" not in b["limited_by"] and "hopper" not in b["limited_by"]
    rig.set(q)
    cap = sm.cap_row(rig)
    head = [sm.JOINTS.index(n) for n in ik.HEAD]
    arm = [sm.JOINTS.index(n) for n in ik.ARM_R + ik.ARM_L]
    assert np.all(rows[:, head].max(axis=0) <= cap[head] * b["tightened"] + 1e-9)
    assert rows[:, arm].max() > 2 * rows[:, head].max()
    st = sm.steady(rows)
    assert 0 < st["all_joints"] < 1 and st["one_joint"] >= sm.STEADY_ONE / sm.JOINT_CAP
    entry = sm.as_plan(b, sm.POSE_ERRORS[0])
    assert np.all(np.array(entry["rows"]) >= rows - 1e-12)                     # rounded up, never looser
    assert entry["allows_rad"]["every_joint"] <= entry["allows_rad"]["one_joint"] <= sm.JOINT_CAP


def test_measure_rows_and_merge() -> None:
    n = len(sm.JOINTS)
    a = np.zeros((2, n)); a[0, 0], a[1, 1] = 100.0, 50.0
    e = np.zeros(n); e[0], e[1] = 0.004, -0.01
    assert sm.measure(a, e) == pytest.approx(0.5)
    e[2] = 0.04
    assert sm.measure(a, e) == pytest.approx(0.8)                              # the cap for any joint
    # rows another row covers are dropped; merging down keeps the larger weight of each joint
    c = np.vstack([a, a[0] * 0.5, a[1] * 0.9])
    assert sm.reduce_rows(c).shape[0] == 2
    one = sm.reduce_rows(a, keep=1)
    assert one.shape == (1, n) and one[0, 0] == 100.0 and one[0, 1] == 50.0
    m = sm.merge([dict(rows=a[:1], least=dict(distance_m=0.03, floor_m=0.025), limited_by="x", tightened=1.0, by_pose=False),
                  dict(rows=a[1:], least=dict(distance_m=0.012, floor_m=0.01), limited_by="y", tightened=1.1, by_pose=True)])
    assert m["rows"].shape[0] == 2 and m["least"]["distance_m"] == 0.012 and m["tightened"] == 1.1
    blocked = dict(rows=None, blocked="a x b", least=None, limited_by="a x b", tightened=None, by_pose=True)
    assert sm.merge([dict(rows=a, least=None, limited_by="", tightened=1.0, by_pose=False), blocked]) is blocked
    assert sm.too_tight(sm.as_plan(blocked, sm.POSE_ERRORS[0]))


def test_pose_error_is_made_smaller_only_at_the_stop_that_needs_it(rig, reset) -> None:
    """Two stops: the reset place next to the jib post, and a place away from everything. Only the first gets a
    smaller accepted pose error; a chassis leg takes the larger of its two stops."""
    away = None
    for x in range(0, 200, 20):                                                # a place with nothing of the workcell near
        for y in range(-80, 200, 20):
            q = {**reset, "base_x": x * g2_model.IN, "base_y": y * g2_model.IN}
            rig.set(q)
            if away is None and rig._margins(Ctx(), 0.25)["env"][0] >= 0.25:
                away = q
    assert away is not None
    ctx_for = lambda r: Ctx()                                                   # noqa: E731
    moves = [(reset, _raised(reset), ctx_for, "arm", False, False),
             (away, _raised(away), ctx_for, "arm", False, True)]
    entries, stops = sm.plan_bounds([rig], moves, log=lambda *_: None)
    by_stop = {round(k[0], 2): v for k, v in stops.items()}
    assert by_stop[round(away["base_x"], 2)] == sm.POSE_ERRORS[0]
    assert by_stop[round(reset["base_x"], 2)][0] < sm.POSE_ERRORS[0][0]
    assert entries[1]["stop_pose_error"] == dict(m=sm.POSE_ERRORS[0][0], deg=sm.POSE_ERRORS[0][1])
    assert entries[0]["stop_pose_error"]["m"] < sm.POSE_ERRORS[0][0]
    assert "at_bound" in entries[1] and entries[1]["at_bound"]["pitch_deg"] > 0 and "at_bound" not in entries[0]


def test_a_chassis_leg_is_sampled_along_the_drive(reset) -> None:
    far = {**reset, "base_x": reset["base_x"] + 1.0}
    assert len(list(sm.postures(reset, far, combo=False))) >= 50
    arms = {**far, ik.ARM_R[0]: reset[ik.ARM_R[0]] + 0.3}
    grid = list(sm.postures(reset, arms, combo=True))
    assert len(grid) >= sm.GRID * sm.GRID
    assert any(q["base_x"] == reset["base_x"] and q[ik.ARM_R[0]] == arms[ik.ARM_R[0]] for q in grid)   # arms first
    assert any(q["base_x"] == far["base_x"] and q[ik.ARM_R[0]] == reset[ik.ARM_R[0]] for q in grid)   # chassis first


def test_the_share_of_one_move_is_taken_at_the_pose_error_its_plan_would_end_with(monkeypatch) -> None:
    """steady_share: the largest accepted pose error, the next smaller one only while the move is too tight because
    of the pose error; each bound is computed once and plan_bounds gets the same one."""
    calls = []
    weight = {sm.POSE_ERRORS[0]: 20.0, sm.POSE_ERRORS[1]: 12.0, sm.POSE_ERRORS[2]: 3.0}

    def fake(rig, qa, qb, ctx, combo, pe, by_pose=True, blocked=False):
        calls.append((rig, pe, combo))
        rows = None if blocked else np.full((1, len(sm.JOINTS)), weight[pe])
        return dict(rows=rows, blocked="under its floor" if blocked else None, least=None, limited_by="", tightened=1.0,
                    by_pose=by_pose, tests=1)

    monkeypatch.setattr(sm, "_MEMO", {})
    monkeypatch.setattr(sm, "bound", fake)
    rigs, ctx_for = [object(), object()], lambda r: Ctx()                    # noqa: E731
    qa, qb = dict(base_x=0.0, base_y=0.0, base_yaw=0.0, j=0.0), dict(base_x=1.0, base_y=0.0, base_yaw=0.0, j=0.2)
    share = sm.steady_share(rigs, qa, qb, ctx_for, True)
    assert share == pytest.approx(3.0 * len(sm.JOINTS) * sm.STEADY_ALL, abs=1e-3)      # the smallest pose error
    assert len(calls) == 6 and all(c[2] for c in calls)                              # 2 workcell variants x 3 pose errors
    assert sm.steady_share(rigs, qa, qb, ctx_for, True) == share and len(calls) == 6   # nothing computed twice
    entries, _ = sm.plan_bounds(rigs, [(qa, qb, ctx_for, "drive", True, False)], log=lambda *_: None)
    assert len(calls) == 6 and max(entries[0]["steady_error_share"].values()) == pytest.approx(share)
    # too tight, but not because of the pose error: a smaller one would not be asked for, so it is not looked at
    monkeypatch.setattr(sm, "bound", lambda *a: fake(*a, by_pose=False))
    far = dict(qb, base_x=2.0)
    assert sm.steady_share(rigs, qa, far, ctx_for, True) == pytest.approx(20.0 * len(sm.JOINTS) * sm.STEADY_ALL, abs=1e-3)
    assert len(calls) == 8
    # no bound at all, at any pose error
    monkeypatch.setattr(sm, "bound", lambda *a: fake(*a, blocked=True))
    assert sm.steady_share(rigs, qa, dict(qb, base_x=3.0), ctx_for, True) == np.inf
    assert sm.ABORT_SHARE > sm.STEADY_SHARE
