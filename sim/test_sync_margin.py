"""Tests of the in-step bound (sync_margin.py): its gradients against the collision model, and the true distances on the bound.

    G2_CAMERA=forearm .venv/bin/python -m pytest -q test_sync_margin.py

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


def _true_least(rig, q: dict, rows: np.ndarray, pose_error, n: int = 300, seed: int = 1) -> dict:
    """Least true distance per group over random joint deviations ON the bound, the chassis at random corners of
    the accepted pose error (own sampling, not the directions sync_margin tries)."""
    rng = np.random.default_rng(seed)
    offs = [None] + sm.pose_offsets(pose_error)
    least: dict = {}
    for _ in range(n):
        e = rng.normal(size=len(sm.JOINTS)) * (rng.random(len(sm.JOINTS)) < 0.5)
        if not np.any(e):
            continue
        e = e / sm.measure(rows, e)
        off = offs[int(rng.integers(len(offs)))]
        base = sm.shifted(q, off) if off is not None else q
        rig.set({**base, **{n_: base[n_] + float(e[k]) for k, n_ in enumerate(sm.JOINTS)}})
        for g, (dist, req, _) in rig._margins(Ctx(), sm.CUTOFF).items():
            floor = sm.FLOOR_POSE if (off is not None and g == "env") else sm.KEEP * req
            if g in ("env", "self", "scoops"):
                least[g] = min(least.get(g, 9.0), dist - floor)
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
    for q in (reset, end, {k: (reset[k] + end[k]) / 2 for k in reset}):
        for group, spare in _true_least(rig, q, rows, pe).items():
            assert spare >= -0.002, (group, spare)
    again = sm.bound(rig, reset, end, Ctx(), pose_error=pe)                    # the same every time
    assert np.array_equal(again["rows"], rows) and again["limited_by"] == b["limited_by"]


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
