"""Tests of the in-step tolerance (sync_margin.py): its gradients against the collision model, and what is left at the bound.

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


def test_tolerance_of_a_move_and_what_is_left_at_its_bound(rig, reset) -> None:
    tol = sm.segment_tolerance(rig, reset, _raised(reset), Ctx())
    assert 0 < tol["all_joints_rad"] <= sm.ALL_CAP and tol["all_joints_rad"] <= tol["one_joint_rad"] <= sm.ONE_CAP
    assert tol["all_joints_rad"] < sm.ALL_CAP and tol["all_joints_limited_by"]      # the reset pose is near things
    left = sm.verify(rig, tol, Ctx())
    assert left is not None
    for group, (dist, req) in left.items():                       # the true distances with every joint at the bound
        assert dist >= sm.KEEP * req - 0.002, (group, dist, req)
    assert any(dist < req for dist, req in left.values())        # and the bound is not idle: it uses the clearance
    again = sm.segment_tolerance(rig, reset, _raised(reset), Ctx())
    assert {k: v for k, v in again.items() if k != "_worst"} == {k: v for k, v in tol.items() if k != "_worst"}


def test_a_bound_at_its_cap_names_no_limit(rig) -> None:
    """Away from the workcell only the robot's own parts are near: a bound is either below its cap and says
    what limits it, or at the cap and limited by nothing."""
    q = {**rig.head, "base_x": 60 * g2_model.IN, "base_y": 60 * g2_model.IN, "base_yaw": 0.0, **ss.seed_q("carry")}
    tol = sm.segment_tolerance(rig, q, {**q, ik.ARM_R[5]: q[ik.ARM_R[5]] + 0.05}, Ctx())
    for name, cap in (("all_joints", sm.ALL_CAP), ("one_joint", sm.ONE_CAP)):
        assert 0 < tol[f"{name}_rad"] <= cap
        assert (tol[f"{name}_rad"] == cap) == (tol[f"{name}_limited_by"] == "")
    assert "bin" not in tol["all_joints_limited_by"] and "hopper" not in tol["all_joints_limited_by"]
    assert (sm.verify(rig, tol, Ctx()) is None) == (tol["all_joints_rad"] == sm.ALL_CAP)


def test_the_tighter_workcell_variant_counts() -> None:
    a = dict(all_joints_rad=0.02, one_joint_rad=0.04, all_joints_limited_by="x", one_joint_limited_by="y")
    b = dict(all_joints_rad=0.01, one_joint_rad=0.05, all_joints_limited_by="p", one_joint_limited_by="")
    assert sm.merge([a, b]) == dict(all_joints_rad=0.01, one_joint_rad=0.04, all_joints_limited_by="p",
                                    one_joint_limited_by="y")


def test_a_chassis_leg_is_sampled_along_the_drive(reset) -> None:
    far = {**reset, "base_x": reset["base_x"] + 1.0}
    assert len(list(sm.postures(reset, far, combo=False))) >= 50
    arms = {**far, ik.ARM_R[0]: reset[ik.ARM_R[0]] + 0.3}
    grid = list(sm.postures(reset, arms, combo=True))
    assert len(grid) >= sm.GRID * sm.GRID
    assert any(q["base_x"] == reset["base_x"] and q[ik.ARM_R[0]] == arms[ik.ARM_R[0]] for q in grid)   # arms first
    assert any(q["base_x"] == far["base_x"] and q[ik.ARM_R[0]] == reset[ik.ARM_R[0]] for q in grid)   # chassis first
