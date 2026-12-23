"""Tests of the parametric dig (scoop_skill.py): refusals, determinism and the limits of an accepted chain.

    G2_CAMERA=forearm .venv/bin/python -m pytest -q test_scoop_skill.py

They need the scoop files of G2/cad (not in git) and are skipped without them. Run them on their own: the model
module reads G2_TOOL when it is imported, so they cannot share a process with the Omnipicker model.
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
from scoop_skill import DigParams  # noqa: E402

LIMITS = {"parameters", "ik", "env", "self", "scoops", "food", "wrist", "coupled", "tilt", "shift", "pitch", "path",
          "joint", "plane", "idle", "com", "floor"}


@pytest.fixture(scope="module")
def rig():
    return ss.Rig(bin_height_in=30)


@pytest.fixture(scope="module")
def inner(rig):
    return rig.wc["bin_rim_z"] - rig.wc["bin_floor_z"]


@pytest.fixture(scope="module")
def good(rig, inner):
    """The default dig of the planner, near the top of a 30 in bin."""
    return ss.dig(rig, DigParams(surface_h=inner - 0.10, entry_x=0.45, entry_pitch_deg=-28, depth=0.08, push=0.14,
                                 exit_pitch_deg=-20))


@pytest.mark.parametrize("change, word", [
    (dict(arms="three"), "arms"),
    (dict(entry_pitch_deg=-5.0), "entry pitch"),
    (dict(exit_pitch_deg=15.0), "exit pitch"),
    (dict(entry_pitch_deg=-15.0, exit_pitch_deg=-25.0), "nose down with its load"),
    (dict(depth=0.0), "depth"),
    (dict(push=0.6), "push"),
    (dict(surface_h=5.0), "surface"),
    (dict(surface_h=0.05, depth=0.045), "bin floor"),
    (dict(entry_x=0.15), "near wall"),
    (dict(entry_x=1.0), "far wall"),
    (dict(entry_y=0.40), "side wall"),
])
def test_bad_parameters_are_refused_before_any_solve(rig, inner, change, word):
    p = DigParams(**{**dict(surface_h=inner - 0.10, entry_x=0.45, entry_pitch_deg=-28, depth=0.08, push=0.14,
                            exit_pitch_deg=-20), **change})
    res = ss.dig(rig, p)
    assert not res.ok and res.refusal.limit == "parameters" and res.waypoints == []
    assert word in res.refusal.detail


def test_written_params_carry_idle_only_when_it_is_not_the_default():
    """A plan made with the default idle arm records what it did before `idle` existed (same plan hash)."""
    p = DigParams(surface_h=0.4, entry_x=0.3)
    before = {k: v for k, v in vars(p).items() if k != "idle"}
    assert p.written() == before and list(p.written()) == list(before)          # same keys, same order
    assert DigParams(surface_h=0.4, entry_x=0.3, arms="right").written() == {**before, "arms": "right"}
    tucked = DigParams(surface_h=0.4, entry_x=0.3, arms="right", idle="tucked").written()
    assert tucked["idle"] == "tucked" and DigParams(**tucked).idle == "tucked"
    assert DigParams(**p.written()) == p                                        # a missing idle reads as "above"


def test_a_dig_out_of_reach_names_its_limit(rig, inner):
    res = ss.dig(rig, DigParams(surface_h=inner - 0.55, entry_x=0.45, entry_pitch_deg=-28, depth=0.08, push=0.14,
                                exit_pitch_deg=-20))
    assert not res.ok
    assert res.refusal.limit in LIMITS - {"parameters"}
    assert res.refusal.stage and res.refusal.detail
    assert res.refusal.value is not None and res.refusal.required is not None
    assert len(res.tried) == len(ss.STANDOFFS) and not any(t["ok"] for t in res.tried)
    # an IK refusal says what holds the arm back: a pair with its distance, a joint, or a torso cap
    if res.refusal.limit == "ik":
        assert "held back by" in res.refusal.detail


def test_accepted_chain_order_and_station(rig, good):
    assert good.ok, good.refusal
    names = [w["name"].split("~")[0] for w in good.waypoints]
    order = ["ABOVE", "HOVER", "PLUNGE", "PUSH", "TURN", "LIFT", "TURN_UP", "CLEAR"]
    assert names[0] == "ABOVE" and names[-1] == "CLEAR"
    assert [order.index(n) for n in names] == sorted(order.index(n) for n in names)
    for w in good.waypoints:                                    # the chassis does not move during the dig
        assert all(w["q"][n] == good.station[n] for n in ik.BASE)
    loaded = [w["loaded"] for w in good.waypoints]
    push_end = len(names) - 1 - names[::-1].index("PUSH")           # the load is on board from the end of the push
    assert loaded.index(True) == push_end and all(loaded[push_end:])


def test_accepted_chain_keeps_every_limit_by_the_model_checker(rig, good):
    """Measured again with ik.Checker alone, not with the skill's own report."""
    chk, R = rig.chk, rig.rules
    relax = ik.dig_relax(R.floor)
    lo, hi = ik.bounds(rig.model, ik.BODY[:3] + ik.ARM_R + ik.ARM_L)
    for w in good.waypoints:
        chk.set_q(w["q"])
        for group in ("env", "self", "hand"):
            c = chk.clearance(group, 1.0, relax if group == "env" else None)
            assert c.ok(), (w["name"], group, chk.pair_names(c.pair), c.distance, c.required)
        assert chk.coupled_violation() <= 1e-3
        tilt, shift = chk.torso_state()
        assert np.degrees(tilt) <= R.tilt_deg + 0.5 and shift <= R.shift + 0.01
        x = np.array([w["q"][n] for n in ik.BODY[:3] + ik.ARM_R + ik.ARM_L])
        assert np.all(x >= lo - 1e-9) and np.all(x <= hi + 1e-9), w["name"]
        assert ik.on_robot_branch(w["q"])


def test_walls_keep_50_mm_and_only_the_floor_is_relaxed(rig, good):
    chk, wc = rig.chk, rig.wc
    walls = [(a, b) for a, b in chk.env_pairs() if "wall" in rig.model.geom(b).name]
    for w in good.waypoints:
        chk.set_q(w["q"])
        assert chk.min_distance(walls, 1.0)[0] >= ik.ENV_CLEARANCE, w["name"]
    # the same posture pushed sideways toward a side wall is refused for that wall, digging or not
    w = next(x for x in good.waypoints if x["name"] == "PUSH")
    q = {**w["q"], "base_y": w["q"]["base_y"] + (wc["bin_y"][1] - wc["bin_y"][0]) / 2 - ss.LAT - 0.10}
    rep = rig.report(q, None, w["ctx"], "shifted")
    assert rep["refusal"] is not None and rep["refusal"].limit == "env" and "bin_wall" in rep["refusal"].detail


def test_pitch_and_lip_of_the_accepted_chain(rig, good):
    p, wc = good.params, rig.wc
    carry = rig.tools["r"]["carry_pitch_deg"]
    for w in good.waypoints:
        rig.set(w["q"])
        for s in "rl":
            assert abs(rig.pitch_deg(s) - w["targets"][s].pitch_deg) <= rig.rules.pitch_tol_deg
            if w["loaded"]:
                assert p.entry_pitch_deg - 2.0 <= rig.pitch_deg(s) <= carry + 2.0
    rig.set(good.waypoints[0]["q"])
    assert rig.bowl("r")[0][2] > wc["bin_rim_z"] + 0.10                   # starts above the rim
    push = next(w for w in good.waypoints if w["name"] == "PUSH")
    rig.set(push["q"])
    lip = rig.bowl("r")[0]
    assert abs((wc["bin_floor_z"] + p.surface_h - lip[2]) - p.depth) <= rig.rules.lip_tol      # the asked depth
    rig.set(good.waypoints[-1]["q"])
    for s in "rl":
        assert rig.bowl(s)[0][2] >= wc["bin_rim_z"] + p.clear_above_rim - rig.rules.lip_tol
        assert abs(rig.pitch_deg(s) - carry) <= rig.rules.pitch_tol_deg


def test_same_parameters_same_chain(rig, good):
    again = ss.dig(rig, good.params)
    assert again.ok and len(again.waypoints) == len(good.waypoints)
    for a, b in zip(good.waypoints, again.waypoints):
        assert a["name"] == b["name"]
        assert all(a["q"][n] == b["q"][n] for n in a["q"])
    assert again.station == good.station and again.summary == good.summary


def test_refusal_is_deterministic_too(rig, inner):
    p = DigParams(surface_h=inner - 0.55, entry_x=0.45, entry_pitch_deg=-28, depth=0.08, push=0.14, exit_pitch_deg=-20,
                  standoff=0.445)
    assert str(ss.dig(rig, p).refusal) == str(ss.dig(rig, p).refusal)


def test_one_arm_stands_off_centre(rig, inner):
    res = ss.dig(rig, DigParams(surface_h=inner - 0.10, entry_x=0.45, entry_pitch_deg=-28, depth=0.08, push=0.14,
                                exit_pitch_deg=-20, arms="right"))
    yc = 0.5 * (rig.wc["bin_y"][0] + rig.wc["bin_y"][1])
    assert res.station["base_y"] == pytest.approx(yc + ss.LAT)
    assert res.ok or res.refusal.limit in LIMITS
    if res.ok:                                           # the right lip is on the stroke's line, the left one waits above
        push = next(w for w in res.waypoints if w["name"] == "PUSH")
        rig.set(push["q"])
        assert rig.bowl("r")[0][1] == pytest.approx(yc, abs=rig.rules.lip_tol)
        assert rig.bowl("l")[0][2] > rig.wc["bin_rim_z"]


def test_prune_keeps_the_ends_and_a_passing_chain(rig, good):
    short = ss.prune(rig, good.waypoints, ("r", "l"))
    assert short[0] is good.waypoints[0] and short[-1] is good.waypoints[-1]
    assert len(short) <= len(good.waypoints)
    assert "PUSH" in [w["name"] for w in short]
    for a, b in zip(short[:-1], short[1:]):
        assert rig.move(a["q"], b["q"], b["ctx"], "", 25, line=False)["refusal"] is None
