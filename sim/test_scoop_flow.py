"""Tests of the flowing scoop cycle in the planner (plan_scoop.py --flow): where it starts, how its corners are
sized, and that the path really driven is what gets checked.

    G2_CAMERA=forearm .venv/bin/python -m pytest -q test_scoop_flow.py

They need the scoop files of G2/cad (not in git) and are skipped without them. Run them on their own (see
test_scoop_skill.py).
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

import flow  # noqa: E402
import ik  # noqa: E402
import plan_scoop as ps  # noqa: E402
import scoop_skill as ss  # noqa: E402
import sync_margin  # noqa: E402
from scoop_skill import Ctx  # noqa: E402

R4, L4 = ik.ARM_R[3], ik.ARM_L[3]


@pytest.fixture(scope="module")
def rig():
    r = ss.Rig(bin_height_in=30)
    r.solve_spare = ps.SOLVE_SPARE
    return r


@pytest.fixture(scope="module")
def carry(rig):
    """(reset posture, carry posture) at the start place."""
    start = ps.base_q(ps.START)
    q_carry = rig.solve_arms(start, ps.rel_targets(rig, start, ps.CARRY_AHEAD, ps.CARRY_Z), ss.seed_q("carry"), Ctx())
    return {**rig.head, **start, **{n: 0.0 for n in ik.BODY}, **ik.RESET_POSE}, q_carry


def _planner(rig, carry, bends=(0.10, 0.0, 0.12)):
    """A planner with a short arm path from the cycle's first posture: both elbows bend, straighten, bend."""
    P = ps.Planner(rig, None, ("r", "l"))
    q = ps.carry_end(*carry, ps.base_q((ps.START[0], ps.START[1], 0.0)))
    P.add("CARRY", "", "arm", q, Ctx())
    for k, bend in enumerate(bends):
        P.add(f"W{k + 1}", "", "arm", {**q, R4: q[R4] - bend, L4: q[L4] + bend, ik.ARM_R[0]: q[ik.ARM_R[0]] + 0.05 * (k % 2)}, Ctx())
    assert P.ok
    return P


def _segments(P, weight=3.0):
    return [dict(frm=a["name"], to=b["name"], kind="arm", sync=dict(rows=[[weight] * len(sync_margin.JOINTS)]))
            for a, b in zip(P.wps[:-1], P.wps[1:])]


def test_the_cycle_starts_in_the_carry_posture_facing_the_bin(carry):
    q_reset, q_carry = carry
    facing = ps.base_q((ps.START[0], ps.START[1], 0.0))
    q = ps.carry_end(q_reset, q_carry, facing)
    assert q["base_yaw"] == 0.0 and q["base_x"] == facing["base_x"] and q["base_y"] == facing["base_y"]
    assert all(q[n] == q_carry[n] for n in ik.BODY + ik.ARM_L + ik.ARM_R)       # torso and arms: the carry posture
    assert all(q[n] == q_reset[n] for n in ik.HEAD)
    assert max(abs(q[n] - ik.RESET_POSE[n]) for n in ik.ARM_L + ik.ARM_R) > 0.5   # not the reset pose


def test_leg_time_is_the_fastest_ramp_at_the_chassis_limits():
    a = dict(base_x=0.0, base_y=0.0, base_yaw=0.0)
    assert ps.leg_time(a, dict(a, base_x=1.0)) == pytest.approx(3.0)            # 0.5 m/s, 0.5 m/s^2
    assert ps.leg_time(a, dict(a, base_y=0.18)) == pytest.approx(2 * np.sqrt(0.18 / 0.5))
    assert ps.leg_time(a, dict(a, base_yaw=np.pi / 2)) == pytest.approx(np.pi / 2 + 1.0)


def test_given_postures_are_checked_instead_of_the_straight_line(rig, carry):
    P = _planner(rig, carry)
    a, b = P.wps[0]["joints"], P.wps[1]["joints"]
    assert P.leg(a, b, "arm", Ctx(), "")["ok"]
    mid = {n: 0.5 * (a[n] + b[n]) for n in a}
    assert P.leg(a, b, "arm", Ctx(), "", [("driven", mid)])["ok"]
    crossed = {**mid, ik.ARM_R[2]: mid[ik.ARM_R[2]] + 1.5}                      # the right forearm swung into the left arm
    pc = P.leg(a, b, "arm", Ctx(), "", [("driven", mid), ("driven", crossed)])
    assert not pc["ok"] and "driven" in pc["failed"]


def test_corners_use_at_most_their_share_of_the_bound(rig, carry):
    P = _planner(rig, carry)
    doc, ok = ps._flow(P, P.wps, _segments(P))
    assert ok and doc["stops"] == [] and doc["halts"] == []
    assert len(doc["corners"]) == 2
    assert all(c["share_of_the_bound"] <= ps.ROUND_SHARE + 1e-3 for c in doc["corners"])
    assert all(v <= ps.FLOW_LIMITS[k] * 1.002 for k, v in doc["reached"].items())
    wide = {c["at"]: c["blend"] for c in doc["corners"]}
    # a tighter bound: smaller corners, a slower pass, still no stop
    P2 = _planner(rig, carry)
    doc2, ok2 = ps._flow(P2, P2.wps, _segments(P2, weight=60.0))
    assert ok2 and doc2["stops"] == []
    assert all(c["blend"] < wide[c["at"]] for c in doc2["corners"])
    assert all(c["share_of_the_bound"] <= ps.ROUND_SHARE + 1e-3 for c in doc2["corners"])
    assert doc2["duration_s"] > doc["duration_s"]


def test_a_move_without_a_bound_gets_a_stop_with_its_reason(rig, carry):
    P = _planner(rig, carry)
    segments = _segments(P)
    segments[1]["sync"]["rows"] = None
    doc, ok = ps._flow(P, P.wps, segments)
    assert [s["at"] for s in doc["stops"]] == ["W1", "W2"] and all("no in-step bound" in s["why"] for s in doc["stops"])
    assert len(doc["runs"]) == 3


def test_the_driven_path_is_checked_and_recorded_per_move(rig, carry):
    P = _planner(rig, carry)
    segments = _segments(P)
    doc, ok = ps._flow(P, P.wps, segments)
    assert ok and all(sg["driven"]["ok"] and sg["driven"]["postures"] > 5 for sg in segments)
    assert doc["checked"]["postures"] == sum(sg["driven"]["postures"] for sg in segments)
    # the motion the plan stores is the one that was checked
    wps = [dict(name=w["name"], kind=w["kind"], joints=w["joints"]) for w in P.wps]
    F = flow.Flow.from_doc(dict(waypoints=wps, timing=dict(flow=doc)))
    assert F.duration == pytest.approx(doc["duration_s"], abs=0.01)
    # a rule the rounded path breaks: a pitch band of the loaded scoops that the waypoints themselves do not keep
    P3 = _planner(rig, carry, bends=(0.10, 0.45, 0.12))
    for w in P3.wps:
        w["loaded"] = True
    doc3, ok3 = ps._flow(P3, P3.wps, _segments(P3))
    assert not ok3 and not all(sg["ok"] for sg in [s["driven"] for s in _attach(P3, doc3)])


def _attach(P, doc):
    """The driven checks of a second run of the same waypoints (the first one's are in the segments it was given)."""
    segments = _segments(P)
    ps._flow(P, P.wps, segments)
    return segments


def test_arms_across_two_legs_leave_nothing_behind_when_the_second_fails(rig, carry, monkeypatch):
    P = _planner(rig, carry, bends=())
    here = P.q()
    first = ("SLIDE", "", {**ps.base_q((ps.START[0], ps.START[1] - 4.0, 0.0))})
    second = ("TURN", "", {**first[2], "base_yaw": 0.3})
    arms = {n: here[n] for n in ik.BODY + ik.ARM_L + ik.ARM_R + ik.HEAD}
    arms[R4], arms[L4] = here[R4] - 0.2, here[L4] + 0.2
    assert P.across(first, second, Ctx(), arms, "BEND")
    names = [w["name"] for w in P.wps]
    assert names == ["CARRY", "SLIDE", "TURN"]
    mid = P.wps[1]["joints"]
    share = (mid[R4] - here[R4]) / (arms[R4] - here[R4])
    t1, t2 = ps.leg_time(here, first[2]), ps.leg_time(first[2], second[2])
    assert share == pytest.approx(t1 / (t1 + t2), abs=1e-3)                    # cut by the time each leg takes
    assert flow.chassis_legs(P.wps) == [(0, 1, "SLIDE"), (1, 2, "TURN")]
    P2 = _planner(rig, carry, bends=())
    real = P2.combo
    monkeypatch.setattr(P2, "combo", lambda name, *a, **k: name != "TURN" and real(name, *a, **k))
    assert not P2.across(first, second, Ctx(), arms, "BEND")
    assert [w["name"] for w in P2.wps] == ["CARRY"] and P2.ok


def test_a_leg_with_several_arm_postures_has_the_chassis_where_the_flow_drives_it(rig, carry):
    P = _planner(rig, carry, bends=())
    here = P.q()
    pose = ps.base_q((ps.START[0] - 6.0, ps.START[1], 0.0))
    qs = [{**here, R4: here[R4] - 0.1, L4: here[L4] + 0.1}, {**here, R4: here[R4] - 0.1, L4: here[L4] + 0.1, ik.ARM_R[0]: here[ik.ARM_R[0]] + 0.3}]
    assert P.flow_leg("BACK", "", pose, Ctx(), qs, "BEND")
    assert [w["name"] for w in P.wps] == ["CARRY", "BACK~1", "BACK"] and all(w.get("chassis_leg") == "BACK" for w in P.wps[1:])
    inner = P.wps[1]["joints"]["base_x"]
    want = here["base_x"] + float(flow.smoothstep(0.1 / 0.4)) * (pose["base_x"] - here["base_x"])
    assert inner == pytest.approx(want, abs=2e-5)
    W = [[w["joints"][n] for n in flow.DOFS] for w in P.wps]
    flow.Flow(W, [0.0, 0.01, 0.0], flow.chassis_legs(P.wps))                    # accepted: one leg, the waypoint on it
