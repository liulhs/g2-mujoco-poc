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


def _above(rig, here, ahead=0.86, z=1.34, pitch=-30.0):
    """Arm joints of a posture with the scoops higher and nose down, as over a bin."""
    base = {n: here[n] for n in ik.BASE}
    q = rig.solve_arms(base, ps.rel_targets(rig, base, ahead, z, dict(r=pitch, l=pitch)), here, Ctx())
    return {n: q[n] for n in ik.BODY + ik.ARM_L + ik.ARM_R + ik.HEAD}


def test_a_leg_with_moving_arms_must_leave_the_runner_room(rig, carry, monkeypatch):
    asked = []
    share = [0.9]

    def steady_share(rigs, qa, qb, ctx_for, combo):
        asked.append((qa, qb, combo))
        return share[0]

    monkeypatch.setattr(sync_margin, "steady_share", steady_share)
    P = _planner(rig, carry, bends=())
    here = P.q()
    pose = ps.base_q((ps.START[0] - 6.0, ps.START[1], 0.0))
    arms = {n: here[n] for n in ik.BODY + ik.ARM_L + ik.ARM_R + ik.HEAD}
    arms[R4], arms[L4] = here[R4] - 0.2, here[L4] + 0.2
    assert P.combo("BACK", "", pose, Ctx(), arms, "BEND") and not asked          # without --flow: nothing is asked
    monkeypatch.setattr(ps, "FLOW", True)
    P = _planner(rig, carry, bends=())
    assert not P.combo("BACK", "", pose, Ctx(), arms, "BEND")                    # the checks pass, the bound is too tight
    assert [w["name"] for w in P.wps] == ["CARRY"] and P.ok
    qa, qb, combo = asked[-1]
    assert combo and qa == here and qb[R4] == round(arms[R4], 5) and qb["base_x"] == round(pose["base_x"], 5)
    assert not P.flow_leg("BACK", "", pose, Ctx(), [{**here, R4: here[R4] - 0.1, L4: here[L4] + 0.1}, arms], "BEND")
    assert [w["name"] for w in P.wps] == ["CARRY"]
    share[0] = sync_margin.ABORT_SHARE                                           # just inside
    assert P.combo("BACK", "", pose, Ctx(), arms, "BEND")
    assert [w["name"] for w in P.wps] == ["CARRY", "BACK"]


def test_a_leg_over_the_wall_raises_and_lowers_the_scoops_away_from_the_bin(rig, carry, monkeypatch):
    monkeypatch.setattr(ps, "FLOW", True)
    asked = []
    monkeypatch.setattr(sync_margin, "steady_share", lambda rigs, qa, qb, ctx_for, combo: asked.append(1) or 0.3)
    P = _planner(rig, carry, bends=())
    P.carry_arms = {n: P.q()[n] for n in ik.BODY + ik.ARM_L + ik.ARM_R + ik.HEAD}
    here = P.q()
    up = _above(rig, here)
    tools = rig.tool["r"] + rig.tool["l"]

    def low(q):
        rig.set(q)
        return rig.low_point(tools)

    assert low({**here, **up}) > low(here) + 0.1
    pose = ps.base_q((ps.START[0] + 6.0, ps.START[1], 0.0))
    assert P.over_wall("IN", "", pose, Ctx(), up, "ABOVE", to_bin=True)
    assert [w["name"] for w in P.wps] == ["CARRY", "IN~1", "IN"] and all(w.get("chassis_leg") == "IN" for w in P.wps[1:])
    assert len(asked) == 2                                                       # each piece of the leg was asked about
    via, end = P.wps[1]["joints"], P.wps[2]["joints"]
    assert low(via) >= low(end) - 0.005                                          # raised on the first piece of the leg,
    assert here["base_x"] + 0.01 < via["base_x"] < pose["base_x"] - 0.01           # with the chassis still on its way
    W = [[w["joints"][n] for n in flow.DOFS] for w in P.wps]
    flow.Flow(W, [0.0, 0.01, 0.0], flow.chassis_legs(P.wps))                    # one leg, the posture on it
    # and away from the bin: the scoops stay up for the first piece
    assert P.over_wall("OUT", "", ps.base_q((ps.START[0], ps.START[1], 0.0)), Ctx(), P.carry_arms, "CARRY_AGAIN")
    assert [w["name"] for w in P.wps][3:] == ["OUT~1", "OUT"]
    assert low(P.wps[3]["joints"]) >= low(end) - 0.005 and low(P.wps[4]["joints"]) < low(end) - 0.1
    # no posture leaves the runner room: nothing is added
    monkeypatch.setattr(sync_margin, "steady_share", lambda *a: 0.9)
    P2 = _planner(rig, carry, bends=())
    assert not P2.over_wall("IN", "", pose, Ctx(), up, "ABOVE", to_bin=True)
    assert [w["name"] for w in P2.wps] == ["CARRY"] and P2.ok


def _wps(kinds: str, loaded: str = "", leg: dict | None = None) -> list[dict]:
    """Waypoints by kind (a: arm, d: drive), W0 first; `leg`: index -> chassis_leg name."""
    return [dict(name=f"W{k}", kind="drive" if c == "d" else "arm", **({"chassis_leg": leg[k]} if leg and k in leg else {}))
            for k, c in enumerate(kinds)]


def test_which_leg_ends_a_rule_rests_at():
    #            0123456789 10
    wps = _wps("aadaadddadd", leg={5: "OUT", 6: "OUT"})
    legs = flow.chassis_legs(wps)
    assert [(a, b) for a, b, _ in legs] == [(1, 2), (4, 6), (6, 7), (8, 9), (9, 10)]
    #         moves: 0   1   2   3    4     5     6    7   8   9
    gentle = ["", "", "", "", "rl", "rl", "r", "", "", ""]
    assert ps.flow_rests(wps, legs, gentle, "none") == []
    assert ps.flow_rests(wps, legs, gentle, "stations") == [2, 7]          # the arms go on alone from there; not the end
    assert ps.flow_rests(wps, legs, gentle, "loaded") == [6, 7]            # a scoop carries product into or out of it
    assert ps.flow_rests(wps, legs, gentle, "legs") == [2, 6, 7, 9]
    assert ps.flow_rests(wps, legs, gentle, "stations", inside=True) == [2, 7]
    assert ps.flow_rests(wps, legs, gentle, "loaded", inside=True) == [5, 6, 7]
    assert ps.flow_rests(wps, legs, gentle, "legs", inside=True) == [2, 5, 6, 7, 9]
    with pytest.raises(ValueError, match="one of none, stations, loaded, legs"):
        ps.flow_rests(wps, legs, gentle, "all")


def _leg_plan(rig, carry):
    """CARRY, a slide back with the elbows bending, a second bend alone, a slide on with the elbows straightening."""
    P = _planner(rig, carry, bends=())
    here = P.q()
    arms = {n: here[n] for n in ik.BODY + ik.ARM_L + ik.ARM_R + ik.HEAD}
    bent = {**arms, R4: here[R4] - 0.2, L4: here[L4] + 0.2}
    assert P.combo("BACK", "", ps.base_q((ps.START[0] - 6.0, ps.START[1], 0.0)), Ctx(), bent, "BEND")
    P.add("MORE", "", "arm", {**P.q(), ik.ARM_R[0]: P.q()[ik.ARM_R[0]] + 0.1}, Ctx())
    assert P.combo("ON", "", ps.base_q((ps.START[0] - 12.0, ps.START[1], 0.0)), Ctx(), arms, "STRAIGHT")
    P.add("LAST", "", "arm", {**P.q(), R4: P.q()[R4] - 0.1}, Ctx())
    assert P.ok and [w["name"] for w in P.wps] == ["CARRY", "BACK", "MORE", "ON", "LAST"]
    return P


def test_the_motion_rests_at_the_leg_ends_the_rule_names(rig, carry, monkeypatch):
    P = _leg_plan(rig, carry)
    doc, ok = ps._flow(P, P.wps, _segments(P))
    assert ok and doc["stops"] == [] and "rests" not in doc and len(doc["runs"]) == 1       # as before: one run
    assert {c["at"] for c in doc["corners"]} == {"BACK", "MORE", "ON"}

    monkeypatch.setattr(ps, "FLOW_RESTS", "legs")
    P2 = _leg_plan(rig, carry)
    segments = _segments(P2)
    doc2, ok2 = ps._flow(P2, P2.wps, segments)
    assert ok2 and [s["at"] for s in doc2["stops"]] == ["BACK", "ON"]
    assert all(s["rest_s"] == 0.0 and "--flow-rests legs" in s["why"] for s in doc2["stops"])
    assert doc2["rests"] == dict(rule="legs", at=ps.REST_RULES["legs"], inside_chassis_legs=False, waypoints=["BACK", "ON"])
    assert {c["at"] for c in doc2["corners"]} == {"MORE"}                     # no rounded corner through a rest
    assert doc2["blend"][1] == 0.0 and doc2["blend"][3] == 0.0 and doc2["blend"][2] == doc["blend"][2]
    assert [(r["frm"], r["to"]) for r in doc2["runs"]] == [(0, 1), (1, 3), (3, 4)]
    assert doc2["duration_s"] > doc["duration_s"]
    assert all(v <= ps.FLOW_LIMITS[k] * 1.002 for k, v in doc2["reached"].items())
    assert all(sg["driven"]["ok"] for sg in segments)
    # the motion the plan stores is at rest on those waypoints, and only passes the other one
    wps = [dict(name=w["name"], kind=w["kind"], joints=w["joints"]) for w in P2.wps]
    F = flow.Flow.from_doc(dict(waypoints=wps, timing=dict(flow=doc2)))
    t = np.arange(0.0, F.duration + 0.002, 0.002)
    q = F.at(t)
    speed = np.max(flow.rates(t, q)["joint_v"], axis=1)
    for k, still in ((1, True), (2, False), (3, True)):
        i = int(np.argmin(np.abs(t - F.t_at(F.S[k]))))
        assert (speed[i] < 0.01) == still
        if still:
            assert np.allclose(q[i], F.W[k], atol=1e-4)

    monkeypatch.setattr(ps, "FLOW_RESTS", "stations")                         # BACK and ON are both followed by an arm move
    P3 = _leg_plan(rig, carry)
    doc3, _ = ps._flow(P3, P3.wps, _segments(P3))
    assert [s["at"] for s in doc3["stops"]] == ["BACK", "ON"] and doc3["rests"]["rule"] == "stations"
    monkeypatch.setattr(ps, "FLOW_RESTS", "loaded")                           # nothing is loaded here: no rest
    P4 = _leg_plan(rig, carry)
    doc4, _ = ps._flow(P4, P4.wps, _segments(P4))
    assert doc4["stops"] == [] and doc4["rests"]["waypoints"] == [] and doc4["runs"] == doc["runs"]
