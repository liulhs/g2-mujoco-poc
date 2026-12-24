"""Tests of the flowing motion (flow.py): rounded corners, the time law and its limits, chassis legs, halts.

    .venv/bin/python -m pytest -q test_flow.py

No model is needed: the paths here are made up.
"""
from __future__ import annotations

import numpy as np
import pytest

import flow

D = len(flow.DOFS)
J0 = flow.NB                    # index of the first joint
LIMITS = dict(v=np.full(D - J0, 0.5), a=np.full(D - J0, 3.0), lin_v=0.5, lin_a=0.5, yaw_v=1.0, yaw_a=1.0)


def _w(*rows: dict) -> np.ndarray:
    """Postures from {index: value} dicts, each starting from the one before."""
    out, q = [], np.zeros(D)
    for r in rows:
        q = q.copy()
        for i, v in r.items():
            q[i] = v
        out.append(q)
    return np.array(out)


def _timed(W, blend, legs=(), stops=None, extra=None, limits=LIMITS) -> flow.Flow:
    F = flow.Flow(W, blend, list(legs))
    return flow.Flow(W, blend, list(legs), flow.time_law(F, stops or {}, limits, extra))


@pytest.fixture(scope="module")
def corner() -> flow.Flow:
    """Two joints, a right-angle corner in joint space, rounded."""
    return _timed(_w({}, {J0: 0.6}, {J0: 0.6, J0 + 1: 0.4}), [0.0, 0.1, 0.0])


def test_a_rounded_corner_stays_inside_what_it_says(corner):
    s = np.linspace(0.0, corner.S[-1], 4001)
    q = corner.at_s(s)[0][:, J0:J0 + 2]
    # distance of every path point from the two straight lines of the polyline
    off = np.minimum(np.hypot(np.clip(q[:, 0] - 0.6, 0, None), q[:, 1]) + np.abs(np.clip(q[:, 1], None, 0)),      # to the first line
                     np.hypot(q[:, 0] - 0.6, np.clip(-q[:, 1], 0, None)))                                           # to the second
    said = corner.corner_deviation(1)
    assert said[0] == pytest.approx(0.025) and said[1] == pytest.approx(0.025)       # |change of direction| * blend / 4
    assert off.max() <= np.hypot(*said[:2]) + 1e-9
    assert np.all(q[:, 0] <= 0.6 + 1e-12) and np.all(q[:, 1] >= -1e-12)               # inside the triangle of the waypoints
    # outside the blend the path is the polyline itself
    far = np.abs(s - corner.S[1]) > 0.1
    assert off[far].max() < 1e-12


def test_no_speed_step_at_a_waypoint_and_no_stop_there(corner):
    t = np.arange(0.0, corner.duration, 0.001)
    r = flow.rates(t, corner.at(t))
    i = int(np.argmin(np.abs(t - corner.t_at(corner.S[1]))))
    assert np.max(r["joint_v"][i]) > 0.1                                  # it passes the waypoint moving
    assert np.max(np.abs(np.diff(r["v"], axis=0))) < 3.0 * 0.001 * 1.05   # the velocity changes by acceleration only
    assert flow.halts(t, corner.at(t)) == []


def test_the_time_law_keeps_every_limit_and_rests_only_at_the_ends(corner):
    t = np.arange(0.0, corner.duration + 0.002, 0.002)
    r = flow.rates(t, corner.at(t))
    assert r["joint_v"].max() <= 0.5 + 1e-6 and r["joint_a"].max() <= 3.0 * 1.002
    assert r["joint_v"].max() > 0.49                                      # and uses them
    run = corner.runs[0]
    assert run["sdot"][0] == 0 and run["sdot"][-1] == 0 and np.all(run["sdot"][1:-1] > 0)


def test_a_corner_that_is_not_rounded_needs_a_stop():
    W = _w({}, {J0: 0.6}, {J0: 0.6, J0 + 1: 0.4})
    with pytest.raises(ValueError, match="without a stop"):
        _timed(W, [0.0, 0.0, 0.0])
    F = _timed(W, [0.0, 0.0, 0.0], stops={1: 0.5})
    assert len(F.runs) == 2 and F.runs[0]["hold"] == 0.5
    t = np.arange(0.0, F.duration, 0.002)
    found = flow.halts(t, F.at(t))
    assert len(found) == 1 and found[0]["s"] == pytest.approx(0.5, abs=0.1)
    assert F.heading_to(found[0]["t_start_s"] + 0.2) == "1"
    # a straight pass needs neither a blend nor a stop
    straight = _timed(_w({}, {J0: 0.3}, {J0: 0.6}), [0.0, 0.0, 0.0])
    assert len(straight.runs) == 1


def test_a_chassis_leg_starts_and_ends_at_rest_while_the_arms_go_on():
    # arms move during the whole path; the chassis translates only between waypoints 1 and 2
    W = _w({}, {J0: 0.3}, {J0: 0.6, 0: 0.8}, {J0: 0.9, 0: 0.8})
    F = _timed(W, [0.0, 0.1, 0.1, 0.0], legs=[(1, 2, "DRIVE")])
    t = np.arange(0.0, F.duration + 0.002, 0.002)
    q = F.at(t)
    r = flow.rates(t, q)
    assert r["lin_v"].max() <= 0.5 + 1e-6 and r["lin_a"].max() <= 0.5 * 1.002
    for k in (1, 2):                                                      # at both ends of the leg
        i = int(np.argmin(np.abs(t - F.t_at(F.S[k]))))
        assert r["lin_v"][i] < 0.01 and r["joint_v"][i].max() > 0.02      # the chassis is at rest, the arm is not
    assert np.all(np.diff(q[:, 0]) >= -1e-12)                             # the chassis never goes back
    before, after = t < F.t_at(F.S[1]) - 1e-3, t > F.t_at(F.S[2]) + 1e-3
    assert np.all(q[before, 0] == 0.0) and np.allclose(q[after, 0], 0.8)
    assert flow.halts(t, q) == []


def test_where_the_chassis_is_at_an_inner_waypoint_is_geometry():
    mid = 0.8 * float(flow.smoothstep(0.5))
    W = _w({}, {J0: 0.3, 0: mid}, {J0: 0.6, 0: 0.8})
    F = flow.Flow(W, [0.0, 0.05, 0.0], [(0, 2, "DRIVE")])
    assert F.at_s([F.S[1]])[0][0, 0] == pytest.approx(mid)
    W[1, 0] += 0.01
    with pytest.raises(ValueError, match="not where the leg has the chassis"):
        flow.Flow(W, [0.0, 0.05, 0.0], [(0, 2, "DRIVE")])


def test_a_leg_is_a_translation_or_a_turn_and_no_chassis_motion_is_outside_a_leg():
    W = _w({}, {0: 0.5, 2: 0.5})
    with pytest.raises(ValueError, match="neither a pure translation nor a pure turn"):
        flow.Flow(W, [0.0, 0.0], [(0, 1, "BOTH")])
    with pytest.raises(ValueError, match="outside every chassis leg"):
        flow.Flow(_w({}, {0: 0.5}), [0.0, 0.0], [])


def test_arms_at_rest_during_a_leg_and_two_legs_in_a_row():
    # a slide, then a turn, arms still: a pure chassis path; the arm then moves
    W = _w({}, {0: 1.0}, {0: 1.0, 2: 1.5}, {0: 1.0, 2: 1.5, J0: 0.4})
    F = _timed(W, [0.0, 0.0, 0.2, 0.0], legs=[(0, 1, "SLIDE"), (1, 2, "TURN")])
    assert list(F.arm_moves) == [False, False, True]
    assert F.len[0] == pytest.approx(1.0) and F.len[1] == pytest.approx(1.5)      # counted by the chassis: m, rad
    t = np.arange(0.0, F.duration + 0.002, 0.002)
    r = flow.rates(t, F.at(t))
    assert r["lin_a"].max() <= 0.5 * 1.002 and r["yaw_a"].max() <= 1.0 * 1.002 and r["yaw_v"].max() <= 1.0 + 1e-6
    # the fastest law of a 1 m slide at 0.5 m/s and 0.5 m/s^2 takes 3 s; this one is no faster and not much slower
    assert 3.0 / flow.SAFETY ** 0.5 - 0.05 <= F.t_at(F.S[1]) <= 3.3
    # the arm leaves before the turn has ended (its corner reaches back into the leg)
    i = int(np.argmin(np.abs(t - (F.t_at(F.S[2]) - 0.05))))
    assert r["joint_v"][i].max() > 0 and r["yaw_v"][i] > 0


def test_more_rows_and_caps_slow_the_motion():
    W = _w({}, {J0: 0.6})
    free = _timed(W, [0.0, 0.0])

    def capped(s):
        return np.zeros((len(s), 1)), np.ones((len(s), 1)), np.full((len(s), 1), 1.0), np.full(len(s), 0.2 ** 2)

    slow = _timed(W, [0.0, 0.0], extra=capped)
    t = np.arange(0.0, slow.duration + 0.002, 0.002)
    r = flow.rates(t, slow.at(t))
    assert r["joint_v"].max() <= 0.2 + 1e-6 and r["joint_a"].max() <= 1.0 * 1.002
    assert slow.duration > free.duration
    half = _timed(W, [0.0, 0.0], limits=dict(LIMITS, scale=np.array([0.5])))      # a plan slows a move down
    assert flow.rates(t, half.at(t))["joint_v"].max() <= 0.25 + 1e-6


def test_a_plan_file_gives_the_same_motion_back(corner):
    names = flow.DOFS
    wps = [dict(name=f"W{k}", kind="arm", joints=dict(zip(names, map(float, row)))) for k, row in enumerate(corner.W)]
    doc = dict(waypoints=wps, timing=dict(flow=corner.written()))
    again = flow.Flow.from_doc(doc)
    t = np.arange(0.0, corner.duration, 0.01)
    assert again.duration == pytest.approx(corner.duration, abs=1e-4)
    assert np.max(np.abs(again.at(t) - corner.at(t))) < 1e-5
    doc["timing"]["flow"]["runs"][0]["sdot"].pop(5)                       # speeds that are not on the path's grid
    with pytest.raises(ValueError, match="grid"):
        flow.Flow.from_doc(doc)
    doc["timing"]["flow"]["dofs"] = names[::-1]
    with pytest.raises(ValueError, match="other joints"):
        flow.Flow.from_doc(doc)


def test_chassis_legs_of_a_plans_waypoints():
    wps = [dict(name="CARRY", kind="arm"), dict(name="DRIVE", kind="drive"), dict(name="HOVER", kind="arm"),
           dict(name="BACK~1", kind="drive", chassis_leg="BACK"), dict(name="BACK", kind="drive", chassis_leg="BACK"),
           dict(name="SLIDE", kind="drive"), dict(name="TURN", kind="drive")]
    assert flow.chassis_legs(wps) == [(0, 1, "DRIVE"), (2, 4, "BACK"), (4, 5, "SLIDE"), (5, 6, "TURN")]


def test_phases_cover_the_motion_and_name_the_rests():
    F = _timed(_w({}, {J0: 0.6}, {J0: 0.6, J0 + 1: 0.4}), [0.0, 0.0, 0.0], stops={1: 0.5})
    ph = F.phases()
    assert [p[0] for p in ph] == ["1", "1", "2"]
    assert ph[0][1] == 0.0 and ph[-1][2] == pytest.approx(F.duration)
    assert all(a[2] == pytest.approx(b[1]) for a, b in zip(ph[:-1], ph[1:]))
    assert ph[1][2] - ph[1][1] == pytest.approx(0.5)


def _doc(F: flow.Flow, speed: float = 1.0) -> dict:
    """F as a plan file has it, with the speeds on its grid times `speed` and the limits F was made for."""
    wps = [dict(name=f"W{k}", kind="arm", joints=dict(zip(flow.DOFS, map(float, row)))) for k, row in enumerate(F.W)]
    fl = dict(F.written(), limits=dict(joint_v=0.5, body_v=0.5, joint_a=3.0, lin_v=0.5, lin_a=0.5, yaw_v=1.0, yaw_a=1.0))
    for r in fl["runs"]:
        r["sdot"] = [round(v * speed, 6) for v in r["sdot"]]
    return dict(waypoints=wps, timing=dict(flow=fl))


def test_the_peaks_of_a_motion_against_its_limits(corner):
    limits = _doc(corner)["timing"]["flow"]["limits"]
    reached = flow.peaks(corner)
    assert set(reached) == set(limits) and 0.45 < max(reached["joint_v"], reached["body_v"]) <= 0.5
    assert flow.above(reached, limits) == {}
    fast = flow.Flow.from_doc(_doc(corner, 1.5))                          # the same path, every speed half as high again
    over = flow.above(flow.peaks(fast), limits)
    assert over and all(v > limits[k] * 1.4 for k, v in over.items())
    assert {"joint_a"} <= set(over) and set(over) & {"joint_v", "body_v"}


def test_replay_refuses_a_plan_whose_stored_speeds_pass_the_limits_it_names(corner):
    replay = pytest.importorskip("replay")
    assert replay.flow_of(dict(waypoints=[], timing={})) is None            # not a flowing plan
    F = replay.flow_of(_doc(corner))
    assert F.duration == pytest.approx(corner.duration, abs=1e-4)
    with pytest.raises(SystemExit, match="stored in the plan is above the limits"):
        replay.flow_of(_doc(corner, 1.5))                                   # the limits still say 0.5 rad/s and 3 rad/s^2
    loud = _doc(corner, 1.5)
    loud["timing"]["flow"]["limits"].update(joint_v=0.75, body_v=0.75, joint_a=6.75)
    with pytest.raises(SystemExit, match="limits above this replay's"):      # and limits that say so are refused as before
        replay.flow_of(loud)


def test_a_rest_at_a_leg_end_brings_arms_and_chassis_to_rest_there_and_nowhere_else():
    # the arms move all the way; the chassis translates between waypoints 1 and 2
    W = _w({}, {J0: 0.3}, {J0: 0.6, 0: 0.8}, {J0: 0.6, J0 + 1: 0.3})
    legs = [(1, 2, "DRIVE")]
    through = _timed(W, [0.0, 0.1, 0.1, 0.0], legs=legs)
    rest = _timed(W, [0.0, 0.1, 0.0, 0.0], legs=legs, stops={2: 0.0})     # no rounded corner through the rest
    assert [(r["i0"], r["i1"], r["hold"]) for r in rest.runs] == [(0, 2, 0.0), (2, 3, 0.0)]
    assert rest.duration > through.duration
    t = np.arange(0.0, rest.duration + 0.002, 0.002)
    q = rest.at(t)
    r = flow.rates(t, q)
    i = int(np.argmin(np.abs(t - rest.t_at(rest.S[2]))))
    assert r["joint_v"][i].max() < 0.01 and r["lin_v"][i] < 0.01          # at rest at the leg end,
    assert np.allclose(q[i], W[2], atol=1e-4)                             # on the waypoint itself,
    j = int(np.argmin(np.abs(t - rest.t_at(rest.S[1]))))
    assert r["joint_v"][j].max() > 0.02                                   # and under way at the waypoint before
    assert r["joint_a"].max() <= 3.0 * 1.002 and r["lin_a"].max() <= 0.5 * 1.002
    assert flow.halts(t, q) == []                                         # a rest of 0 s is not a halt the eye sees
    with pytest.raises(ValueError, match="without a stop"):               # the corner taken out, the stop not named
        _timed(W, [0.0, 0.1, 0.0, 0.0], legs=legs)


def test_a_motion_that_is_not_numbers_is_refused(corner):
    W, blend = corner.W, corner.blend
    bad = W.copy()
    bad[1, J0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        flow.Flow(bad, blend, [])
    with pytest.raises(ValueError, match="one blend per waypoint"):
        flow.Flow(W, [0.0, np.nan, 0.0], [])
    with pytest.raises(ValueError, match="grid step"):
        flow.Flow(W, blend, [], ds=0.0)
    run = dict(corner.written()["runs"][0])
    run["from"] = run["frm"]
    for change, match in ((dict(hold_s=-0.5), "rest after the run"), (dict(hold_s=float("nan")), "rest after the run"),
                          (dict(sdot=run["sdot"][:-1]), "grid"), (dict(to=7), "not on this path"),
                          (dict(sdot=[v if k != 4 else float("nan") for k, v in enumerate(run["sdot"])]), "not a finite number")):
        with pytest.raises(ValueError, match=match):
            flow.Flow(W, blend, [], [dict(run, **change)])


def test_replay_refuses_a_broken_flowing_plan_with_a_message(corner):
    """Every one of these was an uncaught error, or was replayed, before."""
    replay = pytest.importorskip("replay")

    def changed(change) -> dict:
        doc = _doc(corner)
        change(doc["timing"]["flow"])
        return doc

    run = lambda fl: fl["runs"][0]                                        # noqa: E731
    cases = [
        (lambda fl: run(fl).update(hold_s=flow.MAX_REST + 0.5), "a rest is 0 to 10 s"),
        (lambda fl: run(fl).update(hold_s=-0.1), "a rest is 0 to 10 s"),
        (lambda fl: run(fl).update(hold_s=float("nan")), "a rest is 0 to 10 s"),
        (lambda fl: run(fl).update(hold_s="1"), "a rest is 0 to 10 s"),
        (lambda fl: fl.pop("limits"), "does not state its limits"),
        (lambda fl: fl["limits"].pop("yaw_a"), "does not state its limits"),
        (lambda fl: fl["limits"].update(joint_a=float("nan")), "does not state its limits"),
        (lambda fl: fl["limits"].update(lin_v=0.0), "does not state its limits"),
        (lambda fl: run(fl)["sdot"].__setitem__(5, float("nan")), "cannot be rebuilt: a speed .* not a finite number"),
        (lambda fl: run(fl)["sdot"].pop(5), "cannot be rebuilt: the speeds .* not on this path's grid"),
        (lambda fl: fl.update(ds=0.004), "cannot be rebuilt: the speeds .* not on this path's grid"),
        (lambda fl: fl.update(ds=float("nan")), "cannot be rebuilt: the grid step"),
        (lambda fl: fl["blend"].__setitem__(1, float("nan")), "cannot be rebuilt: one blend per waypoint"),
        (lambda fl: run(fl).pop("sdot"), "cannot be rebuilt: 'sdot' is missing"),
        (lambda fl: fl.pop("blend"), "cannot be rebuilt: 'blend' is missing"),
        (lambda fl: fl.update(runs=[]), "has no runs"),
        (lambda fl: fl.pop("runs"), "has no runs"),
    ]
    for change, match in cases:
        with pytest.raises(SystemExit, match=match):
            replay.flow_of(changed(change))
    short = _doc(_timed(corner.W, [0.0, 0.0, 0.0], stops={1: 0.0}))       # two runs; the second one lost
    short["timing"]["flow"]["runs"].pop()
    with pytest.raises(SystemExit, match="not at the plan's last waypoint"):
        replay.flow_of(short)
    lost = _doc(corner)
    lost["waypoints"][1]["joints"]["base_x"] = float("nan")
    with pytest.raises(SystemExit, match="cannot be rebuilt: .*finite"):
        replay.flow_of(lost)
    rests = _doc(corner)
    rests["timing"]["flow"]["runs"][0]["hold_s"] = flow.MAX_REST          # the longest rest is still a plan
    assert replay.flow_of(rests).duration == pytest.approx(corner.duration + flow.MAX_REST, abs=1e-4)
