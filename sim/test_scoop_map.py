"""Tests of scoop_map.py. The geometry helpers need no robot model; the searches use the scoop files of G2/cad
(not in git) and are skipped without them.

    G2_CAMERA=forearm .venv/bin/python -m pytest -q test_scoop_map.py
"""
from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("G2_TOOL", "revf2_a")
os.environ.setdefault("G2_CAMERA", "forearm")

import scoop_map as sm  # noqa: E402


def test_candidates_put_the_entry_before_the_push_end():
    for c in sm.candidates((-20, -40), (0.5, 0.7)):
        run = c["push"] + c["depth"] / np.tan(np.radians(-c["entry_pitch_deg"]))
        assert c["entry_x"] == pytest.approx(c["end_u"] - run, abs=1e-3)
    assert len(sm.candidates((-20, -40), (0.5, 0.7))) == 4


def test_exit_is_never_steeper_than_the_entry():
    assert sm.exits_for(-20.0, (-20.0, -30.0, 0.0)) == [-20.0, 0.0]
    assert sm.exits_for(-40.0, (-20.0, -30.0)) == [-20.0, -30.0]
    assert sm.exits_for(-15.0, (-20.0, -30.0)) == [-15.0]


def test_levels_go_from_the_top_down_and_stop_above_the_floor():
    lv = sm.levels(1.0, 0.1)
    assert lv[0] == 0.1 and lv == sorted(lv) and lv[-1] < 1.0 - sm.STROKE["depth"]


def test_remaining_level_trough_and_slopes():
    flat = sm.remaining(1.0, 1.0, 0.3, 0.0, 1.0, 30.0)
    assert flat["share"] == pytest.approx(0.3, abs=1e-3) and flat["level_share"] == pytest.approx(0.3)
    part = sm.remaining(1.0, 1.0, 0.3, 0.2, 0.6, 30.0)
    steep = sm.remaining(1.0, 1.0, 0.3, 0.2, 0.6, 35.0)
    assert 0.3 < part["share"] < steep["share"] < 1.0
    assert part["z"].max() <= 1.0 + 1e-12                                   # never above the rim
    assert part["z"][-1] == pytest.approx(0.3 + 0.4 * np.tan(np.radians(30.0)), abs=5e-3)
    sill = sm.remaining(1.0, 1.0, 0.3, 0.5, 0.6, 30.0, sill_h=0.35)
    assert sill["z"][0] == pytest.approx(0.35) and sill["share"] < sm.remaining(1.0, 1.0, 0.3, 0.5, 0.6, 30.0)["share"]


def _cell(u0, u1, y, lip, half=0.2):
    return dict(ok=True, u0=u0, u1=u1, entry_y=y, half=half, lip_h=lip, end_u=u1)


def test_remainder_3d_counts_slopes_to_walls_and_corners():
    full = sm.remainder_3d([dict(cells=[_cell(0.0, 1.0, 0.0, 0.1, half=0.5)])], 1.0, 1.0, 1.0, 30.0)
    assert full["share"] == pytest.approx(0.1, abs=1e-6)
    strip = sm.remainder_3d([dict(cells=[_cell(0.2, 0.6, 0.0, 0.1)])], 1.0, 1.0, 1.0, 30.0)
    assert 0.1 < strip["share"] < 0.5
    assert strip["z"][-1, -1] == strip["z"].max()                           # the far corner keeps the most
    assert strip["z"][-1, -1] == pytest.approx(0.1 + np.tan(np.radians(30.0)) * np.hypot(0.4, 0.3), abs=0.01)
    two = sm.remainder_3d([dict(cells=[_cell(0.2, 0.6, 0.0, 0.1), _cell(0.2, 0.6, 0.25, 0.1)])], 1.0, 1.0, 1.0, 30.0)
    assert two["share"] < strip["share"]                                     # a strip beside it, mirrored, takes more
    none = sm.remainder_3d([dict(cells=[dict(ok=False, end_u=0.5, entry_y=0.0)])], 1.0, 1.0, 1.0, 30.0)
    assert none["share"] == pytest.approx(1.0)


def test_peel_schedule_lowers_the_sill_only_when_it_must():
    row = lambda h, sill: dict(surface_h=h, sill_h=sill, lip_h=None if sill is None else h - 0.06)   # noqa: E731
    rows = [row(1.1, 0.9), row(1.0, 0.9), row(0.9, 0.9), row(0.8, 0.9), row(0.7, 0.8), row(0.6, 0.7), row(0.5, None),
            row(0.4, 0.5)]
    sched = sm.peel_schedule(rows, 0.9)
    assert [s["sill_h"] for s in sched] == [0.9, 0.7]
    assert (sched[0]["from_surface_h"], sched[0]["to_surface_h"]) == (1.1, 0.8)
    assert (sched[1]["from_surface_h"], sched[1]["to_surface_h"]) == (0.7, 0.6)        # stops at the level with no chain
    for s in sched[1:]:
        assert s["sill_h"] >= s["from_surface_h"] - 1e-9                    # never under the product at the opening


def test_combine_joins_levels_and_never_leaves_more():
    bin_ = dict(bin_size_in=[42, 50], inner_height=1.0, inner_length=1.0, inner_width=1.0, arms="both", cutout_w_in=32, rules={})
    a = dict(bin_, name="a", levels=[dict(surface_h=0.6, cells=[_cell(0.2, 0.6, 0.0, 0.5)])])
    b = dict(bin_, name="b", arms="right", levels=[dict(surface_h=0.2, cells=[_cell(0.2, 0.6, 0.3, 0.1, half=0.09)])])
    for c in (a, b):
        c["share"] = {"30": sm.remainder_3d(c["levels"], 1.0, 1.0, 1.0, 30.0)["share"]}
    both = sm.combine([a, b], "ab")
    assert [lv["surface_h"] for lv in both["levels"]] == [0.6, 0.2] and both["arms"] == "both+right"
    assert both["share"]["30"] <= min(a["share"]["30"], b["share"]["30"]) and both["combined"] == ["a", "b"]
    assert both["share_if_edges_reached"]["30"] <= both["share"]["30"] + 1e-12
    for other in (dict(b, inner_length=1.2), dict(b, cutout_w_in=20), dict(b, rules=dict(tilt_deg=20))):
        with pytest.raises(ValueError):
            sm.combine([a, other], "x")


class _FakeRig:
    bin_height_in = 30.0


def test_zone_tries_every_cell_and_retries_the_edge(monkeypatch):
    """With a stub in place of the chain search: no row stops at its first failure, a cell next to a reached one is
    tried again with the larger budget, and the zone grows from what the retry finds."""
    ss = pytest.importorskip("scoop_skill")
    monkeypatch.setattr(ss, "seed_names", lambda rig: ["stored"])
    calls = []

    def finder(rig, h, u, y, arms, idle, seeds, n, pairs, spares, standoffs):
        calls.append((u, y, n, len(spares)))
        if abs(y) > 0.2:
            return dict(state="not_tried", tries=0, limit=["parameters"])
        hard = (u, y) in ((0.6, 0.0), (0.7, 0.0))                      # found only with the edge budget
        if u <= 0.5 or (hard and n >= 100) or (u, y) == (0.7, 0.1):
            return dict(state="reached", tries=1 if not hard else n, u0=u - 0.2, u1=u, lip_h=h - 0.06, q_push={"j": u})
        return dict(state="not_found", tries=n, limit=["reach"])

    cells = sm.zone(_FakeRig(), 0.5, [0.4, 0.5, 0.6, 0.7, 0.8], [0.0, 0.1, 0.3], finder=finder, log=lambda s: None,
                    quick_tries=10, edge_tries=100)
    by = {(c["end_u"], c["entry_y"]): c for c in cells}
    assert len(cells) == 15 and {c["state"] for c in cells} == {"reached", "not_found", "not_tried"}
    assert by[(0.7, 0.1)]["ok"]                                         # behind a failed cell of its row, still tried
    assert by[(0.6, 0.0)]["ok"] and by[(0.6, 0.0)]["tries"] == 110      # found on the edge retry: quick + edge tries
    assert by[(0.7, 0.0)]["ok"]                                         # became an edge only after (0.6, 0) was found
    assert by[(0.8, 0.0)]["state"] == "not_found" and by[(0.8, 0.0)]["edge"] and by[(0.8, 0.0)]["tries"] == 110
    assert by[(0.6, 0.1)]["edge"] and by[(0.4, 0.3)]["state"] == "not_tried" and not by[(0.4, 0.3)]["edge"]
    assert any(n == 100 for *_, n, spares in calls)
    one = sm.zone(_FakeRig(), 0.5, [0.4], [0.0, 0.1], arms="right", finder=finder, log=lambda s: None)
    assert sorted(c["entry_y"] for c in one) == [-0.1, 0.0, 0.1]        # one arm: both sides
    low = sm.zone(_FakeRig(), 0.3, [0.8, 0.9], [0.0], finder=finder, log=lambda s: None, quick_tries=10, edge_tries=100,
                  reached_above=[(0.9, 0.0)])
    assert [(c["end_u"], c["edge"], c["tries"]) for c in low] == [(0.8, False, 10), (0.9, True, 110)]   # reached one level up
    lv = [dict(surface_h=0.5, cells=cells)]
    more = sm.with_edges_reached(lv)
    assert sum(c["ok"] for c in more[0]["cells"]) == sum(c["ok"] or c["edge"] for c in cells)
    assert sm.remainder_3d(more, 1.0, 1.0, 1.0, 30.0)["share"] < sm.remainder_3d(lv, 1.0, 1.0, 1.0, 30.0)["share"]


def test_limit_of_names_the_pair_or_the_cap():
    a = sm.limit_of("PUSH: ik 0.031 (needs 0.01) lip 31 mm from its target, right scoop; held back by torso tilt 9.8 deg; "
                    "env 54 mm (body_link5_convex_0 x bin_wall_w) [chassis 445 mm from the bin]")
    assert a.startswith("PUSH: ") and "torso tilt 9.8 deg" in a and "body_link5_convex_0 x bin_wall_w" in a
    b = sm.limit_of("HOVER -> PLUNGE: env 0.04984 (needs 0.05) fcam_l_bracket_envelope_5 x bin_wall_w [indep] [chassis 445 mm]")
    assert "env 50 mm, needs 50" in b and "fcam_l_bracket_envelope_5 x bin_wall_w" in b
    assert "tilt" in sm.limit_of("ABOVE -> HOVER: tilt 10.77 (needs 10.5) [indep] [chassis 445 mm from the bin]")


def test_table_has_one_row_per_case_and_handles_no_chain():
    ok = dict(name="a", tool="t", bin_size_in=[42, 50], cutout_w_in=0, arms="both", inner_height=1.2, next_step_down=[],
              deepest=dict(surface_below_rim=0.3, lip_below_rim=0.36, lip_above_floor=0.84, level_share=0.7,
                           share={"30": 0.79, "35": 0.81}, cand=dict(entry_pitch_deg=-40, end_u=0.65), exit_pitch_deg=-20,
                           standoff=0.445, lip_below_sill=None))
    none = dict(name="b", tool="t", bin_size_in=[42, 50], cutout_w_in=0, arms="both", inner_height=1.2)
    lines = sm.table([ok, none]).strip().split("\n")
    assert len(lines) == 4 and all(line.count("|") == lines[0].count("|") for line in lines)
    assert "| 360 |" in lines[2] and "79% to 81%" in lines[2] and "none" in lines[3]


# ---- with the robot model ------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ss():
    import g2_model
    try:
        g2_model.load_tool_proxy("r")
    except (FileNotFoundError, ValueError) as exc:
        pytest.skip(f"scoop files not available: {exc}")
    import scoop_skill
    return scoop_skill


@pytest.fixture(scope="module")
def cut_rig(ss):
    """A made-up bin: 46 in high, 42 x 50 in, with a 32 in cutout whose sill is 27.5 in above the room floor."""
    return ss.Rig(bin_height_in=46, bin_size_in=(42, 50), cutout=dict(w=32.0, side="w", sill=27.5))


def test_rig_reads_a_wall_with_a_cutout(ss, cut_rig):
    wc = cut_rig.wc
    assert wc["cutout"]["side"] == "w" and wc["cutout"]["sill_z"] == pytest.approx(27.5 * ss.IN)
    assert wc["cutout"]["span"][1] - wc["cutout"]["span"][0] == pytest.approx(32.0 * ss.IN)
    assert wc["bin_x"][1] - wc["bin_x"][0] == pytest.approx(41.0 * ss.IN) and wc["bin_rim_z"] == pytest.approx(46 * ss.IN)
    names = [cut_rig.model.geom(g).name for g in cut_rig.chk.env_geoms]
    assert "bin_wall_w_sill" in names and "bin_wall_w" not in names


def test_chain_at_with_a_low_sill_is_complete_and_keeps_the_walls(ss, cut_rig):
    import ik
    inner = cut_rig.wc["bin_rim_z"] - cut_rig.wc["bin_floor_z"]
    res = sm.chain_at(cut_rig, inner - 0.60, cands=sm.candidates((-30.0,), (0.55,)), exit_pitches=(-20.0,))
    assert res["found"], res["refusals"]
    f = res["found"]
    assert f["summary"]["deepest_lip_above_floor"] == pytest.approx(0.60 - sm.STROKE["depth"], abs=1e-3)
    assert f["path"][0]["z_r"] > inner and f["path"][-1]["z_r"] > inner            # from above the rim to above the rim
    assert min(r["z_r"] for r in f["path"]) == pytest.approx(0.54, abs=0.012)
    # the same chain again from the skill, measured with the model's checker alone: walls and sill keep 50 mm
    r = ss.dig(cut_rig, ss.DigParams(**f["params"]))
    walls = [(a, b) for a, b in cut_rig.chk.env_pairs() if "wall" in cut_rig.model.geom(b).name]
    for w in r.waypoints:
        cut_rig.chk.set_q(w["q"])
        assert cut_rig.chk.min_distance(walls, 1.0)[0] >= ik.ENV_CLEARANCE, w["name"]


def test_push_only_is_a_screen_not_a_chain(ss, cut_rig):
    p = ss.DigParams(surface_h=0.60, entry_x=0.386, entry_pitch_deg=-30, depth=0.06, push=0.06, exit_pitch_deg=-20)
    r = ss.dig(cut_rig, p, push_only=True)
    assert r.ok and [w["name"] for w in r.waypoints] == ["PUSH"] and r.summary["push_only"]


def test_centre_of_mass_moves_forward_with_the_lean_and_the_load(ss, cut_rig):
    import ik
    base = dict(base_x=0.0, base_y=0.0, base_yaw=0.0)
    up = {**{n: 0.0 for n in ik.BODY + ik.HEAD}, **ik.RESET_POSE, **base}
    cut_rig.set(up)
    c0 = cut_rig.com(0.0)
    assert abs(c0["left"]) < 0.01 and 100 < c0["mass"] < 250 and abs(c0["forward"]) < 0.15
    assert cut_rig.com(1.0)["mass"] == pytest.approx(c0["mass"] + 2.0)
    leans = sm.lean_postures(cut_rig, 30.0, 0.05)
    assert leans
    fwd = []
    for torso in leans:
        cut_rig.set({**up, **torso})
        assert np.degrees(cut_rig.chk.torso_state()[0]) == pytest.approx(30.0, abs=0.2)
        fwd.append(cut_rig.com(0.0)["forward"])
    assert max(fwd) > c0["forward"]
    cut_rig.set({**up, **ss.seed_q("dig48_p-30"), **base})
    assert cut_rig.com(1.0)["forward"] > cut_rig.com(0.0)["forward"]             # the load is ahead of the wheels
    tau = cut_rig.gravity_torque(0.0)
    assert set(tau) == set(ik.BODY + ik.ARM_R + ik.ARM_L) and max(abs(v) for v in tau.values()) > 1.0


def test_com_cap_refuses_a_posture_the_tilt_cap_would_pass(ss):
    from dataclasses import replace
    rig = ss.Rig(bin_height_in=46, bin_size_in=(42, 50), cutout=dict(w=32.0, side="w", sill=27.5),
                 rules=replace(ss.RULES, com_forward=0.0))
    r = ss.dig(rig, ss.DigParams(surface_h=0.60, entry_x=0.386, entry_pitch_deg=-30, depth=0.06, push=0.06,
                                 exit_pitch_deg=-20, standoff=0.445), push_only=True)
    assert not r.ok and ("com" in str(r.refusal))


def test_raised_bin_bottom_moves_the_heights_and_keeps_the_scoop_above_it(ss):
    rig = ss.Rig(bin_height_in=46, bin_size_in=(42, 50), cutout=dict(w=32.0, side="w", sill=27.5), bin_bottom_in=5.0)
    assert rig.wc["bin_floor_z"] == pytest.approx(5.0 * ss.IN)
    q = {**ss.seed_q("dig48_p-30"), **{n: 0.0 for n in rig.head}, "base_x": rig.wc["bin_x_out"] - 0.445,
         "base_y": 0.5 * sum(rig.wc["bin_y"]), "base_yaw": 0.0}
    rep = rig.report(q, None, ss.Ctx(dig=True))
    assert "floor_m" in rep and rep["floor_pair"] == "scoop above the raised bin bottom"
    with pytest.raises(ValueError):
        ss.Rig(bin_height_in=46, bin_bottom_in=60.0)


def test_zone_and_peel_tables():
    zc = dict(name="z", bin_size_in=[42, 50], cutout_w_in=32, arms="both", share={"30": 0.21, "35": 0.23},
              share_if_edges_reached={"30": 0.19, "35": 0.2}, quick_tries=40, edge_tries=120,
              rules=dict(com_forward=None, tilt_deg=10.0, shift=0.13),
              levels=[dict(surface_h=0.6, cells=[dict(_cell(0.3, 0.5, 0.06, 0.54), end_u=0.5, state="reached"),
                                                  dict(ok=False, end_u=0.6, entry_y=0.0, state="not_found", edge=True)]),
                      dict(surface_h=0.2, cells=[dict(ok=False, end_u=0.5, entry_y=0.0, state="not_tried")])])
    t = sm.zone_table([zc]).strip().split("\n")
    assert len(t) == 3 and "21.0% / 23.0%" in t[2] and "19.0% / 20.0%" in t[2] and "40 / 160" in t[2]
    assert "600 -> 540" in t[2] and "1 / 1 / 0 / 0" in t[2] and "200 -> none, 0 / 0 / 0 / 1" in t[2] and "tilt 10 deg" in t[2]
    assert "COM 0.12" in sm.zone_table([dict(zc, rules=dict(com_forward=0.12, tilt_deg=45.0, shift=1.0))])
    pc = dict(name="p", rows=[
        dict(surface_h=0.6, below_rim=0.6, sill_h=0.7, lip_h=0.54, cand=dict(entry_pitch_deg=-30, end_u=0.55), exit_pitch_deg=-20,
             standoff=0.445, tried=[]),
        dict(surface_h=0.1, below_rim=1.1, sill_h=None, tried=[dict(refusals=[dict(refusal="A -> B: tilt 10.77 (needs 10.5) [x]")])])])
    p = sm.peel_table([pc]).strip().split("\n")
    assert len(p) == 4 and "| 700 | 540 |" in p[2] and "none" in p[3] and "tilt" in p[3]


def test_one_arm_with_the_other_tucked_reaches_further_sideways(ss, cut_rig):
    inner = cut_rig.wc["bin_rim_z"] - cut_rig.wc["bin_floor_z"]
    res = sm.chain_at(cut_rig, inner - 0.60, "right", sm.candidates((-30.0,), (0.55,)), (-20.0,), entry_y=0.24, idle="tucked")
    assert res["found"], res["refusals"]
    r = ss.dig(cut_rig, ss.DigParams(**res["found"]["params"]))
    assert r.ok and r.params.idle == "tucked"
    yc = 0.5 * sum(cut_rig.wc["bin_y"])
    for w in r.waypoints:                                  # the left arm has no target and never dips into the bin
        cut_rig.set(w["q"])
        assert set(w["targets"]) == {"r"}
        low = cut_rig.low_point(cut_rig.tool["l"], (*cut_rig.wc["bin_x"], *cut_rig.wc["bin_y"]))
        assert low - (cut_rig.wc["bin_floor_z"] + 0.60) >= cut_rig.rules.food      # inf when it is not over the bin
    push = next(w for w in r.waypoints if w["name"] == "PUSH")
    cut_rig.set(push["q"])
    assert cut_rig.bowl("r")[0][1] == pytest.approx(yc + 0.24, abs=cut_rig.rules.lip_tol)
    bad = ss.dig(cut_rig, ss.DigParams(surface_h=0.6, entry_x=0.386, idle="folded"))
    assert not bad.ok and bad.refusal.limit == "parameters" and "idle" in bad.refusal.detail


def test_find_chain_reaches_a_cell_only_a_later_seed_gives_and_counts_its_tries(ss, cut_rig):
    """The low, sideways kind of cell that one seed alone calls out of reach."""
    first = sm.find_chain(cut_rig, 0.60, 0.55, 0.06, seeds=ss.seed_names(cut_rig)[:1], max_tries=1)
    full = sm.find_chain(cut_rig, 0.60, 0.55, 0.06, max_tries=sm.QUICK_TRIES)
    assert full["state"] == "reached" and 1 <= full["tries"] <= sm.QUICK_TRIES and full["lip_h"] == pytest.approx(0.54, abs=1e-3)
    assert first["state"] in ("reached", "not_found") and first["tries"] == 1
    assert cut_rig.solve_spare == (0.0, 0.0)
    far = sm.find_chain(cut_rig, 0.60, 0.90, 0.0, max_tries=6)                # allowed by the wall margin, beyond reach
    assert far["state"] == "not_found" and far["tries"] == 6 and far["limit"]
    out = sm.find_chain(cut_rig, 0.60, 0.55, 0.60)                              # beside the bin: the skill's own refusal
    assert out["state"] == "not_tried" and out["tries"] == 0


def test_idle_scoop_in_the_product_is_refused(ss, cut_rig):
    """A posture whose left scoop hangs in the bin below the surface breaks the idle rule, and only with it on."""
    wc = cut_rig.wc
    q = {**ss.seed_q("dig48_p-30"), **{n: 0.0 for n in cut_rig.head}, "base_x": wc["bin_x_out"] - 0.445,
         "base_y": 0.5 * sum(wc["bin_y"]), "base_yaw": 0.0}
    cut_rig.set(q)
    low = cut_rig.low_point(cut_rig.tool["l"], (*wc["bin_x"], *wc["bin_y"]))
    assert np.isfinite(low)                                                     # the left scoop is over the bin
    surface = low + 0.02                                                        # product 20 mm above its lowest point
    on = cut_rig.report(q, None, ss.Ctx(dig=True, surface_z=surface, idle=("l",)))
    off = cut_rig.report(q, None, ss.Ctx(dig=True, surface_z=surface))
    assert on["idle_m"] == pytest.approx(-0.02, abs=1e-6) and "idle_m" not in off
    cut_rig.set(q)
    assert [k for k, (d, req, _) in cut_rig._margins(ss.Ctx(dig=True, surface_z=surface, idle=("l",)), 1.0).items()
            if k == "idle" and d < req] == ["idle"]
