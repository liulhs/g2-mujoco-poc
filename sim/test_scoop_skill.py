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
          "joint", "plane", "idle", "com", "floor", "adapter"}


@pytest.fixture(scope="module")
def rig():
    return ss.Rig(bin_height_in=30)


@pytest.fixture(scope="module")
def inner(rig):
    return rig.wc["bin_rim_z"] - rig.wc["bin_floor_z"]


@pytest.fixture(scope="module")
def good(rig, inner):
    """The default dig of the planner (ss.DEFAULT_DIG: by camera option), near the top of a 30 in bin."""
    return ss.dig(rig, DigParams(surface_h=inner - 0.10, **ss.DEFAULT_DIG))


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


# ---- the camera option: the mount stacked on the flange (G2_CAMERA=flange) ----------------------------------------
FLANGE = g2_model.CAMERA == "flange"


def test_the_wrist_bound_belongs_to_the_flange_camera_only(rig):
    """Every planner takes its joint bounds from ik.bounds(): with the mount stacked on the flange the wrist roll
    is held to 72 deg there, and without it the joint's own range stays."""
    names = ik.BODY[:3] + ik.ARM_R + ik.ARM_L
    lo, hi = ik.bounds(rig.model, names)
    wrist = [names.index(n) for n in ik.WRIST_J7]
    own = np.array([rig.model.jnt_range[rig.model.joint(names[i]).id] for i in wrist])
    assert ik.has_flange_camera(rig.model) == FLANGE
    if FLANGE:
        assert ik.FLANGE_CAMERA_J7_MAX == pytest.approx(np.deg2rad(72.0))
        assert hi[wrist] == pytest.approx(ik.FLANGE_CAMERA_J7_MAX) and lo[wrist] == pytest.approx(-ik.FLANGE_CAMERA_J7_MAX)
        assert ik.wrist_excess(rig.model, {ik.WRIST_J7[0]: -1.4, ik.WRIST_J7[1]: 0.2}) == pytest.approx(
            1.4 - ik.FLANGE_CAMERA_J7_MAX)
    else:
        assert hi[wrist] == pytest.approx(own[:, 1] - ik.LIMIT_MARGIN) and lo[wrist] == pytest.approx(own[:, 0] + ik.LIMIT_MARGIN)
        assert ik.wrist_excess(rig.model, {n: 1.5 for n in ik.WRIST_J7}) == 0.0


def test_the_camera_is_under_the_product_rule_wherever_it_is_mounted(rig):
    """Rules.food (camera and what holds it above the product) covers the forearm bracket or the flange mount."""
    prefix = ik.MOUNT_GEOM if FLANGE else ik.CAMERA_GEOM
    for s in "rl":
        names = [rig.model.geom(g).name for g in rig.cam[s]]
        assert names and all(n.startswith(f"{prefix}{s}_") for n in names)
        assert not set(rig.cam[s]) & set(rig.link_geoms) and not set(rig.cam[s]) & set(rig.tool[s])
        if FLANGE:
            assert {n.split("_")[2] for n in names} == set(ik.MOUNT_KINDS)


def test_the_scoop_sits_one_plate_further_out_only_with_the_flange_camera():
    import json

    raw = json.loads(g2_model.tool_proxy_path("r").read_text())
    doc = g2_model.load_tool_proxy("r")
    moved = np.array(doc["tcp"]["lip_centre"]["xyz_m"]) - np.array(raw["tcp"]["lip_centre"]["xyz_m"])
    if FLANGE:
        t = g2_model.flange_mount()["plate_t_m"]
        assert t == pytest.approx(0.010) and moved == pytest.approx([0.0, 0.0, t])
        assert g2_model.bowl_frame("r")["lip_centre"] == pytest.approx(np.array(raw["tcp"]["lip_centre"]["xyz_m"]) + [0, 0, t])
    else:
        assert doc == raw


def test_moving_a_scoop_document_moves_every_position_and_nothing_else():
    doc = dict(frame_note="origin at the flange face centre, +z out of the flange along the tool axis",
               pieces=[dict(name="a", vertices_m=[[0.0, 0.0, 0.1], [0.01, 0.0, 0.2]], aabb_min_m=[0.0, 0.0, 0.1],
                            aabb_max_m=[0.01, 0.0, 0.2], centroid_m=[0.005, 0.0, 0.15], volume_m3=1e-6)],
               tcp=dict(lip_centre=dict(xyz_m=[0.0, 0.07, 0.35]), axes_in_end_link=dict(floor_forward_a=[0.0, 0.17, 0.98]),
                        note="text"),
               wrist=dict(flange_face_z_m=0.0, wrist_centre_xyz_m=[0.0, 0.0, -0.095]),
               payload_for_the_sim=dict(tool_mass_kg=0.6, tool_com_m=[0.0, 0.0, 0.1], struck_centroid_m=[0.0, 0.02, 0.19],
                                        tool_com_G_mm=[1.0, 2.0, 3.0]))
    g2_model._move_tool_doc(doc, 0.01)
    assert doc["pieces"][0]["vertices_m"] == pytest.approx(np.array([[0.0, 0.0, 0.11], [0.01, 0.0, 0.21]]))
    assert doc["pieces"][0]["aabb_min_m"] == pytest.approx([0.0, 0.0, 0.11]) and doc["pieces"][0]["volume_m3"] == 1e-6
    assert doc["pieces"][0]["centroid_m"] == pytest.approx([0.005, 0.0, 0.16])
    assert doc["tcp"]["lip_centre"]["xyz_m"] == pytest.approx([0.0, 0.07, 0.36])
    assert doc["tcp"]["axes_in_end_link"]["floor_forward_a"] == [0.0, 0.17, 0.98]          # a direction: not moved
    assert doc["wrist"] == dict(flange_face_z_m=0.0, wrist_centre_xyz_m=[0.0, 0.0, -0.095])   # the robot's: not moved
    pay = doc["payload_for_the_sim"]
    assert pay["tool_com_m"] == pytest.approx([0.0, 0.0, 0.11]) and pay["struck_centroid_m"] == pytest.approx([0.0, 0.02, 0.2])
    assert pay["tool_mass_kg"] == 0.6 and "tool_com_G_mm" not in pay and doc["camera_plate"]["thickness_m"] == 0.01
    with pytest.raises(ValueError):
        g2_model._move_tool_doc(dict(frame_note="another frame"), 0.01)


def test_the_plug_room_is_cut_at_its_inside_corner():
    """An L across the camera (optical axis along x here): two boxes, nothing filled in; a plain box stays one."""
    prism = lambda flat: np.array([[x, y, z] for x, z in flat for y in (-9.0, 9.0)])   # noqa: E731
    ell = prism([(0, 12), (-25, 12), (-25, -42), (-7, -42), (-7, -12), (0, -12)])
    boxes = g2_model._plug_boxes(ell, [1.0, 0.0, 0.0])
    spans = sorted((tuple(np.round(b.min(axis=0), 6)), tuple(np.round(b.max(axis=0), 6))) for b in boxes)
    assert spans == [((-25.0, -9.0, -42.0), (-7.0, 9.0, -12.0)), ((-25.0, -9.0, -12.0), (0.0, 9.0, 12.0))]
    assert len(g2_model._plug_boxes(prism([(0, 12), (-25, 12), (-25, -12), (0, -12)]), [1.0, 0.0, 0.0])) == 1
    with pytest.raises(ValueError):
        g2_model._plug_boxes(prism([(0, 0), (4, 0), (4, 1), (3, 1), (3, 2), (2, 2), (2, 1), (1, 1), (1, 3), (0, 3)]), [1.0, 0.0, 0.0])


def test_the_left_mount_is_turned_not_mirrored():
    doc = g2_model.load_tool_proxy("l")
    assert np.diag(g2_model.tool_side_map(doc, "l")).tolist() == [1.0, -1.0, 1.0]          # the scoop's own left map
    assert g2_model.mount_side_map(doc, "l") == pytest.approx(np.diag([-1.0, -1.0, 1.0]))  # half a turn about z
    assert g2_model.mount_side_map(doc, "r") == pytest.approx(np.eye(3))


@pytest.mark.parametrize("made, here, ok", [
    (None, "", True), (None, "forearm", True), (None, "flange", False),                   # no field: made without the plate
    ("none", "", True), ("forearm", "forearm", True), ("flange", "flange", True),
    ("none", "flange", False), ("forearm", "flange", False), ("flange", "", False), ("flange", "forearm", False),
    ("none", "forearm", False), ("forearm", "", False), ("mast", "flange", False)])
def test_a_plan_is_used_only_with_the_camera_option_it_was_made_with(monkeypatch, made, here, ok):
    monkeypatch.setattr(g2_model, "CAMERA", here)
    doc = {} if made is None else {"camera": made}
    if made == "flange":
        doc["camera_plate_m"] = g2_model.flange_mount()["plate_t_m"]
    assert (g2_model.plan_camera_error(doc) is None) == ok


@pytest.mark.parametrize("here, camera, plate, ok", [
    ("flange", "flange", "model", True), ("flange", "flange", "absent", False), ("flange", "flange", None, False),
    ("flange", "flange", 0.012, False), ("flange", "flange", 0.0, False), ("flange", "flange", float("nan"), False),
    ("flange", "flange", "0.01", False), ("flange", "flange", True, False),
    ("forearm", "forearm", "absent", True), ("forearm", "forearm", "model", False), ("", "none", "model", False),
    ("", None, "model", False), ("", None, "absent", True)])
def test_a_flange_plan_must_carry_the_models_plate(monkeypatch, here, camera, plate, ok):
    """The scoops sit one plate thickness further out: the plan's plate is the model's, and only a flange plan has one."""
    monkeypatch.setattr(g2_model, "CAMERA", here)
    doc = {} if camera is None else {"camera": camera}
    if plate != "absent":
        doc["camera_plate_m"] = g2_model.flange_mount()["plate_t_m"] if plate == "model" else plate
    assert (g2_model.plan_camera_error(doc) is None) == ok


def test_replay_refuses_a_plan_made_with_another_camera_option(monkeypatch, tmp_path):
    import json

    import replay

    other = "none" if FLANGE else "flange"
    plan = tmp_path / "other_camera.json"
    plan.write_text(json.dumps(dict(expected_end_effector=g2_model.TOOL, camera=other, waypoints=[])))
    monkeypatch.setenv("PLAN_FILE", str(plan))
    with pytest.raises(SystemExit, match="G2_CAMERA"):
        replay.main()
    plan.write_text(json.dumps(dict(expected_end_effector=g2_model.TOOL, waypoints=[])))   # no field: no plate
    if FLANGE:
        with pytest.raises(SystemExit, match="camera plate"):
            replay.main()
        for bad in ({}, {"camera_plate_m": g2_model.flange_mount()["plate_t_m"] + 0.002}, {"camera_plate_m": None}):
            plan.write_text(json.dumps(dict(expected_end_effector=g2_model.TOOL, camera="flange", waypoints=[], **bad)))
            with pytest.raises(SystemExit, match="camera_plate_m"):
                replay.main()


# ---- the trimmed cycle: a rest at the end of a tip, straight moves halved ---------------------------------------
def _wp(name: str, **joints: float) -> dict:
    q = {n: 0.0 for n in ik.BASE + ik.BODY + ik.ARM_R + ik.ARM_L + ik.HEAD}
    return dict(name=name, kind="arm", joints={**q, **joints})


def test_replay_rests_at_a_waypoint_as_long_as_the_plan_asks():
    import replay

    joints = ik.BASE + ik.BODY + ik.ARM_R + ik.ARM_L + ik.HEAD
    j1 = ik.ARM_R[0]
    plain = [_wp("A"), _wp("DUMP", **{j1: 0.5}), _wp("LEVEL")]
    held = [plain[0], {**plain[1], "hold_s": 0.5}, plain[2]]
    short = [plain[0], {**plain[1], "hold_s": 0.05}, plain[2]]      # less than every waypoint gets: no change

    def rest(wps: list) -> float:
        times = [k[0] for k in replay.schedule(wps, joints) if k[2] == "DUMP"]
        return times[1] - times[0]                                   # arrival, and the end of the rest

    assert rest(plain) == pytest.approx(replay.SETTLE_TIME) and rest(short) == pytest.approx(replay.SETTLE_TIME)
    assert rest(held) == pytest.approx(0.5)
    end = lambda wps: replay.schedule(wps, joints)[-1][0]            # noqa: E731
    assert end(held) - end(plain) == pytest.approx(0.5 - replay.SETTLE_TIME)


def test_a_straight_move_is_halved_only_where_it_fails(rig):
    import plan_scoop as ps

    P = ps.Planner(rig, None, ("r", "l"))
    j1 = ik.ARM_R[0]
    asked = []

    def leg(limit: float):
        def fake(qa, qb, kind, ctx, stage):
            asked.append((round(qa[j1], 6), round(qb[j1], 6)))
            return dict(ok=abs(qb[j1] - qa[j1]) <= limit)
        return fake

    a, b = {j1: 0.0, "x": 1.0}, {j1: 0.8, "x": 3.0}
    P.leg = leg(1.0)
    assert P.halved(a, b, ss.Ctx(), 3) == [] and asked == [(0.0, 0.8)]            # passes as it is: one check
    P.leg = leg(0.25)                                                             # pieces of a quarter pass
    mids = P.halved(a, b, ss.Ctx(), 3)
    assert [m[j1] for m in mids] == pytest.approx([0.2, 0.4, 0.6]) and [m["x"] for m in mids] == pytest.approx([1.5, 2.0, 2.5])
    assert P.halved(a, b, ss.Ctx(), 1) is None                                    # one halving is not enough
    P.leg = leg(0.0)
    assert P.halved(a, b, ss.Ctx(), 3) is None


def _line(n: int, dz: float = 0.0, pitch: float = -40.0) -> np.ndarray:
    """A bowl path as ss.bowl_poses gives it: both lips 0.1 m along x, dz above it, at one pitch."""
    x = np.linspace(0.0, 0.1, n)
    one = np.column_stack([x, np.zeros(n), np.full(n, dz), np.full(n, pitch)])
    return np.hstack([one, one + [0.0, 0.34, 0.0, 0.0]])


def test_path_deviation_counts_lip_and_pitch_and_both_ways():
    old = _line(101)
    same = ss.path_deviation(_line(57), old, (0.004, 0.8))                # the same line, sampled otherwise
    assert same["within"] and same["lip_m"] < 0.001 and same["pitch_deg"] == 0.0
    near = ss.path_deviation(_line(101, dz=0.003), old, (0.004, 0.8))
    assert near["within"] and near["lip_m"] == pytest.approx(0.003, abs=1e-4)
    assert not ss.path_deviation(_line(101, dz=0.006), old, (0.004, 0.8))["within"]
    tipped = ss.path_deviation(_line(101, pitch=-41.0), old, (0.004, 0.8))
    assert not tipped["within"] and tipped["pitch_deg"] == pytest.approx(1.0)
    assert ss.path_deviation(_line(101, pitch=-41.0), old, (0.004, 1.5))["within"]
    # the old path rises 10 mm in its middle and the new one cuts that short: every new pose is on the old path's
    # ends or near them, but the old path's middle has no new pose near it
    bump = _line(101)
    bump[:, [2, 6]] += 0.010 * np.sin(np.linspace(0.0, np.pi, 101))[:, None]
    cut = ss.path_deviation(_line(101), bump, (0.004, 0.8))
    assert not cut["within"] and cut["lip_m"] == pytest.approx(0.010, abs=5e-4)
    one = _line(101)                                                    # one scoop off is off
    one[:, 6] += 0.006
    assert not ss.path_deviation(one, old, (0.004, 0.8))["within"]


@pytest.fixture(scope="module")
def kinked(rig):
    """Six postures away from the workcell: 0 to 3 on one straight joint line, a corner at 3, then 3 to 5 on
    another. Joining across the corner takes the lips centimetres off the path."""
    q0 = {**rig.head, "base_x": 60 * g2_model.IN, "base_y": 60 * g2_model.IN, "base_yaw": 0.0, **ss.seed_q("carry")}
    j1, j4 = ik.ARM_R[0], ik.ARM_R[3]
    qs = [{**q0, j1: q0[j1] + 0.03 * k} for k in range(4)]
    return qs + [{**qs[3], j4: qs[3][j4] + 0.15 * k} for k in (1, 2)]


def test_pieces_are_pruned_one_at_a_time(rig, kinked):
    inner = [True, False, False, False, False, True]
    asked = []

    def ok_but(*refused):
        def joined_ok(i, k):
            asked.append((i, k))
            return (i, k) not in refused
        return joined_ok

    kept, dev = ss.prune_pieces(rig, kinked, inner, ok_but())
    assert kept == [0, 3, 5] and dev["lip_m"] < 0.001 and dev["pitch_deg"] < 0.05     # straight pieces join, the corner stays
    assert (0, 5) not in asked and (0, 4) not in asked and (2, 4) not in asked          # off the path: the move check is not even asked
    across = ss.path_deviation(ss.bowl_poses(rig, kinked[2], kinked[4]),
                               np.vstack([ss.bowl_poses(rig, kinked[2], kinked[3]), ss.bowl_poses(rig, kinked[3], kinked[4])]))
    assert not across["within"] and across["lip_m"] > ss.PATH_TOL[0]
    # a joined move the planner's check refuses keeps its piece, and nothing else: the rest is pruned as before
    kept, _ = ss.prune_pieces(rig, kinked, inner, ok_but((0, 3)))
    assert kept == [0, 2, 3, 5]
    kept, _ = ss.prune_pieces(rig, kinked, inner, ok_but((0, 3), (0, 2), (3, 5)))
    assert kept == [0, 1, 3, 4, 5]
    # a named point is never left out
    kept, _ = ss.prune_pieces(rig, kinked, [True, True, False, False, False, True], ok_but())
    assert kept == [0, 1, 3, 5]
    # with a path tolerance of centimetres the corner may be cut, with none nothing that bends may go
    assert ss.prune_pieces(rig, kinked, inner, ok_but(), tol=(0.5, 90.0))[0] == [0, 5]
    assert ss.PATH_TOL[0] < 0.005 and ss.PATH_TOL[1] < 1.0                               # the dig's path: under 5 mm and 1 deg


def test_the_planner_prunes_a_dig_chain_by_its_own_move_check(rig, kinked):
    import plan_scoop as ps

    P = ps.Planner(rig, None, ("r", "l"))
    P.add("CARRY", "", "arm", kinked[0], ss.Ctx())                      # before the chain: not touched
    names = ["ABOVE", "HOVER~1", "HOVER~2", "HOVER", "PUSH~1", "PUSH"]
    for name, q in zip(names, kinked):
        P.add(name, "", "arm", q, ss.Ctx(dig=True))
    real, asked = P.leg, []

    def leg(qa, qb, kind, ctx, stage):
        asked.append((kind, ctx))
        return real(qa, qb, kind, ctx, stage)

    P.leg = leg
    out = ps._prune_dig(P, 1)
    assert [w["name"] for w in P.wps] == ["CARRY", "ABOVE", "HOVER", "PUSH"]
    assert out["waypoints_before"] == 6 and out["waypoints"] == 3 and out["largest_lip_deviation_m"] <= ss.PATH_TOL[0]
    assert out["allowed"] == dict(lip_m=ss.PATH_TOL[0], pitch_deg=ss.PATH_TOL[1])
    assert asked and all(kind == "arm" and ctx.dig for kind, ctx in asked)      # the check of an arm move, with the dig's rules
    # the same chain when the planner's check refuses every joined move: it stays as it is
    P.wps = P.wps[:1]
    for name, q in zip(names, kinked):
        P.add(name, "", "arm", q, ss.Ctx(dig=True))
    P.leg = lambda *a: dict(ok=False)
    assert ps._prune_dig(P, 1)["waypoints"] == 6 and [w["name"] for w in P.wps[1:]] == names


def test_same_posture_is_what_a_plan_file_can_tell_apart():
    import plan_scoop as ps

    q = {"a": 0.5, "b": -1.0}
    assert ps.same_posture(q, {"a": 0.5 + 4e-6, "b": -1.0}) and not ps.same_posture(q, {"a": 0.5 + 2e-5, "b": -1.0})


@pytest.mark.parametrize("hold", ["-0.1", "10.5", "nan"])
def test_the_planner_refuses_a_rest_it_cannot_write(monkeypatch, hold):
    import plan_scoop as ps

    monkeypatch.setattr("sys.argv", ["plan_scoop.py", "--pour-hold", hold, "--out", "never_written.json"])
    with pytest.raises(SystemExit, match="--pour-hold"):
        ps.main()
