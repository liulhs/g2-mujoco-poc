"""Tests of the layout parameters of g2_model.py: hopper base, drum, riser, bin place, wall and turn, the jib
post's rear offset, what a plan records of them (cell_options) and how a plan's cell is built again
(apply_plan_cell).

    .venv/bin/python -m pytest -q test_layout.py

Every number here is made up. The model is the default one (Omnipicker); no CAD file is needed.
"""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

for _name in ("G2_TOOL", "G2_CAMERA"):       # the default robot: these tests are about the workcell
    os.environ.pop(_name, None)

import g2_model  # noqa: E402

IN = g2_model.IN
ROOT = Path(__file__).resolve().parent
NAMES = ("BAIL", "JIB", "HOPPER", "HOPPER_BASE", "HOPPER_RISER", "SOURCE_BIN", "BIN_CUTOUT", "DEST_BOX", "ROOM")
ENV_NAMES = ("HOPPER_BASE_X_IN", "HOPPER_BASE_Y_IN", "HOPPER_BASE_W_IN", "HOPPER_BASE_D_IN", "HOPPER_BASE_H_IN",
             "HOPPER_X_IN", "HOPPER_Y_IN", "HOPPER_ID_IN", "HOPPER_WALL_IN", "HOPPER_RIM_IN", "HOPPER_DEPTH_IN",
             "HOPPER_RISER_W_IN", "HOPPER_RISER_FRONT_Y_IN", "HOPPER_RISER_REAR_Y_IN", "BIN_FACE_X_IN", "BIN_MID_Y_IN",
             "BIN_WALL_IN", "BIN_YAW_DEG", "JIB_POST_DY_REAR_IN", "ROOM_W_IN", "ROOM_D_IN")
if any(n in os.environ for n in ENV_NAMES):
    pytest.skip("a layout variable is set in the environment: these tests are about the built-in cell", allow_module_level=True)


@pytest.fixture(autouse=True)
def restore():
    """Every test leaves the module's dicts as it found them."""
    saved = {n: copy.deepcopy(getattr(g2_model, n)) for n in NAMES}
    yield
    for n, d in saved.items():
        getattr(g2_model, n).clear()
        getattr(g2_model, n).update(d)


def geoms(model) -> dict:
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    return {model.geom(g).name: (d.geom_xpos[g] / IN, model.geom_size[g] / IN, d.geom_xmat[g].reshape(3, 3))
            for g in range(model.ngeom) if model.geom_bodyid[g] == 0 and model.geom(g).name}


def in_env(env: dict, code: str) -> dict:
    """Run `code` (which prints one JSON object) in a fresh interpreter with these variables set."""
    clean = {k: v for k, v in os.environ.items() if k not in ENV_NAMES and k not in ("G2_TOOL", "G2_CAMERA")}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**clean, **env}, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_the_built_in_cell_is_unchanged():
    assert g2_model.cell_options() == {}
    assert g2_model.HOPPER == dict(cx=50, cy=105.5, inner_r=19, wall=0.5, rim=50.0, depth=13)
    assert g2_model.HOPPER_BASE == dict(x0=30, y0=88, w=40, d=35, h=34)
    assert (g2_model.BIN_FACE_X_IN, g2_model.BIN_MID_Y_IN, g2_model.SOURCE_BIN["wall"]) == (132.0, 64.0, 0.5)
    assert "yaw_deg" not in g2_model.SOURCE_BIN and "post_dy_rear" not in g2_model.JIB
    assert g2_model.riser_footprint() == (40.0, 95.5, 60.0, 115.5)
    g = geoms(g2_model.build_model())
    # the block under the drum: 20 in square on the drum centre, base top (34) to the drum's underside (37)
    assert np.allclose(g["hopper_pedestal"][0], [50, 105.5, 35.5]) and np.allclose(g["hopper_pedestal"][1], [10, 10, 1.5])
    assert np.allclose(g["hopper_base"][0], [50, 105.5, 17]) and np.allclose(g["hopper_base"][1], [20, 17.5, 17])
    assert np.allclose(g["bin_wall_w"][0], [132.25, 64, 15]) and np.allclose(g["bin_wall_w"][1], [0.25, 24, 15])


def test_hopper_base_drum_and_riser_follow_their_dicts():
    g2_model.HOPPER_BASE.update(x0=41.0, y0=93.0, w=44.0, d=30.0, h=27.0)
    g2_model.HOPPER.update(cx=66.0, cy=110.0, inner_r=18.0, wall=0.2, depth=14.0)
    g2_model.HOPPER_RISER.update(w=24.0, front=97.0, rear=127.4)
    g = geoms(g2_model.build_model())
    assert np.allclose(g["hopper_base"][0], [63.0, 108.0, 13.5]) and np.allclose(g["hopper_base"][1], [22.0, 15.0, 13.5])
    # riser: 24 wide on the drum centre, y 97 to 127.4, base top (27) to the drum's underside (50 - 14 = 36)
    assert np.allclose(g["hopper_pedestal"][0], [66.0, 112.2, 31.5]) and np.allclose(g["hopper_pedestal"][1], [12.0, 15.2, 4.5])
    assert np.allclose(g["hopper_floor"][0][:2], [66.0, 110.0]) and np.isclose(g["hopper_floor"][1][0], 18.2)
    assert np.isclose(g["hopper_floor"][0][2] - g["hopper_floor"][1][1], 36.0)
    radii = [np.hypot(*(g[f"hopper_wall_{i}"][0][:2] - [66.0, 110.0])) for i in range(36)]
    assert np.allclose(radii, 18.1)
    op = g2_model.dest_opening()
    assert op["centre"] == (66.0, 110.0) and op["size"] == (36.0, 36.0) and op["outer"] == (36.4, 36.4)
    assert g2_model.dest_footprint() == (41.0, 93.0, 85.0, 123.0)
    assert set(g2_model.cell_options()) == {"HOPPER", "HOPPER_BASE", "HOPPER_RISER"}


def test_a_riser_of_no_size_raises():
    g2_model.HOPPER_RISER.update(front=120.0, rear=110.0)
    with pytest.raises(ValueError, match="riser"):
        g2_model.build_model()


def test_jib_post_takes_its_own_offset_at_the_rear():
    g2_model.JIB.update(on=True, corner="front_right", post_dx=17.0, post_dy=12.0, post_dy_rear=9.0)
    assert np.allclose(g2_model.jib_points()["post_foot"], [67.0, 93.5, 34])
    g2_model.JIB["corner"] = "rear_right"
    assert np.allclose(g2_model.jib_points()["post_foot"], [67.0, 114.5, 34])
    del g2_model.JIB["post_dy_rear"]                    # not given: the same as to the front
    assert np.allclose(g2_model.jib_points()["post_foot"], [67.0, 117.5, 34])
    g2_model.HOPPER_BASE["h"] = 29.0                    # the post stands on the base top, wherever that is
    assert np.isclose(g2_model.jib_points()["post_foot"][2], 29.0)


def test_a_turned_bin_turns_about_the_middle_of_the_wall_that_faces_the_robot():
    g2_model.BIN_CUTOUT.update(w=20.0, sill=18.0, side="w", x=2.0)
    square = geoms(g2_model.build_model())
    g2_model.SOURCE_BIN["yaw_deg"] = 7.0
    turned = geoms(g2_model.build_model())
    a = np.deg2rad(7.0)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    pivot = np.array(g2_model.bin_pivot_in())
    assert np.allclose(pivot, [132.0, 64.0])
    names = [n for n in square if n == "bin_floor" or n.startswith("bin_wall_")]
    assert len(names) == 7                               # floor, sill, two pieces beside the opening, three walls
    for n in names:
        p0, s0, _ = square[n]
        p1, s1, M = turned[n]
        assert np.allclose(p1[:2], pivot + R @ (p0[:2] - pivot)) and np.isclose(p1[2], p0[2]) and np.allclose(s1, s0)
        assert np.allclose(M[:2, :2], R)
    # nothing else moved
    assert all(np.allclose(turned[n][0], square[n][0]) for n in square if n not in names)


SHOW = ("import json, g2_model as g; m = g.build_model(); import mujoco, numpy as np; d = mujoco.MjData(m); "
        "mujoco.mj_forward(m, d); pos = lambda n: (d.geom_xpos[m.geom(n).id] / g.IN).round(6).tolist(); "
        "size = lambda n: (m.geom_size[m.geom(n).id] / g.IN).round(6).tolist(); "
        "print(json.dumps(dict(options=g.cell_options(), bin=g.SOURCE_BIN, hopper=g.HOPPER, base=g.HOPPER_BASE, "
        "riser=g.HOPPER_RISER, jib=g.JIB, base_pos=pos('hopper_base'), ped_pos=pos('hopper_pedestal'), "
        "ped_size=size('hopper_pedestal'), wall_pos=pos('bin_wall_w'), wall_size=size('bin_wall_w'), "
        "floor_pos=pos('bin_floor'), drum=pos('hopper_floor'))))")


def test_environment_variables_set_the_layout():
    env = dict(HOPPER_BASE_X_IN="41", HOPPER_BASE_Y_IN="93", HOPPER_BASE_W_IN="44", HOPPER_BASE_D_IN="30", HOPPER_BASE_H_IN="27",
               HOPPER_X_IN="66", HOPPER_Y_IN="110", HOPPER_ID_IN="36", HOPPER_WALL_IN="0.2", HOPPER_DEPTH_IN="14",
               HOPPER_RISER_W_IN="24", HOPPER_RISER_FRONT_Y_IN="97", HOPPER_RISER_REAR_Y_IN="127.4",
               BIN_FACE_X_IN="141", BIN_MID_Y_IN="71", BIN_WALL_IN="0.6", BIN_W_IN="44", JIB_POST_DY_REAR_IN="9")
    r = in_env(env, SHOW)
    assert r["hopper"] == dict(cx=66.0, cy=110.0, inner_r=18.0, wall=0.2, rim=50.0, depth=14.0)
    assert r["base"] == dict(x0=41.0, y0=93.0, w=44.0, d=30.0, h=27.0)
    assert r["riser"] == dict(w=24.0, front=97.0, rear=127.4)
    assert set(r["options"]) == {"HOPPER", "HOPPER_BASE", "HOPPER_RISER"} and r["options"]["HOPPER"] == r["hopper"]
    assert r["bin"] == dict(x0=141.0, y0=47.0, w=44.0, d=48.0, h=30.0, wall=0.6)
    assert np.allclose(r["wall_pos"], [141.3, 71.0, 15.0]) and np.allclose(r["wall_size"], [0.3, 24.0, 15.0])
    assert np.allclose(r["floor_pos"][:2], [163.0, 71.0])
    assert np.allclose(r["base_pos"], [63.0, 108.0, 13.5]) and np.allclose(r["drum"][:2], [66.0, 110.0])
    assert np.allclose(r["ped_pos"], [66.0, 112.2, 31.5]) and np.allclose(r["ped_size"], [12.0, 15.2, 4.5])
    assert r["jib"]["post_dy_rear"] == 9.0


def test_without_the_variables_nothing_is_recorded_and_the_turn_is_by_variable():
    r = in_env({}, SHOW)
    assert r["options"] == {} and "yaw_deg" not in r["bin"] and "post_dy_rear" not in r["jib"]
    assert r["bin"] == dict(x0=132.0, y0=40.0, w=48.0, d=48.0, h=30.0, wall=0.5)
    r = in_env(dict(BIN_YAW_DEG="-4"), SHOW)
    assert r["bin"]["yaw_deg"] == -4.0
    a = np.deg2rad(-4.0)
    assert np.allclose(r["wall_pos"][:2], [132.0 + 0.25 * np.cos(a), 64.0 + 0.25 * np.sin(a)])


def test_a_layout_outside_the_room_is_refused():
    g2_model.HOPPER_BASE.update(x0=170.0)
    with pytest.raises(ValueError, match="not inside"):
        g2_model.check_layout()


def test_a_plans_cell_is_built_again_whatever_the_module_holds():
    cell = dict(bin_height_in=44.0, bail=True, jib=True, jib_corner="rear_right",
                model=dict(SOURCE_BIN=dict(x0=141.0, y0=47.0, w=44.0, d=48.0, h=44.0, wall=0.6),
                           BIN_CUTOUT=dict(w=22.0, sill=30.0, side="w", x=1.5), DEST_BOX=dict(g2_model.DEST_BOX),
                           HOPPER=dict(cx=66.0, cy=110.0, inner_r=18.0, wall=0.2, rim=51.0, depth=14.0),
                           HOPPER_BASE=dict(x0=41.0, y0=93.0, w=44.0, d=30.0, h=27.0)))
    layout = dict(hopper_overhead_in=dict(bail=dict(clear=9.0), jib=dict(corner="rear_right", post_dx=17.0, post_dy=12.0)))
    # the module holds another cell: a riser, a turned bin, a rear offset of the post, another room
    g2_model.HOPPER_RISER.update(w=30.0)
    g2_model.SOURCE_BIN["yaw_deg"] = 3.0
    g2_model.JIB["post_dy_rear"] = 5.0
    g2_model.ROOM.update(w=250.0)
    g2_model.apply_plan_cell(cell, layout)
    assert g2_model.HOPPER == cell["model"]["HOPPER"] and g2_model.HOPPER_BASE == cell["model"]["HOPPER_BASE"]
    assert g2_model.HOPPER_RISER == g2_model.HOPPER_RISER_DEFAULT and g2_model.ROOM == g2_model.ROOM_DEFAULT
    assert g2_model.SOURCE_BIN == cell["model"]["SOURCE_BIN"] and g2_model.BIN_CUTOUT["w"] == 22.0
    assert g2_model.BAIL["on"] and g2_model.BAIL["clear"] == 9.0
    assert g2_model.JIB["corner"] == "rear_right" and g2_model.JIB["post_dx"] == 17.0 and "post_dy_rear" not in g2_model.JIB
    assert g2_model.cell_options() == {k: cell["model"][k] for k in ("HOPPER", "HOPPER_BASE")}
    g = geoms(g2_model.build_model())
    assert np.allclose(g["hopper_base"][0], [63.0, 108.0, 13.5]) and np.allclose(g["bin_wall_e"][0][:2], [184.7, 71.0])


def test_a_plan_made_before_the_hopper_was_recorded_gets_the_built_in_one_and_keeps_the_rim():
    old = dict(bin_height_in=30.0, bail=False, jib=False, jib_corner=None,
               model=dict(SOURCE_BIN=dict(g2_model.SOURCE_BIN), BIN_CUTOUT=dict(g2_model.BIN_CUTOUT), DEST_BOX=dict(g2_model.DEST_BOX)))
    g2_model.HOPPER.update(cx=66.0, rim=52.0)
    g2_model.HOPPER_BASE.update(h=20.0)
    g2_model.apply_plan_cell(old, None)
    assert g2_model.HOPPER == {**g2_model.HOPPER_DEFAULT, "rim": 52.0} and g2_model.HOPPER_BASE == g2_model.HOPPER_BASE_DEFAULT


def test_a_plan_that_names_an_unknown_part_is_refused():
    cell = dict(bin_height_in=30.0, bail=False, jib=False, model=dict(SHELF=dict(h=3.0)))
    with pytest.raises(ValueError, match="SHELF"):
        g2_model.apply_plan_cell(cell, None)


SCOOP = dict(G2_TOOL="revf2_a", G2_CAMERA="flange")
try:
    SCOOP_FILES = g2_model.cad_dir().is_dir()           # the scoop model is read from the CAD outputs (not in git)
except FileNotFoundError:
    SCOOP_FILES = False

REFUSALS = [    # (environment, arguments, the message): plan_scoop.py refuses these before any planning
    ({}, ["--bin", "30"], "plan_scoop.py needs G2_TOOL=revf2_a, revf2_b or revf2_ab (and G2_CAMERA=forearm or flange)"),
    (SCOOP, ["--prep", "--flow"], "--prep and --flow are two plans: make them one after the other"),
    (SCOOP, ["--flow-rests", "loaded"], "--flow-rests is about the flowing cycle: add --flow"),
    (SCOOP, ["--flow-rests-inside"], "--flow-rests is about the flowing cycle: add --flow"),
    (SCOOP, ["--flow", "--flow-rests-inside"], "--flow-rests-inside adds to a rule: name one with --flow-rests"),
    (SCOOP, ["--flow", "--fast"], "--flow already moves the arms during chassis legs and through the waypoints; leave --fast out"),
]


@pytest.mark.parametrize("env, args, message", REFUSALS, ids=[" ".join(r[1]) + ("" if r[0] else " (no scoop)") for r in REFUSALS])
def test_the_planner_refuses_before_any_planning(env, args, message, tmp_path):
    """Each refusal of plan_scoop.py's command line: exit with its message, nothing planned, nothing written."""
    if env and not SCOOP_FILES:
        pytest.skip("no scoop CAD files here")
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("G2_TOOL", "G2_CAMERA", "BIN_", "HOPPER_", "JIB_", "ROOM_", "DEST", "START_POSE", "PLAN_OUT"))}
    out = tmp_path / "never.json"
    r = subprocess.run([sys.executable, "plan_scoop.py", *args, "--out", str(out)], cwd=ROOT, env={**clean, **env},
                       capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and r.stderr.strip().splitlines()[-1] == message, r.stderr[-400:]
    assert "dig ok" not in r.stdout and "ALL_OK" not in r.stdout and not out.exists()
