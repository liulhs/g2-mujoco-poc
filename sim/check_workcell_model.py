"""Check the workcell options of g2_model.py (HOPPER_BAIL, HOPPER_JIB, BIN_CUTOUT_W_IN, BIN_W_IN / BIN_D_IN,
DEST=box, ROOM_W_IN / ROOM_D_IN) and how ik.py sees them.

    .venv/bin/python check_workcell_model.py

It builds the workcell several times in one process (the options are plain dicts of g2_model) and checks:
- defaults: nothing above the hopper, the workcell geoms are the ones the tracked plan was made with;
- bail and jib on, post at either corner: the sizes measured on the built model (by ray) are the
  parameters, every piece is a workcell geom of ik.Checker and paired with every robot geom;
- the bail follows BAIL["dir_deg"] and both parts follow the rim height;
- an arm posture that touches the bail, and one that touches the jib arm, are reported by
  ik.evaluate_multi as a workcell collision; the same postures are farther from the workcell without
  the part;
- bin cutout, in each wall: the wall pieces add up to the old wall minus the opening, rays pass through
  the opening and nowhere else, an arm reaching through it is clear (and would be inside the solid
  wall), an arm on the sill or on a side of the opening is refused, and a digging exemption cannot
  name a piece;
- bin footprint: the walls measured by ray are where bin_footprint() puts them (the wall facing the bin
  station and the middle in y do not move), the cutout follows the new walls, and an arm in a wall that
  moved is refused;
- DEST=box: the carton and its platform replace the hopper, measured by ray they are the parameters and
  what dest_opening() says, an arm in a carton wall is refused, and the bail, the jib or the slab with it
  raise; dest_opening() for the hopper agrees with the built drum;
- the room size moves the floor, and a bin or destination outside the room raises;
- layout_options() is empty at the defaults and lists each of these, also when set by environment variable.
Renders go to out/workcell_check/. Prints "WORKCELL_MODEL_OK True" when everything holds.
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
from scipy.optimize import least_squares

import g2_model
import ik

ROOT = Path(__file__).resolve().parent
IN = g2_model.IN
FAILED: list[str] = []
DEFAULTS = {name: copy.deepcopy(getattr(g2_model, name)) for name in ("BAIL", "JIB", "HOPPER", "BIN_CUTOUT", "DEST_BOX")}
DEFAULTS["SOURCE_BIN"] = {**g2_model.SOURCE_BIN, **g2_model.bin_footprint(*g2_model.BIN_FOOTPRINT_DEFAULT)}
DEFAULTS["ROOM"] = dict(g2_model.ROOM_DEFAULT)
# workcell geoms of the model the tracked plan was made with
BASE_GEOMS = (["floor", "hopper_base", "hopper_pedestal", "hopper_floor"] + [f"hopper_wall_{i}" for i in range(36)]
              + ["bin_floor", "bin_wall_w", "bin_wall_e", "bin_wall_s", "bin_wall_n"])
HOP_DOCK = (89 * IN, 105.5 * IN, np.pi)       # plan_bimanual.HOP_DOCK: chassis centre and yaw at the hopper
HOP_DOCK_X = (85 * IN, 95 * IN)               # how far the contact test may slide the chassis along x there
BIN_STATION = (112 * IN, 60 * IN, 0.0)        # plan_bimanual.BIN_STATION: chassis at the bin, facing its w wall
BIN_STATION_X = (104 * IN, 114 * IN)
OPENING_KEYS = sorted(["kind", "shape", "centre", "size", "outer", "rim", "depth", "wall"])   # of dest_opening()


def check(ok: bool, text: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {text}")
    if not ok:
        FAILED.append(text)


def build(bail: dict | None = None, jib: dict | None = None, rim: float | None = None, cutout: dict | None = None,
          bin_size: tuple[float, float] | None = None, box: dict | None = None, room: dict | None = None):
    """Build with the given changes to the default BAIL / JIB dicts and rim height (inches), with the bin
    cutout `cutout` (keys of g2_model.BIN_CUTOUT; None = no cutout), a bin footprint `bin_size` (x, y),
    the carton `box` as the destination (keys of g2_model.DEST_BOX; None = the hopper) and changes to ROOM."""
    for name, change in (("BAIL", bail), ("JIB", jib), ("HOPPER", None if rim is None else dict(rim=rim)),
                         ("BIN_CUTOUT", cutout), ("DEST_BOX", box), ("ROOM", room),
                         ("SOURCE_BIN", None if bin_size is None else g2_model.bin_footprint(*bin_size))):
        d = getattr(g2_model, name)
        d.clear()
        d.update(copy.deepcopy(DEFAULTS[name]))
        if name == "BIN_CUTOUT":
            d["w"] = 0.0
        elif name in ("BAIL", "JIB", "DEST_BOX"):
            d["on"] = change is not None
        d.update(change or {})
    model = g2_model.build_model()
    return model, ik.Checker(model)


def world_geom_names(model) -> list[str]:
    return [model.geom(g).name for g in range(model.ngeom) if model.geom_bodyid[g] == 0]


def part_geoms(model, prefix: str) -> list[int]:
    return [g for g in range(model.ngeom) if model.geom(g).name.startswith(prefix)]


def ray(model, data, origin_in, direction, prefix: str) -> float:
    """Distance in inches from a point (inches) along a direction to the first workcell geom whose
    name starts with `prefix`; inf when nothing is hit. The robot's own geoms are ignored."""
    gid = np.zeros(1, np.int32)
    origin = np.asarray(origin_in, float) * IN
    direction = np.asarray(direction, float) / np.linalg.norm(direction)
    best = np.inf
    for g in part_geoms(model, prefix):
        d = mujoco.mj_rayMesh(model, data, g, origin, direction) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH \
            else mujoco.mju_rayGeom(data.geom_xpos[g], data.geom_xmat[g], model.geom_size[g], origin, direction,
                                    model.geom_type[g])
        if d >= 0:
            best = min(best, d / IN)
    return best


def render(model, data, tag: str, lookat_in=None, views: dict | None = None) -> list[Path]:
    import imageio.v3 as iio

    out = ROOT / "out" / "workcell_check"
    out.mkdir(parents=True, exist_ok=True)
    hp = g2_model.HOPPER
    lookat = np.array([hp["cx"], hp["cy"], hp["rim"] + 4.0] if lookat_in is None else lookat_in) * IN
    views = views or {"front": (90.0, -5.0), "side": (180.0, -5.0), "top": (90.0, -89.0), "iso": (50.0, -25.0)}
    paths = []
    with mujoco.Renderer(model, height=720, width=1280) as r:
        for name, (az, el) in views.items():
            cam = mujoco.MjvCamera()
            cam.lookat[:] = lookat
            cam.distance, cam.azimuth, cam.elevation = 3.2, az, el
            r.update_scene(data, camera=cam)
            paths.append(out / f"{tag}_{name}.png")
            iio.imwrite(paths[-1], r.render())
    return paths


def reach_into(chk: ik.Checker, point_m: np.ndarray, keep_off: list[int], site: str = "tcp_r",
               dock=HOP_DOCK, dock_x=HOP_DOCK_X, rest_off: list[int] | None = None) -> dict[str, float]:
    """A posture with the right hand's TCP at a point: chassis at `dock` (the hopper dock by default; free
    to slide along y and, within dock_x, along x), torso joints 1 to 3 and the right arm free, the rest at
    reset. Only the `keep_off` workcell geoms (everything but the part under test) push the robot away;
    `rest_off` (the part under test, where the robot could otherwise stand in it) pushes away everything
    but the right arm and hand."""
    joints = ["base_x", "base_y"] + ik.BODY[:3] + ik.ARM_R
    q = {n: 0.0 for n in chk.qadr}
    q.update(ik.RESET_POSE)
    q.update(dict(zip(ik.BASE, dock)))
    lo, hi = ik.bounds(chk.model, joints[2:])
    lo, hi = np.r_[dock_x[0], dock[1] - 0.4, lo], np.r_[dock_x[1], dock[1] + 0.4, hi]
    x0 = np.clip([q[n] for n in joints], lo + 1e-4, hi - 1e-4)
    others = [(a, b) for a in chk.robot_geoms for b in keep_off]
    right = lambda g: chk.model.body(chk.model.geom_bodyid[g]).name.startswith(("arm_r", "gripper_r"))  # noqa: E731
    others += [(a, b) for a in chk.robot_geoms if not right(a) and chk.hand_side(a) != "R" for b in rest_off or []]
    want = ik.ENV_CLEARANCE + 0.02

    def residual(x: np.ndarray) -> np.ndarray:
        chk.set_q({**q, **dict(zip(joints, x))})
        d_others, _ = chk.min_distance(others, want + 0.05)
        return np.r_[10.0 * (chk.tcp(site)[0] - point_m), 30.0 * max(0.0, want - d_others), 0.01 * (x - x0)]

    sol = least_squares(residual, x0, bounds=(lo, hi), diff_step=1e-3, max_nfev=400)
    return {**q, **dict(zip(joints, map(float, sol.x)))}


def contact_case(label: str, prefix: str, point_in: np.ndarray, with_part: dict, without_part: dict,
                 hit_prefix: str | None = None, rest_off: bool = False, **dock) -> None:
    """An arm reaching into a part must be refused by the checker, and only because the part is there."""
    model, chk = build(**with_part)
    part = part_geoms(model, prefix)
    q = reach_into(chk, np.asarray(point_in, float) * IN, [g for g in chk.env_geoms if g not in part],
                   rest_off=part if rest_off else None, **dock)
    hit = part_geoms(model, hit_prefix or prefix)
    rep = ik.evaluate_multi(chk, q)
    arm = [g for g in chk.robot_geoms
           if model.body(model.geom_bodyid[g]).name.startswith(("arm_r", "gripper_r")) or chk.hand_side(g) == "R"]
    d_part, (ga, gb) = chk.min_distance([(a, b) for a in arm for b in hit], 1.0)
    names = f"{model.body(model.geom_bodyid[ga]).name} x {model.geom(gb).name}" if ga >= 0 else "none"
    _, chk0 = build(**without_part)
    rep0 = ik.evaluate_multi(chk0, q)
    check(d_part <= 0.0 and rep.env_clear <= d_part + 1e-9 and not rep.ok()
          and rep0.env_clear >= ik.ENV_CLEARANCE,
          f"{label}: right arm reaching into it ({names}, {d_part * 1e3:.1f} mm) is reported as a workcell "
          f"collision (env clearance {rep.env_clear * 1e3:.1f} mm, ok() False); without the part the same "
          f"posture keeps {rep0.env_clear * 1e3:.1f} mm to the workcell")


def wall_boxes(model, side: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(name, centre, half sizes) in inches of the built geoms of one bin wall."""
    return [(model.geom(g).name, model.geom_pos[g] / IN, model.geom_size[g] / IN)
            for g in part_geoms(model, f"{g2_model.BIN_WALL_GEOM_PREFIX}{side}")]


def check_bin_cutout(bin_size: tuple[float, float] | None = None) -> None:
    """The cutout in each wall; with `bin_size` for a bin of that footprint (wall pieces and rays only)."""
    sb = g2_model.SOURCE_BIN
    model0, chk0 = build(bin_size=bin_size)
    solid = {side: wall_boxes(model0, side) for side in g2_model.BIN_WALLS}
    mid = np.array([sb["x0"] + sb["w"] / 2, sb["y0"] + sb["d"] / 2])
    want = {"w": ([sb["x0"] + sb["wall"] / 2, mid[1]], [sb["wall"] / 2, sb["d"] / 2]),
            "e": ([sb["x0"] + sb["w"] - sb["wall"] / 2, mid[1]], [sb["wall"] / 2, sb["d"] / 2]),
            "s": ([mid[0], sb["y0"] + sb["wall"] / 2], [sb["w"] / 2, sb["wall"] / 2]),
            "n": ([mid[0], sb["y0"] + sb["d"] - sb["wall"] / 2], [sb["w"] / 2, sb["wall"] / 2])}
    at_default = bin_size is not None or (sb["x0"], sb["y0"], sb["w"], sb["d"]) == (132, 40, 48, 48)
    check(at_default and not g2_model.bin_cutout() and all(
        len(solid[k]) == 1 and solid[k][0][0] == f"bin_wall_{k}"
        and np.allclose(solid[k][0][1], [*want[k][0], sb["h"] / 2], atol=1e-9)
        and np.allclose(solid[k][0][2], [*want[k][1], sb["h"] / 2], atol=1e-9) for k in want),
        f"cutout off (the default): each bin wall is one box, floor to the {sb['h']:g} in rim, {sb['wall']} in thick, "
        + ("where the tracked plan's model has it (bin 48 x 48 in at x 132, y 40)" if bin_size is None
           else f"round the {sb['w']:g} x {sb['d']:g} in bin"))
    n_env0 = len(chk0.env_geoms)

    cases = [dict(side="w", w=24.0, sill=16.0, x=0.0), dict(side="w", w=sb["d"] * 0.75, sill=24.0, x=-sb["d"] / 12),
             dict(side="e", w=24.0, sill=16.0, x=6.0), dict(side="s", w=sb["w"] / 2, sill=0.0, x=-sb["w"] / 4),
             dict(side="n", w=float(sb["w"]), sill=20.0, x=0.0)]      # s: up to the wall's end; n: the whole wall
    for cut in cases:
        model, chk = build(cutout=cut, bin_size=bin_size)
        d, side, h = chk.data, cut["side"], sb["h"]
        P = f"{g2_model.BIN_WALL_GEOM_PREFIX}{side}"
        tag = f"cutout {cut['w']:g} in wide, sill {cut['sill']:g} in, wall {side}, offset {cut['x']:g} in"
        pieces = wall_boxes(model, side)
        names = [n for n, _, _ in pieces]
        length = sb["d"] if side in ("w", "e") else sb["w"]
        lo, hi = cut["x"] - cut["w"] / 2, cut["x"] + cut["w"] / 2
        expect = [f"{P}_sill"] * (cut["sill"] > 0) + [f"{P}_a"] * (lo > -length / 2) + [f"{P}_b"] * (hi < length / 2)
        others = [wall_boxes(model, k) for k in g2_model.BIN_WALLS if k != side]
        same = all(len(o) == 1 and o[0][0] == solid[k][0][0] and np.allclose(o[0][1], solid[k][0][1], rtol=0, atol=1e-9)
                   and np.allclose(o[0][2], solid[k][0][2], rtol=0, atol=1e-9)
                   for o, k in zip(others, [k for k in g2_model.BIN_WALLS if k != side]))
        world = world_geom_names(model)
        check(names == expect and all("wall" in n for n in names) and same
              and [n for n in world if n not in names] == [n for n in BASE_GEOMS if n != P]
              and g2_model.bin_cutout() == cut,
              f"{tag}: the wall is {', '.join(n.removeprefix(P + '_') for n in names)}, every name has \"wall\" in it; "
              "the other walls and the rest of the workcell are as without it")
        # the pieces add up to the old wall minus the opening
        (_, c0, h0), = solid[side]
        vol = sum(float(np.prod(2 * hs)) for _, _, hs in pieces)
        opening = cut["w"] * sb["wall"] * (h - cut["sill"])
        inside = all(np.all(c - hs >= c0 - h0 - 1e-9) and np.all(c + hs <= c0 + h0 + 1e-9) for _, c, hs in pieces)
        apart = all(np.any(np.abs(pieces[i][1] - pieces[j][1]) >= pieces[i][2] + pieces[j][2] - 1e-9)
                    for i in range(len(pieces)) for j in range(i + 1, len(pieces)))
        check(abs(vol - (float(np.prod(2 * h0)) - opening)) < 1e-6 and inside and apart,
              f"{tag}: {len(pieces)} pieces inside the old wall's box, not overlapping, volume {vol:.1f} in3 = old wall "
              f"{float(np.prod(2 * h0)):.1f} - opening {opening:.1f}")
        # rays across the wall, from 10 in outside toward the inside
        along = 1 if side in ("w", "e") else 0
        inward = np.zeros(3)
        inward[1 - along] = 1.0 if side in ("w", "s") else -1.0
        outer = c0[1 - along] - inward[1 - along] * sb["wall"] / 2        # outside face of the wall

        def across(a: float, z: float) -> float:
            o = np.zeros(3)
            o[along], o[1 - along], o[2] = mid[along] + a, outer - 10 * inward[1 - along], z
            return ray(model, d, o, inward, g2_model.BIN_WALL_GEOM_PREFIX)

        span = (sb["w"] if along == 1 else sb["d"]) - sb["wall"]       # outside face to the opposite wall's inside face
        e, zc = 0.05, (cut["sill"] + h) / 2
        # (an edge of the opening at the wall's end is inside the next wall: no ray there)
        free = [across(cut["x"], zc), across(cut["x"], cut["sill"] + e), across(cut["x"], h - e)] \
            + ([across(lo + e, zc)] if lo > -length / 2 else []) + ([across(hi - e, zc)] if hi < length / 2 else [])
        hit = ([across(cut["x"], cut["sill"] - e)] if cut["sill"] > 0 else []) \
            + ([across(lo - e, zc)] if lo > -length / 2 else []) + ([across(hi + e, zc)] if hi < length / 2 else [])
        top = np.zeros(3)
        top[along], top[1 - along], top[2] = mid[along] + cut["x"], c0[1 - along], h + 10
        down = ray(model, d, top, [0, 0, -1], P)
        sill_seen = h + 10 - down if np.isfinite(down) else 0.0
        check(all(abs(f - (10 + span)) < 1e-6 for f in free) and all(abs(x - 10) < 1e-6 for x in hit)
              and abs(sill_seen - cut["sill"]) < 1e-6,
              f"{tag}: rays through the middle and just inside each edge of the opening meet nothing until the "
              f"opposite wall ({free[0]:.2f} in); just outside the sides and under the sill they stop at this wall "
              f"({len(hit)} rays); from above, the sill top is at {sill_seen:.2f} in")
        geoms = part_geoms(model, P)
        pairs = set(chk.env_pairs())
        check(set(geoms) <= set(chk.env_geoms) and len(chk.env_geoms) == n_env0 - 1 + len(geoms)
              and all((a, g) in pairs and chk.required[(a, g)] == ik.ENV_CLEARANCE for a in chk.robot_geoms for g in geoms)
              and all(model.geom_contype[g] == 2 and model.geom_conaffinity[g] == 1 for g in geoms),
              f"{tag}: the pieces are workcell geoms of ik.Checker, paired with each robot geom at "
              f"{ik.ENV_CLEARANCE * 1e3:.0f} mm, and collide in the physics replay")

    too_wide = dict(side="w", w=sb["d"] + 0.5, sill=16.0, x=0.0)
    check(raises(lambda: build(cutout=too_wide, bin_size=bin_size)),
          f"a cutout {too_wide['w']:g} in wide in the {sb['d']:g} in w wall raises")
    if bin_size is not None:
        return

    # an arm through the opening, on the sill and on a side: w wall, opening centred on the bin station
    cut = dict(side="w", w=24.0, sill=16.0, x=BIN_STATION[1] / IN - mid[1])
    dock = dict(dock=BIN_STATION, dock_x=BIN_STATION_X)
    model, chk = build(cutout=cut)
    P = f"{g2_model.BIN_WALL_GEOM_PREFIX}w"
    face_x, yc = sb["x0"] + sb["wall"] / 2, mid[1] + cut["x"]
    through = np.array([face_x, yc, cut["sill"] + 9.0])
    q = reach_into(chk, through * IN, chk.env_geoms, **dock)
    rep = ik.evaluate_multi(chk, q)
    right_arm = lambda c: [g for g in c.robot_geoms  # noqa: E731
                           if c.model.body(c.model.geom_bodyid[g]).name.startswith(("arm_r", "gripper_r"))]
    c_wall = chk.clearance([(a, b) for a in right_arm(chk) for b in part_geoms(model, P)], 1.0)
    err = float(np.linalg.norm(chk.tcp("tcp_r")[0] - through * IN))
    rep0 = ik.evaluate_multi(chk0, q)
    d0 = chk0.clearance([(a, b) for a in right_arm(chk0) for b in part_geoms(model0, P)], 1.0)
    check(err < 0.01 and c_wall.ok() and rep.env_clear >= ik.ENV_CLEARANCE and d0.distance < 0.0 and not rep0.ok(),
          f"through the opening: right hand in the wall plane, {through[2] - cut['sill']:.0f} in above the sill (off "
          f"{err * 1e3:.1f} mm): arm {c_wall.distance * 1e3:.1f} mm from the wall pieces ({chk.pair_names(c_wall.pair)}), "
          f"workcell clearance {rep.env_clear * 1e3:.1f} mm, allowed; in the solid wall the same posture is "
          f"{d0.distance * 1e3:.1f} mm, refused")
    chk.set_q(q)
    mujoco.mj_forward(model, chk.data)
    look = [sb["x0"], yc, sb["h"] - 4]
    for p in render(model, chk.data, "bin_cutout_w24_sill16", look,
                    {"front": (0.0, -10.0), "side": (90.0, -5.0), "top": (0.0, -89.0), "iso": (-50.0, -25.0)}):
        print(f"  render: {p}")
    contact_case("cutout sill (without: sill 8 in lower)", P, [face_x, yc, cut["sill"] - 0.5], dict(cutout=cut),
                 dict(cutout={**cut, "sill": cut["sill"] - 8.0}), hit_prefix=f"{P}_sill", rest_off=True, **dock)
    contact_case("cutout side (without: opening 16 in wider)", P, [face_x, yc - cut["w"] / 2 - 0.5, cut["sill"] + 9.0],
                 dict(cutout=cut), dict(cutout={**cut, "w": cut["w"] + 16.0}), hit_prefix=f"{P}_a", rest_off=True, **dock)

    # a digging exemption cannot name a piece (needs a scoop model: its own process)
    proxy = g2_model.cad_dir() / "broccoli_scoop" / "revf2" / "out" / "proxy" / "A_m10" / "collision_proxy.json"
    if not proxy.exists():
        print("  (no Rev F2 scoop files: the digging exemption is not tried against the pieces)")
        return
    code = (
        "import g2_model, ik\n"
        "chk = ik.Checker(g2_model.build_model())\n"
        "m = chk.model\n"
        "names = [m.geom(g).name for g in chk.env_geoms if m.geom(g).name.startswith('bin_wall_w')]\n"
        "assert names == ['bin_wall_w_sill', 'bin_wall_w_a', 'bin_wall_w_b'], names\n"
        "for n in names + ['bin_']:\n"
        "    for value in (0.0, None):\n"
        "        try:\n"
        "            chk.clearance('env', 1.0, ik.Relax((('tool_r_', n, value),)))\n"
        "        except ValueError:\n"
        "            continue\n"
        "        raise SystemExit('rule naming ' + n + ' was accepted')\n"
        "pa, lim, _ = chk._group('env', ik.dig_relax(0.005))\n"
        "low = {m.geom(int(b)).name for (a, b), v in zip(pa, lim) if v != ik.ENV_CLEARANCE}\n"
        "assert low == {'bin_floor'} and len(pa) == len(chk.env_pairs()), low\n"
        "print('CUTOUT_RELAX_OK')\n")
    env = {**os.environ, "G2_TOOL": "revf2_a", "G2_CAMERA": "forearm", "BIN_CUTOUT_W_IN": "24", "BIN_CUTOUT_SILL_IN": "16"}
    run = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True)
    check("CUTOUT_RELAX_OK" in run.stdout,
          "with Rev F2 scoops (G2_TOOL=revf2_a, cutout 24 in, sill 16 in): a Relax rule naming bin_wall_w_sill, _a, "
          "_b or the whole bin raises, and dig_relax lowers only the scoop x bin_floor pairs"
          + ("" if "CUTOUT_RELAX_OK" in run.stdout else f" [{(run.stderr or run.stdout).strip()[-200:]}]"))


def raises(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def faces(model, data, centre_in, z: float, prefix: str, reach: float = 60.0) -> tuple[list[float], list[float]]:
    """By ray at height z (inches), along -x, +x, -y, +y from a centre: the distance to the first face
    of the `prefix` geoms seen from the centre (inside faces), and the distance from the centre of the
    first face seen from `reach` away looking back at it (outside faces)."""
    c = np.array([centre_in[0], centre_in[1], z], float)
    dirs = [np.array(v, float) for v in ([-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0])]
    return ([ray(model, data, c, v, prefix) for v in dirs],
            [reach - ray(model, data, c + reach * v, -v, prefix) for v in dirs])


def check_bin_footprint() -> None:
    fx, my = g2_model.BIN_FACE_X_IN, g2_model.BIN_MID_Y_IN
    for w, dd in ((38.0, 44.0), (54.0, 40.0)):
        model, chk = build(bin_size=(w, dd))
        sb, d = g2_model.SOURCE_BIN, chk.data
        h, t = sb["h"], sb["wall"]
        mid = np.array([fx + w / 2, my])
        inside, outside = faces(model, d, mid, h / 2, g2_model.BIN_WALL_GEOM_PREFIX)
        west = 30 - ray(model, d, [fx - 30, my, h / 2], [1, 0, 0], g2_model.BIN_WALL_GEOM_PREFIX)
        corner = [h + 5 - ray(model, d, [fx + w - sx, my + sy * (dd / 2 - 0.25), h + 5], [0, 0, -1], "bin_")
                  for sx, sy in ((0.25, 1), (0.25, -1), (-0.25, 1), (-0.25, -1))]
        bottom = h - ray(model, d, [mid[0], mid[1], h], [0, 0, -1], "bin_")
        check(np.allclose(inside, [w / 2 - t, w / 2 - t, dd / 2 - t, dd / 2 - t], atol=1e-6)
              and np.allclose(outside, [w / 2, w / 2, dd / 2, dd / 2], atol=1e-6) and abs(west) < 1e-6
              and np.allclose(corner[:2], h, atol=1e-6) and all(np.isinf(c) or c < -1e6 for c in corner[2:])
              and abs(bottom - t) < 1e-6 and world_geom_names(model) == BASE_GEOMS,
              f"bin {w:g} x {dd:g} in: by ray the w wall's outside face is still at x {fx + west:g}, the e wall's at "
              f"x {mid[0] + outside[1]:g}, the s and n walls' at y {mid[1] - outside[2]:g} and {mid[1] + outside[3]:g} "
              f"(middle {my:g}); inside it is {inside[0] + inside[1]:g} x {inside[2] + inside[3]:g} in; the rim is "
              f"{corner[0]:g} in high to the far corners and nothing stands beyond them; same geom names")
        want = dict(x0=fx, y0=my - dd / 2, w=w, d=dd)
        check(g2_model.layout_options() == {"bin_footprint_in": want},
              f"bin {w:g} x {dd:g} in: layout_options() = {g2_model.layout_options()}")
        print(f"  -- bin cutout in the {w:g} x {dd:g} in bin")
        check_bin_cutout((w, dd))
    model, chk = build(bin_size=(42.0, 46.0), cutout=dict(side="w", w=20.0, sill=18.0, x=-4.0))
    sb = g2_model.SOURCE_BIN
    for p in render(model, chk.data, "bin_42x46", [sb["x0"] + sb["w"] / 2, my, sb["h"] / 2],
                    {"front": (0.0, -10.0), "top": (90.0, -89.0), "iso": (-50.0, -30.0)}):
        print(f"  render: {p}")
    # the s wall of a bin 30 in along y stands where the inside of the default bin is
    dd = 30.0
    contact_case(f"s wall of a bin {dd:g} in along y (without: the default bin)", f"{g2_model.BIN_WALL_GEOM_PREFIX}s",
                 [fx + 9.0, my - dd / 2 + 0.25, DEFAULTS["SOURCE_BIN"]["h"] - 0.5], dict(bin_size=(48.0, dd)), {},
                 rest_off=True, dock=BIN_STATION, dock_x=BIN_STATION_X)
    check(raises(lambda: build(bin_size=(70.0, 48.0))) and raises(lambda: g2_model.bin_footprint(0.0, 48.0)),
          "a bin 70 in along x (past the room's +x wall) and a bin of no size raise")


def check_dest_box() -> None:
    hp = DEFAULTS["HOPPER"]
    D, W = g2_model.DEST_GEOM_PREFIX, g2_model.DEST_BOX_WALL_GEOM_PREFIX
    moved = dict(w=16.0, d=30.0, rim=47.0, depth=10.0, x=54.0, y=101.0, plat_w=30.0, plat_d=32.0)
    for label, box in (("carton, default place", dict(w=23.0, d=28.0, rim=50.0, depth=12.0, x=None, y=None,
                                                      plat_w=40.0, plat_d=35.0)),
                       ("carton, moved and resized", moved)):
        model, chk = build(box=box)
        d, b, op = chk.data, g2_model.dest_box(), g2_model.dest_opening()
        names = world_geom_names(model)
        walls = [f"{W}{k}" for k in "wesn"]
        check(names == ["floor", f"{D}platform", f"{D}box_floor"] + walls + BASE_GEOMS[-5:]
              and all("wall" in n for n in walls) and not any(n.startswith("hopper") for n in names),
              f"{label}: the workcell is the floor, {D}platform, {D}box_floor, {', '.join(walls)} and the bin; no hopper")
        c = np.array([hp["cx"] if box["x"] is None else box["x"], hp["cy"] if box["y"] is None else box["y"]], float)
        t, rim, z0 = b["wall"], box["rim"], box["rim"] - box["depth"]
        inside, outside = faces(model, d, c, rim - 1.0, D)
        tops = [rim + 5 - ray(model, d, [c[0] + sx * (box["w"] - t) / 2, c[1] + sy * (box["d"] - t) / 2, rim + 5],
                              [0, 0, -1], D) for sx, sy in ((-1, 0), (1, 0), (0, -1), (0, 1), (1, 1), (-1, -1))]
        bottom = rim - ray(model, d, [c[0], c[1], rim], [0, 0, -1], D)
        _, plat = faces(model, d, c, z0 / 2, D)
        plat_top = [rim + 5 - ray(model, d, [c[0] + sx * (box["plat_w"] / 2 - 0.1), c[1] + sy * (box["plat_d"] / 2 - 0.1),
                                             rim + 5], [0, 0, -1], D) for sx, sy in ((1, 1), (-1, -1))]
        under = ray(model, d, [c[0], c[1], 0.0], [0, 0, 1], D)
        check(np.allclose(inside, [box["w"] / 2 - t, box["w"] / 2 - t, box["d"] / 2 - t, box["d"] / 2 - t], atol=1e-6)
              and np.allclose(outside, [box["w"] / 2, box["w"] / 2, box["d"] / 2, box["d"] / 2], atol=1e-6)
              and np.allclose(tops, rim, atol=1e-6) and abs(bottom - (z0 + t)) < 1e-6 and t == 0.25
              and np.allclose(plat, [box["plat_w"] / 2, box["plat_w"] / 2, box["plat_d"] / 2, box["plat_d"] / 2], atol=1e-6)
              and np.allclose(plat_top, z0, atol=1e-6) and abs(under) < 1e-6,
              f"{label}: by ray the carton is {outside[0] + outside[1]:g} x {outside[2] + outside[3]:g} in outside and "
              f"{inside[0] + inside[1]:g} x {inside[2] + inside[3]:g} in inside round ({c[0]:g}, {c[1]:g}), walls "
              f"{outside[0] - inside[0]:g} in, rim at {tops[0]:g} in on every wall and corner, inside bottom at "
              f"{bottom:g} in; the platform is {plat[0] + plat[1]:g} x {plat[2] + plat[3]:g} in, from the room floor "
              f"to {plat_top[0]:g} in")
        check({k: op[k] for k in ("kind", "shape", "centre", "outer", "rim", "wall")}
              == dict(kind="box", shape="rect", centre=(c[0], c[1]), outer=(box["w"], box["d"]), rim=rim, wall=t)
              and np.allclose(op["size"], [inside[0] + inside[1], inside[2] + inside[3]], atol=1e-6)
              and abs(op["depth"] - (rim - bottom)) < 1e-6 and sorted(op) == OPENING_KEYS,
              f"{label}: dest_opening() says the same: {op}")
        built = [(model.geom(g).name, model.geom_pos[g] / IN, model.geom_size[g] / IN) for g in part_geoms(model, D)]
        apart = all(np.any(np.abs(built[i][1] - built[j][1]) >= built[i][2] + built[j][2] - 1e-9)
                    for i in range(len(built)) for j in range(i + 1, len(built)))
        vol = sum(float(np.prod(2 * hs)) for n, _, hs in built if n != f"{D}platform")
        shell = box["w"] * box["d"] * box["depth"] - (box["w"] - 2 * t) * (box["d"] - 2 * t) * (box["depth"] - t)
        check(apart and abs(vol - shell) < 1e-6 and len(built) == 6,
              f"{label}: platform, bottom and four walls do not overlap; the carton's volume {vol:.1f} in3 is the "
              f"outside block minus the inside one")
        geoms, pairs = part_geoms(model, D), set(chk.env_pairs())
        reloaded = mujoco.MjModel.from_xml_string((g2_model.BUILD / "g2_workcell.xml").read_text())
        check(set(geoms) <= set(chk.env_geoms) and len(chk.env_geoms) == len(geoms) + 5
              and all((a, g) in pairs and chk.required[(a, g)] == ik.ENV_CLEARANCE for a in chk.robot_geoms for g in geoms)
              and all(model.geom_contype[g] == 2 and model.geom_conaffinity[g] == 1 for g in geoms)
              and reloaded.ngeom == model.ngeom,
              f"{label}: the 6 pieces are workcell geoms of ik.Checker, paired with each robot geom at "
              f"{ik.ENV_CLEARANCE * 1e3:.0f} mm, collide in the physics replay and are in build/g2_workcell.xml")
        opts = g2_model.layout_options()
        check(opts == {"destination_in": {**op, "platform": dict(w=box["plat_w"], d=box["plat_d"], h=z0)}}
              and json.loads(json.dumps(opts))["destination_in"]["kind"] == "box",
              f"{label}: layout_options() has the opening and the platform under destination_in")
        if box["x"] is None:
            for p in render(model, d, "dest_box", [c[0], c[1], rim - 6.0]):
                print(f"  render: {p}")

    first = dict(w=23.0, d=28.0, rim=50.0, depth=12.0, x=None, y=None, plat_w=40.0, plat_d=35.0)
    wall_pt = [hp["cx"] + (first["w"] - 0.25) / 2, hp["cy"], first["rim"] - 0.5]
    contact_case("carton wall e (without: the carton and platform 8 in lower)", D, wall_pt, dict(box=first),
                 dict(box={**first, "rim": first["rim"] - 8.0}), hit_prefix=f"{W}e", rest_off=True)

    def with_slab() -> None:
        g2_model.FRAME_SLAB_IN = 1.0
        try:
            build(box=first)
        finally:
            g2_model.FRAME_SLAB_IN = 0.0

    slab0 = g2_model.FRAME_SLAB_IN
    check(raises(lambda: build(box=first, bail={})) and raises(lambda: build(box=first, jib={}))
          and (slab0 > 0 or raises(with_slab)),
          "the carton with the bail, with the jib or with the slab raises")
    g2_model.FRAME_SLAB_IN = slab0
    check(raises(lambda: build(box={**first, "rim": 10.0})) and raises(lambda: build(box={**first, "plat_w": 12.0}))
          and raises(lambda: build(box={**first, "w": 0.4})) and raises(lambda: build(box={**first, "x": 10.0})),
          "a carton with its rim below its own height, on a platform smaller than itself, with no room inside its "
          "walls, or with its platform through the room wall raises")

    # the same options by environment variable (a fresh process; nothing is built)
    env_set = {"DEST": "box", "DEST_BOX_W_IN": "16", "DEST_BOX_D_IN": "30", "DEST_BOX_RIM_IN": "47",
               "DEST_BOX_DEPTH_IN": "10", "DEST_BOX_X_IN": "54", "DEST_BOX_Y_IN": "101", "DEST_PLATFORM_W_IN": "30",
               "DEST_PLATFORM_D_IN": "32", "BIN_W_IN": "38", "BIN_D_IN": "44", "ROOM_W_IN": "200", "ROOM_D_IN": "170"}
    clean = {k: v for k, v in os.environ.items()
             if k not in ("HOPPER_BAIL", "HOPPER_JIB", "FRAME_SLAB_IN", "HOPPER_RIM_IN", *env_set)}
    code = "import json, g2_model; print('OPTIONS', json.dumps(g2_model.layout_options()))"
    run = subprocess.run([sys.executable, "-c", code], env={**clean, **env_set}, cwd=ROOT, capture_output=True, text=True)
    build(box=moved, bin_size=(38.0, 44.0), room=dict(w=200.0, d=170.0))
    here = json.loads(json.dumps(g2_model.layout_options()))
    line = next((ln for ln in run.stdout.splitlines() if ln.startswith("OPTIONS ")), "OPTIONS null")
    check(json.loads(line.removeprefix("OPTIONS ")) == here and sorted(here) == ["bin_footprint_in", "destination_in", "room_in"],
          "set by environment variable (DEST=box, DEST_BOX_*, DEST_PLATFORM_*, BIN_W_IN, BIN_D_IN, ROOM_*): "
          f"layout_options() is what the same values give here, with {', '.join(sorted(here))}"
          + ("" if run.returncode == 0 else f" [{run.stderr.strip()[-200:]}]"))
    bad = [subprocess.run([sys.executable, "-c", "import g2_model"], env={**clean, **extra}, cwd=ROOT,
                          capture_output=True, text=True)
           for extra in (dict(DEST="box", HOPPER_BAIL="1"), dict(DEST="box", HOPPER_JIB="1"), dict(DEST="carton"))]
    check(all(r.returncode != 0 and "ValueError" in r.stderr for r in bad),
          "DEST=box with HOPPER_BAIL=1 or HOPPER_JIB=1, and an unknown DEST, fail at import with a ValueError")


def main() -> int:
    hp, hb = g2_model.HOPPER, g2_model.HOPPER_BASE
    print(f"== G2_TOOL={g2_model.TOOL} G2_ARM={g2_model.ARM}")

    model, chk = build()
    names = world_geom_names(model)
    check(names == BASE_GEOMS, f"defaults: the workcell is the {len(BASE_GEOMS)} geoms the tracked plan was made "
                               f"with, nothing above the hopper")
    n_env0 = len(chk.env_geoms)
    check(g2_model.layout_options() == {} and np.allclose(model.geom("floor").pos, [192 * IN / 2, 160 * IN / 2, 0], atol=0),
          "defaults: layout_options() is empty; the floor is centred in the 192 x 160 in room")
    op = g2_model.dest_opening()
    c0 = np.array([hp["cx"], hp["cy"]], float)
    inside, outside = faces(model, chk.data, c0, hp["rim"] - 1.0, "hopper_wall_")
    bottom = hp["rim"] - ray(model, chk.data, [*c0, hp["rim"]], [0, 0, -1], "hopper_")
    top = hp["rim"] + 5 - ray(model, chk.data, [c0[0] + hp["inner_r"] + hp["wall"] / 2, c0[1], hp["rim"] + 5], [0, 0, -1], "hopper_wall_")
    check(op == dict(kind="hopper", shape="round", centre=(50.0, 105.5), size=(38.0, 38.0), outer=(39.0, 39.0),
                     rim=hp["rim"], depth=12.5, wall=0.5) and sorted(op) == OPENING_KEYS
          and np.allclose(inside, 19.0, atol=1e-6) and np.allclose(outside, 19.5, atol=1e-6)
          and abs(hp["rim"] - bottom - 12.5) < 1e-6 and abs(top - hp["rim"]) < 1e-6,
          f"defaults: dest_opening() is the drum (round, centre (50, 105.5), 38 in inside, rim {hp['rim']:g}, "
          f"12.5 in deep inside), and by ray the built drum is {inside[0] + inside[1]:g} in inside, "
          f"{outside[0] + outside[1]:g} outside, rim at {top:g} in, bottom plate top at {bottom:g} in")

    for corner, sign in g2_model.JIB_POST_CORNERS.items():
        print(f"  -- bail and jib on, post at the {corner.replace('_', ' ')} corner")
        model, chk = build(bail={}, jib=dict(corner=corner))
        d = chk.data
        b, j = g2_model.BAIL, g2_model.JIB
        bail, jib = part_geoms(model, g2_model.BAIL_GEOM_PREFIX), part_geoms(model, g2_model.JIB_GEOM_PREFIX)
        check([model.geom(g).name.removeprefix(g2_model.BAIL_GEOM_PREFIX) for g in bail]
              == ["roof_a", "drop_a", "roof_b", "drop_b", "eye"]
              and [model.geom(g).name.removeprefix(g2_model.JIB_GEOM_PREFIX) for g in jib] == ["post", "arm", "chain"],
              "bail = two roof halves, two end drops and the eye; jib = post, arm and chain")
        env, pairs = set(chk.env_geoms), set(chk.env_pairs())
        check(set(bail + jib) <= env and len(env) == n_env0 + len(bail + jib)
              and all((a, g) in pairs for a in chk.robot_geoms for g in bail + jib),
              f"all {len(bail + jib)} pieces are workcell geoms of ik.Checker, paired with each of the "
              f"{len(chk.robot_geoms)} robot geoms at ENV_CLEARANCE")
        check(all(model.geom_contype[g] == 2 and model.geom_conaffinity[g] == 1 for g in bail + jib),
              "they collide with the robot in the physics replay (contype 2, conaffinity 1)")
        reloaded = mujoco.MjModel.from_xml_string((g2_model.BUILD / "g2_workcell.xml").read_text())
        check(reloaded.ngeom == model.ngeom, "build/g2_workcell.xml (what replay.py loads) has them too")

        c = np.array([hp["cx"], hp["cy"], hp["rim"]], float)
        up, u = np.array([0, 0, 1.0]), g2_model.bail_points()["u"]
        P = g2_model.BAIL_GEOM_PREFIX
        under = ray(model, d, c, up, P)
        check(abs(under - b["clear"]) < 0.02, f"bail underside over the drum centre: {under:.2f} in above the rim "
                                              f"(BAIL clear {b['clear']})")
        half = b["span"] / 2
        fall = (b["clear"] - b["end_clear"]) / (half - b["thick"])       # of the roof, per inch along the band
        top = 60 - ray(model, d, c + 3.0 * u + [0, 0, 60], -up, P)
        check(abs(top - (b["clear"] + b["band"] - 3.0 * fall)) < 0.02,
              f"band top 3 in beside the centre: {top:.2f} in above the rim (clear + band = {b['clear'] + b['band']} "
              f"at the peak, falling {fall:.3f} in per in)")
        eye = (c[2] + 60) - ray(model, d, c + 0.5 * u + [0, 0, 60], -up, P)
        check(abs(eye - g2_model.bail_eye_top_in()) < 0.02 and abs(eye - 63.0) < 0.01,
              f"lifting eye top: {eye:.2f} in above the floor (the layout's overall height is 63)")
        eave = ray(model, d, c + (half - b["thick"] - 0.05) * u, up, P)
        check(abs(eave - b["end_clear"] - 0.05 * fall) < 0.01, f"bail underside at the eave: {eave:.2f} in above the "
                                                               f"rim (BAIL end_clear {b['end_clear']})")
        ends = [60 - ray(model, d, c + s * 60 * u, -s * u, P) for s in (1, -1)]
        check(max(abs(e - half) for e in ends) < 0.01,
              f"bail ends: {ends[0]:.2f} and {ends[1]:.2f} in from the drum centre (span / 2 = {half}), "
              f"{ends[0] - hp['inner_r'] - hp['wall']:.2f} in outside the drum wall")
        low = (c[2] - 30) + ray(model, d, c + (half - b["thick"] / 2) * u - [0, 0, 30], up, P) - c[2]
        check(abs(low + b["drop_below"]) < 0.01, f"end drops start {-low:.2f} in below the rim")
        across = np.cross(up, u)
        thick = 20 - ray(model, d, c + 6 * u + 10 * across + [0, 0, 60], -across, P) \
            - ray(model, d, c + 6 * u - 10 * across + [0, 0, 60], across, P)
        check(np.isinf(thick), "nothing of the bail above 60 in beside the eye (ray test of the test itself)")
        z_mid = c[2] + b["end_clear"] + (b["clear"] - b["end_clear"]) * (1 - 6 / (half - b["thick"])) + b["band"] / 2
        o = np.array([*(c[:2] + 6 * u[:2]), z_mid])
        thick = 20 - ray(model, d, o + 10 * across, -across, P) - ray(model, d, o - 10 * across, across, P)
        check(abs(thick - b["thick"]) < 0.01, f"band thickness across the bail plane: {thick:.2f} in (BAIL thick {b['thick']})")

        J = g2_model.JIB_GEOM_PREFIX
        pts = g2_model.jib_points()
        post_xy = np.array([hp["cx"] + j["post_dx"], hp["cy"] + sign * j["post_dy"]])
        check(np.allclose(pts["post_foot"][:2], post_xy)
              and hb["x0"] < post_xy[0] < hb["x0"] + hb["w"] and hb["y0"] < post_xy[1] < hb["y0"] + hb["d"],
              f"post axis at ({post_xy[0]:.1f}, {post_xy[1]:.1f}) in: on the base top, "
              f"{hb['x0'] + hb['w'] - post_xy[0]:.1f} in from its right edge, "
              f"{min(post_xy[1] - hb['y0'], hb['y0'] + hb['d'] - post_xy[1]):.1f} in from its "
              f"{'front' if sign < 0 else 'rear'} edge")
        post_top = 100 - ray(model, d, [*post_xy, 100], -up, f"{J}post")
        post_foot = ray(model, d, [*post_xy, 0], up, f"{J}post")
        check(abs(post_top - (hp["rim"] + j["post_top"])) < 0.01 and abs(post_foot - hb["h"]) < 0.01,
              f"post from {post_foot:.2f} in (base top) to {post_top:.2f} in ({post_top - hp['rim']:.2f} above the rim)")
        dia = 20 - ray(model, d, [post_xy[0] - 10, post_xy[1], 40], [1, 0, 0], f"{J}post") \
            - ray(model, d, [post_xy[0] + 10, post_xy[1], 40], [-1, 0, 0], f"{J}post")
        check(abs(dia - j["post_dia"]) < 0.01, f"post diameter {dia:.2f} in")
        run = pts["arm_tip"] - pts["arm_joint"]
        slope = np.arctan2(run[2], np.linalg.norm(run[:2]))
        mid = (pts["arm_joint"] + pts["arm_tip"]) / 2
        arm_top = 100 - ray(model, d, [mid[0], mid[1], 100], -up, f"{J}arm")
        arm_under = ray(model, d, [mid[0], mid[1], hp["rim"]], up, f"{J}arm")
        want = j["arm_h"] / 2 / np.cos(slope)
        check(abs(arm_top - (mid[2] + want)) < 0.01 and abs(hp["rim"] + arm_under - (mid[2] - want)) < 0.01,
              f"jib arm half way: underside {arm_under:.2f} in above the rim, top {arm_top - hp['rim']:.2f} in; "
              f"it rises {np.degrees(slope):.1f} deg from {j['arm_joint']} in at the post to {j['arm_tip']} in "
              f"above the rim over the drum centre")
        tip_under = ray(model, d, c + 0.3 * (pts["arm_joint"] - pts["arm_tip"]) / np.linalg.norm(run) * [1, 1, 0], up, f"{J}arm")
        check(abs(tip_under - (j["arm_tip"] - want - 0.3 * np.cos(slope) * np.tan(slope))) < 0.05,
              f"jib arm underside near its free end: {tip_under:.2f} in above the rim")
        over = 100 - ray(model, d, [c[0], c[1], 100], -up, J) - c[2]
        check(abs(over - (j["arm_tip"] + want)) < 0.01,
              f"jib arm top over the drum centre: {over:.2f} in above the rim, {c[2] + over:.2f} in above the floor")
        past = ray(model, d, c + [0, 0, j["arm_tip"]], pts["arm_tip"] - pts["arm_joint"], f"{J}arm") * np.cos(slope)
        check(abs(past - j["arm_past"]) < 0.01, f"the arm ends {past:.2f} in past the drum centre")
        chain = ray(model, d, c + [0, 10, j["arm_tip"] - 3.0], [0, -1, 0], f"{J}chain")
        eye_top = g2_model.bail_eye_top_in()
        low = [ray(model, d, [c[0], c[1] + 10, eye_top + dz], [0, -1, 0], f"{J}chain") for dz in (0.05, -0.05)]
        check(abs(chain - (10 - j["chain_dia"] / 2)) < 0.01 and abs(low[0] - chain) < 0.01 and np.isinf(low[1]),
              f"chain: {j['chain_dia']:.1f} in thick on the drum axis, from the arm down to the eye")
        for p in render(model, d, f"bail_jib_{corner}"):
            print(f"  render: {p}")

    print("  -- parameters")
    model, chk = build(bail=dict(dir_deg=90.0, clear=6.0), rim=54.0)
    c = np.array([hp["cx"], hp["cy"], 54.0])
    P = g2_model.BAIL_GEOM_PREFIX
    ends = [60 - ray(model, chk.data, c + [0, s * 60, 0], [0, -s, 0], P) for s in (1, -1)]
    under = ray(model, chk.data, c, [0, 0, 1], P)
    wall_top = model.geom("hopper_wall_0").pos[2] + model.geom("hopper_wall_0").size[2]
    check(max(abs(e - g2_model.BAIL["span"] / 2) for e in ends) < 0.01 and abs(under - 6.0) < 0.02
          and np.isinf(ray(model, chk.data, c + [60, 0, 0], [-1, 0, 0], P)) and abs(wall_top - 54 * IN) < 1e-9
          and not part_geoms(model, g2_model.JIB_GEOM_PREFIX),
          f"BAIL dir_deg 90, clear 6, rim 54, jib off: the band runs along y, underside {under:.2f} in above the "
          f"54 in rim, no jib")

    print("  -- an arm in contact")
    b, j = DEFAULTS["BAIL"], DEFAULTS["JIB"]
    cx, cy, rim = DEFAULTS["HOPPER"]["cx"], DEFAULTS["HOPPER"]["cy"], DEFAULTS["HOPPER"]["rim"]
    half = b["span"] / 2 - b["thick"]
    frac = 0.6                                                # along the right half of the roof, from the eave
    bail_pt = np.array([cx + half * (1 - frac), cy, rim + b["end_clear"] + frac * (b["clear"] - b["end_clear"]) + b["band"] / 2])
    contact_case("bail", g2_model.BAIL_GEOM_PREFIX, bail_pt, dict(bail={}), {})
    for corner, sign in g2_model.JIB_POST_CORNERS.items():
        joint = np.array([cx + j["post_dx"], cy + sign * j["post_dy"], rim + j["arm_joint"]])
        tip = np.array([cx, cy, rim + j["arm_tip"]])
        contact_case(f"jib arm, post {corner.replace('_', ' ')}", g2_model.JIB_GEOM_PREFIX,
                     joint + 0.3 * (tip - joint), dict(jib=dict(corner=corner)), {},
                     hit_prefix=f"{g2_model.JIB_GEOM_PREFIX}arm")

    print("  -- bin cutout")
    check_bin_cutout()

    print("  -- bin footprint")
    check_bin_footprint()

    print("  -- carton as the destination")
    check_dest_box()

    print("  -- room")
    model, chk = build(room=dict(w=200.0, d=170.0))
    check(np.allclose(model.geom("floor").pos, [100 * IN, 85 * IN, 0]) and world_geom_names(model) == BASE_GEOMS
          and g2_model.layout_options() == {"room_in": dict(w=200.0, d=170.0)}
          and raises(lambda: build(room=dict(w=170.0))) and raises(lambda: build(room=dict(d=120.0))),
          "room 200 x 170 in: the floor is centred in it, nothing else changes, layout_options() has room_in; a room "
          "170 in along x (bin outside) or 120 in along y (hopper base outside) raises")
    model, chk = build(rim=54.0)
    check(g2_model.layout_options() == {"hopper_rim_in": 54.0} and g2_model.dest_opening()["rim"] == 54.0,
          "hopper rim 54 in: layout_options() has hopper_rim_in and dest_opening() the new rim")

    build()                                                   # leave build/g2_workcell.xml at the defaults
    ok = not FAILED
    print("WORKCELL_MODEL_OK", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
