"""Check the hopper bail and jib options of g2_model.py (HOPPER_BAIL, HOPPER_JIB) and how ik.py sees them.

    .venv/bin/python check_workcell_model.py

It builds the workcell several times in one process (the options are plain dicts of g2_model) and checks:
- defaults: nothing above the hopper, the workcell geoms are the ones the tracked plan was made with;
- bail and jib on, post at either corner: the sizes measured on the built model (by ray) are the
  parameters, every piece is a workcell geom of ik.Checker and paired with every robot geom;
- the bail follows BAIL["dir_deg"] and both parts follow the rim height;
- an arm posture that touches the bail, and one that touches the jib arm, are reported by
  ik.evaluate_multi as a workcell collision; the same postures are farther from the workcell without
  the part.
Renders go to out/workcell_check/. Prints "WORKCELL_MODEL_OK True" when everything holds.
"""
from __future__ import annotations

import copy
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
DEFAULTS = {name: copy.deepcopy(getattr(g2_model, name)) for name in ("BAIL", "JIB", "HOPPER")}
# workcell geoms of the model the tracked plan was made with
BASE_GEOMS = (["floor", "hopper_base", "hopper_pedestal", "hopper_floor"] + [f"hopper_wall_{i}" for i in range(36)]
              + ["bin_floor", "bin_wall_w", "bin_wall_e", "bin_wall_s", "bin_wall_n"])
HOP_DOCK = (89 * IN, 105.5 * IN, np.pi)       # plan_bimanual.HOP_DOCK: chassis centre and yaw at the hopper


def check(ok: bool, text: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {text}")
    if not ok:
        FAILED.append(text)


def build(bail: dict | None = None, jib: dict | None = None, rim: float | None = None):
    """Build with the given changes to the default BAIL / JIB dicts and rim height (inches)."""
    for name, change in (("BAIL", bail), ("JIB", jib), ("HOPPER", None if rim is None else dict(rim=rim))):
        d = getattr(g2_model, name)
        d.clear()
        d.update(copy.deepcopy(DEFAULTS[name]))
        if name != "HOPPER":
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


def render(model, data, tag: str) -> list[Path]:
    import imageio.v3 as iio

    out = ROOT / "out" / "workcell_check"
    out.mkdir(parents=True, exist_ok=True)
    hp = g2_model.HOPPER
    lookat = np.array([hp["cx"], hp["cy"], hp["rim"] + 4.0]) * IN
    views = {"front": (90.0, -5.0), "side": (180.0, -5.0), "top": (90.0, -89.0), "iso": (50.0, -25.0)}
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


def reach_into(chk: ik.Checker, point_m: np.ndarray, keep_off: list[int], site: str = "tcp_r") -> dict[str, float]:
    """A posture with the right hand's TCP at a point: chassis at the hopper dock (free to slide along
    y and a little along x), torso joints 1 to 3 and the right arm free, the rest at reset. Only the `keep_off` workcell
    geoms (everything but the part under test) push the robot away."""
    joints = ["base_x", "base_y"] + ik.BODY[:3] + ik.ARM_R
    q = {n: 0.0 for n in chk.qadr}
    q.update(ik.RESET_POSE)
    q.update(dict(zip(ik.BASE, HOP_DOCK)))
    lo, hi = ik.bounds(chk.model, joints[2:])
    lo, hi = np.r_[85 * IN, HOP_DOCK[1] - 0.4, lo], np.r_[95 * IN, HOP_DOCK[1] + 0.4, hi]
    x0 = np.clip([q[n] for n in joints], lo + 1e-4, hi - 1e-4)
    others = [(a, b) for a in chk.robot_geoms for b in keep_off]
    want = ik.ENV_CLEARANCE + 0.02

    def residual(x: np.ndarray) -> np.ndarray:
        chk.set_q({**q, **dict(zip(joints, x))})
        d_others, _ = chk.min_distance(others, want + 0.05)
        return np.r_[10.0 * (chk.tcp(site)[0] - point_m), 30.0 * max(0.0, want - d_others), 0.01 * (x - x0)]

    sol = least_squares(residual, x0, bounds=(lo, hi), diff_step=1e-3, max_nfev=400)
    return {**q, **dict(zip(joints, map(float, sol.x)))}


def contact_case(label: str, prefix: str, point_in: np.ndarray, with_part: dict, without_part: dict,
                 hit_prefix: str | None = None) -> None:
    """An arm reaching into a part must be refused by the checker, and only because the part is there."""
    model, chk = build(**with_part)
    part = part_geoms(model, prefix)
    q = reach_into(chk, np.asarray(point_in, float) * IN, [g for g in chk.env_geoms if g not in part])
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


def main() -> int:
    hp, hb = g2_model.HOPPER, g2_model.HOPPER_BASE
    print(f"== G2_TOOL={g2_model.TOOL} G2_ARM={g2_model.ARM}")

    model, chk = build()
    names = world_geom_names(model)
    check(names == BASE_GEOMS, f"defaults: the workcell is the {len(BASE_GEOMS)} geoms the tracked plan was made "
                               f"with, nothing above the hopper")
    n_env0 = len(chk.env_geoms)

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

    build()                                                   # leave build/g2_workcell.xml at the defaults
    ok = not FAILED
    print("WORKCELL_MODEL_OK", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
