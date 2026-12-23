"""Check the end-effector option of g2_model.py (G2_TOOL, G2_CAMERA) and how ik.py sees it.

    .venv/bin/python check_tool_model.py --all                      # Omnipicker, then every scoop: no camera, forearm camera,
                                                                    # and (Rev F2) the camera mount stacked on the flange
    G2_TOOL=revf2_ab G2_CAMERA=forearm .venv/bin/python check_tool_model.py    # one configuration

For a scoop it checks, against the CAD outputs the model was built from: the pieces are on both
flanges and in the checker's robot geoms and hand pairs, each scoop (and camera) is paired with the
other parts of its own arm and a posture that folds the scoop into its own upper arm is reported as
a collision, the TCP sites sit where the proxy file
says, the tool mass, centre of mass and inertia are the file's, the left side is the mirror image of the
right (for revf2_ab: each side against its own file), and in a level carry posture the bowl floor is
on the low side with the lip forward on both arms. It also checks the clearance limits of ik.py:
each pair's own requirement, true distances in the reports, two scoops closer than SCOOP_CLEARANCE
refused, and (Rev F2) the digging exemption: the scoop near the bin floor is refused without it and
allowed with it, a scoop near a bin wall is refused with it, and a rule that names a wall raises.
With G2_CAMERA=flange (check_flange_mount) it also checks the stacked camera mount against its CAD outputs:
the plate thickness, the scoop and its sites moved by it along the tool axis on both arms, the mount's pieces
against the CAD's STL files in the world (they cover the parts, and how far they stand outside them), its
mass, the clearance pairs and their requirements with postures that only those pairs refuse, and the wrist bound.
Renders go to out/tool_check/. Prints "TOOL_MODEL_OK True" when everything holds.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
MIRROR_SIGNS = (-1, 1, -1, 1, -1, 1, -1)     # q_left = MIRROR_SIGNS * q_right is the mirror posture
MIRROR = np.diag([1.0, -1.0, 1.0])           # across the robot's mid-plane, base frame
# Right-arm j1..j7 (deg), inside the joint and coupled limits, where the scoop folds back into its own
# links 1 to 4 (found by the verifier of the tool option: 28 mm deep for s125, 18 mm for s100).
# j1 moves the whole arm and no distance inside it. In this posture the scoop is also deep in the torso.
SELF_FOLD_R_DEG = (0.0, -16.5, 15.5, -140.2, -107.9, 19.3, -74.9)
# Right-arm j1..j7 (deg), inside the limits, with the torso of the carry posture: the scoop is closer than
# SELF_CLEARANCE to its own link 2 (s125 overlaps it; with the forearm camera, that meets the upper arm
# too) while every pair that is not within one arm is clear, so only the same-arm pairs can refuse it.
SELF_ONLY_R_DEG = (-89.1, -82.7, 154.0, -136.0, -75.8, -16.2, -81.7)
# Mirrored arm joint 3 is turned from the carry posture in steps of this size until the two scoops are
# closer than SCOOP_CLEARANCE (about 0.28 rad for Rev F2), with every other pair still clear.
SCOOP_CLOSE_STEP = 0.01
# A two-arm dig in a 24 in bin (chassis in the room frame, m and rad): both scoops about 68 deg nose
# down with the lip about 30 mm above the bin floor, everything else clear of the walls. Solved from
# the reach study's deepest dig with ik.solve_multi(relax=ik.dig_relax(0.005)). The 30 in bin does not
# let the scoop within 50 mm of its floor (72 mm at best), so the test builds the lower bin.
DIG_BIN_HEIGHT_IN = 24
DIG_FLOOR_CLEARANCE = 0.005
DIG_Q = {
    "base_x": 2.9041, "base_y": 1.5245,
    "idx01_body_joint1": -0.8748, "idx02_body_joint2": 2.3518, "idx03_body_joint3": -1.3088,
    "idx04_body_joint4": -0.0191, "idx05_body_joint5": -0.004,
    "idx21_arm_l_joint1": 0.2047, "idx22_arm_l_joint2": -1.6959, "idx23_arm_l_joint3": 1.523,
    "idx24_arm_l_joint4": -1.0484, "idx25_arm_l_joint5": -1.6511, "idx26_arm_l_joint6": 0.1194,
    "idx27_arm_l_joint7": 0.0669,
    "idx61_arm_r_joint1": -0.2584, "idx62_arm_r_joint2": -1.6772, "idx63_arm_r_joint3": -1.4967,
    "idx64_arm_r_joint4": -0.9737, "idx65_arm_r_joint5": 1.6175, "idx66_arm_r_joint6": 0.0979,
    "idx67_arm_r_joint7": -0.0456,
}
# G2_CAMERA=flange. How far the mount's convex pieces may stand outside the real parts (m):
MOUNT_PLATE_BRIDGE = 0.002     # plate with mast: outside its own cross-sections (1 mm slices along the mast)
MOUNT_HEAD_EXCESS = 0.004      # head: outside the cradle, the cap and the housing box
# The mount of the CAD is the right arm's; on the left arm it is turned half a turn about the tool axis
HALF_TURN = np.diag([-1.0, -1.0, 1.0])
# Elbow angles (deg) at which the wrist bound is looked at, and the steps of the scan over j5, j6 and j7
WRIST_SCAN_J4_DEG = (-114.0, -100.0, -60.0)
FAILED: list[str] = []


def check(ok: bool, text: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {text}")
    if not ok:
        FAILED.append(text)


def carry_posture(chk, ik, g2_model) -> tuple[dict[str, float], str]:
    """A level two-arm carry posture with the chassis at the origin: the forearm-camera study's CARRY
    (solved for a flange-mounted scoop), made exactly mirror-symmetric."""
    path = g2_model.cad_dir() / "camera_forearm" / "out" / "postures.json"
    src = json.loads(path.read_text())["postures"]["CARRY"]["q"]
    q = {n: 0.0 for n in ik.BASE + ik.HEAD}
    q.update({n: float(src[n]) for n in ik.BODY + ik.ARM_R})
    q.update({nl: s * q[nr] for nl, nr, s in zip(ik.ARM_L, ik.ARM_R, MIRROR_SIGNS)})
    return q, f"CARRY of {path.relative_to(g2_model.cad_dir())}"


def own_arm_groups(chk, ik, s: str) -> dict[str, list[tuple[int, int]]]:
    """The checker's self pairs between the scoop / camera of arm s and the other parts of that arm."""
    m = chk.model
    bname = lambda g: m.body(m.geom_bodyid[g]).name       # noqa: E731

    def part(g: int) -> str | None:
        kind = chk.attachment(g)
        if kind == "tool":
            return "scoop" if chk.hand_side(g) == s.upper() else None
        if not bname(g).startswith(f"arm_{s}_"):
            return None
        return kind if kind in ("camera", "mount") else bname(g).removeprefix(f"arm_{s}_")

    groups: dict[str, list[tuple[int, int]]] = {}
    for a, b in chk.self_pairs:
        pa, pb = part(a), part(b)
        if pa and pb:
            if pb in ("scoop", "camera", "mount") and pa != "scoop":
                pa, pb = pb, pa
            groups.setdefault(f"{pa} x {pb}", []).append((a, b))
    return groups


def world_vertices(model, data, geom: int) -> np.ndarray:
    mesh = model.geom_dataid[geom]
    v = model.mesh_vert[model.mesh_vertadr[mesh]: model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
    return v @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]


def local_vertices(model, geom: int) -> np.ndarray:
    """Mesh vertices in the frame of the body the geom is on."""
    mesh = model.geom_dataid[geom]
    v = model.mesh_vert[model.mesh_vertadr[mesh]: model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, model.geom_quat[geom])
    return v @ R.reshape(3, 3).T + model.geom_pos[geom]


def same_hull(model_v: np.ndarray, file_v: np.ndarray, tol: float = 1e-5) -> bool:
    """The model's piece is the convex hull of the file's vertices: every model vertex is one of the
    file's, and the two hulls have the same volume (MuJoCo drops vertices that are not hull corners)."""
    from scipy.spatial import ConvexHull, cKDTree

    near = cKDTree(file_v).query(model_v)[0].max()
    va, vb = ConvexHull(model_v).volume, ConvexHull(file_v).volume
    return bool(near < tol and abs(va - vb) < 1e-4 * vb)


def hull_corners(verts: np.ndarray) -> np.ndarray:
    """The corner points of the convex hull of verts (what MuJoCo keeps of a mesh)."""
    from scipy.spatial import ConvexHull

    return verts[ConvexHull(verts).vertices]


def hull_gap(point: np.ndarray, verts: np.ndarray) -> float:
    """How far a point is outside the convex hull of verts (negative: inside)."""
    from scipy.spatial import ConvexHull

    eq = ConvexHull(verts).equations
    return float((eq[:, :3] @ point + eq[:, 3]).max())


def body_inertia(model, body: int) -> np.ndarray:
    """A body's inertia tensor about its centre of mass, axes parallel to the body frame."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, model.body_iquat[body])
    R = R.reshape(3, 3)
    return R @ np.diag(model.body_inertia[body]) @ R.T


def check_dig_exemption(g2_model, ik, tag: str) -> None:
    """The digging exemption, on a model with a lower bin (see DIG_Q). Builds the model twice: with the
    lower bin, and again as it was, so that build/g2_workcell.xml is left as the configuration says."""
    height, overhead = g2_model.SOURCE_BIN["h"], (g2_model.BAIL["on"], g2_model.JIB["on"])
    g2_model.SOURCE_BIN["h"] = DIG_BIN_HEIGHT_IN
    g2_model.BAIL["on"] = g2_model.JIB["on"] = True       # so that a rule can try to name them
    try:
        chk = ik.Checker(g2_model.build_model())
    finally:
        g2_model.SOURCE_BIN["h"] = height
        g2_model.BAIL["on"], g2_model.JIB["on"] = overhead
    m = chk.model
    gname = lambda g: m.geom(g).name                      # noqa: E731
    is_tool = lambda g: gname(g).startswith(ik.TOOL_GEOM)  # noqa: E731
    env = chk.env_pairs()
    floor = [p for p in env if is_tool(p[0]) and gname(p[1]) == "bin_floor"]
    walls = [p for p in env if is_tool(p[0]) and gname(p[1]).startswith("bin_wall")]
    others = [p for p in env if p not in set(floor)]
    relax = ik.dig_relax(DIG_FLOOR_CLEARANCE)
    q = {**{n: 0.0 for n in chk.qadr}, **DIG_Q}
    plain, dig = ik.evaluate_multi(chk, q), ik.evaluate_multi(chk, q, relax=relax)
    d_floor = chk.min_distance(floor, 1.0)[0]
    c_other = chk.clearance(others, 1.0)
    pitch = [chk.bowl(s)["pitch_deg"] for s in "rl"]
    print(f"  dig: {DIG_BIN_HEIGHT_IN} in bin, floors {pitch[0]:.1f} / {pitch[1]:.1f} deg, scoop to bin floor "
          f"{d_floor * 1e3:.1f} mm, every other workcell pair {c_other.distance * 1e3:.1f} mm or more "
          f"({chk.pair_names(c_other.pair)})")
    check(DIG_FLOOR_CLEARANCE <= d_floor < ik.ENV_CLEARANCE and c_other.ok()
          and not plain.ok() and abs(plain.env_clear - d_floor) < 1e-9 and plain.limits()["env"] == ik.ENV_CLEARANCE,
          f"dig: without the exemption the posture is refused: scoop {d_floor * 1e3:.1f} mm from the bin floor "
          f"(reported {plain.env_clear * 1e3:.1f} mm against {plain.limits()['env'] * 1e3:.0f} mm, {plain.closest['env']})")
    check(dig.ok() and abs(dig.env_clear - c_other.distance) < 1e-9 and dig.limits()["env"] == c_other.required
          and (dig.self_clear, dig.hand_clear) == (plain.self_clear, plain.hand_clear),
          f"dig: with dig_relax({DIG_FLOOR_CLEARANCE}) it is allowed; the report then holds the next pair, "
          f"{dig.closest['env']} {dig.env_clear * 1e3:.1f} mm against {dig.limits()['env'] * 1e3:.0f} mm; self and "
          "scoop-to-scoop clearances are unchanged")
    tight = ik.dig_relax(d_floor + 0.005)
    rep = ik.evaluate_multi(chk, q, relax=tight)
    check(not rep.ok() and abs(rep.env_clear - d_floor) < 1e-9 and abs(rep.limits()["env"] - d_floor - 0.005) < 1e-12,
          f"dig: a stated floor clearance 5 mm above the distance refuses it ({rep.env_clear * 1e3:.1f} mm against "
          f"{rep.limits()['env'] * 1e3:.1f} mm)")
    one = ik.evaluate_multi(chk, q, relax=ik.dig_relax(DIG_FLOOR_CLEARANCE, sides="r"))
    check(not one.ok() and gname(chk.clearance("env", 1.0, ik.dig_relax(DIG_FLOOR_CLEARANCE, sides="r")).pair[0])
          .startswith(f"{ik.TOOL_GEOM}l_"),
          f"dig: exempting the right scoop only still refuses the left one ({one.closest['env']} "
          f"{one.env_clear * 1e3:.1f} mm against {one.limits()['env'] * 1e3:.0f} mm)")
    pa, lim, _ = chk._group("env", relax)
    changed = {(int(a), int(b)) for (a, b), v in zip(pa, lim) if v != ik.ENV_CLEARANCE}
    check(changed == set(floor) and len(pa) == len(env) and all(v == DIG_FLOOR_CLEARANCE for (a, b), v in zip(pa, lim)
                                                              if (int(a), int(b)) in changed),
          f"dig: the exemption changes the {len(floor)} scoop x bin_floor pairs and no other of the {len(env)} "
          "workcell pairs (this model has no product geoms)")
    T = f"{ik.TOOL_GEOM}r_"
    present = {gname(g) for g in chk.env_geoms}
    refused = [("a bin wall", (T, "bin_wall", 0.0)), ("every bin part", (T, "bin_", 0.0)),
               ("an arm link", ("arm_r_link5", "bin_floor", 0.0)), ("the forearm camera", (f"{ik.CAMERA_GEOM}r_", "bin_floor", 0.0)),
               ("the flange camera mount", (f"{ik.MOUNT_GEOM}r_", "bin_floor", 0.0)),
               ("the hopper base", (T, "hopper_base", 0.0)), ("the hopper floor", (T, "hopper_floor", 0.0)),
               ("the hopper pedestal", (T, "hopper_pedestal", 0.0)), ("a hopper wall", (T, "hopper_wall_0", 0.0)),
               ("the bail", (T, g2_model.BAIL_GEOM_PREFIX, 0.0)), ("the jib", (T, g2_model.JIB_GEOM_PREFIX, 0.0)),
               ("the bail, not checked", (T, g2_model.BAIL_GEOM_PREFIX, None)),
               ("everything starting with h", (T, "h", 0.0)), ("everything starting with b", (T, "b", 0.0)),
               ("an empty workcell name", (T, "", 0.0)),
               ("the bin floor, not checked", (T, "bin_floor", None)), ("the bin floor at -10 mm", (T, "bin_floor", -0.01)),
               ("the bin floor at nan", (T, "bin_floor", float("nan"))), ("the bin floor at a string", (T, "bin_floor", "0.0")),
               ("product at -10 mm", (T, "product", -0.01))]
    check(all(any(n.startswith(wc) for n in present) for _, (_, wc, _) in refused if wc not in ("", "product")),
          f"dig: the model for the refusals has every part they name (bail and jib on, {len(present)} workcell geoms)")
    for label, rule in refused:
        for group in ("env", "self"):
            try:
                chk.clearance(group, 1.0, ik.Relax((rule,)))
                check(False, f"dig: a rule naming {label} {rule} is refused (asked for the {group} pairs)")
            except ValueError as e:
                if group == "env":
                    check(True, f"dig: a rule naming {label} raises ({str(e)[:90]}...)")
    try:
        ok_rules = ik.Relax(((T, "bin_floor", 0.0), (T, "product", None), (T, "product", 0.0), (T, "product_piece", 0.01)))
        c = chk.clearance("env", 1.0, ok_rules)       # right scoop only: the left one is still held to 50 mm
        check(gname(c.pair[0]).startswith(f"{ik.TOOL_GEOM}l_") and gname(c.pair[1]) == "bin_floor",
              "dig: the allowed rules are accepted (right scoop: bin_floor at 0, product not checked, product at 0 "
              "and at 10 mm)")
    except ValueError as e:
        check(False, f"dig: the allowed rules pass ({e})")
    try:
        ik.dig_relax(0.005, floor="hopper_floor")
        chk.clearance("env", 1.0, ik.dig_relax(0.005, floor="hopper_floor"))
        check(False, "dig: dig_relax with another floor geom is refused")
    except ValueError:
        check(True, "dig: dig_relax(floor=\"hopper_floor\") raises when used")
    # the scoop pushed toward a bin wall: refused with the exemption
    qw, c_wall = dict(q), chk.clearance(walls, 1.0, relax)
    for _ in range(200):
        if c_wall.distance < ik.ENV_CLEARANCE - 0.01:
            break
        qw["base_y"] -= 0.005
        chk.set_q(qw)
        c_wall = chk.clearance(walls, 1.0, relax)
    rep = ik.evaluate_multi(chk, qw, relax=relax)
    check(0.0 < c_wall.distance < ik.ENV_CLEARANCE and c_wall.required == ik.ENV_CLEARANCE and not rep.ok()
          and rep.env_clear < rep.limits()["env"] == ik.ENV_CLEARANCE,
          f"dig: chassis moved {(q['base_y'] - qw['base_y']) * 1e3:.0f} mm toward a wall: {chk.pair_names(c_wall.pair)} "
          f"{c_wall.distance * 1e3:.1f} mm is refused with the exemption (reported {rep.closest['env']} "
          f"{rep.env_clear * 1e3:.1f} mm against {rep.limits()['env'] * 1e3:.0f} mm)")
    chk.set_q(q)
    mujoco.mj_forward(m, chk.data)
    lookat = (chk.data.site_xpos[m.site("tcp_r").id] + chk.data.site_xpos[m.site("tcp_l").id]) / 2
    for path in render(m, chk.data, f"{tag}_dig", lookat + [0, 0, 0.3]):
        print(f"  render: {path}")
    g2_model.build_model()      # leave build/g2_workcell.xml as this configuration's own model


def render(model, data, tag: str, lookat: np.ndarray) -> list[Path]:
    import imageio.v3 as iio

    out = ROOT / "out" / "tool_check"
    out.mkdir(parents=True, exist_ok=True)
    views = {"front": (180.0, 0.0), "side": (90.0, 0.0), "top": (180.0, -89.0), "iso": (140.0, -25.0)}
    paths = []
    with mujoco.Renderer(model, height=720, width=1280) as r:
        for name, (az, el) in views.items():
            cam = mujoco.MjvCamera()
            cam.lookat[:] = lookat
            cam.distance, cam.azimuth, cam.elevation = 2.0, az, el
            r.update_scene(data, camera=cam)
            paths.append(out / f"{tag}_{name}.png")
            iio.imwrite(paths[-1], r.render())
    return paths


def run_one() -> bool:
    import g2_model
    import ik

    tag = g2_model.TOOL + (f"_{g2_model.CAMERA}_camera" if g2_model.CAMERA else "")
    print(f"== G2_TOOL={g2_model.TOOL} G2_CAMERA={g2_model.CAMERA or '(none)'} G2_ARM={g2_model.ARM}")
    model = g2_model.build_model()
    chk = ik.Checker(model)
    m, d = model, chk.data
    gname = lambda g: m.geom(g).name                      # noqa: E731
    bname = lambda g: m.body(m.geom_bodyid[g]).name       # noqa: E731
    tool = {s: [g for g in range(m.ngeom) if gname(g).startswith(f"{ik.TOOL_GEOM}{s}_")] for s in "rl"}
    cam = {s: [g for g in range(m.ngeom) if gname(g).startswith(f"{ik.CAMERA_GEOM}{s}_")] for s in "rl"}
    mount = {s: [g for g in range(m.ngeom) if gname(g).startswith(f"{ik.MOUNT_GEOM}{s}_")] for s in "rl"}
    flange = g2_model.CAMERA == "flange"
    mount_mass = g2_model.flange_mount_inertial()["mass"] if flange else 0.0
    robot, env = set(chk.robot_geoms), set(chk.env_geoms)
    pairs = {frozenset(p) for p in chk.self_pairs}
    hand = {frozenset(p) for p in chk.hand_pairs}
    print(f"  model: {m.nbody} bodies, {m.njnt} joints, {m.ngeom} geoms; checker: {len(robot)} robot geoms, "
          f"{len(env)} workcell geoms, {len(chk.self_pairs)} self pairs, {len(chk.hand_pairs)} hand pairs")

    reloaded = mujoco.MjModel.from_xml_string((g2_model.BUILD / "g2_workcell.xml").read_text())
    check(reloaded.ngeom == m.ngeom and abs(reloaded.body_mass.sum() - m.body_mass.sum()) < 1e-6,
          "build/g2_workcell.xml (what replay.py loads) reloads with the same geoms and mass")

    if g2_model.HAS_GRIPPER:
        grip = {s: [g for g in chk.robot_geoms if bname(g).startswith(f"gripper_{s}")] for s in "rl"}
        check(not tool["r"] and not tool["l"] and not cam["r"] and not cam["l"] and not mount["r"] and not mount["l"]
              and not ik.has_flange_camera(m), "no scoop, forearm camera or flange mount geoms")
        check(all(chk.hand_side(g) == s.upper() for s in "rl" for g in grip[s]) and
              len(hand) == len(grip["r"]) * len(grip["l"]) > 0,
              f"hand pairs are exactly gripper_l x gripper_r ({len(grip['l'])} x {len(grip['r'])})")
        check(all(m.site(f"tcp_{s}").bodyid[0] == m.body(f"gripper_{s}_base_link").id for s in "rl"),
              "tcp_r / tcp_l are on the gripper base links")
        return not FAILED

    docs = {s: g2_model.load_tool_proxy(s) for s in "rl"}
    S = {s: g2_model.tool_side_map(docs[s], s) for s in "rl"}
    for s in "rl":
        print(f"  proxy {s}: {g2_model.tool_proxy_path(s)}")
    print(f"  left arm, from its file: (x, y, z) -> {np.diag(S['l']).astype(int).tolist()} in arm_l_end_link")
    if g2_model.TOOL in g2_model.REVF2_TOOLS:
        want_opt = dict(zip("rl", g2_model.REVF2_TOOLS[g2_model.TOOL]))
        check(all(docs[s].get("option") == want_opt[s] and docs[s].get("m_deg") == 10.0 for s in "rl"),
              f"Rev F2 options by arm: right {docs['r'].get('option')}, left {docs['l'].get('option')}, both mounted "
              f"{docs['r'].get('m_deg')} deg (wanted {want_opt['r']} / {want_opt['l']})")
    check(not any(m.body(b).name.startswith("gripper") for b in range(m.nbody)) and ik.GRIP_R not in chk.qadr,
          "no gripper bodies or gripper joints in the model")
    wc = [g for g in chk.env_geoms]
    body_geoms = [g for g in chk.robot_geoms if ik._side(bname(g)) == "B"]
    for s in "rl":
        doc = docs[s]
        o = "l" if s == "r" else "r"
        end = m.body(f"arm_{s}_end_link").id
        names = [f"{ik.TOOL_GEOM}{s}_{p['name']}" for p in doc["pieces"]]
        check([gname(g) for g in tool[s]] == names and all(m.geom_bodyid[g] == end for g in tool[s]),
              f"{s}: the file's {len(names)} pieces are geoms on arm_{s}_end_link")
        check(all(same_hull(local_vertices(m, g), np.array(p["vertices_m"]) @ S[s].T)
                  for g, p in zip(tool[s], doc["pieces"])),
              f"{s}: piece vertices in the end-link frame equal the file's" + (" mapped as it says" if s == "l" else ""))
        check(set(tool[s]) <= robot and all(chk.hand_side(g) == s.upper() for g in tool[s]),
              f"{s}: pieces are robot geoms of the checker and count as the {s.upper()} hand")
        other_arm = [g for g in chk.robot_geoms if bname(g).startswith(f"arm_{o}") and g not in tool[o]]
        own = {k: [g for g in chk.robot_geoms if bname(g) == f"arm_{s}_link{k}" and g not in cam[s]]
               for k in range(1, 8)}
        check(not any(frozenset((a, b)) in pairs | hand for a in tool[s] for b in mount[s]),
              f"{s}: the scoop is not paired with the camera mount of its own flange ({len(mount[s])} pieces: "
              + ("bolted together, the adapter lies on the plate)" if flange else "none in this model)"))
        held = [g for k in range(1, 7) for g in own[k]] + cam[s]
        groups = own_arm_groups(chk, ik, s)
        want = {f"scoop x link{k}" for k in range(1, 7)} | ({"scoop x camera"} if cam[s] else set())
        check(all(own[k] for k in own) and want <= set(groups)
              and all(frozenset((a, b)) in pairs for a in tool[s] for b in held),
              f"{s}: pieces are paired with their own arm's links 1 to 6 ({len(held) - len(cam[s])} geoms)"
              + (f" and own camera ({len(cam[s])})" if cam[s] else "") + " at SELF_CLEARANCE")
        check(not any(frozenset((a, b)) in pairs | hand for a in tool[s] for b in own[7] + tool[s])
              and all(m.body_weldid[m.geom_bodyid[g]] == m.body(f"arm_{s}_link7").id for g in tool[s]),
              f"{s}: not paired with link 7 or each other: the scoop is rigidly fixed to link 7 (the flange)")
        check(all(frozenset((a, b)) in pairs for a in tool[s] for b in body_geoms + other_arm),
              f"{s}: pieces are paired with every body/head/chassis geom ({len(body_geoms)}) and the other arm "
              f"({len(other_arm)}) at SELF_CLEARANCE")
        # TCP site
        pos, R = g2_model.tool_tcp(doc, s)
        site = m.site(f"tcp_{s}")
        Rs = np.zeros(9)
        mujoco.mju_quat2Mat(Rs, site.quat)
        Rs = Rs.reshape(3, 3)
        lip = S[s] @ np.array(doc["tcp"]["lip_centre"]["xyz_m"])
        axes = doc["tcp"]["axes_in_end_link"]
        fwd = S[s] @ np.array(axes["floor_forward_a"])
        nrm = S[s] @ np.array(next(v for k, v in axes.items() if k.startswith("floor_normal")))
        err = float(np.linalg.norm(site.pos - lip))
        check(site.bodyid[0] == end and err < 1e-6 and np.allclose(Rs[:, 0], fwd, atol=1e-5)
              and np.allclose(Rs[:, 2], nrm, atol=1e-5) and abs(np.linalg.det(Rs) - 1) < 1e-6,
              f"{s}: tcp_{s} on arm_{s}_end_link at the lip centre {np.round(site.pos, 5).tolist()} "
              f"(file {np.round(lip, 5).tolist()}, off {err * 1e3:.4f} mm), x = floor forward, z = floor normal")
        # mass
        tb = m.body(f"tool_{s}")
        pay = doc["payload_for_the_sim"]
        com = S[s] @ np.array(pay["tool_com_m"])
        sub = [b for b in range(m.nbody) if b == end or m.body_parentid[b] == end]
        check(tb.parentid[0] == end and abs(tb.mass[0] - pay["tool_mass_kg"]) < 1e-9
              and np.allclose(tb.ipos, com, atol=1e-9) and np.all(tb.inertia > 0),
              f"{s}: tool mass {tb.mass[0]:.4f} kg (file {pay['tool_mass_kg']}), centre of mass "
              f"{np.round(tb.ipos, 5).tolist()} (file {np.round(com, 5).tolist()}), principal inertia "
              f"{np.round(tb.inertia, 5).tolist()} kg m2")
        if "inertia" in pay:
            t = pay["inertia"]["about_com_kg_m2"]
            If = np.array([[t["ixx"], t["ixy"], t["ixz"]], [t["ixy"], t["iyy"], t["iyz"]], [t["ixz"], t["iyz"], t["izz"]]])
            If = S[s] @ If @ S[s].T
            Im = body_inertia(m, tb.id)
            solid = pay["tool_mass_kg"] * g2_model._solid_inertia(
                [np.array(p["vertices_m"]) @ S[s].T for p in doc["pieces"]])[1]
            check(np.abs(Im - If).max() < 1e-9
                  and np.allclose(np.sort(tb.inertia), np.sort(pay["inertia"]["principal_kg_m2"]), atol=2e-6),
                  f"{s}: inertia tensor about the centre of mass is the file's (ixx, iyy, izz, iyz = "
                  f"{Im[0, 0]:.6f}, {Im[1, 1]:.6f}, {Im[2, 2]:.6f}, {Im[1, 2]:+.6f} kg m2; file iyz "
                  f"{If[1, 2]:+.6f}); the solid pieces would give {np.round(np.diag(solid), 6).tolist()}")
        # bowl frame: the flat floor
        bowl = g2_model.bowl_frame(s, doc)
        if bowl["floor_rear"] is not None:
            tcpd = doc["tcp"]
            centre, front = (S[s] @ np.array(tcpd[k]["xyz_m"]) for k in ("bowl_centre", "ramp_start_centre"))
            pts = {k: np.array(m.site(f"{n}{s}").pos) for k, n in g2_model.BOWL_SITES.items()}
            rear = pts["floor_rear"]
            flat = np.linalg.norm(front - rear)
            mount = float(np.rad2deg(np.arcsin(abs(fwd[1]))))
            ramp = S[s] @ np.array(axes["ramp_forward"])
            ramp_deg = float(np.rad2deg(np.arccos(np.clip(ramp @ fwd, -1, 1))))
            floor_piece = np.array(next(p for p in doc["pieces"] if p["name"] == "floor_flat")["vertices_m"]) @ S[s].T
            gaps = [hull_gap(pts[k], floor_piece) for k in pts]
            check(np.allclose(pts["floor_centre"], centre, atol=1e-6) and np.allclose(pts["floor_front"], front, atol=1e-6)
                  and np.allclose(rear, centre - (front - centre), atol=1e-6)
                  and np.allclose((front - rear) / flat, fwd, atol=5e-4) and abs((rear - centre) @ nrm) < 5e-5
                  and max(gaps) < 0.004 and all(m.site(f"{n}{s}").bodyid[0] == end for n in g2_model.BOWL_SITES.values())
                  and abs(mount - doc["m_deg"]) < 0.01 and abs(ramp_deg - doc["ramp_deg"]) < 0.01,
                  f"{s}: bowl sites: flat floor from rear {np.round(rear, 4).tolist()} to front "
                  f"{np.round(front, 4).tolist()} ({flat * 1e3:.1f} mm, along the floor axis, at most "
                  f"{max(gaps) * 1e3:.1f} mm off the floor_flat piece); floor {mount:.2f} deg to the tool axis "
                  f"(file m {doc['m_deg']}), ramp {ramp_deg:.2f} deg steeper (file {doc['ramp_deg']})")
        check(abs(sum(m.body_mass[b] for b in sub) - m.body_mass[end] - pay["tool_mass_kg"] - mount_mass) < 1e-9,
              f"{s}: everything past the flange weighs the tool mass" + (f" and the camera mount's {mount_mass:.3f} kg"
                                                                        if flange else "")
              + f" (end link itself {m.body_mass[end]:.4f} kg)")
    check(hand == {frozenset((a, b)) for a in tool["r"] for b in tool["l"]}
          and all(chk.required[p] == ik.SCOOP_CLEARANCE for p in chk.hand_pairs)
          and ik.SCOOP_CLEARANCE == 0.02 and ik.HAND_CLEARANCE == 0.005,
          f"hand pairs are exactly scoop x scoop ({len(tool['r'])} x {len(tool['l'])} = {len(hand)}), each required "
          f"{ik.SCOOP_CLEARANCE * 1e3:.0f} mm (SCOOP_CLEARANCE; the Omnipicker's HAND_CLEARANCE stays "
          f"{ik.HAND_CLEARANCE * 1e3:.0f} mm)")
    check({(a, b) for a in tool["r"] + tool["l"] for b in wc} <= set(chk.env_pairs())
          and all(chk.required[p] == ik.ENV_CLEARANCE for p in chk.env_pairs()),
          f"every scoop piece is paired with every workcell geom ({len(wc)}); all {len(chk.env_pairs())} workcell "
          f"pairs are required {ik.ENV_CLEARANCE * 1e3:.0f} mm")
    wrist_all = {p for p in chk.self_pairs if chk.camera_wrist_pair(*p)}
    own_mount = {p for p in chk.self_pairs if chk.mount_requirement(*p) == ik.MOUNT_OWN_ARM_CLEARANCE}
    check(set(chk.required) == set(chk.env_pairs()) | set(chk.self_pairs) | set(chk.hand_pairs)
          and all(chk.required[p] == (ik.CAMERA_WRIST_CLEARANCE if p in wrist_all else ik.MOUNT_OWN_ARM_CLEARANCE
                                      if p in own_mount else ik.SELF_CLEARANCE) for p in chk.self_pairs)
          and bool(own_mount) == flange,
          f"every checked pair has a requirement: {len(chk.self_pairs) - len(wrist_all) - len(own_mount)} self pairs "
          f"{ik.SELF_CLEARANCE * 1e3:.0f} mm, {len(wrist_all)} camera x own wrist pairs "
          f"{ik.CAMERA_WRIST_CLEARANCE * 1e3:.0f} mm, {len(own_mount)} flange mount x own arm pairs "
          f"{ik.MOUNT_OWN_ARM_CLEARANCE * 1e3:.0f} mm")
    check(all(m.geom_contype[g] == 1 and m.geom_conaffinity[g] == 2 for s in "rl" for g in tool[s] + cam[s] + mount[s]),
          "scoop and camera pieces collide with the workcell in the physics replay (contype 1, conaffinity 2)")
    if not flange:
        lo, hi = ik.bounds(m, ik.ARM_R + ik.ARM_L)
        rng = np.array([m.jnt_range[m.joint(n).id] for n in ik.ARM_R + ik.ARM_L])
        w = [i for i, n in enumerate(ik.ARM_R + ik.ARM_L) if n in ik.WRIST_J7]
        check(not mount["r"] and not mount["l"] and not ik.has_flange_camera(m) and len(w) == 2
              and np.allclose(lo[w], rng[w, 0] + ik.LIMIT_MARGIN) and np.allclose(hi[w], rng[w, 1] - ik.LIMIT_MARGIN)
              and ik.wrist_excess(m, {n: 1.5 for n in ik.WRIST_J7}) == 0.0 and "camera_plate" not in docs["r"],
              f"no flange camera mount without G2_CAMERA=flange: no fmnt_ geoms, the scoop file is used as it is, the "
              f"wrist roll keeps the joint's own bound ({np.rad2deg(hi[w[0]]):.1f} deg)")

    if flange:
        check(not cam["r"] and not cam["l"], "no forearm camera geoms with G2_CAMERA=flange")
        check_flange_mount(g2_model, ik, chk, tool, mount, docs)
    elif g2_model.CAMERA:
        man, parts = g2_model.load_camera_parts()
        for s in "rl":
            l5 = m.body(f"arm_{s}_link5").id
            check(len(cam[s]) > 0 and all(m.geom_bodyid[g] == l5 for g in cam[s]) and set(cam[s]) <= robot
                  and all(chk.hand_side(g) is None for g in cam[s]),
                  f"{s}: {len(cam[s])} camera/bracket pieces on arm_{s}_link5, robot geoms of the checker, not a hand")
            Sy = np.diag([1.0, 1.0 if s == "r" else -1.0, 1.0])
            allv = np.vstack([local_vertices(m, g) for g in cam[s]])
            src = np.vstack([v for _, v in parts]) @ Sy
            check(np.allclose(allv.min(0), src.min(0), atol=1e-5) and np.allclose(allv.max(0), src.max(0), atol=1e-5),
                  f"{s}: pieces span the envelopes' bounding box {np.round(allv.min(0), 4).tolist()} .. "
                  f"{np.round(allv.max(0), 4).tolist()} m in link 5")
            for part, _ in parts:
                b = m.body(f"fcam_{s}_{part['name']}")
                check(b.parentid[0] == l5 and abs(b.mass[0] - part["mass_g"] * 1e-3) < 1e-9,
                      f"{s}: {part['name']} mass {b.mass[0]:.4f} kg (manifest {part['mass_g']} g)")
            o = "l" if s == "r" else "r"
            others = body_geoms + [g for g in chk.robot_geoms if bname(g).startswith(f"arm_{o}")]
            link = {k: [g for g in chk.robot_geoms if bname(g) == f"arm_{s}_link{k}" and g not in cam[s]]
                    for k in range(1, 8)}
            own_links = [g for k in (1, 2, 3, 4, 6, 7) for g in link[k]]
            check(all(frozenset((a, b)) in pairs for a in cam[s] for b in others + own_links + tool[s]),
                  f"{s}: camera pieces are paired with the body ({len(body_geoms)}), the whole other side "
                  f"({len(others) - len(body_geoms)}), their own links 1 to 4, 6 and 7 ({len(own_links)}) and "
                  f"their own scoop ({len(tool[s])})")
            wrist = {frozenset((a, b)) for a in cam[s] for b in link[6] + link[7]}
            mine = {frozenset(p) for p in chk.self_pairs if set(p) & set(cam[s])
                    and chk.required[p] != ik.SELF_CLEARANCE}
            check(mine == wrist and all(chk.required[p] == ik.CAMERA_WRIST_CLEARANCE for p in chk.self_pairs
                                        if frozenset(p) in wrist)
                  and 0 < ik.CAMERA_WRIST_CLEARANCE < ik.SELF_CLEARANCE,
                  f"{s}: the {len(wrist)} camera x own link 6 / 7 pairs, and no other pair of this camera, are "
                  f"required CAMERA_WRIST_CLEARANCE ({ik.CAMERA_WRIST_CLEARANCE * 1e3:.0f} mm)")
            # a wrist posture with the bracket between the two clearances: allowed, reported as it is
            arm = ik.ARM_R if s == "r" else ik.ARM_L
            q0 = {n: 0.0 for n in arm}
            qw = {**q0, arm[5]: float(np.deg2rad(-53.5)), arm[6]: float(np.deg2rad(43.1))}
            chk.set_q(qw)
            wl = [p for p in chk.self_pairs if frozenset(p) in wrist]
            fromto = np.zeros(6)
            true = min(mujoco.mj_geomDistance(m, d, a, b, 1.0, fromto) for a, b in wl)
            c = chk.clearance(wl, 1.0)
            check(ik.CAMERA_WRIST_CLEARANCE <= true < ik.SELF_CLEARANCE and abs(c.distance - true) < 1e-12
                  and abs(chk.min_distance(wl, 1.0)[0] - true) < 1e-12
                  and c.required == ik.CAMERA_WRIST_CLEARANCE and c.ok(),
                  f"{s}: wrist at j6 -53.5, j7 43.1 deg: bracket {true * 1e3:.1f} mm from its own wrist links is "
                  f"allowed and reported as {c.distance * 1e3:.1f} mm against {c.required * 1e3:.0f} mm (no offset)")
            # the wrist's whole range: how close the bracket gets to links 6 and 7
            lo6, hi6 = m.jnt_range[m.joint(arm[5]).id]
            lo7, hi7 = m.jnt_range[m.joint(arm[6]).id]
            low = (1.0, 0.0, 0.0)
            for a6 in np.linspace(lo6, hi6, 25):
                for a7 in np.linspace(lo7, hi7, 25):
                    chk.set_q({**q0, arm[5]: float(a6), arm[6]: float(a7)})
                    low = min(low, (chk.min_distance(wl, 1.0)[0], a6, a7))
            print(f"  {s}: bracket to its own wrist links over the whole j6 x j7 range (25 x 25): at least "
                  f"{low[0] * 1e3:.1f} mm (j6 {np.rad2deg(low[1]):.0f}, j7 {np.rad2deg(low[2]):.0f} deg): "
                  + ("this pair alone never refuses a posture" if low[0] >= ik.CAMERA_WRIST_CLEARANCE else
                     "under the 10 mm limit there"))
            if low[0] < ik.CAMERA_WRIST_CLEARANCE:
                chk.set_q({**q0, arm[5]: float(low[1]), arm[6]: float(low[2])})
                c = chk.clearance(wl, 1.0)
                check(not c.ok() and c.required == ik.CAMERA_WRIST_CLEARANCE,
                      f"{s}: bracket {c.distance * 1e3:.1f} mm from its own wrist links is refused")
            chk.set_q(q0)
            check(not any(frozenset((a, b)) in pairs for a in cam[s] for b in link[5] + cam[s]),
                  f"{s}: camera pieces are not paired with link 5 or each other: rigidly fixed to link 5")
        check({(a, b) for a in cam["r"] + cam["l"] for b in wc} <= set(chk.env_pairs()),
              "every camera piece is paired with every workcell geom at ENV_CLEARANCE")
    else:
        check(not cam["r"] and not cam["l"], "no forearm camera geoms without G2_CAMERA=forearm")

    # the right way round: mirror symmetry and the bowl in a level carry posture
    q, src = carry_posture(chk, ik, g2_model)
    chk.set_q(q)
    print(f"  posture: {src}, chassis at the origin, left arm = mirror of the right")
    base = m.body("base_link").id
    Rb, pb = d.xmat[base].reshape(3, 3), d.xpos[base]
    to_base = lambda P: (P - pb) @ Rb                      # noqa: E731
    # the left tool against its own file, carried by the right arm's flange and mirrored (for the same
    # scoop on both arms that is: the left scoop is the mirror image of the right one)
    end_r = m.body("arm_r_end_link").id
    via_right = lambda P: to_base(P @ d.xmat[end_r].reshape(3, 3).T + d.xpos[end_r]) @ MIRROR   # noqa: E731
    worst = max(float(np.abs(np.sort(via_right(hull_corners(np.array(p["vertices_m"]))), axis=0)
                             - np.sort(to_base(world_vertices(m, d, g)), axis=0)).max())
                for p, g in zip(docs["l"]["pieces"], tool["l"]))
    same = g2_model.tool_proxy_path("r") == g2_model.tool_proxy_path("l")
    check(worst < 1e-3, "left scoop pieces are the mirror image, across the robot's mid-plane, of "
                        + ("the right ones" if same else "the left file's scoop on the right flange")
                        + f" (worst {worst * 1e3:.3f} mm)")
    if mount["r"]:
        # half a turn with the flange, not a mirror: the mirror image of the right mount, carried by the right
        # flange, differs from the left one exactly in the pieces that are not symmetric (the plug)
        end_l = m.body("arm_l_end_link").id
        in_end = lambda g, e: (world_vertices(m, d, g) - d.xpos[e]) @ d.xmat[e].reshape(3, 3)   # noqa: E731
        turned = max(float(np.abs(np.sort(in_end(a, end_r) @ HALF_TURN, axis=0) - np.sort(in_end(b, end_l), axis=0)).max())
                     for a, b in zip(mount["r"], mount["l"]))
        mirrored = {gname(a).split("_")[2]: float(np.abs(np.sort(in_end(a, end_r) @ np.diag([1.0, -1.0, 1.0]), axis=0)
                                                         - np.sort(in_end(b, end_l), axis=0)).max())
                    for a, b in zip(mount["r"], mount["l"]) if gname(a).split("_")[2] != "plate"}
        check(turned < 1e-6 and mirrored["plug"] > 0.02,
              f"left camera mount = the right one turned half a turn about the tool axis (worst {turned * 1e3:.4f} mm); "
              f"it is not the scoop file's mirror (x, -y, z), which would put the plug {mirrored['plug'] * 1e3:.0f} mm off")
    if cam["r"]:
        worst = max(float(np.abs(np.sort(to_base(world_vertices(m, d, a)) @ MIRROR, axis=0)
                                 - np.sort(to_base(world_vertices(m, d, b)), axis=0)).max())
                    for a, b in zip(cam["r"], cam["l"]))
        check(worst < 1e-3, f"left camera pieces are the mirror image of the right ones across the robot's "
                            f"mid-plane (worst {worst * 1e3:.3f} mm)")
    tr, tl = to_base(d.site_xpos[m.site("tcp_r").id]), to_base(d.site_xpos[m.site("tcp_l").id])
    tl_want = via_right(np.array(docs["l"]["tcp"]["lip_centre"]["xyz_m"])[None])[0]
    check(np.linalg.norm(tl_want - tl) < 1e-3 and (not same or np.linalg.norm(tr @ MIRROR - tl) < 1e-3),
          f"tcp_l is the mirror of {'tcp_r' if same else 'the left file lip centre on the right flange'}: "
          f"R {np.round(tr, 4).tolist()}, L {np.round(tl, 4).tolist()} m in the base frame")
    for s in "rl":
        site = m.site(f"tcp_{s}").id
        Rw = Rb.T @ d.site_xmat[site].reshape(3, 3)
        up, fwd = Rw[2, 2], Rw[0, 0]
        z = {gname(g): to_base(world_vertices(m, d, g))[:, 2] for g in tool[s]}
        # a floor with a ramp (Rev F): only its flat part lies under the walls, the ramp rises to the lip
        floors = [v for k, v in z.items() if k.endswith("floor_flat")] or [v for k, v in z.items() if "floor" in k]
        walls = [v for k, v in z.items() if "wall" in k or "back" in k]
        if not floors or not walls:
            check(False, f"{s}: carry: the proxy has no piece named *floor* or *wall*/*back* ({sorted(z)})")
            continue
        floor, walls = np.concatenate(floors), np.concatenate(walls)
        end = m.body(f"arm_{s}_end_link").id
        lip_ahead = float((to_base(d.site_xpos[site]) - to_base(d.xpos[end]))[0])
        check(up > 0.9 and fwd > 0.9 and floor.mean() < walls.mean() and walls.max() > floor.max() + 0.03
              and lip_ahead > 0.2,
              f"{s}: carry: bowl opens upward (floor normal z {up:+.3f}), lip forward (x {fwd:+.3f}, "
              f"{lip_ahead * 1e3:.0f} mm ahead of the flange), floor z {floor.min():.3f}..{floor.max():.3f} m "
              f"under the wall tops at {walls.max():.3f} m")
    rep = ik.evaluate_multi(chk, q)
    print(f"  clearances in this posture: scoop to scoop {rep.hand_clear * 1e3:.1f} mm, other self pairs "
          f"{rep.self_clear * 1e3:.1f} mm (no workcell nearby: chassis at the origin)")
    check(abs(rep.hand_clear - chk.min_distance(chk.hand_pairs, 1.0)[0]) < 1e-12
          and rep.limits() == dict(env=ik.ENV_CLEARANCE, self=chk.clearance("self").required, hand=ik.SCOOP_CLEARANCE)
          and set(rep.as_dict()["clearance"]) == {"env", "self", "hand"}
          and list(rep.__dataclass_fields__) == ["pos_err", "approach_err_deg", "coupled", "tilt_deg", "shift",
                                                 "env_clear", "self_clear", "hand_clear"],
          f"report: true distances with their limits (self {rep.self_clear * 1e3:.1f} of {rep.limits()['self'] * 1e3:.0f} mm, "
          f"{rep.closest['self']}; scoops {rep.hand_clear * 1e3:.1f} of {rep.limits()['hand'] * 1e3:.0f} mm); "
          "the dataclass fields are unchanged")
    for s in "rl":
        b = chk.bowl(s)
        if b["floor_rear"] is None:
            continue
        run = b["floor_front"] - b["floor_rear"]
        direct = float(np.rad2deg(np.arcsin(run[2] / np.linalg.norm(run))))
        check(abs(b["pitch_deg"] - direct) < 0.02 and abs(b["roll_deg"]) < 1.0,
              f"{s}: carry: Checker.bowl pitch of the flat floor {b['pitch_deg']:+.2f} deg (lip up positive) equals "
              f"the slope of the line rear -> front of the flat floor ({direct:+.2f} deg); roll {b['roll_deg']:+.2f} deg")
    for s in "rl":
        cl = {k: chk.clearance(v, 1.0) for k, v in own_arm_groups(chk, ik, s).items()}
        worst = min(cl, key=lambda k: cl[k].margin)
        check(cl[worst].ok(),
              f"{s}: carry: scoop and camera keep their clearance to their own arm (least margin: {worst}, "
              f"{cl[worst].distance * 1e3:.1f} mm against {cl[worst].required * 1e3:.0f} mm)")

    # the two scoops closer than SCOOP_CLEARANCE, nothing else wrong: refused, and by that pair only
    qs, n_step = dict(q), 0
    while chk.clearance("hand", 1.0).distance >= ik.SCOOP_CLEARANCE - 0.002 and n_step < 80:
        n_step += 1
        qs[ik.ARM_R[2]] = q[ik.ARM_R[2]] + n_step * SCOOP_CLOSE_STEP
        qs[ik.ARM_L[2]] = q[ik.ARM_L[2]] + MIRROR_SIGNS[2] * n_step * SCOOP_CLOSE_STEP
        chk.set_q(qs)
    rep_s = ik.evaluate_multi(chk, qs)
    check(ik.HAND_CLEARANCE <= rep_s.hand_clear < ik.SCOOP_CLEARANCE and rep_s.limits()["hand"] == ik.SCOOP_CLEARANCE
          and rep_s.self_clear >= rep_s.limits()["self"] and rep_s.env_clear >= rep_s.limits()["env"]
          and rep_s.coupled == 0.0 and not rep_s.ok(),
          f"scoops {rep_s.hand_clear * 1e3:.1f} mm apart ({rep_s.closest['hand']}; both arms' joint 3 turned "
          f"{n_step * SCOOP_CLOSE_STEP:.2f} rad from carry): refused at {ik.SCOOP_CLEARANCE * 1e3:.0f} mm, though it "
          f"is over the Omnipicker's {ik.HAND_CLEARANCE * 1e3:.0f} mm and every other pair is clear (self "
          f"{rep_s.self_clear * 1e3:.1f} of {rep_s.limits()['self'] * 1e3:.0f} mm)")
    chk.set_q(q)

    # the scoop folded into its own upper arm must be refused: where it overlaps the arm (and the torso
    # too), and where its own arm is the only thing it is too close to
    for s in "rl":
        arm = ik.ARM_R if s == "r" else ik.ARM_L
        sign = (1,) * 7 if s == "r" else MIRROR_SIGNS
        lo, hi = (np.array([m.jnt_range[m.joint(n).id][i] for n in arm]) for i in (0, 1))
        groups = own_arm_groups(chk, ik, s)
        upper = [p for k in range(1, 5) for p in groups.get(f"scoop x link{k}", [])]
        own = [p for pairs_ in groups.values() for p in pairs_]
        rest = sorted(set(chk.self_pairs) - set(own))
        for label, deg in (("overlap", SELF_FOLD_R_DEG), ("own arm only", SELF_ONLY_R_DEG)):
            x = np.deg2rad(deg) * sign
            qf = {**q, **dict(zip(arm, x.tolist()))}
            rep = ik.evaluate_multi(chk, qf)
            inside = bool(np.all(x >= lo) and np.all(x <= hi) and rep.coupled == 0.0)
            d_upper, (ga, gb) = chk.min_distance(upper, 1.0)
            c_own, c_rest = chk.clearance(own, 1.0), chk.clearance(rest, 1.0)
            d_own, d_rest = c_own.distance, c_rest.distance
            names = sorted((gname(ga), gname(gb)), key=lambda n: not n.startswith(ik.TOOL_GEOM))
            at = ", ".join(f"{v:.0f}" for v in np.rad2deg(x))
            if label == "overlap":
                check(inside and d_upper < 0.0 and rep.self_clear <= d_upper + 1e-9 and not rep.ok(),
                      f"{s}: scoop folded into its own links 1 to 4 (arm at {at} deg, inside the joint and coupled "
                      f"limits): {names[0]} x {names[1]} {d_upper * 1e3:.1f} mm, reported as a collision (self "
                      f"clearance {rep.self_clear * 1e3:.1f} mm; the scoop is in the torso too)")
            else:
                check(inside and d_upper < ik.SELF_CLEARANCE and c_rest.ok() and not c_own.ok()
                      and abs(rep.self_clear - d_own) < 1e-9 and rep.limits()["self"] == c_own.required
                      and rep.hand_clear >= rep.limits()["hand"] and not rep.ok(),
                      f"{s}: only the same-arm pairs refuse this one (arm at {at} deg, inside the limits): "
                      f"{names[0]} x {names[1]} {d_upper * 1e3:.1f} mm, same-arm pair with the least margin "
                      f"{d_own * 1e3:.1f} mm against {c_own.required * 1e3:.0f} mm = the reported self clearance; "
                      f"the pairs not within this arm are clear ({d_rest * 1e3:.1f} mm against "
                      f"{c_rest.required * 1e3:.0f} mm), scoop to scoop {rep.hand_clear * 1e3:.1f} mm")
    chk.set_q(q)
    mujoco.mj_forward(m, d)
    for s in "rl":      # static check of the mass and its lever: what the wrist joints hold in this posture
        j6, j7 = (m.joint(n).dofadr[0] for n in ((ik.ARM_R if s == "r" else ik.ARM_L)[5:]))
        end = m.body(f"arm_{s}_end_link").id
        tb = m.body(f"tool_{s}").id
        lever = d.xipos[tb] - d.xanchor[m.joint((ik.ARM_R if s == "r" else ik.ARM_L)[6]).id]
        axis = d.xaxis[m.joint((ik.ARM_R if s == "r" else ik.ARM_L)[6]).id]
        tool_only = float(np.cross(lever, [0, 0, -9.81 * m.body_mass[tb]]) @ axis)
        print(f"  {s}: gravity torque held at j6 {d.qfrc_bias[j6]:+.2f} N m, j7 {d.qfrc_bias[j7]:+.2f} N m "
              f"(the tool alone about j7: {abs(tool_only):.2f} N m)")
    lookat = (d.site_xpos[m.site("tcp_r").id] + d.site_xpos[m.site("tcp_l").id]) / 2 - Rb[:, 0] * 0.35
    for p in render(m, d, tag, lookat):
        print(f"  render: {p}")
    if g2_model.TOOL in g2_model.REVF2_TOOLS:
        check_dig_exemption(g2_model, ik, tag)
    return not FAILED


def scoop_tools() -> list[str]:
    import g2_model

    out = []
    for proxy in sorted((g2_model.cad_dir() / "broccoli_scoop").glob("rev*/out/s*/collision_proxy.json")):
        if proxy.parents[2].name == "reve":      # the flange-mounted revision; earlier ones were held by the gripper
            out.append(f"{proxy.parents[2].name}_{proxy.parent.name}")
    proxy = g2_model.cad_dir() / "broccoli_scoop" / "revf2" / "out" / "proxy"
    if all((proxy / f"{o}_{g2_model.REVF2_MOUNT_TAG}" / "collision_proxy.json").exists() for o in "AB"):
        out += list(g2_model.REVF2_TOOLS)
    return out


def main() -> int:
    if "--all" not in sys.argv:
        ok = run_one()
        print("TOOL_MODEL_OK", ok)
        return 0 if ok else 1
    configs = [("omnipicker", "")] + [(t, c) for t in scoop_tools() for c in ("", "forearm")]
    results = []
    for tool, cam in configs:                    # one process at a time: the tool is fixed when g2_model is imported
        env = {**os.environ, "G2_TOOL": tool, "G2_CAMERA": cam}
        rc = subprocess.run([sys.executable, str(Path(__file__).resolve())], env=env, cwd=ROOT).returncode
        results.append((tool, cam, rc == 0))
    for tool, cam, ok in results:
        print(f"{tool:12s} camera={cam or '-':8s} {'ok' if ok else 'FAILED'}")
    ok = all(r[2] for r in results)
    print("ALL_TOOL_MODELS_OK", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
