"""Check the end-effector option of g2_model.py (G2_TOOL, G2_CAMERA) and how ik.py sees it.

    .venv/bin/python check_tool_model.py --all                      # Omnipicker, then every scoop size, with and without the camera
    G2_TOOL=reve_s125 G2_CAMERA=forearm .venv/bin/python check_tool_model.py   # one configuration

For a scoop it checks, against the CAD outputs the model was built from: the pieces are on both
flanges and in the checker's robot geoms and hand pairs, each scoop (and camera) is paired with the
other parts of its own arm and a posture that folds the scoop into its own upper arm is reported as
a collision, the TCP sites sit where the proxy file
says, the tool mass and centre of mass are the file's, the left side is the mirror image of the
right, and in a level carry posture the bowl floor is on the low side with the lip forward on
both arms. Renders go to out/tool_check/. Prints "TOOL_MODEL_OK True" when everything holds.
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
        return "camera" if kind == "camera" else bname(g).removeprefix(f"arm_{s}_")

    groups: dict[str, list[tuple[int, int]]] = {}
    for a, b in chk.self_pairs:
        pa, pb = part(a), part(b)
        if pa and pb:
            if pb in ("scoop", "camera") and pa != "scoop":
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

    tag = g2_model.TOOL + ("_forearm_camera" if g2_model.CAMERA else "")
    print(f"== G2_TOOL={g2_model.TOOL} G2_CAMERA={g2_model.CAMERA or '(none)'} G2_ARM={g2_model.ARM}")
    model = g2_model.build_model()
    chk = ik.Checker(model)
    m, d = model, chk.data
    gname = lambda g: m.geom(g).name                      # noqa: E731
    bname = lambda g: m.body(m.geom_bodyid[g]).name       # noqa: E731
    tool = {s: [g for g in range(m.ngeom) if gname(g).startswith(f"{ik.TOOL_GEOM}{s}_")] for s in "rl"}
    cam = {s: [g for g in range(m.ngeom) if gname(g).startswith(f"{ik.CAMERA_GEOM}{s}_")] for s in "rl"}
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
        check(not tool["r"] and not tool["l"] and not cam["r"] and not cam["l"], "no scoop or forearm camera geoms")
        check(all(chk.hand_side(g) == s.upper() for s in "rl" for g in grip[s]) and
              len(hand) == len(grip["r"]) * len(grip["l"]) > 0,
              f"hand pairs are exactly gripper_l x gripper_r ({len(grip['l'])} x {len(grip['r'])})")
        check(all(m.site(f"tcp_{s}").bodyid[0] == m.body(f"gripper_{s}_base_link").id for s in "rl"),
              "tcp_r / tcp_l are on the gripper base links")
        return not FAILED

    doc = g2_model.load_tool_proxy()
    S = {"r": np.eye(3), "l": g2_model.tool_left_map(doc)}
    print(f"  proxy: {g2_model.tool_proxy_path()}")
    print(f"  left arm, from the file: (x, y, z) -> {np.diag(S['l']).astype(int).tolist()} in arm_l_end_link")
    check(not any(m.body(b).name.startswith("gripper") for b in range(m.nbody)) and ik.GRIP_R not in chk.qadr,
          "no gripper bodies or gripper joints in the model")
    wc = [g for g in chk.env_geoms]
    body_geoms = [g for g in chk.robot_geoms if ik._side(bname(g)) == "B"]
    for s in "rl":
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
        check(abs(sum(m.body_mass[b] for b in sub) - m.body_mass[end] - pay["tool_mass_kg"]) < 1e-9,
              f"{s}: everything past the flange weighs the tool mass (end link itself {m.body_mass[end]:.4f} kg)")
    n = len(doc["pieces"])
    check(hand == {frozenset((a, b)) for a in tool["r"] for b in tool["l"]},
          f"hand pairs are exactly scoop x scoop ({n} x {n} = {len(hand)}) at HAND_CLEARANCE")
    check({(a, b) for a in tool["r"] + tool["l"] for b in wc} <= set(chk.env_pairs()),
          f"every scoop piece is paired with every workcell geom ({len(wc)}) at ENV_CLEARANCE")
    check(all(m.geom_contype[g] == 1 and m.geom_conaffinity[g] == 2 for s in "rl" for g in tool[s] + cam[s]),
          "scoop and camera pieces collide with the workcell in the physics replay (contype 1, conaffinity 2)")

    if g2_model.CAMERA:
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
            mine = {frozenset(p): v for p, v in chk.pair_credit.items() if set(p) & set(cam[s]) and
                    bname(next(g for g in p if g not in cam[s])).startswith(f"arm_{s}_")}
            credit = ik.SELF_CLEARANCE - ik.CAMERA_WRIST_CLEARANCE
            check(set(mine) == wrist and all(abs(v - credit) < 1e-12 for v in mine.values())
                  and 0 < ik.CAMERA_WRIST_CLEARANCE < ik.SELF_CLEARANCE,
                  f"{s}: the {len(wrist)} camera x own link 6 / 7 pairs, and no other pair of this camera, are "
                  f"held at CAMERA_WRIST_CLEARANCE ({ik.CAMERA_WRIST_CLEARANCE * 1e3:.0f} mm)")
            # a wrist posture with the bracket between the two clearances: allowed, and counted as said
            arm = ik.ARM_R if s == "r" else ik.ARM_L
            q0 = {n: 0.0 for n in arm}
            qw = {**q0, arm[5]: float(np.deg2rad(-53.5)), arm[6]: float(np.deg2rad(43.1))}
            chk.set_q(qw)
            wl = [p for p in chk.self_pairs if frozenset(p) in wrist]
            fromto = np.zeros(6)
            true = min(mujoco.mj_geomDistance(m, d, a, b, 1.0, fromto) for a, b in wl)
            counted = chk.min_distance(wl, 1.0)[0]
            check(ik.CAMERA_WRIST_CLEARANCE <= true < ik.SELF_CLEARANCE and abs(counted - true - credit) < 1e-12
                  and counted >= ik.SELF_CLEARANCE,
                  f"{s}: wrist at j6 -53.5, j7 43.1 deg: bracket {true * 1e3:.1f} mm from its own wrist links is "
                  f"allowed (counted as {counted * 1e3:.1f} mm against SELF_CLEARANCE)")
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
    for label, gr, gl in [("scoop", tool["r"], tool["l"])] + ([("camera", cam["r"], cam["l"])] if cam["r"] else []):
        worst = max(float(np.abs(np.sort(to_base(world_vertices(m, d, a)) @ MIRROR, axis=0)
                                 - np.sort(to_base(world_vertices(m, d, b)), axis=0)).max()) for a, b in zip(gr, gl))
        check(worst < 1e-3, f"left {label} pieces are the mirror image of the right ones across the robot's "
                            f"mid-plane (worst {worst * 1e3:.3f} mm)")
    tr, tl = to_base(d.site_xpos[m.site("tcp_r").id]), to_base(d.site_xpos[m.site("tcp_l").id])
    check(np.linalg.norm(tr @ MIRROR - tl) < 1e-3, f"tcp_l is the mirror of tcp_r: R {np.round(tr, 4).tolist()}, "
                                                   f"L {np.round(tl, 4).tolist()} m in the base frame")
    for s in "rl":
        site = m.site(f"tcp_{s}").id
        Rw = Rb.T @ d.site_xmat[site].reshape(3, 3)
        up, fwd = Rw[2, 2], Rw[0, 0]
        z = {gname(g): to_base(world_vertices(m, d, g))[:, 2] for g in tool[s]}
        floors = [v for k, v in z.items() if "floor" in k]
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
    for s in "rl":
        dist = {k: chk.min_distance(v, 1.0)[0] for k, v in own_arm_groups(chk, ik, s).items()}
        worst = min(dist, key=dist.get)
        check(dist[worst] >= ik.SELF_CLEARANCE,
              f"{s}: carry: scoop and camera keep their clearance to their own arm (closest: {worst}, "
              f"{dist[worst] * 1e3:.1f} mm counted against SELF_CLEARANCE)")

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
            d_own, d_rest = chk.min_distance(own, 1.0)[0], chk.min_distance(rest, 1.0)[0]
            names = sorted((gname(ga), gname(gb)), key=lambda n: not n.startswith(ik.TOOL_GEOM))
            at = ", ".join(f"{v:.0f}" for v in np.rad2deg(x))
            if label == "overlap":
                check(inside and d_upper < 0.0 and rep.self_clear <= d_upper + 1e-9 and not rep.ok(),
                      f"{s}: scoop folded into its own links 1 to 4 (arm at {at} deg, inside the joint and coupled "
                      f"limits): {names[0]} x {names[1]} {d_upper * 1e3:.1f} mm, reported as a collision (self "
                      f"clearance {rep.self_clear * 1e3:.1f} mm; the scoop is in the torso too)")
            else:
                check(inside and d_upper < ik.SELF_CLEARANCE <= d_rest and abs(rep.self_clear - d_own) < 1e-9
                      and d_own <= d_upper and rep.hand_clear >= ik.HAND_CLEARANCE and not rep.ok(),
                      f"{s}: only the same-arm pairs refuse this one (arm at {at} deg, inside the limits): "
                      f"{names[0]} x {names[1]} {d_upper * 1e3:.1f} mm, closest same-arm pair {d_own * 1e3:.1f} mm "
                      f"= the reported self clearance; every pair not within this arm {d_rest * 1e3:.1f} mm or "
                      f"more, scoop to scoop {rep.hand_clear * 1e3:.1f} mm")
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
    return not FAILED


def scoop_tools() -> list[str]:
    import g2_model

    out = []
    for proxy in sorted((g2_model.cad_dir() / "broccoli_scoop").glob("rev*/out/s*/collision_proxy.json")):
        if proxy.parents[2].name == "reve":      # the flange-mounted revision; earlier ones were held by the gripper
            out.append(f"{proxy.parents[2].name}_{proxy.parent.name}")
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
