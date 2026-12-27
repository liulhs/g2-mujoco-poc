"""Balance and arm joint torque of a scoop plan: where the whole-body centre of mass is, and what the arm joints
carry, at every waypoint and along the path the plan drives.

    G2_TOOL=revf2_a G2_CAMERA=flange .venv/bin/python body_load.py <plan.json> [--payload-kg KG] [--mass-model FILE]
                                     [--com-limit X Y] [--torque-share S] [--rated-nm ...] [--out report.json]

Balance. The robot's controller refuses a posture whose whole-body centre of mass is outside a rectangle (its
configuration gives the rectangle and a safety margin; the numbers are parameters here, not constants). Here the
centre of mass is that of everything the chassis carries (chassis, wheels, torso, head, arms, camera mounts,
adapters, scoops, and the product when asked for), in the CHASSIS frame: origin at the chassis centre (base_link,
the point a plan's base_x / base_y name), x forward, y to the robot's left. The configuration does not say which
frame the controller uses; this one is the reading that fits it (limits symmetric about zero in x and y, wider
along x) and what the colleagues saw on the robot (README of the plans). `wheel_centre_offset_m` in the report says
how far the middle of the four wheels is from that origin, so the other plausible origin can be read off.

Torque. Inverse dynamics of the model (gravity, inertia, Coriolis; the chassis motion included) along the driven
path, with no friction, no rotor inertia and no contact: what the links and the load ask of each arm joint. Given
as a share of the rated torque of each joint (RATED_NM, or --rated-nm). What is left under --stop-share of rated
for a force at the lip while the scoops are in the bin is reported per direction.

Payload. A plan declares how much product each scoop carries (plan_scoop.py --payload-kg, payload_kg_per_scoop in
the plan). The gates decide at that payload: scoops empty over the whole path, and the declared product in each
scoop where the plan has product in a scoop (from the plunge to the last dump; both scoops count as full until
then). REFERENCE_KG per scoop is always computed as well and given as a result of its own, pass or fail per gate
with the joint and the place, together with the most product per scoop each gate passes with: a plan that fails
it says "NOT for 1 kg per scoop". With --mass-model (an MJCF or URDF of the same robot with other link masses,
e.g. the one copied from the robot) every link of the same name takes that file's mass, centre of mass and
inertia and everything is run again; one more case, never judged, has those masses and nothing on the flanges
(what a controller computes that was not told of the scoops).

plan_scoop.py --com-limit / --torque-share run the same check on the plan they make and fail it when it does not
pass (body_load in the plan file).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

import flow
import g2_model
import ik

RATED_NM = (108.0, 108.0, 35.0, 35.0, 18.0, 18.0, 18.0)     # arm joints 1 to 7: the effort limits of the official URDF
REFERENCE_KG = 1.0             # product per scoop that is always computed next to the declared one
DT = 0.004                     # s between the postures of the driven path that are evaluated
ARMS = dict(l=ik.ARM_L, r=ik.ARM_R)
G = 9.81


def build(load_kg: float = 0.0, mass_model: Path | None = None, bare: bool = False) -> mujoco.MjModel:
    """The model the module's workcell settings give, with `load_kg` of product in each scoop (a lump at the
    centroid of a struck-full bowl, as replay.py's PAYLOAD_KG) and, with `mass_model`, the link masses of that
    file (bare: and nothing on the flanges, see take_masses). No contact and no constraint: inverse dynamics of the
    open chain."""
    g2_model.build_model()
    spec = mujoco.MjSpec.from_string(Path(g2_model.BUILD / "g2_workcell.xml").read_text())
    if load_kg > 0:
        for side in "rl":
            doc = g2_model.load_tool_proxy(side)
            b = spec.body(f"arm_{side}_end_link").add_body()
            b.name = f"payload_{side}"
            b.mass = load_kg
            b.ipos = g2_model.tool_side_map(doc, side) @ np.array(doc["payload_for_the_sim"]["struck_centroid_m"], float)
            b.inertia = [load_kg * 0.05 ** 2] * 3
            b.explicitinertial = True
    m = spec.compile()
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT) | int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    m.dof_damping[:] = 0.0
    m.dof_frictionloss[:] = 0.0
    m.dof_armature[:] = 0.0
    if mass_model is not None:
        take_masses(m, Path(mass_model), bare)
    return m


def take_masses(m: mujoco.MjModel, file: Path, bare: bool = False) -> list[str]:
    """Give every body of m the mass, centre of mass and inertia the body of the same name has in `file` (MJCF or
    URDF). Returns the names taken. Bodies the file does not have (scoops, mounts, payload) keep theirs, or with
    `bare` weigh nothing: the robot as a controller counts it that was not told what is bolted to its flanges."""
    other = mujoco.MjModel.from_xml_path(str(file))
    taken = []
    for b in range(1, m.nbody):
        name = m.body(b).name
        o = mujoco.mj_name2id(other, mujoco.mjtObj.mjOBJ_BODY, name)
        if o < 0:
            if bare:
                m.body_mass[b], m.body_inertia[b] = 1e-9, 1e-12      # next to nothing: a moving body needs some
            continue
        m.body_mass[b], m.body_ipos[b] = other.body_mass[o], other.body_ipos[o]
        m.body_inertia[b], m.body_iquat[b] = other.body_inertia[o], other.body_iquat[o]
        taken.append(name)
    if not taken:
        raise ValueError(f"{file} has no body of this model's names")
    mujoco.mj_setConst(m, mujoco.MjData(m))
    return taken


class Body:
    """One model with the lookups the checks need."""

    def __init__(self, m: mujoco.MjModel):
        self.m, self.d = m, mujoco.MjData(m)
        self.adr = {n: int(m.jnt_qposadr[m.joint(n).id]) for n in flow.DOFS}
        self.dof = {n: int(m.jnt_dofadr[m.joint(n).id]) for n in flow.DOFS}
        self.qcols = np.array([self.adr[n] for n in flow.DOFS])
        self.vcols = np.array([self.dof[n] for n in flow.DOFS])
        self.base = m.body("base_link").id
        self.wheels = [b for b in range(m.nbody) if "wheel" in m.body(b).name and m.body(b).name.endswith("link2")]
        self.lip = {s: m.site(f"tcp_{s}").id for s in "rl"}
        self.mass = float(m.body_subtreemass[self.base])

    def com(self, q: np.ndarray) -> np.ndarray:
        """Whole-body centre of mass (x forward, y left, z up from the floor) in the chassis frame, posture q in
        the order of flow.DOFS."""
        d = self.d
        d.qpos[:] = 0.0
        d.qpos[self.qcols] = q
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        yaw = q[2]
        rel = d.subtree_com[self.base] - np.array([q[0], q[1], 0.0])
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([c * rel[0] + s * rel[1], -s * rel[0] + c * rel[1], rel[2]])

    def wheel_centre(self) -> np.ndarray:
        """Middle of the four wheels in the chassis frame (x, y)."""
        q = np.zeros(len(flow.DOFS))
        self.com(q)
        return np.mean([self.d.xpos[b][:2] for b in self.wheels], axis=0) if self.wheels else np.zeros(2)

    def torque(self, q: np.ndarray, v: np.ndarray, a: np.ndarray) -> np.ndarray:
        """Joint forces (order of flow.DOFS) that drive posture q with velocity v and acceleration a."""
        d = self.d
        d.qpos[:], d.qvel[:], d.qacc[:] = 0.0, 0.0, 0.0
        d.qpos[self.qcols], d.qvel[self.vcols], d.qacc[self.vcols] = q, v, a
        mujoco.mj_inverse(self.m, d)
        return d.qfrc_inverse[self.vcols].copy()

    def lip_jacobian(self, side: str) -> np.ndarray:
        """d lip position / d arm joints of that side, [3, 7], at the posture last set by torque() or com()."""
        J = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, J, None, self.lip[side])
        return J[:, [self.dof[n] for n in ARMS[side]]]


def driven(doc: dict, dt: float = DT) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """The path a plan drives: times, postures [n, D] (flow.DOFS order) and the waypoint each is on its way to.
    A flowing plan: its own path and time law (flow.Flow). Any other scoop plan: the schedule replay.py drives
    it with (rest at every waypoint, or its smooth runs)."""
    if doc.get("timing", {}).get("flow"):
        F = flow.Flow.from_doc(doc)
        t = np.arange(0.0, F.duration + dt, dt)
        names = [n for n, _, _ in F.phases()]
        ends = np.array([t1 for _, _, t1 in F.phases()])
        return t, F.at(t), [names[min(int(np.searchsorted(ends, x - 1e-9)), len(names) - 1)] for x in t]
    import replay                                # heavier imports; only for a plan without a flow

    joints = list(flow.DOFS)
    keys = replay.schedule(doc["waypoints"], joints, bool(doc.get("timing", {}).get("smooth")))
    t = np.arange(0.0, keys[-1][0] + dt, dt)
    q = np.array([replay.target_at(keys, float(x))[0] for x in t])
    ends = np.array([k[0] for k in keys[1:]])
    return t, q, [keys[1:][min(int(np.searchsorted(ends, x - 1e-9)), len(keys) - 2)][2] for x in t]


def _rates(t: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.gradient(q, t, axis=0)
    a = np.zeros_like(q)
    a[1:-1] = (q[2:] - 2 * q[1:-1] + q[:-2]) / (t[1] - t[0]) ** 2
    return v, a


def _lip_force(B: Body, tau: dict, v_lip: dict, rated: np.ndarray, share: float = 1.0) -> dict:
    """What force at the lip the arm joints still have room for under share * rated, at the posture last set:
    against the lip's own motion (the product resisting it), straight down (weight on the lip), and in the
    direction that asks most of the joints (any). Each for all seven joints and for the wrist joints 6 and 7
    alone, as (N, the joint that limits it)."""
    out = {}
    for s in "rl":
        J, t = B.lip_jacobian(s), tau[s]
        room = share * rated
        dirs = {"down": np.array([0.0, 0.0, -1.0])}
        speed = float(np.linalg.norm(v_lip[s]))
        if speed > 1e-3:
            dirs["against_motion"] = -v_lip[s] / speed
        res = {}
        for name, u in dirs.items():
            c = J.T @ u                                   # Nm per N on each joint
            with np.errstate(divide="ignore", invalid="ignore"):
                cap = np.where(np.abs(c) > 1e-9, (room - np.sign(c) * t) / np.abs(c), np.inf)
            res[name] = cap
        with np.errstate(divide="ignore"):
            res["any"] = (room - np.abs(t)) / np.maximum(np.linalg.norm(J, axis=0), 1e-9)
        out[s] = {k: dict(all=(float(np.min(c)), int(np.argmin(c)) + 1),
                          wrist=(float(np.min(c[5:])), int(np.argmin(c[5:])) + 6)) for k, c in res.items()}
    return out


def carries(wps: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Where a plan has product in a scoop: per waypoint, and per move (waypoint k -> k + 1). A waypoint counts
    when the plan marks it loaded or digging; a move when either of its ends does."""
    w = np.array([bool(x.get("loaded") or x.get("dig")) for x in wps])
    return w, w[:-1] | w[1:]


def case(doc: dict, m: mujoco.MjModel, dt: float = DT, rated=RATED_NM, stop_share: float = 1.0,
         where_loaded: bool = False) -> dict:
    """Balance and torque of one plan in one model. where_loaded: only the waypoints and the stretches of the
    path where the plan has product in a scoop are summed up (for a model that has product in its scoops; the
    whole path is still given as `whole_path`)."""
    B = Body(m)
    wps = doc["waypoints"]
    names = [w["name"] for w in wps]
    rated = np.asarray(rated, float)
    W = np.array([[w["joints"][n] for n in flow.DOFS] for w in wps])
    com_w = np.array([B.com(q) for q in W])
    t, q, heading = driven(doc, dt)
    com_p = np.array([B.com(x) for x in q])
    w_on, move_on = carries(wps)
    to = np.array([max(names.index(h), 1) - 1 for h in heading])          # the move each sample is on
    p_on = move_on[to]
    if not where_loaded:
        w_on, p_on = np.ones(len(wps), bool), np.ones(len(t), bool)
    v, a = _rates(t, q)
    cols = {s: [flow.DOFS.index(n) for n in ARMS[s]] for s in "rl"}
    dig = {w["name"] for w in wps if w.get("dig")}
    tau = np.zeros((len(t), len(flow.DOFS)))
    static = np.zeros_like(tau)
    lips = {s: np.zeros((len(t), 3)) for s in "rl"}
    for i in range(len(t)):
        static[i] = B.torque(q[i], 0 * v[i], 0 * a[i])
        tau[i] = B.torque(q[i], v[i], a[i])
        for s in "rl":
            lips[s][i] = B.d.site_xpos[B.lip[s]]
    v_lip = {s: np.gradient(lips[s], t, axis=0) for s in "rl"}

    def balance(wm: np.ndarray, pm: np.ndarray) -> dict:
        def extremes(c: np.ndarray, idx: np.ndarray, label) -> dict:
            out = {}
            for axis, k in (("x", 0), ("y", 1)):
                for end, i in (("min", idx[int(np.argmin(c[idx, k]))]), ("max", idx[int(np.argmax(c[idx, k]))])):
                    out[f"{axis}_{end}"] = dict(m=round(float(c[i, k]), 4), at=label(int(i)))
            return out

        wi, pi = np.flatnonzero(wm), np.flatnonzero(pm)
        both = np.vstack([com_w[wi], com_p[pi]])
        return dict(waypoints=extremes(com_w, wi, lambda i: names[i]),
                    driven_path=extremes(com_p, pi, lambda i: f"on the way to {heading[i]}, {t[i]:.2f} s"),
                    abs_x_max_m=round(float(np.max(np.abs(both[:, 0]))), 4),
                    abs_y_max_m=round(float(np.max(np.abs(both[:, 1]))), 4))

    def torque(pm: np.ndarray) -> dict:
        pi, joints = np.flatnonzero(pm), {}
        for s in "rl":
            for j, c in enumerate(cols[s]):
                share = np.abs(tau[pi, c]) / rated[j]
                i, i0 = pi[int(np.argmax(share))], pi[int(np.argmax(np.abs(static[pi, c])))]
                joints[f"{s}{j + 1}"] = dict(peak_nm=round(float(abs(tau[i, c])), 2), share=round(float(abs(tau[i, c]) / rated[j]), 3),
                                             rated_nm=float(rated[j]), at=f"on the way to {heading[i]}, {t[i]:.2f} s",
                                             gravity_only_peak_nm=round(float(abs(static[i0, c])), 2),
                                             gravity_only_share=round(float(abs(static[i0, c]) / rated[j]), 3))
        worst = max(joints, key=lambda k: joints[k]["share"])
        return dict(joints=joints, worst_joint=worst, worst_share=joints[worst]["share"])

    none = not (w_on.any() and p_on.any())            # a plan that never carries product (the preparation)
    out = dict(frame="chassis: origin at the chassis centre (base_link), x forward, y left",
               mass_kg=round(B.mass, 2), wheel_centre_offset_m=[round(float(x), 4) for x in B.wheel_centre()],
               judged="nothing: the plan has product in no scoop" if none else
                      "where the plan has product in a scoop" if where_loaded else "the whole path",
               path=dict(samples=len(t), dt_s=dt, duration_s=round(float(t[-1]), 2), samples_judged=int(p_on.sum())))
    if not none:
        out.update(balance=balance(w_on, p_on), torque=torque(p_on))
    if where_loaded:
        everywhere = np.ones(len(t), bool)
        out["whole_path"] = dict(balance=balance(np.ones(len(wps), bool), everywhere), torque=torque(everywhere))
    # ---- what is left for a force at the lip while the scoops are in the bin
    in_bin = [i for i in range(len(t)) if heading[i] in dig]
    reserve: dict = {}
    if in_bin:
        wrist_left = {f"{s}{j}": dict(nm=np.inf, at="") for s in "rl" for j in (6, 7)}
        force: dict = {}
        for i in in_bin:
            B.torque(q[i], v[i], a[i])                    # sets the posture for the Jacobian
            ts = {s: tau[i, cols[s]] for s in "rl"}
            for s in "rl":
                for j in (6, 7):
                    left = stop_share * rated[j - 1] - abs(ts[s][j - 1])
                    if left < wrist_left[f"{s}{j}"]["nm"]:
                        wrist_left[f"{s}{j}"] = dict(nm=round(float(left), 2), at=f"on the way to {heading[i]}, {t[i]:.2f} s")
            f = _lip_force(B, ts, {s: v_lip[s][i] for s in "rl"}, rated, stop_share)
            stage = heading[i].split("~")[0]
            for s in "rl":
                for direction, groups in f[s].items():
                    for group, (n, joint) in groups.items():
                        key = (stage, direction, group)
                        if key not in force or n < force[key]["n"]:
                            force[key] = dict(n=round(n, 1), joint=f"{s}{joint}", at=f"{t[i]:.2f} s")
        reserve = dict(stop_share_of_rated=stop_share, wrist_torque_left_nm=wrist_left,
                       lip_force_n=[dict(stage=k[0], direction=k[1], joints=k[2], **val) for k, val in force.items()])
    out["digging_reserve"] = reserve
    return out


def _judge(c: dict, com_limit: tuple | None, torque_share: float | None) -> dict:
    """One case against the two gates: per gate None (not judged: no limit, or nothing to judge), True or False,
    with the number and where it is."""
    out = dict(balance=None, torque=None)
    if "balance" not in c:
        return out
    b, tq = c["balance"], c["torque"]
    if com_limit is not None:
        out["balance"] = dict(passes=bool(b["abs_x_max_m"] <= com_limit[0] and b["abs_y_max_m"] <= com_limit[1]),
                              abs_x_max_m=b["abs_x_max_m"], abs_y_max_m=b["abs_y_max_m"],
                              at=max(b["driven_path"].values(), key=lambda v: abs(v["m"]))["at"])
    if torque_share is not None:
        j = tq["worst_joint"]
        out["torque"] = dict(passes=bool(tq["worst_share"] <= torque_share), joint=j, share=tq["worst_share"],
                             at=tq["joints"][j]["at"])
    return out


def _said(name: str, verdict: dict, com_limit, torque_share) -> list[str]:
    out = []
    if verdict["balance"] and not verdict["balance"]["passes"]:
        v = verdict["balance"]
        out.append(f"{name}: centre of mass |x| {v['abs_x_max_m']} m, |y| {v['abs_y_max_m']} m "
                   f"(limits {com_limit[0]:g} / {com_limit[1]:g}; {v['at']})")
    if verdict["torque"] and not verdict["torque"]["passes"]:
        v = verdict["torque"]
        out.append(f"{name}: joint {v['joint']} at {v['share']} of rated ({v['at']}; at most {torque_share:g})")
    return out


def largest_payload(doc: dict, mass_model: Path | None, com_limit: tuple | None, torque_share: float | None,
                    rated=RATED_NM, top: float = 5.0, dt: float = 0.02) -> dict:
    """The most product per scoop (kg, to 0.02) each gate passes with, judged where the plan has product in a
    scoop: found by halving between 0 and `top`. None for a gate with no limit or a plan that carries nothing;
    0 when not even the lightest load passes; `top` when that still passes."""
    out = {}
    for gate, on in (("balance", com_limit is not None), ("torque", torque_share is not None)):
        def passes(kg: float) -> bool | None:
            v = _judge(case(doc, build(kg, mass_model), dt, rated, where_loaded=True), com_limit, torque_share)[gate]
            return None if v is None else v["passes"]

        if not on or passes(top) is None:
            out[gate] = None
            continue
        if passes(top):
            out[gate] = top
            continue
        lo, hi = 0.0, top
        while hi - lo > 0.02:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if passes(mid) else (lo, mid)
        out[gate] = round(lo, 2)
    return out


def check(doc: dict, load_kg: float = 0.0, mass_model: Path | None = None, com_limit: tuple | None = None,
          torque_share: float | None = None, dt: float = DT, reference_kg: float = REFERENCE_KG, rated=RATED_NM,
          stop_share: float = 1.0, largest: bool = True) -> dict:
    """All cases of one plan and whether it passes the limits given: |x| and |y| of the centre of mass inside
    com_limit (m), every arm joint at most torque_share of its rated torque. A limit of None is not judged.

    load_kg is the plan's DECLARED product per scoop. What decides (`ok`): the scoops empty over the whole path,
    and load_kg in each scoop where the plan has product in a scoop; with mass_model both again with that file's
    link masses. Always computed next to it and given as a result of its own (`reference`): reference_kg per
    scoop, pass or fail per gate with the worst place, and with `largest` the most product per scoop each gate
    passes with. One more case, never judged: mass_model with nothing on the flanges.
    The module's workcell must be the plan's (g2_model.apply_plan_cell)."""
    cases, fails, reference = {}, [], {}
    masses = [("model", None)] + ([("mass_model", mass_model)] if mass_model is not None else [])
    kg = lambda v: f"{v:g}kg_per_scoop"      # noqa: E731
    for tag, file in masses:
        c = cases[f"{tag}_empty"] = case(doc, build(0.0, file), dt, rated, stop_share)
        fails += _said(f"{tag}_empty", _judge(c, com_limit, torque_share), com_limit, torque_share)
        if load_kg > 0:
            c = cases[f"{tag}_{kg(load_kg)}"] = case(doc, build(load_kg, file), dt, rated, stop_share, where_loaded=True)
            fails += _said(f"{tag}_{kg(load_kg)}", _judge(c, com_limit, torque_share), com_limit, torque_share)
        name = f"{tag}_{kg(reference_kg)}"
        c = cases.get(name) or case(doc, build(reference_kg, file), dt, rated, stop_share, where_loaded=True)
        cases[name] = c
        reference[tag] = dict(_judge(c, com_limit, torque_share),
                              **({"largest_payload_kg_per_scoop": largest_payload(doc, file, com_limit, torque_share, rated)}
                                 if largest else {}))
    if mass_model is not None:
        cases["mass_model_bare_flanges"] = case(doc, build(0.0, mass_model, bare=True), dt, rated, stop_share)
    judged = [v[g]["passes"] for v in reference.values() for g in ("balance", "torque") if v[g] is not None]
    return dict(limits=dict(com_m=list(com_limit) if com_limit is not None else None, torque_share=torque_share,
                            rated_nm=list(rated), stop_share_of_rated=stop_share,
                            mass_model=Path(mass_model).name if mass_model is not None else None),
                declared_payload_kg_per_scoop=float(load_kg), ok=not fails, failed=fails,
                reference=dict(payload_kg_per_scoop=float(reference_kg), passes=(all(judged) if judged else None),
                               verdict=(None if not judged else f"for {reference_kg:g} kg per scoop" if all(judged)
                                        else f"NOT for {reference_kg:g} kg per scoop"), by_masses=reference),
                cases=cases)


def said(rep: dict) -> list[str]:
    """The lines a report is printed as: every case, what failed, and the reference payload as its own result."""
    out = [line(name, c) for name, c in rep["cases"].items()]
    out += [f"  FAIL {f}" for f in rep["failed"]]
    ref = rep["reference"]
    for tag, v in ref["by_masses"].items():
        for gate in ("balance", "torque"):
            g = v[gate]
            if g is None:
                continue
            what = (f"|x| {g['abs_x_max_m']} m, |y| {g['abs_y_max_m']} m" if gate == "balance"
                    else f"joint {g['joint']} at {g['share']} of rated")
            most = (v.get("largest_payload_kg_per_scoop") or {}).get(gate)
            out.append(f"  {ref['payload_kg_per_scoop']:g} kg per scoop, {tag}, {gate}: {'PASS' if g['passes'] else 'FAIL'} "
                       f"({what}; {g['at']})" + ("" if most is None else f"; passes up to {most:g} kg per scoop"))
    if ref["verdict"]:
        out.append(f"  this plan is {ref['verdict']}")
    return out


def line(name: str, c: dict) -> str:
    """One case in one line."""
    if "balance" not in c:
        return f"{name}: {c['judged']}"
    b, tq = c["balance"], c["torque"]
    return (f"{name} ({c['judged']}): mass {c['mass_kg']} kg; centre of mass |x| {b['abs_x_max_m']} m, |y| "
            f"{b['abs_y_max_m']} m; worst arm joint {tq['worst_joint']} at {tq['worst_share']:.2f} of rated "
            f"({tq['joints'][tq['worst_joint']]['at']})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("plan")
    ap.add_argument("--payload-kg", type=float, default=None,
                    help="the declared product in each scoop, kg (default: what the plan declares, else 0)")
    ap.add_argument("--reference-kg", type=float, default=REFERENCE_KG, help="the payload that is always computed too, kg per scoop")
    ap.add_argument("--mass-model", default=None, help="an MJCF or URDF of the robot with other link masses; the cases are run with them too")
    ap.add_argument("--com-limit", type=float, nargs=2, default=None, metavar=("X", "Y"),
                    help="the centre of mass must stay within +-X forward and +-Y sideways, m")
    ap.add_argument("--torque-share", type=float, default=None, help="every arm joint at most this share of its rated torque")
    ap.add_argument("--rated-nm", type=float, nargs=7, default=list(RATED_NM), help="rated torque of arm joints 1 to 7, Nm")
    ap.add_argument("--stop-share", type=float, default=1.0,
                    help="share of rated at which the robot stops a joint: the force left at the lip is counted up to it")
    ap.add_argument("--out", default=None, help="write the report here (JSON)")
    a = ap.parse_args()
    doc = json.loads(Path(a.plan).read_text())
    if doc.get("expected_end_effector") != g2_model.TOOL or g2_model.plan_camera_error(doc):
        raise SystemExit(f"{a.plan}: made for {doc.get('expected_end_effector')} / camera {doc.get('camera')}; set "
                         "G2_TOOL and G2_CAMERA as for the planner")
    g2_model.apply_plan_cell(doc["workcell"], doc.get("layout"))
    declared = a.payload_kg if a.payload_kg is not None else float(doc.get("payload_kg_per_scoop", 0.0))
    rep = check(doc, declared, a.mass_model, tuple(a.com_limit) if a.com_limit else None, a.torque_share,
                reference_kg=a.reference_kg, rated=tuple(a.rated_nm), stop_share=a.stop_share)
    rep["plan"] = Path(a.plan).name
    rep["plan_sha256"] = doc.get("sync", {}).get("plan_sha256")
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=2))
    print("\n".join(said(rep)))
    print("BODY_LOAD_OK", rep["ok"], f"(declared payload {declared:g} kg per scoop)")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
