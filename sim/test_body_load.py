"""Tests of the balance and torque check (body_load.py), of the planner's gate on it, and of the two stations the
planner derives from the layout (the dock line and the dig's centre line).

    G2_CAMERA=flange .venv/bin/python -m pytest -q test_body_load.py

They need the scoop files of G2/cad (not in git) and are skipped without them. Every layout number and every
mass here is made up. Run them on their own (see test_scoop_skill.py).
"""
from __future__ import annotations

import copy
import os

import mujoco
import numpy as np
import pytest

os.environ.setdefault("G2_TOOL", "revf2_a")
os.environ.setdefault("G2_CAMERA", "flange")

import g2_model  # noqa: E402

try:
    g2_model.load_tool_proxy("r")
except (FileNotFoundError, ValueError) as exc:          # no G2/cad here, or another tool selected
    pytest.skip(f"scoop files not available: {exc}", allow_module_level=True)

import body_load as bl  # noqa: E402
import flow  # noqa: E402
import ik  # noqa: E402
import plan_scoop as ps  # noqa: E402

IN = g2_model.IN
R1, R4, L4 = ik.ARM_R[0], ik.ARM_R[3], ik.ARM_L[3]
NAMES = ("HOPPER", "HOPPER_BASE", "SOURCE_BIN", "BIN_CUTOUT")


@pytest.fixture(autouse=True)
def restore():
    saved = {n: copy.deepcopy(getattr(g2_model, n)) for n in NAMES}
    yield
    for n, d in saved.items():
        getattr(g2_model, n).clear()
        getattr(g2_model, n).update(d)


@pytest.fixture(scope="module")
def empty():
    return bl.Body(bl.build())


@pytest.fixture(scope="module")
def loaded():
    return bl.Body(bl.build(1.5))


def posture(**over) -> dict:
    """Arms forward of the chest: the reset pose with the elbows bent a little more."""
    q = {n: 0.0 for n in flow.DOFS}
    q.update(ik.RESET_POSE)
    q.update(over)
    return q


def vec(q: dict) -> np.ndarray:
    return np.array([q[n] for n in flow.DOFS])


def doc_of(*wps: dict) -> dict:
    """A stop-and-go plan of the given waypoints (name, joints, loaded, dig)."""
    return dict(waypoints=[dict(name=w["name"], kind="arm", joints=w["q"], loaded=w.get("loaded", False),
                                dig=w.get("dig", False)) for w in wps])


def test_centre_of_mass_is_in_the_chassis_frame(empty):
    q = vec(posture())
    here = empty.com(q)
    q2 = q.copy()
    q2[:3] = [2.5, -1.25, 1.1]                           # the chassis somewhere else, turned
    assert np.allclose(empty.com(q2), here, atol=1e-9)
    assert abs(here[1]) < 0.01 and 0.3 < here[2] < 1.0    # a symmetric posture: on the centre line, above the floor
    assert np.allclose(empty.wheel_centre(), 0.0, atol=1e-6)   # the chassis centre is the middle of the four wheels


def test_product_in_the_scoops_adds_its_mass_and_moves_the_centre_of_mass_to_it(empty, loaded):
    assert np.isclose(loaded.mass - empty.mass, 3.0)
    q = vec(posture())
    c0, c1 = empty.com(q), loaded.com(q)
    d = loaded.d
    p = np.mean([d.xipos[loaded.m.body(f"payload_{s}").id] for s in "rl"], axis=0)      # the two lumps, chassis at the origin
    assert np.allclose(c1, (empty.mass * c0 + 3.0 * p) / loaded.mass, atol=1e-6)


def test_the_load_adds_its_weight_times_its_lever_to_each_joint(empty, loaded):
    q = vec(posture())
    zero = np.zeros_like(q)
    t0, t1 = empty.torque(q, zero, zero), loaded.torque(q, zero, zero)
    m, d = loaded.m, loaded.d
    for s in "rl":
        J = np.zeros((3, m.nv))
        mujoco.mj_jacBodyCom(m, d, J, None, m.body(f"payload_{s}").id)
        want = J.T @ np.array([0.0, 0.0, 1.5 * bl.G])       # holding 1.5 kg up at its centre of mass
        cols = [loaded.dof[n] for n in bl.ARMS[s]]
        idx = [flow.DOFS.index(n) for n in bl.ARMS[s]]
        assert np.allclose(t1[idx] - t0[idx], want[cols], atol=1e-6)
        assert np.max(np.abs(want[cols])) > 2.0             # and it is not nothing


def test_motion_adds_to_gravity(empty):
    q = vec(posture())
    still = empty.torque(q, np.zeros_like(q), np.zeros_like(q))
    a = np.zeros_like(q)
    a[flow.DOFS.index(R1)] = 3.0
    moving = empty.torque(q, np.zeros_like(q), a)
    i = flow.DOFS.index(R1)
    assert abs(moving[i] - still[i]) > 0.5 and np.isclose(moving[flow.DOFS.index(ik.ARM_L[0])], still[flow.DOFS.index(ik.ARM_L[0])], atol=0.2)
    # a chassis that accelerates forward loads the arms as well
    a = np.zeros_like(q)
    a[0] = 0.5
    assert np.max(np.abs(empty.torque(q, np.zeros_like(q), a) - still)[3:]) > 0.05


def test_link_masses_can_be_taken_from_another_file(tmp_path):
    f = tmp_path / "other.xml"
    f.write_text('<mujoco><worldbody><body name="base_link"><inertial pos="0.05 0 0.1" mass="123" diaginertia="1 1 1"/>'
                 '<body name="head_link3" pos="0 0 1"><inertial pos="0 0 0" mass="4.5" diaginertia="0.1 0.1 0.1"/></body>'
                 '</body></worldbody></mujoco>')
    base, with_file, bare = bl.build(), bl.build(mass_model=f), bl.build(mass_model=f, bare=True)
    mass = lambda m, n: float(m.body_mass[m.body(n).id])      # noqa: E731
    assert mass(with_file, "base_link") == 123.0 and mass(with_file, "head_link3") == 4.5
    assert np.allclose(with_file.body_ipos[with_file.body("base_link").id], [0.05, 0, 0.1])
    assert mass(with_file, "arm_r_link3") == mass(base, "arm_r_link3")          # not in the file: kept
    assert mass(bare, "arm_r_link3") < 1e-6 and mass(bare, "base_link") == 123.0
    assert np.isclose(float(bare.body_subtreemass[bare.body("base_link").id]), 127.5)
    g = tmp_path / "none.xml"
    g.write_text('<mujoco><worldbody><body name="elsewhere"><inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/></body></worldbody></mujoco>')
    with pytest.raises(ValueError, match="no body"):
        bl.build(mass_model=g)


def test_where_a_plan_has_product():
    wps = [dict(name="A"), dict(name="B", dig=True), dict(name="C", loaded=True), dict(name="D"), dict(name="E")]
    w, moves = bl.carries(wps)
    assert w.tolist() == [False, True, True, False, False] and moves.tolist() == [True, True, True, False]


def test_the_gate_judges_the_loaded_case_only_where_the_plan_carries_product():
    a = dict(name="A", q=posture())
    b = dict(name="B", q=posture(**{R4: ik.RESET_POSE[R4] - 0.3, L4: ik.RESET_POSE[L4] + 0.3}))
    c = dict(name="C", q=posture())
    plain = bl.check(doc_of(a, b, c), load_kg=2.0)
    assert plain["ok"] and plain["limits"]["com_m"] is None            # no limit given: nothing is judged
    assert "balance" not in plain["cases"]["model_2kg_per_scoop"]       # and no product anywhere in this plan
    assert plain["cases"]["model_2kg_per_scoop"]["judged"].startswith("nothing")
    assert plain["reference"]["passes"] is None and plain["reference"]["verdict"] is None
    carried = doc_of(a, dict(b, loaded=True), c)
    rep = bl.check(carried, load_kg=2.0)
    assert rep["declared_payload_kg_per_scoop"] == 2.0 and "model_1kg_per_scoop" in rep["cases"]
    full, part = rep["cases"]["model_2kg_per_scoop"], rep["cases"]["model_empty"]
    assert full["judged"].startswith("where") and part["judged"] == "the whole path"
    assert 0 < full["path"]["samples_judged"] <= full["path"]["samples"]
    assert full["torque"]["worst_share"] > part["torque"]["worst_share"]
    assert full["whole_path"]["torque"]["worst_share"] >= full["torque"]["worst_share"] - 1e-9
    worst = part["torque"]["worst_share"]
    # a limit just under what the empty robot asks fails, one above what the loaded robot asks passes
    low = bl.check(carried, load_kg=2.0, torque_share=worst - 0.01)
    assert not low["ok"] and any("model_empty" in f for f in low["failed"])
    assert bl.check(carried, load_kg=2.0, torque_share=full["torque"]["worst_share"] + 0.01)["ok"]
    x = max(full["balance"]["abs_x_max_m"], part["balance"]["abs_x_max_m"])
    tight = bl.check(carried, load_kg=2.0, com_limit=(x - 0.002, 0.5))
    assert not tight["ok"] and "centre of mass" in tight["failed"][0]
    assert bl.check(carried, load_kg=2.0, com_limit=(x + 0.002, 0.5))["ok"]
    assert not bl.check(carried, load_kg=2.0, com_limit=(x + 0.002, 0.0))["ok"]        # sideways is judged too


def test_the_force_left_at_the_lip_respects_every_joint(empty):
    q = vec(posture())
    zero = np.zeros_like(q)
    tau = empty.torque(q, zero, zero)
    ts = {s: tau[[flow.DOFS.index(n) for n in bl.ARMS[s]]] for s in "rl"}
    rated = np.array(bl.RATED_NM)
    out = bl._lip_force(empty, ts, {s: np.array([0.2, 0.0, -0.1]) for s in "rl"}, rated, 0.7)
    assert bl._lip_force(empty, ts, {s: np.zeros(3) for s in "rl"}, rated)["r"]["down"]["all"][0] > out["r"]["down"]["all"][0]
    for s in "rl":
        J = empty.lip_jacobian(s)
        for name, u in (("down", np.array([0.0, 0.0, -1.0])), ("against_motion", -np.array([0.2, 0.0, -0.1]) / np.hypot(0.2, 0.1))):
            n, joint = out[s][name]["all"]
            after = ts[s] - J.T @ (n * u)                        # the joints hold against the force: t - J^T f
            assert np.max(np.abs(after) / rated) <= 0.7 + 1e-9 and np.isclose(abs(after[joint - 1]) / rated[joint - 1], 0.7)
            assert out[s][name]["wrist"][0] >= n - 1e-9          # two joints limit no sooner than all seven
        n_any = out[s]["any"]["all"][0]
        for u in np.random.default_rng(1).normal(size=(50, 3)):   # in no direction does this force pass a joint's room
            u /= np.linalg.norm(u)
            assert np.max(np.abs(ts[s] - J.T @ (n_any * u)) / rated) <= 0.7 + 1e-9


def test_the_force_left_at_the_lip_is_what_a_weight_hung_on_the_lip_shows():
    """The sign of a directed force, pinned by physics and not by the formula: a lump is put on each lip in the
    model. Its weight F / g kg in a gravity of g along u is a force of F newtons along u on the lip, and inverse
    dynamics says what the joints then hold. At the force _lip_force gives, the joint it names is at its limit
    and no joint it speaks for is past it."""
    g2_model.build_model()
    spec = mujoco.MjSpec.from_string((g2_model.BUILD / "g2_workcell.xml").read_text())
    plain = bl.build()
    for s in "rl":
        site = plain.site(f"tcp_{s}")
        b = spec.body(plain.body(int(site.bodyid[0])).name).add_body()
        b.name, b.pos, b.ipos, b.mass, b.inertia = f"lump_{s}", site.pos, [0.0, 0.0, 0.0], 1e-9, [1e-12] * 3
        b.explicitinertial = True
    m = spec.compile()
    assert all(np.allclose(m.body_ipos[m.body(f"lump_{s}").id], 0.0) for s in "rl")      # the lump is a point on the lip
    m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT) | int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
    B = bl.Body(m)
    lump = {s: m.body(f"lump_{s}").id for s in "rl"}
    rated, share = np.array(bl.RATED_NM), 0.65
    idx = {s: [flow.DOFS.index(n) for n in bl.ARMS[s]] for s in "rl"}
    down = np.array([0.0, 0.0, -1.0])

    def held(q: np.ndarray, s: str, kg: float, gravity: np.ndarray) -> np.ndarray:
        m.body_mass[list(lump.values())] = 0.0
        m.body_mass[lump[s]] = kg
        m.opt.gravity[:] = gravity
        out = B.torque(q, np.zeros_like(q), np.zeros_like(q))[idx[s]]
        m.body_mass[list(lump.values())], m.opt.gravity[:] = 0.0, bl.G * down
        return out

    def joints_with(q: np.ndarray, s: str, f: float, u: np.ndarray) -> np.ndarray:
        """What the seven joints hold with f newtons along u on the lip: the robot's own weight in real gravity,
        plus what the lump alone asks for in a gravity along u."""
        own = held(q, s, 0.0, bl.G * down)
        return own + held(q, s, f / bl.G, bl.G * u) - held(q, s, 0.0, bl.G * u)

    reset = posture()
    bent = posture(**{R4: ik.RESET_POSE[R4] - 0.5, L4: ik.RESET_POSE[L4] + 0.5, R1: ik.RESET_POSE[R1] + 0.3,
                      ik.ARM_L[0]: ik.RESET_POSE[ik.ARM_L[0]] - 0.3, ik.ARM_R[5]: ik.RESET_POSE[ik.ARM_R[5]] + 0.4,
                      ik.ARM_L[5]: ik.RESET_POSE[ik.ARM_L[5]] - 0.4})
    signs = set()
    for q in (vec(reset), vec(bent)):
        for v in ([0.2, 0.0, -0.1], [-0.1, 0.05, 0.2], [0.0, -0.2, 0.05], [0.1, 0.1, -0.2]):
            v = np.array(v)
            tau = B.torque(q, np.zeros_like(q), np.zeros_like(q))            # also sets the posture for the Jacobian
            ts = {s: tau[idx[s]] for s in "rl"}
            out = bl._lip_force(B, ts, {s: v for s in "rl"}, rated, share)
            for s in "rl":
                # a weight really hung on the lip, in real gravity: the plainest case
                n, joint = out[s]["down"]["all"]
                real = held(q, s, n / bl.G, bl.G * down)
                assert np.isclose(abs(real[joint - 1]) / rated[joint - 1], share, atol=1e-6)
                assert np.max(np.abs(real) / rated) <= share + 1e-6
                for name, u in (("down", down), ("against_motion", -v / np.linalg.norm(v))):
                    for group, rows in (("all", slice(0, 7)), ("wrist", slice(5, 7))):
                        n, joint = out[s][name][group]
                        assert 0 < n < 1e4
                        after = np.abs(joints_with(q, s, n, u)) / rated
                        assert np.isclose(after[joint - 1], share, atol=1e-6), (s, name, group, joint, after)
                        assert np.max(after[rows]) <= share + 1e-6, (s, name, group, after)      # the others are inside
                        more = np.abs(joints_with(q, s, 1.02 * n, u)) / rated
                        assert more[joint - 1] > share + 1e-6                                    # and no more fits
                        signs.add(bool(ts[s][joint - 1] * (joints_with(q, s, n, u)[joint - 1] - ts[s][joint - 1]) > 0))
    assert signs == {True, False}        # forces that add to what a joint already holds, and forces that take from it


def test_the_declared_payload_decides_and_the_reference_payload_is_a_result_of_its_own():
    a = dict(name="A", q=posture())
    b = dict(name="B", q=posture(**{R4: ik.RESET_POSE[R4] - 0.3, L4: ik.RESET_POSE[L4] + 0.3}), loaded=True)
    doc = doc_of(a, b, dict(name="C", q=posture()))
    light = bl.check(doc, load_kg=0.05, largest=False)["cases"]["model_0.05kg_per_scoop"]["torque"]["worst_share"]
    heavy = bl.check(doc, load_kg=0.0, reference_kg=3.0, largest=False)["cases"]["model_3kg_per_scoop"]["torque"]["worst_share"]
    limit = 0.5 * (light + heavy)                        # between the two: the declared load passes, the reference does not
    rep = bl.check(doc, load_kg=0.05, torque_share=limit, reference_kg=3.0)
    assert rep["ok"] and not rep["failed"]
    ref = rep["reference"]
    assert ref["passes"] is False and ref["verdict"] == "NOT for 3 kg per scoop"
    v = ref["by_masses"]["model"]
    assert v["balance"] is None and v["torque"]["passes"] is False and v["torque"]["joint"][1] in "1234567"
    most = v["largest_payload_kg_per_scoop"]
    assert most["balance"] is None and 0.05 <= most["torque"] < 3.0
    # that payload passes and a little more does not
    share = lambda kg: bl.case(doc, bl.build(kg), 0.02, where_loaded=True)["torque"]["worst_share"]      # noqa: E731
    assert share(most["torque"]) <= limit < share(most["torque"] + 0.04)
    text = "\n".join(bl.said(rep))
    assert "3 kg per scoop, model, torque: FAIL" in text and "NOT for 3 kg per scoop" in text
    # declared above what passes: the plan fails, and says where
    over = bl.check(doc, load_kg=3.0, torque_share=limit, reference_kg=3.0, largest=False)
    assert not over["ok"] and "model_3kg_per_scoop" in over["failed"][0]
    # other rated torques move the shares
    half = bl.check(doc, load_kg=0.05, rated=tuple(0.5 * r for r in bl.RATED_NM), largest=False)
    assert np.isclose(half["cases"]["model_0.05kg_per_scoop"]["torque"]["worst_share"], 2 * light, rtol=1e-3, atol=2e-3)


def test_the_planner_writes_the_gate_only_when_asked():
    a = dict(name="A", q=posture())
    b = dict(name="B", q=posture(**{R4: ik.RESET_POSE[R4] - 0.3, L4: ik.RESET_POSE[L4] + 0.3}), loaded=True)
    doc = doc_of(a, b)
    assert ps.BODY_LOAD is None and ps.body_gate(doc) and "body_load" not in doc and "payload_kg_per_scoop" not in doc
    try:
        ps.BODY_LOAD = dict(load_kg=0.2, mass_model=None, com_limit=(0.5, 0.5), torque_share=0.99, largest=False)
        assert ps.body_gate(doc) and doc["body_load"]["ok"] and doc["payload_kg_per_scoop"] == 0.2
        ps.BODY_LOAD = dict(load_kg=0.2, mass_model=None, com_limit=(0.5, 0.5), torque_share=0.01, largest=False)
        assert not ps.body_gate(doc) and doc["body_load"]["failed"]
    finally:
        ps.BODY_LOAD = None


def test_the_dock_line_follows_the_base_or_the_drum():
    wc = dict(dest_kind="hopper")
    assert ps.dock_line(wc) == g2_model.dest_footprint()[1] * IN - ps.DOCK_GAP       # the built-in cell: as before, to the bit
    g2_model.HOPPER_BASE.update(y0=91.0)                # the base front moves back under the drum: the drum decides
    drum_front = g2_model.HOPPER["cy"] - g2_model.HOPPER["inner_r"] - g2_model.HOPPER["wall"]
    assert np.isclose(ps.dock_line(wc), drum_front * IN - ps.DOCK_DRUM_GAP)
    g2_model.HOPPER_BASE.update(y0=80.0)                # the base stands out in front of the drum: the base decides
    assert ps.dock_line(wc) == 80.0 * IN - ps.DOCK_GAP
    g2_model.HOPPER.update(cy=120.0)                    # the whole drum further back: still the base
    assert ps.dock_line(wc) == 80.0 * IN - ps.DOCK_GAP
    assert ps.dock_line(dict(dest_kind="box")) == g2_model.dest_footprint()[1] * IN - ps.DOCK_GAP


def test_the_dig_is_centred_on_the_cutout():
    assert ps.cutout_entry_y() == 0.0                   # no cutout
    g2_model.BIN_CUTOUT.update(w=24.0, sill=20.0, side="w", x=0.0)
    assert ps.cutout_entry_y() == 0.0                   # in the wall's middle: exactly the bin's middle
    g2_model.BIN_CUTOUT.update(x=-1.5)
    assert np.isclose(ps.cutout_entry_y(), -1.5 * IN)
    g2_model.BIN_CUTOUT.update(side="n", x=1.5)
    assert ps.cutout_entry_y() == 0.0                   # a cutout in another wall does not move the dig


def test_a_least_pose_error_keeps_the_planner_from_a_smaller_one(monkeypatch):
    """--least-pose-error: a move that needs a smaller accepted chassis pose error is too tight as it stands, so
    steady_share gives the share at the kept error and plan_bounds does not make a stop's error smaller."""
    import sync_margin as sm
    from scoop_skill import Ctx
    all_errors = sm.POSE_ERRORS
    weight = {all_errors[0]: 60.0, all_errors[1]: 12.0, all_errors[2]: 3.0}      # tight at the largest error only

    def fake(rig, qa, qb, ctx, combo, pe):
        return dict(rows=np.full((1, len(sm.JOINTS)), weight[pe]), blocked=None, least=None, limited_by="", tightened=1.0,
                    by_pose=True, tests=1)

    monkeypatch.setattr(sm, "_MEMO", {})
    monkeypatch.setattr(sm, "bound", fake)
    monkeypatch.setattr(sm, "POSE_ERRORS", all_errors)
    monkeypatch.setattr(ps, "LEAST_POSE_ERROR", None)
    rigs, ctx_for = [object()], lambda r: Ctx()                              # noqa: E731
    qa, qb = dict(base_x=0.0, base_y=0.0, base_yaw=0.0, j=0.0), dict(base_x=1.0, base_y=0.0, base_yaw=0.0, j=0.2)
    free = sm.steady_share(rigs, qa, qb, ctx_for, True)
    assert free <= sm.ABORT_SHARE                                            # taken, at a smaller pose error
    _, stops = sm.plan_bounds(rigs, [(qa, qb, ctx_for, "drive", True, False)], log=lambda *_: None)
    assert all(pe[0] < all_errors[0][0] for pe in stops.values())            # both stops got a smaller one
    with pytest.raises(SystemExit):
        ps.least_pose_error(all_errors[0][0] + 0.01, all_errors[0][1])       # more than the largest there is
    ps.least_pose_error(*all_errors[0])
    assert sm.POSE_ERRORS == (all_errors[0],) and ps.LEAST_POSE_ERROR == all_errors[0]
    monkeypatch.setattr(sm, "_MEMO", {})
    kept = sm.steady_share(rigs, qa, qb, ctx_for, True)
    assert kept > sm.ABORT_SHARE and kept == pytest.approx(free * 60.0 / 3.0, rel=1e-2)      # the leg is not taken
    entries, stops = sm.plan_bounds(rigs, [(qa, qb, ctx_for, "drive", True, False)], log=lambda *_: None)
    assert set(stops.values()) == {all_errors[0]} and sm.too_tight(entries[0])
