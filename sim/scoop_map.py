"""How deep a LOADED dig can go in the source bin, and what stays inside: a search over scoop_skill.dig().

    G2_TOOL=revf2_a G2_CAMERA=forearm BIN_HEIGHT_IN=.. BIN_W_IN=.. BIN_D_IN=.. BIN_CUTOUT_SILL_IN=.. \\
        .venv/bin/python scoop_map.py run --out out/scoop_map --cutouts 0,24,36 --arms both
    .venv/bin/python scoop_map.py table out/scoop_map        # table.md of every case found there
    .venv/bin/python scoop_map.py plot out/scoop_map         # side view of the bin per case

The workcell comes from the environment, as g2_model.py reads it (this file holds no dimension of a real
workcell). A case is one bin (footprint, cutout), the arms used and the rules. For each case:

1. screen: for product surfaces from near the rim down, and for each candidate stroke (entry pitch, how far
   from the near wall the push ends), is there a posture at the end of the push? (scoop_skill.dig(push_only))
   Each candidate is tried from every seed and chassis standoff the skill has.
2. chain: from the deepest surface that passed the screen upward, the full checked chain (above the rim, in,
   push, loaded out, turned up to carry, clear of the rim) for each candidate that passed and each exit pitch.
   The deepest surface with a complete chain is the answer of the case. The refusals of the levels below it
   are kept: they name the limit (pair and distance, joint, or torso cap) that stops the next step down.

What stays inside is estimated in the side view: the lip reaches `lip height` above the bin floor between
u_min and u_max from the near wall; product is assumed to slide into the dug trough and to stay behind at its
angle of repose (REPOSE_DEG) from the ends of the trough up to the walls, never above the rim, and never above
the cutout's sill at the wall that has the cutout. The share is that area over the bin's inside side-view area.
This is an estimate of geometry, not a product simulation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

REPOSE_DEG = (30.0, 35.0)        # assumed angle of repose of the product (not measured)
LEVEL_STEP = 0.05                # m between the product surfaces tried
STROKE = dict(depth=0.06, push=0.06)
ENTRY_PITCHES = (-20.0, -30.0, -40.0)
END_U = (0.45, 0.55, 0.65, 0.75)  # m from the near wall's inside face to the lip at the end of the push
EXIT_PITCHES = (-20.0, -30.0, 0.0)


def candidates(entry_pitches=ENTRY_PITCHES, end_u=END_U, stroke=STROKE) -> list[dict]:
    """Strokes to try at each level: entry pitch and where the push ends; entry_x follows from them."""
    out = []
    for ep in entry_pitches:
        for u in end_u:
            ex = u - stroke["push"] - stroke["depth"] / np.tan(np.radians(-ep))
            out.append(dict(entry_pitch_deg=float(ep), end_u=float(u), entry_x=round(float(ex), 3), **stroke))
    return out


def exits_for(entry_pitch: float, exit_pitches=EXIT_PITCHES) -> list[float]:
    """Exit pitches allowed after this entry: never further nose down than the entry (the skill refuses it);
    an entry steeper than every listed exit leaves at the skill's steepest exit."""
    out = [x for x in exit_pitches if x >= entry_pitch]
    return out or [max(entry_pitch, -30.0)]


def levels(inner: float, step: float = LEVEL_STEP, top: float = 0.10) -> list[float]:
    """Product surfaces, as metres below the rim, from `top` down to just above the floor."""
    return [round(float(v), 3) for v in np.arange(top, inner - STROKE["depth"] - 0.03, step)]


def remaining(inner: float, length: float, lip_h: float, u_min: float, u_max: float, repose_deg: float,
              sill_h: float | None = None, n: int = 400) -> dict:
    """Side-view estimate of what stays: the profile is lip_h between u_min and u_max and rises at the angle
    of repose toward both walls, capped by the rim and (at the near wall, u = 0) by the cutout's sill.
    Heights above the bin floor. Returns the profile and its share of the inside side-view area."""
    u = np.linspace(0.0, length, n)
    t = np.tan(np.radians(repose_deg))
    z = lip_h + t * np.maximum(0.0, np.maximum(u_min - u, u - u_max))
    if sill_h is not None:                       # product cannot stand above the sill at the opening
        z = np.minimum(z, sill_h + t * u)
    z = np.clip(z, 0.0, inner)
    area = float(np.sum(0.5 * (z[1:] + z[:-1]) * np.diff(u)))
    return dict(u=u, z=z, share=area / (inner * length), level_share=lip_h / inner)


def search(rig, arms: str = "both", cands: list[dict] | None = None, exit_pitches=EXIT_PITCHES,
           step: float = LEVEL_STEP, all_levels: bool = False, log=print, entry_y: float = 0.0,
           standoffs: tuple | None = None, thorough: bool = False) -> dict:
    """The deepest product surface with a complete loaded chain for one rig. See the module text.
    all_levels: also look for a chain at every shallower level (for the picture of the reachable region)."""
    import scoop_skill as ss
    wc = rig.wc
    inner = wc["bin_rim_z"] - wc["bin_floor_z"]
    length = wc["bin_x"][1] - wc["bin_x"][0]
    cands = [c for c in (cands or candidates()) if c["end_u"] <= length - rig.rules.wall_margin]
    if standoffs is not None:
        ss_standoffs, ss.STANDOFFS = ss.STANDOFFS, tuple(standoffs)

    def params(c: dict, below: float, exit_pitch: float) -> "ss.DigParams":
        return ss.DigParams(surface_h=inner - below, entry_x=c["entry_x"], entry_y=entry_y,
                            entry_pitch_deg=c["entry_pitch_deg"], depth=c["depth"], push=c["push"],
                            exit_pitch_deg=exit_pitch, arms=arms)

    try:
        t0 = time.time()
        screen: dict[float, list] = {}
        refusals: dict[float, list] = {}
        misses = 0
        for below in levels(inner, step):
            ok, why = [], []
            for c in cands:
                r = ss.dig(rig, params(c, below, exits_for(c["entry_pitch_deg"], exit_pitches)[0]), push_only=True)
                (ok if r.ok else why).append(c if r.ok else dict(cand=c, stage="screen", refusal=str(r.refusal)))
            screen[below], refusals[below] = ok, why
            log(f"  screen {below * 1e3:4.0f} mm below the rim: {len(ok)}/{len(cands)} candidates have a push posture")
            misses = 0 if ok else misses + 1
            if misses >= 3 and below > 0.3:
                break
        chains: dict[float, dict] = {}
        for below in sorted(screen, reverse=True):
            found = None
            for c in screen[below]:
                for xp in exits_for(c["entry_pitch_deg"], exit_pitches):
                    r = ss.dig(rig, params(c, below, xp), thorough=thorough)
                    if r.ok:
                        found = dict(cand=c, exit_pitch_deg=xp, summary=r.summary, station=r.station,
                                     params=asdict(r.params), path=ss.bowl_path_rows(rig, r.waypoints))
                        break
                    refusals[below].append(dict(cand=c, exit_pitch_deg=xp, stage="chain", refusal=str(r.refusal),
                                                tried=r.tried))
                if found:
                    break
            log(f"  chain  {below * 1e3:4.0f} mm below the rim: " + (
                f"OK entry {found['cand']['entry_pitch_deg']:g} exit {found['exit_pitch_deg']:g} "
                f"end {found['cand']['end_u']:g} m" if found else f"none of {len(screen[below])}"))
            if found:
                chains[below] = found
                if not all_levels:
                    break
    finally:
        if standoffs is not None:
            ss.STANDOFFS = ss_standoffs
    out = dict(inner_height=inner, inner_length=length, arms=arms, step=step, seconds=round(time.time() - t0),
               cutout=wc.get("cutout"), bin_floor_z=wc["bin_floor_z"],
               screen={str(k): [f"{c['entry_pitch_deg']:g}/{c['end_u']:g}" for c in v] for k, v in screen.items()},
               chains={str(k): v for k, v in chains.items()},
               refusals={str(k): v for k, v in refusals.items()})
    if chains:
        deepest = max(chains)
        ch = chains[deepest]
        lip_h = ch["summary"]["deepest_lip_above_floor"]
        # the trough: every stroke with a chain within one step of the deepest level counts
        us = [c for b, x in chains.items() if b >= deepest - step - 1e-9 for c in (x["cand"],)]
        u_min = min(c["entry_x"] for c in us)
        u_max = max(c["end_u"] for c in us)
        sill_h = None
        if wc.get("cutout") and wc["cutout"]["side"] == "w":
            sill_h = wc["cutout"]["sill_z"] - wc["bin_floor_z"]
        out["deepest"] = dict(surface_below_rim=deepest, lip_below_rim=ch["summary"]["deepest_lip_below_rim"],
                              lip_above_floor=lip_h, u_min=u_min, u_max=u_max, cand=ch["cand"],
                              exit_pitch_deg=ch["exit_pitch_deg"], standoff=ch["summary"]["standoff"],
                              turn_up_lip_below_rim=ch["summary"]["turn_up_lip_below_rim"],
                              lip_below_sill=None if not wc.get("cutout") else
                              wc["cutout"]["sill_z"] - wc["bin_floor_z"] - lip_h,
                              level_share=lip_h / inner,
                              share={f"{a:g}": remaining(inner, length, lip_h, u_min, u_max, a, sill_h)["share"]
                                     for a in REPOSE_DEG})
        nxt = [r for b in sorted(refusals) if b > deepest for r in refusals[b]][:6]
        out["next_step_down"] = nxt
    return out


def chain_at(rig, below: float, arms: str = "both", cands: list[dict] | None = None, exit_pitches=EXIT_PITCHES,
             thorough: bool = False, entry_y: float = 0.0, idle: str = "above") -> dict:
    """One product surface (`below` the rim): the first candidate stroke with a complete loaded chain, as
    dict(found=..., refusals=[...]). Candidates are screened by their push posture first."""
    import scoop_skill as ss
    wc = rig.wc
    inner = wc["bin_rim_z"] - wc["bin_floor_z"]
    length = wc["bin_x"][1] - wc["bin_x"][0]
    refusals = []
    for c in (cands or candidates()):
        if c["end_u"] > length - rig.rules.wall_margin:
            continue
        mk = lambda xp: ss.DigParams(surface_h=inner - below, entry_x=c["entry_x"], arms=arms, depth=c["depth"],   # noqa: E731
                                     entry_y=entry_y, idle=idle,
                                     entry_pitch_deg=c["entry_pitch_deg"], push=c["push"], exit_pitch_deg=xp)
        exits = exits_for(c["entry_pitch_deg"], exit_pitches)
        r = ss.dig(rig, mk(exits[0]), push_only=True)
        if not r.ok:
            refusals.append(dict(cand=c, stage="screen", refusal=str(r.refusal)))
            continue
        for xp in exits:
            r = ss.dig(rig, mk(xp), thorough=thorough)
            if r.ok:
                return dict(found=dict(cand=c, exit_pitch_deg=xp, summary=r.summary, params=asdict(r.params),
                                       path=ss.bowl_path_rows(rig, r.waypoints)), refusals=refusals)
            refusals.append(dict(cand=c, exit_pitch_deg=xp, stage="chain", refusal=str(r.refusal)))
    return dict(found=None, refusals=refusals)


def peel(make_rig, start_sill: float, floor_z: float, rim_z: float, offsets=(0.15, 0.10, 0.05, 0.0),
         level_step: float = 0.10, log=print, **kw) -> dict:
    """The cutout's sill is lowered by hand as the bin empties. For each product surface (m above the bin
    bottom, from full down), the HIGHEST sill with a complete loaded chain: the sill is tried at the surface
    plus each of `offsets` (largest first), never above `start_sill` (heights in the world, m).
    make_rig(sill_z) builds the rig with the sill there. Returns the rows and the peel schedule."""
    inner = rim_z - floor_z
    rows = []
    rigs: dict[float, object] = {}
    for h in [round(float(v), 3) for v in np.arange(inner - 0.10, STROKE["depth"] + 0.03, -level_step)]:
        row = dict(surface_h=h, below_rim=round(inner - h, 3), tried=[], sill_h=None)
        for off in sorted(offsets, reverse=True):
            sill = round(min(start_sill, floor_z + h + off), 4)
            if any(t["sill_z"] == sill for t in row["tried"]):
                continue
            if sill not in rigs:
                rigs.clear()                       # one model at a time
                rigs[sill] = make_rig(sill)
            res = chain_at(rigs[sill], inner - h, **kw)
            row["tried"].append(dict(sill_z=sill, sill_h=round(sill - floor_z, 4), ok=bool(res["found"]),
                                     refusals=res["refusals"][-4:]))
            if res["found"]:
                f = res["found"]
                row.update(sill_h=round(sill - floor_z, 4), sill_above_surface=round(sill - floor_z - h, 4), cand=f["cand"],
                           exit_pitch_deg=f["exit_pitch_deg"], lip_h=f["summary"]["deepest_lip_above_floor"],
                           standoff=f["summary"]["standoff"], path=f["path"])
                break
        log(f"  surface {h * 1e3:5.0f} mm above the bottom ({(inner - h) * 1e3:4.0f} below the rim): " + (
            f"highest sill {row['sill_h'] * 1e3:.0f} mm above the bottom (surface {row['sill_above_surface'] * 1e3:+.0f}), "
            f"lip to {row['lip_h'] * 1e3:.0f}" if row["sill_h"] is not None else
            "no chain with any sill tried; " + "; ".join(limit_of(r["refusal"]) for r in row["tried"][-1]["refusals"][-2:])))
        rows.append(row)
    return dict(rows=rows, schedule=peel_schedule(rows, start_sill - floor_z), inner_height=inner, start_sill_h=start_sill - floor_z)


def peel_schedule(rows: list[dict], start_sill_h: float) -> list[dict]:
    """Fewest sill positions, from the top level down: the sill starts at start_sill_h; each next position is
    put at the highest level not yet covered (the sill may not be under the product at the opening) and covers
    the levels below it whose highest workable sill is at or above it. Levels with no chain end the schedule."""
    out = []
    sill = start_sill_h
    todo = [r for r in rows]
    while todo and todo[0]["sill_h"] is not None:
        if todo[0]["sill_h"] + 1e-9 < sill:                    # the sill must come down for this level
            sill = min(sill, todo[0]["surface_h"])
        covered = []
        while todo and todo[0]["sill_h"] is not None and todo[0]["sill_h"] + 1e-9 >= sill:
            covered.append(todo.pop(0))
        if not covered:
            break
        out.append(dict(sill_h=round(sill, 3), from_surface_h=covered[0]["surface_h"], to_surface_h=covered[-1]["surface_h"],
                        lowest_lip_h=min(c["lip_h"] for c in covered)))
    return out


QUICK_TRIES = 30         # tries for every cell (stored and neighbour seeds)
EDGE_TRIES = 60          # tries for a cell next to a reached one before it is called "not found"
PITCH_PAIRS = ((-30.0, -20.0), (-40.0, -20.0), (-40.0, -30.0), (-30.0, -30.0))     # (entry, exit), in the order tried
TORSO_SPARES = ((0.0, 0.0), (0.7, 0.006))    # Rig.solve_spare values tried (deg, m inside the torso caps)


def random_seeds(rig, n: int = 3, sigma: float = 0.15, rng_seed: int = 0) -> list[dict]:
    """Stored seeds with every torso and arm joint moved by a normal step of `sigma` rad: n of each of three
    stored seeds, the same ones for the same rng_seed."""
    import ik
    import scoop_skill as ss
    tag = "48" if rig.bin_height_in > 40 else "30"
    rng = np.random.default_rng(rng_seed)
    joints = ik.BODY[:3] + ik.ARM_R + ik.ARM_L
    return [{k: float(v + rng.normal(0.0, sigma)) for k, v in ss.seed_q(nm).items() if k in joints}
            for nm in (f"dig{tag}_p-30", f"dig{tag}_p-20", f"lift{tag}") for _ in range(n)]


def find_chain(rig, surface_h: float, u: float, y: float, arms: str = "both", idle: str = "above", seeds=None,
               max_tries: int = QUICK_TRIES, pitch_pairs=PITCH_PAIRS, spares=TORSO_SPARES[:1], standoffs=None) -> dict:
    """One cell: a complete loaded chain whose push ends `u` from the near wall, `y` across, or how hard it was
    looked for. A try is one starting posture at one chassis standoff for one (entry, exit) pitch pair and one
    torso spare: the posture at the end of the push first, the whole chain only when that exists. Order: the
    first five seeds with the first two pitch pairs at every standoff (30 tries), then further seeds and pitch
    pairs, then the next torso spare, until `max_tries`. Returns
    dict(state=...): "reached" (with the stroke and the push posture), "not_found" (with `tries` and the most
    frequent refusals) or "not_tried" (the skill refuses the parameters themselves, e.g. too close to a wall)."""
    import ik
    import scoop_skill as ss
    seeds = list(ss.seed_names(rig)) if seeds is None else list(seeds)
    tries, why, outside = 0, {}, None
    stands = list(standoffs or ss.STANDOFFS)
    params = {}
    for pi, (ep, xp) in enumerate(pitch_pairs):
        c = candidates([ep], [u])[0]
        p = ss.DigParams(surface_h=surface_h, entry_x=c["entry_x"], entry_y=y, entry_pitch_deg=ep, depth=c["depth"],
                         push=c["push"], exit_pitch_deg=xp, arms=arms, idle=idle)
        bad = ss.check_params(p, rig)
        if bad is None:
            params[pi] = (p, c)
        else:
            outside = outside or str(bad)
    # tiers: the first five seeds with the first two pitch pairs at every standoff, then outward in both
    order = sorted(((si // 5 + pi // 2, ki, pi, di, si) for ki in range(len(spares)) for pi in params
                    for di in range(len(stands)) for si in range(len(seeds))), key=lambda t: (t[1], t[0], t[2], t[3], t[4]))
    try:
        for _, ki, pi, di, si in order[:max_tries]:
            p, c = params[pi]
            so, sd, spare = stands[di], seeds[si], spares[ki]
            ep, xp = pitch_pairs[pi]
            tries += 1
            rig.solve_spare = spare
            r = ss._dig_at(rig, p, float(so), 13, True, (sd,))
            if r.ok:
                r = ss._dig_at(rig, p, float(so), 13, False, (sd,))
            if r.ok:
                push = next(w for w in r.waypoints if w["name"] == "PUSH")
                return dict(state="reached", tries=tries, u0=c["entry_x"], u1=u, entry_pitch_deg=ep,
                            exit_pitch_deg=xp, standoff=float(so), torso_spare=list(spare),
                            lip_h=r.summary["deepest_lip_above_floor"], summary=r.summary,
                            q_push={k: v for k, v in push["q"].items() if k in ik.BODY[:3] + ik.ARM_R + ik.ARM_L})
            k = limit_of(str(r.refusal)).split(" [")[0]
            why[k] = why.get(k, 0) + 1
    finally:
        rig.solve_spare = (0.0, 0.0)
    if tries == 0:
        return dict(state="not_tried", tries=0, limit=[limit_of(outside or "parameters: no pitch pair")])
    return dict(state="not_found", tries=tries, limit=[f"{k} x{v}" for k, v in sorted(why.items(), key=lambda kv: -kv[1])[:3]])


def zone(rig, surface_h: float, end_us, ys, arms: str = "both", log=print, idle: str = "above", finder=None,
         quick_tries: int = QUICK_TRIES, edge_tries: int = EDGE_TRIES, extra_seeds=(), start_seeds=(),
         reached_above=()) -> list[dict]:
    """Where in the bin a complete loaded chain exists at one product surface. Every cell of the grid (push end
    `end_us` from the near wall x sideways offset `ys` from the bin's centre line, chassis moved with it; with
    one arm also -ys) is tried, none is skipped because its neighbour failed:

    1. every cell gets up to `quick_tries` from five starts: the push postures of up to two cells already reached
       next to it, then the stored seeds, then `start_seeds` (e.g. the postures reached one level up);
    2. every cell not found that touches a reached one, or that was reached one level up (`reached_above`:
       (end_u, entry_y) pairs), is on the edge of the zone and gets up to `edge_tries` more, from
       its neighbours' postures and `extra_seeds` (leaning and random starts) first. A cell that becomes an edge
       cell through a chain found in this step gets its retry too; no cell is retried twice, also not when
       another of its neighbours is reached later.

    One cell per grid point: end_u, entry_y, state ("reached", "not_found", "not_tried"), ok (reached), tries
    (how many starts were tried in all), edge (not found, next to a reached cell), and for a chain the strip
    the lip swept (u0 to u1, half width across) and the lip height above the bin bottom. finder: find_chain."""
    import scoop_skill as ss
    finder = finder or find_chain
    half = (ss.LAT if arms == "both" else 0.0) + 0.09            # as scoop_skill.check_params counts the scoop's width
    all_ys = sorted(set(ys) | ({-y for y in ys} if arms != "both" else set()), key=lambda v: (abs(v), -v))
    cells = {(u, y): dict(end_u=u, entry_y=y, state=None, ok=False, tries=0) for u in end_us for y in all_ys}
    iu, iy = {u: i for i, u in enumerate(sorted(end_us))}, {y: i for i, y in enumerate(sorted(all_ys))}

    def near(k):
        return [c for kk, c in cells.items() if kk != k and abs(iu[kk[0]] - iu[k[0]]) <= 1 and abs(iy[kk[1]] - iy[k[1]]) <= 1]

    def attempt(k, n, seeds, spares, label):
        c = cells[k]
        first = [x["standoff"] for x in near(k) if x["ok"] and "standoff" in x]      # where the neighbours stood
        order = list(dict.fromkeys(first + list(ss.STANDOFFS)))
        res = finder(rig, surface_h, k[0], k[1], arms, idle, seeds, n, PITCH_PAIRS, spares, order)
        res["tries"] += c["tries"]
        c.update(res, ok=res["state"] == "reached")
        if c["ok"]:
            c["half"] = half
        log(f"    [{label}] push end {k[0]:.2f} m, {k[1]:+.2f} m across: " + (
            f"reached, lip {c['lip_h'] * 1e3:.0f} mm, try {c['tries']}" if c["ok"] else
            f"{c['state'].replace('_', ' ')} after {c['tries']} tries; " + "; ".join(c.get("limit", []))))

    above = {(round(u, 6), round(y, 6)) for u, y in reached_above}

    def on_edge(k):
        return any(n["ok"] for n in near(k)) or (round(k[0], 6), round(k[1], 6)) in above

    def neighbour_seeds(k):
        return [c["q_push"] for c in near(k) if c["ok"] and c.get("q_push")]

    for k in sorted(cells, key=lambda k: (abs(k[1]), k[0])):
        attempt(k, quick_tries, (neighbour_seeds(k)[:2] + list(ss.seed_names(rig)) + list(start_seeds))[:5], TORSO_SPARES[:1], "all")
    done = set()
    while True:
        edge = [k for k, c in cells.items() if c["state"] == "not_found" and k not in done and on_edge(k)]
        if not edge:
            break
        for k in sorted(edge, key=lambda k: (abs(k[1]), k[0])):
            done.add(k)
            attempt(k, edge_tries, neighbour_seeds(k)[:3] + list(extra_seeds) + list(start_seeds),
                    TORSO_SPARES[:1], "edge")
    for k, c in cells.items():
        c["edge"] = c["state"] == "not_found" and on_edge(k)
    return [cells[k] for k in sorted(cells)]


def with_edges_reached(levels: list[dict], depth: float = STROKE["depth"]) -> list[dict]:
    """The same levels with every edge cell (not found, next to a reached one) counted as reached: the upper
    bound of what the search may have missed."""
    out = []
    for lv in levels:
        cells = []
        for c in lv["cells"]:
            if not c["ok"] and c.get("edge"):
                ref = next(x for l2 in levels for x in l2["cells"] if x["ok"])       # the run of a stroke and its width
                c = dict(c, ok=True, u0=c["end_u"] - (ref["u1"] - ref["u0"]), u1=c["end_u"], half=ref["half"],
                         lip_h=lv["surface_h"] - depth)
            cells.append(c)
        out.append(dict(lv, cells=cells))
    return out


def remainder_3d(levels: list[dict], inner: float, length: float, width: float, repose_deg: float, mirror: bool = True,
                 n: int = 120) -> dict:
    """What stays in the bin after digging at the given levels (each dict(cells=zone() cells)): over a grid of the
    bin's floor the product ends no higher than the lip height of a reached strip plus the angle of repose times
    the distance to that strip, and never above the rim. With mirror the strips also count at -y (the robot is
    symmetric). Returns the height field (u, y, z) and its share of the bin's inside volume."""
    u = (np.arange(n) + 0.5) * length / n
    y = (np.arange(n) + 0.5) * width / n - width / 2
    U, Y = np.meshgrid(u, y, indexing="ij")
    Z = np.full_like(U, inner)
    t = np.tan(np.radians(repose_deg))
    for lv in levels:
        for c in lv["cells"]:
            if not c["ok"]:
                continue
            for sgn in ((1.0, -1.0) if mirror else (1.0,)):
                du = np.maximum(0.0, np.maximum(c["u0"] - U, U - c["u1"]))
                dy = np.maximum(0.0, np.abs(Y - sgn * c["entry_y"]) - c["half"])
                Z = np.minimum(Z, c["lip_h"] + t * np.hypot(du, dy))
    return dict(u=u, y=y, z=Z, share=float(Z.mean() / inner))


def limit_of(refusal: str) -> str:
    """The short reason in a refusal text: its stage, limit and the pairs or caps named."""
    import re
    head = refusal.split(":")[0]
    held = re.findall(r"(torso tilt [\d.]+ deg|waist shift \d+ mm|com [\d.]+ m|joint \w+ at its limit|coupled joint limit|"
                      r"(?:env|self|wrist|food|adapter|scoops|plane) -?\d+ mm \([^)]*\))", refusal)
    m = re.match(r"[^:]*: (\w+) (-?[\d.e-]+) \(needs ([\d.e-]+)\) ([^\[;]*)", refusal)
    if m and m.group(1) != "ik":
        return f"{head}: {m.group(1)} {float(m.group(2)) * 1e3:.0f} mm, needs {float(m.group(3)) * 1e3:.0f} ({m.group(4).strip()})" \
            if m.group(1) in ("env", "self", "wrist", "food", "adapter", "scoops", "plane") else f"{head}: {m.group(1)} {m.group(2)} (cap {m.group(3)})"
    return f"{head}: " + ("; ".join(dict.fromkeys(held)) or "reach")


def common_limits(case: dict, n: int = 3) -> list[str]:
    """The most frequent limits among the refusals one level step below the deepest chain."""
    from collections import Counter
    c = Counter(limit_of(r["refusal"]).split(": ", 1)[1].split(" (")[0] + (
        " (" + limit_of(r["refusal"]).split(" (", 1)[1] if " (" in limit_of(r["refusal"]) else "")
        for r in case.get("next_step_down", []))
    return [f"{k} x{v}" for k, v in c.most_common(n)]


def lean_postures(rig, lean_deg: float, crouch: float, n: int = 9) -> list[dict]:
    """Torso postures (joints 1 to 3, all about the chassis' y axis) that lean the chest `lean_deg` forward with
    the waist joint `crouch` m lower than upright. Two conditions on three joints leave a family: it is sampled
    over joint 1 and only members inside the joint limits are returned."""
    import ik
    import mujoco
    m = rig.model
    j = [m.joint(nm) for nm in ik.BODY[:3]]
    # link lengths from the model: joint 1 to joint 2 and joint 2 to joint 3
    l1 = float(np.linalg.norm(m.body_pos[j[1].bodyid[0]]))
    l2 = float(np.linalg.norm(m.body_pos[j[2].bodyid[0]]))
    lo, hi = ik.bounds(m, ik.BODY[:3])
    out = []
    for q1 in np.linspace(lo[0], hi[0], 400):
        c = (l1 + l2 - crouch - l1 * np.cos(q1)) / l2
        if abs(c) > 1:
            continue
        for sgn in (1.0, -1.0):
            q2 = sgn * np.arccos(c) - q1
            q3 = np.radians(lean_deg) - q1 - q2
            q = np.array([q1, q2, q3])
            if np.all(q >= lo) and np.all(q <= hi):
                out.append(dict(zip(ik.BODY[:3], map(float, q))))
    return out[:: max(1, len(out) // n)]


def lean_seeds(rig, leans_deg, crouches=(0.05, 0.20)) -> list[dict]:
    """Starting postures with the torso leaning: for each lean and crouch the member of lean_postures() with the
    least waist shift, arms as the stored dig seed."""
    import scoop_skill as ss
    tag = "48" if rig.bin_height_in > 40 else "30"
    arm = {k: v for k, v in ss.seed_q(f"dig{tag}_p-30").items() if "arm" in k}
    base = dict(base_x=0.0, base_y=0.0, base_yaw=0.0)
    out = []
    for lean in leans_deg:
        for crouch in crouches:
            best = None
            for torso in lean_postures(rig, lean, crouch, n=40):
                rig.set({**{n: 0.0 for n in ss.ik.BODY + ss.ik.HEAD}, **arm, **torso, **base})
                if rig.chk.coupled_violation() > 0:
                    continue
                shift = rig.chk.torso_state()[1]
                if best is None or shift < best[0]:
                    best = (shift, torso)
            if best:
                out.append({**arm, **best[1]})
    return out


def com_check(rig, lean_deg: float, crouch: float, load_kg: float = 0.0) -> list[dict]:
    """Forward centre of mass of the model in a leaning posture (see lean_postures), with the arms in the reset
    pose and stretched forward as in a dig (the skill's seeds): one row per torso posture and arm posture."""
    import ik
    import scoop_skill as ss
    base = dict(base_x=0.0, base_y=0.0, base_yaw=0.0)
    tag = "48" if rig.bin_height_in > 40 else "30"
    arms = {"reset": ik.RESET_POSE, "dig": {k: v for k, v in ss.seed_q(f"dig{tag}_p-30").items() if "arm" in k},
            "carry": {k: v for k, v in ss.seed_q("carry").items() if "arm" in k}}
    rows = []
    for torso in lean_postures(rig, lean_deg, crouch):
        for name, arm in arms.items():
            q = {**{n: 0.0 for n in ik.BODY + ik.HEAD}, **arm, **torso, **base}
            rig.set(q)
            c = rig.com(load_kg)
            tilt, shift = rig.chk.torso_state()
            tau = rig.gravity_torque(load_kg)
            rig.set(q)
            rows.append(dict(arms=name, torso=[round(torso[n], 3) for n in ik.BODY[:3]], com_forward=c["forward"],
                             com_height=c["height"], mass=c["mass"], tilt_deg=float(np.degrees(tilt)), waist_shift=shift,
                             coupled_ok=bool(rig.chk.coupled_violation() <= 1e-3),
                             torso_torque=[round(tau[n], 1) for n in ik.BODY[:3]]))
    return rows


# ---- command line --------------------------------------------------------------------------------------------------
def _run(a) -> None:
    import g2_model
    import scoop_skill as ss
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sb = g2_model.SOURCE_BIN
    size = (sb["d"], sb["w"]) if a.swap else (sb["w"], sb["d"])        # (along x toward the far wall, along y)
    rules = replace(ss.RULES, **{k: v for k, v in dict(tilt_deg=a.tilt_deg, shift=a.shift, wrist=a.wrist, food=a.food,
                                                       com_forward=a.com_forward, load_kg=a.load_kg).items()
                                 if v is not None})
    for cw in [float(v) for v in a.cutouts.split(",")]:
        name = a.name or "_".join(filter(None, [
            "far%g" % size[0], "cut%g" % cw, a.arms, a.tag]))
        log_lines = []

        def log(s):
            print(s, flush=True)
            log_lines.append(s)

        log(f"case {name}: bin {size[0]:g} in toward the far wall x {size[1]:g} in across, cutout {cw:g} in, arms {a.arms}")
        rig = ss.Rig(bin_size_in=size, cutout=dict(w=cw, side=a.cutout_side), rules=rules, bin_bottom_in=a.bin_bottom_in)
        if a.lean_seeds:
            rig.extra_seeds = lean_seeds(rig, [float(v) for v in a.lean_seeds.split(",")])
            log(f"  {len(rig.extra_seeds)} leaning seeds added")
        cands = candidates([float(v) for v in a.entry.split(",")], [float(v) for v in a.end_u.split(",")])
        res = search(rig, a.arms, cands, [float(v) for v in a.exit.split(",")], a.step, a.all_levels, log, a.entry_y,
                     None if a.standoffs is None else tuple(float(v) for v in a.standoffs.split(",")), a.thorough)
        res.update(name=name, tool=g2_model.TOOL, bin_size_in=list(size), cutout_w_in=cw, cutout_side=a.cutout_side,
                   rules=asdict(rules), tag=a.tag)
        d = res.get("deepest")
        log(f"  => " + (f"deepest loaded dig: surface {d['surface_below_rim'] * 1e3:.0f} mm below the rim, lip "
                        f"{d['lip_below_rim'] * 1e3:.0f} mm below the rim = {d['lip_above_floor'] * 1e3:.0f} mm above the "
                        f"floor; stays {d['level_share']:.0%} as a level layer, {min(d['share'].values()):.0%} to "
                        f"{max(d['share'].values()):.0%} with slopes" if d else "no loaded chain at any level"))
        (out / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
        (out / f"{name}.log").write_text("\n".join(log_lines) + "\n")


def _peel(a) -> None:
    import g2_model
    import scoop_skill as ss
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sb = g2_model.SOURCE_BIN
    size = (sb["d"], sb["w"]) if a.swap else (sb["w"], sb["d"])
    rules = replace(ss.RULES, **{k: v for k, v in dict(tilt_deg=a.tilt_deg, shift=a.shift, com_forward=a.com_forward,
                                                       load_kg=a.load_kg, wrist=a.wrist, food=a.food).items()
                                 if v is not None})
    name = "_".join(filter(None, ["peel", "far%g" % size[0], "cut%g" % a.width, a.arms, a.tag]))
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    def make_rig(sill_z: float):
        rig = ss.Rig(bin_size_in=size, cutout=dict(w=a.width, side="w", sill=sill_z / g2_model.IN), rules=rules,
                     bin_bottom_in=a.bin_bottom_in)
        if a.lean_seeds:
            rig.extra_seeds = lean_seeds(rig, [float(v) for v in a.lean_seeds.split(",")])
        return rig

    start = g2_model.BIN_CUTOUT["sill"] * g2_model.IN
    probe = make_rig(start)
    log(f"case {name}: cutout {a.width:g} in, arms {a.arms}")
    cands = candidates([float(v) for v in a.entry.split(",")], [float(v) for v in a.end_u.split(",")])
    res = peel(make_rig, start, probe.wc["bin_floor_z"], probe.wc["bin_rim_z"],
               [float(v) for v in a.offsets.split(",")], a.level_step, log, arms=a.arms, cands=cands,
               exit_pitches=[float(v) for v in a.exit.split(",")], thorough=a.thorough)
    for s in res["schedule"]:
        log(f"  sill at {s['sill_h'] * 1e3:.0f} mm above the bottom covers surfaces {s['from_surface_h'] * 1e3:.0f} to "
            f"{s['to_surface_h'] * 1e3:.0f} mm (lip down to {s['lowest_lip_h'] * 1e3:.0f})")
    res.update(name=name, tool=g2_model.TOOL, bin_size_in=list(size), cutout_w_in=a.width, rules=asdict(rules),
               inner_length=probe.wc["bin_x"][1] - probe.wc["bin_x"][0])
    (out / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    (out / f"{name}.log").write_text("\n".join(lines) + "\n")


def _zone(a) -> None:
    import g2_model
    import scoop_skill as ss
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sb = g2_model.SOURCE_BIN
    size = (sb["d"], sb["w"]) if a.swap else (sb["w"], sb["d"])
    rules = replace(ss.RULES, **{k: v for k, v in dict(tilt_deg=a.tilt_deg, shift=a.shift, com_forward=a.com_forward,
                                                       load_kg=a.load_kg, wrist=a.wrist, food=a.food).items()
                                 if v is not None})
    name = "_".join(filter(None, ["zone", "far%g" % size[0], "cut%g" % a.width, a.arms, a.tag]))
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    log(f"case {name}")
    start = g2_model.BIN_CUTOUT["sill"] * g2_model.IN
    levels = []
    for h in [float(v) for v in a.levels.split(",")]:
        probe_floor = (g2_model.SOURCE_BIN["wall"] if a.bin_bottom_in is None else a.bin_bottom_in) * g2_model.IN
        sill = min(start, probe_floor + h + a.sill_above)
        rig = ss.Rig(bin_size_in=size, cutout=dict(w=a.width, side="w", sill=sill / g2_model.IN), rules=rules,
                     bin_bottom_in=a.bin_bottom_in)
        if a.lean_seeds:
            rig.extra_seeds = lean_seeds(rig, [float(v) for v in a.lean_seeds.split(",")])
        wc = rig.wc
        inner, length, width = wc["bin_rim_z"] - wc["bin_floor_z"], wc["bin_x"][1] - wc["bin_x"][0], wc["bin_y"][1] - wc["bin_y"][0]
        end_us = [round(float(v), 3) for v in np.arange(a.u_first, length - rules.wall_margin + 1e-9, a.u_step)]
        ys = [round(float(v), 3) for v in np.arange(0.0, width / 2, a.y_step)]
        log(f"  surface {h * 1e3:.0f} mm above the bottom, sill {(sill - wc['bin_floor_z']) * 1e3:.0f} mm above the bottom")
        extra = random_seeds(rig, rng_seed=a.rng_seed) + list(rig.extra_seeds)
        above = [c["q_push"] for c in levels[-1]["cells"] if c["ok"]][:6] if levels else []
        levels.append(dict(surface_h=h, sill_h=sill - wc["bin_floor_z"], cells=zone(
            rig, h, end_us, ys, a.arms, log, a.idle, None, a.quick_tries, a.edge_tries, extra, above,
            [(c["end_u"], c["entry_y"]) for c in levels[-1]["cells"] if c["ok"]] if levels else ())))
    res = dict(name=name, tool=g2_model.TOOL, bin_size_in=list(size), cutout_w_in=a.width, arms=a.arms, rules=asdict(rules),
               idle=a.idle, sill_above=a.sill_above, lean_seeds=a.lean_seeds, quick_tries=a.quick_tries,
               edge_tries=a.edge_tries, rng_seed=a.rng_seed, u_step=a.u_step, y_step=a.y_step,
               inner_height=inner, inner_length=length, inner_width=width, levels=levels,
               share={f"{r:g}": remainder_3d(levels, inner, length, width, r)["share"] for r in REPOSE_DEG},
               share_if_edges_reached={f"{r:g}": remainder_3d(with_edges_reached(levels), inner, length, width, r)["share"]
                                       for r in REPOSE_DEG})
    n_edge = sum(c.get("edge", False) for lv in levels for c in lv["cells"])
    log("  stays in the bin after these levels: " + ", ".join(f"{v:.1%} at repose {k} deg" for k, v in res["share"].items())
        + f"; if the {n_edge} edge cells not found were reached: "
        + ", ".join(f"{v:.1%}" for v in res["share_if_edges_reached"].values()))
    (out / f"{name}.json").write_text(json.dumps(res, indent=1, default=float))
    (out / f"{name}.log").write_text("\n".join(lines) + "\n")


def combine(cases: list[dict], name: str) -> dict:
    """One zone case out of several of the same bin (other arms, more levels): all their levels together, and
    what stays when every reached strip of every one counts."""
    first = cases[0]
    for c in cases[1:]:
        if [c[k] for k in ("bin_size_in", "inner_height", "inner_length", "inner_width")] != \
                [first[k] for k in ("bin_size_in", "inner_height", "inner_length", "inner_width")]:
            raise ValueError(f"{c['name']} is not the same bin as {first['name']}")
        if c["cutout_w_in"] != first["cutout_w_in"] or c["rules"] != first["rules"]:
            raise ValueError(f"{c['name']} has another opening or other rules than {first['name']}")
    levels = [lv for c in cases for lv in c["levels"]]
    out = dict(first, name=name, levels=sorted(levels, key=lambda lv: -lv["surface_h"]), combined=[c["name"] for c in cases],
               arms="+".join(dict.fromkeys(c["arms"] for c in cases)))
    dims = (first["inner_height"], first["inner_length"], first["inner_width"])
    out["share"] = {f"{r:g}": remainder_3d(levels, *dims, r)["share"] for r in REPOSE_DEG}
    out["share_if_edges_reached"] = {f"{r:g}": remainder_3d(with_edges_reached(levels), *dims, r)["share"] for r in REPOSE_DEG}
    return out


def plot_zone(case: dict, path: Path, repose_deg: float = REPOSE_DEG[0]) -> None:
    """Plan view of what stays (height above the bin bottom) and the side view along the bin's centre line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    H, L, W = case["inner_height"], case["inner_length"], case["inner_width"]
    rem = remainder_3d(case["levels"], H, L, W, repose_deg)
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 5.2))
    im = a0.pcolormesh(rem["u"], rem["y"], rem["z"].T * 1e3, cmap="YlOrRd", vmin=0, vmax=H * 1e3, shading="auto")
    fig.colorbar(im, ax=a0, label="product left, mm above the bin bottom")
    cols = [plt.cm.viridis(v) for v in np.linspace(0.0, 0.85, max(1, len(case["levels"])))]
    for lv, col in zip(case["levels"], cols):
        for c in lv["cells"]:
            for sgn in (1, -1):
                if c["ok"]:
                    a0.add_patch(plt.Rectangle((c["u0"], sgn * c["entry_y"] - c["half"]), c["u1"] - c["u0"], 2 * c["half"],
                                               fill=False, ec=col, lw=0.8))
                elif c.get("edge"):
                    a0.plot(c["end_u"], sgn * c["entry_y"], marker="x", color=col, ms=5)
        a0.plot([], [], color=col, label=f"reached at surface {lv['surface_h'] * 1e3:.0f} mm")
    half_open = case["cutout_w_in"] * 0.0254 / 2
    a0.plot([0, 0], [-half_open, half_open], color="w", lw=5)
    a0.plot([0, 0], [-half_open, half_open], color="k", lw=1, ls=":")
    a0.set_title(f"{case['name']}: stays {rem['share']:.0%} (repose {repose_deg:g} deg); x = push end not found, next to the zone", fontsize=8)
    a0.set_xlabel("from the inside of the near wall (m); robot on the left, cutout dotted")
    a0.set_ylabel("across the bin (m)")
    a0.set_aspect("equal")
    a0.legend(fontsize=7, loc="upper right")
    mid = rem["z"][:, len(rem["y"]) // 2]
    side = rem["z"].max(axis=1)
    a1.fill_between(rem["u"], 0, side, color="#f3c9a0", lw=0, label="left at the side walls and corners (highest across)")
    a1.fill_between(rem["u"], 0, mid, color="#e07a5f", lw=0, label="left on the centre line")
    a1.plot([0, 0, L, L], [H, 0, 0, H], color="k", lw=2.5)
    for lv, col in zip(case["levels"], cols):
        a1.plot([0, L], [lv["surface_h"]] * 2, color=col, lw=0.8, ls="--")
        a1.plot([-0.012, -0.012], [0, lv["sill_h"]], color=col, lw=3, alpha=0.6)
        ok = [c for c in lv["cells"] if c["ok"] and c["entry_y"] == 0]
        if ok:
            a1.plot([min(c["u0"] for c in ok), max(c["u1"] for c in ok)], [ok[0]["lip_h"]] * 2, color=col, lw=2.5)
    a1.set_title("side view: dashed = product surface dug at, thick = lip reach, bar at the left = sill for that level", fontsize=9)
    a1.set_xlabel("from the inside of the near wall (m)")
    a1.set_ylabel("above the bin bottom (m)")
    a1.set_aspect("equal")
    a1.set_xlim(-0.15, L + 0.05)
    a1.set_ylim(-0.03, H + 0.05)
    a1.legend(fontsize=7, loc="upper center")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _cases(folder: Path) -> list[dict]:
    return [c for c in (json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))) if "screen" in c]


def table(cases: list[dict]) -> str:
    mm = lambda v: f"{v * 1e3:.0f}"                                    # noqa: E731
    rows = ["| case | tool | far x across (in) | cutout (in) | arms | inside height (mm) | deepest surface below rim (mm) | "
            "lip below rim (mm) | lip below sill (mm) | lip above bin bottom (mm) | stays: level layer | stays: with slopes | stroke | "
            "what stops the next step down |", "|" + "---|" * 14]
    for c in cases:
        d = c.get("deepest")
        head = (f"| {c['name']} | {c['tool']} | {c['bin_size_in'][0]:g} x {c['bin_size_in'][1]:g} | {c['cutout_w_in']:g} | "
                f"{c['arms']} | {mm(c['inner_height'])} | ")
        if not d:
            rows.append(head + "none | | | | 100% | 100% | | " + "; ".join(common_limits(c)) + " |")
            continue
        sh = d["share"].values()
        rows.append(head + f"{mm(d['surface_below_rim'])} | {mm(d['lip_below_rim'])} | {'' if d.get('lip_below_sill') is None else mm(d['lip_below_sill'])} | {mm(d['lip_above_floor'])} | "
                    f"{d['level_share']:.0%} | {min(sh):.0%} to {max(sh):.0%} | entry {d['cand']['entry_pitch_deg']:g}, exit "
                    f"{d['exit_pitch_deg']:g}, push ends {mm(d['cand']['end_u'])} from the near wall, chassis "
                    f"{mm(d['standoff'])} | " + "; ".join(common_limits(c)) + " |")
    return "\n".join(rows) + "\n"


def zone_table(cases: list[dict]) -> str:
    """One row per zone case: what stays with slopes (and if the edge cells not found were reached), and per level
    the reach (far push end, sideways offset) and the number of cells reached / not found on the edge / not found
    elsewhere / not tried."""
    rep_ = " / ".join(f"{r:g}" for r in REPOSE_DEG)
    rows = [f"| case | far x across (in) | opening (in) | arms | limits | stays (repose {rep_} deg) | if the edge cells were "
            "reached | tries per cell (all / edge) | per level: surface mm -> lip mm, push end reached m, sideways offset m, "
            "cells reached / edge not found / other not found / not tried |", "|" + "---|" * 9]
    for c in cases:
        R = c["rules"]
        lim = f"COM {R['com_forward']:g} m, tilt {R['tilt_deg']:g}" if R.get("com_forward") is not None else \
            f"tilt {R['tilt_deg']:g} deg, shift {R['shift'] * 1e3:.0f} mm"
        per = []
        for lv in c["levels"]:
            ok = [x for x in lv["cells"] if x["ok"]]
            n = [len(ok), sum(x.get("edge", False) for x in lv["cells"]),
                 sum(x.get("state") == "not_found" and not x.get("edge") for x in lv["cells"]),
                 sum(x.get("state") == "not_tried" for x in lv["cells"])]
            per.append(f"{lv['surface_h'] * 1e3:.0f} -> " + (
                f"{min(x['lip_h'] for x in ok) * 1e3:.0f}, {min(x['end_u'] for x in ok):.2f} to {max(x['end_u'] for x in ok):.2f}, "
                f"{min(x['entry_y'] for x in ok):+.2f} to {max(x['entry_y'] for x in ok):+.2f}" if ok else "none")
                + (f", {n[0]} / {n[1]} / {n[2]} / {n[3]}" if "quick_tries" in c else ""))
        pct = lambda d: " / ".join(f"{v:.1%}" for v in d.values())      # noqa: E731
        rows.append(f"| {c['name']} | {c['bin_size_in'][0]:g} x {c['bin_size_in'][1]:g} | {c['cutout_w_in']:g} | {c['arms']} | {lim} | "
                    f"{pct(c['share'])} | {pct(c['share_if_edges_reached']) if 'share_if_edges_reached' in c else 'old search'} | "
                    + (f"{c['quick_tries']} / {c['quick_tries'] + c['edge_tries']}" if "quick_tries" in c else "1 seed") + " | "
                    + "; ".join(per) + " |")
    return "\n".join(rows) + "\n"


def peel_table(cases: list[dict]) -> str:
    """One row per level of each peel case: the highest sill tried that gives a chain."""
    rows = ["| case | surface above the bottom (mm) | below the rim (mm) | highest sill with a chain (mm above the bottom) | "
            "lip to (mm) | stroke | if none: what stops it |", "|" + "---|" * 7]
    for c in cases:
        for r in c["rows"]:
            if r["sill_h"] is None:
                why = "; ".join(dict.fromkeys(limit_of(x["refusal"]) for t in r["tried"] for x in t["refusals"][-2:]))
                rows.append(f"| {c['name']} | {r['surface_h'] * 1e3:.0f} | {r['below_rim'] * 1e3:.0f} | none | | | {why} |")
            else:
                rows.append(f"| {c['name']} | {r['surface_h'] * 1e3:.0f} | {r['below_rim'] * 1e3:.0f} | {r['sill_h'] * 1e3:.0f} | "
                            f"{r['lip_h'] * 1e3:.0f} | entry {r['cand']['entry_pitch_deg']:g}, exit {r['exit_pitch_deg']:g}, push ends "
                            f"{r['cand']['end_u']:g} m, chassis {r['standoff'] * 1e3:.0f} mm | |")
    return "\n".join(rows) + "\n"


def plot(cases: list[dict], path: Path, repose_deg: float = REPOSE_DEG[0]) -> None:
    """Side view of the bin per case: the lip paths of the chains found, the layer that can be taken and the
    estimate of what stays."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(cases)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 5.4 * rows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.axis("off")
    for ax, c in zip(axes.flat, cases):
        H, L = c["inner_height"], c["inner_length"]
        sill = c["cutout"]["sill_z"] - c["bin_floor_z"] if c.get("cutout") and c["cutout"]["side"] == "w" else None
        ax.plot([0, 0, L, L], [sill if sill is not None else H, 0, 0, H], color="k", lw=2.5)
        if sill is not None:
            ax.plot([0, 0], [sill, H], color="k", lw=1.2, ls=":")
            ax.text(-0.02, sill, "sill", ha="right", va="center", fontsize=8)
        d = c.get("deepest")
        if d:
            rem = remaining(H, L, d["lip_above_floor"], d["u_min"], d["u_max"], repose_deg, sill)
            full = remaining(H, L, H, 0, L, repose_deg, sill)
            ax.fill_between(full["u"], rem["z"], full["z"], color="#9ad29a", lw=0, label="can be taken out (loaded chain)")
            ax.fill_between(rem["u"], 0, rem["z"], color="#e8a0a0", lw=0,
                            label=f"stays: {rem['share']:.0%} (repose {repose_deg:g} deg)")
            for b, ch in c["chains"].items():
                for s, col in (("r", "#1f4e9c"), ("l", "#7a9fd6")):
                    ax.plot([r[f"u_{s}"] for r in ch["path"]], [r[f"z_{s}"] for r in ch["path"]], color=col, lw=1.0,
                            marker=".", ms=3)
            ax.axhline(d["lip_above_floor"], color="#b03030", lw=0.8, ls="--")
            ax.text(L * 0.98, d["lip_above_floor"] + 0.015, f"lowest loaded lip: {d['lip_above_floor'] * 1e3:.0f} mm above "
                    f"the floor,\n{d['lip_below_rim'] * 1e3:.0f} mm below the rim", ha="right", va="bottom", fontsize=8)
        else:
            ax.fill_between([0, L], 0, [H, H], color="#e8a0a0", lw=0, label="stays: all (no loaded chain)")
        ax.annotate("robot", (-0.05, H * 0.5), (-0.30, H * 0.5), arrowprops=dict(arrowstyle="<-"), va="center", fontsize=9)
        ax.set_title(f"{c['name']}  ({c['tool']}, {c['arms']})", fontsize=10)
        ax.set_xlim(-0.35, L + 0.05)
        ax.set_ylim(-0.03, H + 0.25)
        ax.set_aspect("equal")
        ax.set_xlabel("from the inside of the near wall (m)")
        ax.set_ylabel("above the bin floor (m)")
        ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="search one or more cases; the workcell is read from the environment")
    r.add_argument("--out", default="out/scoop_map")
    r.add_argument("--cutouts", default="0", help="cutout widths in inches, comma separated (0 = no cutout)")
    r.add_argument("--cutout-side", default="w")
    r.add_argument("--bin-bottom-in", type=float, default=None,
                   help="inside bottom of the bin above the room floor (bin on a pallet); heights count from it")
    r.add_argument("--swap", action="store_true", help="turn the bin: BIN_D_IN toward the far wall, BIN_W_IN across")
    r.add_argument("--arms", default="both", choices=("both", "right", "left"))
    r.add_argument("--entry", default=",".join(f"{v:g}" for v in ENTRY_PITCHES))
    r.add_argument("--exit", default=",".join(f"{v:g}" for v in EXIT_PITCHES))
    r.add_argument("--end-u", default=",".join(f"{v:g}" for v in END_U))
    r.add_argument("--entry-y", type=float, default=0.0)
    r.add_argument("--standoffs", default=None)
    r.add_argument("--step", type=float, default=LEVEL_STEP)
    r.add_argument("--all-levels", action="store_true")
    r.add_argument("--tilt-deg", type=float, default=None, help="torso tilt cap (default: ik.py's)")
    r.add_argument("--shift", type=float, default=None, help="waist shift cap, m")
    r.add_argument("--wrist", type=float, default=None, help="arm links above the product surface, m")
    r.add_argument("--food", type=float, default=None, help="camera above the product surface, m")
    r.add_argument("--com-forward", type=float, default=None,
                   help="cap on the centre of mass ahead of the wheel-base centre, m (set --tilt-deg and --shift too)")
    r.add_argument("--load-kg", type=float, default=None, help="product in each scoop, for the centre of mass")
    r.add_argument("--lean-seeds", default=None, help="torso leans (deg) to add as starting postures, comma separated")
    r.add_argument("--thorough", action="store_true", help="build each chain from every seed, not only the first")
    r.add_argument("--tag", default="", help="added to the case name")
    r.add_argument("--name", default=None)
    p = sub.add_parser("peel", help="the sill is lowered by hand as the bin empties: highest workable sill per level")
    p.add_argument("--out", default="out/scoop_map")
    p.add_argument("--width", type=float, required=True, help="cutout width, in")
    p.add_argument("--offsets", default="0.15,0.10,0.05,0", help="sill above the product surface, m, tried largest first")
    p.add_argument("--level-step", type=float, default=0.10)
    p.add_argument("--bin-bottom-in", type=float, default=None)
    p.add_argument("--swap", action="store_true")
    p.add_argument("--arms", default="both", choices=("both", "right", "left"))
    p.add_argument("--entry", default="-30,-40")
    p.add_argument("--exit", default="-20,-30")
    p.add_argument("--end-u", default="0.45,0.55,0.65")
    p.add_argument("--tilt-deg", type=float, default=None)
    p.add_argument("--shift", type=float, default=None)
    p.add_argument("--com-forward", type=float, default=None)
    p.add_argument("--load-kg", type=float, default=None)
    p.add_argument("--lean-seeds", default=None)
    p.add_argument("--wrist", type=float, default=None, help="arm links above the product surface, m")
    p.add_argument("--food", type=float, default=None, help="camera above the product surface, m")
    p.add_argument("--thorough", action="store_true")
    p.add_argument("--tag", default="")
    z = sub.add_parser("zone", help="where in the bin a loaded chain exists, per level, with the sill following the product")
    z.add_argument("--out", default="out/scoop_map")
    z.add_argument("--width", type=float, required=True, help="cutout width, in")
    z.add_argument("--levels", required=True, help="product surfaces above the bin bottom, m, comma separated")
    z.add_argument("--sill-above", type=float, default=0.10, help="sill above the product surface, m")
    z.add_argument("--u-first", type=float, default=0.36)
    z.add_argument("--u-step", type=float, default=0.10)
    z.add_argument("--y-step", type=float, default=0.06)
    for arg, kw in (("--bin-bottom-in", dict(type=float)), ("--arms", dict(default="both")), ("--tilt-deg", dict(type=float)), ("--shift", dict(type=float)),
                    ("--com-forward", dict(type=float)), ("--load-kg", dict(type=float)), ("--lean-seeds", dict()),
                    ("--wrist", dict(type=float)), ("--food", dict(type=float)), ("--tag", dict(default=""))):
        z.add_argument(arg, **{"default": None, **kw})
    z.add_argument("--swap", action="store_true")
    z.add_argument("--quick-tries", type=int, default=QUICK_TRIES, help="starts tried for every cell")
    z.add_argument("--edge-tries", type=int, default=EDGE_TRIES, help="more starts for a cell next to a reached one")
    z.add_argument("--rng-seed", type=int, default=0, help="for the random starting postures")
    z.add_argument("--idle", default="above", choices=("above", "tucked"), help="one arm: where the other arm is")

    cb = sub.add_parser("combine", help="join zone case files of one bin into one case (their strips all count)")
    cb.add_argument("name", help="name of the new case; written beside the first file as zone_<name>.json")
    cb.add_argument("files", nargs="+")
    c = sub.add_parser("com", help="forward centre of mass of the model in a leaning posture")
    c.add_argument("--lean-deg", type=float, required=True)
    c.add_argument("--crouch", type=float, required=True, help="m the waist joint is below upright")
    c.add_argument("--load-kg", type=float, default=0.0)
    for name in ("table", "plot"):
        p = sub.add_parser(name)
        p.add_argument("folder")
        p.add_argument("--only", default=None, help="case names, comma separated")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return _run(a)
    if a.cmd == "peel":
        return _peel(a)
    if a.cmd == "zone":
        return _zone(a)
    if a.cmd == "combine":
        res = combine([json.loads(Path(f).read_text()) for f in a.files], f"zone_{a.name}")
        Path(a.files[0]).with_name(f"zone_{a.name}.json").write_text(json.dumps(res, indent=1, default=float))
        print(res["name"], res["share"])
        return
    if a.cmd == "com":
        import scoop_skill as ss
        rig = ss.Rig()
        rig.set({**{n: 0.0 for n in ss.ik.BODY + ss.ik.HEAD}, **ss.ik.RESET_POSE, "base_x": 0.0, "base_y": 0.0, "base_yaw": 0.0})
        up = rig.com(a.load_kg)
        print(f"upright, arms in the reset pose: centre of mass {up['forward']:+.3f} m ahead of the wheel-base centre, "
              f"{up['height']:.3f} m high, {up['mass']:.1f} kg")
        print("arms   torso joints 1-3 (rad)        com forward (m)  height  tilt  waist shift  coupled ok  torso torque (N m)")
        for r in com_check(rig, a.lean_deg, a.crouch, a.load_kg):
            print(f"{r['arms']:6s} {str(r['torso']):28s} {r['com_forward']:+.3f}           {r['com_height']:.3f}   "
                  f"{r['tilt_deg']:4.1f}  {r['waist_shift']:.3f}        {r['coupled_ok']!s:5s}       {r['torso_torque']}")
        return
    folder = Path(a.folder)
    if a.cmd == "plot":
        for p in sorted(folder.glob("zone_*.json")):
            plot_zone(json.loads(p.read_text()), p.with_suffix(".png"))
            print(p.with_suffix(".png"))
    if a.cmd == "table":
        for pat, fn, out in (("zone_*.json", zone_table, "zone_table.md"), ("peel_*.json", peel_table, "peel_table.md")):
            found = [json.loads(p.read_text()) for p in sorted(folder.glob(pat))]
            if found:
                (folder / out).write_text(fn(found))
                print(fn(found))
    cases = [c for c in _cases(folder) if a.only is None or c["name"] in a.only.split(",")]
    if not cases:
        return
    if a.cmd == "table":
        (folder / "table.md").write_text(table(cases))
        print(table(cases))
    else:
        plot(cases, folder / "side_view.png")
        print(folder / "side_view.png")


if __name__ == "__main__":
    main()
