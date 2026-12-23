"""One hash over what a plan makes the robot do: its waypoints and the bounds of its moves.

The planner writes it into the plan (sync.plan_sha256), replay.py into its report, and the scoop runner checks
both: a waypoint or a bound edited afterwards, or the replay of another plan under the same file name, is refused.
Standard library only (it ships with the runner).
"""
from __future__ import annotations

import hashlib
import json


def plan_hash(doc: dict) -> str:
    core = dict(
        tool=doc.get("expected_end_effector"), arm=doc.get("expected_arm"),
        waypoints=[[w.get("name"), w.get("kind", "arm"), w.get("joints"), w.get("relative_move"), w.get("combo_group"),
                    w.get("speed_scale"), bool(w.get("dig")), bool(w.get("loaded"))] for w in doc.get("waypoints", [])],
        moves=[[s.get("frm"), s.get("to"), s.get("sync")] for s in doc.get("segments", [])],
        start_pose_error=(doc.get("sync") or {}).get("start_pose_error"))
    return hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
