"""One hash over a whole plan file: its waypoints, the bounds of its moves, the workcell and layout it was made
for, and everything else in it (all of it is read by the runner's gates or shown to the operator).

The planner writes it into the plan (sync.plan_sha256), replay.py into its report, and the scoop runner checks
both: a plan edited afterwards in any field, or the replay of another plan under the same file name, is refused.
Standard library only (it ships with the runner).
"""
from __future__ import annotations

import hashlib
import json


def plan_hash(doc: dict) -> str:
    """sha256 of the plan document without the hash itself (sync.plan_sha256)."""
    core = dict(doc)
    if isinstance(core.get("sync"), dict):
        core["sync"] = {k: v for k, v in core["sync"].items() if k != "plan_sha256"}
    return hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
