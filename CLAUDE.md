# G2 Project: AgiBot G2 cup-carry-pour POC

A bimanual cup-carry-pour plan for the AgiBot G2 (crs arms, two Omnipicker grippers) on its mobile base, made and checked in MuJoCo, to be replayed on the real robot with AgiBot GDK. It has not run on the robot yet; only a read-only check has (`REPORT_2026-11-23.md`). `README.md` has the task, the results and the commands.

## Design settings: read first

Before any work on the scoop, cameras, workcell model, postures or planner, read `~/Github/G2_Project/DESIGN_SETTINGS.md` and the drawings it lists in `~/Github/G2_Project/design/`. It holds the task, the workcell dimensions with their basis, what is above the hopper, the design principles, the decisions and what is still to be measured. When Jason changes one of these, update that file. Both are local only (this repo is public): use these absolute paths from a worktree, and never commit, upload or quote them in a PR.

## Layout

| Path | In git | What |
|---|---|---|
| `sim/` | yes | Model build (`g2_model.py`), IK and clearance checks (`ik.py`, `coupled_constraints.yaml`), planner (`plan_bimanual.py`), physics replay (`replay.py`), video and viewer |
| `sim/gdk/` | yes | Real-robot runners (`run_poc_gdk.py` for the Omnipicker plan, `run_scoop_gdk.py` for scoop plans), read-only and chassis probes, their tests (fake robot) |
| `sim/out/` | two files | `bimanual_plan.json` (the plan the robot runs) and its replay report; everything else there is ignored |
| `sim/legacy_single_arm/` | yes | The earlier single-arm plan, superseded |
| `docs/` | yes | Plan notes and handoffs (Chinese) |
| `G2/cad/` | no | 3D parts: `broccoli_scoop/` (Rev A to C, verify harness, client packages), `omnipicker/` (gripper reference geometry), `_tools/` (CAD Python env, memory watchdog) |
| `G2/G2_omnipicker/`, `G2/genie_robot_description/` | no | Genie Sim robot assets, read-only |
| `sim/official/` | no | Pinned official robot model, cloned by `g2_model.py`, read-only |
| `.aws-geniesim/` | no | Keys and runbook for the AWS Genie Sim box; never print or copy them |
| `DESIGN_SETTINGS.md`, `design/` | no | Design settings and source drawings, local only (see above) |
| `*.docx`, `*.pdf`, `REPORT_*.md`, `quiz/` at the root | no | Business documents, the on-robot check report, a quiz; read-only |

`.gitignore` is an allowlist: a new top-level file or folder stays ignored until it gets a `!/name` line.

## Checks

Run the ones your change touches before you say it works. From `sim/`:

```sh
.venv/bin/python -m pytest -q gdk                            # GDK runner and probes against a fake robot
PLAN_OUT=check_plan.json .venv/bin/python plan_bimanual.py   # must print "ALL_OK True"
PLAN_FILE=check_plan.json .venv/bin/python replay.py         # must print "REPLAY_OK True"; also writes a video
.venv/bin/python check_workcell_model.py                     # workcell options (hopper bail, jib); "WORKCELL_MODEL_OK True"
```

Without `PLAN_OUT` the planner overwrites the tracked `out/bimanual_plan.json`. Commit a new plan only when the change is meant to change the plan, and replay that plan too.

## Worktrees

A fresh git worktree has no `sim/.venv` and no `sim/official`. Link the main checkout's from the worktree root (both links are git-ignored):

```sh
ln -s ~/Github/G2_Project/sim/.venv sim/.venv && ln -s ~/Github/G2_Project/sim/official sim/official
```

## 3D work

All 3D modeling and 3D checking is done by Fable 5.2 agents (Jason, 2026-12-21): CAD parts, meshes, renders, fit and interference checks, and shape changes in the MuJoCo model.

- Python: `G2/cad/_tools/cadenv/bin/python` (CadQuery/OCP, trimesh, VTK, SciPy, matplotlib).
- Memory: this Mac has 24 GB, and parallel CAD jobs crashed it twice. The watchdog `G2/cad/_tools/memguard.sh [CAP_GB] [MAX_PROCS] [MIN_LEVEL] [SWAP_GROW_MB]` kills every CAD Python process (it counts only Python processes whose command line mentions `cadenv` or `G2/cad/`, this repo's `sim` Python running a scratchpad script, Python scripts run from `~/.cache/g2-chief`, and those whose working directory is under `G2/cad` or `~/.cache/g2-chief/verify`) when their summed footprint passes the cap, more than MAX_PROCS run, the kernel free-memory level drops below MIN_LEVEL %, memory pressure turns critical, or swap grows by more than SWAP_GROW_MB. G2 Chief keeps it running as `memguard.sh 8 5 15 3000`; outside G2 Chief, check `pgrep -f memguard.sh` and start it before heavy work (with no arguments the cap is 3 GB). Keep each process near 1.5 GB: one heavy process at a time, no multiprocessing pool above 2 workers, coarse meshes first, cap render size (VTK line-art views cost about 160 bytes per supersampled pixel; `VIEW_MAX_PX`). After an exit 137, read `G2/cad/_tools/memguard.log` before rerunning.
- Lengths in mm, angles in degrees, except the gripper angle `q` of `gripper_ref.py` (radians, 0 closed to −π/4 open). Gripper frame: `G2/cad/omnipicker/gripper_ref.py` (origin at the rear-face centre, +z to the fingertips, +y the wide finger, x along the pivot pins).
- Build every model from a script; STEP, STL and renders are its outputs. Each scoop revision has its own folder (Rev A is `final/`, then `revb/`, `revc/`). A change makes a new folder and never overwrites an earlier revision or a delivered package (`broccoli_scoop/deliver/` is the Rev B.2 client package, `revc/deliver/` the Rev C one).
- Client renders, drawings and animation: the newest pipeline is `broccoli_scoop/revc/deliver/scripts` (VTK offscreen, no Blender). It reads `../../out` and `../../../verify/cache` and writes to `../renders`, `../drawings`, `../animation`, `../cache` and `../model`, so copy it to `broccoli_scoop/<new rev>/deliver/scripts` with `<new rev>/out/` present and run it there. Never run it in place, and never run `broccoli_scoop/deliver/scripts`: both write into delivered packages. Client-facing material is in English.
- Checking a scoop revision against the gripper: `G2/cad/broccoli_scoop/verify/` (its README).
- Printing: Bambu Lab P2S, 256 × 256 × 256 mm build volume. A scoop body is printed in one piece (tilted, with supports); a flange adapter may be a separate bolted part. Split other parts only when they do not fit. Ordinary FDM materials (PLA, PETG, ABS/ASA). Fill one plate rather than many small jobs.
- Fasteners in stock: M4×12 pan head and M3×16 socket cap (100 sets each, with nut and washers), M8×16 and M6×30 hex bolts (20 sets each). Use these before a new size, and say so when a design needs another.

## Rules

- Never connect to or move the real robot: no `--execute` on any `sim/gdk` script (`run_poc_gdk.py` and `run_scoop_gdk.py` move the robot, `chassis_probe.py` the chassis), no `--check-joints` or probe run against the robot, no SSH to the G2. Dry runs and the fake-robot tests are fine. Real-robot runs are for Jason and the on-robot agent (`docs/AGENT_HANDOFF_G2_GDK.md`).
- The Omnipicker plan starts at the robot's reset pose. Scoop plans (Jason, 2026-12-24): a preparation plan from the reset pose to the carry posture (`plan_scoop.py --prep`, run once), then the cycle from CARRY to CARRY as one flowing motion (`plan_scoop.py --flow`; replay and fake robot only: `run_scoop_gdk.py` reads it in a dry run, streams it in the fake-robot tests and refuses `--execute` on it until the controller questions in `FLOW_QUESTIONS` are answered on the robot). Every plan keeps shoulder j2 < 0 (`ik.py` enforces it). Layout numbers come from drawing G1-LAY-001; the bin height, the bar above the hopper and the start pose are assumptions until measured (known ranges: `DESIGN_SETTINGS.md`).
- The AWS Genie Sim box costs money: ask Jason before starting, stopping or changing it.
- Code, comments and commit messages are in English; notes in `docs/` are in Chinese.
- Work on a feature branch. Never push to `main`, never force-push a branch someone else pushed. Merging a PR is allowed (Jason's standing permission, 2026-12-21) once a verifier passed; there is no CI.
- Commit subjects start with a type (`feat:`, `fix:`, `docs:`, `perf:`, ...). End commit messages with a `Co-Authored-By:` line for the model that wrote the change, e.g. `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
