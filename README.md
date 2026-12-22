# AgiBot G2 bimanual cup-carry-pour POC (MuJoCo → GDK)

The official AgiBot G2 model (crs arms, two Omnipicker grippers) is simulated in MuJoCo on a mobile base. It does the following:

1. Drives to a source bin.
2. Cups a "handful" with both hands. The closed grippers are held side by side, so this is a demo posture with no real material.
3. Backs off, turns around while bringing the hands to the chest, and slides sideways to the hopper while raising them (the swerve base translates in any direction).
4. Pours with both hands.
5. Returns to the start.

The validated plan is then replayed on the real robot with AgiBot GDK. There is no camera, no ROS and no learning.

Demo video: see the GitHub Releases page.

## Layout

All layout numbers come from drawing G1-LAY-001: a 192 × 160 in room with the origin at the lower-left corner.

The following values are **assumptions** until they are measured on site:
- the bin height (30 in);
- no overhead frame above the hopper (`FRAME_SLAB_IN=0`);
- the robot's start pose.

## Results (`sim/out/bimanual_plan.json`)

| Check | Result |
|---|---|
| Plan | 43 waypoints, all checks pass (`all_ok`) |
| Clearance limits | ≥5 cm to the workcell, ≥2 cm self-clearance, AgiBot coupled-joint limits, torso tilt ≤10° |
| Physics replay | **42.8 s** cycle, 0 contacts, min 5.8 cm to the workcell, min 2.3 cm self-clearance, max tracking error 0.037 rad |
| Speeds (sim) | joints 0.5 rad/s; chassis 0.5 m/s, 1.0 rad/s, ramps 0.5 m/s², 1 rad/s² |
| Chassis | Every leg is a pure turn in place or a pure translation (`Pnc.relative_move`) |
| Arms during chassis motion | 8 of 9 chassis legs (turns included) move the arms at the same time; checked for every combination of chassis and arm progress, so relative timing does not matter. Only the scoop and the pour run with the chassis stopped |

The speeds are environment variables of `replay.py`, `view_demo.py` and `record_demo.py`:
`MAX_JOINT_SPEED`, `BODY_JOINT_SPEED`, `BASE_LIN_SPEED`, `BASE_YAW_SPEED`, `BASE_LIN_ACCEL`, `BASE_YAW_ACCEL`.
At 0.6 rad/s and above the simulated arms lag their path by more than 0.05 rad (fail).
The servo gains in the simulation are estimates, not AgiBot's controller, so these timings are not a real-robot measurement.

With the 62 in frame (`FRAME_SLAB_IN=1`), the bimanual pour **fails** the 5 cm clearance limit.

## What is above the hopper (model option, off by default)

The plan above assumes nothing overhead. `sim/g2_model.py` can add the two parts that hang over the hopper; `sim/ik.py` checks every robot part against them at the 5 cm workcell clearance, like any other workcell geometry. All sizes are estimates until measured.

| Variable | Default | Effect |
|---|---|---|
| `HOPPER_BAIL=1` | off | the bail: a thin band on edge across the drum, bent like a shallow roof, fixed outside the drum wall at both ends, with a lifting eye on the peak |
| `HOPPER_JIB=1` | off | the jib: a round post on the base top, an arm rising from it to above the drum centre, and the chain down to the bail's eye |
| `JIB_POST_CORNER` | `front_right` | corner of the base top the post stands on: `front_right` or `rear_right` (front is −y, right is +x) |
| `BAIL_CLEAR_IN`, `BAIL_END_CLEAR_IN` | 8, 2.5 | bail underside above the rim, at the drum centre and at both ends |
| `BAIL_BAND_IN`, `BAIL_THICK_IN`, `BAIL_SPAN_IN` | 2, 0.5, 44 | band height, plate thickness, length end to end (the drum is 39 in outside) |
| `BAIL_DIR_DEG` | 0 | direction of the band in plan (0 = along x) |
| `JIB_POST_DX_IN`, `JIB_POST_DY_IN` | 19, 15 | post axis from the drum centre: to the right, and to the front or rear |
| `JIB_POST_DIA_IN`, `JIB_POST_TOP_IN` | 2, 11 | post diameter, post top above the rim |
| `JIB_ARM_JOINT_IN`, `JIB_ARM_TIP_IN` | 3.5, 19 | arm centre line above the rim, at the post and over the drum centre |
| `JIB_ARM_H_IN`, `JIB_ARM_W_IN` | 3, 1.5 | arm section |
| `HOPPER_RIM_IN` | 50 | rim height; the bail and the jib follow it |
| `FRAME_SLAB_IN=1` | off | the older stand-in: a solid slab over the whole hopper base |

With the defaults the lifting eye tops out at 63 in and the jib arm at about 71 in above the floor. A plan made with either part on records the parameters under `layout.hopper_overhead_in`. `check_workcell_model.py` measures the built parts against the parameters and shows that an arm touching the bail or the jib is refused.

## Run

```bash
cd sim
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python plan_bimanual.py          # first run clones the official model; writes out/bimanual_plan.json
.venv/bin/python replay.py                 # physics replay + report
.venv/bin/mjpython view_demo.py            # interactive viewer (macOS needs mjpython)
.venv/bin/python record_demo.py            # 1080p60 video
DEMO_LANG=en .venv/bin/python record_demo.py   # same video, English-only overlay
.venv/bin/python -m pytest -q gdk          # GDK runner tests (fake robot)
.venv/bin/python check_workcell_model.py   # hopper bail and jib options; prints WORKCELL_MODEL_OK True
```

## Scoop tool instead of the Omnipicker (model only, no plan yet)

`sim/g2_model.py` builds the robot with another end effector when asked by environment variable. The default is the Omnipicker and is unchanged.

| Variable | Value | Effect |
|---|---|---|
| `G2_TOOL` | `omnipicker` (default) | both Omnipickers, as before |
| `G2_TOOL` | `reve_s100`, `reve_s125` (`<rev>_<size tag>`) | official arm-only model (`g2_<arm>_no_gripper.urdf.xacro`, fine collision) with a broccoli scoop on each arm flange: convex collision pieces, tool mass and the TCP sites `tcp_r` / `tcp_l` at the lip centre, read at build time from `G2/cad/broccoli_scoop/<rev>/out/<tag>/collision_proxy.json` |
| `G2_CAMERA` | `forearm` (only with a scoop) | adds the forearm camera and bracket envelopes of `G2/cad/camera_forearm/out/bracket` to both `arm_*_link5`, with their mass |
| `G2_CAD_DIR` | path | where `G2/cad` is, if not next to `sim/` |

`sim/ik.py` treats the scoop pieces as the hands. Pairs it checks with a scoop (the Omnipicker pairs are unchanged):

| Pair | Clearance |
|---|---|
| scoop to scoop | `HAND_CLEARANCE` |
| scoop and camera to body, head, chassis and the whole other arm | `SELF_CLEARANCE` |
| scoop to its own arm's links 1 to 6 and its own camera | `SELF_CLEARANCE` |
| camera and bracket to its own arm's links 1 to 4 | `SELF_CLEARANCE` |
| camera and bracket to its own arm's links 6 and 7 | `CAMERA_WRIST_CLEARANCE` (10 mm) |
| scoop and camera to the workcell | `ENV_CLEARANCE` |

The printed camera bracket stands 11 to 37 mm off the wrist links over the wrist's range and never touches them, so that pair is held at 10 mm (the forearm camera study's bracket clearance); at 20 mm it alone would forbid about 40 % of arm postures. The checker adds the 10 mm difference to that pair's distance, so the self clearance it reports is still compared with `SELF_CLEARANCE`. A scoop reaches 0.4 to 0.5 m past the flange and can fold back into its own upper arm, so the same-arm pairs are needed. Not checked, because the parts are rigidly fixed to each other and touch at the mount by construction: scoop to link 7 (which carries the flange), camera to link 5, and the pieces of one scoop or one camera to each other. Arm link to arm link on one arm is not checked either, as with the Omnipicker.

`sim/gdk/run_poc_gdk.py` runs a plan whose `expected_end_effector` is a scoop with no gripper steps and no gripper commands. Executing a scoop plan always needs `--confirm-end-effector <the plan's scoop>` (for example `reve_s125`), whatever GDK reports: GDK cannot name a scoop, and what it reports for a bare flange has not been read on the robot yet. Check by eye that both arms carry that scoop size and no gripper. If GDK reports a gripper on either arm, or only one arm, the plan is refused even with the flag. The flag must name the plan's end effector: an Omnipicker plan takes only `omnipicker`, a scoop plan only its own scoop; any other name aborts, in a dry run too.

```bash
cd sim
.venv/bin/python check_tool_model.py --all     # every tool and camera option; must print "ALL_TOOL_MODELS_OK True"
G2_TOOL=reve_s125 G2_CAMERA=forearm .venv/bin/python check_tool_model.py   # one option; renders in out/tool_check/
```

`plan_bimanual.py`, `replay.py` and the videos still assume the Omnipicker (gripper joints, cupping posture); planning with scoops is not done.

## Real robot (`sim/gdk/run_poc_gdk.py`)

The runner does a dry run by default. Real motion needs `--execute` and passing the following safety gates:
- the plan is marked `all_ok`;
- the arm type matches the plan;
- the robot is at the start pose;
- the operator types the `ESTOP-READY` confirmation;
- before the chassis moves, the operator confirms G02 Pad relocalization (`RELOCALIZED`);
- every move waits for Enter.

```bash
python gdk/run_poc_gdk.py --waypoints out/bimanual_plan.json                       # dry run
python gdk/run_poc_gdk.py --waypoints out/bimanual_plan.json --execute --speed 0.15 --accept-assumed-layout
```

The following are **not done yet**:
- chassis-leg hardening: cancel a leg by task id, Ctrl-C stops the chassis, pose check after each leg;
- measuring how far `relative_move` stops from an obstacle.

`relative_move` stops at obstacles but does not avoid them.

## Layout of the repo

- `sim/g2_model.py`: builds the official model and the workcell.
- `sim/ik.py`: IK, clearance checks and coupled-joint checks.
- `sim/plan_bimanual.py`: the planner.
- `sim/replay.py`: physics replay.
- `sim/record_demo.py`, `sim/view_demo.py`: video recording and the interactive viewer.
- `sim/gdk/`: the real-robot runner and its tests.
- `sim/legacy_single_arm/`: the earlier single-arm plan, now superseded.
- `docs/G2_POC_plan.md`: the plan notes, in Chinese.
- `docs/HANDOFF.md`: handoff notes for the scripts (Chinese).
- `docs/AGENT_HANDOFF_G2_GDK.md`: real-robot test guide for an agent on the G2 over SSH, for release v0.2: a plan that starts at the robot's reset pose, read-only and chassis probe tools, and the rule that the on-robot agent may correct the sim's numbers and must log each change (Chinese). The three v0.1 plans are retired.

See `THIRD_PARTY_NOTICES.md` for the official model, `coupled_constraints.yaml` and GDK licensing.
