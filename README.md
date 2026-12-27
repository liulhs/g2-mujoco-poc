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
| `HOPPER_X_IN`, `HOPPER_Y_IN`, `HOPPER_ID_IN`, `HOPPER_WALL_IN`, `HOPPER_DEPTH_IN` | 50, 105.5, 38, 0.5, 13 | drum centre, inside diameter, wall, and rim down to the underside of the bottom plate |
| `HOPPER_BASE_X_IN`, `HOPPER_BASE_Y_IN`, `HOPPER_BASE_W_IN`, `HOPPER_BASE_D_IN`, `HOPPER_BASE_H_IN` | 30, 88, 40, 35, 34 | hopper base: lower-left corner, size along x and y, height of its top |
| `HOPPER_RISER_W_IN`, `HOPPER_RISER_FRONT_Y_IN`, `HOPPER_RISER_REAR_Y_IN` | 20, drum centre ∓ 10 | the block between the base top and the drum: width along x (centred on the drum), front and rear face |
| `JIB_POST_DY_REAR_IN` | `JIB_POST_DY_IN` | post axis from the drum centre to the rear, for the rear right corner, when the drum is not in the middle of its base |
| `BIN_FACE_X_IN`, `BIN_MID_Y_IN`, `BIN_WALL_IN` | 132, 64, 0.5 | source bin: outside face of the wall that faces the bin station, middle along y, wall thickness (size: `BIN_W_IN`, `BIN_D_IN`, `BIN_HEIGHT_IN`) |
| `BIN_YAW_DEG` | 0 | the bin turned about the middle of that face (counter-clockwise from above): for asking whether a plan made for the square bin still clears a bin that stands turned |
| `BIN_CUTOUT_W_IN` | 0 (off) | width of an access cutout in one wall of the source bin, a notch open to the rim. The wall is then built from boxes round the opening (`bin_wall_<side>_sill`, `_a`, `_b`); size and place are not measured |
| `BIN_CUTOUT_SILL_IN`, `BIN_CUTOUT_SIDE`, `BIN_CUTOUT_X_IN` | 24, `w`, 0 | lower edge of the opening above the room floor; which wall (`w`, `e`, `s`, `n` = −x, +x, −y, +y; `w` faces the bin station); centre of the opening from the wall's middle (toward +y on `w` and `e`, +x on `s` and `n`; −4 puts it in front of the bin station) |

With the defaults the lifting eye tops out at 63 in and the jib arm at about 71 in above the floor. A plan made with either part on records the parameters under `layout.hopper_overhead_in`. `check_workcell_model.py` measures the built parts against the parameters and shows that an arm touching the bail or the jib is refused. A plan made with the bin cutout on records it under `layout.bin_cutout_in`; the check shows that an arm through the opening is allowed and one on the sill or on a side of it is refused. Every piece of a wall keeps `wall` in its geom name, so a digging exemption cannot name it.

## Bin footprint, a carton as the destination, room size (model options)

All off by default: with no variable set the model and the plan are unchanged. The numbers in the table are placeholders, not measurements.

| Variable | Default | Effect |
|---|---|---|
| `BIN_W_IN`, `BIN_D_IN` | 48, 48 | footprint of the source bin along x and along y. The wall facing the bin station (`w`, outside face at x = 132) and the bin's middle in y (64) stay where they are; the cutout follows the new walls |
| `DEST=box` | `hopper` | an open rectangular carton on a plain platform stands in place of the hopper. `HOPPER_BAIL`, `HOPPER_JIB` or `FRAME_SLAB_IN` together with it is an error |
| `DEST_BOX_W_IN`, `DEST_BOX_D_IN` | 20, 26 | outside size of the carton along x and along y; walls and bottom are 0.25 in (swap the two to turn it 90°) |
| `DEST_BOX_RIM_IN`, `DEST_BOX_DEPTH_IN` | 50, 12 | rim above the room floor, and the carton's outside height: the platform top is at rim − depth |
| `DEST_BOX_X_IN`, `DEST_BOX_Y_IN` | 50, 105.5 | centre of the carton (default: where the drum centre is) |
| `DEST_PLATFORM_W_IN`, `DEST_PLATFORM_D_IN` | 40, 35 | size of the platform, a solid block from the room floor, centred under the carton |
| `ROOM_W_IN`, `ROOM_D_IN` | 192, 160 | inside size of the room along x and along y. The room has no walls in the model: this places the floor and the map in the video, and a bin or destination that does not stand inside the room is an error |

```bash
DEST=box DEST_BOX_W_IN=23 DEST_BOX_D_IN=28 DEST_BOX_RIM_IN=46 BIN_W_IN=42 BIN_HEIGHT_IN=36 .venv/bin/python -c "import g2_model; g2_model.build_model(); print(g2_model.dest_opening())"
```

The carton is the geoms `dest_platform`, `dest_box_floor` and `dest_box_wall_w` / `_e` / `_s` / `_n`; `sim/ik.py` checks every robot part against them at the 5 cm workcell clearance, and a digging exemption cannot name them. For a planner, `g2_model.dest_opening()` describes the opening to dump into with the same keys for the hopper and the carton (inches, room frame): `kind`, `shape` (`round` or `rect`), `centre`, `size` (clear inside size along x and y), `outer`, `rim`, `depth` (rim down to the inside bottom) and `wall`. `g2_model.layout_options()` lists what is not at its default (`room_in`, `bin_footprint_in`, `destination_in`, `hopper_rim_in`), and a plan records it in its `layout` block. A scoop plan made in a cell whose hopper, hopper base, riser or room is not as built in also records those under `workcell.model`, and `replay.py` builds the plan's cell again from the plan (`g2_model.apply_plan_cell`), whatever the environment says; a name it does not know is refused. The scoop planner takes its stations from the layout: the bin station from the bin's face and the middle of its cutout, the dock line from the base front or, where the drum stands further out over its base than in the built-in cell, from the drum wall (`plan_scoop.dock_line`). Tests with made-up numbers: `sim/test_layout.py`. The Omnipicker plan's waypoints are written for the hopper and the default bin: these options are for the scoop planner. `check_workcell_model.py` measures each option on the built model by ray and shows that an arm in a carton wall, or in a bin wall that moved, is refused.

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
.venv/bin/python check_workcell_model.py   # workcell options (bail, jib, cutout, bin footprint, carton, room); prints WORKCELL_MODEL_OK True
```

## Scoop tool instead of the Omnipicker (model)

`sim/g2_model.py` builds the robot with another end effector when asked by environment variable. The default is the Omnipicker and is unchanged.

| Variable | Value | Effect |
|---|---|---|
| `G2_TOOL` | `omnipicker` (default) | both Omnipickers, as before |
| `G2_TOOL` | `reve_s100`, `reve_s125` (`<rev>_<size tag>`) | official arm-only model (`g2_<arm>_no_gripper.urdf.xacro`, fine collision) with a broccoli scoop on each arm flange: convex collision pieces, tool mass and the TCP sites `tcp_r` / `tcp_l` at the lip centre, read at build time from `G2/cad/broccoli_scoop/<rev>/out/<tag>/collision_proxy.json` |
| `G2_TOOL` | `revf2_a`, `revf2_b`, `revf2_ab` | the Rev F2 scoop A (ramp 28.7 deg) or B (ramp 23 deg) on both flanges, or A on the right arm and B on the left; read from `G2/cad/broccoli_scoop/revf2/out/proxy/<A or B>_m10/collision_proxy.json`. Mass, centre of mass and inertia tensor are the file's (as sliced, with bolts), not those of the solid collision pieces |
| `G2_CAMERA` | `forearm` (only with a scoop) | adds the forearm camera and bracket envelopes of `G2/cad/camera_forearm/out/bracket` to both `arm_*_link5`, with their mass |
| `G2_CAMERA` | `flange` (only with a scoop) | the stacked camera mount instead: arm flange, camera plate with mast and camera, scoop adapter, scoop, on both arms. Read from `G2/cad/camera_mount/revc1/out`. The scoop, its mass, `tcp_*` and `bowl_*` sit one plate thickness (10 mm, the CAD manifest's) further along the tool axis; see below |
| `G2_CAD_DIR` | path | where `G2/cad` is, if not next to `sim/` |

Each scoop has the sites `tcp_<side>` (lip centre) and, for Rev F2, `bowl_rear_<side>`, `bowl_centre_<side>` and `bowl_front_<side>` on the flat floor, all with x along the flat floor toward the lip and z the floor normal. `bowl_rear_<side>` is the nominal rear end of the flat floor, 135.0 mm behind `bowl_front_<side>`; the printed floor is flat for 128.8 mm, because the corner radius to the back wall starts about 6 mm in front of that point. `ik.Checker.bowl("r" or "l")` gives the pitch of the flat floor in the world (lip up positive), its roll, and these points, so a planner does not need the mounting angle. `g2_model.bowl_frame(side)` gives the same frame in the end link, with the option, ramp angle, best carry pitch and mass of the scoop on that arm.

`sim/ik.py` treats the scoop pieces as the hands. Every checked pair of geoms has its own required distance (`Checker.required`). Pairs with a scoop (the Omnipicker pairs are unchanged):

| Pair | Required |
|---|---|
| scoop to scoop | `SCOOP_CLEARANCE` (20 mm); the two Omnipickers keep `HAND_CLEARANCE` (5 mm) |
| scoop and camera to body, head, chassis and the whole other arm | `SELF_CLEARANCE` (20 mm) |
| scoop to its own arm's links 1 to 6 and its own camera | `SELF_CLEARANCE` |
| camera and bracket to its own arm's links 1 to 4 | `SELF_CLEARANCE` |
| camera and bracket to its own arm's links 6 and 7 | `CAMERA_WRIST_CLEARANCE` (10 mm) |
| scoop and camera to the workcell | `ENV_CLEARANCE` (50 mm) |

`Checker.clearance(group)` takes `"env"`, `"self"`, `"hand"` or a list of pairs and returns the pair with the least margin: its true distance, its own requirement and the two geoms. `evaluate_multi()` puts these true distances in the report's `env_clear`, `self_clear` and `hand_clear`; `Report.limits()` gives the requirement each was held to, `Report.as_dict()` both with the pair's names, and `Report.ok()` compares each distance with its own limit. No distance is offset any more (the camera-to-wrist pair used to be reported 10 mm larger). `Checker.min_distance()` is the plain smallest distance of a list of pairs.

The printed camera bracket stands 11 to 37 mm off the wrist links over the wrist's range and never touches them, so that pair is held at 10 mm (the forearm camera study's bracket clearance); at 20 mm it alone would forbid about 40 % of arm postures. A scoop reaches 0.4 to 0.5 m past the flange and can fold back into its own upper arm, so the same-arm pairs are needed. Not checked, because the parts are rigidly fixed to each other and touch at the mount by construction: scoop to link 7 (which carries the flange), camera to link 5, and the pieces of one scoop or one camera to each other. Arm link to arm link on one arm is not checked either, as with the Omnipicker.

Digging: a call can lower or drop the requirement of named scoop-to-workcell pairs. `ik.dig_relax(floor_clearance, sides="rl")` holds the scoops of those arms to `floor_clearance` (m, stated by the caller) from `bin_floor` instead of 50 mm and does not check them against workcell geoms named `product*` (the model has none yet). Pass it as `relax=` to `Checker.clearance()`, `evaluate_multi()`, `solve_multi()` or `repair_multi()`; it holds for that call only. Bin walls, the arms, the cameras and every other pair keep their requirement. A hand-written `ik.Relax` rule is held to an allowlist: a scoop piece against `bin_floor` with a distance of 0 or more, or against `product*` with a distance of 0 or more or `None`. Anything else raises `ValueError`: a wall, the hopper or what is above it, a geom that is not a scoop piece, dropping `bin_floor`, a negative distance.

**`G2_CAMERA=flange`: the camera mount stacked on the flange.** A printed plate sits between the arm flange and the scoop adapter and carries the camera on a mast. In the model:

- The scoop is one plate thickness further out. `g2_model.load_tool_proxy()` returns the scoop file already moved, so `tool_tcp()`, `bowl_frame()`, the sites and every other reader get the moved values. A plan made without the plate reaches 10 mm too far with it.
- The mount's collision pieces are `fmnt_<side>_<kind>_<i>` on `arm_<side>_end_link`: `plate` (the plate with its mast, 10 convex pieces cut along the mast), `head` (the cradle with the camera: one hull round the larger of the two cradle versions and the housing box) and `plug` (the room of a right-angle plug, two boxes). The left one is the right one turned half a turn about the tool axis, not mirrored: the plug is off-centre. The pieces cover the CAD parts and close over the mast's holes and cable channels. Measured from the hull surface to the nearest real surface they stand up to 5.2 mm outside at the head seat (the two notches of the T-section on the wrist side), 3.3 mm on the bar (the cable channels), 3.6 mm at the head and 1.2 mm at the disc, neck and foot; the plug boxes are exact. (The 1.8 mm of an earlier text was against the convex outline of each cross-section only.) All of it is on the safe side.
- Mass 0.323 kg per arm with the CAD's centre of mass. Assumed: the camera weighs the CAD's estimate (113 g) and is a uniform block the size of its housing; it has not been weighed or measured.
- Pairs (`ik.py`): mount to the workcell `MOUNT_ENV_CLEARANCE` (50 mm); to the other arm, its scoop, its mount and the body `MOUNT_OTHER_CLEARANCE` (20 mm); to links 1 to 6 of its own arm `MOUNT_OWN_ARM_CLEARANCE` (10 mm). Not pairs, because they are bolted together: the mount against its own scoop and against link 7.
- Wrist roll: `ik.bounds()` holds joint 7 of both arms to `FLANGE_CAMERA_J7_MAX` (72 deg) for this option only. Beyond it the camera head and plug come too close to the arm when the elbow is folded. It is a bound for the solvers, not a clearance: inside it the pairs above still refuse postures (with the elbow at -114 deg and joint 5 near 90 deg the plug room meets link 2 at 72 deg, and has 9 mm at 60 deg).
- Plans: `plan_scoop.py` writes `camera` (`none`, `forearm` or `flange`) and, with the plate, `camera_plate_m`. `replay.py` refuses a plan made with another `G2_CAMERA`; a plan without the field counts as made without the plate. `gdk/run_scoop_gdk.py --execute` needs `--camera none|forearm|flange`, stated by the operator after looking at the robot, and refuses a plan made with another one.
- The scoop cycle with this option (`G2_TOOL=revf2_a G2_CAMERA=flange .venv/bin/python plan_scoop.py --bin 30 --direct-pour`) differs from the one without the plate in these points; the result tables below are without the plate:
  - Dig: entry pitch -40 deg instead of -28 deg (the plate, mast and camera stay 50 mm above the product, in step and with independent arrival), and the scoop adapter stays above the product (`Rules.adapter`, 0 mm; reported as `min_adapter_above_product_m`).
  - Wrist: `|j7| <= 72 deg` on every waypoint and move, and the elbow no deeper than the -114 deg the bound was measured for (a solver bound). The carry posture is 0.1 m further out and up, the standoff as much further back.
  - Pour: with the wrist bound two scoops side by side do not reach the dump angle (`POUR=auto` finds no end posture), so the scoops pour one after the other: the left one near the centre line, the chassis slides 0.18 m away from the jib post with both scoops level above the rim, then the right one. `--direct-pour` tips straight to the end and back instead of through the eight steps of the dump chain (the planner still splits a move that fails): the cycle is 95 s instead of 116 s (70 s without the plate, side by side).
  - Shorter cycle: `--still-torso` pours with the torso still. Only the pouring arm moves between level and the end of the dump, every pour starts from one level posture (the torso of the first dump end, the scoops level as high as that torso holds them), and the scoops are raised to it and lowered from it by straight joint moves that are halved only where the move check fails. No move of a pour can then tilt the torso or disturb the waiting scoop, whatever the timing of the joints, so each tip and each way back is one move. `--pour-hold 0.5` writes `hold_s` on the `DUMP` waypoints: `replay.py` and the runner rest that long at the end of a tip (the runner watches the joints on the end posture meanwhile; a plan asking for more than 10 s is refused). With `--direct-pour --still-torso --pour-hold 0.5` the cycle is 77 s, the two rests included. No speed or acceleration limit is changed.
  - Dig chain: when the pruned dig chain fails the planner's finer move check, the chain is no longer taken unpruned but pruned piece by piece: an inner waypoint goes only when the joined move passes that check (in step and with independent arrival) and keeps the bowl within 4 mm and 0.8 deg of the path it replaces (`dig.pruned_by_piece` in the plan). The fuller dig (`--entry-pitch-deg -45 --depth 0.10 --push 0.18`) goes from 22 to 16 dig waypoints, 85.0 s to 81.7 s a cycle.
  - Runner: `gdk/run_scoop_gdk.py` checks the wrist roll of every waypoint of a flange plan itself and refuses one beyond 72 deg; there is no option that widens it.

`sim/gdk/run_poc_gdk.py` runs a plan whose `expected_end_effector` is a scoop with no gripper steps and no gripper commands. Executing a scoop plan always needs `--confirm-end-effector <the plan's scoop>` (for example `reve_s125`), whatever GDK reports: GDK cannot name a scoop, and what it reports for a bare flange has not been read on the robot yet. Check by eye that both arms carry that scoop size and no gripper. If GDK reports a gripper on either arm, or only one arm, the plan is refused even with the flag. The flag must name the plan's end effector: an Omnipicker plan takes only `omnipicker`, a scoop plan only its own scoop; any other name aborts, in a dry run too.

```bash
cd sim
.venv/bin/python check_tool_model.py --all     # every tool and camera option; must print "ALL_TOOL_MODELS_OK True"
G2_TOOL=revf2_a G2_CAMERA=flange .venv/bin/python check_tool_model.py      # the stacked camera mount against its CAD files
G2_TOOL=revf2_ab G2_CAMERA=forearm .venv/bin/python check_tool_model.py    # one option; renders in out/tool_check/
```

`plan_bimanual.py`, `replay.py` and the videos still assume the Omnipicker (gripper joints, cupping posture); planning with scoops is not done. The runner's scoop names are `<rev>_<size tag>`: it refuses a scoop cycle plan (`revf2_a`, `revf2_b`, `revf2_ab`), which runs with `sim/gdk/run_scoop_gdk.py` (below).

## Scoop cycle with the Rev F2 scoops (`sim/plan_scoop.py`)

One full cycle with a scoop bolted to each flange: out of the reset pose, to the bin, dig, loaded lift, drive, dump, back. It has its own output files and never touches the Omnipicker plan. It has not run on the robot. Its runner is `sim/gdk/run_scoop_gdk.py`, tested on a fake robot only.

| File | What |
|---|---|
| `sim/scoop_skill.py` | The parametric dig: `dig(rig, DigParams(...))` gives a checked waypoint chain (above the bin, plunge, level push, turn to the exit pitch, lift, turn up to the carry pitch, clear of the rim) or a `Refusal` that names the limit (pair and distance, joint, or IK). Deterministic. |
| `sim/plan_scoop.py` | The cycle around it. Writes `out/scoop_plan_<tool>_bin<height>.json` and `<name>_bowl_path.csv` |
| `sim/replay.py` | Replays a scoop plan too: `PAYLOAD_KG` adds a load in each scoop; reports setup and repeating cycle time; writes `<name>_bowl_path_time.csv` (lip position and floor pitch every 0.1 s); `MOTION_OUT=<file.npz>` saves the replayed motion (joint positions and the world pose of every body at each physics step, with the phases) for other simulations |
| `sim/test_scoop_skill.py` | Tests of the dig: refusals, limits measured again, determinism |
| `sim/sync_margin.py` | How far the joints may leave the in-step line of each move before a clearance is used up, with the chassis anywhere inside the accepted pose error; `plan_scoop.py` writes it per move (`segments[].sync`). Tests: `sim/test_sync_margin.py` |
| `sim/body_load.py` | Balance and arm joint torque of a plan along the path it drives: whole-body centre of mass in the chassis frame, and inverse dynamics (gravity and motion, no digging force) per arm joint as a share of the rated torque; empty, at the plan's declared payload and at 1 kg per scoop, optionally with another model's link masses. `plan_scoop.py --com-limit X Y --torque-share S --payload-kg KG [--mass-model FILE]` makes both a gate of the plan. Tests: `sim/test_body_load.py` |
| `sim/gdk/run_scoop_gdk.py` | The robot runner for these plans: every arm move is a 100 Hz stream of position targets on the in-step line (`joint_servo_control`, normal mode), watched against the line, with a torque guard. Dry run by default (`--execute` is refused until a small servo test on the robot is done); `--bounds` prints the bound of every move. `sim/gdk/plan_hash.py`: the hash over the whole plan file that ties plan and replay report |

```sh
cd sim
export G2_CAD_DIR=<folder with broccoli_scoop/> G2_CAMERA=forearm G2_TOOL=revf2_a      # or revf2_b, revf2_ab
.venv/bin/python plan_scoop.py --bin 30 --below-rim 0.10                               # must print "ALL_OK True"
PLAN_FILE=scoop_plan_revf2_a_bin30.json .venv/bin/python replay.py                     # must print "REPLAY_OK True"
PAYLOAD_KG=1 PLAN_FILE=scoop_plan_revf2_a_bin30.json .venv/bin/python replay.py        # the same with 1 kg in each scoop
.venv/bin/python -m pytest -q test_scoop_skill.py
.venv/bin/python -m pytest -q test_sync_margin.py                                      # on its own, like the one above
.venv/bin/python gdk/run_scoop_gdk.py --plan out/scoop_plan_revf2_a_bin30.json --scoops A   # dry run of the robot runner
```

The workcell is the model's: bin height, footprint, cutout and destination come from the environment variables of the sections above. The product level (`--below-rim`) and the dig (`--entry-x`, `--entry-pitch-deg`, `--depth`, `--push`, `--exit-pitch-deg`) are inputs of a cycle.

Rules, on top of those of `plan_bimanual.py` (pure chassis legs, 50 mm to the workcell, coupled limits, both arrival profiles of every arm move, every chassis and arm progress pair of a combined leg): each self pair at its own requirement, scoop to scoop 20 mm, the scoops may come within 10 mm of the bin floor while digging but never nearer than 50 mm to a bin wall, camera and bracket 50 mm and arm links 10 mm above the product, flat floor within 5 deg of the carry pitch with a load except in the dig exit and the dump, dump to at least 65 deg nose down with the lips over the opening. With the hopper the bail and the jib are on, nothing crosses the bail's plane, and the plan is checked with the jib post at both right-hand corners.

How the cycle goes:

- **Setup, once.** The arms unfold out of the reset pose one at a time on a searched path, after the chassis turned away from the hopper. No path was found that keeps the scoops below 1.9 m: the highest scoop point is 2.21 m (2.37 m for B). The cycle repeats from the carry posture.
- **Dig.** Default: lip enters 0.45 m from the near wall at -28 deg, 80 mm deep, level push 140 mm, exit at -20 deg. -28 deg is the flattest entry tried that keeps the arm links 10 mm above the product in both arrival profiles.
- **Dump.** The lip position and pitch at the end are searched per tool. Where two scoops do not fit the opening side by side (the carton), they pour one after the other and the chassis slides across in between (`POUR=auto|together|one`).

Results (MuJoCo, plan and physics replay; no contact in any of them):

| Case | Tool | Plan | Replay | Repeating cycle | Setup | Worst tracking | Least clearance to the workcell |
|---|---|---|---|---|---|---|---|
| Bin 30 in, hopper, surface 100 mm below the rim | `revf2_a` | `ALL_OK True` | `REPLAY_OK True`, also with 1 kg per scoop | 69.8 s | 34.3 s | 0.040 rad | 50.2 mm (reset pose to the jib post) |
| same | `revf2_b` | `ALL_OK True` | `REPLAY_OK True` | 74.5 s | 38.0 s | 0.041 rad | 57.6 mm |
| same | `revf2_ab` | `ALL_OK True` | `REPLAY_OK True` | 72.6 s | 32.8 s | 0.040 rad | 57.4 mm |
| Bin 48 in with a front cutout, carton, surface 0.10 m below the rim | `revf2_a` | `ALL_OK True` | `REPLAY_OK True` | 81.6 s | 34.3 s | 0.040 rad | 57.6 mm |
| same, 0.60 m below the rim | `revf2_a` | `ALL_OK True` | `REPLAY_OK True` | 99.2 s | 34.3 s | 0.037 rad | 57.6 mm |
| same, 1.00 m below the rim | `revf2_a` | `ALL_OK True` | `REPLAY_OK True` | 100.4 s | 34.3 s | 0.040 rad | 57.6 mm |

The repeating cycle runs from the first carry posture, facing the bin, back to it; the bin 30 in rows include the turn back to the bin at the end (about 3 s), the 48 in rows were measured before that turn was counted. In fast mode the bin 30 in `revf2_a` cycle takes 51.6 s at the same 0.5 rad/s (`ALL_OK True`, `REPLAY_OK True`).

The 48 in cases use a cutout matched to the product level of each case (set by environment), a dig of -30 deg entry, 60 mm deep, 60 mm push, -20 deg exit, and a carton on a platform no larger than the carton (an assumption: the platform is not measured; with a platform as large as the hopper base the dump is out of reach). The carton is narrower than two scoops side by side, so they pour one after the other. The 48 in bin WITHOUT a cutout, with the hopper and `revf2_a` at the default level: the plan passes (`ALL_OK True`), the replay has no contact but the first torso joint lags 0.054 rad in the plunge (limit 0.05), so `REPLAY_OK False` at full speed; `--dig-speed 0.5` slows the dig moves (it brought a like case from 0.072 to 0.040 rad) but this case was not rerun with it. Further down in that bin the forearm meets the near wall before the lip is deep enough: it needs the cutout.

**The clearances hold only for the joint timing that was checked.** Each arm move is checked with all joints in step and with all joints at one speed, nothing else. An independent check with a third timing (all joints start together, each arrives at its own time) found the scoops meeting each other and the other arm's camera in the unfold, the forearm meeting the cutout sill at a low product level, and the loaded pitch far off the carry pitch. So a plan is safe only on a controller that moves the joints in one of the two checked ways. `gdk/run_poc_gdk.py` refuses these plans.

**Robot runner (`sim/gdk/run_scoop_gdk.py`), fake robot only so far.** The planner states per move how far the joints may leave the in-step line (`sim/sync_margin.py`, `segments[].sync.rows`): rows of weights, one per joint, and the joints are inside the bound while the weighted sum of their deviations is at most 1 for every row (and no joint is more than 0.05 rad off). A row is one near pair of parts, so a joint counts by what it does to the parts that are near. Inside the bound no pair is nearer than half its required distance with the chassis on its mark, and nothing of the robot is nearer than 10 mm to the workcell with the chassis anywhere inside the pose error the plan accepts for that stop (3 cm and 2 deg; 2 cm or 1.5 cm and 1 deg at the stops where a move is tight, written in the plan and checked by the runner); the planner measures the true distances on the bound (for every pair the bound can bring near its floor, at every corner of the pose error, with the joint deviation inside the rows that takes the most from that pair, and random ones) and makes that pair's row heavier until all hold. The plan carries a hash of the whole plan file (`sync.plan_sha256`), `replay.py` writes the same hash in its report, and the runner refuses a plan or a report that does not match. The runner sends every arm move as a stream of position targets through `joint_servo_control` (normal mode, one target every 10 ms; low latency and `joint_control_request` are not used): the targets follow a time law on the in-step line, at rest at both ends of a move, all joints at the same fraction of it. It compares the measured joints with the line, slows the whole motion above 0.6 of the bound and aborts at 0.8. A torque guard is always on in a real run: the effort of every arm joint is held against 65 % of its rated torque each cycle, and a trip stops the run. A missing, non-finite or unreadable joint state aborts at once, and so do joint readings that do not change at all for 0.3 s while an arm move is under way and joint states whose timestamp does not move on for 0.1 s (moving or not). Every abort (also a torque trip, a motion control error, Ctrl-C, end of input, an unexpected error) brakes the targets to rest along the checked line within the acceleration limit, cancels the chassis task and then sends nothing more: the arms keep the last target, which is on the checked path. No hold at a measured posture is sent, in an abort or while the runner waits at a stop (a reading may be stale). The message says which move, where, how far the last reading is from that target and what to do next; there is no recovery path. A steady joint error is not subtracted: 3 mrad on every joint, or 5 mrad on one, runs the whole cycle of the three bin-30 plans on the fake robot, with two exceptions for 3 mrad on every joint: the first turn of `revf2_a` (the reset posture next to the jib post) takes about 2.3 mrad, and one unfold move of `revf2_ab` (its start posture has 21 mm where 20 are required) about 2.5 mrad; 2 mrad on every joint runs all three. The plan lists such moves (`sync.moves_too_tight_for_the_steady_error`). Plan `revf2_b` got a new unfold path for the left arm with more room between the scoops. It also: takes only `plan_scoop.py` plans and the scoops the operator states (`--scoops A|B|AB`); sends no gripper command; refuses `--speed` above 0.5 rad/s (default 0.15; no move runs faster than 0.25 rad/s, tight moves slower), `--fast` plans, a `speed_scale` above 1 and a replay report made above 0.5 rad/s, with the feed-forward or with rounded corners, or one that does not say; asks the operator to confirm the bin numbers and to type `DIG` before the first plunge; stops before any phase with `--until`. It has no confirmed pose source: by default it stops and asks the operator after every chassis leg, and `--pose-call Class.method` names a GDK getter once one has been read on the robot (the operator then enters the measured offset from the start mark, so that later stops are compared with the plan and not with where the run began). The bound protects clearances only: the dry run prints per move how far the pitch of a loaded scoop and the lip height can still be off inside it. Not known on the real controller, and the reason `--execute` is refused for every plan for now: whether the arms follow such a stream smoothly, whether they keep the last target while no target is sent and go on from it without a jump, what a late target does, and whether the effort readings are live; also the joint state period (20 ms or less is needed), how far the arms coast after the last target, the steady servo error, a chassis pose getter and the stop accuracy of `relative_move`. The list and the first-run order are in `docs/SCOOP_CYCLE.md`.

**Fast mode (`plan_scoop.py --fast`), simulation only.** Arms move during chassis legs where the combined check passes (carry during the back-off, raise during the turn to the destination), the dump goes straight to its end, and runs of arm waypoints are driven as one move: the plan is marked `timing.smooth`, and `replay.py` then rounds the corner at each inner waypoint (a parabola over 0.4 of the shorter neighbouring leg, inside the triangle of the three waypoints) and stretches a run until the joint acceleration is at most `MAX_JOINT_ACCEL` (3.0 rad/s^2). Commanded joint speed then has no step (largest change in 2 ms: 0.006 rad/s; 0.47 before). The rounded corners leave the checked straight lines by a little; the replay measures the clearances on the path it drives. `--dig-speed` and `--lift-speed` slow the moves in the product and the loaded lift; `--camera-above` and `--arm-above` change the two product rules for a deeper dig. In `replay.py`, `MAX_JOINT_SPEED` above 0.5 rad/s and `ARM_VELOCITY_FF=1` (velocity feed-forward on the arm servos) are options for studies in the simulation, off by default; the robot runner's 0.5 rad/s limit is not touched.

Open: the start pose, the bin and carton positions and the platform are assumptions; the load is a mass, not material (spill is not simulated here); the plans are not pruned for time.

**Flowing cycle (`plan_scoop.py --flow`) and preparation plan (`--prep`), simulation only.** The cycle starts and ends in the carry posture at the start place, facing the bin, and is driven as one motion (`sim/flow.py`): corners at the inner waypoints are rounded (a parabola, at most 0.2 of the in-step bound of the two moves that meet there), each chassis leg stays a pure translation or turn that is tied to the joint path, and the timing is the fastest one inside the limits `replay.py` already uses (0.5 rad/s and 3 rad/s^2 on the joints; 0.5 m/s, 0.5 m/s^2, 1 rad/s, 1 rad/s^2 on the chassis). Arms move during chassis legs where the combined check passes and the leg leaves the runner room: a healthy robot's steady error (3 mrad on every joint, or 5 mrad on one) may use at most 0.8 of the leg's in-step bound, which is where the runner aborts (`Planner.fits`; a flowing plan with any move above 0.8 is `ALL_OK False`). Where the straight joint line fails that beside the bin wall, the leg gets one posture more (`Planner.over_wall`): the scoops are raised before they reach the wall on the way in, and lowered only after they are past it on the way out. The rounded, timed path itself is checked: every rule every 10 ms, both jib corners, and with the arms up to 0.2 s ahead of and behind the chassis; a corner that fails is made smaller, then becomes a stop that the plan lists with its reason. Loaded lips are held to 0.7 m/s^2 per axis and 30 deg/s of tilt. `--dig-reference PLAN` keeps the bowls within 5 mm and 1 deg of that plan's path from HOVER to CLEAR. With the flange cameras and the -45 deg / 100 mm / 180 mm dig, the bin-30 cycle takes 38.7 s (81.8 s stop-and-go) and the 48 in bin with a cutout 42.5 s; the only stops left are the two 0.5 s rests at the end of each tip. In the 48 in plan the two legs at the bin are such legs over the wall (`DRIVE_TO_BIN~1`, `BACK_OFF~1`): the largest steady-error share of any move is 0.51 (1.26 and 0.89 on those two legs with the straight lines), every stop accepts a chassis pose error of 3 cm and 2 deg (1.5 cm and 1 deg at three stops before), and the least margin over the 50 mm workcell rule is 7.9 mm (2.3 mm before). The popcorn video of the 48 in cycle was made from the earlier plan with the straight lines, so it differs from the present plan on those two legs. `--flow-rests stations|loaded|legs` (default `none`: the plans above) makes the motion come to rest by itself at the end of chassis legs: `stations` where a leg ends and the arms go on alone, `loaded` at every leg end a scoop carries product through, `legs` at every leg end. It is for the runner's mixed mode (`run_scoop_gdk.py --flow mixed`), which lets the arms pass a leg end only when the chassis leg is done: where the plan does not rest, it brakes the arms there with all the joint limits allow, which by the model puts 0.8 to 1.1 m/s^2 per axis on a loaded lip at the three loaded leg ends between the bin and the hopper (limit 0.7), while a rest of the plan's own time law keeps the lip limit. A rest has no rounded corner through it and no dwell; the plan lists each one with its reason in `timing.flow.stops` and names the rule in `timing.flow.rests`. With `loaded` the bin-30 cycle takes 39.2 s and the 48 in one 43.0 s (five rests each, about half a second more), and no rest is added where the scoops are empty. `--flow-rests-inside` adds the waypoints inside a leg that the rule would pick: the runner sends one chassis move per waypoint, so with `loaded` it still brakes the loaded arms at `BACK_OFF~1` inside a leg of the 48 in plan, and this option makes that a rest too (the chassis then halts on its way). `replay.py` refuses a flowing plan made for limits above its own, and one whose stored speeds pass the limits the plan names. It also refuses, with a message, one without limits, with a rest outside 0 to 10 s, or with speeds that are not finite or not on the path's grid. `--prep` writes the way from the reset pose to that carry posture as a plan of its own (stops at every waypoint, 26.4 s, run once; one per workcell, since a plan names the workcell it was checked in); the robot runner takes it. The runner also reads a flowing plan and streams it against the fake robot (`--flow mixed`: rests at the bin and hopper stops with the pose confirmed; `--flow full`: needs `--pose-call`; `--execute` needs `--pose-call` in both modes, since the chassis stops inside a run can only be read, not confirmed by the operator), with the bound watched against the move the command is on, the whole motion slowed instead of waited for, and an abort that brakes along the checked path; `--execute` on a flowing plan is refused until the controller questions it lists (`FLOW_QUESTIONS`) are answered on the robot. **Balance and torque gates, least pose error (simulation only).** `--com-limit X Y` keeps the whole-body centre of mass (scoops, adapters, camera mounts and product included) within ±X m forward and ±Y m sideways of the chassis centre at every waypoint and along the driven path; `--torque-share S` keeps every arm joint at or under that share of its rated torque (the official URDF's effort limits, or `--rated-nm`). A plan declares its payload (`--payload-kg`, written as `payload_kg_per_scoop`) and the gates decide `ALL_OK` at that payload: empty over the whole path, loaded where the plan has product in a scoop. 1 kg per scoop is always computed as well and written as a result of its own (`body_load.reference`: pass or fail per gate, joint and place, and the largest payload per scoop each gate passes with); a plan that fails it prints `NOT for 1 kg per scoop`. `--mass-model FILE` runs everything again with the link masses of another model of the robot. Without these options nothing is computed and a plan file is unchanged. `--least-pose-error M DEG` forbids a smaller accepted chassis pose error at any stop: a leg that needs one is not taken (the planner goes over the wall instead), and a plan that cannot do without fails. See `docs/SCOOP_CYCLE.md`. Tests: `test_flow.py`, `test_scoop_flow.py`, `test_body_load.py`.

## How deep a loaded dig can go (`sim/scoop_map.py`)

A search over the parametric dig of `sim/scoop_skill.py` (a checked waypoint chain from above the bin through the
push to a loaded lift clear of the rim, or a refusal that names the limit). It answers, for the workcell the
environment describes: how low the product surface can be with a complete loaded chain, what stops the next step
down, and how much stays in the bin. The file holds no workcell dimension; pass them as for `g2_model.py`.

```sh
cd sim
export G2_TOOL=revf2_a G2_CAMERA=forearm BIN_HEIGHT_IN=30 BIN_CUTOUT_SILL_IN=20   # example values
.venv/bin/python scoop_map.py run  --out out/scoop_map --cutouts 0,20,28    # fixed sill: deepest level per cutout width
.venv/bin/python scoop_map.py peel --out out/scoop_map --width 24           # sill lowered by hand as the bin empties
.venv/bin/python scoop_map.py zone --out out/scoop_map --width 24 --levels 0.6,0.4,0.2   # reached zone and what stays (slow: about 20 min)
.venv/bin/python scoop_map.py table out/scoop_map && .venv/bin/python scoop_map.py plot out/scoop_map
.venv/bin/python scoop_map.py com --lean-deg 35 --crouch 0.08               # centre of mass of a leaning posture
G2_CAMERA=forearm .venv/bin/python -m pytest -q test_scoop_map.py           # and test_scoop_skill.py, each on its own
```

- `run`: screens every level and candidate stroke by the posture at the end of the push, then builds full chains
  from the deepest level up. `--thorough` builds each chain from every seed.
- `peel` and `zone` assume the cutout's sill follows the product (a person lowers it): `peel` gives the highest sill
  with a chain per level, `zone` the strips of the bin floor a chain reaches (far and sideways, chassis shifted) and
  from them what stays, with the product resting at 30 and 35 deg from the reached strips up to the walls and
  corners. That is a geometric estimate, not a product simulation; the angle is an assumption.
- `zone` tries every cell of its grid (push end x sideways offset), never stopping a row at a failure, and gives each
  cell one of three states: `reached`; `not_found` after N tries (N is in the log, the JSON and the table); or
  `not_tried`, when the skill refuses the stroke itself (e.g. the scoop would be beside the bin). A try is one
  starting posture at one chassis standoff for one entry and exit pitch. Every cell gets `--quick-tries` (30) from
  the postures of reached neighbours and the stored seeds; a cell next to a reached one, or reached one level up,
  gets `--edge-tries` (60) more, once, from neighbours, leaning seeds and random starts (`--rng-seed`); cells that
  become edge cells through a chain found that way get theirs too. `not_found` is therefore "no chain in N tries", not a proof. Beside the remainder the tool
  prints what it would be if every edge cell not found were reached: the true figure for that grid lies between the
  two. The grid step (`--u-step`, `--y-step`) is the resolution of the reach.
- A cap is checked with the skill's tolerance: the torso tilt may pass its cap by 0.5 deg and the waist shift by
  10 mm, and near a limit the chains use that. For a hard cap pass it 0.5 deg lower (`--tilt-deg 9.5` for a hard
  10.0 deg).
- Limits: the defaults of `scoop_skill.Rules` (torso tilt 10 deg, waist shift 0.13 m, 50 mm to the workcell). With
  `--com-forward <m> --tilt-deg <deg> --shift <m> --load-kg <kg>` the torso caps are replaced by a cap on the centre of
  mass of the whole model (scoops, cameras and product) ahead of the centre of the wheel base. Where the robot's
  controller puts its zero is not known; `com` shows what the model gives for a posture.
- `--bin-bottom-in` raises the bin's inside bottom (a bin on a pallet) without changing the model's shapes.
- `--arms right --idle tucked` digs with one arm; the other has no target and starts folded in the reset pose (the solver may still move it, it is checked like the rest). `combine` joins zone cases of one bin.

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
