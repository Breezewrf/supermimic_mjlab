# Playback Fall Recovery

[中文版](FallRecovery_zh.md)

SuperMimic playback includes an **automatic, physics-continuous fall recovery** module (`PlaybackRecovery` in `src/tasks/supermimic/rl/recovery.py`). It is **enabled by default** during ordinary checkpoint playback with `scripts/play_supermimic.py` and never resets or teleports the physics simulation.

Instead of training a separate recovery policy, `PlaybackRecovery` reuses the same motion-tracking policy (`policy_best.pt`) and drives the robot through a safe multi-stage state machine:

```
Normal Tracking ─(fall detected)─▶ Damping Mode ─(settled)─▶ Soft PD Pre-pose
                                        ▲                           │
                                        │ (failed / stuck)          ├── supine (fwd_z > 0.30) ──▶ Roll-over ──(prone)──┐
                                        │                           │                                                    ▼
                                        └───────────────────────────┴── side / prone ──────────────────────────────▶ Prone Get-up
                                                                                                                         │
                                                                                                           (stable stand)│
                                                                                                                         ▼
                                                                                                        Smooth Bridge Rejoin
```

---

## Usage

Fall recovery is **on by default** when running `scripts/play_supermimic.py` with `--checkpoint` (without `--termination` or `--world-model`):

```bash
python scripts/play_supermimic.py \
  --device cuda:0 \
  --checkpoint checkpoints/best/policy_best.pt \
  --motion-dir src/assets/motions/g1/lafan1_npz \
  --clips walk1_subject1 \
  --loop
```

Useful recovery flags:

- `--no-recovery`: disable automatic fall recovery during playback.
- `--start-prone`: initialize the robot face-down (`z = 0.26 m`) to test get-up directly.
- `--push <N>`: apply a world-X impulse force (in Newtons) to the pelvis for `0.2 s` at `t = 2.0 s` (e.g., `--push -850` or `--push 850`).
- Interactive viewer perturbations are also enabled by default (double-click a body, then Ctrl-drag to push the robot).

Recovery transitions (`damping`, `rollover`, `getup`, `resume`, `resume_speed_m_s`, `hold_drift_m`, `pelvis_z`) are printed live and saved under `recovery_events` in the JSON report.

---

## Method Details

### 1. Standalone Recovery Bank (`src/assets/recovery/g1_recovery.npz`)

By default, `PlaybackRecovery` loads the bundled standalone recovery file `src/assets/recovery/g1_recovery.npz` (~311 KiB, 2,902 frames across 22 pre-extracted segments), so fall recovery works out-of-the-box without a local LAFAN1 folder and supports both `g1_29dof` and `g1_23dof`. If the bundled file is absent, it falls back to extracting on-the-fly from `CLIPS` under the LAFAN1 folder.

To regenerate `src/assets/recovery/g1_recovery.npz` from LAFAN1 (e.g., after changing `MAX_RISE_SPEED` or `CLIPS`):

```bash
python scripts/data/export_recovery_bank.py
```

The extraction pipeline (`scripts/data/export_recovery_bank.py` / `PlaybackRecovery.__init__`) loads four LAFAN1 get-up clips (`CLIPS`: `fallAndGetUp1_subject1`, `fallAndGetUp1_subject5`, `fallAndGetUp2_subject3`, `fallAndGetUp3_subject1`) and builds two separate KD-Tree reference banks:

1. **Prone / Roll-to-Prone Get-up Bank (`rises()`, `self.tree`)**:
   - Locates upright standing segments (`z > 0.69 m` and `R[2,2] > 0.8` for at least 25 frames / 0.5 s) preceded by a ground phase (`z < 0.36 m`).
   - **Running-motion filter**: discards any rise whose horizontal speed exceeds `MAX_RISE_SPEED` (`0.7 m/s`) during the rise or the 0.5 s immediately after standing, preventing post-get-up sprinting.
   - **Supine-direct filter**: requires the rise to pass through a back-up / prone support phase (`min(R[:, 2, 0]) < -0.35`). Direct supine sit-up motions rely on high torso/leg momentum on G1 and cause large drift or failed attempts, whereas prone push-ups use stable hand-and-knee support.
   - **Terminal braking & stationary hold (`finish()`)**: over `LEAD = 30` frames (0.6 s) before standing, slows down time, brakes root XY displacement to zero, and smoothly blends into `standing(pose, default_q)` (`z = 0.757 m`, yaw-only upright torso, default joints), then holds stationary for `HOLD = 65` frames (1.3 s).
2. **Supine-to-Prone Roll-over Bank (`rollovers()`, `self.roll_tree`)**:
   - Independently extracts low-speed (`<= 0.8 m/s`) roll-over segments transitioning from supine (`z < 0.35 m`, `fwd_z > 0.45`) to prone (`z < 0.45 m`, `fwd_z < -0.50`), covering both left and right roll directions.
   - Decoupling roll-over from get-up avoids phase-lag accumulation and allows using clean roll-overs even from takes whose subsequent stand-up accelerated forward.
3. **Foot-Sphere Grounding & Velocity Rebuild (`ground()`, `reference()`)**:
   - Runs `G1Kinematics` FK and checks the four collision spheres (`*_foot{1..4}_collision`) on each ankle to remove vertical ground penetration/floating with Gaussian smoothing.
   - Recomputes world-frame linear/angular velocities and all six SuperMimic reference tensors via central differences and quaternion rotation vectors.
4. **Heading-Invariant Pose Features (`features()`)**:
   - Indexes candidate frames with `cKDTree` using pelvis/torso up-vectors (weights `3`, `2`), pelvis height `z` (`5`), joint positions (`0.45`), local pelvis angular velocity (`0.09`), and joint velocities (`0.025`).

### 2. Online Recovery State Machine (`update()` & `step()`)

Executed at every control step (`STEP_DT = 0.02 s`, 50 Hz):

1. **Fall Detection with Hysteresis**:
   - Triggers when `z < 0.56 m` and either height lags the reference by `> 0.25 m` or uprightness differs by `> 0.8`.
   - After `DAMPING_TRIGGER` consecutive frames (0.08 s), enters **damping mode** immediately so the locomotion policy does not kick wildly mid-fall.
   - Once in damping mode, hysteresis keeps it active until either the robot recovers upright (`z > 0.65 m` & `tilt > 0.75`) or transitions to recovery, preventing 1-frame ground bounces from re-enabling locomotion.
2. **Damping Mode**:
   - Temporarily overrides MuJoCo position actuator parameters in `step()` (always restored in `finally:`):
     - Scales `kp` down to `DAMPING_KP_SCALE` (`0.08`) targeting `default_joint_pos` so limbs stay softly neutral instead of twisting awkwardly under gravity.
     - Increases `kd` by `DAMPING_SCALE` (`8.0`) with a per-joint minimum floor of `DAMPING_MIN_KD` (`8.0 N·m·s/rad`) to damp small shoulder/elbow/wrist/ankle joints.
   - Holds for at least `DAMPING_MIN_STEPS` and until the robot has settled (`vz > -0.4 m/s` and `vxy < 1.5 m/s`, capped at `DAMPING_MAX_STEPS`).
3. **Soft PD Pre-positioning (`prepose`)**:
   - Once settled, checks pelvis forward-axis world Z (`fwd_z = 2 * (x*z - w*y)`):
     - If **supine** (`fwd_z > 0.30`): queries `roll_tree` for the closest roll-over start frame.
     - If **side or prone** (`fwd_z <= 0.30`): queries `tree` for the closest prone get-up start frame.
   - Over `PREPOSE_STEPS` frames, smoothly ramps `kp` (`DAMPING_KP_SCALE → 1.0`), `kd` (`damp_kd → 1.0`), and joint targets (`q_settled → q_ref[0]`) via quintic `smooth(u)`, eliminating stiffness/pose jumps at policy handoff.
4. **Two-Stage Execution (Roll-over → Prone Get-up) & Retry**:
   - **Roll-over**: aligns the roll-over slice to current XY and `torso_link` yaw and swaps it in via `PlaybackView` (no physics reset). As soon as `fwd_z < -0.35` and `z < 0.55 m`, immediately re-matches `tree` and transitions into prone get-up.
   - **Prone Get-up**: tracks the matched rise until standing stability holds for 15 consecutive frames (`z > 0.67 m`, `tilt > 0.8`, `|ω| < 2 rad/s`, `vxy < 0.45 m/s`) at `frame >= upright + 25`.
   - **Early Retry**: if `frame >= upright` and the robot is still down (`z < 0.45 m` or `tilt < 0.4`), or if roll-over/get-up times out, it cleanly re-enters damping → pre-pose before retrying with frame backoff.
   - During damping and pre-pose, `env.frame_id` is clamped below `length - 3` and `PlaybackView.get_frame()` clamps indices to `[0, len - 1]`, preventing premature `motion_end` resets or CUDA index errors.
5. **Smooth Rejoin (`rejoin()`)**:
   - Finds the closest joint-pose frame `j` in `[resume - 25, resume + 51)` (clamped to `<= length - 2`).
   - Synthesizes a grounded `BRIDGE = 25` frame (0.5 s) transition from stationary default stand into the original clip, shifts subsequent XY offsets, aligns to the robot's current XY and **actual** `torso_link` yaw, and resumes normal playback.

---

## Parameter Quick-Reference & Tuning Guide

All parameters are defined at the top of `src/tasks/supermimic/rl/recovery.py` (`STEP_DT = 0.02 s`, 50 Hz; 5 steps = 0.10 s):

| Parameter | Meaning | Current Value | Recommended Range | Effect of Increasing / Decreasing |
| --- | --- | :---: | :---: | --- |
| `MAX_RISE_SPEED` | Max horizontal speed (m/s) allowed in get-up references | `0.7` | `0.6 ~ 0.9` | **Lower**: strictly in-place get-ups, less drift, fewer library clips; **Higher**: more pose coverage, but may include forward-stepping rises |
| `DAMPING_TRIGGER` | Consecutive fallen frames before entering damping mode | `4` (0.08 s) | `3 ~ 6` | **Lower**: cuts off locomotion kicking earlier, higher false-trigger risk on dynamic moves; **Higher**: safer against false triggers, slightly later cutoff |
| `DAMPING_MIN_STEPS` | Minimum frames spent in damping mode | `25` (0.50 s) | `25 ~ 60` | **Higher**: longer, calmer pause on the ground; **Lower**: snappier recovery (`25` = 0.5 s compact, `50` = 1.0 s calm) |
| `DAMPING_MAX_STEPS` | Maximum frames waiting to settle in damping mode | `100` (2.0 s) | `65 ~ 250` | Safety cap if the robot keeps sliding under continuous external drag; set to `DAMPING_MIN_STEPS + 40~100` |
| `PREPOSE_STEPS` | Smooth PD pre-positioning duration before policy handoff | `50` (1.0 s) | `10 ~ 50` | **Higher**: slower, gentler joint transition and lower torque spikes; **Lower**: faster handoff (`10` = 0.2 s brisk, `20~50` = very smooth) |
| `DAMPING_SCALE` | Multiplier on nominal actuator `kd` during damping | `8.0` | `5.0 ~ 10.0` | **Higher**: thicker viscous damping on hips/knees/waist; above `12` may feel overly stiff |
| `DAMPING_MIN_KD` | Per-joint minimum `kd` floor (N·m·s/rad) during damping | `8.0` | `5.0 ~ 12.0` | Prevents low-`kd` small joints (shoulders/elbows/wrists/ankles) from flopping on impact |
| `DAMPING_KP_SCALE` | Soft neutral stiffness ratio toward `default_joint_pos` | `0.08` (8%) | `0.05 ~ 0.15` | **Higher**: keeps arms/legs neatly near neutral pose during long damping holds; **Lower** (toward `0`): softer ragdoll-like collapse, limbs may twist under gravity |

### Symptom-Driven Tuning Recipes

- **Legs still kick once before relaxing on a fall** → lower `DAMPING_TRIGGER` to `3` (0.06 s).
- **Arms or legs end up twisted after damping** → raise `DAMPING_KP_SCALE` to `0.12` and/or `DAMPING_MIN_KD` to `10.0`.
- **Robot feels too stiff / bounces slightly on impact** → lower `DAMPING_KP_SCALE` to `0.04 ~ 0.05` and `DAMPING_SCALE` to `5.0 ~ 6.0`.
- **Transition from lying to starting get-up looks abrupt** → increase `PREPOSE_STEPS` (e.g., `20 ~ 50`).
- **Pause on the ground feels too long before getting up** → decrease `DAMPING_MIN_STEPS` (e.g., `25 ~ 35`).

---

## 15-Scenario Stress-Test Evolution

### Test Protocol & Disturbance Conditions

All iterations were benchmarked on `g1_29dof` using `checkpoints/best/policy_best.pt` on `walk1_subject1` in real MuJoCo physics (`terminate_on_failure=False`, 50 Hz; 700 steps / 14 s per single-fall scenario, 900 steps / 18 s for the double-push scenario; **15 scenarios, 16 total falls**):

- **4 ground-start poses** (`pelvis z = 0.26 m`, `default_joint_pos`, zero initial velocity):
  - `start_prone` (+90° pitch, face-down), `start_supine` (-90° pitch, face-up), `start_left_side` (+90° roll), `start_right_side` (-90° roll).
- **10 single-push disturbances** (world-frame horizontal force applied to the pelvis for `0.20 s` / 10 control steps):
  - At `t = 2.0 s` (`steps 100..109`): `-850 N X`, `+850 N X`, `-1200 N X`, `+1200 N X`, `+850 N Y`, `-850 N Y`, `(+600, +600) N XY` (~849 N diagonal), `(-600, -600) N XY` (~849 N diagonal).
  - At `t = 5.0 s` (`steps 250..259`): `-850 N X`, `+850 N Y`.
- **1 double-push disturbance** (2 falls in one clip):
  - `-850 N X` at `t = 2.0 s` (`steps 100..109`) followed by `+850 N X` at `t = 8.0 s` (`steps 400..409`).

### Stage-by-Stage Comparison

| Stage | Recovery Rate | First-Attempt Get-up Rate | Mean Recovery Time (`t_rec`) | Mean Standing Drift (`hold_drift_m`) | Post-Rejoin Re-falls |
| --- | :---: | :---: | :---: | :---: | :---: |
| Baseline (running-rise filter only) | 15/15 (100%) | 7/16 (43.8%) | 3.47 s | 0.55 m | 0/15 |
| + Settled trigger / early retry / actual-yaw rejoin | 15/15 (100%) | 8/16 (50.0%) | 2.90 s | 0.37 m | 0/15 |
| + Damping mode (0.50 s) + soft PD pre-pose (0.20 s) | 15/15 (100%) | 11/16 (68.8%) | 2.99 s | 0.26 m | 0/15 |
| + Filter supine-direct rises (9 prone-via-roll rises) | 15/15 (100%) | 12/16 (75.0%) | 3.38 s | **0.07 m** | 0/15 |
| **+ Dedicated supine roll-over stage (13 roll-overs + 9 rises)** | **15/15 (100%)** | **15/16 (93.8%)** | 3.42 s | **0.09 m** | **0/15** |

*Note: Benchmark runs above used `DAMPING_MIN_STEPS = 25` (0.50 s) and `PREPOSE_STEPS = 10` (0.20 s). Increasing `PREPOSE_STEPS` (e.g., to `50` / 1.0 s) trades ~0.8 s of extra transition time for gentler pre-positioning torques.*

---

## Limitations & Scope

- **Playback-only, single environment**: requires `--num-envs 1` without `--termination` or `--world-model`; does not run during training or multi-env headless evaluation.
- **Policy generalization**: because the tracking policy is reused, reliable get-up requires a checkpoint that has seen get-up/ground-contact motions during training.
- **Robot-specific constants**: height thresholds (`0.56 / 0.67 / 0.757 m`) and foot collision sphere names (`*_foot{1..4}_collision`) target the G1 morphology.
