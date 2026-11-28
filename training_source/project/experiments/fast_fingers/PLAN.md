# Fast-fingers: why the simulated fingers are slow, a motor fit, and C5 retrained with hand-speed fingers (pre-registered plan)

Written 29 Nov 2026 before any fit or training. Hashed in `logs/plan.sha256` (time in `logs/plan_hashed_at.txt`) and
committed before Step 1. Not edited after hashing; deviations go in the README.

**Labels.** Simulation and offline log analysis only; the hand is never powered. One training seed for everything
trained (PPO seed 1). F1, F2 and F3 are pre-registered. The drop forensics and the step-response comparison are
exploratory.

## 0. What was checked before this plan (Step 0)

### 0.1 What the simulator uses

C5 and every later task build the hand from `leap_right_constants.py` with no gain profile. `LEAP_RIGHT_GAIN_PROFILE`
is unset in every training and evaluation script, so the per-joint SysID constants apply.

- **Actuator:** mjlab `IdealPdActuator`: τ = Kp (q_target − q) + Kd (0 − q̇), clipped to the effort limit. So the D
  term damps the **measured joint velocity**.
- **Gains:** Kp = 0.53 Nm/A × 800 mA/rad × stiffness scale; Kd = 0.53 × 200 mA/(rad/s) × damping scale. The rot
  joints have a further 0.75 on both.
  - Per joint, Kp = **1,087–1,590 mA/rad** and Kd = **70–248 mA/(rad/s)**.
  - So **Kd/Kp is 0.055–0.163 s**, not 0.25 s: the per-joint scales change the ratio of the base constants.
- **Passive joint damping:** b = 0.03 Nm·s/rad (`right_hand.xml` default), randomised ×0.6–1.6 by `dr_motor_damping`
  (field `dof_damping`).
- **Armature:** 288.35² × 1.7e-8 kg m² × per-joint scale = 0.00095–0.0043 kg m², randomised ×0.7–1.3.
- **Friction loss:** 10% of the 550 mA torque × per-joint scale.
- **Delay and ramping:** action delay of 5–15 physics steps of 5 ms (25–75 ms); the setpoint is interpolated over the
  10 substeps of each 50 ms step.

### 0.2 What C5-HW-V2's fit varied

Its "damping scale" is `dr_motor_damping` = the passive `dof_damping` b only. It never touched the actuator's Kd (the
200 mA/(rad/s) term), Kp or the armature. With b/Kp ≈ 0.04 s, it could remove at most about 40 ms of lag.

### 0.3 What the hand's gains mean

The kit writes P = 600, I = 0, D = 150 in operating mode 5 (H1 profile, `hand.env`). From the ROBOTIS X-series e-Manual:
- KPP = P/128 = 4.69 and KPD = D/16 = 9.38.
- In mode 5 the PID output is a desired current, capped by Goal Current.
- The manual does not state the derivative's time base or the error units.

Converting with the error in encoder pulses (4096 per revolution = 651.9 per rad), the velocity in 0.229 rev/min units
(41.7 per rad/s) and 1 mA output units gives:
- Kp = 3,056 mA/rad and Kd = 391 mA/(rad/s);
- with Kt = 0.93 N·m / 1.80 A = 0.517 Nm/A, exactly the kit's `H1.json` MuJoCo numbers (1.580 Nm/rad, 0.202 Nm·s/rad).

**But the hand does not behave like that.** The 20 Nov audit measured its quasi-static current-per-error slope at
**1,298–1,522 mA/rad** (`audit/20261120/current_vs_error.json`), half the converted Kp and close to the simulator's
Kp. So the register-to-physics mapping is uncertain by about 2×, and the fit uses the hand's measured behaviour, not
the register conversion.

### 0.4 Analytic check: does the damping ratio explain the slow simulator?

For a PD joint whose D term damps the measured velocity, tracking a ramp lags by exactly **(Kd + b)/Kp** at steady state.
- **Per joint:** (Kd + b)/Kp = 0.104–0.220 s, median **0.166 s**.
- **Plus** the mean action delay (50 ms) and the half-step setpoint ramping (about 25 ms): about **0.24 s**.
- **Measured:** 218–282 ms in C5-HW-V2's grid and about 280 ms in the audit, with C5 in contact; 364 ms in free air,
  where the stage-6 commands are slow ramps.
- **The linear step response (no delay, no saturation):** time to 63% of 117–220 ms, median 167 ms.

**Answer.** Yes, the velocity-damping ratio is the main cause: about two-thirds of the simulated lag. The rest is the
action delay and the setpoint ramping. The ratio that matters is (Kd + b)/Kp per joint, not the 0.25 s of the base
constants.

For the hand to lag only about 80 ms in total, its effective velocity damping during tracking must be at most about
(0.08 − delay) × Kp. That is a third or less of the simulator's. This would follow if the Dynamixel's D term acts on
the error derivative rather than on the measured velocity; the manual does not say. Expected direction of the fit:
- Kd scale ≤ 0.25;
- a short delay;
- possibly no setpoint ramping.

## 1. Fast-simulator task variant

The fitted parameters go into a **new** task package,
`src/in_hand_rotation_mjlab/tasks/hand_cube/config/leap_right_fast_fingers/`. No existing task, constant or harness
file changes.

| Task id | What it is |
|---|---|
| `Mjlab-Leap-FastFingers-EFFORT` | `Mjlab-Leap-C5HW-EFFORT` with the fitted motor (setting K, 350 mA) |
| `Mjlab-Leap-FastFingers-A` | `Mjlab-Leap-RetV1-A` with the fitted motor (the default actuator conditions) |
| `Mjlab-Leap-FastFingers-C5` | `Mjlab-Leap-GRV2-C5` with the fitted motor (C5's exact training recipe and PPO settings) |

What a variant changes: the per-joint actuator Kp and Kd, the armature, the friction loss, the passive-damping
randomisation range, the action-delay range, and setpoint interpolation on/off. Nothing else. The effort limit and its
randomisation stay each task's own (350 mA-equivalent at K).

## 2. F1: fit the motor (Step 1, pre-registered)

### 2.1 Parameters and physical bounds

Each is a scale on the per-joint SysID value unless stated.

| Parameter | Grid | Bounds and why |
|---|---|---|
| Kp | `sysid` (current) or `measured` (each joint's slope in `current_vs_error.json` × 0.53 Nm/A) | within ±30% of the measured slope |
| Kd (actuator, on velocity) | 0, 0.1, 0.25, 0.5, 1.0 | 0 (D on the error adds no ramp lag) to the current value |
| Passive damping b | 0.25, 1.0 | ≥ 0 |
| Armature | 0.5, 1.0 | not below half the reflected rotor-inertia estimate |
| Action delay | 0–10, 0–25, 25–75 ms | the hand's USB + bus latency is a few ms; 75 ms is the current maximum |
| Setpoint interpolation | on, off | off = the kit's step write every 50 ms |
| Friction loss | 0.5, 1.0 | ≥ 0 |

That is 2 × 5 × 2 × 2 × 3 × 2 × 2 = **480 points**.

### 2.2 Targets

- **Free-air lag:** the 17 Nov function test, stage 6 (no cube, 20 Hz), per joint, from the audit's estimator
  `lag_position`. Median 95 ms, 50–125 ms per joint (`c5_hw_v2/results/response_fit.json["functest"]`).
- **Lag with the cube:** C5's completed 20 Nov runs, per joint (`audit/20261120/lag_summary.json["C5"]`): median 79 ms,
  62–85 ms.
- **Tracking error per finger:** the median |q_k − c_k−1| while held, from step 10, on every C5 seed 1 and seed 3 log
  of 18–25 Nov (`real_twin/results/twin.json` "tracking_quantiles", 50th percentile): index 0.0169, middle 0.0259,
  ring 0.0257, thumb 0.0311 rad.
- **Descriptive:** a joint model fitted on fast-simulator rollouts (real_twin's `models.py`/`gap.py`, unchanged
  architecture). Its 10-step open-loop error on the held-out 25 Nov windows, against f_real 0.0138 and f_sim 0.0842 rad.

### 2.3 Method (coarse-to-fine, fixed here)

- **Stage 1, free air, all 480 points.** The function test's stage-6 commands are replayed with the cube 0.5 m below
  the hand, as in C5-HW-V2's `functest_sim`.
  - One environment per point: Kp, Kd, the damping, armature and friction fields, and the delay are written per
    environment. Interpolation needs one run per setting.
  - Score: Σ_j |lag_sim,j − lag_hw,j| (free air). The **8 lowest** go to stage 2.
- **Stage 2, with the cube.** For the 8 points and for the current simulator:
  - frozen C5 seeds 1 and 3 at setting K, 256 environments × 600 steps each, evaluation seed 9601;
  - recorded with the c5_hw_v1 harness rollout plus per-step positions and commands;
  - lag per joint with the audit's estimator (32 environments alive throughout); tracking per finger.
- **Selection:** the stage-2 point with the smallest D = |ln(lag_K / 0.079)| + mean over fingers of
  |ln(track_f / track_real,f)|. lag_K is the median over joints of the per-joint lag with C5 at K.

**F1 passes if the selected point has lag_K within ±30% of 79 ms (55–103 ms) AND per-finger tracking within ±30% of the
real value on all 4 fingers.**
- If F1 fails: stop, write up what limits the fit, and go to the final write-up. No training.
- **Expected:** pass, with Kd ≤ 0.25 and a short delay. A risk: tracking error is also shaped by contact and by the
  policy, so it may not reach the hand's level even with a fast motor.

## 3. F2: does the fast simulator show the real hand's problems? (Step 2, pre-registered)

- **Rollouts:** frozen C5 seeds 1, 2 and 3 at setting K in the old (`Mjlab-Leap-C5HW-EFFORT`) and the fast
  (`Mjlab-Leap-FastFingers-EFFORT`) simulator. One evaluation seed, **9951, 512 environments × 60 s**.
- **Real side:** real_twin's (`real_twin/scripts/analyse_twin.py`): every C5 seed 1 (16) and seed 3 (19) log of 18–25 Nov.

Measures:
- **(a)** Per-joint tracking error while held: Wasserstein-1 to the real distribution, mean of seeds 1 and 3, as real_twin T2.
- **(b)** Index MCP and PIP utilisation at the 95th percentile (|actuator force| / effort limit, the 350 mA-equivalent;
  first episode, alive). Real: seed 1 0.97 / 0.92 of the limit, seed 3 0.44 / 0.17.
- **(c)** Descriptive: survival at 10, 20 and 60 s (real: seed 1 0.50 / 0.44 / 0.31, seed 3 0.47 / 0.37 / 0.11); quarter
  turns per cycle (`gait.py` unchanged).

**F2 passes if both:**
1. (a) the fast simulator is closer than the old one on **≥ 12 of 16 joints**;
2. (b) in the fast simulator, seed 1's p95 exceeds seed 3's on **both** index MCP and index PIP.

**Drop forensics (exploratory, simulation only).** For each environment whose first episode ends by a drop
(termination `cube_fell` or `cube_pose_deviation`), look at the last 10 steps (0.5 s) before it:
- **PUSH:** a finger whose fingertip touches the cube (`fingertip_cube_contact`) at some step in that window has a
  joint speed ≥ 1.5 rad/s at that step or the next.
- **SLIP:** otherwise, including fingertip contact lost with no fast finger.
- Reported: PUSH and SLIP shares per seed, old vs fast simulator.
- Limitation: only fingertip contacts are sensed (not finger links).

## 4. F3: retrain with hand-speed fingers (Step 3; only if F1 passes; run even if F2 fails, labelled so)

- **C5-FAST:** `Mjlab-Leap-FastFingers-C5`, from scratch, C5's exact recipe and PPO configuration (`Mjlab-Leap-GRV2-C5`:
  reward, curriculum, randomisation, 239-grasp resets, yaw clip, 3001 updates, 4096 environments, zero-initialised actor
  output), PPO seed 1. **The final checkpoint is used.**
- **C5s3-F:** `C5_seed3/model_3000.pt` fine-tuned for 1000 updates. The environment is real_twin's fine-tune
  environment (C5's with the 350 mA-equivalent effort range, penalties frozen at C5's final weights), with the fitted
  motor. PPO seed 1, final checkpoint.
- **C5s3-O:** real_twin's control (the same 1000 updates in the old simulator), reused unchanged
  (`logs/rsl_rl/real_twin_C5s3_O/…/model_3999.pt`, sha256 ad7c60ab).
- **Evaluation:** C5 seeds 1–3, C5-FAST, C5s3-F and C5s3-O in both simulators, at K, A and the three stress presets.
  - The fast simulator off K is `Mjlab-Leap-FastFingers-A`.
  - Evaluation seed 9951, 512 environments × 60 s; Step 2's K cells are reused for the C5 seeds.
  - Metrics: the pt_student metrics (turns per 30 s, survival at 30 and 60 s, jam proxy, rhythm, quarter turns per
    cycle, mean |Δcommand|), plus the PUSH/SLIP shares and the command lead, the mean |command − position| while alive.
  - Bootstrap 95% CIs over environments, `default_rng` streams per (cell, purpose), base 20261129.

**F3 passes if C5-FAST or C5s3-F, against C5s3, in the fast simulator at K, meets all of:**
- survival at 60 s ≥ C5s3 + 0.05, with the CI of the difference > 0;
- turns per 30 s ≥ 0.90 × C5s3;
- survival at 60 s > C5s3-O's.

The old simulator is reported too (descriptive). If both pass, the "winner" for Step 4 is the one with the larger
survival gain.

## 5. Step 4 (only if F3 passes)

- An offline check that the kit's loader (`policy_runtime.LeapPolicy`) runs the winner on replayed real
  observations, and its latency. Nothing is copied into the kit.
- `docs/hardware_protocol_fast_fingers_DRAFT.md` (DRAFT, needs supervisor approval): C5s3 vs the winner, ABBA × 5,
  camera on, the same placement check, guards unchanged, predictions hashed before the session.

## 6. Budget and reporting

- **GPU budget:** about 15 GPU hours. If it is reached, stop and write up.
- **Figures** (README style, light and dark):
  1. step response: real vs old vs fast simulator;
  2. tracking-error distributions;
  3. push vs slip shares;
  4. the policy comparison.
- Study README, research-log row, a REPORT section, NUMBERS rows; all tests and both checkers pass; nulls written plainly.
