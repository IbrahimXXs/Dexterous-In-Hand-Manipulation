# Fast-fingers: why the simulated fingers are slow, and can a motor fit match the hand?

**Idea.** The simulated fingers lag the hand by about 3.5×: about 280 ms against 80 ms with C5 in contact (REPORT §8.1), and about 364 ms against 95 ms in free air (§8.3). Planned steps:
1. find the cause;
2. fit the motor to the hand's logs;
3. retrain C5 with hand-speed fingers.

**Status.**
- Pre-registered in `PLAN.md`: sha256 `8c61f632…` in `logs/plan.sha256`, hashed at 2026-11-29 01:11 +04, before any fit or training.
- **Simulation and offline logs only:** the hand was never powered, and nothing was copied into the kit.
- **One seed:** no training happened, because F1 failed and the plan stops there.
- F1 is pre-registered. Anything marked exploratory or descriptive is not a test.

## Results at a glance

| Question | Answer |
|---|---|
| Is the 0.25 s Kd/Kp ratio the cause? | **Mostly, but the ratio that matters is per joint:** (Kd + b)/Kp = 0.10–0.22 s, median 0.166 s, not the 0.25 s of the base constants. It is about two-thirds of the lag; the 25–75 ms delay and the setpoint ramping are the rest. |
| **F1** Can a motor fit match the hand? | **FAIL.** The lag matches (80 ms against the hand's 79 ms; the current simulator 285 ms), and so do middle and ring tracking. Index tracking is 2.0× the hand's and thumb 1.4×, outside the ±30% band. |
| F2, F3, Step 4 | **Not run.** The plan stops when F1 fails, so there was no retraining and no hand-test draft. |

## Step 0: the cause

**What the simulator uses** (`leap_right_constants.py`; no gain profile is set anywhere):
- an mjlab `IdealPdActuator`, τ = Kp (q_target − q) − Kd q̇. Its D term damps the **measured velocity**;
- per joint, Kp = 1,087–1,590 mA/rad and Kd = 70–248 mA/(rad/s) (800 and 200 times per-joint scales);
- passive damping b = 0.03 Nm·s/rad, randomised ×0.6–1.6;
- action delay 25–75 ms, and the setpoint interpolated over each 50 ms step.

**The lag, analytically.** A PD joint with velocity damping tracks a ramp (the policy's commands are ramps of at most 1/24 rad per step) with a steady lag of exactly (Kd + b)/Kp.
- Per joint that is **0.104–0.220 s**, median **0.166 s**.
- Adding the mean delay (50 ms) and half a step of ramping (25 ms) gives **about 0.24 s**, which matches the measured 218–282 ms.
- The pure step response reaches 63% in 117–220 ms (median 167 ms).

**Why C5-HW-V2's fit could not fix it.** Its "damping scale" was `dr_motor_damping`, the passive `dof_damping` b. It never touched the actuator's Kd, Kp or the armature, so it could remove at most b/Kp ≈ 0.04 s.

**The hand's gains** (`hand.env`: P = 600, I = 0, D = 150, operating mode 5). The ROBOTIS X-series e-Manual gives:
- KPP = P/128 and KPD = D/16;
- in mode 5 the PID output is a desired current, capped by Goal Current;
- it does not state the derivative's time base or the error units.

With the error in encoder pulses and the velocity in 0.229 rev/min units, that gives Kp = 3,056 mA/rad and Kd = 391 mA/(rad/s), the kit's `H1.json` MuJoCo numbers exactly. But the hand's measured current per unit of error is **1,298–1,522 mA/rad**, half that and close to the simulator's Kp. So the register-to-physics conversion is uncertain by about 2×, and the fit used the hand's measured behaviour.

**Implied by the hand's 80 ms:** its effective velocity damping during tracking is at most about a third of the simulator's. That is what one would see if the Dynamixel's D term acted on the error derivative rather than on the measured velocity; the manual does not say which.

## Step 1 (F1, pre-registered): the motor fit

![Free-air tracking and a command ramp: real hand vs old simulator vs fitted motor](figures/response.png)

**Grid.** 480 points (`results/fit_stage1.json`):
- Kp: SysID or the hand's measured slope;
- Kd ×{0, 0.1, 0.25, 0.5, 1}; passive damping ×{0.25, 1}; armature ×{0.5, 1};
- delay 0–10, 0–25 or 25–75 ms; setpoint ramping on or off; friction loss ×{0.5, 1}.

**Stage 1 (free air, function test stage 6).** The current simulator lags 380 ms here, against the hand's 95 ms. The best points lag **112–138 ms** (`results/fit_stage1.json`). All 8 finalists have Kd ≤ 0.25 and a delay of at most 25 ms.

**Stage 2 (with the cube: frozen C5 seeds 1 and 3 at setting K).** All 8 finalists are within the lag band (69–103 ms); none is within the tracking band on index and thumb (`results/fit.md`).

| | Lag (median over joints) | Index | Middle | Ring | Thumb |
|---|---|---|---|---|---|
| **Hand** (targets) | **79 ms** | **0.0169** | **0.0259** | **0.0257** | **0.0311** rad |
| Current simulator | 285 ms | 0.0691 | 0.0593 | 0.1244 | 0.1185 |
| **Selected point** | **80 ms** ✓ | 0.0337 ✗ | 0.0252 ✓ | 0.0216 ✓ | 0.0437 ✗ |

The selected point uses the measured Kp, Kd × 0.1, passive damping × 0.25, armature × 1, a 0–10 ms delay, no setpoint ramping and friction loss × 0.5.

**F1 fails:** the index and thumb tracking errors are outside ±30% of the hand's. As the plan requires, `fitted_motor.json` was not written, so no task variant is registered, and Steps 2–4 were not run.

![Tracking-error distributions per finger: real vs old simulator vs fitted motor](figures/tracking.png)

**Descriptive: the joint model of the fitted motor** (`results/ffast.json`). real_twin's joint model was fitted on rollouts of the fitted motor (f_fast) and scored on the held-out 25 Nov session:

| Model | 1-step error | 10-step error |
|---|---|---|
| f_fast (fitted motor) | 0.0050 rad | 0.0341 rad |
| f_sim (old simulator) | 0.0070 rad | 0.0842 rad |
| f_real (the hand's logs) | 0.0028 rad | 0.0138 rad |

The fitted motor's 10-step error is 59% lower than the old simulator's, but still 2.5× the hand model's.

## What limits the fit (exploratory)

1. **The fit sits on the lower bounds of its own grid.**
   - All 8 finalists use the lowest passive damping (× 0.25) and friction loss (× 0.5) allowed, Kd ≤ 0.25, and the two shortest delays.
   - Even so, free-air lag stays at 112–138 ms against the hand's 95 ms.
   - In free air the fitted `if_mcp` settles 0.06–0.10 rad short of its command; the hand settles about 0.02 short (figure above). That is consistent with friction loss (and gravity) that is still too large for this Kp.
   - So the hand appears to have less friction and damping than the pre-registered bounds allowed.
2. **The remaining index and thumb error comes with contact** (`results/tracking.json`, C5 seeds 1 and 3 at K, fitted motor):

   | Finger | Fingertip on the cube | Median error in contact | Median error free | Real hand overall |
   |---|---|---|---|---|
   | Thumb | 38% of steps | 0.069 rad | 0.035 rad | 0.031 rad |
   | Index | 22% of steps | 0.052 rad | 0.030 rad | 0.017 rad |
   | Middle | 9% of steps | 0.051 rad | 0.023 rad | 0.026 rad |
   | Ring | 2% of steps | 0.060 rad | 0.021 rad | 0.026 rad |

   - **Thumb:** its free-phase error matches the hand, so its excess comes while its fingertip is on the cube.
   - **Index:** it is still high when its fingertip is free. The contact sensor sees fingertips only, so contact through the index's other links may be part of it.
   - **So:** what is left is about how hard the simulated cube pushes back on the index and thumb (contact, friction, cube mass), or how hard the policy presses in simulation, not about how fast the motor moves.
3. **The hypothesis about the real drops was not tested.** It says C5 learned to command far ahead of slow fingers, and the fast real fingers then push the cube. The plan's F2 drop forensics and F3 retraining were conditional on F1.

## Deviations and run notes

- **Armature in the analytic step response.** The analytic step response (PLAN 0.4, README Step 0) used the per-joint armature scales of `leap_right_constants.py`. In the running simulator, the `dr_reflected_inertia` event overwrites the armature at startup with 0.7–1.3 × 0.00141 kg m² for every joint. This changes the step response's time to 63% but not the ramp lag (Kd + b)/Kp, which does not depend on the armature. The fit used the event's values.
- **Contact-buffer warnings.** Stage 1 (free air, 240 environments) printed 5 "narrowphase overflow" warnings. The cube is 0.5 m below the hand there, so the hand moves without contact. Stage 1 is a screening step; stage 2 and the selection use full environments with the cube.

## GPU hours

**0.7 GPU hours** of the about 15 budgeted, on one local GPU; nothing was trained (`results/gpu_hours.md`). The fit itself (stages 1 and 2) took 0.4 h, and the descriptive runs 0.3 h.

## Files

| Path | What |
|---|---|
| `PLAN.md`, `logs/plan.sha256` | pre-registered plan and its hash |
| `src/…/leap_right_fast_fingers/` (project) | the new task package: `motor.py` (motor override) and task registration, active only with a `fitted_motor.json` (not written: F1 failed) |
| `scripts/fit_motor.py` | F1: stage 1 (free air, 480 points), stage 2 (with the cube), selection → `results/fit_stage1.json`, `fit_stage2.json`, `fit.{json,md}` |
| `scripts/describe_fit.py` | tracking quantiles and contact split (`results/tracking.json`); joint model of the fitted motor (`results/ffast.json`, `models/f_fast.pt`) |
| `scripts/step_response.py` | response traces → `results/step_response.json` |
| `scripts/figure.py` | `figures/{response,tracking}{,_dark}.png` |
| `scripts/gpu_hours.py` | `results/gpu_hours.{json,md}` |
