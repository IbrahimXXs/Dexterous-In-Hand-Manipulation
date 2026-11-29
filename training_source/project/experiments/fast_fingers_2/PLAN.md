# Fast-fingers 2: a wider motor fit, then C5 retrained with hand-speed fingers (plan; EXPLORATORY)

Written 29 Nov 2026 before any run of this study. Hashed in `logs/plan.sha256` (time in `logs/plan_hashed_at.txt`) and
committed before Step 1. Not edited after hashing; deviations go in the README.

**Label: EXPLORATORY throughout.** fast_fingers' pre-registered fit F1 failed. This study widens that fit after seeing
the failure and trains anyway, so nothing here is a confirmatory test. The criteria below are still fixed in advance,
so that "promising" means something.
- Simulation and offline logs only; the hand is never powered.
- One training seed (PPO seed 1).
- `experiments/fast_fingers/` (PLAN.md, results, models) is not edited.

## 0. Why

- fast_fingers matched the hand's lag (80 against 79 ms) and the middle and ring tracking.
- Index (2.0×) and thumb (1.4×) tracking missed the ±30% band.
- All 8 finalists sat on that grid's lower bounds for friction loss (× 0.5) and passive damping (× 0.25).
- In free air the fitted `if_mcp` stops 0.06–0.10 rad short of its command; the hand stops about 0.02 short. That looks
  like too much friction loss.
- The main hypothesis is untested: C5 learned to command far ahead of slow fingers, so the fast real fingers push the
  cube away. Only retraining tests it.

## 1. Step 1: the wider fit (about 1 GPU hour)

**Method, targets and distance:** fast_fingers' (`fast_fingers/scripts/fit_motor.py` and PLAN §2), reused by import.
The targets are:
- free-air lag: function test stage 6, median 95 ms;
- lag with the cube: C5 at K, 79 ms;
- tracking error per finger: index 0.0169, middle 0.0259, ring 0.0257, thumb 0.0311 rad;
- D = |ln(lag_K / 0.079)| + mean over fingers of |ln(track_f / track_real,f)|.

**Grid** (scales on the per-joint SysID values, as in fast_fingers):

| Parameter | Values |
|---|---|
| Kp | SysID, measured |
| Kd | × 0, 0.1, 0.25 |
| Passive damping b | × 0, 0.1, 0.25 |
| Armature | × 0.5, 1 |
| Action delay | 0–10, 0–25 ms |
| Setpoint interpolation | on, off |
| Friction loss | × 0, 0.1, 0.25, 0.5 |

That is 2 × 3 × 3 × 2 × 2 × 2 × 4 = **576 points**.

**Stages:**
1. Stage 1: free air, all 576 points.
2. The 8 points with the smallest Σ_j |free-air lag error| go to stage 2.
3. Stage 2: frozen C5 seeds 1 and 3 at setting K, 256 environments × 600 steps, seed 9601. The current motor is
   rerun as a reference.
4. Selection: the stage-2 point with the smallest D.

**Contact knob: skipped.**
- The remaining index and thumb error comes with contact.
- But no measurement bounds the simulated contact softness for this cube and hand.
- The cube-friction randomisation (0.6–1.4) changes slip, not how hard the fingers press.

So a contact knob would be unbounded tuning. It is left out, and the fit stays a motor fit.

**Reported:** the lag and per-finger tracking of the selected point against the hand, and pass or fail on the old F1 band
(lag within 55–103 ms and all 4 fingers within ±30%).

**Rule for Step 3:** train with the selected point **even if it misses the band, unless its lag is outside 55–103 ms**. If
the lag is outside, stop and write up.

**Fitted motor:**
- The selected parameters go to `experiments/fast_fingers_2/fitted_motor.json`.
- The existing `leap_right_fast_fingers` package gets a module that registers tasks from that file:
  - `Mjlab-Leap-FastFingers2-C5` (`Mjlab-Leap-GRV2-C5` + motor; C5's exact recipe);
  - `Mjlab-Leap-FastFingers2-EFFORT` (`Mjlab-Leap-C5HW-EFFORT` + motor; setting K);
  - `Mjlab-Leap-FastFingers2-A` (`Mjlab-Leap-RetV1-A` + motor).
- No existing task changes.

## 2. Step 2: does the fast simulator show the real hand's problems? (frozen C5, no training)

**Rollouts:** frozen C5 seeds 1, 2 and 3 at setting K in the old and the fast simulator, **seed 9961, 512 environments ×
60 s**. These six cells are also Step 3's K cells for the C5 seeds.

**Reported** (old and fast, against the real values of real_twin `results/twin.md` and `results/gap.md`):
- survival at 10, 20 and 60 s (real at 60 s: seed 1 0.31, seed 3 0.11);
- index MCP and PIP utilisation at the 95th percentile (|actuator force| / effort limit, the 350 mA-equivalent; real:
  seed 1 0.97 / 0.92, seed 3 0.44 / 0.17);
- the command lead, the mean |command − position| while alive (real_twin's tracking-error definition).

**Drop forensics** (fast_fingers PLAN §3, unchanged):
- A drop is a first episode that ends by any termination other than the time-out.
- In the last 10 steps (0.5 s) before it:
  - **PUSH:** a finger whose fingertip touches the cube (`fingertip_cube_contact`) at some step has a joint speed ≥
    1.5 rad/s at that step or the next.
  - **SLIP:** otherwise.
- Reported: the PUSH share of drops per policy, old vs fast, with a bootstrap 95% CI over the dropping environments.
- Limitation: only fingertip contacts are sensed.

## 3. Step 3: retrain with hand-speed fingers

- **C5-FAST:** `Mjlab-Leap-FastFingers2-C5`, from scratch.
  - C5's exact recipe: reward, curriculum, randomisation, 239-grasp resets, yaw clip and PPO settings (3001 updates,
    4096 environments, zero-initialised actor output).
  - PPO seed 1; **the final checkpoint**.
- **C5s3-F:** `C5_seed3/model_3000.pt` fine-tuned for 1000 updates.
  - Environment: real_twin's fine-tune environment (C5's, with the 350 mA-equivalent effort range and penalties frozen
    at C5's final weights) with the fitted motor.
  - PPO seed 1; final checkpoint.
- **Controls:** C5s3 and real_twin's C5s3-O (`logs/rsl_rl/real_twin_C5s3_O/…/model_3999.pt`, sha256 ad7c60ab), unchanged.
- **Evaluation:** C5 seeds 1–3, C5-FAST, C5s3-F and C5s3-O, in both simulators.
  - Settings: K, A and the three stress presets; the fast simulator off K is `Mjlab-Leap-FastFingers2-A`.
  - Seed 9961, 512 environments × 60 s.
  - Metrics: the pt_student metrics (turns per 30 s, survival at 30 and 60 s, jam proxy, rhythm, quarter turns per
    cycle, mean |Δcommand|), the PUSH share and the command lead.
  - Bootstrap 95% CIs over environments.

**"Promising"** (fixed here). C5-FAST or C5s3-F, against C5s3, in the fast simulator at K, meets all of:
- survival at 60 s ≥ C5s3 + 0.05, with the CI of the difference > 0;
- turns per 30 s ≥ 0.90 × C5s3;
- survival at 60 s > C5s3-O's;
- a lower PUSH share than C5s3 (point estimate).

If both qualify, the winner is the one with the larger survival gain. The old simulator is reported too.

## 4. Step 4 (only if promising)

- An offline check that the kit's loader (`policy_runtime.LeapPolicy`) runs the winner on replayed real observations,
  and its latency. Nothing is copied into the kit.
- `docs/hardware_protocol_fast_fingers_DRAFT.md` (DRAFT, needs supervisor approval): C5s3 vs the winner, ABBA × 5, camera
  on, the same placement check, guards unchanged, predictions hashed before the session.

## 5. Budget and reporting

- **GPU budget:** about 15 GPU hours. If it is reached, stop and write up.
- **Figures** (README style, light and dark): the fit, the PUSH/SLIP shares, and the policy comparison.
- Study README, research-log row, a REPORT section and NUMBERS rows; tests and both checkers pass. Exploratory labels
  everywhere; nulls written plainly.
