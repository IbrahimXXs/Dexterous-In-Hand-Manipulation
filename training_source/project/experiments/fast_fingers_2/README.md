# Fast-fingers 2: a wider motor fit, then C5 retrained with hand-speed fingers (EXPLORATORY)

**Label: EXPLORATORY throughout.** fast_fingers' pre-registered motor fit (F1) failed. This study widened that fit after seeing the failure and trained anyway, so **nothing here is a confirmatory test**. The criteria were still fixed in advance in `PLAN.md`, so that "promising" means something.

**Idea.** fast_fingers found why the simulated fingers are about 3.5× slower than the hand (actuator velocity damping), and a motor fit that matched the lag but not the index and thumb tracking (`../fast_fingers/README.md`). Its best points sat on the lower bounds of the grid's friction and damping. This study:
1. widens that grid;
2. checks whether the faster simulator shows the real hand's problems with frozen C5;
3. retrains C5 with the fitted motor.

**Status.**
- Plan written and hashed before any run: `PLAN.md`, sha256 `9744470b…` in `logs/plan.sha256`, hashed at 2026-11-29 02:09 +04.
- **Simulation and offline logs only.** The hand was never powered. Nothing was copied into the kit, and `experiments/fast_fingers/` is unchanged.
- **One training seed** (PPO seed 1) per trained policy. One evaluation seed (9961), 512 environments × 60 s per cell.

## Results at a glance

![Policies at setting K: survival at 60 s and turns per 30 s, fast and old simulator](figures/policies.png)

| Question | Answer (EXPLORATORY) |
|---|---|
| Did the wider fit pass? | **Lag yes, tracking no.** Lag with the cube 82 ms against the hand's 79 ms, but index and thumb tracking are 1.67× and 1.40× the hand's, so the old F1 band still **fails**. The lag was inside the plan's 55–103 ms window, so training went ahead. |
| Does the fast simulator show the real hand's drops? | **Partly.** Frozen C5 drops 2–4.5× more often than in the old simulator, but it still holds for 60 s from 0.773–0.896 of starts, against 0.31 (seed 1) and 0.11 (seed 3) on the hand, and the seed ranking is not reproduced. |
| Push or slip? | Old simulator: almost every drop is a SLIP (PUSH share 0–4%). Fast simulator: 32–50% of drops are PUSHes (a fingertip on the cube moving fast just before). |
| Did C5-FAST or C5s3-F beat C5s3 and C5s3-O? | **In the fast simulator, yes, both:** survival at 60 s 0.945 and 0.947 against 0.795 (C5s3) and 0.844 (C5s3-O), and faster turning (1.48× and 1.26×). **In the old simulator, no:** both turn the cube at less than half C5s3's rate (0.43× and 0.48×). |
| Winner | **C5s3-F**, by the plan's tie-break (larger survival gain): +0.152 against +0.150, one environment of 512. The data do not separate the two. |
| Step 4 | Offline kit-loader check **PASS**; [draft hardware protocol](../../../../docs/hardware_protocol_fast_fingers_DRAFT.md) (**not approved**) with [hashed predictions](predictions.md). |
| GPU hours | 11.7 of the ~15 budgeted (`results/gpu_hours.md`). |
| Needs the supervisor | Copying C5s3-F into the kit, a torque-off shadow run, a kit scheduling change, and the 20-attempt session itself. |

## Step 1: the wider fit

![Simulated ÷ real lag and tracking: old simulator, fast_fingers' F1 point, this study's wider fit](figures/fit.png)

**Grid** (fast_fingers' method, targets and distance D, reused by import; `scripts/fit2.py`). 576 points:
- Kp: SysID or the hand's measured slope;
- Kd ×{0, 0.1, 0.25}; passive damping ×{0, 0.1, 0.25}; armature ×{0.5, 1};
- delay 0–10 or 0–25 ms; setpoint interpolation on or off;
- friction loss ×{0, 0.1, 0.25, 0.5}.

**Contact knob: skipped** (PLAN §1). No measurement bounds the simulated contact softness for this cube and hand, so a contact knob would be unbounded tuning.

**Stage 1 (free air, function test stage 6).** The current simulator lags 380 ms here, against the hand's 95 ms. The 8 best points lag 60–90 ms (`results/fit.md`).

**Stage 2 (frozen C5 seeds 1 and 3 at setting K).** Selected by the smallest D (`results/fit.md`):

| | Lag with the cube | Index | Middle | Ring | Thumb |
|---|---|---|---|---|---|
| **Hand** (targets) | **79 ms** | **0.0169** | **0.0259** | **0.0257** | **0.0311** rad |
| Current simulator | 285 ms | 0.0690 | 0.0593 | 0.1245 | 0.1184 |
| fast_fingers F1 point | 80 ms | 0.0337 | 0.0252 | 0.0216 | 0.0437 |
| **Wider fit (selected)** | **82 ms** ✓ | 0.0283 ✗ | 0.0262 ✓ | 0.0242 ✓ | 0.0436 ✗ |

The selected point uses:
- the measured Kp, Kd × 0.1, passive damping × 0.25 and armature × 0.5;
- a 0–10 ms delay, setpoint interpolation on, and friction loss × 0.1.

**The old F1 band still fails:** index tracking is 1.67× the hand's (F1's point: 2.0×) and thumb 1.40× (1.4×). The lag (82 ms) is inside 55–103 ms, so by the plan's rule C5 was retrained with this motor. It is in `fitted_motor.json`, registered as `Mjlab-Leap-FastFingers2-{C5,EFFORT,A}` (`src/…/leap_right_fast_fingers/v2.py`; no existing task changed).

## Step 2: does the fast simulator show the real hand's problems?

![Frozen C5 at K: survival at 60 s (old, fast, real) and drops split into PUSH and SLIP](figures/pushslip.png)

Frozen C5 seeds at setting K (kit starts, 350 mA-equivalent effort), old vs fast simulator (`results/step2.md`):

| | Survival 10 / 20 / 60 s | Index MCP / PIP utilisation p95 | Command lead (rad) | Drops in 512 | PUSH share [95% CI] |
|---|---|---|---|---|---|
| **Real C5s1** | 0.50 / 0.44 / 0.31 | 0.97 / 0.92 | 0.036 | – | – |
| **Real C5s3** | 0.47 / 0.37 / 0.11 | 0.44 / 0.17 | 0.034 | – | – |
| Old, C5s1 | 0.967 / 0.951 / 0.949 | 1.00 / 0.61 | 0.101 | 26 | 0.04 [0.00, 0.12] |
| Old, C5s2 | 0.951 / 0.949 / 0.949 | 0.84 / 0.61 | 0.110 | 26 | 0.00 [0.00, 0.00] |
| Old, C5s3 | 0.965 / 0.955 / 0.951 | 0.90 / 0.28 | 0.112 | 25 | 0.04 [0.00, 0.12] |
| Fast, C5s1 | 0.910 / 0.848 / 0.773 | 0.81 / 0.86 | 0.052 | 116 | 0.50 [0.41, 0.59] |
| Fast, C5s2 | 0.926 / 0.918 / 0.896 | 0.73 / 0.71 | 0.053 | 53 | 0.32 [0.21, 0.45] |
| Fast, C5s3 | 0.869 / 0.855 / 0.795 | 0.64 / 0.30 | 0.043 | 105 | 0.38 [0.29, 0.48] |

- **Partly.** With fast fingers, frozen C5 drops 2–4.5× more often (60-s survival 0.773–0.896 against 0.949–0.951), but it still holds far longer than on the hand (0.31 and 0.11). The fast simulator does not reproduce the real drop rate.
- **Seed ranking:** on the hand, seed 3 held less than seed 1 at 60 s. In the fast simulator the two are close (0.795 vs 0.773), so the ranking is not reproduced.
- **Index load:** the fast simulator keeps the real ordering (seed 1 loads the index far more than seed 3) and brings seed 1's PIP close to the hand (0.86 against 0.92). Seed 3's index is still loaded more than on the hand.
- **Command lead:** the old simulator's fingers trail their commands by about 3× the hand's; the fast simulator's by 1.3–1.5×.
- **PUSH vs SLIP:** in the old simulator almost every drop is a SLIP (0–4% PUSH). In the fast simulator 32–50% of drops have a fingertip moving fast on the cube just before. So fast fingers do add a new way to lose the cube, consistent with the hypothesis that C5 commands far ahead of slow fingers and fast fingers then push the cube. The other half or more of the fast-simulator drops are still SLIPs.

## Step 3: C5 retrained with hand-speed fingers

(Figure: see "Results at a glance".)

Two policies were trained with the fitted motor, each with one PPO seed, and their final checkpoints evaluated:
- **C5-FAST:** C5's exact recipe from scratch, 3001 updates (Slurm job 341631).
- **C5s3-F:** C5s3 fine-tuned for 1000 updates in real_twin's fine-tune environment with the fitted motor (job 341632).

The controls are C5s3 and real_twin's C5s3-O (the same 1000-update fine-tune, old motor).

Results at setting K (`results/step3.md`; all settings and the other metrics are there):

| Policy | Fast sim: survival 60 s | Fast: turns per 30 s | Fast: PUSH share | Old sim: survival 60 s | Old: turns per 30 s | Old: quarter turns per cycle |
|---|---|---|---|---|---|---|
| C5s3 | 0.795 | 2.18 | 0.38 | 0.951 | 2.03 | 1.008 |
| C5s3-O | 0.844 | 2.26 | 0.45 | 0.957 | 2.11 | 1.027 |
| **C5s3-F** | **0.947** | 2.75 | 0.26 | 0.910 | 0.98 | 0.433 |
| **C5-FAST** | **0.945** | **3.23** | 0.29 | 0.939 | 0.87 | 0.448 |

The promising rule (PLAN §3; fast simulator, K, against C5s3):

| Candidate | Survival 60 s gain [95% CI] (≥ +0.05, CI > 0) | Turns ratio (≥ 0.90) | Survival vs C5s3-O (> 0) | PUSH share vs C5s3 (lower) | Promising |
|---|---|---|---|---|---|
| C5-FAST | +0.150 [+0.111, +0.191] ✓ | 1.481 ✓ | +0.102 ✓ | 0.29 vs 0.38 ✓ | **yes** |
| C5s3-F | +0.152 [+0.111, +0.191] ✓ | 1.260 ✓ | +0.104 ✓ | 0.26 vs 0.38 ✓ | **yes** |

- **Both are promising in the fast simulator.** Both hold the cube for 60 s from about 95% of starts, against C5s3's 0.795, and both turn faster.
- **The winner, C5s3-F, wins by one environment.** The plan's tie-break is the larger survival gain: +0.152 against +0.150, one environment of 512, with the same CI. C5-FAST turns faster (1.48× against 1.26×). These data do not separate the two; the rule was fixed in advance, so C5s3-F goes to Step 4.
- **The motor, not the extra training, makes the difference.** C5s3-O had the same 1000 updates with the old motor and holds 0.844 in the fast simulator.
- **Both are specialised to fast fingers.** In the old simulator they still hold the cube (0.910 and 0.939), but turn it less than half as fast as C5s3 (0.48× and 0.43×).
  - Their finger rhythm is somewhat lower (0.283 and 0.229 Hz, against 0.303). The larger loss is that they turn the cube less than half a quarter turn per finger cycle (0.433 and 0.448, against 1.008).
  - So their gait needs fingers that keep up with the commands.
  - Which simulator the real hand resembles for these policies is open. Its lag is like the fast simulator's (Step 1), but the fast simulator does not reproduce its drops (Step 2).
- **Stress presets (fast simulator, survival at 60 s, mean of the three presets):** C5s3-F 0.681, C5-FAST 0.684, against C5s3 0.416 and C5s3-O 0.467.
- **Command lead (fast simulator):** 0.042–0.043 rad for C5s3, C5s3-F and C5-FAST alike, against the hand's 0.034 (C5s3). Retraining did not change how far the commands run ahead of the fingers.
- **Where the faster turning comes from (fast simulator):** mostly a faster finger rhythm (C5-FAST 0.444 Hz and C5s3-F 0.396 Hz, against 0.356), with about the same quarter turns per cycle (1.058 and 1.047, against 1.027).

## Step 4: offline kit check and a draft hardware protocol

**Kit-loader check: PASS** (`results/kit_check.md`, `scripts/kit_check.py`; CPU only, and the hand was not used). The kit's unchanged `policy_runtime.LeapPolicy` loaded C5s3-F straight from its training folder; nothing was copied into the kit.
- **Interface:** the same as the kit's C5s3 folder.
- **Equivalence:** the kit's NumPy actor equals the training actor within 2.8e-5.
- **Replay** of 27 real C5 runs (18,515 steps):
  - the policy that actually ran reproduces its logged actions (5.7e-6), which validates the replay;
  - on the same observations, C5s3-F gives no non-finite action, and its largest executed step is the 1/24 rad bound;
  - `step` takes 0.14 ms median (p99 0.17 ms) against the 50 ms control period.

This checks software only. It says nothing about how C5s3-F would behave on the hand.

**Draft protocol:** [`docs/hardware_protocol_fast_fingers_DRAFT.md`](../../../../docs/hardware_protocol_fast_fingers_DRAFT.md). **DRAFT, not approved.**
- C5s3 vs C5s3-F, ABBA × 5, so 10 attempts each.
- Camera on, the final protocol's placement check, and the guards unchanged.
- The predictions are in [`predictions.md`](predictions.md), generated by `scripts/predictions.py` and hashed before any session (`logs/predictions.sha256`).

Running it needs the supervisor's approval for:
- copying C5s3-F into the kit;
- a torque-off shadow run;
- a kit scheduling change (a trial name and a plan). This study did not make it.

## Deviations and run notes

- **Command lead window and the real value.** The first Step 2 table (commit `45469ef`) left the real command lead blank and averaged the simulated lead from step 0. It was then computed from the hand's logs with real_twin's own `real_te` (|position − previous command| from step 10, all logged C5 runs), and the simulated lead was aligned to the same window. The change in the simulated values is below 0.001 rad.
- **fast_fingers' test.** `tests/test_fast_fingers.py::test_nothing_registered_without_a_fitted_motor` asserted that no task name starts with `Mjlab-Leap-FastFingers`. The FastFingers2 tasks registered here made it fail, so it now checks fast_fingers' own prefix `Mjlab-Leap-FastFingers-`. `tests/test_fast_fingers_2.py` checks that the new tasks differ from their bases only in the motor.
- **Shared local GPUs.** Part of the evaluation ran on two local GPUs, one shared with another user's job. This changes the wall time only, and the GPU-hour count includes it in full.
- **Kit-check criterion.** The first draft of `scripts/kit_check.py` counted policy targets beyond the kit's hardware limits as a failure. The kit's bridge clips every command to those limits (minus a margin), and the policy that ran on the hand would have been clipped on 90% of its steps, so that count is now reported as a description, not a criterion.
- **Predictions hash.** `predictions.md` was first hashed at 07:04:22. A link was then added by hand, which broke the hash, so the link was moved into `scripts/predictions.py`, the file regenerated and hashed again at 07:04:33 (`logs/predictions_hashed_at.txt`). Its content is otherwise unchanged, and no hardware session has run.
- **Tests.** Training suite: 120 passed, 1 failed. The failure, `tests/test_estimation_env.py::test_actor_observation_layout`, is not caused by this study:
  - it has failed in this working copy since 18 Nov, on `main`;
  - it fails here even with the FastFingers2 tasks unregistered;
  - it passes in a clean checkout of this branch (all 5 tests of that file).
  Its cause is something in this working copy that is not under version control; it was not investigated further. Root suite: 83 passed. `check_numbers.py` and `check_links.py` pass.

## GPU hours

From `results/gpu_hours.md` (`scripts/gpu_hours.py`):

| Item | Hours |
|---|---|
| fit stage 1 (576 points, free air) + environment builds (estimated 3 min) | 0.07 |
| fit stage 2 (8 points + current, with the cube) | 0.29 |
| C5-FAST training (3001 updates, Slurm) | 4.38 |
| C5s3-F fine-tune (1000 updates, Slurm) | 1.39 |
| evaluation (60 items, 512 environments × 60 s; local and Slurm) | 5.54 |
| **Total** | **11.7** |

The evaluation count includes items that shared a local GPU in full, so it over-counts rather than under-counts.

## Files

| Path | What |
|---|---|
| `PLAN.md`, `logs/plan.sha256`, `logs/plan_hashed_at.txt` | the plan (EXPLORATORY) and its hash |
| `fitted_motor.json` | the selected motor; read by `src/…/leap_right_fast_fingers/v2.py` (tasks `Mjlab-Leap-FastFingers2-*`) |
| `scripts/fit2.py` | Step 1: stage 1 (576 points, free air), stage 2 (with the cube), selection → `results/fit_stage1.json`, `fit_stage2.json`, `fit.{json,md}` |
| `scripts/sbatch_train.sh`, `scripts/finetune2.py` | Step 3 training: C5-FAST (`scripts/train.py`, unchanged) and C5s3-F (fine-tune) |
| `scripts/eval_ff2.py`, `scripts/sbatch_items.sh`, `items/eval.json` | evaluation worker (harness unchanged; records contacts and finger speeds) → `results/items/*.json` (the traces in `data/` are not committed) |
| `scripts/analyse_ff2.py` | `step2` → `results/step2.{json,md}`; `step3` → `results/step3.{json,md}` |
| `scripts/kit_check.py` | Step 4: offline kit-loader check → `results/kit_check.{json,md}` |
| `scripts/predictions.py`, `predictions.md`, `logs/predictions.sha256`, `logs/predictions_hashed_at.txt` | Step 4: predictions for the draft hardware session, from the simulation results, hashed before any session; also `results/protocol_sensitivity.json` (10-vs-10 Fisher resolution) |
| `../../../../docs/hardware_protocol_fast_fingers_DRAFT.md` | Step 4: draft hardware protocol (not approved) |
| `scripts/figure.py` | `figures/{fit,pushslip,policies}{,_dark}.png` |
| `scripts/gpu_hours.py` | `results/gpu_hours.{json,md}` |
| `logs/` | fit, training and evaluation logs |
