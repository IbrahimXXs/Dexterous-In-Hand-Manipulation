# Real-twin: ground the simulator's joints in the hand's own logs (pre-registered plan)

Written 28 Nov 2026, before any model is fitted or any simulation is run for this study. Hashed in
`logs/plan.sha256` (time in `logs/plan_hashed_at.txt`) and committed before Step 1. Not edited after hashing;
deviations go in the README.

**Idea.** Grounded Action Transformation (Hanna & Stone, AAAI 2017) at the joint level, in the spirit of DexNDM's
joint-wise dynamics model (ICLR 2026). A forward model of the real joints (`f_real`, from the hand's logs) and an
inverse model of the simulated joints (`g_sim`, from simulator rollouts) turn each policy command `a` into the
simulator command `a' = g_sim(history, f_real(history, a))`. Then the simulated joints move as the real ones would.
The cube physics is untouched.

**Labels.** Simulation and offline log analysis only; the hand is never powered. One training seed for everything
fitted or trained here (model initialisation seed 1, PPO seed 1). T1, T2 and T3 are pre-registered. Everything
marked *descriptive* or *exploratory* is not a test.

## 0. What was read and what it fixes

- **Kit settings across sessions.**
  - Every physical log from 18, 20, 24 and 25 Nov stores `run_meta_json` with `gain_profile` H1 and
    `current_limit_ma` 350. That is the current `configs/hand.env` (H1, 350 mA, abort 450 mA, tracking-error
    abort 0.65 rad, velocity abort 8 rad/s, command step 0.05 rad, temperature 60 °C).
  - The guard values in `hand.env` are the same in every commit since 17 Nov.
  - `kit/deploy_direct.py`'s control path (read, guards, clip to `_HW_LIMIT_LO/HI` ± 0.01 rad margin, write) did not
    change between sessions; the later commits only added logging and monitors.
  - The 17 Nov logs have no `run_meta_json`, so their settings cannot be confirmed from the log itself.
  - **Decision: use only the sessions whose logs confirm the current settings: 18, 20, 24 and 25 Nov** (66 physical
    logs: 5 + 37 + 18 + 6; the 8 logs of 17 Nov are excluded). No setting input is needed.
- **Guards** (`deploy_direct.py`, checked every 20 Hz step; any trip disables torque and ends the run):

  | Guard | Condition | Computable from positions and commands? |
  |---|---|---|
  | Current | max \|current\| > 450 mA | **no** (needs current) |
  | Temperature | ≥ 60 °C | **no** |
  | Velocity | max \|qd\| > 8 rad/s | yes (joint velocity) |
  | Tracking error | max_j \|q_k − c_{k−1}\| > 0.65 rad, from step 10 | yes |
  | Command step | max_j \|c_k − c_{k−1}\| > 0.05 rad (policy command) | yes |

  Stall recovery (current ≥ 300 mA and tracking error ≥ 0.15 rad for 5 steps) is off in `leap.sh`, and no log
  has a recovery. It is not mirrored.
- **What the guards did on the real hand.**
  - C5 seed 1 stopped on a guard in 9 of 16 attempts (20 + 24 Nov): eight current trips and one tracking-error
    trip at 09:46 on 20 Nov, whose message predates the logging patch.
  - C5 seed 3 had 0 stops in 18 attempts (24 + 25 Nov).
  - Feasibility check, done before this plan: the three computable guards **never exceed their thresholds in any
    logged sample of the 34 C5 logs.** The largest tracking error is 0.648 rad, the largest speed 4.4 rad/s, and
    the largest command step 0.0417 rad (= 1/24).
  - So, measured with the mirrorable guards, the real ordering is 0 events against 0. The stops that separate the
    seeds are current trips, which no position/command mirror can see. **Expected: the T2 ordering criterion
    fails** unless the grounded sim produces tracking errors larger than the real hand ever showed.
- **Joint order and units.** Everything is in the simulator's joint order (`if_mcp, if_rot, if_pip, if_dip, mf_…,
  rf_…, th_cmc, th_axl, th_mcp, th_ipl`), mapped from hardware order with `deploy_direct._hw_to_server`. Positions
  and commands are in rad on both sides.
  - Real: `q_hw` (encoder) and `command_hw` (the clipped command written).
  - Simulator: position = `joint_pos + encoder_bias` (the encoder reading the policy sees); command = the action
    term's `_target` (the policy's own command, which its observation reports).
- **Action term** (`HwLimitedJointPositionDeltaAction`): command_t = command_{t−1} + 1/24 · tanh(u). It is clipped
  to the kit's approved limits, linearly interpolated over the 10 physics substeps from the previous target, and
  the encoder bias is subtracted before the setpoint reaches the actuator.
  - The simulator also randomises action delay (5–15 substeps nominal, 14–20 in `high_delay`), damping (×0.6–1.6),
    PD gains (±10%) and effort limits per environment.
  - So `g_sim` is an average inverse over that randomisation.
- **Harness, unchanged:** `c5_hw_v1/scripts/eval_items.py` (`rollout`, `summarise`, jam proxy) under
  `c5_hw_v2/scripts/eval_items.py` (`setup`, setting K = kit starts; actuator `effort` = 350 mA-equivalent effort
  range, task `Mjlab-Leap-C5HW-EFFORT`; `default` = `Mjlab-Leap-RetV1-A`), presets of `scratch_study/evaluation.py`,
  and `gait_efficiency/scripts/gait.py`.
- **Reused:** `seed_jury/scripts/real_replay.py`'s kit imports (`deploy_direct` joint maps and limits, the
  `dynamixel_sdk` import stub).

## 1. Data

**Real.** The `physical_*.npz` logs of 18, 20, 24 and 25 Nov, all policies (C5, C5s3, A3, R1, P0, M400, hwlim A/C):
`q_hw`, `command_hw`, `qd_hw`, `current_ma`, `elapsed_s`, mapped to simulator order.

- **Gate** (before any fit): the recomputed max_j |q_k − c_{k−1}| must equal the logged `tracking_error_rad` to
  ≤ 1e-5 rad at every step; otherwise stop and report.
- **Test set:** the whole 25 Nov session (6 logs, all C5 seed 3).
- **Training/validation:** the 18, 20 and 24 Nov logs, split by run. In each session, 20% of the runs (rounded
  up), drawn with `numpy.random.default_rng(20261129)`, form the validation set.
- **Sample** at step k (k ≥ 3, k + 1 < T): the joint's own q_k, q_{k−1}, q_{k−2}, c_{k−1}, c_{k−2}, c_{k−3} and the
  next command c_k; target Δq = q_{k+1} − q_k.
  - Timing: a sample is excluded if any interval between steps k−3 and k+1 (k+10 for the 10-step error) is outside
    [0.03, 0.075] s. The excluded share is reported.

**Simulator.** Setting K and setting A, nominal preset, 1200 steps, C5 seeds 1, 2 and 3 (the deployed checkpoints
of `grasp_rotation_v2/deploy/policies`, hash-checked).

- 256 environments per (setting, seed) at evaluation seed 9701, and 64 at seed 9702 (validation).
- **Action noise:** Gaussian noise on the policy's pre-squash output, a standard deviation per environment drawn
  equally from {0.1, 0.3, 1.0}.
  - The 1.0 group exists for `g_sim`'s coverage; `f_sim` uses only the 0.1 and 0.3 groups ("small noise").
- First episode of each environment only (no transition crosses a reset).
- Recorded per step: encoder position, policy command, the setpoint sent (true units), and joint velocity.

## 2. Models

- **Inputs, per joint** (only what both worlds have):
  - x = [q_k, q_k − q_{k−1}, q_{k−1} − q_{k−2}, c_{k−1} − q_k, c_{k−2} − q_k, c_{k−3} − q_k, c_k − q_k, one-hot(joint, 16)];
  - output Δq_{k+1}.
- **Network:** MLP 23 → 128 → 128 → 1 (SiLU), standardised inputs and output. Adam (lr 1e-3), batch 4096, at most
  60 epochs, early stopping on validation one-step MSE (patience 5). Initialisation seed 1.
- **`f_real`:** fitted on the real training split.
  - A per-finger variant (four networks, one-hot of 4 joints) replaces the shared one **only if** its validation
    10-step error is at least 10% lower.
- **`f_sim`:** the same architecture, fitted on the setting-K simulator data (noise 0.1 and 0.3). Validation on
  seed 9702.
- **`g_sim`** (inverse), one per actuator (`effort` from setting K, `default` from setting A):
  - x' = [q_k, q_k − q_{k−1}, q_{k−1} − q_{k−2}, s_{k−1} − q_k, s_{k−2} − q_k, s_{k−3} − q_k, Δq_desired, one-hot] →
    s_k − q_k, where s is the setpoint actually sent;
  - same network, all noise groups.

## 3. T1: the joint-level gap (Step 1, pre-registered)

On the 25 Nov test runs, with each model fed the real history and the real commands:

- **One-step error:** |Δq̂_{k+1} − Δq_{k+1}|.
- **10-step open-loop error:** |q̂_{k+10} − q_{k+10}|. From step k, the model's own predictions replace the real
  positions in its history; commands stay real.
- **Statistic:** mean absolute error over all valid (k, joint) samples, pooled.
- **95% CIs:** cluster bootstrap over the 6 test runs (10,000 resamples, `default_rng(20261129)`). Reported pooled,
  per joint and per finger.

**T1 passes if, at both horizons, f_real's error is at least 20% lower than f_sim's (1 − MAE_real / MAE_sim ≥ 0.20)
and the CI of MAE_sim − MAE_real excludes 0.**

- If T1 fails: stop. Write up "the gap is not in the joint dynamics" (it is then contact or friction), and go to
  the final write-up.
- **Expected direction:** pass. The 20 Nov audit measured a joint lag of about 280 ms in the simulator against
  about 80 ms on the hand.
- **Diagnostic (descriptive):** per joint, the real |current_ma| / 350 against the simulator's actuator utilisation
  (|force| / that environment's effort limit, the 350 mA-equivalent) for C5 seeds 1 and 3 at K (Section 5 old-sim
  rollouts). Real samples: while held, from step 10. Reported: median, 95th percentile, share ≥ 0.98.

## 4. Grounded simulator (Step 2)

- **Wrapper.** `experiments/real_twin/scripts/twin.py`. No existing harness or environment file changes. It
  registers derived task ids at run time whose action term is the task's own, wrapped. At each 20 Hz step, with
  q_k read before the step:
  1. the policy's command c_k is computed exactly as before, and stays the policy's observation;
  2. q*_{k+1} = q_k + f_real(x(q history, policy-command history, c_k));
  3. s_k = q_k + g_sim(x'(q history, sent-setpoint history, q*_{k+1} − q_k)), clipped to the term's joint limits;
  4. the physics substeps interpolate from s_{k−1} to s_k (true units, as the original term does with its target).
  - Histories reset with the environment: repeated current values.
- **Reported:** the share of joint-steps with |s_k − s_{k−1}| > 1/24 rad (outside the step band); the share clipped
  at a limit; the grounding error |q_{k+1} − q*_{k+1}|.
- **Unit test** (`tests/test_real_twin.py`): with an analytic invertible forward model used as both f_real and
  f_sim, and its exact inverse as g_sim, the wrapper returns the policy's command to 1e-6 for random histories.
  - Plus an environment check: the same seed and actions with and without the identity wrapper give the same
    joint positions within 1e-5 rad over 50 steps.

## 5. T2: does the grounded simulator predict the real hand? (Step 3, pre-registered)

- **Rollouts:** C5 seeds 1, 2 and 3, setting K, 512 environments × 60 s (evaluation seeds 9801 and 9802, 256 each),
  in the old simulator and the grounded simulator.
- **Real side:** every C5 seed 1 log (16: 20 and 24 Nov) and C5 seed 3 log (18: 24 and 25 Nov) of the included
  sessions. Seed 2 never ran on the hand.
- **Caveat:** f_real's training split contains the 20 and 24 Nov C5 runs; (a) is closed-loop and not fitted
  directly, but it is not out of sample.

Measures:

- **(a) Tracking error** |q_k − c_{k−1}| per joint while held: real from step 10 to the operator's drop time (else
  the run end); simulator from step 10 while the environment is alive in its first episode.
  - W1_j = mean over seeds {1, 3} of the Wasserstein-1 distance (real vs simulator samples of that seed, joint j).
  - Also reported on the 25 Nov runs alone (seed 3, out of sample).
- **(b) Gait:** rhythm and quarter turns per cycle with `gait.py` unchanged (held ≥ 20 s), against the real `held`
  values of `gait_efficiency/results/real_hand.json` (seed 3: 1.08, 0.30 Hz; seed 1: 0.73, 0.34 Hz). Descriptive.
- **(c) Guard-like events per minute:** the three computable guards of Section 0, mirrored on the simulator traces
  (tracking error > 0.65 rad from step 10; |qd| > 8 rad/s; policy-command step > 0.05 rad).
  - Rate = (environments with an event) / (exposure minutes up to the first event, the end of the first episode,
    or 60 s); 95% CI by bootstrap over environments.
  - Real rate: guard stops per minute of run time, all guards, and the same mirrors on the real traces.
  - Current and temperature cannot be mirrored.
  - **Exploratory, defined after the feasibility check:** a "near trip" (tracking error ≥ 0.5 rad on any joint,
    from step 10). It reached 0.5 rad in 7 of 16 seed 1 logs and 2 of 18 seed 3 logs.
- **(d) Survival** at 10, 20 and 60 s against the real fractions of attempts (descriptive; placement differs).
  - An attempt survives to t if it ran ≥ t and the cube was not dropped before t.
  - A guard stop or an interruption without a trial row ends survival at the run end.

**T2 passes if both:**

1. W1_j(grounded) < W1_j(old) for at least 12 of the 16 joints;
2. in the grounded simulator, seed 3's guard-like event rate (c) is lower than seed 1's, with the 95% CI of
   (seed 1 − seed 3) above 0. Zero events for both is not lower.

**Expected:** 1 passes, 2 fails (Section 0).

## 6. T3: polish C5s3 in the grounded simulator (Step 4; only if T1 passes; run even if T2 fails, labelled so)

- **Environment:** C5's training environment (`grv2_env_cfg("C5")`: reward, randomisation, resets from the
  239-grasp cache, yaw clip ±0.5 rad/s, terminations), with:
  - the 350 mA-equivalent effort range of `Mjlab-Leap-C5HW-EFFORT` (the actuator `g_sim` inverts), **without** that
    task's extra utilisation penalty;
  - the penalty curriculum frozen at C5's final weights (`grasp_rotation_v2.rollout.FINAL_CURRICULUM`), so that the
    reward is C5's from the first update rather than restarting the curriculum.
- **PPO:** GRV2-C5's configuration, 4096 environments, PPO seed 1, resumed with `scripts/train.py --checkpoint-file`
  from `grasp_rotation_v2/deploy/policies/C5_seed3/model_3000.pt` (sha256 c221af89…), for 1000 more updates (3000 →
  4000). The final checkpoint is used; there is no checkpoint selection.
  - **C5s3-G:** grounded (g_sim `effort`).
  - **C5s3-O** (required control): the same 1000 updates in the old simulator.
- **Evaluation:** C5s3, C5s3-G and C5s3-O in both simulators. Settings: K, A, and the three stress presets
  (heavy_slippery, high_delay, obs_noise_x3), with the grounded simulator using `g_sim` `default` off K. Seeds
  9901 and 9902, 256 environments each.
  - Metrics, as pt_student: turns per 30 s, survival at 30 and 60 s, jam proxy, rhythm, quarter turns per cycle,
    mean |Δcommand|, plus the guard-like event rate.
  - Bootstrap 95% CIs over environments, `default_rng` streams per (cell, purpose), base 20261129.
  - Caveat: under `high_delay` the preset's extra delay acts on the grounded setpoints, so that cell is a stressed
    grounded simulator, not a real-hand model.

**T3 passes (C5s3-G vs C5s3) if all of:**

- grounded simulator, K:
  - survival at 60 s ≥ C5s3 + 0.03, with the CI of the difference > 0;
  - turns per 30 s ≥ 0.95 × C5s3;
- old simulator, K:
  - survival at 60 s ≥ C5s3 − 0.02 (point estimate);
  - turns per 30 s ≥ 0.90 × C5s3.

C5s3-G vs C5s3-O is reported with the same measures (descriptive).

## 7. Step 5 (only if T3 passes)

- An offline loader check and latency of C5s3-G with the kit's `policy_runtime` on replayed real observations.
- `docs/hardware_protocol_real_twin_DRAFT.md`: C5s3 vs C5s3-G, ABBA × 5, camera on, the same placement check, guards
  unchanged; primary camera rev/min while held; secondary time to drop and guard stops; predictions from the
  grounded simulator, hashed before the session.
- Nothing is copied into the kit; supervisor approval is needed.

## 8. Budget and reporting

- **GPU budget:** about 15 GPU hours (Slurm job logs plus evaluation item times). If it is reached, stop and write
  up what exists.
- **Results:** `results/{gap,twin,sim}.{json,md}`.
- **Figures** (README style, light and dark):
  1. per-joint error, f_real vs f_sim;
  2. tracking-error distributions, real vs old vs grounded simulator;
  3. C5s3 vs C5s3-G vs C5s3-O.
- Study README, research-log row, a REPORT section, NUMBERS rows; all tests and both checkers pass.
- Nulls are written plainly.
