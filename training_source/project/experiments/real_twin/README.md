# Real-twin: teach the simulator how the real motors move, from the hand's own logs

**Idea.** Grounded Action Transformation (Hanna & Stone, AAAI 2017) at the joint level, in the spirit of DexNDM's joint-wise dynamics model (Liu, Wang & Yi, ICLR 2026):
1. **`f_real`:** a forward model of the real joints, learned from every logged 20 Hz step of the hand.
2. **`g_sim`:** an inverse model of the simulated joints, learned from simulator rollouts.
3. **Grounded simulator:** each policy command `a` becomes the simulator command `a' = g_sim(history, f_real(history, a))`, so the simulated joints should move as the real ones do. The cube physics is untouched.

**Why.**
- In simulation, C5 holds the cube for 60 s in about 94% of kit starts (old simulator, setting K).
- On the real hand it did so in 31% of seed 1's attempts and 11% of seed 3's (`results/twin.md`).
- The real hand also ranked the seeds differently: seed 1 stopped on a guard in 9 of 16 attempts, seed 3 in 0 of 19.

**Status.**
- Pre-registered in `PLAN.md`: sha256 `7c569831…` in `logs/plan.sha256`, hashed at 2026-11-28 22:12 +04, before any model was fitted or any simulation was run.
- **Simulation and offline logs only:** the hand was never powered, and nothing was copied into the kit.
- **One training seed:** model initialisation seed 1, PPO seed 1.
- T1, T2 and T3 are pre-registered. Anything marked exploratory or descriptive is not a test.

## Results at a glance

| Test | Result | Numbers |
|---|---|---|
| **T1** Is the gap in the joint dynamics? | **PASS** | On the held-out 25 Nov session, f_real's error is 60% lower than f_sim's one step ahead and 84% lower ten steps ahead. |
| **T2** Does the grounded simulator predict the real hand? | **FAIL** | It is further from the real hand's tracking errors on **16 of 16** joints (needed: closer on ≥ 12). The guard-like ordering of the seeds is reversed. |
| **T3** Does C5s3 polished in the grounded simulator improve? | **FAIL** | The fine-tune (C5s3-G) learned to hold the cube without turning it: −0.01 turns per 30 s in the old simulator, against 1.99 for C5s3. In the grounded simulator its survival gain is +0.043 [−0.012, +0.098]. |

## Data and settings (Step 0)

- **Sessions:** only those whose logs confirm today's `hand.env` (H1 gains, 350 mA): 18, 20, 24 and 25 Nov, **66 logs** with 37,817 steps. The 8 logs of 17 Nov have no run metadata.
  - The guard values in `hand.env` are unchanged since 17 Nov.
  - The kit's control path did not change between sessions.
- **Gate:** the tracking error recomputed from `q_hw` and `command_hw` matches the logged `tracking_error_rad` to 3.0e-8 rad (`results/real_data.md`).
- **Split:**
  - test = the whole 25 Nov session (6 logs, all C5 seed 3);
  - the rest by run: 47 training and 13 validation logs.
- **Timing rule (pre-registered):** a sample is dropped if any step interval in its window is outside 0.03–0.075 s.
  - About 5% of the real intervals are long (> 75 ms) and another 5% are short catch-up steps.
  - So the rule drops 23% of one-step and 53% of ten-step windows.
- **Guards:** the kit's current and temperature guards cannot be computed from positions and commands. The tracking-error, velocity and command-step guards can.
  - On the real hand these three never crossed their thresholds in any logged sample of the 35 C5 logs.
  - Seed 1's stops were eight current trips and one tracking-error trip, which the audit identified from its last logged sample (0.637 rad).

## Step 1 (T1, pre-registered): the joint-level gap is real

![Per-joint position error one and ten steps ahead, f_real vs f_sim, on the held-out 25 Nov session](figures/gap.png)

**Models.** Both are a small MLP shared across joints, with a joint one-hot:
- inputs: the joint's last 3 positions, its last 3 commands and the next command;
- output: the next position change.

`f_real` was fitted on the real training runs. The per-finger variant was not better on validation: 10-step error 0.0112 rad against 0.0106 for the shared model. `f_sim` is the same model fitted on C5 rollouts at setting K with small action noise.

| Horizon (held-out 25 Nov, 6 runs) | f_real | f_sim | Reduction [95% CI over runs] |
|---|---|---|---|
| 1 step | 0.0028 rad | 0.0070 rad | 60.3% [58.4, 64.1] |
| 10 steps, open loop | 0.0138 rad | 0.0842 rad | 83.6% [82.0, 86.6] |

- **T1 passes:** at least 20% lower with the CI above 0, at both horizons.
- **Every finger and every joint improves.** At 10 steps the reduction ranges from 68% (mf_mcp) to 97% (if_rot).
- **The simulator's model is badly wrong about timing.** Fed a fresh command offset at rest, the simulated joint barely moves within one step, while the real joint covers about 37% of the offset (`results/stall.md`).
  - The 20 Nov audit had measured the same lag from step responses (about 280 ms in the simulator against about 80 ms on the hand).

**Current vs effort (descriptive; `results/gap.md`).** On the real hand, seed 1 drives its index MCP and PIP into the 350 mA limit: 95th percentiles of 0.97 and 0.92 of the limit, against 0.44 and 0.17 for seed 3. The old simulator separates the two seeds much less on the PIP (0.62 against 0.27).

## Step 2: the grounded simulator

- **Where the wrapper lives:** `scripts/twin.py`. It wraps the task's own action term at run time; no harness or environment file was changed.
- **What it replaces:** only the setpoint sent to the simulated joints. The policy's command stays what its observation reports, as on the real hand.
- **Identity check:** with an analytic forward model and its exact inverse, the setpoint sent equals the policy's command to **1.2e-7 rad** at every step (`results/identity_check.json`; unit tests in `tests/test_real_twin.py`).

## Step 3 (T2, pre-registered): the grounded simulator does not predict the real hand

![Tracking-error distributions per finger: real hand vs old vs grounded simulator](figures/tracking.png)

**Setup.** C5 seeds 1–3 at setting K, 512 environments × 60 s, in the old and the grounded simulator (`results/twin.md`). The real side is every C5 seed 1 (16) and seed 3 (19) log.

**(a) Tracking error.** The grounded simulator is further from the real hand than the old simulator on **all 16 joints**. That holds on the held-out 25 Nov runs alone too.
- On the index finger, the median |position − previous command| is 0.017 rad on the real hand, 0.066 in the old simulator and 0.246 in the grounded one.
- The old simulator already lags the hand by about 4×; grounding makes it worse.

**(b–d) Gait, guards and survival, setting K:**

| | Quarter turns / cycle | Guard-like events / min | Survival 10 / 20 / 60 s |
|---|---|---|---|
| Real C5 seed 1 (16 attempts) | 0.73 | 1.15 guard stops; the mirrored guards never fired | 0.50 / 0.44 / 0.31 |
| Real C5 seed 3 (19 attempts) | 1.08 | 0 guard stops; the mirrored guards never fired | 0.47 / 0.37 / 0.11 |
| Old simulator, seed 1 / seed 3 | 1.03 / 1.01 | 0.07 / 0.61 | 0.947 / 0.945 / 0.943; 0.965 / 0.941 / 0.938 |
| Grounded simulator, seed 1 / seed 3 | 0.02 / 0.02 | 103 / 106 | 0.809 / 0.789 / 0.756; 0.795 / 0.764 / 0.723 |

- **Ordering (c):** in the grounded simulator, seed 1 − seed 3 = −3.2 events per minute [−5.7, −0.8], the reverse of the real ordering. **T2 fails on both parts.**
- **Guards in the old simulator:** it also ranks the seeds the wrong way on the mirrorable guards (seed 3 trips the 0.65 rad tracking guard more). Neither simulator reproduces the real ordering, which came from current trips.

**Why it fails (exploratory, `results/stall.md`).**
- **The simulator cannot make the real one-step motion.** Its actuator delay (25–75 ms within a 50 ms step) plus setpoint ramping mean that no setpoint does it.
  - So `g_sim` extrapolates: about 60% of setpoints are clipped at a joint limit, and about 31% of setpoint steps leave the ±1/24 rad band.
- **The simulated joint falls behind its commands, and `f_real` reads that as a pressed finger.**
  - On the real hand, gaps above 0.15 rad come with 240–350 mA and little motion.
  - After such a lagging history, `f_real` predicts only 0.004–0.018 rad of movement whatever the gap.
- **The joints then stall and chatter.** Rotation falls to about 0.03 turns per 30 s, and the gait counter's dominant frequency moves to 5 Hz.
- **In short:** `f_real` is accurate in distribution (T1). In closed loop the grounded simulator leaves that distribution within a few steps.

## Step 4 (T3, pre-registered): polish C5s3 in the grounded simulator

![C5s3, C5s3-G and C5s3-O at kit starts in the old and the grounded simulator](figures/polish.png)

**Setup.** T1 passed, so Step 4 was run even though T2 failed, as the plan requires. Both fine-tunes:
- start from `C5_seed3/model_3000.pt` and run 1000 PPO updates, PPO seed 1 (jobs 341392 and 341393);
- use C5's training environment with the 350 mA-equivalent effort range, and penalties frozen at C5's final weights;
- **C5s3-G** trains in the grounded simulator; **C5s3-O**, the control, trains in the old one.

Evaluation: both simulators, 5 conditions, 512 environments × 60 s (`results/sim.md`).

| At K | Old simulator: turns / 30 s, survival 60 s | Grounded simulator: turns / 30 s, survival 60 s | Old simulator: mean \|Δcommand\| rad/step |
|---|---|---|---|
| C5s3 | 1.99, 0.930 | 0.03, 0.705 | 0.0278 |
| C5s3-G | −0.01, 0.939 | 0.02, 0.748 | 0.0051 |
| C5s3-O | 2.07, 0.945 | 0.02, 0.754 | 0.0291 |

**T3 fails, on three of its four rules.**
- **Grounded simulator, K:** C5s3-G − C5s3 survival at 60 s is +0.043 [−0.012, +0.098]. The CI includes 0 (needed ≥ +0.03 with the CI above 0), and the turns ratio is 0.548 (needed ≥ 0.95).
- **Old simulator, K:** survival is within the bar (+0.010), but C5s3-G no longer turns the cube (ratio −0.007; needed ≥ 0.90).

**What C5s3-G learned.** In the grounded simulator rotation is nearly impossible, so it learned to hold still.
- Its commands change about a fifth as much per step (0.0051 against 0.0278 rad).
- In its training environment the yaw rate stayed near zero (0.052 over the first 100 updates, 0.044 over the last).

**The control.** C5s3-O, the same 1000 updates in the old simulator, is slightly faster than C5s3 (2.07 against 1.99 turns per 30 s) with similar survival. Against C5s3-O, C5s3-G's survival difference in the grounded simulator is −0.006 [−0.059, +0.047], so the grounded simulator adds nothing that extra training in the old one does not.

**Step 5 (hand-test preparation) was not done.** The plan allows it only if T3 passes. Nothing needs supervisor approval.

## Deviations and run notes

- **Identity check, position version.** The plan's check was "same seed and actions with and without the identity wrapper, joint positions within 1e-5 rad over 50 steps".
  - The simulator is not bitwise reproducible. In the recorded check, two plain runs with the same seed, reseeded each time, first differ by more than 1e-5 rad at step 6, and by up to 0.74 rad within 50 steps (contact amplifies the difference). In earlier repeats they split from step 2.
  - The wrapped run differs from the plain runs by the same amount: 0.73 rad from the first and 0.65 rad from the second.
  - So no run can meet that check. It was replaced by the command-level identity, which passes (1.2e-7 rad).
- **Count of seed 3 logs.** The plan says 18 seed 3 logs. There are 19: 13 on 24 Nov and 6 on 25 Nov, including 25 Nov 11:01, an attempt without a trial row. The rule ("every log") was followed.
- **Clip counting.** The first wrapper version counted float-rounding clips at a limit as clips. It now counts a clip only when it moves the setpoint by more than 1e-6 rad. This was fixed before any reported run.
- **Import stub.** The `dynamixel_sdk` stub reused from seed jury answered every attribute, including `__file__`, and that broke PyTorch's module scan. It now refuses dunder attributes; no result depends on it.
- **"Why it fails" is exploratory.** It was written after T2 failed.
- **Checkpoint name.** The plan says "3000 → 4000". rsl_rl numbers the 1000 resumed updates 3000–3999, so the final checkpoint after exactly 1000 updates is `model_3999.pt`; that is the one evaluated, with no selection.

## GPU hours

**6.9 GPU hours** of the about 15 budgeted (`results/gpu_hours.md`):

| Item | Hours |
|---|---|
| Simulator data (2 Slurm jobs) | 0.3 |
| Fine-tunes C5s3-G and C5s3-O (jobs 341392, 341393) | 2.6 |
| Evaluation (T2 and T3: 2 Slurm jobs plus 44 local items) | 3.5 |
| Model fitting and checks (local; checks estimated) | 0.5 |

## Files

| Path | What |
|---|---|
| `PLAN.md`, `logs/plan.sha256` | pre-registered plan and its hash |
| `scripts/real_data.py` | real logs (18–25 Nov) in simulator joint order, gate, split → `results/real_data.{json,md}` |
| `scripts/sim_data.py`, `items/sim_data.json` | simulator rollouts with action noise for f_sim / g_sim (12 items) |
| `scripts/models.py` | joint models (MLP 23 → 128 → 128 → 1), features, open-loop rollout |
| `scripts/gap.py` | fit f_real, f_sim, g_sim (`models/*.pt`, `results/models.json`); T1 → `results/gap.{json,md}` |
| `scripts/twin.py` | grounding wrapper, grounded task registration |
| `scripts/identity_check.py` | Step 2 environment check → `results/identity_check.json` |
| `scripts/eval_twin.py`, `items/t2.json`, `items/t3.json` | evaluation worker (harness unchanged) → `results/items/*.json` |
| `scripts/analyse_twin.py` | T2 → `results/twin.{json,md}` (and the current diagnostic in `results/gap.json`) |
| `scripts/stall_diagnostic.py` | why the grounded simulator stalls (exploratory) → `results/stall.{json,md}` |
| `scripts/finetune.py`, `scripts/sbatch_finetune.sh` | Step 4 fine-tunes (scripts/train.py unchanged) |
| `scripts/analyse_sim.py` | T3 → `results/sim.{json,md}` |
| `scripts/figure.py` | `figures/{gap,tracking,polish}{,_dark}.png` |
| `scripts/gpu_hours.py` | `results/gpu_hours.{json,md}` |

The models in `models/` are small (about 84 kB each) and committed. Simulator data (`data/`) and fine-tuned checkpoints (`logs/rsl_rl/real_twin_*`) are git-ignored; their sha256 hashes are in the item files.

**Reproduce** (from `training_source/project`; `PY` = the leap-estimator Python):

```bash
$PY experiments/real_twin/scripts/real_data.py
WORKER=sim_data ITEMS=experiments/real_twin/items/sim_data.json sbatch experiments/real_twin/scripts/sbatch_items.sh   # x2
$PY experiments/real_twin/scripts/gap.py fit && $PY experiments/real_twin/scripts/gap.py t1
$PY experiments/real_twin/scripts/identity_check.py
$PY experiments/real_twin/scripts/eval_twin.py --items experiments/real_twin/items/t2.json      # any number of workers
$PY experiments/real_twin/scripts/analyse_twin.py && $PY experiments/real_twin/scripts/stall_diagnostic.py
TAG=G sbatch experiments/real_twin/scripts/sbatch_finetune.sh; TAG=O sbatch experiments/real_twin/scripts/sbatch_finetune.sh
$PY experiments/real_twin/scripts/eval_twin.py --items experiments/real_twin/items/t3.json
$PY experiments/real_twin/scripts/analyse_sim.py && $PY experiments/real_twin/scripts/gpu_hours.py
uv run --no-project --with matplotlib --with numpy python experiments/real_twin/scripts/figure.py
```
