# DRAFT / NOT APPROVED: fast-fingers real-hand comparison (C5s3 vs C5s3-F), EXPLORATORY

> **Status: DRAFT. NOT APPROVED. Do not run until the supervisor has signed section 9.**
> Written 29 Nov 2026 by the project (not by the lab), from `training_source/project/experiments/fast_fingers_2/` (**EXPLORATORY**: fast_fingers' pre-registered motor fit failed, this study widened the fit afterwards, and C5s3-F is one PPO seed).
> Nothing here changes the kit's guards, limits, `configs/hand.env` or policies. **Nothing has been copied into the kit.**
> Predictions are in `training_source/project/experiments/fast_fingers_2/predictions.md`, hashed before any session (`logs/predictions.sha256`, time in `logs/predictions_hashed_at.txt`).
> Steps that need a person at the hand are marked **[BENCH]**.

## 1. Question and arms

**Question:** on the real hand, does C5s3 fine-tuned with hand-speed simulated fingers (C5s3-F) hold the cube longer than C5s3, without turning it more slowly?

| Arm | Kit folder | What it is | Status |
|---|---|---|---|
| **C5s3** | `policies/C5s3` | C5 seed 3, `model_3000.pt`, sha256 `c221af89199cdeab…` | run on 24/25 Nov |
| **C5s3-F** | **not in `policies/`** | C5s3 fine-tuned 1000 updates with the fitted motor (`fast_fingers_2/fitted_motor.json`), PPO seed 1, final checkpoint `logs/rsl_rl/fast_fingers2_C5s3_F/2026-11-29_02-31-12_ft_seed1/model_3999.pt`, sha256 `450d7cbf7aa36290…` | **only after** the supervisor approves copying it into the kit **and** a passing torque-off shadow run (section 9) |

**Why test it** (simulation only; `fast_fingers_2/results/step3.md`). In the fast simulator at setting K, C5s3-F held the cube for 60 s from 0.947 of starts against C5s3's 0.795 and turned 1.26× as fast. It met all four of the plan's "promising" criteria.

**Why C5s3-F and not C5-FAST.** C5-FAST (C5's recipe retrained from scratch with the fitted motor) also met all four criteria. Its survival gain was +0.150, against C5s3-F's +0.152, which is one environment of 512, and it turned faster (1.48×). The plan's tie-break, fixed in advance, is the larger survival gain, so the candidate is C5s3-F; the data do not separate the two. C5-FAST would need its own approval, copy and shadow run.

**Why to doubt it:**
- In the old simulator it turns at only 0.48× C5s3's rate. It is specialised to the fitted motor.
- The fast simulator does not reproduce the hand's drop rate. Frozen C5s3 held for 60 s from 0.795 of its starts, against 0.11 on the hand (`results/step2.md`).
- The fitted motor still tracks the index 1.67× and the thumb 1.40× looser than the hand.
- One PPO seed.

**Offline kit check, already done** (`fast_fingers_2/results/kit_check.md`; CPU only, the kit's loader run from the training folder, nothing copied). Result: PASS.
- The kit's unchanged `LeapPolicy` loads C5s3-F and matches the training actor.
- On 27 replayed real C5 runs (18,515 steps) it produced no non-finite action and no executed step above 1/24 rad.
- Each step took 0.14 ms (p99 0.17 ms) against the 50 ms control period.

This checks software only.

## 2. Design

- **Attempts:** 20. ABBA blocks `C5s3 C5s3-F C5s3-F C5s3`, × 5, so 10 per arm. This is the design of the 24 Nov `c5seeds` session; each arm appears equally often early and late.
- **Where it runs:** as the optional block after the 36 attempts of `docs/hardware_protocol_final_DRAFT.md` (its section 2, "Optional arms"), or in a separate session. It never interleaves with the `final3` square.
- **Run length:** 60 s (`TRIAL_STEPS = 1200`, the default). The placement countdown (5 s) and closing ramp (5 s) are unchanged.
- **Camera on every attempt:** `LEAP_USE_VISION=1`. An attempt without a camera recording is still recorded, but it is excluded from the camera metrics.
- **Expected duration:** about 3 min per attempt, so about 1 h plus setup.

**Software (not prepared; needs approval, section 9).** `./leap.sh trial` accepts only the fixed policy names `A3 C5 R1 P0 M400 C5s2 C5s3`, and `kit/trials.py` has no plan for this pair. Running the design needs three kit changes, none made by this study (it was not allowed to change the kit):
1. a policy folder, for example `policies/C5s3F` (checkpoint plus `params/`, from the training folder above);
2. the name `C5s3F` added to the trial list in `leap.sh`;
3. a trial plan, for example `ff2`: policies `("C5s3", "C5s3F")`, blocks `(("C5s3", "C5s3F", "C5s3F", "C5s3"),)`, with question Q9 C5s3 vs C5s3F (`TRIAL_BLOCKS=5`).

They are scheduling and loading only; no guard, limit or `hand.env` value changes.

## 3. Before the session

1. **[BENCH] Station check, unchanged from 24/25 Nov:**

   ```bash
   cd ~/Documents/AnyDesk/Dexterous-In-Hand-Manipulation/LEAP_Hand_RL_Deploy_Kit
   sudo chmod 666 /dev/ttyUSB0
   echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB0/latency_timer
   ./leap.sh check
   ```

2. **Kit integrity, no hand needed:**
   - `sha256sum configs/hand.env` must print `68cc0663e9cb200f…`.
   - `policies/C5s3/model_3000.pt` must be `c221af89199cdeab…`.
   - The C5s3-F folder's checkpoint must be `450d7cbf7aa36290…`, the file the simulation and kit check used.
3. **Predictions:** `sha256sum training_source/project/experiments/fast_fingers_2/predictions.md` must match `logs/predictions.sha256`. If it does not, the predictions were edited, so stop and report.
4. **[BENCH] Camera:** as `docs/hardware_protocol_final_DRAFT.md` section 3.3.
   - Only one cube in view.
   - `./leap.sh vision` at about 30 fps.
   - Re-measure `--roi` if the camera has moved.
5. **[BENCH] Shadow run (torque off) of C5s3-F, after approval only:** `./leap.sh shadow <C5s3-F folder>`. It must pass, as the earlier arms' shadow runs did, before its first powered attempt.
6. **Use a new trial file:**

   ```bash
   export LEAP_TRIAL_PLAN=ff2 TRIAL_BLOCKS=5 LEAP_USE_VISION=1 \
          LEAP_TRIALS_CSV=$PWD/logs/trials_<YYYYMMDD>_ff2.csv
   ```

## 4. Placement: the same check as the final protocol

This is `docs/hardware_protocol_final_DRAFT.md` section 4, unchanged, and it applies to both arms alike:
- Place with the template if it exists and is approved. Otherwise place by eye as on 24/25 Nov, and say so in every attempt's notes.
- The placement photo is the camera frame at the end of the closing ramp. **[BENCH]** Also take a phone photo after placing and before the ramp, named with the trial number.
- **Repeat rule:** if the cube is pushed more than about 5 mm, or tilts while the fingers close, the operator notes it. The attempt is still recorded, and the next attempt is a repeat of the same arm.
- **No grasp-49 start pose in this block.** That would be a kit runtime change and needs its own approval and its own session.

## 5. During each attempt

```bash
./leap.sh trial next     # 20 times; the plan picks the arm
./leap.sh trial-plan     # progress
```

- **[BENCH]** Place the cube during the countdown and hold it lightly until the fingers have closed, then let go. Do not touch the hand or the cube during the 60 s.
- **[BENCH]** After each run, answer the kit's questions: quarter turns counted; dropped (yes/no) and drop time; intervened; notes, including placement quality.
- **Record every attempt, including safety stops.** Exclude an attempt only for a documented reason that does not depend on the policy, such as a misplaced cube or no recording. The row stays in the CSV with the reason in its notes.
- **Never edit a trial CSV by hand.** Corrections go in a separate note.

## 6. Metrics

**Primary (the study's claim is retention): 60-s completion.** Held for the full 60 s with no safety stop, per attempt.

**Secondary:**
1. **Time to drop.** The operator's drop time, or 60 s if held. A safety stop is censored at its time.
2. **Camera revolutions per minute while held.** As defined in `docs/hardware_protocol_final_DRAFT.md` section 6, including its inclusion rule (holds ≥ 10 s) and sign rule.
3. **Safety-stop rate:** stops by any kit guard ÷ attempts.
4. **Operator quarter turns per attempt.**
5. **Finger rhythm and quarter turns per finger cycle.** As in the final protocol's secondary metrics 5 and 6: `count_cycles` from `experiments/gait_efficiency/scripts/gait.py`, unchanged; attempts held ≥ 20 s.
6. **Command lead.** Mean |position − previous command| from step 10, from each run's log, computed with real_twin's `real_te` (`experiments/real_twin/scripts/analyse_twin.py`), unchanged. It shows whether C5s3-F commands closer to where its fingers are.

**Not measurable on the hand:** the simulator's PUSH / SLIP split. It needs fingertip contacts, and the hand has no tactile sensing.

## 7. Analysis plan

One contrast: **Q9, C5s3-F vs C5s3.**

| Metric | Test | Reported |
|---|---|---|
| 60-s completion (primary), safety stops | Fisher exact, two-sided | k/10 per arm, p |
| Time to drop | Kaplan–Meier per arm, safety stops censored; log-rank | Figure; share held at 10, 30 and 60 s |
| Camera rev/min while held | Difference of means; 95% bootstrap CI (10,000 resamples of attempts within each arm); two-sided permutation p (20,000, as in `kit/trials.py`) | Per-arm mean, median and n |
| Operator quarter turns, command lead | Bootstrap CI of the difference (as above) | Per arm |
| Rhythm, quarter turns per cycle | Descriptive (as in the final protocol) | Per attempt and per arm |
| Predictions P1–P5 | Each pass / fail as written in `predictions.md` | Table of prediction vs result |

**Resolution of 10 vs 10.** A two-sided Fisher test at α = 0.05 resolves only large differences. The smallest resolvable splits are 0/10 vs 5/10, 1/10 vs 7/10, 2/10 vs 8/10 and 3/10 vs 9/10 (`fast_fingers_2/results/protocol_sensitivity.json`). That is a limitation to state, not a reason to add attempts after looking at the data.

**No optional stopping:** the 20 attempts run as scheduled, whatever the interim results, unless a stopping rule (section 8) fires.

**Reporting:** label every result EXPLORATORY. Write a null plainly: if C5s3-F does not complete more attempts than C5s3, hand-speed simulated fingers did not help on the hand.

## 8. Stopping rules

**The kit's guards stay exactly as configured:**
- current 450 mA;
- temperature 60 °C;
- velocity 8 rad/s;
- tracking 0.65 rad;
- command step 0.05 rad;
- motor current limit 350 mA.

A guard stop ends that attempt, and it is recorded as a safety stop.

**Pause the session (and tell the supervisor) if any of the following happens.** These are the final protocol's section 8 rules:
1. Two consecutive attempts of the same arm end in a safety stop.
2. Any motor reads ≥ 55 °C at the end of an attempt. Let it cool to below 45 °C.
3. A joint reads outside its limits, a cable or screw is loose, or there is an unusual noise or smell.
4. The camera stops recording or shows < 15 fps.
5. The cube is damaged or its markers are peeling.

**Stop the C5s3-F arm for good** if it trips a guard in 3 of its first 5 attempts. C5 seed 1's guard rate was 9 of 16, so this catches a policy at least that bad. Its remaining slots are left empty and reported as such.

**Stop the session for good** if the same hardware fault happens twice, or the supervisor says so.

## 9. Approval (to be filled in by the supervisor)

| Item | Decision | Signature / date |
|---|---|---|
| Protocol sections 1–8 as written (20 attempts, C5s3 vs C5s3-F, EXPLORATORY) | | |
| Copy C5s3-F (`450d7cbf7aa36290…` plus its `params/`) into `policies/` | | |
| Torque-off shadow run of C5s3-F (`./leap.sh shadow`) passes | | |
| Kit scheduling change: the `C5s3F` trial name in `leap.sh` and the `ff2` plan in `kit/trials.py` (no guard or limit change) | | |
| Run as the optional block after `final3`, or as a separate session | | |
