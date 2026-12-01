# Sensorless in-hand cube rotation on the LEAP Hand: from simulation to the real hand

A right LEAP Hand spins a 58 mm cube about the vertical axis using **only its own joint readings**: no camera, no tactile sensors, no cube pose in the policy. The project started from the course's continuous-yaw package (`model_400`). It then fixed the training environment, ran eleven simulation studies with more than 20 from-scratch PPO runs (five of them pre-registered), and took the resulting policies to the physical hand in five supervised sessions, with every attempt logged, plus an exploratory current-limit session on 30 Nov. The full write-up is the [project report](docs/report/REPORT.md).

**AI use:** Claude (Anthropic) assisted with coding, analysis and documentation. The team ran the real-hand sessions and is responsible for the work.

<img alt="The real LEAP hand rotating the cube for a full 60-second trial with C5 seed 1 (20 Nov), filmed with an iPhone 17 Pro and tracked by the asMagic app: the overlay shows the tracked cube, its rotation, quarter turns, speed and time in hand, at 6x speed" src="docs/figures/readme/asmagic_c5_seed1_20nov.gif" width="720">

*The real hand with C5 seed 1 (20 Nov): a full 60-s trial at 6× speed. Filmed with an iPhone 17 Pro and tracked by **asMagic**, the professor's app, which detects the cube in the video and reports its rotation, quarter turns, speed and time in hand. All 59 session videos are in [asMagic/](asMagic/README.md).*

**Headline.** The best policy, **C5**, made **3.48 full revolutions per 60-s trial on the real hand, against 0.50 for the course baseline `model_400`** (20 Nov, operator counts). In simulation it beats the proprioceptive PPO baseline by **+0.59 turns per 30 s [95% CI +0.35, +0.83], p = 0.0025, over three training seeds each**. The work also shows *why* the rest of the gap to simulation exists: it measures each sim-to-real mismatch and traces the hand's safety stops to a single finger.

**Latest (30 Nov, exploratory).** **C5s3-F**, C5 seed 3 fine-tuned with a motor model fitted to the hand's real finger speed, **held the cube for the full 60 s in 4 of 5 attempts** with the motor current limit lowered to 0.6× (210 mA). C5s3 and `model_400` held it in 0 of 5 each under the same conditions ([details](#latest-c5s3-f-with-the-current-limit-at-06-30-nov-exploratory)). To run the same comparison yourself, see [Run the comparison on the real hand](#run-the-comparison-on-the-real-hand).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme/real_hand_attempts_dark.png">
  <img alt="Real-hand results. Left: full revolutions per 60-second trial for each policy and session; C5 seed 1 averages 3.48 on 20 Nov against 0.50 for model_400 and A3. Right: every attempt, placed at the time the cube was lost or the run stopped, marked as held, dropped or safety stop." src="docs/figures/readme/real_hand_attempts.png">
</picture>

*Every logged real-hand attempt in the three comparison sessions. Left: rotation per trial. Right: how long each attempt kept the cube and how it ended. C5 seed 1 rotates fastest but trips a safety guard often. C5 seed 3 never tripped one (0 of 13 on 24 Nov). Its drops in the first 5–7 s come from where the cube was placed at the start (see [24 Nov](docs/hardware_session_2026-11-24.md)).*

---

## Results at a glance

| | Baseline | This project | Evidence |
|---|---|---|---|
| Real hand: full revolutions per 60-s trial (20 Nov) | `model_400` 0.50 (n = 4), A3 0.50 (n = 4) | **C5 3.48** (n = 5) | [session report](docs/hardware_session_2026-11-20.md), [audit](docs/hardware_policy_actuator_audit_2026-11-20.md) |
| Real hand: attempts holding the cube for the full 60 s, motor current limit 0.6× = 210 mA (30 Nov, exploratory) | C5s3 0 of 5, `model_400` 0 of 5 | **C5s3-F 4 of 5** (Fisher p = 0.048 vs each), median 14 quarter turns | [current scaling](training_source/project/experiments/fast_fingers_2/hardware_current_scaling/README.md) |
| Real hand: safety stops, C5 seed 1 vs seed 3 | seed 1: 9 of 16 attempts | **seed 3: 0 of 13** (Fisher p = 0.001) | [24 Nov](docs/hardware_session_2026-11-24.md) |
| Simulation: held-out turns per 30 s, real joint limits | A 1.20 (3 seeds) | **C5 1.79** (3 seeds) | [C5 seeds](training_source/project/experiments/grasp_rotation_v2/results/c5_seeds.md) |
| Simulation: same, starting from grasp 49 | A 1.60 | **C5 2.36** | [GRV2](training_source/project/experiments/grasp_rotation_v2/README.md) |
| Simulation: failure rate, random start grasp vs grasp 49 (no retraining) | 23.6% | **0.7%** | [GRV2 Phase 1](training_source/project/experiments/grasp_rotation_v2/README.md#phase-1-grasp-initialisation-no-ppo-training) |
| Simulation: index-finger jam rate at the hand's 350 mA limit | C5 14.6% | **C5-EFFORT 0.5%** at 0.91 × C5 speed (1 seed) | [report](training_source/project/experiments/c5_hw_v1/REPORT_EFFORT_V1.md) |
| Real hand vs simulation: quarter turns per finger cycle (speed while held = finger rhythm × turns per cycle) | A3 1.05 → 0.06 | **C5 seed 3 0.99 → 1.08**, rhythm 0.30 → 0.30 Hz (exploratory, small n) | [gait efficiency](training_source/project/experiments/gait_efficiency/README.md) |
| Simulation: training from simulated kit starts (C5-HW-V2), 350 mA-equivalent actuator | C5: kit-start failure 4.6%; 1.784 turns per 30 s from random grasps | **Failed, 1 seed:** kit-start failure 4.5% (no gain); 0.956 turns from random grasps; pre-registered verdict FAIL | [report](training_source/project/experiments/c5_hw_v2/REPORT.md) |
| Cube state from joint readings alone (held-out policy) | linear model: 15.2 mm, 39° | **MLP: 10.2 mm, 16.8°** | [state estimation](training_source/project/experiments/scratch_state_estimation/README.md#31-estimator-b-held-out-policy-test-split-stage-2) |
| Fingertip contact force from joint readings alone (unseen policies) | linear model: 0.30 N | **0.19 N mean error, R² 0.78** | [force estimation](training_source/project/experiments/force_estimation/README.md) |

Simulation numbers are on held-out evaluation seeds that were used once. From the 17 Nov study on, each protocol and its pass/fail thresholds were written and hashed before training.

---

## What transferred to the real hand, and what did not

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme/sim_vs_real_dark.png">
  <img alt="Slope charts from simulation to the real hand for A3, R1, P0 and C5. Left, revolutions per 60 s: C5 is fastest in both (3.85 in simulation, 3.48 on the hand); the others fall to 0 to 0.65. Right, share of trials that held the cube for 60 s: in simulation P0 held 86% of trials and R1 76% (C5 79%, A3 75%); on the hand both held 0%, while A3 held 50% and C5 36%." src="docs/figures/readme/sim_vs_real.png">
</picture>

- **C5's speed transferred.** The policy that rotated fastest in simulation is also the fastest on the hand; the others lost most of their speed. Its real rotation rate while holding the cube (about 3.6–4.4 rev/min) is the same order as in simulation (3.7 rev/min).
- **Retention did not.** The two policies trained with a retention reward (R1, P0) had the lowest 30-s failure rates in simulation and dropped it in every real trial, after about 10 s. The likely cause is the start: the hand closes to its own default pose, not to a training grasp (see the gap table below).
- **Where the speed went: turns per finger cycle, not finger rhythm.** Speed while held = finger rhythm × quarter turns per finger cycle, and the joint encoders give the cycles. The policies that lost speed on the hand did not slow their fingers (both C5 seeds were within 2% of simulation; A3's fingers cycled faster) but turned the cube less per cycle: C5 seed 1 0.73 against 1.03 in simulation, A3 0.06 against 1.05. C5 seed 3 kept both factors. This is exploratory with small n, and the cycle count is camera-checked only for C5 seed 3 ([gait efficiency](training_source/project/experiments/gait_efficiency/README.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="training_source/project/experiments/gait_efficiency/figures/gait_efficiency_dark.png">
  <img alt="Left: finger rhythm in simulation and on the real hand; C5 seed 1 0.34 to 0.34 Hz, C5 seed 3 0.30 to 0.30, model_400 0.28 to 0.25, A3 0.24 to 0.35, P0 0.22 to 0.20. Middle: quarter turns per finger cycle; C5 seed 3 0.99 to 1.08, C5 seed 1 1.03 to 0.73, model_400 0.20 to 0.29, A3 1.05 to 0.06, P0 1.04 to 0. Right: 25 Nov trial 1, cumulative finger cycles (17.5) and camera quarter turns (16.2) rise together over 60 s." src="training_source/project/experiments/gait_efficiency/figures/gait_efficiency.png">
</picture>

- **The estimator's cube rotation was not grounded on the hand.** Its integrated yaw was anti-correlated with what the operator saw (Spearman −0.42). That is why camera tracking was built (below).

## Latest: C5s3-F with the current limit at 0.6× (30 Nov, exploratory)

<img alt="Three camera frames of C5s3-F on the real hand at 210 mA, 5, 30 and 55 s after the policy started, with 1.8, 5.7 and 12.6 quarter turns" src="training_source/project/experiments/fast_fingers_2/hardware_current_scaling/figures/c5s3f_210mA_frames.jpg">

*C5s3-F at 210 mA on the original hand: the camera measures the cube throughout (green) and counts 12.6 quarter turns by 55 s.*

**Setup:**
- C5s3, C5s3-F and `model_400` on the original hand.
- **Only one thing changed:** the motor current limit, passed to each run on the command line: 280, 245 and 210 mA, i.e. 0.8×, 0.7× and 0.6× the usual 350 mA. `hand.env`, the policies and the abort guards were unchanged.
- The camera recorded every attempt; placement was by eye, cube held until the fingers closed.

| Policy | 350 mA (earlier sessions) | 280 mA | 210 mA |
|---|---|---|---|
| **C5s3-F** | – | 2 of 5 | **4 of 5**, median 14 quarter turns (camera 13.5) |
| C5s3 | 5 of 18 | 0 of 4 | 0 of 5 |
| `model_400` | 1 of 4 | 0 of 4 | 0 of 5 |

*Attempts that held the cube for the full 60 s ([results](training_source/project/experiments/fast_fingers_2/hardware_current_scaling/results/summary.md)). Only 1 attempt each of C5s3 and `model_400` ran at 245 mA.*

<img alt="Hold time and rotation per attempt by motor current limit for C5s3, C5s3-F and model_400" src="training_source/project/experiments/fast_fingers_2/hardware_current_scaling/figures/current_scaling.png">

**Why it worked, as far as the logs show:**
- **C5s3-F is built for the real fingers.** It was fine-tuned in a simulator whose motor matches the hand's finger lag (82 ms against the hand's 79 ms; the original simulator lags about 280 ms). In that simulator it held the cube for 60 s from 0.947 of starts, against 0.795 for C5s3.
- **Its gait needs less torque.** At 210 mA, C5s3's motors sat at the current limit in 39% of steps, so it could not make its gait. C5s3-F's sat there in 17%: the cap only trims its peaks.
- **Hypothesis, not shown:** the lower cap makes the "fingertip pushes the cube away" drops (26–50% of drops in the fast simulator, depending on the policy) weaker. The estimated fingertip force and joint speeds did not measurably change.

**What this does not show:**
- whether the lower limit itself improved C5s3-F: there is no retained 350 mA C5s3-F run, and 210 vs 280 mA is 4/5 against 2/5 (p = 0.52);
- anything stronger than exploratory evidence: only 4–5 attempts per cell, the limit values were chosen during the session, and a limit change is outside the supervisor approval reported for this study.

Full report, with every number traced to a file: [hardware_current_scaling/README.md](training_source/project/experiments/fast_fingers_2/hardware_current_scaling/README.md). **Videos of all 30 attempts** (camera dashboard + raw recording): [VIDEOS.md](training_source/project/experiments/fast_fingers_2/hardware_current_scaling/VIDEOS.md), files on the [real-hand-2026-11-30 release](https://github.com/IbrahimXXs/Dexterous-In-Hand-Manipulation/releases/tag/real-hand-2026-11-30).

## Run the comparison on the real hand

This is the setup for the demonstration: C5s3, C5s3-F and `model_400`, 5 attempts each in a balanced order, at the 0.6× current limit. The camera records every attempt; the GO placement check is optional.

```bash
cd ~/Documents/AnyDesk/Dexterous-In-Hand-Manipulation/LEAP_Hand_RL_Deploy_Kit
sudo chmod 666 /dev/ttyUSB0                                          # after plugging in the hand
echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB0/latency_timer  # 1 ms USB latency (else the loop jitters)
./leap.sh check                                                      # all 16 motors read, torque off
./leap.sh shadow $PWD/policies/C5s3F                                 # torque-off shadow pass, once per policy and hand
./demo_current06.sh plan                                             # the 15-attempt order and progress
./demo_current06.sh next                                             # the next attempt (repeat 15 times)
./demo_current06.sh compare                                          # compare the policies after the attempts
```

**Each attempt:**
1. Type **YES**.
2. During the 5-s countdown, place the cube by eye as in [the placement figure](docs/figures/cube_placement.png): M on top, centre over the knuckle line, in line with the middle finger.
3. Hold it lightly until the fingers have closed, then let go and keep your hands clear (power cutoff within reach).
4. Answer the questions. Answer **"dropped" = yes whenever the cube left the grasp**, even if you stopped the run yourself: `compare` counts failures from that answer.

**Just testing (no camera, no trial record, nothing kept):** `./quick_test.sh C5s3F` runs one policy for 60 s at 0.6× current. Any folder in `policies/` works, and `--scale 0.8` or `--seconds 30` change the defaults. The run log is deleted afterwards; add `--keep-log` to keep it.

**Options:**
- `./demo_current06.sh C5s3F`: one attempt of a named policy (`C5s3`, `C5s3F`, `M400`).
- `./demo_current06.sh --go next`: wait for a green GO from the camera placement check before YES. This is an advisory aid and is **not validated** (its validation passed 4 of 8 checks, [placement check](docs/placement_check.md)). The results above were collected without it.

**What the commands do:**
- The script passes `-- --current-limit-ma 210` to that run only. No file changes, and the guards are unchanged: 450 mA current abort, 60 °C, tracking 0.65 rad. Tested with the hand software stubbed out: `tests/test_demo_current06.py`.
- `compare` prints the per-policy table and the C5s3-F vs C5s3 and C5s3-F vs `model_400` differences with confidence intervals. It also writes the per-run analysis (motor and camera data, figure) next to the trials file.
- Videos are in `outputs/cube_vision/trial_<date>_*`: raw `recording/rgb.mp4`, and `dashboard_estimated.mp4` with the hidden stretches filled in. They are not in git; copy them to a USB stick.

## Everything tried: did it work, and do we keep it?

| Idea | Tested in | Worked? | Decision |
|---|---|---|---|
| Fix the course environment (stale reset anchor, Euler tilt, yaw measure, saturated actions) | simulation, 12–13 Nov | Yes: tilted starts no longer terminate | **Kept** in all later training |
| Estimated cube state as a policy input (A/B/C/D) | simulation | Helped under the course's wide limits (57% of the oracle gain); **not** under the hand's limits (C − A = −0.041) | **Dropped** |
| Sensorless fingertip force from joint readings | offline | Yes: 0.19 N mean error, R² 0.78 | **Kept** as a live monitor (never fed to the policy) |
| Train under the hand's real joint limits | simulation → hand | Yes: closed a 0.59-turn loss | **Kept** |
| Retention reward (R1, P0) | simulation, hand | Simulation yes (failures −23 to −30%); hand **no** (dropped every trial) | **Dropped** |
| Start from one robust grasp (grasp 49) | simulation | Yes: failure 24% → 0.7%, no retraining | Open on the hand: needs a kit start-pose change, not approved |
| Reward balance: wider yaw clip (**C5**) | simulation, hand | Yes: +56% turns in simulation; 3.48 vs 0.50 revolutions per trial on the hand | **Kept**: the base of every later policy |
| Choose the seed by a 350 mA simulation screen (**C5s3**) | hand | Yes for safety: 0 of 13 safety stops vs 9 of 16 | **Kept**; it drops early about half the time |
| C5-EFFORT (train at the hand's current limit) | simulation, 1 seed | Jams 14.6% → 0.5% | Not run on the hand |
| C5-HW-V2 (actuator refit + kit starts) | simulation, 1 seed | No: failed its pre-registered criteria | **Dropped** |
| Seed jury, privileged teacher → transformer student, real-twin (GAT) | simulation / offline | No: all three pre-registered nulls | **Dropped** |
| Fast-fingers motor fit | simulation + logs | Found the cause (velocity damping); the fit failed on index/thumb | Superseded by fast-fingers 2 |
| **Fast-fingers 2: C5s3-F** (fine-tuned with hand-speed fingers) | simulation; hand on 30 Nov | Fast simulator 0.947 vs 0.795 60-s survival; **hand: 4 of 5 full 60-s holds at 0.6× current** | **Keep going:** the most promising lead; needs more attempts and a 350 mA comparison |
| Lower motor current limit (0.8×, 0.7×, 0.6×) | hand, 30 Nov | Only together with C5s3-F; **no** gain for C5s3 or `model_400` | **Keep** for C5s3-F, then test properly with pre-registration and supervisor approval |
| Camera cube tracking + gap filling | hand | Yes: matches the operator's counts (11.4–17.1 vs 13–18 quarter turns on full runs) | **Kept** as the measurement |
| Camera GO placement check | hand, 27 Nov | Built; validation passed 4 of 8 checks | **Optional only**, not relied upon |
| Gait efficiency (finger rhythm × turns per cycle) | simulation + hand | Explains where speed is lost (per cycle, not rhythm) | **Kept** as a diagnostic |

## Why the policies got better

**In simulation** (each step isolated by a test, most of them pre-registered):
1. **A correct environment.** Four bugs in the course environment were fixed. One of them terminated 98–100% of tilted starts.
2. **The hand's real joint limits.** Policies trained under the course's ±1.05 rad sideways range lose turns on the hand's ±0.52 rad. Every policy since 17 Nov trains under the real limits.
3. **A reward that pays for speed (C5).** The ±0.25 rad/s clip on the yaw reward gave nothing for turning faster, and the retention term taxed the drift that fast rotation causes. Widening the clip to ±0.5 rad/s gave +56% turns over the baseline, confirmed over three seeds (+0.59 turns per 30 s, p = 0.0025).
4. **A good start grasp.** Starting from grasp 49 cut failures from 24% to 0.7% for every policy, without retraining.
5. **Fingers as fast as the hand's (C5s3-F).** The simulated fingers were about 3.5× slower than the real ones, so the policies never learned what fast real fingers do to the cube. Fitting the motor to the hand's 79 ms lag and fine-tuning C5s3 in it raised 60-s survival in that simulator from 0.795 to 0.947.

**On the real hand:**
1. **Speed:** C5's reward made it 7× faster than the course baseline (3.48 vs 0.50 revolutions per 60-s trial, 20 Nov).
2. **Safety:** choosing seed 3 by a 350 mA simulation screen removed the index-finger current-guard stops (0 of 13 vs 9 of 16).
3. **Holding the cube:** C5s3-F, with the current limit at 0.6×, held the cube for the full 60 s in 4 of 5 attempts, against 0 of 5 for C5s3 and `model_400` (30 Nov, exploratory).
4. **Measurement:** the camera counts every attempt's turns with the hidden stretches filled in, so these results do not rest on the operator's eye alone.

---

## Video tracking with asMagic (iPhone 17 Pro)

Besides the kit's logs and the RealSense camera, every session from 17 to 25 Nov was filmed with an **iPhone 17 Pro** and processed in **asMagic**, the professor's app.
- **What it does:** from the video feed, it detects the cube and estimates its pose in each frame. It reports rotation about the palm normal, quarter and full turns, rotation speed, the face on top, and whether the cube is still in the hand. It also labels each clip with the policy announced on the audio track.
- **What's in the repo:** all 59 annotated videos, compressed, in [`asMagic/<session>/<policy>/`](asMagic/README.md) (Experience 17 Nov, System 18 Nov, Grounding 20 Nov, Learning 24 Nov, Decision 25 Nov).
- **Labels checked against the run logs:** each video's recording time matched a run-log start within 13 s; the one exception is the hand-test clip, which has no run. Three labels were corrected (IMG_5645 is R1, not C5 seed 1; the "seed 5" clip is C5 seed 3; IMG_5572 is the `model_400` check run), and ten unlabelled clips were identified.
- **Known limitation:** in one clip (IMG_5671), asMagic locked onto another object at the image edge and reported a drop that the run log and the operator did not see. Its counts are read together with the trial files.
- **Damaged sources:** seven 20 Nov videos were damaged in their source files, and only their readable frames are kept.

---

## How C5 was found (simulation)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme/sim_progress_dark.png">
  <img alt="Bar charts of held-out turns per 30 s under the real joint limits and the default (550 mA) actuator. Random start grasp: A 1.20, R1 1.16, P0 1.27, C5 1.79, C5-EFFORT 1.62 (1 seed), C5-HW-V2 0.92 (1 seed). Fixed start grasp 49: A 1.60, R1 1.60, P0 1.68, C5 2.36, C5-EFFORT 2.16, C5-HW-V2 1.75." src="docs/figures/readme/sim_progress.png">
</picture>

Two separate improvements, each isolated by a pre-registered test:

1. **The start grasp matters more than the policy.** Grasp quality turned out to be a property of the grasp, not of the policy (split-half reliability 0.99). Starting every episode from one robust grasp (cache index 49) raises the turns of every existing policy by 31–37% and cuts failure from about 24% to about 1%, with no retraining. The gain survives ±2 mm / ±10° placement noise.
2. **The reward was capping the speed.** The retention penalty's position term taxed the drift that fast rotation causes, and the ±0.25 rad/s clip on the yaw reward gave nothing for going faster. Raising the clip to ±0.5 rad/s (C5) gives +56% turns over A, with the same failure rate as R1. All three training seeds pass all five pre-registered thresholds.

Together, C5 from grasp 49 reaches 2.36 turns per 30 s, about twice the baseline's 1.20 from random starts.

---

## Sim-to-real gaps found and measured

| Gap | Training (simulation) | Real hand | Measured effect | How it was found | Status |
|---|---|---|---|---|---|
| Sideways (rot) joint limits | ±1.05 rad | ±0.52 rad | C loses 0.59 turns, A 0.14 (closed-loop rehearsal) | [17 Nov session](docs/hardware_session_2026-11-17.md) | **Fixed:** every later policy trains under the real limits ([hwlimit_ac](training_source/project/experiments/hwlimit_ac/README.md)) |
| Motor current limit | 550 mA | 350 mA | C5's index MCP/PIP jams at the limit; 6 of 11 attempts ended by a safety guard (5 by the current guard) | [actuator audit](docs/hardware_policy_actuator_audit_2026-11-20.md) | **Addressed in simulation:** C5-EFFORT cuts the jam rate 96.5% (not yet run on the hand). On the hand (30 Nov, exploratory), C5s3-F held 4 of 5 attempts for 60 s with the limit lowered further to 210 mA ([current scaling](training_source/project/experiments/fast_fingers_2/hardware_current_scaling/README.md)) |
| Actuator response lag | ~280 ms | ~80 ms | The real hand tracks about 3.5× more tightly | same audit, one lag estimator on both | Open: the pre-registered refit **failed**; no delay/damping/friction setting came within 150 ms of the hand (best 218 ms vs 79 ms), so the actuator model itself needs changing ([C5-HW-V2 §3](training_source/project/experiments/c5_hw_v2/REPORT.md#3-step-a-response-fit-failed)). **Partly addressed:** the fast-fingers 2 motor matches the lag (82 vs 79 ms); C5s3-F, fine-tuned with it, is the policy that held the cube on 30 Nov |
| Start grasp | settled grasps from a 239-grasp cache | the hand's default closing pose, cube placed by hand | C5 seed 3: 6 of 12 trials drop at 5–7 s; long holds otherwise | [24 Nov session](docs/hardware_session_2026-11-24.md) | Open: training only from simulated kit starts did not help ([C5-HW-V2](training_source/project/experiments/c5_hw_v2/REPORT.md), 1 seed); placement jig or grasp-49 start pose (needs supervisor approval) |
| PIP upper limit | 1.825 rad | 1.885 rad | −0.17 ± 0.12 turns for C5 seed 3 in rehearsal | deploy verification | Documented, unchanged |
| Cube marker layout (vision) | `layout.json` | U/A faces swapped, two markers rotated 180°, markers off-centre | tracker flicker | [layout check](docs/live_vision_digital_twin.md#2-marker-layout-what-the-files-say-and-what-the-real-cube-shows) | **Fixed:** measured layout |

---

## Research log

| Date | Study | Question | Outcome |
|---|---|---|---|
| 11 Nov | [Course package](docs/course_package.md) | Run `model_400` faithfully | Portable scene fixed (the hand sat 10 cm too low); full MJLab playback on macOS |
| 12–13 Nov | [State estimation A/B/C/D](training_source/project/experiments/scratch_state_estimation/README.md) | Does cube state estimated from joint readings help PPO? | **Fixed 4 bugs in the course environment** (stale reset anchor; Euler tilt singular near 90° pitch, terminating 98–100% of tilted starts; Euler-yaw rotation measure; 95% of `model_400`'s actions saturated). Oracle state +0.263 turns [+0.148, +0.376]; estimated state +0.150 [−0.006, +0.339], 57% of the oracle gain, and faster learning in every seed |
| 13 Nov | [Fingertip force estimation](training_source/project/experiments/force_estimation/README.md) | Can contact force be estimated without a sensor? | 0.19 N mean error, R² 0.78 on unseen policies; contact AUROC 0.94–0.98 |
| 17 Nov | [Hardware session 1](docs/hardware_session_2026-11-17.md) | Do the study policies run on the hand? | Guarded function test passes; the hand's sideways joint limits are half the training range |
| 17–18 Nov | [A vs C under real limits](training_source/project/experiments/hwlimit_ac/README.md) | Does the estimated state still help? | **No:** C − A = −0.041 [−0.150, +0.055]; the estimator's errors are 1.36–1.53× larger on the new gaits |
| 18 Nov | [Hardware session 2](docs/hardware_session_2026-11-18.md) | Live cube and force monitor on the hand | Thumb force estimate tracks motor current; loop jitter traced to the USB latency timer (fixed by 20 Nov: 20% → 5% of steps late) |
| 19–20 Nov | [Retention-V1](training_source/project/experiments/retention_v1/README.md) | Does a retention reward reduce drops? | In simulation, pose failures −23 to −30%, but turns not improved (1.16 vs 1.21) |
| 20 Nov | [Grasp-Rotation-V2](training_source/project/experiments/grasp_rotation_v2/README.md) | Start grasp vs reward balance | Grasp 49: failure 24% → 0.7%; C5: +56% turns |
| 20 Nov | [Hardware session 3](docs/hardware_session_2026-11-20.md) | A3 vs C5 vs R1 vs P0 (+ `model_400`), 37 logged attempts | C5 7× faster; R1 and P0 drop every time; C5 trips a safety guard in 6 of 11 attempts (5 of them the current guard) |
| 21–24 Nov | [C5 three seeds](training_source/project/experiments/grasp_rotation_v2/results/c5_seeds.md) | Is C5 reproducible? | +0.59 turns [+0.35, +0.83], p = 0.0025; every seed passes every threshold |
| 24 Nov | [Actuator audit](docs/hardware_policy_actuator_audit_2026-11-20.md) | Why does C5 trip the guard? | Index-finger jams at 350 mA, a limit training never saw (550 mA); real lag 80 ms vs ~280 ms in simulation |
| 24 Nov | [Hardware session 4](docs/hardware_session_2026-11-24.md) | C5 seed 1 vs seed 3 | Seed 3 (chosen beforehand by a 350 mA simulation screen): 0 of 13 safety stops vs 9 of 16; retention set by placement |
| 24 Nov | [C5-HW-EFFORT-V1](training_source/project/experiments/c5_hw_v1/REPORT_EFFORT_V1.md) | Train the jam out | Jam rate 14.6% → 0.5% at 0.91 × C5 speed (single seed, simulation only) |
| 24–25 Nov | [Cube vision](docs/live_vision_digital_twin.md), [hardware session 5](docs/hardware_session_2026-11-25.md) | Measure the cube on the real hand | Multi-face ArUco + RealSense tracking, recorded per trial; turns while hidden estimated from both sides of each gap; turn counts match the operator within 1 quarter turn in 2 of 3 trials |
| 26 Nov | [C5-HW-V2](training_source/project/experiments/c5_hw_v2/REPORT.md) | Train under the hand's conditions (350 mA, actuator response, kit start) | Actuator refit **failed** its pre-registered rule; training only from simulated kit starts **failed** all three pre-registered criteria (1 seed, simulation only): no kit-start gain, 0.536 × C5's turns from random grasps |
| 26 Nov | [Final protocol (draft)](docs/hardware_protocol_final_DRAFT.md), [report](docs/report/REPORT.md) | Plan the final real-hand comparison; write up | Protocol is a DRAFT, not approved; report with every number traced to a file ([NUMBERS.md](docs/report/NUMBERS.md)) |
| 27 Nov | [Gait efficiency](training_source/project/experiments/gait_efficiency/README.md) | Where did the speed go on the real hand? | Finger rhythm transferred (both C5 seeds within 2%); quarter turns per finger cycle did not (C5 seed 1 0.703×, A3 0.058× of simulation), except for C5 seed 3. Simulation half pre-registered, hardware half post hoc |
| 27 Nov | [Seed jury](training_source/project/experiments/seed_jury/README.md) | Do the three C5 seeds disagree before a real drop, and does a jury of them hold the cube better? | **No and no** (pre-registered): before drops, disagreement 0.96× the run's normal level [0.81, 1.06] (8 drops, replayed with the kit's code); every jury lost to C5s3 alone in simulation (stress survival −0.06 to −0.14, CIs below 0) |
| 27–28 Nov | [PT-student](training_source/project/experiments/pt_student/README.md) | Does a privileged PPO teacher distilled into a transformer student (Yao et al. 2026 recipe) beat C5? | **No** (pre-registered, simulation only, 1 training seed): S-TF turned 0.828 × C5 [0.801, 0.855] at kit starts and failed all three criteria. The privileged teacher itself was below C5 (0.911 ×). S-MLP (C5's architecture) turned at 0.815 × and S-TF without the auxiliary loss at 0.819 ×. The action-rate variant (descriptive) jammed far less but turned at 0.218 × (teacher) and 0.338 × (student) |
| 28–29 Nov | [Real-twin](training_source/project/experiments/real_twin/README.md) | Can a simulator grounded in the hand's own joint logs (Grounded Action Transformation, joint-wise) predict the real hand, and does polishing C5s3 in it help? | **No** (pre-registered, simulation + offline logs, 1 training seed): the joint gap is real (T1 pass: a model learned from the logs predicts 25 Nov joint motion 60% / 84% better than the simulator's own model, 1 / 10 steps), but the grounded simulator matched the hand's tracking errors worse than the old simulator on all 16 joints and ranked the seeds' guard-like events the wrong way (T2 fail), and C5s3 fine-tuned in it stopped turning the cube (T3 fail) |
| 29 Nov | [Fast-fingers](training_source/project/experiments/fast_fingers/README.md) | Why are the simulated fingers ~3.5× slower than the hand, and does a motor fit fix it? | **Cause found, fit failed** (pre-registered, simulation + offline logs): the actuator's velocity damping, (Kd + b)/Kp = 0.10–0.22 s per joint, is about two-thirds of the lag; a 480-point motor fit matched the hand's lag (80 vs 79 ms; current 285 ms) and middle/ring tracking, but index and thumb tracking stayed 2.0× and 1.4× the hand's (F1 fail), so C5 was not retrained |
| 29 Nov | [Fast-fingers 2](training_source/project/experiments/fast_fingers_2/README.md) (EXPLORATORY) | Does a wider motor fit reproduce the hand's drops, and does C5 trained with hand-speed fingers hold the cube longer? | **Partly, and only in the fast simulator** (exploratory, 1 training seed each): the wider fit matched the lag (82 vs 79 ms) but not index/thumb tracking (1.67×, 1.40×); frozen C5 dropped more there (60-s survival 0.773–0.896 vs 0.949–0.951 old; 32–50% of drops pushed by a fast fingertip) but far less than on the hand (0.31, 0.11). C5-FAST and C5s3-F both met all four criteria in the fast simulator (60-s survival 0.945 / 0.947 vs C5s3 0.795; turns 1.48× / 1.26×) but turned 0.43× / 0.48× in the old one. C5s3-F won the tie-break by one environment of 512; offline kit check passed; [hardware test drafted](docs/hardware_protocol_fast_fingers_DRAFT.md), **not approved** |
| 30 Nov | [Current scaling on the real hand](training_source/project/experiments/fast_fingers_2/hardware_current_scaling/README.md) (EXPLORATORY) | Does lowering the motor current limit help, and does C5s3-F hold the cube on the hand? | **C5s3-F yes, at 0.6× (210 mA): 4 of 5 attempts held for 60 s** (median 14 quarter turns; camera 13.5) vs 0 of 5 for C5s3 and `model_400` (p = 0.048 each); C5s3-F at 0.8×: 2 of 5. A lower limit did not help C5s3 or `model_400`. Exploratory, limits chosen during the session, outside the reported approval; no 350 mA C5s3-F run retained |

<img alt="Trial video frame from 25 November: the real hand rotating the cube while the fingers hide its markers; the tracker draws an estimated cube as an orange dashed box with 2.0 quarter turns at 50 degrees per second." src="docs/figures/trial_video_2026-11-25_estimated.jpg">

*Per-trial camera video (25 Nov, C5 seed 3). When the fingers hide every marker, the cube is drawn as an estimate (orange dashed box) and labelled as one, rather than shown as a measurement.*

---

## Negative results and limitations

These are reported with the same weight as the positive results:

- **The retention reward did not transfer.** R1 and P0 had the lowest 30-s failure rates in simulation and held the cube worst on the hand.
- **Estimated cube state stopped helping under the real joint limits.** The early A/B/C/D advantage (with the course's wider limits and a shorter budget) did not survive retraining under the hand's limits.
- **The proprioceptive cube-rotation estimate is not valid on the hand** (Spearman −0.42 against the operator's counts).
- **The hardware samples are small.** There are 4–12 valid attempts per policy and session, counted by eye by one operator. The camera pipeline now exists to replace the counts, but has been used in only one session.
- **Cube placement is not controlled.** It decides retention more than the policy does, and the logs cannot detect it (the start pose is identical to within 0.008 rad in early-drop and long-hold trials).
- **C5-HW-V2 failed** (1 seed, simulation). Trained only from simulated kit starts, it did not reduce kit-start failures (4.5% vs C5's 4.6%) and from random grasps rotated at 0.536 × C5's speed; its actuator refit also failed. A post-hoc check found its first criterion was set below a failure floor shared by every policy.
- **Lowering the current limit is not a general fix.** At 0.6× it did not help C5s3 (0 of 5 held 60 s) or `model_400` (0 of 5). Only C5s3-F held the cube, and its own 350 mA baseline is missing (30 Nov, exploratory).
- **Single seeds:** R1, P0, C5-EFFORT and C5-HW-V2 were trained once. C5 is the only new recipe confirmed over three seeds.
- **Counting unit:** operator counts are quarter turns (90°). The 20 Nov session report was written before this was confirmed. The [audit](docs/hardware_policy_actuator_audit_2026-11-20.md#3-quarter-turns-and-full-revolutions) gives the corrected full revolutions used here.

## How the work was run

- **Pre-registration.** From the A vs C study on (17 Nov), each study's protocol, thresholds and evaluation seeds were written before training and hashed (`PROTOCOL*.md` + `logs/*.sha256`). Held-out seeds were used once.
- **Preservation checks.** From the force study on, every new study runs in its own folder and verifies that earlier code, checkpoints and datasets are byte-identical (`scripts/check_preservation.sh` in each experiment).
- **Bugs kept visible.** A bug in this project's own code (the frozen estimator's head was zeroed in the first C runs) was found by an ablation. The invalid runs are kept under `results/_INVALID_*` and a regression test guards the fix.
- **Hardware safety.** The guards (350 mA limit, 450 mA abort, 60 °C, tracking and velocity aborts) were never weakened. Each policy needed a torque-off shadow pass before a powered run. Every attempt is logged, including safety stops and discarded runs, and safety stops count as failures.
- **Deploy parity.** Each policy is checked numerically between the deploy kit and the training actor (max difference ≤ 3e-5) and rehearsed in closed loop in simulation before it touches the hand.

---

## Repository map

```text
README.md                          this overview
docs/                              hardware session reports, actuator audit, vision guide, course lesson
  report/                          project report (REPORT.md), number sources (NUMBERS.md), PDF build
  hardware_protocol_final_DRAFT.md final real-hand protocol, DRAFT / NOT APPROVED
  hardware_protocol_fast_fingers_DRAFT.md  C5s3 vs C5s3-F real-hand comparison (exploratory), DRAFT / NOT APPROVED
  figures/readme/                  the figures above (light + dark), headline_numbers.json
  course_package.md                the original course README (quick start for model_400)
training_source/project/
  src/in_hand_rotation_mjlab/      MJLab tasks, rewards, estimators, study code
  experiments/
    scratch_state_estimation/      A/B/C/D study (12–13 Nov)
    force_estimation/              sensorless fingertip force (13 Nov)
    hwlimit_ac/                    A vs C under the real joint limits (17–18 Nov)
    retention_v1/                  retention reward, R1 (19–20 Nov)
    grasp_rotation_v2/             grasp initialisation + C5, P0 (20–24 Nov)
    c5_hw_v1/                      actuator audit follow-up, C5-EFFORT (24 Nov)
    c5_hw_v2/                      actuator refit, kit-start training, C5-HW-V2 (26 Nov)
    gait_efficiency/               finger rhythm vs turns per finger cycle, sim vs real hand (27 Nov)
    final_session_forecast/        hashed pre-session forecast for the final real-hand comparison (27 Nov)
    seed_jury/                     do the C5 seeds disagree before drops; jury of three seeds (27 Nov; null)
    pt_student/                    privileged teacher → transformer student by DAgger vs C5 (27–28 Nov; null)
    real_twin/                     simulator grounded in the hand's joint logs (GAT) vs the real hand (28–29 Nov; null)
    fast_fingers/                  why the simulated fingers are slow; motor fit to the hand's lag (29 Nov; fit failed on index/thumb)
    fast_fingers_2/                wider motor fit; C5 retrained with hand-speed fingers (29 Nov; EXPLORATORY)
      hardware_current_scaling/    real hand 30 Nov: C5s3, C5s3-F, model_400 at 0.8/0.7/0.6x current (EXPLORATORY; C5s3-F 4/5 at 0.6x)
  real_world/placement/            camera GO placement check target (advisory, not validated)
  real_world/cube_vision/          ArUco + RealSense cube tracker, gap filling, dashboard
asMagic/                           iPhone 17 Pro session videos tracked by asMagic (the professor's app), by session and policy
LEAP_Hand_RL_Deploy_Kit/           guarded hardware runtime, trial scheduler, monitors, logs, audit
  demo_current06.sh                the real-hand comparison at 0.6x current (C5s3, C5s3-F, model_400; optional GO check)
  quick_test.sh                    one 60-s test run of any policy at 0.6x current; no camera, no record
checkpoint/  policy/  simulation/  course model_400 package (viewer, policy, replay)
hardware/  config/                 course hardware bridge and gain profiles
scripts/                           launchers; make_readme_figures.py; make_hero_gif.sh
evidence/  reference/              course-provided recordings and the model_400 reference trajectory
```

## Reproduce

**The figures and headline numbers in this README** are regenerated from the committed result files:

```bash
uv run --no-project --with matplotlib --with numpy python scripts/make_readme_figures.py
```

**Each study** has a *Reproduction* section in its README with the exact training and evaluation commands. Training needs Linux with an NVIDIA GPU. The studies ran on a Slurm GPU cluster with 4096 parallel environments per run.

**The course baseline in simulation** (works on macOS; prerequisite: [`uv`](https://docs.astral.sh/uv/)):

```bash
scripts/setup.sh                                   # uv sync + self-tests
scripts/replay.sh --start-time 5                   # exact model_400 trajectory in MuJoCo
scripts/setup_training.sh && scripts/play_mjlab.sh # model_400 live in the full MJLab task
```

More options are in [docs/course_package.md](docs/course_package.md).

**The real hand** (supervised only): the comparison above is in [Run the comparison on the real hand](#run-the-comparison-on-the-real-hand). Also see the [deploy kit README](LEAP_Hand_RL_Deploy_Kit/README.md) and [TA_GUIDE.md](TA_GUIDE.md). Always do a torque-off shadow pass first. Keep the power cutoff within reach. Never weaken a current or temperature limit.

## Starting point and credits

The starting point is the course's Class 06 continuous-yaw package: the `model_400` checkpoint, the MJLab task and training source, the portable viewer and the guarded hardware bridge. Its README is kept unchanged in [docs/course_package.md](docs/course_package.md). The deploy kit (`LEAP_Hand_RL_Deploy_Kit/`) is the course's, extended here with the trial, monitoring and audit tools. LEAP Hand assets are under the MIT licence in [LICENSES/](LICENSES/). The 58 mm cube with ArUco markers is the MBZUAI cube.
