<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme/leapirouette_dark.svg">
  <img alt="LEAPirouette" src="docs/figures/readme/leapirouette.svg" width="460">
</picture>

# Blind in-hand cube rotation on the LEAP Hand, from simulation to the real hand

**LEAPirouette:** LEAP Hand + pirouette, a full turn on one spot. A right LEAP Hand rotates a 58 mm cube about the vertical axis using **only its own joint readings**: no camera, no tactile sensors and no cube pose in the policy. We rebuilt the training environment, designed the reward, trained our own policies, put them on the real hand and measured every step from simulation to hardware.

**AI use:** Claude (Anthropic) assisted with coding, analysis and documentation. The team ran the real-hand sessions and is responsible for the work.

<img alt="The real LEAP hand rotating the cube for a full 60-second trial with C5 seed 1 (20 Nov), filmed with an iPhone 17 Pro and tracked by the asMagic app: the overlay shows the tracked cube, its rotation, quarter turns, speed and time in hand, at 6x speed" src="docs/figures/readme/asmagic_c5_seed1_20nov.gif" width="720">

*Our policy C5 on the real hand: a full 60-s trial at 6× speed, tracked by **asMagic**, the professor's app. All 59 session videos: [asMagic/](asMagic/README.md).*

| | Course baseline `model_400` | Ours | |
|---|---|---|---|
| **Real hand**, full turns per 60-s trial (20 Nov) | 0.50 ± 0.20 (n = 4) | **C5: 3.48 ± 0.55** (n = 5) | **7×** |
| **Real hand**, mean time the cube is held (30 Nov, 10 filmed runs each) | 11 ± 4 s | **C5s3-F: 40 ± 26 s** (median 60 s) | **3.7×** |
| **Simulation**, turns in 30 s (20 evaluation seeds) | 0.39 ± 0.06 | **C5: 1.76 ± 0.11** | **4.6×** |
| **Simulation**, rotation speed while held | 0.10 rad/s | **C5: 0.43 rad/s** | **4.3×** |
| **Real hand at 210 mA**, full 60-s runs (30 Nov, exploratory) | 0 of 5 | **C5s3-F: 4 of 5** | median 14 quarter turns |

Policy names (A, R1, P0, C5, C5s3-F, …) are explained in the [policy index](#policy-index); the reward each one was trained with is written out under [reward and costs](#reward-and-costs-per-step).

## Pipeline: from training to the cube state

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme/pipeline_dark.svg">
  <img alt="Pipeline with photos. Learning: 1, train in simulation with 4096 hands in parallel. Transfer: 2, deploy on the real hand, shown beside its simulated twin. Measurement: 3, record with the asMagic app on an iPhone; 4, track the cube on the computer from its ArUco markers; 5, read the cube state, for example 3.8 turns in 60 s. The measured motor response and failures guide the next training." src="docs/figures/readme/pipeline.svg">
</picture>

## Our contributions

The course supplied a starting point: the `model_400` checkpoint, its MJLab task, the hand model, the viewer and the guarded deploy kit. **Everything below is our work.**

| Area | What we did | Result |
|---|---|---|
| **Training environment** | Found and fixed four bugs in the course task: stale reset anchor, singular tilt, Euler yaw measure, saturated actions ([report §3](docs/report/REPORT.md)) | Tilted starts no longer end at once (98–100% of them did); covered by 22 tests |
| **Reward design** | Retention penalty (R1), then a wider yaw-speed clip (**C5**) ([study](training_source/project/experiments/grasp_rotation_v2/README.md)) | +49% turns over our PPO baseline (3 training seeds each, p = 0.0025) |
| **Training** | 25 PPO runs from scratch and 3 fine-tunings, up to 393 M steps each, under the hand's real joint limits since 17 Nov | Policies A, C, D, R1, P0, C5, C5-EFFORT, C5-FAST, C5s3-F |
| **Motor identification** | Traced the slow simulated fingers to velocity damping and refitted the motor to our hand's logs ([study](training_source/project/experiments/fast_fingers_2/README.md)) | Finger lag 285 → 82 ms (hand: 79 ms); gave **C5s3-F** |
| **Real hand** | Six real-hand sessions, 105 logged runs, trial scheduler, audit and analysis tools ([logs](LEAP_Hand_RL_Deploy_Kit/logs)) | 7× the baseline's rotation; safety stops 9/16 → 0/13 (350 mA) |
| **Sensing without sensors** | Cube-state and fingertip-force estimators from joint readings alone ([force](training_source/project/experiments/force_estimation/README.md), [state](training_source/project/experiments/scratch_state_estimation/README.md)) | Force error 0.19 N (R² 0.78); cube 10.2 mm, 16.8° on an unseen policy; run live on the hand |
| **Camera measurement** | **asMagic app** (iPhone 17 Pro) for data recording; turns, speed and time in hand are tracked from the cube's markers ([59 videos](asMagic/README.md))<br>ArUco + RealSense tracking with gap filling, recorded per trial ([guide](docs/live_vision_digital_twin.md)) | Within 1.1 quarter turns of the operator on average (27 attempts, 30 Nov) |
| **Lost-grasp maps** | Tracked the cube in 76 real-hand videos and in simulation, in one hand frame ([study](training_source/project/experiments/lost_grasp/README.md)) | Shows where each policy holds and loses the cube: 64% of the losses go to the wrist side |
| **Live viewer** | Motor, delay and contact model; fixed the cube mass ([study](docs/live_gap/README.md)) | Gap to MJLab 5.8× → 1.9×, drops 16/20 → 1/20 |

## Real-hand results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme/real_hand_attempts_dark.png">
  <img alt="Real-hand results. Left: full revolutions per 60-second trial for each policy and session; C5 seed 1 averages 3.48 on 20 Nov against 0.50 for model_400 and A3. Right: every attempt, placed at the time the cube was lost or the run stopped, marked as held, dropped or safety stop." src="docs/figures/readme/real_hand_attempts.png">
</picture>

*Every logged attempt of the 20, 24 and 25 Nov sessions.*

- **Speed transferred.** C5 turns at 3.6 full revolutions per minute while held on the hand, against 3.7 in simulation. Seed 3 reaches 4.4.
- **Safer.** A 350 mA simulation screen picked seed 3 before the session: **0 safety stops in 13 attempts, against 9 in 16** (Fisher p = 0.001).
- **Longer holds (30 Nov, exploratory).** C5s3-F, fine-tuned with the motor fitted to our hand, ran the full 60 s in **4 of 5** attempts at 210 mA; C5s3 and `model_400` in 0 of 5 each ([report](training_source/project/experiments/fast_fingers_2/hardware_current_scaling/README.md), [videos](training_source/project/experiments/fast_fingers_2/hardware_current_scaling/VIDEOS.md)).
- **Gait understood.** Speed is finger rhythm × turns per finger cycle. Both C5 seeds keep their simulated rhythm on the hand within 2%, and seed 3 also keeps its turns per cycle (0.99 → 1.08) ([gait study](training_source/project/experiments/gait_efficiency/README.md)).

To run the comparison yourself: [docs/real_hand_demo.md](docs/real_hand_demo.md).

## Where each policy loses the cube

<img alt="Hold and loss areas drawn on a photo of the real hand for model_400, C5 seed 3 and C5s3-F: the hold area lies over the knuckles; the loss area lies behind it, towards the wrist and the ring side" src="training_source/project/experiments/lost_grasp/figures/lost_grasp_photo.png">

*Real hand, 30 Nov, tracked from the camera videos. Green: where the policy holds the cube. Red: where it loses it. Dots: where a lost cube came to rest.*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="training_source/project/experiments/lost_grasp/figures/lost_grasp_maps_dark.png">
  <img alt="Hold and loss areas of seven policies in simulation and on the real hand, drawn on a top view of the hand" src="training_source/project/experiments/lost_grasp/figures/lost_grasp_maps.png">
</picture>

*Every filmed policy, simulation and real hand, in the same hand frame (63 filmed runs, 3 to 23 per policy). Labels: share held to the end and mean time held. The simulation ends an episode when the cube tips, so its dots stay near the hold area.*

- **One failure explains most losses:** 64% of the lost cubes slid back towards the wrist, out of the fingers' reach.
- **C5s3-F keeps the cube over the knuckles** and held 60% of its filmed runs to the end, against 0% for `model_400` and 4% for C5 seed 3. On average it holds for **40 s**, against 10 s and 19 s.
- **Each policy has its own signature:** P0 lost it on the thumb side every time, `model_400` on the wrist and ring side.
- **Simulation points the same way:** the wrist side is the most common direction there too (40%), and P0 again goes to the thumb side (62%).
- **The camera confirms the 30 Nov result:** every C5s3 and `model_400` run that the operator ended early finished with the cube outside the hold area.
- **It tells us what to fix next:** act against the wrist direction, not against every direction alike ([study](training_source/project/experiments/lost_grasp/README.md)).

## Simulation: 20 seeds, with baselines

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme/multi_seed_dark.png">
  <img alt="Multi-seed evaluation in simulation: turns in 30 s, share of episodes that lose the cube before 30 s, and rotation speed while held, for model_400, our baseline A and C5, with one dot per evaluation seed" src="docs/figures/readme/multi_seed.png">
</picture>

| Policy | Turns in 30 s | Cube lost before 30 s | Time held (s) | Speed while held (rad/s) |
|---|---|---|---|---|
| Course baseline `model_400` | 0.39 ± 0.06 | 24.4 ± 9.9 % | 24.5 ± 2.3 | 0.10 ± 0.01 |
| Our PPO baseline A (3 training seeds) | 1.19 ± 0.13 | 25.1 ± 9.4 % | 24.5 ± 2.3 | 0.30 ± 0.01 |
| **C5 (3 training seeds)** | **1.76 ± 0.11** | **18.8 ± 5.7 %** | **26.0 ± 1.3** | **0.43 ± 0.02** |

Mean ± s.d. over the evaluation seeds, 16 episodes each (320 episodes per network). Each training seed separately: [results](training_source/project/experiments/multi_seed_eval/results/summary.md).

C5 turns further than `model_400` on 20 of 20 evaluation seeds and further than our PPO baseline A on 20 of 20, and it loses the cube less often than both. All policies share the hand's real joint limits, random start grasps and domain randomisation ([protocol and data](training_source/project/experiments/multi_seed_eval/README.md)). The larger GPU evaluation (4096 environments per policy, held-out seeds) agrees: C5 1.79 against A 1.20 turns ([C5 seeds](training_source/project/experiments/grasp_rotation_v2/results/c5_seeds.md)). From the robust start grasp 49, C5 reaches **2.36 turns with 0.3% failures**.

### Speed in context

| Cube rotation without object sensing | Speed (rad/s) | Source |
|---|---|---|
| Allegro Hand, simulation | 0.083 | [LEAP Hand paper](https://arxiv.org/abs/2309.06440), Table VII |
| LEAP Hand, simulation | 0.229 | same |
| `model_400` (course), simulation | 0.10 | 20 seeds, above |
| Our baseline A, simulation | 0.30 | same |
| **Our C5, simulation** | **0.43** | same |
| **Our C5, real hand** (20 Nov, while held) | **0.38** | [audit](docs/hardware_policy_actuator_audit_2026-11-20.md) |
| **Our C5 seed 3, real hand** (24 Nov, holds ≥ 20 s) | **0.46** | [session](docs/hardware_session_2026-11-24.md) |

C5 turns 1.9× as fast in simulation as the LEAP Hand paper's policy, which uses the same ±0.25 rad/s reward clip that C5 widens. The cube, simulator and start poses differ, so this is a reference point and not a head-to-head test.

## Learning curves and reward terms

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme/training_curves_dark.png">
  <img alt="Learning curves of baseline A and C5 over three training seeds: validation turns per 30 s, training episode length, and reward by term at the end of training" src="docs/figures/readme/training_curves.png">
</picture>

C5 passes A after about 200 updates and ends 50% higher (1.74 against 1.16 validation turns), with longer episodes from the start. Rotation is the dominant reward term; the penalties together stay below a third of it. Data: [docs/training_curves/](docs/training_curves) (from the original training logs).

## Gaps found, measured and closed

| Gap between simulation and the hand | Before | After | How |
|---|---|---|---|
| Finger response lag | 285 ms | **82 ms** (hand 79 ms) | Motor model fitted to our hand's logs |
| Sideways joint limits | ±1.05 rad in training | **±0.52 rad** | All our policies train under the hand's limits |
| Safety stops on the hand (350 mA, 20–24 Nov) | 9 of 16 | **0 of 13** | 350 mA simulation screen picks the seed |
| Failures from the start grasp (simulation) | 23.6% | **0.7%** | One robust start grasp, no retraining |
| Late control steps on the hand | 19–22% | **4.9%** | USB latency timer traced and fixed |
| Cube measurement on the hand | by eye | **camera, every 30 Nov attempt** | Marker layout re-measured, hidden frames filled in |
| Live viewer against MJLab | 5.8× slower, 16/20 drops | **1.9×, 1/20 drops** | Cube mass, motor, delay and contact model ([study](docs/live_gap/README.md)) |

## How the best policies were built

1. **A:** fixed environment, real joint limits, PPO with 4096 environments and 3001 updates.
2. **C5:** retention penalty, and the yaw-speed clip widened from ±0.25 to ±0.5 rad/s so faster rotation is rewarded.
3. **C5s3:** training seed 3, chosen by the 350 mA screen.
4. **C5s3-F:** 1000 more updates with the fitted motor (measured stiffness, damping ×0.1, delay 0–10 ms, 350 mA torque limit). In that simulator it holds the cube for 60 s from 94.7% of starts, against 79.5% before.

### Policy index

| Name | What it is |
|---|---|
| `model_400` | Course baseline: the supplied checkpoint (fine-tune, update 400) |
| **A** | Our PPO baseline: corrected task, course reward, the hand's real joint limits; 3 seeds |
| **A3** | A, training seed 3 |
| **R1** | A + retention cost + grasp-loss term |
| **P0** | R1 with tilt-only retention (no position part) |
| **C5** | R1 with the rotation clip widened to ±0.5 rad/s; seed 1 unless a seed is named |
| **C5s3** | C5, training seed 3, chosen by the 350 mA simulation screen |
| **C5s3-F** | C5s3 + 1000 PPO updates with the motor model fitted to our hand |
| C, D | Earlier tests: the joint input plus 19 cube features from a learned estimator (C) or from the simulator itself (D, simulation only) |
| C5-EFFORT, C5-FAST | C5's recipe trained at the hand's 350 mA limit (EFFORT) or retrained from scratch with the fitted motor (FAST); simulation studies |

### Policy and reward: course `model_400` → our C5

Both are PPO actor-critic policies. The actor is the policy that runs on the hand; the critic only helps during training.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme/policy_reward_dark.svg">
  <img alt="Left: the PPO actor-critic. Input of 320 joint numbers (the last 10 steps of 16 joint angles and 16 commands), actor MLP 512-512-256, output of 16 joint steps of at most 1/24 rad, 20 times a second; the course clips the output at plus or minus 1, ours uses tanh. The critic has the same size, also sees the cube's pose, speed, size, mass and friction, and is used in training only. Right: rotation reward against cube speed; the course reward, also used by A, stops at 0.25 rad/s, C5's at 0.5 rad/s; A runs at 0.30 and C5 at 0.43 rad/s." src="docs/figures/readme/policy_reward.svg">
</picture>

| | Course `model_400` | Ours, C5 |
|---|---|---|
| **Actor input** | 320 numbers: the last 10 steps of 16 joint angles and 16 commands | same (no camera, touch or cube pose) |
| **Actor network** | MLP 512-512-256, ELU | same |
| **Critic** (training only) | MLP 512-512-256; also sees the cube's pose, speed, size, mass and friction | same |
| **Output** | 16 joint steps of at most 1/24 rad, 20 times a second; clipped at ±1 | same steps, through **tanh** (fixes the saturated actions) |
| **Joint limits** | ±1.05 rad sideways | **±0.52 rad**, as on the hand |
| **Training** | fine-tune on 6 GPUs, checkpoint at update 400 | **3000 updates from scratch**, 4096 environments |
| **Reward: rotation** | 1.25 × yaw speed, clipped at 0.25 rad/s | clipped at **0.5 rad/s** |
| **Reward: retention** | – | **−0.05**: the cube drifts or tilts out of its safe area |
| **Reward: grasp lost** | – | **−10**, once, when the cube's pose is lost |
| **Reward: other terms** | cube dropped −10, cube speed −0.3, pose −0.1, torque −0.1, work −0.05 | same |

#### Reward and costs per step

C5's reward, with the weights it was trained with. The two terms marked *ours* are new; the course `model_400` uses the same terms and weights with the rotation clip at ±0.25 rad/s and without those two.

```math
\begin{aligned}
r \;=\;& 1.25\,\mathrm{clip}(\omega_z,\ \pm 0.5)\,d \;-\; 0.3\,\lVert v \rVert_1 \;-\; 0.1\sum_j \max\big(0,\ |q_j - q_j(0)| - 0.4\big)^2 \\
&-\; 0.1\sum_j \tau_j^2 \;-\; 0.05\Big(\sum_j \tau_j\,\dot q_j\Big)^2 \;-\; 10\cdot\mathbf{1}[\text{cube fell}] \\
&\underbrace{-\;10\cdot\mathbf{1}[\text{grasp lost}] \;-\; 0.05\,R_{\text{ret}}}_{\text{ours}}
\end{aligned}
```

```math
R_{\text{ret}} \;=\; \sum_{k \in \{+x,\,+y,\,-z\}} \mathrm{clamp}\big(z_k - 1.5,\ 0,\ 3\big)^2 \;+\; \mathrm{clamp}\Big(\frac{\theta_{\text{tilt}} - 0.5}{0.1},\ 0,\ 3\Big)^2
```

- $`\omega_z`$: the cube's spin rate about the palm axis (rad/s), a finite difference averaged over 4 steps. $`d = 1`$, or $`0.1`$ once the cube has drifted more than 2 cm or tilted more than 0.35 rad from where it started.
- $`v`$: cube velocity. $`q_j`$, $`\tau_j`$, $`\dot q_j`$: angle, torque and speed of joint $`j`$; $`q_j(0)`$ is its angle at reset.
- $`z_k`$: the cube's offset in the palm frame toward +x, +y and −z, in standard deviations of the positions in runs that kept the cube. $`\theta_{\text{tilt}}`$: tilt from the starting attitude (rad). Inside that safe area $`R_{\text{ret}} = 0`$.
- Grasp lost: paid once, on the step the cube's pose leaves its limits, and not when the cube has already fallen (that costs the −10 drop term instead).

Settings: [model_400](LEAP_Hand_RL_Deploy_Kit/examples/reference_policy/agent.yaml) ([env](LEAP_Hand_RL_Deploy_Kit/examples/reference_policy/env.yaml)), [C5](training_source/project/experiments/grasp_rotation_v2/deploy/policies/C5_seed1/params/agent.yaml) ([env](training_source/project/experiments/grasp_rotation_v2/deploy/policies/C5_seed1/params/env.yaml)).

## How the work was run

- **Pre-registered:** from 17 Nov, each training study's protocol, thresholds and seeds were written and hashed before training.
- **Every attempt logged:** completed runs, drops and safety stops, with the checkpoint hash, currents and joint data.
- **Checked deployment:** each policy matches its training network within 3e-5 and passes a torque-off shadow run before moving the hand.
- **Guarded hardware:** current, temperature, tracking and velocity aborts on every run.
- **Traceable:** each number in the report is linked to a file ([NUMBERS.md](docs/report/NUMBERS.md)).

**Full record:** [project report](docs/report/REPORT.md) · [study log](docs/STUDY_LOG.md) with every study, what did not work and the limits of each result.

## Which data is whose

| Folder | Content | Origin |
|---|---|---|
| `LEAP_Hand_RL_Deploy_Kit/logs`, `audit` | Our real-hand runs, trial records and audits (17–30 Nov) | **Team03** |
| `asMagic/` | Our session videos, tracked by asMagic | **Team03** |
| `training_source/project/experiments/` | Our studies: code, logs, checkpoints, results | **Team03** |
| `docs/hardware_session_*.md`, `docs/report/` | Our session reports and report | **Team03** |
| `evidence/`, `reference/`, `checkpoint/model_400.pt` | Course-provided recordings, reference trajectory and baseline ([details](evidence/README.md)) | Course |

## Repository map

```text
README.md                  this page
docs/                      report, study log, session reports, live-gap study, training curves
training_source/project/   training tasks (src/) and one folder per study (experiments/)
LEAP_Hand_RL_Deploy_Kit/   hardware runtime, guards, policies, run logs, trial and analysis tools
asMagic/                   session videos tracked by asMagic
simulation/  policy/       live viewer and replay
scripts/  tests/           figures, vision tools, tests
checkpoint/  models/  hardware/  reference/  evidence/   course package
```

## Reproduce

```bash
uv sync --extra vision && uv run pytest                    # environment and tests
scripts/live_policy.sh                                     # model_400 live, with the MJLab-like motor model
uv run python simulation/live_gap.py                       # live-gap table
uv run --no-project --with matplotlib --with numpy python scripts/make_readme_figures.py      # result figures
uv run --no-project --with matplotlib --with numpy python scripts/make_training_curves.py     # learning curves
uv run --no-project --with fonttools --with uharfbuzz python scripts/make_pipeline_svg.py      # pipeline figure
uv run --no-project --with fonttools --with uharfbuzz python scripts/make_policy_reward_svg.py # policy and reward figure
```

**Run a policy on the LEAP Hand** (supervised, power cutoff within reach; Linux PC with the hand plugged in):

```bash
cd LEAP_Hand_RL_Deploy_Kit
./install.sh                              # once: Python, Dynamixel SDK, USB access, offline self-test
./leap.sh check                           # all 16 motors answer, torque stays off
./leap.sh inspect policies/C5s3F          # the policy loads and gives valid commands (no hardware)
./leap.sh shadow  policies/C5s3F          # 30 s, torque off; required once per policy and hand
./leap.sh run     policies/C5s3F          # powered, 30 s: type YES, place the cube during the 5-s countdown
./leap.sh report                          # summary of the newest run log
./quick_test.sh   C5s3F                   # powered, 60 s at 210 mA (--scale 0.8, --seconds 30, --keep-log)
```

Any policy works: replace `C5s3F` with `M400` (course baseline), `A3`, `R1`, `P0`, `C5` (seed 1), `C5s2` or `C5s3`. For your own checkpoint, copy `model_XXXX.pt` and `params/` into `PUT_YOUR_RL_FILES_HERE/` and leave the policy name out. `Ctrl+C` returns the hand home and turns the torque off. Full comparison with camera and trial records: [docs/real_hand_demo.md](docs/real_hand_demo.md).

**Record runs with the iPhone (asMagic):**
- camera video plus a video with the analysis overlaid;
- live cube rotation;
- a placement check that shows GO before each run.

Every kit run is recorded automatically; details are in [asMagic_pipeline/README.md](asMagic_pipeline/README.md).

```bash
cd asMagic_pipeline && uv sync                   # once
uv run asrec watch --ip <iPhone IP> --placement      # keep open; run ./leap.sh ... in another terminal
uv run asrec placement-teach --ip <iPhone IP>        # optional: teach the cube's start position with the phone
```

- **Training** (Linux, NVIDIA GPU): `scripts/setup_training.sh`, then the commands in each study's README.
- **Multi-seed evaluation** (GPU or CPU): [training_source/project/experiments/multi_seed_eval](training_source/project/experiments/multi_seed_eval/README.md).
- **Real hand** (supervised): [kit README](LEAP_Hand_RL_Deploy_Kit/README.md), [TA_GUIDE.md](TA_GUIDE.md) and [docs/real_hand_demo.md](docs/real_hand_demo.md).
- **Course baseline:** [docs/course_package.md](docs/course_package.md).

## Credits

Starting point: the course's Class 06 continuous-yaw package and deploy kit (ROB7103/8103, MBZUAI). LEAP Hand model: MIT licence ([LICENSES/](LICENSES/)). Video tracking: asMagic, the professor's app. LEAP Hand: Shaw et al., [arXiv 2309.06440](https://arxiv.org/abs/2309.06440). Software: MJLab, MuJoCo, MuJoCo Warp, rsl_rl. Full references in the [report](docs/report/REPORT.md).
