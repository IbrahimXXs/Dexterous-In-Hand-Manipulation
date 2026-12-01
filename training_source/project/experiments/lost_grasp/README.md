# Lost-grasp maps: where each policy keeps the cube and where it loses it

**Question:** where on the hand does each policy hold the cube, and where does the cube go when the grasp is lost, on the real hand and in simulation?

![Hold and loss areas on the real hand, 30 Nov](figures/lost_grasp_photo.png)

![Hold and loss areas of every filmed policy, simulation and real hand](figures/lost_grasp_maps.png)

## Method

- **One hand frame for everything (mm):** x along the fingers (positive towards the fingertips), y from index to ring.
- **Real hand, 30 Nov:** cube pose from the RealSense videos with our ArUco tracker, then camera to hand. The projected hand model overlays the real hand within a few pixels, and the placed cube comes out standing on the palm within 3 mm.
- **Real hand, 20–25 Nov:** the asMagic wireframe, with a camera fitted to it. This independent calibration gives 91 mm between the index and ring motors (90 mm on the hand) and places the cube 2–12 mm from the RealSense result.
- **Simulation:** cube paths of the [multi-seed evaluation](../multi_seed_eval/README.md) and of `scripts/sim_paths.py` (random start grasps, real joint limits).
- **Hold area:** the smallest area holding 80% of the time with the cube held. **Loss area:** positions from which the grasp is lost within 2 s in at least half of the visits.
- **Loss time:** asMagic's "cube lost" label; on 30 Nov, the moment the cube arrives where it finally rests. Guard stops are not counted as losses, and damaged clips count only until they end.

## Results on the real hand

| Policy | Held to the end | Time held (s, mean ± s.d.) | Where the lost cubes ended |
|---|---|---|---|
| `model_400` | 0% | 10.2 ± 4.2 | wrist 69%, ring side 31% |
| A seed 3 | 33% | 28.1 ± 27.7 | wrist 100% |
| R1 | 0% | 9.3 ± 1.2 | wrist 50%, ring side 25%, over the palm 25% |
| P0 | 0% | 8.8 ± 12.1 | thumb/index side 100% |
| C5 seed 1 | 50% | 40.2 ± 23.3 | wrist 50%, fingertips 50% |
| C5 seed 3 | 4% | 19.0 ± 18.0 | wrist 77%, ring side 9%, over the palm 9%, thumb/index side 5% |
| **C5s3-F** | **60%** | **40.1 ± 25.8** (median 60) | wrist 75%, ring side 25% |

63 filmed runs, 3 to 23 per policy. Time held counts until the grasp is lost; a run held to the end counts as 60 s.

- **One failure explains most losses.** 64% of the lost cubes slid back towards the wrist, behind the reach of the fingers.
- **Policies have their own signature.** P0 always lost it on the thumb/index side, `model_400` on the wrist and ring side.
- **C5s3-F keeps the cube where the fingers can work it,** over the knuckles, and held 60% of its runs to the end: 40 s on average, 4 times as long as `model_400`.
- **Camera check of 30 Nov:** every `model_400` and C5s3 run that the operator ended early finished with the cube outside the hold area, so they were lost grasps, also where the trial sheet has no drop mark.
- **Use:** the next reward or start pose should act against the wrist direction (x below −60 mm) instead of penalising every direction alike.

Limits: few runs for A3, R1, P0 and C5 seed 1; the 30 Nov runs mix 210–280 mA; hand positions are good to about 5–10 mm.

## Results in simulation

| Policy | Held to the end (30 s) | Time held (s, mean ± s.d.) | Direction of the cube when the grasp was lost |
|---|---|---|---|
| `model_400` | 74% | 24.2 ± 10.6 | wrist 45%, ring side 31%, thumb/index side 14%, fingertips 10% |
| A seed 3 | 76% | 24.5 ± 10.1 | thumb/index side 47%, wrist 35%, ring side 12%, fingertips 5% |
| R1 | 79% | 26.8 ± 7.0 | ring side 37%, wrist 30%, thumb/index side 22%, fingertips 11% |
| P0 | 94% | 28.9 ± 4.8 | thumb/index side 62%, wrist 38% |
| C5 seed 1 | 77% | 25.0 ± 9.4 | wrist 38%, ring side 31%, thumb/index side 21%, fingertips 10% |
| C5 seed 3 | 78% | 25.3 ± 9.1 | wrist 49%, ring side 26%, thumb/index side 13%, fingertips 11% |
| **C5s3-F** | 84% | 26.6 ± 8.3 | wrist 35%, ring side 25%, thumb/index side 20%, fingertips 20% |

128 to 240 episodes per policy, random start grasps, full domain randomisation. C5s3-F runs in the simulator it was tuned in. The direction is the main direction of the shift from the start position.

- **The wrist side is also the most common direction in simulation:** 40% of the losses.
- **P0 goes to the thumb/index side here too:** 62% of its simulated losses, 100% on the hand.
- **How the cube is lost differs.** In simulation the cube tips over (more than 0.8 rad) while it is still over the knuckles, 20–28 mm from its start. On the hand it slides away, by a median of 54 mm from its first tracked position (53 losses). The simulation ends the episode at the tip, so it never sees the slide.

## Reproduce

```bash
uv run --extra vision python training_source/project/experiments/lost_grasp/scripts/track_realsense.py VIDEOS TIMESTAMPS   # release real-hand-2026-11-30
uv run --extra vision --with scipy python training_source/project/experiments/lost_grasp/scripts/track_asmagic.py asMagic
uv run python training_source/project/experiments/lost_grasp/scripts/losses.py asMagic
cd training_source/project && python experiments/lost_grasp/scripts/sim_paths.py R1      # also P0, C5s3F (training environment)
uv run --no-project --with numpy --with mujoco python training_source/project/experiments/lost_grasp/scripts/collect_sim.py
uv run --no-project --with matplotlib --with numpy --with opencv-python-headless --with mujoco python training_source/project/experiments/lost_grasp/scripts/figure.py
```
