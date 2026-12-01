# Multi-seed evaluation against the course baseline

**Question:** how do `model_400`, our baseline A and C5 compare over many evaluation seeds, with spread and failure rate?

**Protocol** (fixed in `scripts/evaluate.py` before the runs):
- 20 evaluation seeds (12001–12020), used by no earlier study; 16 episodes of 30 s per seed, so 320 episodes per policy.
- Real joint limits (task `Mjlab-Leap-RetV1-A`), random start grasps (239-grasp cache), the task's full domain randomisation, deterministic policy mean, first episode only.
- `model_400` runs with the action clipping it was trained with; the study policies use tanh. `model_400` was trained under the course's wider joint limits; here every policy runs under the hand's real limits, as on the hardware.
- Rollout and metrics: `grasp_rotation_v2` `rollout` and `summary_per_env`, unchanged. Simulation only.
- Run on CPU (MuJoCo Warp), about 10 minutes per item; a GPU is used when present.

**Result** (`results/summary.md`, `results/summary.json`, per-episode data in `results/items/`):

![Turns, cube lost and speed for model_400, A and C5, one dot per evaluation seed](../../../../docs/figures/readme/multi_seed.png)

20 evaluation seeds (12001–12020) × 16 episodes of 30 s per policy; real joint limits, random start grasps, full domain randomisation. Mean ± standard deviation over the evaluation seeds.

| Policy | Turns in 30 s | Cube lost before 30 s | Time held (s) | Rotation speed while held (rad/s) |
|---|---|---|---|---|
| model_400 (course) | 0.39 ± 0.06 | 24.4 ± 9.9 % | 24.5 ± 2.3 | 0.10 ± 0.01 |
| A (3 training seeds) | 1.19 ± 0.13 | 25.1 ± 9.4 % | 24.5 ± 2.3 | 0.30 ± 0.01 |
| **C5 (3 training seeds)** | **1.76 ± 0.11** | **18.8 ± 5.7 %** | **26.0 ± 1.3** | **0.43 ± 0.02** |
| A seed 1 | 1.12 ± 0.12 | 25.3 ± 10.2 % | 24.2 ± 2.5 | 0.29 ± 0.01 |
| A seed 2 | 1.12 ± 0.16 | 28.1 ± 12.1 % | 24.2 ± 2.9 | 0.29 ± 0.01 |
| A seed 3 | 1.32 ± 0.15 | 21.9 ± 9.8 % | 24.9 ± 2.4 | 0.33 ± 0.01 |
| C5 seed 1 | 1.82 ± 0.16 | 21.2 ± 7.7 % | 25.5 ± 1.7 | 0.45 ± 0.02 |
| C5 seed 2 | 1.80 ± 0.13 | 14.4 ± 6.8 % | 26.8 ± 1.5 | 0.42 ± 0.03 |
| C5 seed 3 | 1.66 ± 0.14 | 20.6 ± 7.3 % | 25.6 ± 1.7 | 0.41 ± 0.02 |

C5 (3 training seeds) vs model_400 (course): +1.37 ± 0.02 (s.e.) turns, higher on 20 of 20 evaluation seeds, 4.6×.

C5 (3 training seeds) vs A (3 training seeds): +0.57 ± 0.02 (s.e.) turns, higher on 20 of 20 evaluation seeds, 1.5×.

C5 also loses the cube less often: 5.6 ± 1.9 (s.e.) percentage points below `model_400` and 6.4 ± 1.6 below A.

## Reproduce

```bash
cd training_source/project
python experiments/multi_seed_eval/scripts/evaluate.py POLICY SEED     # policies: model_400 A1 A2 A3 C5s1 C5s2 C5s3
uv run --no-project --with matplotlib --with numpy python experiments/multi_seed_eval/scripts/summarise.py
```

The cube paths that `evaluate.py` writes to `data/` (about 10 MB) are not kept in git; `../lost_grasp/data/sim_paths.npz` holds them at 5 Hz.
