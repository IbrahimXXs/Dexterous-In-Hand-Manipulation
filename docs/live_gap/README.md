# Closing the gap between the live viewer and MJLab

The first live script (`scripts/live_policy.sh`, native MuJoCo on a CPU) turned the cube far less than the full MJLab task. This study finds why and closes most of the gap. Policy: `model_400`. Starts: the same 20 grasps of the task's cache for every row. Rule: summed yaw of the cube until it falls, 30 s, nominal physics.

| Live model (native MuJoCo, CPU) | Turns in 30 s, mean ± s.d. | Cube dropped | MJLab ÷ live | Joint error after 0.5 s (rad) |
|---|---|---|---|---|
| First live script | 0.10 ± 0.24 | 16/20 | 5.8× | 0.147 |
| + real cube mass (0.085 kg, was 0.280 kg) | 0.06 ± 0.31 | 17/20 | 9.5× | 0.154 |
| + motor model, observation scaling, command limits | 0.30 ± 0.34 | 3/20 | 2.0× | 0.072 |
| + 50 ms delay and command interpolation | 0.34 ± 0.28 | 2/20 | 1.8× | 0.029 |
| + MJLab contact and solver settings | 0.32 ± 0.29 | 1/20 | 1.9× | 0.021 |
| **MJLab reference** (same policy, starts and rule) | 0.61 ± 0.29 | 1/20 | 1 | 0 |

**What was wrong with the live script**
1. **Cube mass:** the cube's visual mesh added 0.195 kg, so the cube weighed 0.280 kg instead of 0.085 kg. Fixed in `models/scene_right_mbzuai_cube.xml`.
2. **Motors:** generic position actuators instead of the task's per-joint PD gains, torque limits, armature and friction loss.
3. **Observation scaling and command limits:** `std + 1e-8` instead of `std + 1e-2`, and hard instead of soft joint limits.
4. **Delay:** no 50 ms action delay and no command interpolation. MJLab's delay buffer starts empty, which is reproduced.
5. **Contact:** lower friction and different solver settings.

**Result:** drops fall from 16/20 to 1/20 (MJLab: 1/20), joint angles follow MJLab 7 times more closely (0.147 to 0.021 rad after 0.5 s), and the rotation gap shrinks from 5.8× to 1.9×. The remaining 1.9× was not isolated; the two contact solvers (MuJoCo on CPU, MuJoCo Warp) are the most likely cause.

**Why the earlier "15×" was too large:** it compared one live run from grasp 312 (0.09 turns) with one recorded MJLab trajectory (seed 11, 1.31 turns). From grasp 312 MJLab itself makes 0.19 turns, and over the 20 starts its mean is 0.61.

**Reproduce**

```bash
uv run python simulation/live_gap.py                              # live rows (CPU, about 1 minute)
cd training_source/project                                        # MJLab reference (training environment)
uv run python scripts/export_live_model_params.py                 # models/mjlab_nominal_params.json
uv run python scripts/live_gap_reference.py ../../docs/live_gap/results.json ../../docs/live_gap/mjlab_reference.json
```

The viewer uses the full model by default: `scripts/live_policy.sh` (`--actuator original` shows the first version).
