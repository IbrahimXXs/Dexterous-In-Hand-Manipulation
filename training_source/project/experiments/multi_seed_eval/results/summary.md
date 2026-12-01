20 evaluation seeds (12001–12020) × 16 episodes of 30 s per policy; real joint limits, random start grasps, full domain randomisation. Mean ± standard deviation over the evaluation seeds.

| Policy | Turns in 30 s | Cube lost before 30 s | Time held (s) | Rotation speed while held (rad/s) |
|---|---|---|---|---|
| model_400 (course) | 0.39 ± 0.06 | 24.4 ± 9.9 % | 24.5 ± 2.3 | 0.10 ± 0.01 |
| A (3 training seeds) | 1.19 ± 0.13 | 25.1 ± 9.4 % | 24.5 ± 2.3 | 0.30 ± 0.01 |
| C5 (3 training seeds) | 1.76 ± 0.11 | 18.8 ± 5.7 % | 26.0 ± 1.3 | 0.43 ± 0.02 |
| A seed 1 | 1.12 ± 0.12 | 25.3 ± 10.2 % | 24.2 ± 2.5 | 0.29 ± 0.01 |
| A seed 2 | 1.12 ± 0.16 | 28.1 ± 12.1 % | 24.2 ± 2.9 | 0.29 ± 0.01 |
| A seed 3 | 1.32 ± 0.15 | 21.9 ± 9.8 % | 24.9 ± 2.4 | 0.33 ± 0.01 |
| C5 seed 1 | 1.82 ± 0.16 | 21.2 ± 7.7 % | 25.5 ± 1.7 | 0.45 ± 0.02 |
| C5 seed 2 | 1.80 ± 0.13 | 14.4 ± 6.8 % | 26.8 ± 1.5 | 0.42 ± 0.03 |
| C5 seed 3 | 1.66 ± 0.14 | 20.6 ± 7.3 % | 25.6 ± 1.7 | 0.41 ± 0.02 |

C5 (3 training seeds) vs model_400 (course): +1.37 ± 0.02 (s.e.) turns, higher on 20 of 20 evaluation seeds, 4.6×.

C5 (3 training seeds) vs A (3 training seeds): +0.57 ± 0.02 (s.e.) turns, higher on 20 of 20 evaluation seeds, 1.5×.
