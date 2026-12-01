| Live model (native MuJoCo, CPU) | Turns in 30 s, mean ± s.d. | Cube dropped | MJLab ÷ live | Joint error after 0.5 s (rad) |
|---|---|---|---|---|
| First live script | 0.10 ± 0.24 | 16/20 | 5.8× | 0.147 |
| + real cube mass (0.085 kg, was 0.280 kg) | 0.06 ± 0.31 | 17/20 | 9.5× | 0.154 |
| + motor model, observation scaling, command limits | 0.30 ± 0.34 | 3/20 | 2.0× | 0.072 |
| + 50 ms delay and command interpolation | 0.34 ± 0.28 | 2/20 | 1.8× | 0.029 |
| + MJLab contact and solver settings | 0.32 ± 0.29 | 1/20 | 1.9× | 0.021 |
| **MJLab reference** (same policy, starts and rule) | 0.61 ± 0.29 | 1/20 | 1 | 0 |
