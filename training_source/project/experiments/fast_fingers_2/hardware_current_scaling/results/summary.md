| Policy | Current limit | n | Completed 60 s | Safety stops | Held s (median) | Operator quarter turns (median) | Quarter turns/min while held ≥ 10 s (median) | Camera quarter turns (median) |
|---|---|---|---|---|---|---|---|---|
| C5s3 | 350 mA (1×) | 18 | 5/18 | 0 | 7.2 | 2.5 | 16.0 | – |
| C5s3 | 280 mA (0.8×) | 4 | 0/4 | 1 | 16.9 | 5.0 | 11.3 | 2.7 |
| C5s3 | 245 mA (0.7×) | 1 | 0/1 | 0 | 27.1 | 9.0 | 19.9 | 6.0 |
| C5s3 | 210 mA (0.6×) | 5 | 0/5 | 1 | 11.6 | 2.5 | 10.3 | 0.8 |
| C5s3F | 280 mA (0.8×) | 5 | 2/5 | 0 | 16.3 | 4.0 | 13.9 | 2.9 |
| C5s3F | 210 mA (0.6×) | 5 | 4/5 | 0 | 60.3 | 14.0 | 13.9 | 13.5 |
| M400 | 350 mA (1×) | 4 | 1/4 | 0 | 11.0 | 2.0 | 12.0 | – |
| M400 | 280 mA (0.8×) | 4 | 0/4 | 0 | 11.9 | 2.0 | 11.6 | 1.2 |
| M400 | 245 mA (0.7×) | 1 | 0/1 | 0 | 16.3 | 3.0 | 11.0 | 2.7 |
| M400 | 210 mA (0.6×) | 5 | 0/5 | 0 | 11.9 | 2.0 | 10.9 | 1.9 |

| Policy | Current limit | index MCP at ≥ 90% of limit (% of steps) | index PIP | thumb axial | finger-joint speed p95 (rad/s) | max joint speed (rad/s) |
|---|---|---|---|---|---|---|
| C5s3 | 350 mA | 0 | 0 | 0 | 0.96 | 1.9 |
| C5s3 | 280 mA | 7 | 0 | 2 | 0.98 | 2.1 |
| C5s3 | 245 mA | 2 | 0 | 1 | 0.98 | 2.0 |
| C5s3 | 210 mA | 4 | 0 | 8 | 0.98 | 1.8 |
| C5s3F | 280 mA | 0 | 0 | 0 | 0.98 | 1.7 |
| C5s3F | 210 mA | 0 | 0 | 2 | 0.98 | 1.7 |
| M400 | 350 mA | 0 | 0 | 0 | 0.94 | 1.6 |
| M400 | 280 mA | 0 | 0 | 0 | 0.94 | 2.0 |
| M400 | 245 mA | 0 | 0 | 0 | 0.95 | 1.8 |
| M400 | 210 mA | 0 | 0 | 0 | 0.94 | 1.7 |

First 20 s of each run (medians per group):

| Policy | Current limit | any motor at ≥ 90% of limit (% of steps) | highest motor current p95 (mA) | total current, mean (mA) | estimated fingertip force p95 (N) |
|---|---|---|---|---|---|
| C5s3 | 350 mA | 4.7 | 309 | 725 | 1.99 |
| C5s3 | 280 mA | 24.2 | 282 | 805 | 2.34 |
| C5s3 | 245 mA | 33.0 | 246 | 833 | 2.15 |
| C5s3 | 210 mA | 38.8 | 211 | 760 | 2.26 |
| C5s3F | 280 mA | 7.5 | 278 | 682 | 2.00 |
| C5s3F | 210 mA | 16.8 | 210 | 703 | 2.07 |
| M400 | 350 mA | 0.0 | 187 | 557 | 1.75 |
| M400 | 280 mA | 5.3 | 253 | 620 | 1.94 |
| M400 | 245 mA | 4.9 | 218 | 618 | 1.85 |
| M400 | 210 mA | 13.7 | 210 | 607 | 1.92 |

Exact two-sided Fisher tests on 60-s completion (descriptive; small n):

- C5s3F@210 vs C5s3@210: 4/5 vs 0/5, p = 0.0476
- C5s3F@210 vs M400@210: 4/5 vs 0/5, p = 0.0476
- C5s3F@280 vs C5s3@280: 2/5 vs 0/4, p = 0.4444
- C5s3F@210 vs C5s3@350: 4/5 vs 5/18, p = 0.0562
- C5s3@210 vs C5s3@350: 0/5 vs 5/18, p = 0.5453
- C5s3F@210 vs C5s3F@280: 4/5 vs 2/5, p = 0.5238

Run logs without an operator row (not counted): physical_20261130_172203.npz
