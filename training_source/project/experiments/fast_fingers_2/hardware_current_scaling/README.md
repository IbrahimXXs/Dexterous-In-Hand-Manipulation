# Real hand, 30 Nov 2026: lowering the motor current limit (EXPLORATORY)

**Result in one line:** with the motor current limit lowered from 350 mA to **210 mA (0.6×)**, **C5s3-F held the cube for the full 60 s in 4 of 5 attempts** (median 14 quarter turns by the operator, 13.5 by the camera). C5s3 and M400 held 0 of 5 each at the same limit (exact test, p = 0.048 for each comparison). Lowering the limit did **not** help C5s3 or M400.

This was an exploratory, operator-driven test, not the pre-registered protocol. Read the limitations before quoting any number.

![C5s3-F at 210 mA, frames from the camera dashboard video at 5, 30 and 55 s after the policy started](figures/c5s3f_210mA_frames.jpg)

*C5s3-F at 210 mA (`physical_20261130_170525.npz`): 1.8, 5.7 and 12.6 quarter turns at 5, 30 and 55 s; the cube is measured by the camera (green) throughout.*

## What was done
- **Hand:** the original LEAP hand (FTDI FTBIHRNS), the same one as 17–27 Nov.
- **Camera:** RealSense D435i, recording every attempt.
- **Placement:** by eye during the 5-s countdown, cube held until the fingers had closed; no GO gate.
- **Policies:**
  - **C5s3:** C5 recipe, seed 3; `c221af89…`.
  - **C5s3-F:** C5s3 fine-tuned with a motor model fitted to this hand's finger speed (`../README.md`, Step 3); `450d7cbf…`.
  - **M400:** the course's reference `model_400`; `2f39f1c6…`.
- **Change:** only the motor **current limit**, passed to each run on the command line: `./leap.sh trial <policy> -- --current-limit-ma <value>`.
  - Values: 280 mA (0.8 × 350), 245 mA (0.7×) and 210 mA (0.6×).
  - The motors run in current-based position mode, so this limit caps each finger's torque.
  - `configs/hand.env`, the policies and every abort guard are unchanged: 450 mA current abort, 60 °C, tracking error 0.65 rad, command step 0.05 rad.
  - Each run log records the limit it used (`run_meta_json.current_limit_ma`). **Every run is classified by that value, not by the name of the trial file.** The 210 mA runs were recorded in a file named `..._current245.csv`, and two 245 mA runs at the end of the 280 mA file.
- **Order:** within each limit, plan `ff3`, blocks of 3 that each contain all three policies (`kit/trials.py`).
- **Baseline at 350 mA:** the same hand's earlier sessions, under the same kit and code: C5s3 on 24/25 Nov (18 attempts) and M400 on 20 Nov (4). **No 350 mA C5s3-F attempt is retained.**

## Results (`results/summary.md`, `results/per_run.csv`; `scripts/analyse.py`)

| Policy | Current limit | n | Full 60 s | Safety stops | Run / hold time, median (s) | Operator quarter turns, median | Camera quarter turns, median |
|---|---|---|---|---|---|---|---|
| C5s3 | 350 mA (earlier sessions) | 18 | 5/18 | 0 | 7.2 | 2.5 | – |
| C5s3 | 280 mA | 4 | 0/4 | 1 | 16.9 | 5.0 | 2.7 |
| C5s3 | 245 mA | 1 | 0/1 | 0 | 27.1 | 9.0 | 6.0 |
| C5s3 | 210 mA | 5 | 0/5 | 1 | 11.6 | 2.5 | 0.8 |
| C5s3-F | 280 mA | 5 | 2/5 | 0 | 16.3 | 4.0 | 2.9 |
| **C5s3-F** | **210 mA** | **5** | **4/5** | **0** | **60.3** | **14.0** | **13.5** |
| M400 | 350 mA (earlier sessions) | 4 | 1/4 | 0 | 11.0 | 2.0 | – |
| M400 | 280 mA | 4 | 0/4 | 0 | 11.9 | 2.0 | 1.2 |
| M400 | 245 mA | 1 | 0/1 | 0 | 16.3 | 3.0 | 2.7 |
| M400 | 210 mA | 5 | 0/5 | 0 | 11.9 | 2.0 | 1.9 |

![Hold time and rotation by current limit](figures/current_scaling.png)

**Notes on the table:**
- The C5s3-F attempt at 210 mA that did not complete ran 56.9 s with the cube held but hardly turning ("HOLDING NO ROTATION", 2 quarter turns).
- The two safety stops:
  - C5s3 at 280 mA: tracking-error guard, 6 s.
  - C5s3 at 210 mA: current guard, 0.65 s, a 955 mA transient, above the 450 mA abort.

**Exact two-sided Fisher tests on full 60-s holds** (descriptive; very small n):

| Comparison | Full 60 s | p |
|---|---|---|
| C5s3-F vs C5s3, both at 210 mA | 4/5 vs 0/5 | 0.048 |
| C5s3-F vs M400, both at 210 mA | 4/5 vs 0/5 | 0.048 |
| C5s3-F at 210 vs 280 mA | 4/5 vs 2/5 | 0.52 |
| C5s3-F at 210 mA vs C5s3 at 350 mA (earlier) | 4/5 vs 5/18 | 0.056 |
| C5s3 at 210 vs 350 mA | 0/5 vs 5/18 | 0.55 |

**Camera** (`data/camera_index.csv`, `data/camera/`):
- All 30 counted attempts have a raw recording and a rendered dashboard video, at a median of 20 fps (17–25).
- The cube's pose was measured directly in a median of 79% of the policy time; the rest is gap-filled (`real_world/cube_vision/fill.py`).
- **The camera agrees with the operator.** In the six full 60-s C5s3-F runs: camera 11.4–17.1 quarter turns vs operator 13–18 (`logs/trials_20261130_TEST_current*_vision.csv`).
- The camera's rotation sign is set by the first attempt of each file.

## Why it worked: what the logs show, and what they do not

**Shown by the motor logs** (`results/summary.md`, first 20 s of each run):

| Policy | Current limit | Any motor at ≥ 90% of the limit (% of steps) | Total current, mean (mA) |
|---|---|---|---|
| C5s3 | 350 mA | 4.7 | 725 |
| C5s3 | 210 mA | **38.8** | 760 |
| C5s3-F | 280 mA | 7.5 | 682 |
| **C5s3-F** | **210 mA** | **16.8** | **703** |
| M400 | 350 mA | 0.0 | 557 |
| M400 | 210 mA | 13.7 | 607 |

1. **C5s3-F's gait needs less torque than C5s3's.** At 210 mA, C5s3's motors are pinned at the limit 39% of the time (5% at 350 mA), so it cannot make its gait and gets no better (0/5). C5s3-F is at the limit only 17% of the time, so the cap trims its peaks without stopping the gait.
2. **C5s3-F is the policy built for this hand's real finger dynamics.**
   - It was fine-tuned with a motor model fitted to the hand's measured finger lag (82 ms, against 380 ms in the original simulator; `../README.md`).
   - In that fast simulator it held the cube for 60 s in 0.947 of rollouts, against 0.795 for C5s3.
   - The hand result is the same way round: C5s3-F completes, C5s3 does not.
3. **M400 does not use much torque at all** (0% at the limit at 350 mA). Lowering the limit changes little, and it fails for other reasons: 1 of 4 at 350 mA in earlier sessions.

**A plausible mechanism, not shown by these logs:**
- The fast-fingers study found that, once the simulated fingers move as fast as the real ones, many drops (26–50% depending on the policy) are pushes: a fingertip moving fast on the cube just before it falls.
- A lower torque cap should make such pushes weaker.
- But the estimated fingertip force (p95 2.07 N at 210 mA vs 2.00 N at 280 mA) and the joint speed (p95 0.98 rad/s at both) did not measurably change. So these logs do not confirm a push reduction.

**Not established:**
- **Whether the lower limit itself made C5s3-F better.** There is no retained 350 mA C5s3-F run, and 210 vs 280 mA is 4/5 vs 2/5 (p = 0.52).
- **The safe statement:** at 0.6× current on this hand, C5s3-F held the cube for 60 s far more often than C5s3 or M400 under identical conditions in the same session.

## Limitations
- **Exploratory and unplanned.** The current values were chosen during the session, by the operator, after seeing earlier runs. Nothing here was pre-registered, and the scores in `../predictions.md` are not computed from it.
- **Very few attempts:** 5 per policy at 210 mA, 4–5 at 280 mA, only 1–2 at 245 mA. One drop more or less changes the picture.
- **Outside the reported approval.** Changing a limit is outside the supervisor approval reported for the fast-fingers session ("no guard or limit change"). The supervisor should review this before it is repeated or reported as more than exploratory.
- **Baselines from other days.** The 350 mA numbers come from 20–25 Nov sessions: other days, and a different operator state.
- **Not counted:**
  - one C5s3 run at 210 mA, `physical_20261130_172203.npz`, which has no operator row;
  - for runs that ended early without a drop time, the run time stands in for the hold time.
- **Operator judgement.** Quarter turns are counted by eye, and placement is by eye.

## Files
- **Run logs and trial files:**
  - `LEAP_Hand_RL_Deploy_Kit/logs/physical_20261130_*.npz` (31 runs);
  - `trials_20261130_TEST_current280.csv` and `trials_20261130_TEST_current245.csv`, plus their `_vision` files. The trial CSVs are unedited.
- **This folder:**
  - `scripts/analyse.py`;
  - `results/` (`per_run.csv`, `summary.md`, `summary.json`);
  - `figures/`;
  - `data/` (camera index and per-run camera summaries).
- **Videos:** every attempt's dashboard video and raw camera recording, compressed (62 files, 164 MB), are on the GitHub Release [real-hand-2026-11-30](https://github.com/IbrahimXXs/Dexterous-In-Hand-Manipulation/releases/tag/real-hand-2026-11-30). **[VIDEOS.md](VIDEOS.md)** lists each attempt with its result and direct links. The originals, with depth frames, are in `outputs/cube_vision/trial_20261130_*` on the session PC (not in git).

## Running it again (for a demonstration)
`LEAP_Hand_RL_Deploy_Kit/demo_current06.sh` runs C5s3, C5s3-F and M400 at 210 mA, with the camera on and the GO check optional:

```bash
cd ~/Documents/AnyDesk/Dexterous-In-Hand-Manipulation/LEAP_Hand_RL_Deploy_Kit
sudo chmod 666 /dev/ttyUSB0
echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB0/latency_timer
./demo_current06.sh plan          # the 15-attempt order, 5 per policy
./demo_current06.sh next          # next attempt (or name one: C5s3, C5s3F, M400)
./demo_current06.sh --go next     # same, with the camera GO placement check before YES
```

- The script passes `-- --current-limit-ma 210` to that run only. It changes no file, and the guards stay as above.
- Each policy needs a passed torque-off shadow run on the hand in use: `./leap.sh shadow $PWD/policies/<name>`.
- **The GO check is an advisory aid and is not validated.** Its 27 Nov validation passed 4 of 8 checks (`docs/placement_check.md`). Without `--go`, place by eye and hold the cube until the fingers close; that is how the results above were collected.
- Tests: `tests/test_demo_current06.py` checks, with the hand software stubbed out (no hardware), that the bridge gets 210 mA as the last value, that the guards are unchanged, and that `--go` adds the placement check.
