# asMagic: iPhone videos of the real-hand sessions (17–25 Nov 2026)

The real-hand trials were filmed with an **iPhone 17 Pro**, and the videos were processed in **asMagic**, the professor's app. From the video feed, asMagic:
- tracks the cube's markers in every frame and estimates its pose;
- reports the cube's rotation about the palm normal, quarter and full turns, rotation speed (RPM), the face on top, and how long the cube stayed in the hand ("CUBE LOST" when it leaves);
- labels each clip with the policy announced on the audio track.

Every video here is asMagic's annotated output, compressed for GitHub (H.264, 1280 px wide; 59 videos, about 210 MB). The full-resolution originals are kept on the session PC.

![asMagic tracking C5 seed 1 on the real hand, 20 Nov, 60-s trial at 6x speed](../docs/figures/readme/asmagic_c5_seed1_20nov.gif)

*C5 seed 1 on 20 Nov (IMG_5624), tracked by asMagic: the full 60-s trial at 6× speed. 17 quarter turns by the operator's count.*

## Folders

`<session>/<policy>/IMG_<number>__<policy>__<result>.mp4`
- **Session** names are those of the course worksheets: Experience 17 Nov, System 18 Nov, Grounding 20 Nov, Learning 24 Nov, Decision 25 Nov.
- **Result** comes from that run's trial row:
  - `held60s`: the full 60 s;
  - `endedNNs`: the run ended at NN s;
  - `safetystop`: a kit guard stopped the run;
  - `warmup-NNs`: a run before the counted trials.

## How the labels were checked

Each video's asMagic panel shows the iPhone recording time. That time was matched to the start time of the hand's run log (`LEAP_Hand_RL_Deploy_Kit/logs/physical_*.npz`): every readable video of a run matched a run log starting within 13 s of it. The hand-test clip IMG_5571 has no run. The policy and result were then taken from the run log and the trial file. Corrected labels:

- **IMG_5702** (Decision-25-Nov): was labelled C5-seed5 (panel: "seed 5?"); the run is C5s3, trial 1.
- **IMG_5704** (Decision-25-Nov): was unlabelled; C5s3, trial 3.
- **IMG_5572** (Experience-17-Nov): was labelled none-hand-test; the 6-s model_400 check run started at 10:04:10 (17 Nov report).
- **IMG_5573** (Experience-17-Nov): was unlabelled; A_seed2 per the 17 Nov report.
- **IMG_5574** (Experience-17-Nov): was unlabelled; A_seed2 per the 17 Nov report.
- **IMG_5620** (Grounding-20-Nov): was unlabelled; warm-up run before the counted trials.
- **IMG_5623** (Grounding-20-Nov): was unlabelled; warm-up run before the counted trials.
- **IMG_5645** (Grounding-20-Nov): was labelled C5-seed1; the run starting 10:32:23 is R1 (trial 19).
- **IMG_5676** (Learning-24-Nov): was unlabelled; same attempt as IMG_5677 (trial 9).
- **IMG_5590** (System-18-Nov): was unlabelled; policy from the run log.
- **IMG_5591** (System-18-Nov): was unlabelled; policy from the run log.
- **IMG_5592** (System-18-Nov): was unlabelled; policy from the run log.
- **IMG_5593** (System-18-Nov): was unlabelled; policy from the run log.

**Known limitation of the video tracking.** In IMG_5671 (24 Nov, C5 seed 3), asMagic locked onto another object at the image edge and reports a drop at 1.2 s. The run log and the operator recorded a full 60-s hold with 20 quarter turns. Read asMagic's turn counts and drop times together with the trial files.

**Damaged source files.** Seven 20 Nov videos (IMG_5631, 5634, 5636, 5638, 5641, 5643, 5644) were damaged in the source files: their video data is corrupt. Only their decodable frames are kept (18–24 s each, `__PARTIAL-damaged-source`). Their runs are matched by their place in the sequence.

## All videos

| Session | Video | Policy | Run (trial) | Result | Operator quarter turns | Note |
|---|---|---|---|---|---|---|
| Experience-17-Nov | [IMG_5571](Experience-17-Nov/hand-test/IMG_5571__hand-test__function-test.mp4) | hand-test | `–` (–) | function-test | – | after the function test (09:48:55), before the first shadow pass |
| Experience-17-Nov | [IMG_5572](Experience-17-Nov/M400/IMG_5572__M400__warmup-16s.mp4) | M400 | `physical_20261117_100410.npz` (not a counted trial) | warmup-16s | – | was labelled none-hand-test; the 6-s model_400 check run started at 10:04:10 (17 Nov report) |
| Experience-17-Nov | [IMG_5573](Experience-17-Nov/A-seed2/IMG_5573__A-seed2__warmup-16s.mp4) | A-seed2 | `physical_20261117_100529.npz` (not a counted trial) | warmup-16s | – | was unlabelled; A_seed2 per the 17 Nov report |
| Experience-17-Nov | [IMG_5574](Experience-17-Nov/A-seed2/IMG_5574__A-seed2__warmup-40s.mp4) | A-seed2 | `physical_20261117_100557.npz` (not a counted trial) | warmup-40s | – | was unlabelled; A_seed2 per the 17 Nov report |
| System-18-Nov | [IMG_5590](System-18-Nov/HwLim-C-seed1/IMG_5590__HwLim-C-seed1__warmup-34s.mp4) | HwLim-C-seed1 | `physical_20261118_110745.npz` (not a counted trial) | warmup-34s | – | was unlabelled; policy from the run log |
| System-18-Nov | [IMG_5591](System-18-Nov/HwLim-C-seed1/IMG_5591__HwLim-C-seed1__warmup-41s.mp4) | HwLim-C-seed1 | `physical_20261118_111019.npz` (not a counted trial) | warmup-41s | – | was unlabelled; policy from the run log |
| System-18-Nov | [IMG_5592](System-18-Nov/HwLim-A-seed1/IMG_5592__HwLim-A-seed1__warmup-42s.mp4) | HwLim-A-seed1 | `physical_20261118_111155.npz` (not a counted trial) | warmup-42s | – | was unlabelled; policy from the run log |
| System-18-Nov | [IMG_5593](System-18-Nov/HwLim-A-seed1/IMG_5593__HwLim-A-seed1__warmup-41s.mp4) | HwLim-A-seed1 | `physical_20261118_111713.npz` (not a counted trial) | warmup-41s | – | was unlabelled; policy from the run log |
| Grounding-20-Nov | [IMG_5620](Grounding-20-Nov/A3/IMG_5620__A3__warmup-33s.mp4) | A3 | `physical_20261120_093608.npz` (not a counted trial) | warmup-33s | – | was unlabelled; warm-up run before the counted trials |
| Grounding-20-Nov | [IMG_5622](Grounding-20-Nov/A3/IMG_5622__A3__held60s.mp4) | A3 | `physical_20261120_093919.npz` (trials.csv trial 1) | held60s | – |  |
| Grounding-20-Nov | [IMG_5623](Grounding-20-Nov/C5-seed1/IMG_5623__C5-seed1__warmup-15s.mp4) | C5-seed1 | `physical_20261120_094641.npz` (not a counted trial) | warmup-15s | – | was unlabelled; warm-up run before the counted trials |
| Grounding-20-Nov | [IMG_5624](Grounding-20-Nov/C5-seed1/IMG_5624__C5-seed1__held60s.mp4) | C5-seed1 | `physical_20261120_095049.npz` (trials.csv trial 2) | held60s | 17.0 |  |
| Grounding-20-Nov | [IMG_5625](Grounding-20-Nov/R1/IMG_5625__R1__held60s.mp4) | R1 | `physical_20261120_095404.npz` (trials.csv trial 3) | held60s | 2.0 |  |
| Grounding-20-Nov | [IMG_5626](Grounding-20-Nov/P0/IMG_5626__P0__warmup-28s.mp4) | P0 | `physical_20261120_095602.npz` (not a counted trial) | warmup-28s | – |  |
| Grounding-20-Nov | [IMG_5627](Grounding-20-Nov/P0/IMG_5627__P0__warmup-15s.mp4) | P0 | `physical_20261120_095659.npz` (not a counted trial) | warmup-15s | – |  |
| Grounding-20-Nov | [IMG_5628](Grounding-20-Nov/P0/IMG_5628__P0__safetystop.mp4) | P0 | `physical_20261120_095740.npz` (trials.csv trial 4) | safetystop | 0.0 |  |
| Grounding-20-Nov | [IMG_5629](Grounding-20-Nov/C5-seed1/IMG_5629__C5-seed1__warmup-17s.mp4) | C5-seed1 | `physical_20261120_095913.npz` (not a counted trial) | warmup-17s | – |  |
| Grounding-20-Nov | [IMG_5630](Grounding-20-Nov/C5-seed1/IMG_5630__C5-seed1__warmup-26s.mp4) | C5-seed1 | `physical_20261120_100007.npz` (not a counted trial) | warmup-26s | – |  |
| Grounding-20-Nov | [IMG_5631](Grounding-20-Nov/C5-seed1/IMG_5631__C5-seed1__held60s__PARTIAL-damaged-source.mp4) | C5-seed1 | `physical_20261120_100206.npz` (trials.csv trial 5) | held60s (partial: damaged source) | 13.0 | source file damaged; run matched by its place in the sequence |
| Grounding-20-Nov | [IMG_5632](Grounding-20-Nov/P0/IMG_5632__P0__warmup-13s.mp4) | P0 | `physical_20261120_100412.npz` (not a counted trial) | warmup-13s | – |  |
| Grounding-20-Nov | [IMG_5633](Grounding-20-Nov/P0/IMG_5633__P0__held60s.mp4) | P0 | `physical_20261120_100449.npz` (trials.csv trial 6) | held60s | 0.0 |  |
| Grounding-20-Nov | [IMG_5634](Grounding-20-Nov/R1/IMG_5634__R1__held60s__PARTIAL-damaged-source.mp4) | R1 | `physical_20261120_101318.npz` (trials.csv trial 8) | held60s (partial: damaged source) | 2.0 | source file damaged; run matched by its place in the sequence and the label |
| Grounding-20-Nov | [IMG_5635](Grounding-20-Nov/R1/IMG_5635__R1__held60s.mp4) | R1 | `physical_20261120_101457.npz` (trials.csv trial 9) | held60s | 2.0 |  |
| Grounding-20-Nov | [IMG_5636](Grounding-20-Nov/A3/IMG_5636__A3__held60s__PARTIAL-damaged-source.mp4) | A3 | `physical_20261120_101635.npz` (trials.csv trial 10) | held60s (partial: damaged source) | 0.0 | source file damaged; run matched by its place in the sequence |
| Grounding-20-Nov | [IMG_5637](Grounding-20-Nov/P0/IMG_5637__P0__safetystop.mp4) | P0 | `physical_20261120_101853.npz` (trials.csv trial 11) | safetystop | 0.0 |  |
| Grounding-20-Nov | [IMG_5638](Grounding-20-Nov/C5-seed1/IMG_5638__C5-seed1__held60s__PARTIAL-damaged-source.mp4) | C5-seed1 | `physical_20261120_102036.npz` (trials.csv trial 12) | held60s (partial: damaged source) | 11.0 | source file damaged; run matched by its place in the sequence |
| Grounding-20-Nov | [IMG_5639](Grounding-20-Nov/P0/IMG_5639__P0__ended15s.mp4) | P0 | `physical_20261120_102243.npz` (trials.csv trial 13) | ended15s | 0.0 |  |
| Grounding-20-Nov | [IMG_5640](Grounding-20-Nov/R1/IMG_5640__R1__ended22s.mp4) | R1 | `physical_20261120_102333.npz` (trials.csv trial 14) | ended22s | 2.0 |  |
| Grounding-20-Nov | [IMG_5641](Grounding-20-Nov/C5-seed1/IMG_5641__C5-seed1__held60s__PARTIAL-damaged-source.mp4) | C5-seed1 | `physical_20261120_102556.npz` (trials.csv trial 15) | held60s (partial: damaged source) | 13.5 | source file damaged; run matched by its place in the sequence |
| Grounding-20-Nov | [IMG_5642](Grounding-20-Nov/A3/IMG_5642__A3__ended14s.mp4) | A3 | `physical_20261120_102727.npz` (trials.csv trial 16) | ended14s | 3.0 |  |
| Grounding-20-Nov | [IMG_5643](Grounding-20-Nov/A3/IMG_5643__A3__held60s__PARTIAL-damaged-source.mp4) | A3 | `physical_20261120_102858.npz` (trials.csv trial 17) | held60s (partial: damaged source) | 3.0 | source file damaged; run matched by its place in the sequence |
| Grounding-20-Nov | [IMG_5644](Grounding-20-Nov/C5-seed1/IMG_5644__C5-seed1__held60s__PARTIAL-damaged-source.mp4) | C5-seed1 | `physical_20261120_103039.npz` (trials.csv trial 18) | held60s (partial: damaged source) | 15.0 | source file damaged; run matched by its place in the sequence |
| Grounding-20-Nov | [IMG_5645](Grounding-20-Nov/R1/IMG_5645__R1__ended32s.mp4) | R1 | `physical_20261120_103223.npz` (trials.csv trial 19) | ended32s | 5.0 | was labelled C5-seed1; the run starting 10:32:23 is R1 (trial 19) |
| Grounding-20-Nov | [IMG_5646](Grounding-20-Nov/P0/IMG_5646__P0__warmup-11s.mp4) | P0 | `physical_20261120_103327.npz` (not a counted trial) | warmup-11s | – |  |
| Grounding-20-Nov | [IMG_5647](Grounding-20-Nov/M400/IMG_5647__M400__ended25s.mp4) | M400 | `physical_20261120_104001.npz` (trials.csv trial 21) | ended25s | 3.0 |  |
| Grounding-20-Nov | [IMG_5648](Grounding-20-Nov/M400/IMG_5648__M400__ended12s.mp4) | M400 | `physical_20261120_104058.npz` (trials.csv trial 22) | ended12s | 1.0 |  |
| Grounding-20-Nov | [IMG_5649](Grounding-20-Nov/M400/IMG_5649__M400__held60s.mp4) | M400 | `physical_20261120_104138.npz` (trials.csv trial 23) | held60s | 2.0 |  |
| Learning-24-Nov | [IMG_5668](Learning-24-Nov/C5-seed3/IMG_5668__C5-seed3__held60s.mp4) | C5-seed3 | `physical_20261124_092848.npz` (trials_20261124.csv trial 1) | held60s | 4.0 |  |
| Learning-24-Nov | [IMG_5669](Learning-24-Nov/C5-seed1/IMG_5669__C5-seed1__safetystop.mp4) | C5-seed1 | `physical_20261124_093057.npz` (trials_20261124.csv trial 2) | safetystop | 1.0 |  |
| Learning-24-Nov | [IMG_5670](Learning-24-Nov/C5-seed1/IMG_5670__C5-seed1__safetystop.mp4) | C5-seed1 | `physical_20261124_093217.npz` (trials_20261124.csv trial 3) | safetystop | 1.0 |  |
| Learning-24-Nov | [IMG_5671](Learning-24-Nov/C5-seed3/IMG_5671__C5-seed3__held60s.mp4) | C5-seed3 | `physical_20261124_094010.npz` (trials_20261124.csv trial 4) | held60s | 20.0 | asMagic tracked another object at the image edge and reports a drop at 1.2 s; run log + operator: held 60 s, 20 quarter turns |
| Learning-24-Nov | [IMG_5672](Learning-24-Nov/C5-seed3/IMG_5672__C5-seed3__ended10s.mp4) | C5-seed3 | `physical_20261124_094216.npz` (trials_20261124.csv trial 5) | ended10s | 2.0 |  |
| Learning-24-Nov | [IMG_5673](Learning-24-Nov/C5-seed1/IMG_5673__C5-seed1__safetystop.mp4) | C5-seed1 | `physical_20261124_094305.npz` (trials_20261124.csv trial 6) | safetystop | – |  |
| Learning-24-Nov | [IMG_5674](Learning-24-Nov/C5-seed1/IMG_5674__C5-seed1__ended34s.mp4) | C5-seed1 | `physical_20261124_094421.npz` (trials_20261124.csv trial 7) | ended34s | 7.0 |  |
| Learning-24-Nov | [IMG_5675](Learning-24-Nov/C5-seed3/IMG_5675__C5-seed3__ended7s.mp4) | C5-seed3 | `physical_20261124_094657.npz` (trials_20261124.csv trial 8) | ended7s | 1.0 |  |
| Learning-24-Nov | [IMG_5676](Learning-24-Nov/C5-seed3/IMG_5676__C5-seed3__ended17s.mp4) | C5-seed3 | `physical_20261124_094751.npz` (trials_20261124.csv trial 9) | ended17s | 2.0 | was unlabelled; same attempt as IMG_5677 (trial 9) |
| Learning-24-Nov | [IMG_5677](Learning-24-Nov/C5-seed3/IMG_5677__C5-seed3__ended17s.mp4) | C5-seed3 | `physical_20261124_094751.npz` (trials_20261124.csv trial 9) | ended17s | 2.0 |  |
| Learning-24-Nov | [IMG_5678](Learning-24-Nov/C5-seed1/IMG_5678__C5-seed1__held60s.mp4) | C5-seed1 | `physical_20261124_094909.npz` (trials_20261124.csv trial 10) | held60s | 12.0 |  |
| Learning-24-Nov | [IMG_5681](Learning-24-Nov/C5-seed3/IMG_5681__C5-seed3__held60s.mp4) | C5-seed3 | `physical_20261124_100017.npz` (trials_20261124.csv trial 11) | held60s | 12.0 |  |
| Learning-24-Nov | [IMG_5682](Learning-24-Nov/C5-seed3/IMG_5682__C5-seed3__ended11s.mp4) | C5-seed3 | `physical_20261124_100200.npz` (trials_20261124.csv trial 12) | ended11s | 3.0 |  |
| Learning-24-Nov | [IMG_5683](Learning-24-Nov/C5-seed3/IMG_5683__C5-seed3__ended21s.mp4) | C5-seed3 | `physical_20261124_100249.npz` (trials_20261124.csv trial 13) | ended21s | 7.0 |  |
| Learning-24-Nov | [IMG_5684](Learning-24-Nov/C5-seed3/IMG_5684__C5-seed3__ended7s.mp4) | C5-seed3 | `physical_20261124_100351.npz` (trials_20261124.csv trial 14) | ended7s | 2.0 |  |
| Learning-24-Nov | [IMG_5685](Learning-24-Nov/C5-seed3/IMG_5685__C5-seed3__held60s.mp4) | C5-seed3 | `physical_20261124_100433.npz` (trials_20261124.csv trial 15) | held60s | 14.0 |  |
| Learning-24-Nov | [IMG_5686](Learning-24-Nov/C5-seed3/IMG_5686__C5-seed3__ended10s.mp4) | C5-seed3 | `physical_20261124_100636.npz` (trials_20261124.csv trial 16) | ended10s | 2.0 |  |
| Learning-24-Nov | [IMG_5687](Learning-24-Nov/C5-seed3/IMG_5687__C5-seed3__ended52s.mp4) | C5-seed3 | `physical_20261124_100812.npz` (trials_20261124.csv trial 17) | ended52s | 12.0 |  |
| Learning-24-Nov | [IMG_5688](Learning-24-Nov/C5-seed3/IMG_5688__C5-seed3__ended8s.mp4) | C5-seed3 | `physical_20261124_100951.npz` (trials_20261124.csv trial 18) | ended8s | 2.0 |  |
| Decision-25-Nov | [IMG_5702](Decision-25-Nov/C5-seed3/IMG_5702__C5-seed3__held60s.mp4) | C5-seed3 | `physical_20261125_111626.npz` (trials_20261125.csv trial 1) | held60s | 16.0 | was labelled C5-seed5 (panel: "seed 5?"); the run is C5s3, trial 1 |
| Decision-25-Nov | [IMG_5703](Decision-25-Nov/C5-seed3/IMG_5703__C5-seed3__ended7s.mp4) | C5-seed3 | `physical_20261125_112502.npz` (trials_20261125.csv trial 2) | ended7s | 2.0 |  |
| Decision-25-Nov | [IMG_5704](Decision-25-Nov/C5-seed3/IMG_5704__C5-seed3__ended14s.mp4) | C5-seed3 | `physical_20261125_112553.npz` (trials_20261125.csv trial 3) | ended14s | 2.0 | was unlabelled; C5s3, trial 3 |

Machine-readable index: [videos_index.csv](videos_index.csv).
