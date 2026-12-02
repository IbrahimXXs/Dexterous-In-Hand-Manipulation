# asMagic pipeline: record every LEAP Hand run with an iPhone

This folder is the iPhone side of the real-hand experiments. The iPhone runs **asMagic** in Stream mode, and the PC tool **`asrec`** does four things:

- **Records each run automatically.** Recording starts and stops with each run of the deploy kit, and each recording is named after the run's log.
- **Saves two videos.** A plain video and a video with the analysis overlaid, both with real timestamps.
- **Tracks the cube live.** Its spin direction, speed, turns and retention, measured against gravity from ARKit.
- **Checks the start position (GO).** Before a run it checks that the cube sits where it should, using the backplate tag and the phone's LiDAR depth.

`asrec` never talks to the hand or the kit. It only reads the process list to see when a run starts and ends.

## Contents

| Path | What it is |
|---|---|
| `src/asrec/record.py` | Receive loop (asMagic SDK, ZeroMQ port 8000), video writers, follow mode |
| `src/asrec/watch.py` | Finds the kit's runs (`deploy_direct.py` processes in `/proc`) |
| `src/asrec/cube.py` | Live cube tracker (ArUco, 6 faces) and spin counter about the vertical |
| `src/asrec/placement.py` | Placement check (GO / NOT YET), LiDAR depth fusion, teaching a target |
| `src/asrec/ui.py` | 1280×720 window, also written to `video_ui.mp4` |
| `src/asrec/fake_phone.py` | Synthetic phone stream, for testing without an iPhone |
| `src/asrec/cli.py` | The `asrec` command |
| `src/asrec/targets/` | Placement target taught on 27 Nov (copied from `training_source/project/real_world/placement/`) |
| `scripts/test_placement.sh` | Placement-check test: record from start to `q`, then print a summary |

## Requirements

- An iPhone with asMagic, used in **Stream** mode with **Camera + AR**. The placement check uses depth, so a Pro model with LiDAR is best; without LiDAR it falls back to PnP.
- A Linux PC with [uv](https://docs.astral.sh/uv/).
- The deploy kit runs on the same PC, so `asrec` can see its runs.

```bash
cd asMagic_pipeline
uv sync                 # own .venv, independent of the main project environment
```

## 1. Connect the phone

Find the phone's IP in asMagic under **Stream > Send settings**, then check the stream:

```bash
uv run asrec check --ip <phone IP>        # 10 s; reports fps, lost frames and stalls
```

- **USB cable (recommended).** Turn on Personal Hotspot on the iPhone and plug it into the PC. The PC gets a USB network, and the phone is `172.20.10.1`.
  - Stop this connection from becoming the default route, so that no mobile data is used:

    ```bash
    nmcli connection modify "<USB connection>" ipv4.never-default yes ipv6.never-default yes
    ```

- **Wi‑Fi.** Put the phone and the PC on the same network.

A stable stream looks like `✓ stable: 19.4 fps, lost 0, stalls 0`.

## 2. Record the experiment (follow mode)

Open this once before the session, in its own terminal:

```bash
uv run asrec watch --ip <phone IP> --placement
```

Then run the kit as usual in another terminal (`./leap.sh run …`, `./leap.sh trial …`, `./quick_test.sh …`, `./demo_current06.sh next`).

- **What gets recorded.** Each powered run (`deploy_direct.py --no-shadow`) is recorded from its start until 2 s after it ends (`--post-roll`). Shadow and simulated runs are skipped unless you add `--include-shadow` or `--include-sim`.
- **Where.** `data/<run-log time>_<policy>/`, for example `data/20261202_100525_C5s3F/`, which matches the kit's `logs/physical_20261202_100525.npz`.
- **Clock.** `frames.csv` uses the PC clock, the same clock as the kit's run logs.
- **Keys.** `SPACE` records or stops by hand, `R` resets the spin counter, `P` turns the placement check on or off, and `Q` quits.

To record by hand without the kit, use `uv run asrec record --ip <phone IP> [--name NAME] [--start-now]`.

### What is saved

| File | Content |
|---|---|
| `video.mp4` | Plain camera video. H.264, turned upright by gravity, each frame at its real receive time |
| `video_ui.mp4` | The window as shown: cube overlay, spin numbers, charts and placement status. Frame by frame with `video.mp4` |
| `frames.csv` | For every frame: PC receive time, phone time, camera time and frame id |
| `cube.csv` | For every frame: tracking state, visible faces, cumulative yaw, RPM, quarter turns, direction and top face |
| `placement.csv` | Placement check for every frame (only with `--placement-always`) |
| `meta.json` | Connection, stream statistics, the kit run (`kit_run`: log file, policy, command line), the spin summary (`cube`) and the placement just before the start (`placement_at_start`) |

## 3. Cube spin analysis

Each frame goes through three steps:

1. The six face markers (ArUco DICT_4X4_50, ids 0–5) are detected. The cube layout is the measured one from `training_source/project/assets/mbzuai_cube/measured/`.
2. The cube pose is solved from all visible faces. A single face is disambiguated with the previous frame.
3. The frame-to-frame rotation is projected on the **vertical from ARKit**, so **+ means counter-clockwise seen from above**, whatever the phone's orientation or motion.

Short occlusions of up to 0.6 s are bridged. The window shows:

- yaw since the run start, quarter and full turns;
- yaw rate (0.5 s average) and RPM;
- tilt and top face;
- retention;
- two time charts, shaded by run phase;
- a yaw dial.

## 4. Placement check (GO)

This is the repository's placement check (`training_source/project/real_world/cube_vision/placement.py`, [docs/placement_check.md](../docs/placement_check.md)) moved to the iPhone.

- **Reference.** The AprilTag 36h11 id 20 (50 mm) on the hand's backplate.
- **Target.** The cube's pose in the tag frame. It is drawn as a dashed cube, which turns green at GO.
- **Measurement.** Both the tag and the cube are measured by PnP, with the range fused with the **LiDAR depth**:
  - ARKit scene depth is 256×192, with the same field of view as the 640×480 colour image;
  - only medium- and high-confidence pixels are used;
  - each marker is checked against its PnP plane (MAD ≤ 4 mm; range within max(10 mm, 3 %)).
- **GO.** All of the following, held for 0.5 s, on the median of the last 0.4 s:
  - M face up;
  - in-plane error ≤ 4 mm;
  - |yaw| ≤ 10° (modulo 90°);
  - |dz| ≤ 5 mm;
  - tilt ≤ 10°.
- **On screen.** The panel shows ✓ / ✗ and the error for each criterion, and which way to turn the cube. A red arrow shows which way to move it.
- **Advisory only.** It never blocks the kit. In follow mode the check is shown between runs, and the status just before each run is saved in `meta.json`.

**Teaching the target with the phone (recommended).**

1. Place the cube by eye as in [docs/figures/cube_placement.png](../docs/figures/cube_placement.png), with the hand unpowered.
2. Keep the cube and the phone still.
3. Run:

   ```bash
   uv run asrec placement-teach --ip <phone IP>
   ```

The tool averages 60 frames with the tag and at least two cube faces measured with fused depth. It writes `placement/placement_target.json`, which is then used by default; an older target is moved to `placement/superseded/`. If the cube moved while teaching (position SD > 1.5 mm, or more than 3° off), it saves nothing. Without a taught target, the copy of the 27 Nov target in `src/asrec/targets/` is used. Use `--placement-target FILE` for any other file.

**Testing the check.** Start this, move and turn the cube, then press `q`:

```bash
scripts/test_placement.sh <phone IP>
```

The recording (`video_ui.mp4` and `placement.csv`) is saved in `data/tests/placement_test_<time>/`. The script then prints:

- the share of GO / NOT YET frames;
- the time of the first GO;
- the median errors;
- how often the status switched between GO and not GO.

## Without a phone

```bash
uv run asrec fake-phone --spin-rpm 10            # terminal 1: synthetic cube, reference tag and depth on 127.0.0.1
uv run asrec record --ip 127.0.0.1 --placement   # terminal 2
```
