# Run the comparison on the real hand

This is the setup for the demonstration: C5s3, C5s3-F and `model_400`, 5 attempts each in a balanced order, at the 0.6× current limit. The camera records every attempt; the GO placement check is optional.

```bash
cd ~/Documents/AnyDesk/Dexterous-In-Hand-Manipulation/LEAP_Hand_RL_Deploy_Kit
sudo chmod 666 /dev/ttyUSB0                                          # after plugging in the hand
echo 1 | sudo tee /sys/bus/usb-serial/devices/ttyUSB0/latency_timer  # 1 ms USB latency (else the loop jitters)
./leap.sh check                                                      # all 16 motors read, torque off
./leap.sh shadow $PWD/policies/C5s3F                                 # torque-off shadow pass, once per policy and hand
./demo_current06.sh plan                                             # the 15-attempt order and progress
./demo_current06.sh next                                             # the next attempt (repeat 15 times)
./demo_current06.sh compare                                          # compare the policies after the attempts
```

**Each attempt:**
1. Type **YES**.
2. During the 5-s countdown, place the cube by eye as in [the placement figure](figures/cube_placement.png): M on top, centre over the knuckle line, in line with the middle finger.
3. Hold it lightly until the fingers have closed, then let go and keep your hands clear (power cutoff within reach).
4. Answer the questions. Answer **"dropped" = yes whenever the cube left the grasp**, even if you stopped the run yourself: `compare` counts failures from that answer.

**Just testing (no camera, no trial record, nothing kept):** `./quick_test.sh C5s3F` runs one policy for 60 s at 0.6× current. Any folder in `policies/` works, and `--scale 0.8` or `--seconds 30` change the defaults. The run log is deleted afterwards; add `--keep-log` to keep it.

**Options:**
- `./demo_current06.sh C5s3F`: one attempt of a named policy (`C5s3`, `C5s3F`, `M400`).
- `./demo_current06.sh --go next`: wait for a green GO from the camera placement check before YES. This is an advisory aid and is **not validated** (its validation passed 4 of 8 checks, [placement check](placement_check.md)). The results above were collected without it.

**What the commands do:**
- The script passes `-- --current-limit-ma 210` to that run only. No file changes, and the guards are unchanged: 450 mA current abort, 60 °C, tracking 0.65 rad. Tested with the hand software stubbed out: `tests/test_demo_current06.py`.
- `compare` prints the per-policy table and the C5s3-F vs C5s3 and C5s3-F vs `model_400` differences with confidence intervals. It also writes the per-run analysis (motor and camera data, figure) next to the trials file.
- Videos are in `outputs/cube_vision/trial_<date>_*`: raw `recording/rgb.mp4`, and `dashboard_estimated.mp4` with the hidden stretches filled in. They are not in git; copy them to a USB stick.
