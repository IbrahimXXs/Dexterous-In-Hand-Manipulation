"""asrec: record LEAP-hand experiments with the iPhone camera streamed by asMagic (Stream mode).

  asrec record / watch   live window: camera picture + cube spin analysis (direction, speed, turns)
  watch                  follows the LEAP kit: records every hand run automatically
  --placement            placement check before a run: cube at its start position (tag + LiDAR depth) -> GO
  placement-teach        teach that start position with the phone

Each recording folder holds video.mp4 (upright by gravity, real timestamps), frames.csv (PC receive
time per frame), cube.csv (per-frame spin analysis) and meta.json (connection, transmission, spin
summary, kit run).  The PC clock is the one the kit's run logs use, so both line up.
"""

__version__ = "0.4.0"
