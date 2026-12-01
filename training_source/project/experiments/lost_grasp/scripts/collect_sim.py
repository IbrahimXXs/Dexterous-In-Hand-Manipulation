#!/usr/bin/env python3
"""Simulation cube paths in the hand frame -> data/sim_paths.npz (float16, 5 Hz).

Sources: multi_seed_eval/data/*.npz (model_400, A seed 3, C5 seeds 1 and 3) and data/sim_*.npz (R1, P0, C5s3-F; sim_paths.py).
A loss is the task's own failure (drop, or more than 0.8 rad tilt / 8 cm drift).

    uv run --no-project --with numpy --with mujoco python .../collect_sim.py
"""

from __future__ import annotations

import glob
from pathlib import Path

import mujoco
import numpy as np

E = Path(__file__).resolve().parents[1]
ROOT = E.parents[3]
MS = E.parent / "multi_seed_eval" / "data"
SRC = {"M400": [str(MS / "model_400_s*.npz")], "A3": [str(MS / "A3_s*.npz")], "C5s1": [str(MS / "C5s1_s*.npz")], "C5s3": [str(MS / "C5s3_s*.npz")],
       "R1": [str(E / "data" / "sim_R1.npz")], "P0": [str(E / "data" / "sim_P0.npz")], "C5s3F": [str(E / "data" / "sim_C5s3F.npz")]}


def main():
  m = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "scene_right_mbzuai_cube.xml"))
  d = mujoco.MjData(m)
  mujoco.mj_forward(m, d)
  c = np.mean([d.geom_xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"palm_collision_{k}")] for k in range(1, 11)], 0) * 1000
  out = {"dt": np.float32(0.2)}
  for p, pats in SRC.items():
    xy, end = [], []
    for f in sorted(sum((glob.glob(q) for q in pats), [])):
      z = np.load(f)
      w = z["pos_palm"].astype(np.float32) * 1000 * np.array([1, -1, -1]) + c  # palm frame = world rotated by pi about x
      xy.append(w[::4, :, :2])
      end.append(np.where(z["end_code"] >= 2, z["end_step"], -1))
    if xy:
      out[p + "_xy"], out[p + "_end"] = np.concatenate(xy, 1).astype(np.float16), np.concatenate(end)
      print(p, out[p + "_xy"].shape[1], "episodes,", int((out[p + "_end"] >= 0).sum()), "lost; start", np.median(out[p + "_xy"][0].astype(float), 0).round(0))
  np.savez_compressed(E / "data" / "sim_paths.npz", **out)


if __name__ == "__main__":
  main()
