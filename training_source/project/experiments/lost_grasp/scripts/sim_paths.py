#!/usr/bin/env python3
"""Cube paths in the palm frame (simulation) for the lost-grasp map: the policies the multi-seed evaluation does not cover.

Same condition as ``multi_seed_eval`` (random start grasps, hand's joint limits, full domain randomisation), 128 episodes of
30 s, evaluation seed 12101.  ``C5s3F`` runs in the simulator it was tuned in (fitted motor).
Rollout: ``grasp_rotation_v2.rollout.rollout``, unchanged.  Writes ``data/sim_<policy>.npz``.

    python experiments/lost_grasp/scripts/sim_paths.py POLICY
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[3]
ROOT = PROJECT.parents[1]
E = PROJECT / "experiments"
os.chdir(PROJECT)


CK = {"M400": ROOT / "checkpoint" / "model_400.pt", "A3": E / "hwlimit_ac/checkpoints/A_seed3_selected_model_2600.pt",
      "R1": E / "retention_v1/checkpoints/R1_selected_model_2600.pt", "P0": E / "grasp_rotation_v2/checkpoints/P0_1_selected_model_1500.pt",
      "C5s1": E / "grasp_rotation_v2/checkpoints/C5_1_selected_model_2400.pt", "C5s3": E / "grasp_rotation_v2/checkpoints/C5_3_selected_model_3000.pt",
      "C5s3F": E / "fast_fingers_2/deploy/policies/C5s3F/model_3999.pt"}
N, STEPS, SEED = 128, 600, 12101


def main(policy: str) -> None:
  import torch

  dev = "cuda:0" if torch.cuda.is_available() else "cpu"
  if dev == "cpu":
    load = torch.load
    torch.load = lambda *a, **k: load(*a, **{**k, "map_location": "cpu"})
  from in_hand_rotation_mjlab.grasp_rotation_v2 import rollout as R

  task = "Mjlab-Leap-RetV1-A"
  if policy == "C5s3F":
    import in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_fast_fingers  # noqa: F401

    task = "Mjlab-Leap-FastFingers2-A"
  t0 = time.time()
  inner = R.make_env

  def make_env(*a, **k):
    env, raw, cfg = inner(*a, **k)
    if policy == "M400":
      raw.action_manager.get_term("joint_pos").cfg.squash = "clip"
    return env, raw, cfg

  R.make_env = make_env
  tr = R.rollout(task, str(CK[policy]), SEED, N, STEPS, dev)
  out = PROJECT / "experiments/lost_grasp/data"
  out.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(out / f"sim_{policy}.npz", pos_palm=tr["pos_palm"], tilt=tr["tilt"], drift=tr["drift"], yaw_inc=tr["yaw_inc"],
                      contact=tr["contact"], end_step=tr["end_step"], end_code=tr["end_code"], task=task, seed=SEED)
  print(policy, "failures", int((tr["end_code"] >= 2).sum()), "of", N, "%.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
  main(sys.argv[1])
