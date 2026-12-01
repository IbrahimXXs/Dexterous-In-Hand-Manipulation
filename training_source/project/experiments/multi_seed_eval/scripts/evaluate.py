#!/usr/bin/env python3
"""Multi-seed evaluation against the course baseline (simulation; runs on CPU).

Fixed before any run:
* 20 evaluation seeds, 12001-12020, not used by any earlier study;
* 16 environments per seed (320 episodes per policy; the number was set from a CPU timing run), nominal physics with the
  task's own domain randomisation, deterministic policy mean, 600 control steps (30 s), first episode only;
* condition "hand": the hand's real joint limits (task Mjlab-Leap-RetV1-A, all 239 start grasps), the conditions the
  policies run under on the LEAP Hand;
* model_400 uses the action squash it was trained with (clip); the study policies use tanh;
* metrics: net turns about +Z until the first failure, failure rate (drop or pose failure), survival time. Reported as
  mean +- standard deviation over the 20 seeds (each seed = mean of 16 episodes).

The rollout and the metric definitions are grasp_rotation_v2's (``rollout.rollout`` / ``summary_per_env``), unchanged.

    python experiments/multi_seed_eval/scripts/evaluate.py POLICY [SEED ...]     # writes results/items/*.json
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[3]
E = PROJECT / "experiments" / "multi_seed_eval"
ROOT = PROJECT.parents[1]
X = "training_source/project/experiments/"
POLICIES = {
  "model_400": "checkpoint/model_400.pt",
  "A1": X + "hwlimit_ac/checkpoints/A_seed1_selected_model_2600.pt",
  "A2": X + "hwlimit_ac/checkpoints/A_seed2_selected_model_2900.pt",
  "A3": X + "hwlimit_ac/checkpoints/A_seed3_selected_model_2600.pt",
  "C5s1": X + "grasp_rotation_v2/checkpoints/C5_1_selected_model_2400.pt",
  "C5s2": X + "grasp_rotation_v2/checkpoints/C5_2_selected_model_1500.pt",
  "C5s3": X + "grasp_rotation_v2/checkpoints/C5_3_selected_model_3000.pt",
}
SQUASH = {"model_400": "clip"}
SEEDS = list(range(12001, 12021))
NUM_ENVS, STEPS = 16, 600
TASK = "Mjlab-Leap-RetV1-A"


def patch_torch_load() -> None:
  import torch

  if torch.cuda.is_available():
    return
  load = torch.load
  torch.load = lambda *a, **k: load(*a, **{**k, "map_location": "cpu"})  # checkpoints were saved on a GPU


def run(policy: str, seeds: list[int], device: str) -> None:
  patch_torch_load()
  from in_hand_rotation_mjlab.grasp_rotation_v2 import rollout as R

  inner = R.make_env

  def make_env(task, *a, **k):
    env, raw, cfg = inner(task, *a, **k)
    if policy in SQUASH:
      raw.action_manager.get_term("joint_pos").cfg.squash = SQUASH[policy]
    return env, raw, cfg

  R.make_env = make_env
  ck = ROOT / POLICIES[policy]
  out = E / "results" / "items"
  out.mkdir(parents=True, exist_ok=True)
  for seed in seeds:
    f = out / f"{policy}_s{seed}.json"
    if f.exists():
      continue
    t0 = time.time()
    tr = R.rollout(TASK, str(ck), seed, NUM_ENVS, STEPS, device)
    m = R.summary_per_env(tr, STEPS)
    d = E / "data"  # cube path in the palm frame (for the lost-grasp map; the metrics do not use it)
    d.mkdir(exist_ok=True)
    np.savez_compressed(d / f"{policy}_s{seed}.npz", pos_palm=tr["pos_palm"], tilt=tr["tilt"], yaw_inc=tr["yaw_inc"],
                        end_step=tr["end_step"], end_code=tr["end_code"], contact=tr["contact"])
    rec = {"policy": policy, "seed": seed, "task": TASK, "num_envs": NUM_ENVS, "steps": STEPS,
           "checkpoint": POLICIES[policy], "sha256": hashlib.sha256(ck.read_bytes()).hexdigest(),
           "per_env": {k: [round(float(x), 5) for x in v] for k, v in m.items()},
           "end_code": [int(x) for x in tr["end_code"]], "seconds": round(time.time() - t0, 1), "device": device}
    f.write_text(json.dumps(rec))
    print(policy, seed, "turns %.3f failure %.3f survival %.1f (%.0f s)" % (
      np.mean(m["turns"]), np.mean(m["failure"]), np.mean(m["survival_s"]), time.time() - t0), flush=True)


if __name__ == "__main__":
  import os

  os.chdir(PROJECT)
  import torch

  run(sys.argv[1], [int(s) for s in sys.argv[2:]] or SEEDS, "cuda:0" if torch.cuda.is_available() else "cpu")
