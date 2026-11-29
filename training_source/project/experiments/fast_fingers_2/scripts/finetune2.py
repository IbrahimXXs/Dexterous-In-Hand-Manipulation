#!/usr/bin/env python3
"""Fast-fingers 2 (EXPLORATORY), C5s3-F: C5_seed3/model_3000.pt fine-tuned for 1000 PPO updates (PPO seed 1) in
real_twin's fine-tune environment (C5's environment with the 350 mA-equivalent effort range, penalties frozen at C5's
final weights; ``real_twin/scripts/twin.py::finetune_env_cfg(grounded=False)``, the environment of C5s3-O) with only the
motor replaced by ``fast_fingers_2/fitted_motor.json``.  ``scripts/train.py`` is used unchanged.

    python experiments/fast_fingers_2/scripts/finetune2.py     # logs/rsl_rl/fast_fingers2_C5s3_F/<time>_ft_seed1/model_3999.pt
"""

from __future__ import annotations

import dataclasses
import glob
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "experiments" / "real_twin" / "scripts"))
from common import c5_checkpoint, load_module  # noqa: E402


def main() -> None:
  os.chdir(PROJECT)
  import twin as TW
  from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task

  from in_hand_rotation_mjlab.estimation.sim import _import_tasks
  from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_fast_fingers.motor import apply_motor
  from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_fast_fingers.v2 import fitted_params2

  if glob.glob(str(PROJECT / "logs" / "rsl_rl" / "fast_fingers2_C5s3_F" / "*_ft_seed1")):
    raise SystemExit("run exists (never resumed)")
  _import_tasks()
  p = fitted_params2()
  assert p is not None, "no fitted motor"
  cfgs = []
  for play in (False, True):
    c = TW.finetune_env_cfg(False, play=play)
    apply_motor(c, p)
    cfgs.append(c)
  rl = load_rl_cfg("Mjlab-Leap-GRV2-C5")
  rl.experiment_name = "fast_fingers2_C5s3_F"
  tid = "FastFingers2-Finetune"
  register_mjlab_task(task_id=tid, env_cfg=cfgs[0], play_env_cfg=cfgs[1], rl_cfg=rl)
  T = load_module("train_script", PROJECT / "scripts" / "train.py")
  args = T.TrainConfig.from_task(tid)
  args.env.scene.num_envs = 4096
  args.agent.seed = 1
  args.agent.run_name = "ft_seed1"
  args.agent.max_iterations = 1000
  args = dataclasses.replace(args, checkpoint_file=c5_checkpoint("C5s3"))
  print(f"[fast_fingers_2] C5s3-F: motor {p}; from {args.checkpoint_file}; 1000 updates, 4096 envs, seed 1; curriculum {args.env.curriculum}", flush=True)
  T.launch_training(tid, args)


if __name__ == "__main__":
  main()
