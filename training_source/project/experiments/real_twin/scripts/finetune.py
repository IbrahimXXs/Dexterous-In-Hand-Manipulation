#!/usr/bin/env python3
"""Real-twin Step 4 (PLAN.md section 6): fine-tune C5 seed 3 for 1000 PPO updates (3000 -> 4000), PPO seed 1, in the
grounded simulator (``G``) or the old simulator (``O``, the required control).  ``scripts/train.py`` is used unchanged
(its ``TrainConfig`` / ``launch_training``); only the task is registered here (``twin.register_finetune_tasks``).

    python experiments/real_twin/scripts/finetune.py G      # logs/rsl_rl/real_twin_C5s3_G/<time>_ft_seed1/model_4000.pt
    python experiments/real_twin/scripts/finetune.py O
"""

from __future__ import annotations

import dataclasses
import glob
import os
import sys

from common import PROJECT, c5_checkpoint, load_module

UPDATES = 1000
NUM_ENVS = 4096


def main() -> None:
  tag = sys.argv[1]
  assert tag in ("G", "O"), tag
  os.chdir(PROJECT)
  import twin as TW

  existing = [p for p in glob.glob(str(PROJECT / "logs" / "rsl_rl" / f"real_twin_C5s3_{tag}" / "*_ft_seed1")) if "INTERRUPTED" not in p]
  if existing:
    raise SystemExit(f"run exists: {existing} (never resumed)")
  tasks = TW.register_finetune_tasks()
  T = load_module("train_script", PROJECT / "scripts" / "train.py")
  args = T.TrainConfig.from_task(tasks[tag])
  args.env.scene.num_envs = NUM_ENVS
  args.agent.seed = 1
  args.agent.run_name = "ft_seed1"
  args.agent.max_iterations = UPDATES
  args = dataclasses.replace(args, checkpoint_file=c5_checkpoint("C5s3"))
  print(f"[real_twin] fine-tune {tag}: task {tasks[tag]}, from {args.checkpoint_file}, {UPDATES} updates, {NUM_ENVS} envs, seed 1, "
        f"action term {type(args.env.actions['joint_pos']).__name__}, curriculum {args.env.curriculum}", flush=True)
  T.launch_training(tasks[tag], args)


if __name__ == "__main__":
  main()
