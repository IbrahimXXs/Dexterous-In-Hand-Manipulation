"""Fast-fingers 2 task variants (experiments/fast_fingers_2/PLAN.md section 1; EXPLORATORY): existing tasks with only
the hand's motor replaced by ``experiments/fast_fingers_2/fitted_motor.json`` (written by fast_fingers_2's wider fit).
Without that file nothing is registered.

``Mjlab-Leap-FastFingers2-C5``      Mjlab-Leap-GRV2-C5 + fitted motor (C5's exact training recipe and PPO settings)
``Mjlab-Leap-FastFingers2-EFFORT``  Mjlab-Leap-C5HW-EFFORT + fitted motor (setting K, 350 mA-equivalent)
``Mjlab-Leap-FastFingers2-A``       Mjlab-Leap-RetV1-A + fitted motor
No existing task is modified.
"""

from __future__ import annotations

import json
from pathlib import Path

FITTED2 = Path(__file__).resolve().parents[6] / "experiments" / "fast_fingers_2" / "fitted_motor.json"
BASES2 = {"Mjlab-Leap-FastFingers2-C5": "Mjlab-Leap-GRV2-C5", "Mjlab-Leap-FastFingers2-EFFORT": "Mjlab-Leap-C5HW-EFFORT",
          "Mjlab-Leap-FastFingers2-A": "Mjlab-Leap-RetV1-A"}


def fitted_params2() -> dict | None:
  if not FITTED2.is_file():
    return None
  p = json.loads(FITTED2.read_text())["params"]
  return {**p, "delay": tuple(p["delay"])}


def register_v2() -> None:
  p = fitted_params2()
  if p is None:
    return
  from mjlab.tasks.registry import list_tasks, load_rl_cfg, register_mjlab_task

  import in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_c5_hw_v1  # noqa: F401
  import in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_grasp_rotation_v2  # noqa: F401
  import in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_retention_v1  # noqa: F401

  from . import variant_cfg

  have = set(list_tasks())
  for tid, base in BASES2.items():
    if tid in have:
      continue
    rl = load_rl_cfg(base)
    if base == "Mjlab-Leap-GRV2-C5":
      rl.experiment_name = "fast_fingers2_C5_FAST"
    register_mjlab_task(task_id=tid, env_cfg=variant_cfg(base, p), play_env_cfg=variant_cfg(base, p, play=True), rl_cfg=rl)
