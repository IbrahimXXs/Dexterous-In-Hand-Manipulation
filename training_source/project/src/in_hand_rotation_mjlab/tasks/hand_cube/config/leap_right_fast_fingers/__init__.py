"""Fast-fingers task variants (experiments/fast_fingers/PLAN.md section 1): existing tasks with only the hand's motor
replaced by the fitted parameters of ``fitted_motor.json`` (written by experiments/fast_fingers/scripts/fit_motor.py
only if the pre-registered fit F1 passes).  Without that file nothing is registered.

``Mjlab-Leap-FastFingers-EFFORT``  Mjlab-Leap-C5HW-EFFORT + fitted motor (setting K, 350 mA-equivalent)
``Mjlab-Leap-FastFingers-A``       Mjlab-Leap-RetV1-A + fitted motor
``Mjlab-Leap-FastFingers-C5``      Mjlab-Leap-GRV2-C5 + fitted motor (C5's exact training recipe and PPO settings)
No existing task is modified.
"""

from __future__ import annotations

import json
from pathlib import Path

from .motor import apply_motor

FITTED = Path(__file__).resolve().parent / "fitted_motor.json"
BASES = {"Mjlab-Leap-FastFingers-EFFORT": "Mjlab-Leap-C5HW-EFFORT", "Mjlab-Leap-FastFingers-A": "Mjlab-Leap-RetV1-A",
         "Mjlab-Leap-FastFingers-C5": "Mjlab-Leap-GRV2-C5"}


def fitted_params() -> dict | None:
  if not FITTED.is_file():
    return None
  return json.loads(FITTED.read_text())["params"]


def variant_cfg(base_task: str, params: dict, play: bool = False):
  from mjlab.tasks.registry import load_env_cfg

  cfg = load_env_cfg(base_task, play=play)
  apply_motor(cfg, params)
  return cfg


def _register() -> None:
  p = fitted_params()
  if p is None:
    return
  from mjlab.tasks.registry import list_tasks, load_rl_cfg, register_mjlab_task

  # the base tasks live in sibling packages that the importer may load after this one
  import in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_c5_hw_v1  # noqa: F401
  import in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_grasp_rotation_v2  # noqa: F401
  import in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_retention_v1  # noqa: F401

  have = set(list_tasks())
  for tid, base in BASES.items():
    if tid in have:
      continue
    rl = load_rl_cfg(base)
    if base == "Mjlab-Leap-GRV2-C5":
      rl.experiment_name = "fast_fingers_C5_FAST"
    register_mjlab_task(task_id=tid, env_cfg=variant_cfg(base, p), play_env_cfg=variant_cfg(base, p, play=True), rl_cfg=rl)


_register()

from .v2 import register_v2  # noqa: E402  (fast_fingers_2, EXPLORATORY; registers nothing without its fitted_motor.json)

register_v2()
