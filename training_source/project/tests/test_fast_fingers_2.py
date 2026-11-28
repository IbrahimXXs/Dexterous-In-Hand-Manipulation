"""Fast-fingers 2 task variants (experiments/fast_fingers_2/PLAN.md section 1; EXPLORATORY): the three
``Mjlab-Leap-FastFingers2-*`` tasks are registered from ``experiments/fast_fingers_2/fitted_motor.json`` and differ from
their base tasks only in the hand's motor.  CPU only (configuration objects, no simulation)."""

from __future__ import annotations

import pytest

pytest.importorskip("mjlab")

from in_hand_rotation_mjlab.estimation.sim import _import_tasks  # noqa: E402


def _motor(cfg):
  acts = cfg.scene.entities["robot"].articulation.actuators
  ev = cfg.events
  return ([(a.base_cfg.target_names_expr[0], a.base_cfg.stiffness, a.base_cfg.damping, a.base_cfg.armature, a.base_cfg.frictionloss)
           for a in acts],
          tuple(ev["dr_motor_damping"].params["ranges"]), tuple(ev["dr_reflected_inertia"].params["ranges"]),
          tuple(ev["dr_motor_friction"].params["ranges"]), tuple(ev["dr_action_delay"].params["lag_range"]),
          cfg.actions["joint_pos"].interpolate_decimation)


def test_fitted_motor_registers_three_variants_that_change_only_the_motor():
  from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

  from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_fast_fingers.motor import apply_motor
  from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_fast_fingers.v2 import BASES2, FITTED2, fitted_params2

  _import_tasks()
  if not FITTED2.is_file():
    pytest.skip("no fast_fingers_2 fitted motor")
  p = fitted_params2()
  assert isinstance(p["delay"], tuple)
  tasks = set(list_tasks())
  for tid, base in BASES2.items():
    assert tid in tasks
    var, ref = load_env_cfg(tid), load_env_cfg(base)
    assert _motor(var) != _motor(ref)
    apply_motor(ref, p)
    assert _motor(var) == _motor(ref)
    assert var.rewards.keys() == ref.rewards.keys() and var.terminations.keys() == ref.terminations.keys()
    assert var.curriculum == ref.curriculum
    assert var.scene.num_envs == ref.scene.num_envs
    rv, rb = load_rl_cfg(tid), load_rl_cfg(base)
    assert rv.max_iterations == rb.max_iterations and rv.seed == rb.seed
  assert load_rl_cfg("Mjlab-Leap-FastFingers2-C5").experiment_name == "fast_fingers2_C5_FAST"
  assert load_rl_cfg("Mjlab-Leap-GRV2-C5").experiment_name != "fast_fingers2_C5_FAST"
