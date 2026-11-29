"""Fast-fingers task package (experiments/fast_fingers/PLAN.md section 1): the motor override changes only the hand's
motor, the current parameters reproduce the base task, and nothing is registered without a fitted motor.  CPU only
(configuration objects, no simulation)."""

from __future__ import annotations

import pytest

pytest.importorskip("mjlab")

from in_hand_rotation_mjlab.estimation.sim import _import_tasks  # noqa: E402

CURRENT = {"kp": "sysid", "kd_scale": 1.0, "b_scale": 1.0, "arm_scale": 1.0, "delay": (5, 15), "interp": True, "fric_scale": 1.0}
FAST = {"kp": "measured", "kd_scale": 0.1, "b_scale": 0.25, "arm_scale": 1.0, "delay": (0, 2), "interp": False, "fric_scale": 0.5}


def _cfg():
  from mjlab.tasks.registry import load_env_cfg

  _import_tasks()
  return load_env_cfg("Mjlab-Leap-C5HW-EFFORT")


def _motor(cfg):
  acts = cfg.scene.entities["robot"].articulation.actuators
  ev = cfg.events
  return ([(a.base_cfg.target_names_expr[0], a.base_cfg.stiffness, a.base_cfg.damping, a.base_cfg.effort_limit, a.base_cfg.armature,
            a.base_cfg.frictionloss) for a in acts],
          tuple(ev["dr_motor_damping"].params["ranges"]), tuple(ev["dr_reflected_inertia"].params["ranges"]),
          tuple(ev["dr_motor_friction"].params["ranges"]), tuple(ev["dr_action_delay"].params["lag_range"]),
          cfg.actions["joint_pos"].interpolate_decimation)


def test_current_parameters_reproduce_the_base_task():
  from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_fast_fingers.motor import apply_motor

  base, cfg = _cfg(), _cfg()
  apply_motor(cfg, CURRENT)
  assert _motor(cfg) == _motor(base)
  assert cfg.rewards.keys() == base.rewards.keys() and cfg.terminations.keys() == base.terminations.keys()


def test_fast_point_changes_only_the_motor():
  from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_fast_fingers.motor import MEASURED_SLOPE_MA_PER_RAD, apply_motor

  base, cfg = _cfg(), _cfg()
  apply_motor(cfg, FAST)
  (b_acts, b_d, b_a, b_f, _, _), (f_acts, f_d, f_a, f_f, f_lag, f_int) = _motor(base), _motor(cfg)
  for (jn, kp0, kd0, eff0, arm0, fr0), (jn1, kp, kd, eff, arm, fr) in zip(b_acts, f_acts):
    assert jn == jn1
    assert kp == pytest.approx(MEASURED_SLOPE_MA_PER_RAD[jn] / 1000 * 0.53)
    assert kd == pytest.approx(kd0 * 0.1)
    assert (eff, arm, fr) == (eff0, arm0, fr0)  # effort limit unchanged; armature / friction act through their events
  assert f_d == pytest.approx((b_d[0] * 0.25, b_d[1] * 0.25))
  assert f_a == pytest.approx(b_a) and f_f == pytest.approx((b_f[0] * 0.5, b_f[1] * 0.5))
  assert f_lag == (0, 2) and f_int is False
  assert cfg.events["dr_effort_limits"].params == base.events["dr_effort_limits"].params


def test_nothing_registered_without_a_fitted_motor():
  from mjlab.tasks.registry import list_tasks

  from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_fast_fingers import FITTED, fitted_params

  _import_tasks()
  if FITTED.is_file():
    pytest.skip("a fitted motor exists")
  assert fitted_params() is None
  # fast_fingers' variants only ("Mjlab-Leap-FastFingers-*"); fast_fingers_2 registers its own "Mjlab-Leap-FastFingers2-*"
  assert not [t for t in list_tasks() if t.startswith("Mjlab-Leap-FastFingers-")]
