"""Fast-fingers motor variant (experiments/fast_fingers/PLAN.md section 1).

``apply_motor(cfg, p)`` returns nothing and edits an environment config in place, changing only the hand's motor:

* actuator Kp per joint: the SysID value (``"sysid"``) or the hand's measured quasi-static current-per-error slope
  (``"measured"``, 20 Nov audit, ``LEAP_Hand_RL_Deploy_Kit/audit/20261120/current_vs_error.json``) x 0.53 Nm/A;
* actuator Kd (the D term on the measured joint velocity) x ``kd_scale``;
* the passive joint damping randomisation (``dr_motor_damping``, field ``dof_damping``) x ``b_scale``;
* the armature randomisation (``dr_reflected_inertia``, absolute values) x ``arm_scale``;
* the friction-loss randomisation (``dr_motor_friction``) x ``fric_scale``;
* the action-delay range (``dr_action_delay.lag_range``, physics steps of 5 ms) = ``delay``;
* setpoint interpolation over the decimation substeps on/off (``interp``).

The effort limit and its randomisation are the task's own.  No existing task or constant is modified.
"""

from __future__ import annotations

import dataclasses

TORQUE_PER_AMP_NM = 0.53  # the simulator's own mapping (leap_right_constants.LEAP_MOTOR_TORQUE_PER_AMP_NM)
# 20 Nov audit, quasi-static current per unit tracking error on the hand (mA/rad), copied here so the task does not
# depend on the kit directory; source: LEAP_Hand_RL_Deploy_Kit/audit/20261120/current_vs_error.json "slope_ma_per_rad".
MEASURED_SLOPE_MA_PER_RAD = {
  "if_rot": 1470.591872, "if_mcp": 1492.806625, "if_pip": 1522.296388, "if_dip": 1476.935651,
  "mf_rot": 1357.487018, "mf_mcp": 1401.639296, "mf_pip": 1390.62344, "mf_dip": 1308.201919,
  "rf_rot": 1338.576832, "rf_mcp": 1375.682892, "rf_pip": 1443.587205, "rf_dip": 1298.378659,
  "th_cmc": 1460.202556, "th_axl": 1505.52056, "th_mcp": 1472.578037, "th_ipl": 1490.009156,
}
PARAM_KEYS = ("kp", "kd_scale", "b_scale", "arm_scale", "delay", "interp", "fric_scale")


def _scaled_range(r, s):
  return (float(r[0]) * s, float(r[1]) * s)


def apply_motor(cfg, p: dict) -> None:
  missing = [k for k in PARAM_KEYS if k not in p]
  if missing:
    raise KeyError(f"motor parameters missing: {missing}")
  robot = cfg.scene.entities["robot"]
  acts = []
  for a in robot.articulation.actuators:
    base = a.base_cfg
    (joint,) = base.target_names_expr
    kp = MEASURED_SLOPE_MA_PER_RAD[joint] / 1000.0 * TORQUE_PER_AMP_NM if p["kp"] == "measured" else base.stiffness
    if p["kp"] not in ("measured", "sysid"):
      raise ValueError(p["kp"])
    acts.append(dataclasses.replace(a, base_cfg=dataclasses.replace(base, stiffness=float(kp), damping=float(base.damping) * float(p["kd_scale"]))))
  robot.articulation = dataclasses.replace(robot.articulation, actuators=tuple(acts))
  ev = cfg.events
  ev["dr_motor_damping"].params["ranges"] = _scaled_range(ev["dr_motor_damping"].params["ranges"], p["b_scale"])
  ev["dr_reflected_inertia"].params["ranges"] = _scaled_range(ev["dr_reflected_inertia"].params["ranges"], p["arm_scale"])
  ev["dr_motor_friction"].params["ranges"] = _scaled_range(ev["dr_motor_friction"].params["ranges"], p["fric_scale"])
  ev["dr_action_delay"].params["lag_range"] = (int(p["delay"][0]), int(p["delay"][1]))
  cfg.actions["joint_pos"].interpolate_decimation = bool(p["interp"])
