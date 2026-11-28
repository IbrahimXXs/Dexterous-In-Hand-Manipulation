#!/usr/bin/env python3
"""Fast-fingers: response traces for figure 1 (descriptive).

A. Free air, 17 Nov function test stage 6 (measured on the hand, 20 Hz): command and real position against the old and
   the fitted simulator replaying the same commands (as fit stage 1, randomisation means).
B. Ramp at the policy's largest rate (+1/24 rad per 50 ms step for 6 steps, then hold) from rest, free air: the old and
   the fitted simulator (5 ms resolution, from each physics substep) and real_twin's f_real (the learned model of the
   hand's joints, 20 Hz; a model, not a measurement).

    python experiments/fast_fingers/scripts/step_response.py     # results/step_response.json
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_motor as F  # noqa: E402

E, PROJECT = F.E, F.PROJECT
JOINT = "if_mcp"
RAMP_STEPS, HOLD_STEPS = 6, 14


def traces(p: dict, cmd_srv: np.ndarray, device: str, hold0: int = 20) -> tuple[np.ndarray, np.ndarray]:
  """Replay ``cmd_srv`` (T, 16) in free air with motor point ``p``; returns (positions after each 50 ms step (T, 16),
  positions at every 5 ms substep (T*10, 16))."""
  import torch

  from in_hand_rotation_mjlab.grasp_rotation_v2 import rollout as R
  from in_hand_rotation_mjlab.robots.leap_hand import leap_right_constants as LC
  from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_fast_fingers.motor import MEASURED_SLOPE_MA_PER_RAD, TORQUE_PER_AMP_NM

  T = len(cmd_srv)
  env, raw, _ = R.make_env("Mjlab-Leap-C5HW-EFFORT", 1, F.SEED1, device, num_steps=T + hold0 + 5, terminations_off=tuple(F.rf().raw_terms()))
  robot, cube = raw.scene["robot"], raw.scene["cube"]
  term = raw.action_manager.get_term("joint_pos")
  term.cfg.interpolate_decimation = bool(p["interp"])
  tg = {"x": None}
  sub = []

  def process_actions(actions):
    term._raw_actions[:] = actions
    term._prev_target[:] = term._target
    term._substep_counter = 0
    term._target = tg["x"].clone()
    term._processed_actions = term._target

  orig_apply = term.apply_actions

  def apply_actions():
    sub.append(robot.data.joint_pos[0].cpu().numpy().copy())
    orig_apply()

  term.process_actions, term.apply_actions = process_actions, apply_actions
  env.reset()
  m = raw.sim.model
  vadr = robot.indexing.joint_v_adr
  for a in robot.actuators:
    base = a.base_actuator
    jn = base.target_names[0]
    j = F.SIM_JOINTS.index(jn)
    kp0 = LC._scaled(LC._base_stiffness_for_joint(jn), LC.LEAP_STIFFNESS_SCALE_BY_JOINT, jn)
    kd0 = LC._scaled(LC._base_damping_for_joint(jn), LC.LEAP_DAMPING_SCALE_BY_JOINT, jn)
    fr0 = LC._scaled(LC.LEAP_NOMINAL_FRICTIONLOSS_NM, LC.LEAP_FRICTION_SCALE_BY_JOINT, jn)
    base.stiffness[:, 0] = MEASURED_SLOPE_MA_PER_RAD[jn] / 1000 * TORQUE_PER_AMP_NM if p["kp"] == "measured" else kp0
    base.damping[:, 0] = kd0 * p["kd_scale"]
    d = int(vadr[j])
    m.dof_damping[:, d] = F.DAMPING_DEFAULT * F.DAMP_MEAN * p["b_scale"]
    m.dof_armature[:, d] = LC.LEAP_REFLECTED_ARMATURE * F.ARM_MEAN * p["arm_scale"]
    m.dof_frictionloss[:, d] = fr0 * F.FRIC_MEAN * p["fric_scale"]
    a.set_lags(torch.tensor([F.mid_lag(p["delay"])], device=device, dtype=torch.long))
  far = cube.data.root_link_pose_w.clone()
  far[:, 2] -= 0.5
  cube.write_root_link_pose_to_sim(far)
  cube.write_root_link_velocity_to_sim(torch.zeros((1, 6), device=device))
  c = torch.as_tensor(cmd_srv, dtype=torch.float32, device=device)
  robot.write_joint_state_to_sim(c[:1].clone(), torch.zeros_like(c[:1]))
  tg["x"] = c[:1].clone()
  zero = torch.zeros((1, 16), device=device)
  for _ in range(hold0):
    env.step(zero)
  sub.clear()
  out = np.zeros((T, 16))
  for k in range(T):
    tg["x"] = c[k:k + 1].clone()
    env.step(zero)
    out[k] = robot.data.joint_pos[0].cpu().numpy()
  env.close()
  return out, np.asarray(sub)


def main() -> None:
  os.chdir(PROJECT)
  dev = os.environ.get("FF_DEVICE", "cuda:0")
  fit = json.loads((E / "results" / "fit.json").read_text())
  pts = {"old": F.CURRENT, "fitted": {**fit["selected_params"], "delay": tuple(fit["selected_params"]["delay"])}}
  A = F.audit()
  hw = F.rf().functest_hw(A)
  j_hw = A.HW_JOINTS.index(JOINT)
  j = F.SIM_JOINTS.index(JOINT)
  cmd_srv = hw["cmd"][:, A.HW_TO_SERVER]
  d = np.load(F.KIT / "logs" / "functest_20261117_094855.npz", allow_pickle=False)
  q_real = d["q"][d["stage"] == 6][:, j_hw].astype(float)
  res = {"label": "descriptive response traces (figure 1)", "joint": JOINT, "functest": {"t": hw["t"].tolist(), "cmd": cmd_srv[:, j].tolist(), "real": q_real.tolist()},
         "ramp": {}}
  for name, p in pts.items():
    q, _ = traces(p, cmd_srv, dev)
    res["functest"][name] = q[:, j].tolist()
  # ramp from rest: the joint's functest start pose, +1/24 per step for RAMP_STEPS steps, then hold
  q0 = cmd_srv[0].copy()
  ramp = np.repeat(q0[None], RAMP_STEPS + HOLD_STEPS, 0)
  ramp[:, j] = q0[j] + np.minimum(np.arange(1, RAMP_STEPS + HOLD_STEPS + 1), RAMP_STEPS) / 24.0
  res["ramp"]["cmd"] = ramp[:, j].tolist()
  res["ramp"]["t_cmd"] = (np.arange(RAMP_STEPS + HOLD_STEPS) * 0.05).tolist()
  for name, p in pts.items():
    q, s = traces(p, ramp, dev)
    res["ramp"][name] = s[:, j].tolist()
  res["ramp"]["t_sub"] = (np.arange(len(res["ramp"]["old"])) * 0.005).tolist()
  # f_real (the hand's learned joint model): history at rest, commands = the ramp
  sys.path.insert(0, str(PROJECT / "experiments" / "real_twin" / "scripts"))
  import models as M

  fr = M.load(PROJECT / "experiments" / "real_twin" / "models" / "f_real.pt")
  Tn = RAMP_STEPS + HOLD_STEPS
  q = np.repeat(q0[None], Tn + 4, 0).astype(float)
  c = np.concatenate([np.repeat(q0[None], 3, 0), ramp]).astype(float)  # 3 rest commands before the ramp
  for k in range(3, 3 + Tn):
    s_ = M.scalars(q, c, np.array([k]), c[[k]] - q[[k]])
    q[k + 1] = q[k] + M.predict(fr, M.with_onehot(s_)).reshape(16)
  res["ramp"]["f_real_20hz"] = q[4:4 + Tn, j].tolist()  # position after each command (t = 0.05 .. )
  (E / "results" / "step_response.json").write_text(json.dumps(res) + "\n")
  print("ok", len(res["ramp"]["old"]), len(res["ramp"]["f_real_20hz"]))


if __name__ == "__main__":
  main()
