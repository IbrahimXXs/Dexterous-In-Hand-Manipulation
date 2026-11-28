"""Real-twin grounded simulator (PLAN.md section 4).  No existing harness or environment file is changed: derived task
ids are registered at run time whose ``joint_pos`` action term is the task's own term, wrapped.

At each 20 Hz step, with q_k read before the step (encoder units = true + encoder bias):
  1. the policy's command c_k is computed by the original term (and stays what its observation reports);
  2. q*_k+1 = q_k + f_real(x(q history, policy-command history, c_k))                (encoder units)
  3. s_k = q_k + g_sim(x'(q history, sent-setpoint history, q*_k+1 - q_k))           (true units), clipped to the term's limits
  4. the physics substeps interpolate from s_k-1 to s_k (as the original term interpolates its target).

Histories are (re)filled with the current values the first time an environment acts after a reset.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch

from common import E, STEP_BAND

MODELS = E / "models"
_REGISTERED: set[str] = set()


def _features(q0, q1, q2, h1, h2, h3, nxt, eye):
  n = q0.shape[0]
  s = torch.stack([q0, q0 - q1, q1 - q2, h1 - q0, h2 - q0, h3 - q0, nxt], dim=-1)  # (n, 16, 7)
  return torch.cat([s, eye.expand(n, 16, 16)], dim=-1).reshape(n * 16, 23)


class Grounder:
  """f: forward model (x -> next position change), g: inverse model (x' -> setpoint - position); callables on (N, 23)."""

  def __init__(self, f, g, device):
    self.f, self.g = f, g
    self.eye = torch.eye(16, device=device)

  @torch.no_grad()
  def ground(self, qh_enc, ch, sh_true, c_k, bias, lo, hi):
    """qh_enc (n,16,3): q_k, q_k-1, q_k-2 (encoder); ch (n,16,3): c_k-1, c_k-2, c_k-3 (policy, encoder units);
    sh_true (n,16,3): s_k-1, s_k-2, s_k-3 (sent, true units); c_k (n,16); bias (n,16); lo/hi (n,16) command limits.
    Returns (s_k true units, q*_k+1 true units, clipped mask)."""
    n = c_k.shape[0]
    q0, q1, q2 = qh_enc[..., 0], qh_enc[..., 1], qh_enc[..., 2]
    dq = self.f(_features(q0, q1, q2, ch[..., 0], ch[..., 1], ch[..., 2], c_k - q0, self.eye)).reshape(n, 16)
    q_star_true = q0 + dq - bias
    t0, t1, t2 = q0 - bias, q1 - bias, q2 - bias
    rel = self.g(_features(t0, t1, t2, sh_true[..., 0], sh_true[..., 1], sh_true[..., 2], q_star_true - t0, self.eye)).reshape(n, 16)
    s_enc = t0 + rel + bias
    s_clip = torch.minimum(torch.maximum(s_enc, lo), hi)
    return s_clip - bias, q_star_true, (s_clip - s_enc).abs() > 1e-6  # a clip that moves the setpoint (not float rounding at a limit)


def wrap_term(term, grounder: Grounder):
  """Instance-level wrap of a JointPositionDeltaAction-like term (process_actions / apply_actions / reset)."""
  robot = term._entity
  ids = term._target_ids
  n, dev = term._target.shape[0], term._target.device
  z = lambda: torch.zeros((n, 16, 3), device=dev)  # noqa: E731
  st = {"qh": z(), "ch": z(), "sh": z(), "s": torch.zeros((n, 16), device=dev), "s_prev": torch.zeros((n, 16), device=dev),
        "q_star": torch.zeros((n, 16), device=dev), "fresh": torch.ones(n, dtype=torch.bool, device=dev), "has_star": torch.zeros(n, dtype=torch.bool, device=dev),
        "stats": {"joint_steps": 0, "outside_band": 0, "clipped": 0, "ground_err_sum": torch.zeros(16, device=dev, dtype=torch.float64),
                  "ground_err_n": 0}}
  orig_process, orig_reset = term.process_actions, term.reset

  def bias():
    b = getattr(robot.data, "encoder_bias", None)
    return torch.zeros((n, 16), device=dev) if b is None else b[:, ids]

  def process_actions(actions):
    b = bias()
    q_enc = robot.data.joint_pos[:, ids] + b
    fr = st["fresh"]
    if bool(fr.any()):  # first action after a reset: histories = current position / current (reset) command
      c_prev = term._target[fr]
      st["qh"][fr] = q_enc[fr].unsqueeze(-1).expand(-1, -1, 3)
      st["ch"][fr] = c_prev.unsqueeze(-1).expand(-1, -1, 3)
      st["sh"][fr] = (c_prev - b[fr]).unsqueeze(-1).expand(-1, -1, 3)
      st["s"][fr] = c_prev - b[fr]
    else:
      pass
    live = ~fr
    if bool((live & st["has_star"]).any()):  # grounding error: did the joints reach q*_k (set at the previous step)?
      m = live & st["has_star"]
      err = (robot.data.joint_pos[:, ids][m] - st["q_star"][m]).abs()
      st["stats"]["ground_err_sum"] += err.sum(0).double()
      st["stats"]["ground_err_n"] += int(m.sum())
    # shift the position history (q_k newest) for environments that were not just filled
    st["qh"][live] = torch.cat([q_enc[live].unsqueeze(-1), st["qh"][live][..., :2]], dim=-1)
    orig_process(actions)  # term._target = c_k (the policy's command, observation unchanged)
    c_k = term._target
    lo, hi = term._joint_limits(slice(None))
    s_k, q_star, clipped = grounder.ground(st["qh"], st["ch"], st["sh"], c_k, b, lo, hi)
    st["s_prev"] = st["s"].clone()
    st["s"] = s_k
    st["q_star"] = q_star
    st["has_star"] = torch.ones_like(st["has_star"])
    st["ch"] = torch.cat([c_k.unsqueeze(-1), st["ch"][..., :2]], dim=-1)
    st["sh"] = torch.cat([s_k.unsqueeze(-1), st["sh"][..., :2]], dim=-1)
    st["fresh"] = torch.zeros_like(fr)
    S = st["stats"]
    S["joint_steps"] += n * 16
    S["outside_band"] += int(((s_k - st["s_prev"]).abs() > STEP_BAND + 1e-6).sum())
    S["clipped"] += int(clipped.sum())

  def apply_actions():
    if term.cfg.interpolate_decimation:
      alpha = (term._substep_counter + 1) / term._decimation
      target = (1.0 - alpha) * st["s_prev"] + alpha * st["s"]
      term._substep_counter += 1
    else:
      target = st["s"]
    robot.set_joint_position_target(target, joint_ids=ids)

  def reset(env_ids=None):
    orig_reset(env_ids)
    if env_ids is None:
      env_ids = slice(None)
    st["fresh"][env_ids] = True
    st["has_star"][env_ids] = False

  term.process_actions, term.apply_actions, term.reset = process_actions, apply_actions, reset
  term._twin_state = st
  return term


def model_grounder(f_real: str, g_sim: str, device) -> Grounder:
  import models as M

  f, g = M.load(f_real, device), M.load(g_sim, device)
  return Grounder(f, g, device)


def grounded_cfg(base_cfg, f_real: str, g_sim: str):
  """A subclass of the task's own action cfg whose ``build`` wraps the built term."""
  cls = type(base_cfg)
  ns = {"__annotations__": {"twin_f_real": str, "twin_g_sim": str}, "twin_f_real": f_real, "twin_g_sim": g_sim}

  def build(self, env):
    term = cls.build(self, env)
    return wrap_term(term, model_grounder(self.twin_f_real, self.twin_g_sim, term._target.device))

  ns["build"] = build
  G = dataclasses.dataclass(kw_only=True)(type(f"Grounded{cls.__name__}", (cls,), ns))
  kw = {f.name: getattr(base_cfg, f.name) for f in dataclasses.fields(base_cfg) if f.init}
  return G(**kw, twin_f_real=f_real, twin_g_sim=g_sim)


def register_eval_tasks(f_real: str | None = None) -> dict:
  """Grounded counterparts of the harness's two actuator tasks: {actuator: task id}."""
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, register_mjlab_task

  from in_hand_rotation_mjlab.estimation.sim import _import_tasks

  _import_tasks()
  f_real = f_real or str(MODELS / "f_real.pt")
  out = {}
  for act, base in (("effort", "Mjlab-Leap-C5HW-EFFORT"), ("default", "Mjlab-Leap-RetV1-A")):
    tid = f"RealTwin-G-{base}"
    if tid not in _REGISTERED:
      cfgs = []
      for play in (False, True):
        c = load_env_cfg(base, play=play)
        c.actions["joint_pos"] = grounded_cfg(c.actions["joint_pos"], f_real, str(MODELS / f"g_sim_{act}.pt"))
        cfgs.append(c)
      register_mjlab_task(task_id=tid, env_cfg=cfgs[0], play_env_cfg=cfgs[1], rl_cfg=load_rl_cfg(base))
      _REGISTERED.add(tid)
    out[act] = tid
  return out


def finetune_env_cfg(grounded: bool, play: bool = False):
  """PLAN 6: C5's training environment with the 350 mA-equivalent effort range (no utilisation penalty) and the penalty
  curriculum frozen at C5's final weights; grounded with g_sim effort if ``grounded``."""
  from in_hand_rotation_mjlab.grasp_rotation_v2.rollout import FINAL_CURRICULUM
  from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_c5_hw_v1.env_cfgs import deployed_effort_range
  from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_grasp_rotation_v2.env_cfgs import grv2_env_cfg

  cfg = grv2_env_cfg("C5", play=play)
  ev = cfg.events["dr_effort_limits"]
  ev.params["effort_limit"] = deployed_effort_range(tuple(ev.params["effort_limit"]))
  cfg.curriculum = {}
  for k, w in FINAL_CURRICULUM.items():
    cfg.rewards[k].weight = w
  if grounded:
    cfg.actions["joint_pos"] = grounded_cfg(cfg.actions["joint_pos"], str(MODELS / "f_real.pt"), str(MODELS / "g_sim_effort.pt"))
  return cfg


def register_finetune_tasks() -> dict:
  from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task

  from in_hand_rotation_mjlab.estimation.sim import _import_tasks

  _import_tasks()
  out = {}
  for tag, g in (("G", True), ("O", False)):
    tid = f"RealTwin-Finetune-{tag}"
    if tid not in _REGISTERED:
      rl = load_rl_cfg("Mjlab-Leap-GRV2-C5")
      rl.experiment_name = f"real_twin_C5s3_{tag}"
      register_mjlab_task(task_id=tid, env_cfg=finetune_env_cfg(g), play_env_cfg=finetune_env_cfg(g, play=True), rl_cfg=rl)
      _REGISTERED.add(tid)
    out[tag] = tid
  return out


def stats(term) -> dict:
  S = term._twin_state["stats"]
  js = max(S["joint_steps"], 1)
  ge = (S["ground_err_sum"] / max(S["ground_err_n"], 1)).cpu().numpy()
  return {"joint_steps": int(S["joint_steps"]), "outside_step_band_share": S["outside_band"] / js, "clipped_share": S["clipped"] / js,
          "grounding_error_mean_rad_per_joint": ge.tolist(), "grounding_error_mean_rad": float(ge.mean())}


def _path(p) -> str:
  return str(Path(p).resolve())
