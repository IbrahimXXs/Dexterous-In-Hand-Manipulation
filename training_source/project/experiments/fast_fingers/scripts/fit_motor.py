#!/usr/bin/env python3
"""Fast-fingers Step 1 (PLAN.md section 2): fit the hand's motor.  F1 test.

    python experiments/fast_fingers/scripts/fit_motor.py stage1   # free air, all 480 points  -> results/fit_stage1.json
    python experiments/fast_fingers/scripts/fit_motor.py stage2   # with the cube, top 8 + current -> results/fit_stage2.json
    python experiments/fast_fingers/scripts/fit_motor.py select   # F1 -> results/fit.{json,md}; fitted_motor.json if F1 passes

Stage 1 replays the 17 Nov function test's stage-6 commands (c5_hw_v2/scripts/response_fit.py ``functest_hw`` and the
replay of its ``functest_sim``) with the cube 0.5 m below the hand, one environment per grid point (Kp and Kd written to
the actuators, damping / armature / friction-loss fields and the delay written per environment, at the randomisation
means).  Stage 2 runs frozen C5 seeds 1 and 3 at setting K in a task built with ``leap_right_fast_fingers.motor`` for each
point (all of the task's randomisation), and scores lag with the audit's ``lag_position`` and tracking per finger.
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parents[1]
PROJECT = E.parents[1]
ROOT = PROJECT.parents[1]
sys.path.insert(0, str(PROJECT / "experiments" / "real_twin" / "scripts"))
from common import c5_checkpoint, load_module, sha  # noqa: E402  (real_twin's helpers)

KIT = ROOT / "LEAP_Hand_RL_Deploy_Kit"
SIM_JOINTS = ("if_mcp", "if_rot", "if_pip", "if_dip", "mf_mcp", "mf_rot", "mf_pip", "mf_dip",
              "rf_mcp", "rf_rot", "rf_pip", "rf_dip", "th_cmc", "th_axl", "th_mcp", "th_ipl")
FINGERS = ("index", "middle", "ring", "thumb")
GRID = {"kp": ("sysid", "measured"), "kd_scale": (0.0, 0.1, 0.25, 0.5, 1.0), "b_scale": (0.25, 1.0), "arm_scale": (0.5, 1.0),
        "delay": ((0, 2), (0, 5), (5, 15)), "interp": (True, False), "fric_scale": (0.5, 1.0)}
CURRENT = {"kp": "sysid", "kd_scale": 1.0, "b_scale": 1.0, "arm_scale": 1.0, "delay": (5, 15), "interp": True, "fric_scale": 1.0}
TOP = 8
LAG_HW_K = 0.079  # s, PLAN 2.2 (audit lag_summary C5 per-joint median, median over joints 78.75 ms)
TRACK_REAL = {"index": 0.0169, "middle": 0.0259, "ring": 0.0257, "thumb": 0.0311}  # PLAN 2.2 (real_twin twin.json)
SEED1, SEED2 = 8401, 9601
DAMPING_DEFAULT, DAMP_MEAN, ARM_MEAN, FRIC_MEAN = 0.03, 1.1, 1.0, 1.15  # XML default b; means of the DR scale ranges


def audit():
  return load_module("audit_hardware_logs", KIT / "kit" / "audit_hardware_logs.py")


def rf():
  return load_module("c5_hw_v2_response_fit", PROJECT / "experiments" / "c5_hw_v2" / "scripts" / "response_fit.py")


def points() -> list[dict]:
  keys = list(GRID)
  return [dict(zip(keys, v)) for v in itertools.product(*GRID.values())]


def key(p: dict) -> str:
  return (f"kp-{p['kp']}_kd{p['kd_scale']}_b{p['b_scale']}_a{p['arm_scale']}_d{p['delay'][0]}-{p['delay'][1]}_"
          f"i{int(p['interp'])}_f{p['fric_scale']}")


def mid_lag(d) -> int:
  return (d[0] + d[1]) // 2 + (d[0] + d[1]) % 2


# ------------------------------------------------------------------------------------------- stage 1 (free air)
def stage1_run(pts: list[dict], interp: bool, hw: dict, A, device: str) -> dict:
  import torch

  from in_hand_rotation_mjlab.grasp_rotation_v2 import rollout as R
  from in_hand_rotation_mjlab.robots.leap_hand import leap_right_constants as LC
  from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_fast_fingers.motor import MEASURED_SLOPE_MA_PER_RAD, TORQUE_PER_AMP_NM

  n = len(pts)
  cmd_hw = hw["cmd"]
  T = len(cmd_hw)
  env, raw, _ = R.make_env("Mjlab-Leap-C5HW-EFFORT", n, SEED1, device, num_steps=T + 25, terminations_off=tuple(rf().raw_terms()))
  robot, cube = raw.scene["robot"], raw.scene["cube"]
  term = raw.action_manager.get_term("joint_pos")
  term.cfg.interpolate_decimation = bool(interp)
  assert tuple(robot.joint_names) == SIM_JOINTS
  targets = {"x": None}

  def process_actions(actions):
    term._raw_actions[:] = actions
    term._prev_target[:] = term._target
    term._substep_counter = 0
    term._target = targets["x"].clone()
    term._processed_actions = term._target

  term.process_actions = process_actions
  env.reset()
  # per-environment motor (after the reset events, which do not run again: terminations off, long episode)
  m = raw.sim.model
  vadr = robot.indexing.joint_v_adr
  for a in robot.actuators:
    base = a.base_actuator
    (jn,) = [nm for nm in base.target_names] if hasattr(base, "target_names") else [None]
    j = SIM_JOINTS.index(jn)
    kp0 = LC._scaled(LC._base_stiffness_for_joint(jn), LC.LEAP_STIFFNESS_SCALE_BY_JOINT, jn)
    kd0 = LC._scaled(LC._base_damping_for_joint(jn), LC.LEAP_DAMPING_SCALE_BY_JOINT, jn)
    fr0 = LC._scaled(LC.LEAP_NOMINAL_FRICTIONLOSS_NM, LC.LEAP_FRICTION_SCALE_BY_JOINT, jn)
    kp = torch.tensor([MEASURED_SLOPE_MA_PER_RAD[jn] / 1000 * TORQUE_PER_AMP_NM if p["kp"] == "measured" else kp0 for p in pts], device=device)
    base.stiffness[:, 0] = kp
    base.damping[:, 0] = torch.tensor([kd0 * p["kd_scale"] for p in pts], device=device)
    d = int(vadr[j])
    m.dof_damping[:, d] = torch.tensor([DAMPING_DEFAULT * DAMP_MEAN * p["b_scale"] for p in pts], device=device)
    m.dof_armature[:, d] = torch.tensor([LC.LEAP_REFLECTED_ARMATURE * ARM_MEAN * p["arm_scale"] for p in pts], device=device)
    m.dof_frictionloss[:, d] = torch.tensor([fr0 * FRIC_MEAN * p["fric_scale"] for p in pts], device=device)
    a.set_lags(torch.tensor([mid_lag(p["delay"]) for p in pts], device=device, dtype=torch.long))
  far = cube.data.root_link_pose_w.clone()
  far[:, 2] -= 0.5  # cube 0.5 m below the hand: free air
  cube.write_root_link_pose_to_sim(far)
  cube.write_root_link_velocity_to_sim(torch.zeros((n, 6), device=device))
  cmd_srv = torch.as_tensor(cmd_hw[:, A.HW_TO_SERVER], dtype=torch.float32, device=device)
  q0 = cmd_srv[0].expand(n, -1).clone()
  robot.write_joint_state_to_sim(q0, torch.zeros_like(q0))
  targets["x"] = q0
  zero = torch.zeros((n, 16), device=device)
  for _ in range(20):
    env.step(zero)
  qs = np.zeros((T, n, 16))
  for k in range(T):
    targets["x"] = cmd_srv[k].expand(n, -1).clone()
    env.step(zero)
    qs[k] = robot.data.joint_pos.cpu().numpy()
  env.close()
  dt = float(raw.step_dt)
  t = np.arange(T) * dt
  keep = t >= 1.0
  q_hw = qs[..., A.SERVER_TO_HW]
  out = {}
  for i, p in enumerate(pts):
    lag = {nm: float(A.lag_position(t + dt, q_hw[:, i, j], t, cmd_hw[:, j], keep)[0]) for j, nm in enumerate(A.HW_JOINTS)}
    err = float(sum(abs(lag[nm] - hw["lag"][nm]) for nm in A.HW_JOINTS))
    out[key(p)] = {"params": p, "lag_s": lag, "median_lag_s": float(np.median(list(lag.values()))), "sum_abs_lag_err_s": err}
  return out


def cmd_stage1(device: str) -> None:
  A = audit()
  hw = rf().functest_hw(A)
  pts = points()
  res = {"label": "PRE-REGISTERED F1 stage 1 (PLAN.md 2.3): free-air replay of functest_20261117_094855 stage 6",
         "hardware_lag_s": hw["lag"], "hardware_median_lag_s": float(np.median(list(hw["lag"].values()))), "points": {}}
  for interp in (True, False):
    sub = [p for p in pts if p["interp"] == interp]
    t0 = time.time()
    res["points"].update(stage1_run(sub, interp, hw, A, device))
    print(f"interp={interp}: {len(sub)} points in {time.time() - t0:.0f}s", flush=True)
  cur = stage1_run([CURRENT], True, hw, A, device)
  res["current"] = next(iter(cur.values()))
  ranked = sorted(res["points"], key=lambda k: res["points"][k]["sum_abs_lag_err_s"])
  res["ranking"] = ranked
  res["top"] = ranked[:TOP]
  (E / "results").mkdir(exist_ok=True)
  (E / "results" / "fit_stage1.json").write_text(json.dumps(res, indent=1) + "\n")
  print("current median lag %.3f s, sum err %.2f" % (res["current"]["median_lag_s"], res["current"]["sum_abs_lag_err_s"]))
  for k in ranked[:TOP]:
    print(k, "median %.3f s, sum err %.2f" % (res["points"][k]["median_lag_s"], res["points"][k]["sum_abs_lag_err_s"]))


# ------------------------------------------------------------------------------------------- stage 2 (with the cube)
def record_K(task: str, policy: str, n: int, T: int, device: str) -> dict:
  import torch

  from in_hand_rotation_mjlab.grasp_rotation_v2 import rollout as R
  from in_hand_rotation_mjlab.hwlimit_study.evaluation import load_study_policy

  V2 = load_module("c5_hw_v2_eval_items", PROJECT / "experiments" / "c5_hw_v2" / "scripts" / "eval_items.py")
  with torch.no_grad():
    with V2.setup("effort", "K"):
      env, raw, agent_cfg = R.make_env(task, n, SEED2, device, num_steps=T)
    raw._gr2_assignment = torch.as_tensor(V2.assignment("K", None, n), dtype=torch.long, device=device)
    actor = load_study_policy(env, agent_cfg, c5_checkpoint(policy), device)
    robot = raw.scene["robot"]
    term = raw.action_manager.get_term("joint_pos")
    q = np.zeros((T, n, 16), np.float32)
    cmd = np.zeros((T, n, 16), np.float32)
    alive = np.zeros((T, n), bool)
    env.reset()
    obs = env.get_observations()
    active = torch.ones(n, dtype=torch.bool, device=device)
    for t in range(T):
      q[t] = robot.data.joint_pos.cpu().numpy()  # read before the step (hardware q_hw[k])
      obs, _, dones, _ = env.step(actor(obs))
      cmd[t] = term._target.cpu().numpy()  # target applied during step t (hardware command_hw[k])
      alive[t] = active.cpu().numpy()
      active &= ~dones.bool()
    env.close()
  return {"q": q, "cmd": cmd, "alive": alive, "dt": float(raw.step_dt)}


def k_metrics(recs: list[dict], A) -> dict:
  """Lag per joint (audit estimator on up to 32 environments alive throughout, median over envs) and tracking per finger
  (median |c_k-1 - q_k| from step 10 while alive, the 4 joints pooled, both policies pooled)."""
  lag = {nm: [] for nm in SIM_JOINTS}
  te = {f: [] for f in FINGERS}
  for r in recs:
    q, c, al, dt = r["q"].astype(np.float64), r["cmd"].astype(np.float64), r["alive"], r["dt"]
    T, n, _ = q.shape
    t = np.arange(T) * dt
    envs = [i for i in range(n) if al[:, i].all()][:32]
    for j, nm in enumerate(SIM_JOINTS):
      for i in envs:
        lag[nm].append(A.lag_position(t, q[:, i, j], t, c[:, i, j], np.ones(T, bool))[0])
    e = np.abs(c[:-1] - q[1:])  # index k-1: |c_k-1 - q_k|
    m = al[1:] & (np.arange(1, T)[:, None] >= 10)
    for fi, f in enumerate(FINGERS):
      te[f].append(e[:, :, 4 * fi:4 * fi + 4][m].ravel())
  lag_j = {nm: float(np.nanmedian(v)) for nm, v in lag.items()}
  trk = {f: float(np.median(np.concatenate(v))) for f, v in te.items()}
  lag_K = float(np.median(list(lag_j.values())))
  D = abs(np.log(lag_K / LAG_HW_K)) + float(np.mean([abs(np.log(trk[f] / TRACK_REAL[f])) for f in FINGERS]))
  return {"lag_s": lag_j, "lag_K_s": lag_K, "tracking_rad": trk, "D": D}


def cmd_stage2(device: str) -> None:
  from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task

  from in_hand_rotation_mjlab.estimation.sim import _import_tasks
  from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_fast_fingers import variant_cfg

  _import_tasks()
  A = audit()
  s1 = json.loads((E / "results" / "fit_stage1.json").read_text())
  cand = {k: s1["points"][k]["params"] for k in s1["top"]}
  cand["current"] = CURRENT
  out_f = E / "results" / "fit_stage2.json"
  res = json.loads(out_f.read_text()) if out_f.exists() else {"label": "PRE-REGISTERED F1 stage 2 (PLAN.md 2.3): frozen C5 seeds 1 and 3 at K, 256 envs x 600 steps, seed 9601", "points": {}}
  for i, (k, p) in enumerate(cand.items()):
    if k in res["points"]:
      continue
    p = {**p, "delay": tuple(p["delay"])}
    tid = f"FastFingers-fit-{i}"
    register_mjlab_task(task_id=tid, env_cfg=variant_cfg("Mjlab-Leap-C5HW-EFFORT", p), play_env_cfg=variant_cfg("Mjlab-Leap-C5HW-EFFORT", p, play=True),
                        rl_cfg=load_rl_cfg("Mjlab-Leap-C5HW-EFFORT"))
    t0 = time.time()
    recs = [record_K(tid, pol, 256, 600, device) for pol in ("C5s1", "C5s3")]
    met = k_metrics(recs, A)
    res["points"][k] = {"params": p, **met, "alive_frac_end": float(np.mean([r["alive"][-1].mean() for r in recs])), "seconds": round(time.time() - t0, 1)}
    out_f.write_text(json.dumps(res, indent=1) + "\n")
    print(f"[{k}] lag_K {met['lag_K_s'] * 1000:.0f} ms, tracking {', '.join(f'{f} {v:.4f}' for f, v in met['tracking_rad'].items())}, D {met['D']:.3f} "
          f"({time.time() - t0:.0f}s)", flush=True)


def cmd_select() -> None:
  s1 = json.loads((E / "results" / "fit_stage1.json").read_text())
  s2 = json.loads((E / "results" / "fit_stage2.json").read_text())
  pts = {k: v for k, v in s2["points"].items() if k != "current"}
  best = min(pts, key=lambda k: pts[k]["D"])
  b = pts[best]
  lag_ok = bool(0.7 * LAG_HW_K <= b["lag_K_s"] <= 1.3 * LAG_HW_K)
  trk_ok = {f: bool(0.7 * TRACK_REAL[f] <= b["tracking_rad"][f] <= 1.3 * TRACK_REAL[f]) for f in FINGERS}
  F1 = bool(lag_ok and all(trk_ok.values()))
  res = {"label": "PRE-REGISTERED F1 (PLAN.md section 2)", "selected": best, "selected_params": b["params"],
         "selected_metrics": {k: b[k] for k in ("lag_s", "lag_K_s", "tracking_rad", "D", "alive_frac_end")},
         "selected_free_air": s1["points"][best], "current": s2["points"]["current"], "current_free_air": s1["current"],
         "targets": {"lag_K_s": LAG_HW_K, "tracking_rad": TRACK_REAL, "free_air_median_lag_s": s1["hardware_median_lag_s"]},
         "criteria": {"lag_within_30pct": lag_ok, "tracking_within_30pct": trk_ok, "F1_pass": F1},
         "stage2": {k: {kk: v[kk] for kk in ("lag_K_s", "tracking_rad", "D")} for k, v in s2["points"].items()}}
  (E / "results" / "fit.json").write_text(json.dumps(res, indent=1) + "\n")
  pkg = PROJECT / "src" / "in_hand_rotation_mjlab" / "tasks" / "hand_cube" / "config" / "leap_right_fast_fingers" / "fitted_motor.json"
  if F1:
    pkg.write_text(json.dumps({"source": "experiments/fast_fingers/results/fit.json (F1 passed)", "selected": best, "params": b["params"]}, indent=1) + "\n")
  write_md(res, s1)
  print((E / "results" / "fit.md").read_text())


def write_md(r: dict, s1: dict) -> None:
  c, sm, cu = r["criteria"], r["selected_metrics"], r["current"]
  L = ["# Fast-fingers Step 1 (F1): motor fit", "", "Generated by `scripts/fit_motor.py select`. **PRE-REGISTERED (PLAN.md section 2).**", "",
       "## Stage 1: free air (17 Nov function test, stage 6), all 480 points", "",
       f"Hardware free-air lag: median **{1000 * s1['hardware_median_lag_s']:.0f} ms**. Current simulator: median {1000 * s1['current']['median_lag_s']:.0f} ms "
       f"(sum of per-joint errors {s1['current']['sum_abs_lag_err_s']:.2f} s).", "",
       "| Rank | Point | Free-air median lag (ms) | Σ\\|lag error\\| (s) |", "|---|---|---|---|"]
  for i, k in enumerate(s1["top"]):
    L.append(f"| {i + 1} | `{k}` | {1000 * s1['points'][k]['median_lag_s']:.0f} | {s1['points'][k]['sum_abs_lag_err_s']:.2f} |")
  L += ["", "## Stage 2: frozen C5 seeds 1 and 3 at setting K (with the cube)", "",
        "| Point | Lag (median over joints, ms) | Index | Middle | Ring | Thumb | D |", "|---|---|---|---|---|---|---|",
        f"| **hand** | **79** | **{TRACK_REAL['index']:.4f}** | **{TRACK_REAL['middle']:.4f}** | **{TRACK_REAL['ring']:.4f}** | **{TRACK_REAL['thumb']:.4f}** | |"]
  for k, v in r["stage2"].items():
    L.append(f"| `{k}`{' (selected)' if k == r['selected'] else ''} | {1000 * v['lag_K_s']:.0f} | " + " | ".join(f"{v['tracking_rad'][f]:.4f}" for f in FINGERS) + f" | {v['D']:.3f} |")
  L += ["", f"Selected: `{r['selected']}`. Lag {1000 * sm['lag_K_s']:.0f} ms (band 55–103): {'✓' if c['lag_within_30pct'] else '✗'}. "
        "Tracking within ±30% per finger: " + ", ".join(f"{f} {'✓' if ok else '✗'}" for f, ok in c["tracking_within_30pct"].items()) + ".", "",
        f"**F1: {'PASS' if c['F1_pass'] else 'FAIL'}.** Current simulator for reference: lag {1000 * cu['lag_K_s']:.0f} ms, tracking "
        + ", ".join(f"{f} {cu['tracking_rad'][f]:.4f}" for f in FINGERS) + "."]
  (E / "results" / "fit.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
  os.chdir(PROJECT)
  dev = os.environ.get("FF_DEVICE", "cuda:0")
  {"stage1": lambda: cmd_stage1(dev), "stage2": lambda: cmd_stage2(dev), "select": cmd_select}[sys.argv[1]]()
