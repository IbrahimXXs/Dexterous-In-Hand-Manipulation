#!/usr/bin/env python3
"""Fast-fingers, descriptive companions of F1 (PLAN.md 2.2 and figures 1-2).

    python experiments/fast_fingers/scripts/describe_fit.py tracking   # results/tracking.json: per-finger tracking-error
                                                                        # quantiles, current vs fitted motor at K (C5 s1+s3)
    python experiments/fast_fingers/scripts/describe_fit.py ffast      # results/ffast.json: a joint model fitted on the
                                                                        # fitted motor, 10-step error on 25 Nov (vs f_real, f_sim)

The fitted motor is the F1 selection (results/fit.json), registered here at run time as a temporary task whether or not
F1 passed (the permanent task variant exists only if F1 passed).  Same seed, policies and harness as fit stage 2.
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
RT = PROJECT / "experiments" / "real_twin"


def register(name: str, p: dict) -> str:
  from mjlab.tasks.registry import list_tasks, load_rl_cfg, register_mjlab_task

  from in_hand_rotation_mjlab.estimation.sim import _import_tasks
  from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_fast_fingers import variant_cfg

  _import_tasks()
  tid = f"FastFingers-describe-{name}"
  if tid not in list_tasks():
    p = {**p, "delay": tuple(p["delay"])}
    register_mjlab_task(task_id=tid, env_cfg=variant_cfg("Mjlab-Leap-C5HW-EFFORT", p), play_env_cfg=variant_cfg("Mjlab-Leap-C5HW-EFFORT", p, play=True),
                        rl_cfg=load_rl_cfg("Mjlab-Leap-C5HW-EFFORT"))
  return tid


def record_contact(task: str, policy: str, n: int, T: int, device: str) -> dict:
  """fit_motor.record_K plus the fingertip-cube contact flags (index, middle, ring, thumb) read before each step."""
  import torch

  from in_hand_rotation_mjlab.grasp_rotation_v2 import rollout as R
  from in_hand_rotation_mjlab.hwlimit_study.evaluation import load_study_policy

  V2 = F.load_module("c5_hw_v2_eval_items", PROJECT / "experiments" / "c5_hw_v2" / "scripts" / "eval_items.py")
  with torch.no_grad():
    with V2.setup("effort", "K"):
      env, raw, agent_cfg = R.make_env(task, n, F.SEED2, device, num_steps=T)
    raw._gr2_assignment = torch.as_tensor(V2.assignment("K", None, n), dtype=torch.long, device=device)
    actor = load_study_policy(env, agent_cfg, F.c5_checkpoint(policy), device)
    robot = raw.scene["robot"]
    term = raw.action_manager.get_term("joint_pos")
    sensor = raw.scene["fingertip_cube_contact"]
    q = np.zeros((T, n, 16), np.float32)
    cmd = np.zeros((T, n, 16), np.float32)
    found = np.zeros((T, n, 4), bool)
    alive = np.zeros((T, n), bool)
    env.reset()
    obs = env.get_observations()
    active = torch.ones(n, dtype=torch.bool, device=device)
    for t in range(T):
      q[t] = robot.data.joint_pos.cpu().numpy()
      found[t] = (sensor.data.found > 0).reshape(n, -1)[:, :4].cpu().numpy()
      obs, _, dones, _ = env.step(actor(obs))
      cmd[t] = term._target.cpu().numpy()
      alive[t] = active.cpu().numpy()
      active &= ~dones.bool()
    env.close()
  return {"q": q, "cmd": cmd, "alive": alive, "found": found}


def cmd_tracking(device: str) -> None:
  fit = json.loads((E / "results" / "fit.json").read_text())
  qs = np.linspace(0, 100, 101)
  out = {"label": "descriptive: tracking-error quantiles per finger, C5 seeds 1 and 3 at K, 256 envs x 600 steps each, seed 9601",
         "percentiles": qs.tolist(), "real_source": "real_twin/results/twin.json tracking_quantiles (C5 s1+s3 logs, held, from step 10)"}
  real = json.loads((RT / "results" / "twin.json").read_text())["tracking_quantiles"]
  for name, p in (("current", F.CURRENT), ("fitted", fit["selected_params"])):
    tid = register(name, p)
    recs = [record_contact(tid, pol, 256, 600, device) for pol in ("C5s1", "C5s3")]
    out[name], out[f"{name}_contact_split"] = {}, {}
    for fi, f in enumerate(F.FINGERS):
      vals, con, fre = [], [], []
      for r in recs:
        q, c, al = r["q"].astype(np.float64), r["cmd"].astype(np.float64), r["alive"]
        e = np.abs(c[:-1] - q[1:])[:, :, 4 * fi:4 * fi + 4]  # index k-1: |c_k-1 - q_k|
        m = al[1:] & (np.arange(1, q.shape[0])[:, None] >= 10)
        tip = r["found"][1:, :, fi]  # fingertip contact at step k (read with q_k)
        vals.append(e[m].ravel())
        con.append(e[m & tip].ravel())
        fre.append(e[m & ~tip].ravel())
      out[name][f] = np.percentile(np.concatenate(vals), qs).tolist()
      cc, ff = np.concatenate(con), np.concatenate(fre)
      out[f"{name}_contact_split"][f] = {"share_steps_in_contact": float(cc.size / (cc.size + ff.size)),
                                         "median_in_contact": float(np.median(cc)) if cc.size else None,
                                         "median_free": float(np.median(ff)) if ff.size else None}
  out["real"] = {f: real[f]["real"] for f in F.FINGERS}
  (E / "results" / "tracking.json").write_text(json.dumps(out) + "\n")
  print({n: {f: round(out[n][f][50], 4) for f in F.FINGERS} for n in ("real", "current", "fitted")})
  print(json.dumps({k: out[k] for k in ("current_contact_split", "fitted_contact_split")}, indent=1))


def cmd_ffast(device: str) -> None:
  """real_twin's sim-data recipe (C5 seeds 1-3, K, noise 0.1/0.3, 256 envs, seed 9701; validation 64 envs, seed 9702) on the
  fitted motor; real_twin's model and fitting code unchanged; 10-step error on the held-out 25 Nov runs."""
  import torch

  sys.path.insert(0, str(RT / "scripts"))
  import gap as GP
  import models as M
  import real_data as RD
  import sim_data as SD

  fit = json.loads((E / "results" / "fit.json").read_text())
  tid = register("fitted", fit["selected_params"])
  V2 = F.load_module("c5_hw_v2_eval_items", PROJECT / "experiments" / "c5_hw_v2" / "scripts" / "eval_items.py")
  orig = dict(V2.ACTUATOR_TASK)
  V2.ACTUATOR_TASK["effort"] = tid  # sim_data.collect takes the K task from this map
  ddir = E / "data" / "ffast"
  ddir.mkdir(parents=True, exist_ok=True)
  sys.modules["c5_hw_v2_eval_items"] = V2
  try:
    for pol in ("C5s1", "C5s2", "C5s3"):
      for seed, n in ((9701, 256), (9702, 64)):
        f = ddir / f"simdata_K_{pol}_s{seed}.npz"
        if not f.exists():
          SD.load_module = lambda name, path: V2  # reuse the patched module inside collect
          tr = SD.collect({"setting": "K", "policy": pol, "seed": seed, "num_envs": n, "steps": SD.STEPS}, device)
          assert tr["task"] == tid, tr["task"]
          np.savez_compressed(f, **tr)
  finally:
    V2.ACTUATOR_TASK.update(orig)
  GP.SIM = ddir
  Xs, ys = GP.sim_samples("K", 9701, (0.1, 0.3), inverse=False)
  Xv, yv = GP.sim_samples("K", 9702, (0.1, 0.3), inverse=False)
  torch.set_num_threads(8)
  m, info = M.fit(Xs, ys, Xv, yv, per_finger=False, device=device)
  (E / "models").mkdir(exist_ok=True)
  M.save(m, E / "models" / "f_fast.pt", {"fit": {k: v for k, v in info["shared"].items() if k != "val_mse_curve"}, "task": "fitted motor (results/fit.json)"})
  runs = RD.load_runs()
  test = [r for r in runs if r["log"] in RD.split(runs)["test"]]
  out = {"label": "descriptive (PLAN.md 2.2): joint model fitted on the fitted motor, held-out 25 Nov session", "models": {}}
  for name, mdl in (("f_fast", m), ("f_real", M.load(RT / "models" / "f_real.pt")), ("f_sim", M.load(RT / "models" / "f_sim.pt"))):
    errs = [GP.run_errors(mdl, r) for r in test]
    out["models"][name] = {"mae_1_step": GP.pooled([e["e1"] for e in errs]), "mae_10_step": GP.pooled([e["e10"] for e in errs])}
  (E / "results" / "ffast.json").write_text(json.dumps(out, indent=1) + "\n")
  print(json.dumps(out["models"], indent=1))


if __name__ == "__main__":
  os.chdir(PROJECT)
  dev = os.environ.get("FF_DEVICE", "cuda:0")
  {"tracking": lambda: cmd_tracking(dev), "ffast": lambda: cmd_ffast(dev)}[sys.argv[1]]()
