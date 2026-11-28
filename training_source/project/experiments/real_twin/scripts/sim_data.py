#!/usr/bin/env python3
"""Real-twin, simulator data for f_sim and g_sim (PLAN.md section 1; simulation only).

C5 seeds 1-3 in setting K (actuator ``effort``, kit starts) and setting A (actuator ``default``), nominal preset,
1200 steps, with Gaussian noise on the policy's pre-squash output (standard deviation per environment
[0.1, 0.3, 1.0][i % 3]).  The harness's environment construction is reused unchanged (``c5_hw_v2`` ``setup`` /
``assignment``, ``grasp_rotation_v2.rollout.make_env``, ``hwlimit_study.evaluation.load_study_policy``).

Recorded per environment (first episode only is used downstream; ``end_step`` = the step at which it ended, -1 = never):
  Q[t]  true joint position before step t (t = 0..T; Q[t+1] is after step t)
  C[t]  the policy's command at step t (encoder units; what its observation reports)
  B     encoder bias at the start (true setpoint = C - B)
  QD[t] joint velocity before step t

    python experiments/real_twin/scripts/sim_data.py --make-items
    python experiments/real_twin/scripts/sim_data.py --items experiments/real_twin/items/sim_data.json   # worker(s)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from common import E, PROJECT, SIM_JOINTS, c5_checkpoint, load_module, sha

SIGMAS = (0.1, 0.3, 1.0)
STEPS = 1200


def make_items() -> list[dict]:
  items = []
  for setting in ("K", "A"):
    for pol in ("C5s1", "C5s2", "C5s3"):
      for seed, n in ((9701, 256), (9702, 64)):
        items.append({"key": f"simdata_{setting}_{pol}_s{seed}", "setting": setting, "policy": pol, "seed": seed, "num_envs": n,
                      "steps": STEPS})
  return items


def collect(it: dict, device: str) -> dict:
  import torch

  from in_hand_rotation_mjlab.grasp_rotation_v2 import rollout as R
  from in_hand_rotation_mjlab.hwlimit_study.evaluation import load_study_policy

  V2 = load_module("c5_hw_v2_eval_items", PROJECT / "experiments" / "c5_hw_v2" / "scripts" / "eval_items.py")
  setting, n, T, seed = it["setting"], it["num_envs"], it["steps"], it["seed"]
  act = "effort" if setting == "K" else "default"
  task = V2.ACTUATOR_TASK[act]
  ck = c5_checkpoint(it["policy"])
  with torch.no_grad():
    with V2.setup(act, setting):
      env, raw, agent_cfg = R.make_env(task, n, seed, device, preset="nominal", num_steps=T)
    assign = V2.assignment(setting, V2.SETTINGS.get(setting), n)
    if assign is not None:
      raw._gr2_assignment = torch.as_tensor(assign, dtype=torch.long, device=device)
    actor = load_study_policy(env, agent_cfg, ck, device)
    robot = raw.scene["robot"]
    term = raw.action_manager.get_term("joint_pos")
    assert tuple(robot.joint_names) == SIM_JOINTS, robot.joint_names
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    sigma = torch.as_tensor([SIGMAS[i % 3] for i in range(n)], device=device, dtype=torch.float32)
    env.reset()
    obs = env.get_observations()
    bias = getattr(robot.data, "encoder_bias", None)
    B = (bias.clone() if bias is not None else torch.zeros_like(robot.data.joint_pos)).float().cpu().numpy()
    Q = np.zeros((T + 1, n, 16), np.float32)
    QD = np.zeros((T + 1, n, 16), np.float32)
    C = np.zeros((T, n, 16), np.float32)
    Q[0] = robot.data.joint_pos.float().cpu().numpy()
    QD[0] = robot.data.joint_vel.float().cpu().numpy()
    end = torch.full((n,), -1, dtype=torch.long, device=device)
    for t in range(T):
      u = actor(obs)
      u = u + sigma[:, None] * torch.randn(u.shape, generator=gen, device=device)
      obs, _, dones, _ = env.step(u)
      C[t] = term._target.float().cpu().numpy()
      Q[t + 1] = robot.data.joint_pos.float().cpu().numpy()
      QD[t + 1] = robot.data.joint_vel.float().cpu().numpy()
      d = dones.bool()
      end = torch.where(d & (end < 0), torch.full_like(end, t), end)
    env.close()
  return {"Q": Q, "C": C, "B": B, "QD": QD, "end_step": end.cpu().numpy(), "sigma": sigma.cpu().numpy(),
          "joint_names": np.array(SIM_JOINTS), "dt": np.float32(raw.step_dt), "task": task, "checkpoint_sha256": sha(Path(ck))}


def run_items(path: str, device: str) -> None:
  out_dir = E / "data" / "sim"
  out_dir.mkdir(parents=True, exist_ok=True)
  (out_dir / ".claims").mkdir(exist_ok=True)
  for it in json.loads(Path(path).read_text()):
    f = out_dir / f"{it['key']}.npz"
    if f.exists():
      continue
    try:
      os.close(os.open(out_dir / ".claims" / it["key"], os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
      continue
    t0 = time.time()
    tr = collect(it, device)
    np.savez_compressed(f, **tr)
    meta = {"item": it, "task": tr["task"], "checkpoint_sha256": tr["checkpoint_sha256"], "host": os.uname().nodename,
            "seconds": round(time.time() - t0, 1), "ended_early": int((tr["end_step"] >= 0).sum())}
    (out_dir / f"{it['key']}.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"[{it['key']}] {meta['seconds']}s, episodes ended early: {meta['ended_early']}/{it['num_envs']}", flush=True)
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--make-items", action="store_true")
  ap.add_argument("--items")
  ap.add_argument("--device", default="cuda:0")
  a = ap.parse_args()
  if a.make_items:
    (E / "items").mkdir(exist_ok=True)
    (E / "items" / "sim_data.json").write_text(json.dumps(make_items(), indent=1) + "\n")
    print(len(make_items()), "items")
  if a.items:
    os.chdir(PROJECT)
    run_items(a.items, a.device)


if __name__ == "__main__":
  main()
