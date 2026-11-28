#!/usr/bin/env python3
"""Real-twin evaluation worker (PLAN.md sections 5-6; simulation only).

The harness is reused unchanged: ``c5_hw_v1/scripts/eval_items.py`` ``rollout`` under ``c5_hw_v2/scripts/eval_items.py``
``setup``.  The grounded simulator is the same task with its action term wrapped (``twin.register_eval_tasks``).  The
step is wrapped to record, per step t (after env.step): encoder position q_t+1, the policy's command c_t (``target``), the tracking
error |q_t+1 - c_t| per joint (float16), max |qd| and the policy-command step max |c_t - c_t-1|.

    python experiments/real_twin/scripts/eval_twin.py --make-items t2      # T2: C5 seeds 1-3, K, old vs grounded
    python experiments/real_twin/scripts/eval_twin.py --make-items t3      # T3: C5s3, C5s3-G, C5s3-O, 5 conditions x 2 sims
    python experiments/real_twin/scripts/eval_twin.py --items experiments/real_twin/items/t2.json   # worker(s)
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import time
from pathlib import Path

import numpy as np

from common import C5, E, PROJECT, c5_checkpoint, load_module, sha

CONDITIONS = {"K": ("K", "effort", "nominal"), "A": ("A", "default", "nominal"),
              "heavy_slippery": ("A", "default", "heavy_slippery"), "high_delay": ("A", "default", "high_delay"),
              "obs_noise_x3": ("A", "default", "obs_noise_x3")}
STRESS = ("heavy_slippery", "high_delay", "obs_noise_x3")
NUM_ENVS, STEPS = 256, 1200
T2_SEEDS, T3_SEEDS = (9801, 9802), (9901, 9902)
FINETUNED = {"C5s3-G": "real_twin_C5s3_G", "C5s3-O": "real_twin_C5s3_O"}


def checkpoint(pol: str) -> str:
  if pol in C5:
    return c5_checkpoint(pol)
  c = sorted(glob.glob(str(PROJECT / "logs" / "rsl_rl" / FINETUNED[pol] / "*_ft_seed1" / "model_3999.pt")))
  if len(c) != 1:
    raise FileNotFoundError(f"{pol}: {c}")
  return c[0]


def make_items(which: str) -> list[dict]:
  items = []
  if which == "t2":
    for sim in ("old", "grounded"):
      for pol in ("C5s1", "C5s2", "C5s3"):
        for s in T2_SEEDS:
          items.append({"key": f"t2_{sim}_K_{pol}_s{s}", "sim": sim, "condition": "K", "policy": pol, "seed": s, "num_envs": NUM_ENVS, "steps": STEPS})
  elif which == "t3":
    for pol in ("C5s3", "C5s3-G", "C5s3-O"):
      for sim in ("old", "grounded"):
        for c in CONDITIONS:
          for s in T3_SEEDS:
            items.append({"key": f"t3_{sim}_{c}_{pol}_s{s}", "sim": sim, "condition": c, "policy": pol, "seed": s, "num_envs": NUM_ENVS, "steps": STEPS})
  return items


@contextlib.contextmanager
def recording(store: dict):
  import torch

  from in_hand_rotation_mjlab.grasp_rotation_v2 import rollout as R

  inner = R.make_env

  def make_env(task, *a, **k):
    env, raw, agent_cfg = inner(task, *a, **k)
    term = raw.action_manager.get_term("joint_pos")
    robot = raw.scene["robot"]
    ids = term._target_ids
    store["term"] = term
    q, te, qd, cs, tg = [], [], [], [], []
    store.update(q=q, te=te, qd=qd, cs=cs, tg=tg)
    prev = {"c": None}
    step = env.step

    def recorded_step(actions):
      out = step(actions)
      b = getattr(robot.data, "encoder_bias", None)
      qe = robot.data.joint_pos[:, ids] + (0.0 if b is None else b[:, ids])
      c = term._target.detach()
      q.append(qe.float().cpu().numpy())
      tg.append(c.float().cpu().numpy())
      te.append((qe - c).abs().half().cpu().numpy())
      qd.append(robot.data.joint_vel[:, ids].abs().max(dim=1).values.half().cpu().numpy())
      cs.append(np.zeros(c.shape[0], np.float16) if prev["c"] is None else (c - prev["c"]).abs().max(dim=1).values.half().cpu().numpy())
      prev["c"] = c.clone()
      return out

    env.step = recorded_step
    return env, raw, agent_cfg

  R.make_env = make_env
  try:
    yield
  finally:
    R.make_env = inner


def run_items(path: str, device: str) -> None:
  import torch

  import twin as TW

  V2 = load_module("c5_hw_v2_eval_items", PROJECT / "experiments" / "c5_hw_v2" / "scripts" / "eval_items.py")
  V1 = V2.V1
  gtask = TW.register_eval_tasks()
  out_dir = E / "results" / "items"
  (out_dir / ".claims").mkdir(parents=True, exist_ok=True)
  (E / "data" / "eval").mkdir(parents=True, exist_ok=True)
  for it in json.loads(Path(path).read_text()):
    key = it["key"]
    done = out_dir / f"{key}.json"
    if done.exists():
      continue
    try:
      ck = checkpoint(it["policy"])
    except FileNotFoundError:
      continue
    try:
      os.close(os.open(out_dir / ".claims" / key, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
      continue
    t0 = time.time()
    st, act, preset = CONDITIONS[it["condition"]]
    task = gtask[act] if it["sim"] == "grounded" else V2.ACTUATOR_TASK[act]
    store: dict = {}
    with V2.setup(act, st), recording(store):
      tr = V1.rollout(task, ck, it["seed"], it["num_envs"], it["steps"], device, preset,
                      V2.assignment(st, V2.SETTINGS.get(st), it["num_envs"]))
    tr["q"] = np.stack(store["q"]).astype(np.float32)
    tr["target"] = np.stack(store["tg"]).astype(np.float32)
    tr["te"] = np.stack(store["te"])
    tr["qdmax"] = np.stack(store["qd"])
    tr["cmdstep"] = np.stack(store["cs"])
    gstats = TW.stats(store["term"]) if it["sim"] == "grounded" else None
    store.clear()
    np.savez_compressed(E / "data" / "eval" / f"{key}.npz", **tr)
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    summ = V1.summarise(tr)
    done.write_text(json.dumps({"item": it, "task": task, "checkpoint": str(Path(ck).relative_to(PROJECT)), "sha256": sha(Path(ck)),
                                "setting": st, "actuator": act, "preset": preset, "summary": summ, "grounding": gstats,
                                "host": os.uname().nodename, "seconds": round(time.time() - t0, 1)}, indent=1) + "\n")
    print(f"[{key}] surv30 {summ['30s']['completed']:.3f} turns30 {summ['30s']['turns']:.3f} surv60 {summ['60s']['completed']:.3f} "
          f"({time.time() - t0:.0f}s){'' if gstats is None else ' band-out %.3f clip %.3f gerr %.4f' % (gstats['outside_step_band_share'], gstats['clipped_share'], gstats['grounding_error_mean_rad'])}",
          flush=True)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--make-items", choices=("t2", "t3"))
  ap.add_argument("--items")
  ap.add_argument("--device", default="cuda:0")
  a = ap.parse_args()
  if a.make_items:
    (E / "items").mkdir(exist_ok=True)
    its = make_items(a.make_items)
    (E / "items" / f"{a.make_items}.json").write_text(json.dumps(its, indent=1) + "\n")
    print(len(its), "items")
  if a.items:
    os.chdir(PROJECT)
    run_items(a.items, a.device)


if __name__ == "__main__":
  main()
