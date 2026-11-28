#!/usr/bin/env python3
"""Fast-fingers 2 evaluation worker (PLAN.md sections 2-3; EXPLORATORY; simulation only).

Harness unchanged: ``c5_hw_v1/scripts/eval_items.py`` ``rollout`` under ``c5_hw_v2/scripts/eval_items.py`` ``setup``.  The
fast simulator is the FastFingers2 task of the same actuator (``Mjlab-Leap-FastFingers2-EFFORT`` at K,
``Mjlab-Leap-FastFingers2-A`` otherwise).  The step is wrapped to record, after each env.step: encoder position (float16),
the policy's command, |q - c| per joint (float16), max |qd|, the policy-command step, the fingertip-cube contact flags
(index, middle, ring, thumb) and each finger's largest joint speed.

    python experiments/fast_fingers_2/scripts/eval_ff2.py --make-items       # items/eval.json (60 items)
    python experiments/fast_fingers_2/scripts/eval_ff2.py --items experiments/fast_fingers_2/items/eval.json   # worker(s)
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parents[1]
PROJECT = E.parents[1]
sys.path.insert(0, str(PROJECT / "experiments" / "real_twin" / "scripts"))
from common import C5, c5_checkpoint, load_module, sha  # noqa: E402

CONDITIONS = {"K": ("K", "effort", "nominal"), "A": ("A", "default", "nominal"),
              "heavy_slippery": ("A", "default", "heavy_slippery"), "high_delay": ("A", "default", "high_delay"),
              "obs_noise_x3": ("A", "default", "obs_noise_x3")}
STRESS = ("heavy_slippery", "high_delay", "obs_noise_x3")
FAST_TASK = {"effort": "Mjlab-Leap-FastFingers2-EFFORT", "default": "Mjlab-Leap-FastFingers2-A"}
POLICIES = ("C5s1", "C5s2", "C5s3", "C5-FAST", "C5s3-F", "C5s3-O")
SEED, NUM_ENVS, STEPS = 9961, 512, 1200
TRAINED = {"C5-FAST": ("fast_fingers2_C5_FAST", "*_c5fast_seed1", "model_3000.pt"),
           "C5s3-F": ("fast_fingers2_C5s3_F", "*_ft_seed1", "model_3999.pt"),
           "C5s3-O": ("real_twin_C5s3_O", "*_ft_seed1", "model_3999.pt")}


def checkpoint(pol: str) -> str:
  if pol in C5:
    return c5_checkpoint(pol)
  exp, run, f = TRAINED[pol]
  c = sorted(glob.glob(str(PROJECT / "logs" / "rsl_rl" / exp / run / f)))
  if len(c) != 1:
    raise FileNotFoundError(f"{pol}: {c}")
  return c[0]


def make_items() -> list[dict]:
  items = []
  for pol in POLICIES:  # frozen C5 first (Step 2 = their K cells)
    for sim in ("old", "fast"):
      for c in CONDITIONS:
        items.append({"key": f"{sim}_{c}_{pol}_s{SEED}", "sim": sim, "condition": c, "policy": pol, "seed": SEED,
                      "num_envs": NUM_ENVS, "steps": STEPS})
  items.sort(key=lambda x: (x["policy"] not in C5, x["condition"] != "K"))
  return items


@contextlib.contextmanager
def recording(store: dict):
  from in_hand_rotation_mjlab.grasp_rotation_v2 import rollout as R

  inner = R.make_env

  def make_env(task, *a, **k):
    env, raw, agent_cfg = inner(task, *a, **k)
    term = raw.action_manager.get_term("joint_pos")
    robot = raw.scene["robot"]
    sensor = raw.scene["fingertip_cube_contact"]
    ids = term._target_ids
    for key in ("q", "te", "qd", "cs", "tg", "found", "fspeed"):
      store[key] = []
    prev = {"c": None}
    step = env.step

    def recorded_step(actions):
      out = step(actions)
      b = getattr(robot.data, "encoder_bias", None)
      qe = robot.data.joint_pos[:, ids] + (0.0 if b is None else b[:, ids])
      c = term._target.detach()
      n = c.shape[0]
      store["q"].append(qe.half().cpu().numpy())
      store["tg"].append(c.float().cpu().numpy())
      store["te"].append((qe - c).abs().half().cpu().numpy())
      v = robot.data.joint_vel[:, ids].abs()
      store["qd"].append(v.max(dim=1).values.half().cpu().numpy())
      store["fspeed"].append(v.reshape(n, 4, 4).max(dim=2).values.half().cpu().numpy())
      store["found"].append((sensor.data.found > 0).reshape(n, -1)[:, :4].cpu().numpy())
      store["cs"].append(np.zeros(n, np.float16) if prev["c"] is None else (c - prev["c"]).abs().max(dim=1).values.half().cpu().numpy())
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

  from in_hand_rotation_mjlab.estimation.sim import _import_tasks

  _import_tasks()
  V2 = load_module("c5_hw_v2_eval_items", PROJECT / "experiments" / "c5_hw_v2" / "scripts" / "eval_items.py")
  V1 = V2.V1
  out_dir = E / "results" / "items"
  (out_dir / ".claims").mkdir(parents=True, exist_ok=True)
  (E / "data").mkdir(exist_ok=True)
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
    task = FAST_TASK[act] if it["sim"] == "fast" else V2.ACTUATOR_TASK[act]
    store: dict = {}
    with V2.setup(act, st), recording(store):
      tr = V1.rollout(task, ck, it["seed"], it["num_envs"], it["steps"], device, preset, V2.assignment(st, V2.SETTINGS.get(st), it["num_envs"]))
    tr["q"] = np.stack(store["q"])
    tr["target"] = np.stack(store["tg"]).astype(np.float32)
    tr["te"] = np.stack(store["te"])
    tr["qdmax"] = np.stack(store["qd"])
    tr["cmdstep"] = np.stack(store["cs"])
    tr["found"] = np.stack(store["found"])
    tr["fspeed"] = np.stack(store["fspeed"])
    store.clear()
    np.savez_compressed(E / "data" / f"{key}.npz", **tr)
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    summ = V1.summarise(tr)
    done.write_text(json.dumps({"item": it, "task": task, "checkpoint": str(Path(ck).relative_to(PROJECT)), "sha256": sha(Path(ck)), "setting": st,
                                "actuator": act, "preset": preset, "summary": summ, "host": os.uname().nodename,
                                "seconds": round(time.time() - t0, 1)}, indent=1) + "\n")
    print(f"[{key}] surv30 {summ['30s']['completed']:.3f} turns30 {summ['30s']['turns']:.3f} surv60 {summ['60s']['completed']:.3f} ({time.time() - t0:.0f}s)", flush=True)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--make-items", action="store_true")
  ap.add_argument("--items")
  ap.add_argument("--device", default="cuda:0")
  a = ap.parse_args()
  if a.make_items:
    its = make_items()
    (E / "items" / "eval.json").write_text(json.dumps(its, indent=1) + "\n")
    print(len(its), "items")
  if a.items:
    os.chdir(PROJECT)
    run_items(a.items, a.device)


if __name__ == "__main__":
  main()
