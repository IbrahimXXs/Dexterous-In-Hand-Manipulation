#!/usr/bin/env python3
"""Real-twin Step 4 (PLAN.md section 6): C5s3 vs C5s3-G (fine-tuned in the grounded simulator) vs C5s3-O (fine-tuned
in the old simulator), evaluated in both simulators, 5 conditions.  T3 test.

    python experiments/real_twin/scripts/analyse_sim.py     # results/sim.{json,md}
"""

from __future__ import annotations

import json
import re

import numpy as np

from analyse_twin import sim_events
from pathlib import Path

from common import E, PROJECT, boot_rng, load_module
from eval_twin import CONDITIONS, STRESS, T3_SEEDS

POLS = ("C5s3", "C5s3-G", "C5s3-O")
SIMS = ("old", "grounded")
NBOOT = 10000
MIN_HELD_S = 20.0


def cell(sim: str, cond: str, pol: str, PT, V1, G) -> list[dict]:
  parts = []
  for s in T3_SEEDS:
    d = np.load(E / "data" / "eval" / f"t3_{sim}_{cond}_{pol}_s{s}.npz")
    tr = {k: d[k] for k in d.files}
    pe = PT.per_env(tr, V1, G)
    ev, ex = sim_events(tr)
    pe["guard_ev"], pe["guard_ex"] = ev, ex
    parts.append(pe)
  return parts


def boot(parts, key, rng):
  """NBOOT resamples of environments within each evaluation seed; mean over the seeds."""
  return np.mean([np.asarray(x[key])[rng.integers(0, len(x[key]), (NBOOT, len(x[key])))].mean(1) for x in parts], axis=0)


def summarise(parts, rng_key) -> dict:
  out = {}
  for k, name in (("turns30", "turns_per_30s"), ("surv30", "survival_30s"), ("surv60", "survival_60s"), ("jam60", "jam_proxy")):
    v = float(np.mean([np.mean(x[k]) for x in parts]))
    b = boot(parts, k, boot_rng(*rng_key, k))
    out[name], out[f"{name}_ci95"] = v, [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
  g = [y for x in parts for y in x["gait"] if y["held_s"] >= MIN_HELD_S and y["status"] == "ok"]
  out["qturns_per_cycle"] = float(sum(y["qturns"] for y in g) / sum(y["cycles"] for y in g)) if g else float("nan")
  out["rhythm_hz"] = float(np.median([y["rhythm_hz"] for y in g])) if g else float("nan")
  out["n_held_20s"] = len(g)
  out["cmd_change_rad_per_step"] = float(sum(x["dcmd_sum"] for x in parts) / sum(x["dcmd_n"] for x in parts))
  ev = np.concatenate([x["guard_ev"] for x in parts])
  ex = np.concatenate([x["guard_ex"] for x in parts])
  out["guard_like_per_min"] = float(ev.sum() / ex.sum())
  return out


def diff_ci(pa, pb, key, rng_key) -> list[float]:
  a = boot(pa, key, boot_rng(*rng_key, "a"))
  b = boot(pb, key, boot_rng(*rng_key, "b"))
  d = a - b
  return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def curve(log: Path, lo: int, hi: int) -> dict:
  it, rew, yaw, eplen = None, [], [], []
  for line in log.read_text(errors="replace").splitlines():
    m = re.search(r"Learning iteration (\d+)/", line)
    if m:
      it = int(m.group(1))
    elif it is not None and lo <= it <= hi:
      if "Mean reward:" in line:
        rew.append(float(line.split()[-1]))
      elif "genuine_yaw_rate" in line:
        yaw.append(float(line.split()[-1]))
      elif "Mean episode length:" in line:
        eplen.append(float(line.split()[-1]))
  return {"updates": [lo, hi], "mean_reward": float(np.mean(rew)), "genuine_yaw_rate": float(np.mean(yaw)), "episode_length": float(np.mean(eplen))}


def main() -> None:
  V2 = load_module("c5_hw_v2_eval_items", PROJECT / "experiments" / "c5_hw_v2" / "scripts" / "eval_items.py")
  V1 = V2.V1
  G = load_module("gait", PROJECT / "experiments" / "gait_efficiency" / "scripts" / "gait.py")
  PT = load_module("pt_student_eval_items", PROJECT / "experiments" / "pt_student" / "scripts" / "eval_items.py")
  ft = {p: json.loads((PROJECT / "experiments" / "real_twin" / "results" / "items" / f"t3_old_K_{p}_s{T3_SEEDS[0]}.json").read_text())
        for p in POLS}
  out = {"label": "PRE-REGISTERED T3 (PLAN.md section 6); C5s3-G and C5s3-O are ONE PPO seed each (1000 updates from C5s3 model_3000); "
                  "T2 failed, so the grounded simulator is not a validated model of the real hand",
         "checkpoints": {p: {"path": ft[p]["checkpoint"], "sha256": ft[p]["sha256"]} for p in POLS}, "cells": {}, "criteria": {}}
  P = {}
  for sim in SIMS:
    for c in CONDITIONS:
      for p in POLS:
        P[(sim, c, p)] = cell(sim, c, p, PT, V1, G)
        out["cells"][f"{sim}/{c}/{p}"] = summarise(P[(sim, c, p)], ("T3", sim, c, p))
  for sim in SIMS:
    for p in POLS:
      out["cells"][f"{sim}/stress/{p}"] = {"survival_60s": float(np.mean([out["cells"][f"{sim}/{c}/{p}"]["survival_60s"] for c in STRESS]))}
  C = out["cells"]

  def comp(a, b, sim):
    x, y = C[f"{sim}/K/{a}"], C[f"{sim}/K/{b}"]
    return {"survival_60s_diff": x["survival_60s"] - y["survival_60s"],
            "survival_60s_diff_ci95": diff_ci(P[(sim, "K", a)], P[(sim, "K", b)], "surv60", ("T3diff", sim, a, b)),
            "turns_ratio": x["turns_per_30s"] / y["turns_per_30s"] if y["turns_per_30s"] > 0 else float("inf")}

  g, o = comp("C5s3-G", "C5s3", "grounded"), comp("C5s3-G", "C5s3", "old")
  crit = {"grounded_K": {**g, "survival_pass": bool(g["survival_60s_diff"] >= 0.03 and g["survival_60s_diff_ci95"][0] > 0),
                         "turns_pass": bool(g["turns_ratio"] >= 0.95)},
          "old_K": {**o, "survival_pass": bool(o["survival_60s_diff"] >= -0.02), "turns_pass": bool(o["turns_ratio"] >= 0.90)}}
  crit["T3_pass"] = bool(all(crit[k][m] for k in ("grounded_K", "old_K") for m in ("survival_pass", "turns_pass")))
  crit["G_vs_O"] = {sim: comp("C5s3-G", "C5s3-O", sim) for sim in SIMS}
  crit["O_vs_C5s3"] = {sim: comp("C5s3-O", "C5s3", sim) for sim in SIMS}
  out["criteria"] = crit
  out["training"] = {tag: {"first_100": curve(E / "logs" / f"finetune_{tag}_seed1.log", 3000, 3099),
                           "last_100": curve(E / "logs" / f"finetune_{tag}_seed1.log", 3900, 3999)} for tag in ("G", "O")}
  (E / "results" / "sim.json").write_text(json.dumps(out, indent=1) + "\n")
  write_md(out)
  print((E / "results" / "sim.md").read_text())


def write_md(o: dict) -> None:
  C, k = o["cells"], o["criteria"]
  L = ["# Real-twin Step 4 (T3): C5s3 polished in the grounded simulator", "", f"Generated by `scripts/analyse_sim.py`. **{o['label']}.**",
       f"Seeds 9901 + 9902, 256 environments × 60 s each (512 per cell); bootstrap 95% CIs over environments.", "",
       "Checkpoints: " + "; ".join(f"{p} `{v['path']}` (sha256 {v['sha256'][:8]})" for p, v in o["checkpoints"].items()) + ".", ""]
  for sim in SIMS:
    L += [f"## {sim.capitalize()} simulator: turns per 30 s / survival at 30 s / survival at 60 s", "",
          "| Policy | " + " | ".join(CONDITIONS) + " | Stress survival 60 s |", "|---|" + "---|" * (len(CONDITIONS) + 1)]
    for p in POLS:
      L.append(f"| {p} | " + " | ".join(f"{C[f'{sim}/{c}/{p}']['turns_per_30s']:.2f} / {C[f'{sim}/{c}/{p}']['survival_30s']:.3f} / "
                                        f"{C[f'{sim}/{c}/{p}']['survival_60s']:.3f}" for c in CONDITIONS) + f" | {C[f'{sim}/stress/{p}']['survival_60s']:.3f} |")
    L += ["", f"Setting K, other metrics ({sim} simulator):", "",
          "| Policy | Jam proxy | Rhythm Hz | Quarter turns / cycle (held ≥ 20 s envs) | Mean \\|Δcommand\\| rad/step | Guard-like events / min |", "|---|---|---|---|---|---|"]
    for p in POLS:
      x = C[f"{sim}/K/{p}"]
      L.append(f"| {p} | {x['jam_proxy']:.3f} | {x['rhythm_hz']:.3f} | {x['qturns_per_cycle']:.3f} ({x['n_held_20s']}) | {x['cmd_change_rad_per_step']:.4f} | {x['guard_like_per_min']:.3f} |")
    L.append("")
  g, od = k["grounded_K"], k["old_K"]
  L += ["## T3 (C5s3-G vs C5s3, setting K)", "", "| Simulator | Survival 60 s difference [95% CI] | Needed | Turns ratio | Needed |", "|---|---|---|---|---|",
        f"| grounded | {g['survival_60s_diff']:+.3f} [{g['survival_60s_diff_ci95'][0]:+.3f}, {g['survival_60s_diff_ci95'][1]:+.3f}] | ≥ +0.03, CI > 0 "
        f"{'✓' if g['survival_pass'] else '✗'} | {g['turns_ratio']:.3f} | ≥ 0.95 {'✓' if g['turns_pass'] else '✗'} |",
        f"| old | {od['survival_60s_diff']:+.3f} [{od['survival_60s_diff_ci95'][0]:+.3f}, {od['survival_60s_diff_ci95'][1]:+.3f}] | ≥ −0.02 "
        f"{'✓' if od['survival_pass'] else '✗'} | {od['turns_ratio']:.3f} | ≥ 0.90 {'✓' if od['turns_pass'] else '✗'} |", "",
        f"**T3: {'PASS' if k['T3_pass'] else 'FAIL'}.**", "", "C5s3-G vs C5s3-O (descriptive), setting K:", ""]
  for sim in SIMS:
    x = k["G_vs_O"][sim]
    L.append(f"- {sim}: survival at 60 s {x['survival_60s_diff']:+.3f} [{x['survival_60s_diff_ci95'][0]:+.3f}, {x['survival_60s_diff_ci95'][1]:+.3f}]; turns ratio {x['turns_ratio']:.3f}.")
  L += ["", "## Fine-tuning logs (training environment of each run; descriptive)", "",
        "| Run | Updates | Mean reward | Genuine yaw rate | Episode length |", "|---|---|---|---|---|"]
  for tag, name in (("G", "C5s3-G (grounded)"), ("O", "C5s3-O (old)")):
    for w in ("first_100", "last_100"):
      x = o["training"][tag][w]
      L.append(f"| {name} | {x['updates'][0]}–{x['updates'][1]} | {x['mean_reward']:.2f} | {x['genuine_yaw_rate']:.3f} | {x['episode_length']:.0f} |")
  (E / "results" / "sim.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
  main()
