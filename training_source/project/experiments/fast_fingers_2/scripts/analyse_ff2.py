#!/usr/bin/env python3
"""Fast-fingers 2 analysis (PLAN.md sections 2-3; EXPLORATORY).

    python experiments/fast_fingers_2/scripts/analyse_ff2.py step2   # frozen C5 at K, old vs fast -> results/step2.{json,md}
    python experiments/fast_fingers_2/scripts/analyse_ff2.py step3   # all policies, both simulators -> results/step3.{json,md}

Per cell (one evaluation seed, 512 environments x 60 s): the pt_student metrics (``pt_student/scripts/eval_items.py::per_env``
unchanged), survival at 10 and 20 s, the command lead (mean |command - position| over joints and alive steps), index MCP / PIP
utilisation at the 95th percentile (the harness's per-joint histogram), and the drop forensics (PLAN section 2).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parents[1]
PROJECT = E.parents[1]
sys.path.insert(0, str(PROJECT / "experiments" / "real_twin" / "scripts"))
from common import load_module  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_ff2 import CONDITIONS, POLICIES, SEED, STRESS  # noqa: E402

LEAD_FROM = 9

NBOOT = 10000
SPEED = 1.5  # rad/s, PLAN section 2
WINDOW = 10  # steps before the drop
MIN_HELD_S = 20.0
IF_MCP, IF_PIP = 0, 2  # simulator joint order


def rng_for(*key) -> np.random.Generator:
  return np.random.default_rng([20261129, *(int.from_bytes(hashlib.sha256(str(k).encode()).digest()[:4], "little") for k in key)])


def load(sim: str, cond: str, pol: str) -> dict | None:
  f = E / "data" / f"{sim}_{cond}_{pol}_s{SEED}.npz"
  if not f.exists():
    return None
  d = np.load(f)
  tr = {k: d[k] for k in d.files}
  tr["q"] = tr["q"].astype(np.float32)
  return tr


def forensics(tr: dict) -> np.ndarray:
  """Per dropping environment: 1 = PUSH, 0 = SLIP; environments without a drop are not included."""
  e, code = tr["end_step"], tr["end_code"]
  found, fs = tr["found"], tr["fspeed"].astype(np.float32)
  out = []
  for i in np.flatnonzero((e >= 0) & (code != 1)):
    t1 = int(e[i]) - 1  # the last recorded step inside the episode (step e is post-reset)
    t0 = max(0, t1 - WINDOW + 1)
    push = False
    for t in range(t0, t1 + 1):
      for f in range(4):
        if found[t, i, f] and (fs[t, i, f] >= SPEED or (t + 1 <= t1 and fs[t + 1, i, f] >= SPEED)):
          push = True
          break
      if push:
        break
    out.append(1.0 if push else 0.0)
  return np.asarray(out)


def util_p95(hist: np.ndarray, j: int) -> float:
  h = hist.reshape(16, 1000)[j]
  c = np.cumsum(h) / max(h.sum(), 1)
  return float((np.searchsorted(c, 0.95) + 0.5) / 1000)


def cell(tr: dict, PT, V1, G, key: tuple) -> dict:
  pe = PT.per_env(tr, V1, G)
  T, dt = int(tr["T"]), float(tr["dt"])
  tend = np.where(tr["end_step"] < 0, T, tr["end_step"])
  s = tend * dt
  t = np.arange(T)[:, None]
  alive = (t < tend[None, :]) & (t >= LEAD_FROM)  # real_twin's |q_k - c_(k-1)| from k = 10 (sim row t is k = t + 1)
  te = tr["te"].astype(np.float32).mean(-1)
  lead = float(te[alive].mean())
  out = {}
  for k, name in (("turns30", "turns_per_30s"), ("surv30", "survival_30s"), ("surv60", "survival_60s"), ("jam60", "jam_proxy")):
    v = np.asarray(pe[k])
    b = v[rng_for(*key, k).integers(0, len(v), (NBOOT, len(v)))].mean(1)
    out[name], out[f"{name}_ci95"] = float(v.mean()), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
  out["_surv60"], out["_turns30"] = np.asarray(pe["surv60"]), np.asarray(pe["turns30"])
  out["survival_10s"], out["survival_20s"] = float((s >= 10 - 1e-6).mean()), float((s >= 20 - 1e-6).mean())
  g = [x for x in pe["gait"] if x["held_s"] >= MIN_HELD_S and x["status"] == "ok"]
  out["qturns_per_cycle"] = float(sum(x["qturns"] for x in g) / sum(x["cycles"] for x in g)) if g else float("nan")
  out["rhythm_hz"] = float(np.median([x["rhythm_hz"] for x in g])) if g else float("nan")
  out["cmd_change_rad_per_step"] = pe["dcmd_sum"] / pe["dcmd_n"]
  out["command_lead_rad"] = lead
  out["util_p95_if_mcp"], out["util_p95_if_pip"] = util_p95(tr["h1200_hist"], IF_MCP), util_p95(tr["h1200_hist"], IF_PIP)
  fz = forensics(tr)
  out["n_drops"] = int(fz.size)
  if fz.size:
    b = fz[rng_for(*key, "push").integers(0, fz.size, (NBOOT, fz.size))].mean(1)
    out["push_share"], out["push_share_ci95"] = float(fz.mean()), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
  else:
    out["push_share"], out["push_share_ci95"] = float("nan"), [float("nan"), float("nan")]
  out["_push"] = fz
  return out


def modules():
  V2 = load_module("c5_hw_v2_eval_items", PROJECT / "experiments" / "c5_hw_v2" / "scripts" / "eval_items.py")
  G = load_module("gait", PROJECT / "experiments" / "gait_efficiency" / "scripts" / "gait.py")
  PT = load_module("pt_student_eval_items", PROJECT / "experiments" / "pt_student" / "scripts" / "eval_items.py")
  return PT, V2.V1, G


def public(c: dict) -> dict:
  return {k: v for k, v in c.items() if not k.startswith("_")}


def real_refs() -> dict:
  tw = json.loads((PROJECT / "experiments" / "real_twin" / "results" / "twin.json").read_text())
  gp = json.loads((PROJECT / "experiments" / "real_twin" / "results" / "gap.json").read_text())["current_diagnostic"]["real"]
  out = {}
  for s in ("C5s1", "C5s3"):
    r = tw["real"][s]
    out[s] = {"survival": r["survival"], "util_p95_if_mcp": gp[s]["p95"][IF_MCP], "util_p95_if_pip": gp[s]["p95"][IF_PIP]}
  q = tw["tracking_quantiles"]
  out["command_lead_median_by_finger_real"] = {f: q[f]["real"][50] for f in ("index", "middle", "ring", "thumb")}
  AT = load_module("real_twin_analyse_twin", PROJECT / "experiments" / "real_twin" / "scripts" / "analyse_twin.py")
  for s, runs in AT.real_c5_runs().items():  # real_twin's real_te: |q_k - c_(k-1)| per joint, k in [10, held end), all C5 runs
    te = np.concatenate([AT.real_te(r) for r in runs])
    out[s]["command_lead_rad"] = float(te.mean())
    out[s]["command_lead_n_runs"] = len(runs)
  return out


def cmd_step2() -> None:
  PT, V1, G = modules()
  res = {"label": "EXPLORATORY Step 2 (PLAN.md section 2): frozen C5 at K, old vs fast simulator, seed 9961, 512 envs x 60 s",
         "real": real_refs(), "cells": {}}
  for sim in ("old", "fast"):
    for pol in ("C5s1", "C5s2", "C5s3"):
      tr = load(sim, "K", pol)
      res["cells"][f"{sim}/{pol}"] = public(cell(tr, PT, V1, G, ("step2", sim, pol)))
  (E / "results" / "step2.json").write_text(json.dumps(res, indent=1) + "\n")
  R, C = res["real"], res["cells"]
  L = ["# Fast-fingers 2, Step 2: does the fast simulator show the real hand's problems? (EXPLORATORY)", "",
       "Generated by `scripts/analyse_ff2.py step2`. Frozen C5 seeds at setting K; seed 9961, 512 environments × 60 s per cell.", "",
       "| | Survival 10 / 20 / 60 s | Index MCP / PIP utilisation p95 | Command lead (rad) | Drops | PUSH share [95% CI] |", "|---|---|---|---|---|---|"]
  for s in ("C5s1", "C5s3"):
    r = R[s]
    L.append(f"| **Real {s}** | {r['survival']['10s']:.2f} / {r['survival']['20s']:.2f} / {r['survival']['60s']:.2f} | "
             f"{r['util_p95_if_mcp']:.2f} / {r['util_p95_if_pip']:.2f} | {r['command_lead_rad']:.4f} | – | – |")
  for sim in ("old", "fast"):
    for pol in ("C5s1", "C5s2", "C5s3"):
      x = C[f"{sim}/{pol}"]
      L.append(f"| {sim} simulator, {pol} | {x['survival_10s']:.3f} / {x['survival_20s']:.3f} / {x['survival_60s']:.3f} | {x['util_p95_if_mcp']:.2f} / "
               f"{x['util_p95_if_pip']:.2f} | {x['command_lead_rad']:.4f} | {x['n_drops']} | {x['push_share']:.2f} [{x['push_share_ci95'][0]:.2f}, {x['push_share_ci95'][1]:.2f}] |")
  L += ["", "Real index utilisation = |current| / 350 mA (real_twin `results/gap.json`); real survival = fraction of attempts (real_twin `results/twin.md`). "
        "PUSH = a finger whose fingertip touches the cube moves a joint at ≥ 1.5 rad/s in the last 0.5 s before the drop. "
        "Command lead = mean over joints and held steps of |position − previous command| from step 10 (real_twin's `real_te`; real: all logged "
        f"C5 runs, {R['C5s1']['command_lead_n_runs']} of seed 1 and {R['C5s3']['command_lead_n_runs']} of seed 3)."]
  (E / "results" / "step2.md").write_text("\n".join(L) + "\n")
  print("\n".join(L))


def cmd_step3() -> None:
  PT, V1, G = modules()
  res = {"label": "EXPLORATORY Step 3 (PLAN.md section 3): one PPO seed per trained policy; seed 9961, 512 envs x 60 s per cell", "cells": {}, "criteria": {}}
  P = {}
  for sim in ("old", "fast"):
    for c in CONDITIONS:
      for pol in POLICIES:
        tr = load(sim, c, pol)
        if tr is None:
          continue
        P[(sim, c, pol)] = cell(tr, PT, V1, G, ("step3", sim, c, pol))
        res["cells"][f"{sim}/{c}/{pol}"] = public(P[(sim, c, pol)])
    for pol in POLICIES:
      if all((sim, c, pol) in P for c in STRESS):
        res["cells"][f"{sim}/stress/{pol}"] = {"survival_60s": float(np.mean([P[(sim, c, pol)]["survival_60s"] for c in STRESS]))}
  for sim in ("old", "fast"):
    if all((sim, "K", p) in P for p in ("C5s1", "C5s2", "C5s3")):
      res["cells"][f"{sim}/K/C5mean"] = {k: float(np.mean([P[(sim, "K", p)][k] for p in ("C5s1", "C5s2", "C5s3")]))
                                         for k in ("turns_per_30s", "survival_30s", "survival_60s", "push_share", "command_lead_rad")}

  def diff(a, b, sim):
    x, y = P[(sim, "K", a)]["_surv60"], P[(sim, "K", b)]["_surv60"]
    ra, rb = rng_for("diff", sim, a, b, "a"), rng_for("diff", sim, a, b, "b")
    d = x[ra.integers(0, len(x), (NBOOT, len(x)))].mean(1) - y[rb.integers(0, len(y), (NBOOT, len(y)))].mean(1)
    return float(x.mean() - y.mean()), [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]

  for cand in ("C5-FAST", "C5s3-F"):
    if not all(("fast", "K", p) in P for p in (cand, "C5s3", "C5s3-O")):
      continue
    c, b, o = P[("fast", "K", cand)], P[("fast", "K", "C5s3")], P[("fast", "K", "C5s3-O")]
    d, ci = diff(cand, "C5s3", "fast")
    ratio = c["turns_per_30s"] / b["turns_per_30s"] if b["turns_per_30s"] > 0 else float("inf")
    rule = {"survival_gain": d, "survival_gain_ci95": ci, "survival_pass": bool(d >= 0.05 and ci[0] > 0),
            "turns_ratio": ratio, "turns_pass": bool(ratio >= 0.90),
            "vs_C5s3_O_survival": c["survival_60s"] - o["survival_60s"], "vs_C5s3_O_pass": bool(c["survival_60s"] > o["survival_60s"]),
            "push_share": c["push_share"], "push_share_C5s3": b["push_share"], "push_pass": bool(c["push_share"] < b["push_share"])}
    rule["promising"] = bool(rule["survival_pass"] and rule["turns_pass"] and rule["vs_C5s3_O_pass"] and rule["push_pass"])
    od, oci = diff(cand, "C5s3", "old") if ("old", "K", cand) in P else (float("nan"), [float("nan")] * 2)
    rule["old_sim_survival_gain"], rule["old_sim_survival_gain_ci95"] = od, oci
    rule["old_sim_turns_ratio"] = (P[("old", "K", cand)]["turns_per_30s"] / P[("old", "K", "C5s3")]["turns_per_30s"]) if ("old", "K", cand) in P else float("nan")
    res["criteria"][cand] = rule
  pr = {k: v for k, v in res["criteria"].items() if v["promising"]}
  res["winner"] = max(pr, key=lambda k: pr[k]["survival_gain"]) if pr else None
  (E / "results" / "step3.json").write_text(json.dumps(res, indent=1) + "\n")
  C = res["cells"]
  L = ["# Fast-fingers 2, Step 3: C5 retrained with hand-speed fingers (EXPLORATORY)", "", f"Generated by `scripts/analyse_ff2.py step3`. **{res['label']}.**", ""]
  for sim in ("old", "fast"):
    L += [f"## {sim.capitalize()} simulator: turns per 30 s / survival at 30 s / survival at 60 s", "",
          "| Policy | " + " | ".join(CONDITIONS) + " | Stress survival 60 s |", "|---|" + "---|" * (len(CONDITIONS) + 1)]
    for pol in POLICIES:
      if f"{sim}/K/{pol}" not in C:
        continue
      row = []
      for c in CONDITIONS:
        x = C.get(f"{sim}/{c}/{pol}")
        row.append("–" if x is None else f"{x['turns_per_30s']:.2f} / {x['survival_30s']:.3f} / {x['survival_60s']:.3f}")
      st = C.get(f"{sim}/stress/{pol}")
      stress = "–" if st is None else f"{st['survival_60s']:.3f}"
      L.append(f"| {pol} | " + " | ".join(row) + f" | {stress} |")
    L += ["", f"Setting K, other metrics ({sim} simulator):", "",
          "| Policy | Jam proxy | Rhythm Hz | Quarter turns / cycle | Mean \\|Δcommand\\| | Command lead (rad) | Drops | PUSH share [95% CI] |", "|---|---|---|---|---|---|---|---|"]
    for pol in POLICIES:
      x = C.get(f"{sim}/K/{pol}")
      if x is None:
        continue
      L.append(f"| {pol} | {x['jam_proxy']:.3f} | {x['rhythm_hz']:.3f} | {x['qturns_per_cycle']:.3f} | {x['cmd_change_rad_per_step']:.4f} | {x['command_lead_rad']:.4f} | "
               f"{x['n_drops']} | {x['push_share']:.2f} [{x['push_share_ci95'][0]:.2f}, {x['push_share_ci95'][1]:.2f}] |")
    L.append("")
  L += ["## Promising? (fast simulator, setting K, against C5s3; fixed in PLAN.md section 3)", "",
        "| Candidate | Survival 60 s gain [95% CI] (≥ +0.05, CI > 0) | Turns ratio (≥ 0.90) | Survival vs C5s3-O (> 0) | PUSH share vs C5s3 (lower) | Promising |",
        "|---|---|---|---|---|---|"]
  for k, r in res["criteria"].items():
    L.append(f"| {k} | {r['survival_gain']:+.3f} [{r['survival_gain_ci95'][0]:+.3f}, {r['survival_gain_ci95'][1]:+.3f}] {'✓' if r['survival_pass'] else '✗'} | "
             f"{r['turns_ratio']:.3f} {'✓' if r['turns_pass'] else '✗'} | {r['vs_C5s3_O_survival']:+.3f} {'✓' if r['vs_C5s3_O_pass'] else '✗'} | "
             f"{r['push_share']:.2f} vs {r['push_share_C5s3']:.2f} {'✓' if r['push_pass'] else '✗'} | **{'yes' if r['promising'] else 'no'}** |")
  L += ["", f"Winner: **{res['winner'] or 'none'}**. Old simulator (descriptive): " +
        "; ".join(f"{k} survival gain {r['old_sim_survival_gain']:+.3f} [{r['old_sim_survival_gain_ci95'][0]:+.3f}, {r['old_sim_survival_gain_ci95'][1]:+.3f}], turns ratio {r['old_sim_turns_ratio']:.3f}"
                  for k, r in res["criteria"].items()) + "."]
  (E / "results" / "step3.md").write_text("\n".join(L) + "\n")
  print("\n".join(L[-12:]))


if __name__ == "__main__":
  {"step2": cmd_step2, "step3": cmd_step3}[sys.argv[1]]()
