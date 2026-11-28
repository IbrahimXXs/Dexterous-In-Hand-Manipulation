#!/usr/bin/env python3
"""Real-twin Step 1 (PLAN.md sections 2-3): fit f_real, f_sim and g_sim; test T1 on the held-out 25 Nov session.

    python experiments/real_twin/scripts/gap.py fit        # models/{f_real,f_sim,g_sim_effort,g_sim_default}.pt
    python experiments/real_twin/scripts/gap.py t1         # results/gap.{json,md} (T1)
    python experiments/real_twin/scripts/gap.py diagnostic # adds the current vs effort diagnostic (needs Step 3 old-sim data)
"""

from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

import models as M
import real_data as RD
from common import E, FINGERS, SIM_JOINTS, boot_rng, sha

MODELS = E / "models"
SIM = E / "data" / "sim"
H10 = 10
NBOOT = 10000
DEVICE = os.environ.get("TWIN_DEVICE", "cpu")  # where the networks are fitted (evaluation is on the CPU)


def log(*a):
  print(*a, flush=True)


# ------------------------------------------------------------------ simulator samples
def sim_trajectories(setting: str, seed: int, sigmas: tuple[float, ...]):
  for f in sorted(glob.glob(str(SIM / f"simdata_{setting}_C5s*_s{seed}.npz"))):
    d = np.load(f)
    Q, C, B, end, sig = d["Q"].astype(np.float64), d["C"].astype(np.float64), d["B"].astype(np.float64), d["end_step"], d["sigma"]
    T = C.shape[0]
    for i in range(Q.shape[1]):
      if not any(abs(sig[i] - s) < 1e-6 for s in sigmas):
        continue
      td = T if end[i] < 0 else int(end[i])  # valid Q indices 0..td
      yield Q[: td + 1, i], (C[:, i] - B[i])[:td], td


def sim_samples(setting: str, seed: int, sigmas: tuple[float, ...], inverse: bool):
  X, y = [], []
  for q, s, td in sim_trajectories(setting, seed, sigmas):
    k = np.arange(3, td)  # needs q[k+1], k+1 <= td
    if len(k) == 0:
      continue
    if inverse:
      X.append(M.with_onehot(M.scalars(q, s, k, q[k + 1] - q[k])))
      y.append((s[k] - q[k]).reshape(-1))
    else:
      X.append(M.with_onehot(M.scalars(q, s, k, s[k] - q[k])))
      y.append((q[k + 1] - q[k]).reshape(-1))
  return np.concatenate(X).astype(np.float32), np.concatenate(y).astype(np.float32)


def real_set(runs, names):
  sel = [r for r in runs if r["log"] in names]
  X, y = zip(*[RD.forward_samples(r, 1)[:2] for r in sel])
  return np.concatenate(X), np.concatenate(y), sel


# ------------------------------------------------------------------ evaluation on real runs
def run_errors(model, r: dict) -> dict:
  """Per run: absolute one-step and 10-step errors, (n, 16) each."""
  k1, _ = RD.valid_starts(r, 1)
  k10, _ = RD.valid_starts(r, H10)
  q, c = r["q"], r["c"]
  out = {}
  if len(k1):
    p1 = M.open_loop(model, q, c, k1, 1)[:, 0]
    out["e1"] = np.abs(p1 - q[k1 + 1])
  else:
    out["e1"] = np.zeros((0, 16))
  if len(k10):
    p10 = M.open_loop(model, q, c, k10, H10)[:, -1]
    out["e10"] = np.abs(p10 - q[k10 + H10])
  else:
    out["e10"] = np.zeros((0, 16))
  return out


def pooled(errs: list[np.ndarray], cols=slice(None)) -> float:
  s = sum(float(e[:, cols].sum()) for e in errs)
  n = sum(e[:, cols].size for e in errs)
  return s / n if n else float("nan")


def compare(er: list[dict], es: list[dict], key: str, cols, rng) -> dict:
  a, b = [x[key] for x in er], [x[key] for x in es]
  mr, ms = pooled(a, cols), pooled(b, cols)
  n = len(a)
  bd, br = np.empty(NBOOT), np.empty(NBOOT)
  for i in range(NBOOT):
    j = rng.integers(0, n, n)
    r_, s_ = pooled([a[t] for t in j], cols), pooled([b[t] for t in j], cols)
    bd[i], br[i] = s_ - r_, 1 - r_ / s_
  return {"mae_real_model": mr, "mae_sim_model": ms, "reduction": 1 - mr / ms, "diff_sim_minus_real": ms - mr,
          "diff_ci95": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
          "reduction_ci95": [float(np.percentile(br, 2.5)), float(np.percentile(br, 97.5))]}


# ------------------------------------------------------------------ commands
def cmd_fit() -> None:
  MODELS.mkdir(exist_ok=True)
  torch.set_num_threads(8)
  runs = RD.load_runs()
  sp = RD.split(runs)
  Xtr, ytr, _ = real_set(runs, sp["train"])
  Xva, yva, val_runs = real_set(runs, sp["val"])
  meta_common = {"plan_sha256": (E / "logs" / "plan.sha256").read_text().split()[0], "seed": 1, "inputs": "PLAN.md section 2"}
  info = {"real": {"n_train": int(len(ytr)), "n_val": int(len(yva))}}
  log("f_real: shared and per-finger")
  cand = {}
  for pf in (False, True):
    m, fi = M.fit(Xtr, ytr, Xva, yva, per_finger=pf, log=log, device=DEVICE)
    errs = [run_errors(m, r) for r in val_runs]
    cand[pf] = (m, fi, pooled([e["e10"] for e in errs]), pooled([e["e1"] for e in errs]))
    log(f"  per_finger={pf}: validation MAE 1-step {cand[pf][3]:.5f}, 10-step {cand[pf][2]:.5f}")
  use_pf = cand[True][2] <= 0.9 * cand[False][2]
  info["f_real_choice"] = {"shared_val_mae10": cand[False][2], "per_finger_val_mae10": cand[True][2], "shared_val_mae1": cand[False][3],
                           "per_finger_val_mae1": cand[True][3], "per_finger_chosen": bool(use_pf), "rule": "per-finger only if val 10-step MAE <= 0.9 x shared"}
  m, fi = cand[use_pf][:2]
  M.save(m, MODELS / "f_real.pt", {**meta_common, "fit": fi, "data": "real training split (results/real_data.json)"})
  info["f_real_fit"] = fi
  log("f_sim (setting K, noise 0.1/0.3)")
  Xs, ys = sim_samples("K", 9701, (0.1, 0.3), inverse=False)
  Xsv, ysv = sim_samples("K", 9702, (0.1, 0.3), inverse=False)
  fs, fi = M.fit(Xs, ys, Xsv, ysv, per_finger=use_pf, log=log, device=DEVICE)
  M.save(fs, MODELS / "f_sim.pt", {**meta_common, "fit": fi, "data": "sim setting K, C5 seeds 1-3, noise 0.1/0.3, seeds 9701/9702"})
  info["f_sim_fit"] = fi
  for setting, act in (("K", "effort"), ("A", "default")):
    log(f"g_sim_{act} (setting {setting}, all noise)")
    Xg, yg = sim_samples(setting, 9701, (0.1, 0.3, 1.0), inverse=True)
    Xgv, ygv = sim_samples(setting, 9702, (0.1, 0.3, 1.0), inverse=True)
    g, fi = M.fit(Xg, yg, Xgv, ygv, per_finger=use_pf, log=log, device=DEVICE)
    M.save(g, MODELS / f"g_sim_{act}.pt", {**meta_common, "fit": fi, "data": f"sim setting {setting}, C5 seeds 1-3, noise 0.1/0.3/1.0"})
    info[f"g_sim_{act}_fit"] = fi
    # inverse-consistency check on validation: does f_sim-like data say g's setpoint reaches the desired change? (descriptive)
    pred = M.predict(g, Xgv)
    info[f"g_sim_{act}_val_mae"] = float(np.mean(np.abs(pred - ygv)))
  info["model_sha256"] = {p.name: sha(p) for p in sorted(MODELS.glob("*.pt"))}
  (E / "results").mkdir(exist_ok=True)
  for v in info.values():
    if isinstance(v, dict):
      for x in v.values():
        if isinstance(x, dict):
          x.pop("val_mse_curve", None)
  (E / "results" / "models.json").write_text(json.dumps(info, indent=1) + "\n")
  log(json.dumps(info["f_real_choice"], indent=1))


def cmd_t1() -> None:
  torch.set_num_threads(8)
  runs = RD.load_runs()
  sp = RD.split(runs)
  test = [r for r in runs if r["log"] in sp["test"]]
  fr, fs = M.load(MODELS / "f_real.pt"), M.load(MODELS / "f_sim.pt")
  er, es = [run_errors(fr, r) for r in test], [run_errors(fs, r) for r in test]
  res = {"label": "PRE-REGISTERED T1 (PLAN.md section 3); test = 25 Nov session (6 runs, C5 seed 3); one fitting seed",
         "n_test_runs": len(test), "n_samples": {"one_step": int(sum(len(e["e1"]) for e in er)), "ten_step": int(sum(len(e["e10"]) for e in er))},
         "pooled": {}, "per_joint": {}, "per_finger": {}}
  for key, hz in (("e1", "one_step"), ("e10", "ten_step")):
    res["pooled"][hz] = compare(er, es, key, slice(None), boot_rng("T1", hz, "pooled"))
    res["per_joint"][hz] = {j: compare(er, es, key, [i], boot_rng("T1", hz, j)) for i, j in enumerate(SIM_JOINTS)}
    res["per_finger"][hz] = {f: compare(er, es, key, list(range(4 * i, 4 * i + 4)), boot_rng("T1", hz, f)) for i, f in enumerate(FINGERS)}
  ok = {hz: bool(res["pooled"][hz]["reduction"] >= 0.20 and res["pooled"][hz]["diff_ci95"][0] > 0) for hz in ("one_step", "ten_step")}
  res["criterion"] = {"rule": "at both horizons: 1 - MAE_real/MAE_sim >= 0.20 and the CI of MAE_sim - MAE_real excludes 0", "per_horizon": ok,
                      "T1_pass": bool(all(ok.values()))}
  # baseline: zero-change prediction (q_k+1 = q_k), for scale
  res["baseline_hold_mae"] = {"one_step": pooled([np.abs(r["q"][RD.valid_starts(r, 1)[0] + 1] - r["q"][RD.valid_starts(r, 1)[0]]) for r in test]),
                              "ten_step": pooled([np.abs(r["q"][RD.valid_starts(r, H10)[0] + H10] - r["q"][RD.valid_starts(r, H10)[0]]) for r in test])}
  prev = json.loads((E / "results" / "gap.json").read_text()) if (E / "results" / "gap.json").exists() else {}
  if "current_diagnostic" in prev:
    res["current_diagnostic"] = prev["current_diagnostic"]
  (E / "results" / "gap.json").write_text(json.dumps(res, indent=1) + "\n")
  write_md(res)
  print((E / "results" / "gap.md").read_text())


def write_md(res: dict) -> None:
  mj = json.loads((E / "results" / "models.json").read_text())
  f = lambda x, d=4: f"{x:.{d}f}"  # noqa: E731
  P = res["pooled"]
  L = ["# Real-twin Step 1 (T1): is the gap in the joint dynamics?", "",
       f"Generated by `scripts/gap.py t1`. **{res['label']}.**", "",
       f"Test: the 25 Nov session, {res['n_test_runs']} runs; {res['n_samples']['one_step']} one-step and {res['n_samples']['ten_step']} ten-step "
       "starts × 16 joints. Each model gets the real history and the real commands; error = |predicted − real position| (rad). "
       "95% CIs: cluster bootstrap over the 6 runs.", "",
       f"f_real: {'per-finger' if mj['f_real_choice']['per_finger_chosen'] else 'shared'} network (validation 10-step MAE: shared "
       f"{f(mj['f_real_choice']['shared_val_mae10'])}, per-finger {f(mj['f_real_choice']['per_finger_val_mae10'])}; per-finger only if ≥ 10% lower).", "",
       "| Horizon | MAE f_real | MAE f_sim | Reduction [95% CI] | f_sim − f_real [95% CI] | ≥ 20% and CI > 0 | Hold-still baseline |",
       "|---|---|---|---|---|---|---|"]
  for hz, name in (("one_step", "1 step"), ("ten_step", "10 steps (open loop)")):
    p = P[hz]
    L.append(f"| {name} | {f(p['mae_real_model'])} | {f(p['mae_sim_model'])} | {100 * p['reduction']:.1f}% [{100 * p['reduction_ci95'][0]:.1f}, "
             f"{100 * p['reduction_ci95'][1]:.1f}] | {f(p['diff_sim_minus_real'])} [{f(p['diff_ci95'][0])}, {f(p['diff_ci95'][1])}] | "
             f"{'✓' if res['criterion']['per_horizon'][hz] else '✗'} | {f(res['baseline_hold_mae'][hz])} |")
  L += ["", f"**T1: {'PASS' if res['criterion']['T1_pass'] else 'FAIL'}** ({res['criterion']['rule']}).", "",
        "## Per finger (reduction of the error, f_real vs f_sim)", "", "| Finger | 1 step [95% CI] | 10 steps [95% CI] |", "|---|---|---|"]
  for fn in FINGERS:
    a, b = res["per_finger"]["one_step"][fn], res["per_finger"]["ten_step"][fn]
    L.append(f"| {fn} | {100 * a['reduction']:.1f}% [{100 * a['reduction_ci95'][0]:.1f}, {100 * a['reduction_ci95'][1]:.1f}] | "
             f"{100 * b['reduction']:.1f}% [{100 * b['reduction_ci95'][0]:.1f}, {100 * b['reduction_ci95'][1]:.1f}] |")
  L += ["", "## Per joint (10 steps)", "", "| Joint | MAE f_real | MAE f_sim | Reduction [95% CI] |", "|---|---|---|---|"]
  for j in SIM_JOINTS:
    b = res["per_joint"]["ten_step"][j]
    L.append(f"| {j} | {f(b['mae_real_model'])} | {f(b['mae_sim_model'])} | {100 * b['reduction']:.1f}% [{100 * b['reduction_ci95'][0]:.1f}, {100 * b['reduction_ci95'][1]:.1f}] |")
  if "current_diagnostic" in res:
    L += ["", "## Diagnostic (descriptive): real current vs simulated effort, setting K", "", res["current_diagnostic"]["md"]]
  (E / "results" / "gap.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
  {"fit": cmd_fit, "t1": cmd_t1}[sys.argv[1]]()
