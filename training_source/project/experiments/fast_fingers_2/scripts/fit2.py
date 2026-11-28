#!/usr/bin/env python3
"""Fast-fingers 2, Step 1 (PLAN.md section 1; EXPLORATORY): the wider motor fit.  fast_fingers' fit_motor.py functions
are reused unchanged (stage-1 free-air replay, stage-2 recorder and metrics); only the grid and the output paths differ.

    python experiments/fast_fingers_2/scripts/fit2.py stage1   # results/fit_stage1.json (576 points)
    python experiments/fast_fingers_2/scripts/fit2.py stage2   # results/fit_stage2.json (top 8 + current)
    python experiments/fast_fingers_2/scripts/fit2.py select   # results/fit.{json,md}; fitted_motor.json if 55 <= lag <= 103 ms
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

E2 = Path(__file__).resolve().parents[1]
PROJECT = E2.parents[1]
sys.path.insert(0, str(PROJECT / "experiments" / "fast_fingers" / "scripts"))
import fit_motor as F  # noqa: E402

GRID = {"kp": ("sysid", "measured"), "kd_scale": (0.0, 0.1, 0.25), "b_scale": (0.0, 0.1, 0.25), "arm_scale": (0.5, 1.0),
        "delay": ((0, 2), (0, 5)), "interp": (True, False), "fric_scale": (0.0, 0.1, 0.25, 0.5)}
TOP = 8


def points() -> list[dict]:
  return [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]


def cmd_stage1(device: str) -> None:
  A = F.audit()
  hw = F.rf().functest_hw(A)
  pts = points()
  res = {"label": "EXPLORATORY stage 1 (PLAN.md 1): free-air replay of functest_20261117_094855 stage 6, fast_fingers method",
         "hardware_lag_s": hw["lag"], "hardware_median_lag_s": float(np.median(list(hw["lag"].values()))), "n_points": len(pts), "points": {}}
  for interp in (True, False):
    sub = [p for p in pts if p["interp"] == interp]
    t0 = time.time()
    res["points"].update(F.stage1_run(sub, interp, hw, A, device))
    print(f"interp={interp}: {len(sub)} points in {time.time() - t0:.0f}s", flush=True)
  res["current"] = next(iter(F.stage1_run([F.CURRENT], True, hw, A, device).values()))
  ranked = sorted(res["points"], key=lambda k: res["points"][k]["sum_abs_lag_err_s"])
  res["ranking"], res["top"] = ranked, ranked[:TOP]
  (E2 / "results" / "fit_stage1.json").write_text(json.dumps(res, indent=1) + "\n")
  for k in ranked[:TOP]:
    print(k, "median %.3f s, sum err %.2f" % (res["points"][k]["median_lag_s"], res["points"][k]["sum_abs_lag_err_s"]))


def cmd_stage2(device: str) -> None:
  from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task

  from in_hand_rotation_mjlab.estimation.sim import _import_tasks
  from in_hand_rotation_mjlab.tasks.hand_cube.config.leap_right_fast_fingers import variant_cfg

  _import_tasks()
  A = F.audit()
  s1 = json.loads((E2 / "results" / "fit_stage1.json").read_text())
  cand = {k: s1["points"][k]["params"] for k in s1["top"]}
  cand["current"] = F.CURRENT
  out_f = E2 / "results" / "fit_stage2.json"
  res = json.loads(out_f.read_text()) if out_f.exists() else {"label": "EXPLORATORY stage 2: frozen C5 seeds 1 and 3 at K, 256 envs x 600 steps, seed 9601", "points": {}}
  for i, (k, p) in enumerate(cand.items()):
    if k in res["points"]:
      continue
    p = {**p, "delay": tuple(p["delay"])}
    tid = f"FastFingers2-fit-{i}"
    register_mjlab_task(task_id=tid, env_cfg=variant_cfg("Mjlab-Leap-C5HW-EFFORT", p), play_env_cfg=variant_cfg("Mjlab-Leap-C5HW-EFFORT", p, play=True),
                        rl_cfg=load_rl_cfg("Mjlab-Leap-C5HW-EFFORT"))
    t0 = time.time()
    recs = [F.record_K(tid, pol, 256, 600, device) for pol in ("C5s1", "C5s3")]
    met = F.k_metrics(recs, A)
    res["points"][k] = {"params": p, **met, "alive_frac_end": float(np.mean([r["alive"][-1].mean() for r in recs])), "seconds": round(time.time() - t0, 1)}
    out_f.write_text(json.dumps(res, indent=1) + "\n")
    print(f"[{k}] lag_K {met['lag_K_s'] * 1000:.0f} ms, tracking {', '.join(f'{f} {v:.4f}' for f, v in met['tracking_rad'].items())}, D {met['D']:.3f} "
          f"({time.time() - t0:.0f}s)", flush=True)


def cmd_select() -> None:
  s1 = json.loads((E2 / "results" / "fit_stage1.json").read_text())
  s2 = json.loads((E2 / "results" / "fit_stage2.json").read_text())
  pts = {k: v for k, v in s2["points"].items() if k != "current"}
  best = min(pts, key=lambda k: pts[k]["D"])
  b = pts[best]
  lag_ok = bool(0.7 * F.LAG_HW_K <= b["lag_K_s"] <= 1.3 * F.LAG_HW_K)
  trk_ok = {f: bool(0.7 * F.TRACK_REAL[f] <= b["tracking_rad"][f] <= 1.3 * F.TRACK_REAL[f]) for f in F.FINGERS}
  band = bool(lag_ok and all(trk_ok.values()))
  res = {"label": "EXPLORATORY (PLAN.md section 1)", "selected": best, "selected_params": b["params"],
         "selected_metrics": {k: b[k] for k in ("lag_s", "lag_K_s", "tracking_rad", "D", "alive_frac_end")},
         "selected_free_air": s1["points"][best], "current": s2["points"]["current"], "current_free_air": s1["current"],
         "targets": {"lag_K_s": F.LAG_HW_K, "tracking_rad": F.TRACK_REAL, "free_air_median_lag_s": s1["hardware_median_lag_s"]},
         "old_F1_band": {"lag_within_30pct": lag_ok, "tracking_within_30pct": trk_ok, "pass": band},
         "train": lag_ok, "stage2": {k: {kk: v[kk] for kk in ("lag_K_s", "tracking_rad", "D")} for k, v in s2["points"].items()}}
  (E2 / "results" / "fit.json").write_text(json.dumps(res, indent=1) + "\n")
  if lag_ok:
    (E2 / "fitted_motor.json").write_text(json.dumps({"source": "experiments/fast_fingers_2/results/fit.json (EXPLORATORY)", "selected": best,
                                                      "params": b["params"]}, indent=1) + "\n")
  L = ["# Fast-fingers 2, Step 1: the wider motor fit (EXPLORATORY)", "", "Generated by `scripts/fit2.py select`.", "",
       f"## Stage 1: free air, {s1['n_points']} points", "",
       f"Hardware free-air lag: median **{1000 * s1['hardware_median_lag_s']:.0f} ms**. Current simulator: {1000 * s1['current']['median_lag_s']:.0f} ms.", "",
       "| Rank | Point | Free-air median lag (ms) | Σ\\|lag error\\| (s) |", "|---|---|---|---|"]
  for i, k in enumerate(s1["top"]):
    L.append(f"| {i + 1} | `{k}` | {1000 * s1['points'][k]['median_lag_s']:.0f} | {s1['points'][k]['sum_abs_lag_err_s']:.2f} |")
  L += ["", "## Stage 2: frozen C5 seeds 1 and 3 at setting K", "", "| Point | Lag (ms) | Index | Middle | Ring | Thumb | D |", "|---|---|---|---|---|---|---|",
        f"| **hand** | **79** | **{F.TRACK_REAL['index']:.4f}** | **{F.TRACK_REAL['middle']:.4f}** | **{F.TRACK_REAL['ring']:.4f}** | **{F.TRACK_REAL['thumb']:.4f}** | |"]
  for k, v in res["stage2"].items():
    L.append(f"| `{k}`{' (selected)' if k == best else ''} | {1000 * v['lag_K_s']:.0f} | " + " | ".join(f"{v['tracking_rad'][f]:.4f}" for f in F.FINGERS) + f" | {v['D']:.3f} |")
  L += ["", f"Selected `{best}`: lag {1000 * b['lag_K_s']:.0f} ms ({'within' if lag_ok else 'outside'} 55–103 ms); tracking within ±30%: "
        + ", ".join(f"{f} {'✓' if ok else '✗'}" for f, ok in trk_ok.items()) + f". Old F1 band: **{'PASS' if band else 'FAIL'}**. "
        f"Train (PLAN rule: lag within 55–103 ms): **{'yes' if lag_ok else 'no'}**."]
  (E2 / "results" / "fit.md").write_text("\n".join(L) + "\n")
  print("\n".join(L[-14:]))


if __name__ == "__main__":
  os.chdir(PROJECT)
  dev = os.environ.get("FF_DEVICE", "cuda:0")
  {"stage1": lambda: cmd_stage1(dev), "stage2": lambda: cmd_stage2(dev), "select": cmd_select}[sys.argv[1]]()
