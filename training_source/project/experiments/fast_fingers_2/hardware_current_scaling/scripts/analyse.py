#!/usr/bin/env python3
"""Real-hand current-limit scaling, 30 Nov 2026 (EXPLORATORY): C5s3, C5s3-F and M400 at 0.8 / 0.7 / 0.6 x 350 mA.

Every run is classified by the current limit stored in its own run log (run_meta_json.current_limit_ma), not by the
name of the trial file it was recorded in (the 0.6 runs were recorded in a file named ..._current245.csv).
Baseline (350 mA): the same hand's earlier sessions (C5s3: 24/25 Nov; M400: 20 Nov). C5s3-F has no retained 350 mA run.

    python3 analyse.py        (numpy + matplotlib; reads the kit logs and the copies in ../data)

Reusable for a new session (e.g. a demonstration run with LEAP_Hand_RL_Deploy_Kit/demo_current06.sh):

    python3 analyse.py --trials LEAP_Hand_RL_Deploy_Kit/logs/trials_<date>_demo_current210.csv --out <folder>

(--trials: one or more trial CSVs in the kit's logs folder; --out: where results/ and figures/ go; the 350 mA
baseline rows from earlier sessions are added unless --no-baseline.)
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[4]
LOGS = ROOT / "LEAP_Hand_RL_Deploy_Kit" / "logs"
DATA, RES, FIG = HERE / "data", HERE / "results", HERE / "figures"
TODAY_FILES = ["trials_20261130_TEST_current280.csv", "trials_20261130_TEST_current245.csv"]
BASE_FILES = [("trials_20261124.csv", "C5s3"), ("trials_20261125.csv", "C5s3"), ("trials.csv", "M400")]
# hardware joint order (function test): index rot/mcp/pip/dip, middle, ring, thumb cmc/axl/mcp/ipl
JN = ["if_rot", "if_mcp", "if_pip", "if_dip", "mf_rot", "mf_mcp", "mf_pip", "mf_dip",
      "rf_rot", "rf_mcp", "rf_pip", "rf_dip", "th_cmc", "th_axl", "th_mcp", "th_ipl"]
WATCH = {"index MCP": 1, "index PIP": 2, "thumb axial": 13}


def meta(npz):
  return json.loads(str(npz["run_meta_json"])) if "run_meta_json" in npz.files else {}


def motor(npz, limit):
  I = np.abs(np.asarray(npz["current_ma"], float))
  qd = np.abs(np.asarray(npz["qd_hw"], float))
  q, c = np.asarray(npz["q_hw"], float), np.asarray(npz["command_hw"], float)
  n = len(q)
  out = {"steps": n, "max_current_ma": float(I.max()), "max_temp_c": float(np.nanmax(npz["temperature_c"]))}
  for name, j in WATCH.items():
    out[f"{name} at limit %"] = float(100 * np.mean(I[:, j] >= 0.9 * limit))
    out[f"{name} mean mA"] = float(I[:, j].mean())
  out["fingertip-joint speed p95 rad/s"] = float(np.percentile(qd[:, [1, 2, 5, 6, 9, 10, 13, 14]], 95))
  out["joint speed max rad/s"] = float(qd.max())
  out["tracking error median rad"] = float(np.median(np.abs(c[:-1] - q[1:]))) if n > 1 else float("nan")
  # first 20 s (comparable between short and full runs)
  m = min(n, 400)
  out["any motor at >=90% of limit, first 20 s %"] = float(100 * np.mean((I[:m] >= 0.9 * limit).any(axis=1)))
  out["total current first 20 s mean mA"] = float(I[:m].sum(axis=1).mean())
  out["highest motor current p95 first 20 s mA"] = float(np.percentile(I[:m].max(axis=1), 95))
  if "mon_force_n" in npz.files and np.size(npz["mon_force_n"]):
    F = np.abs(np.asarray(npz["mon_force_n"], float)[:m])
    out["estimated fingertip force p95 first 20 s N"] = float(np.nanpercentile(F.max(axis=1), 95))
  else:
    out["estimated fingertip force p95 first 20 s N"] = float("nan")
  return out


def rows_today(files=None):
  files = files or TODAY_FILES
  vis = {}
  for f in files:
    vf = LOGS / f.replace(".csv", "_vision.csv")
    if vf.exists():
      for r in csv.DictReader(open(vf)):
        vis[(f, r["trial"])] = r
  out, seen = [], set()
  for f in files:
    for r in csv.DictReader(open(LOGS / f)):
      d = np.load(LOGS / r["log"], allow_pickle=True)
      m = meta(d)
      lim = int(m["current_limit_ma"])
      seen.add(r["log"])
      v = vis.get((f, r["trial"]), {})
      out.append(dict(source=f"{f} row {r['trial']}", log=r["log"], policy=r["policy"], limit_ma=lim,
                      scale=round(lim / 350, 2), run_s=float(r["run_s"]), completed=r["completed"] == "True",
                      stop=r["stop_reason"], safety_stop=r["stop_reason"].startswith("error"),
                      operator_qt=float(r["observed_turns"]) if r["observed_turns"] else None,
                      dropped=r["dropped"] == "True", drop_s=float(r["drop_time_s"]) if r["drop_time_s"] else None,
                      notes=r["notes"], camera_qt=float(v["vision_quarter_turns"]) if v.get("vision_quarter_turns") else None,
                      camera_coverage=float(v["vision_coverage"]) if v.get("vision_coverage") else None,
                      camera_ambiguous_gaps=int(v["gaps_ambiguous"]) if v.get("gaps_ambiguous") else None,
                      **motor(d, lim)))
  days = sorted({r["log"][9:17] for r in out})
  unrec = [p for d in days for p in sorted(LOGS.glob(f"physical_{d}_*.npz")) if p.name not in seen]
  return out, [p.name for p in unrec]


def rows_baseline():
  out = []
  for f, pol in BASE_FILES:
    for r in csv.DictReader(open(LOGS / f)):
      if r["policy"] != pol:
        continue
      p = LOGS / r["log"]
      if not p.exists():
        continue
      d = np.load(p, allow_pickle=True)
      lim = int(meta(d).get("current_limit_ma", 350))
      out.append(dict(source=f"{f} row {r['trial']}", log=r["log"], policy=pol, limit_ma=lim, scale=round(lim / 350, 2),
                      run_s=float(r["run_s"]), completed=r["completed"] == "True", stop=r["stop_reason"],
                      safety_stop=r["stop_reason"].startswith("error"),
                      operator_qt=float(r["observed_turns"]) if r["observed_turns"] else None,
                      dropped=r["dropped"] == "True", drop_s=float(r["drop_time_s"]) if r["drop_time_s"] else None,
                      notes=r["notes"], camera_qt=None, camera_coverage=None, camera_ambiguous_gaps=None, **motor(d, lim)))
  return out


def fisher_two_sided(a, b, c, d):
  """2x2 [[a, b], [c, d]] exact two-sided p (sum of tables no more likely than the observed one)."""
  n1, n2, k = a + b, c + d, a + c
  def p(x):
    return math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n1 + n2, k)
  p0 = p(a)
  return float(sum(p(x) for x in range(max(0, k - n2), min(k, n1) + 1) if p(x) <= p0 + 1e-12))


def summarise(rows):
  S = {}
  for r in rows:
    S.setdefault((r["policy"], r["limit_ma"]), []).append(r)
  table = []
  for (pol, lim), v in sorted(S.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
    held = [x["drop_s"] if x["drop_s"] is not None else x["run_s"] for x in v]
    oq = [x["operator_qt"] for x in v if x["operator_qt"] is not None]
    cq = [x["camera_qt"] for x in v if x["camera_qt"] is not None]
    rate = [x["operator_qt"] / (h / 60) for x, h in zip(v, held) if x["operator_qt"] is not None and h >= 10]
    table.append(dict(policy=pol, limit_ma=lim, scale=round(lim / 350, 2), n=len(v),
                      completed_60s=sum(x["completed"] for x in v), safety_stops=sum(x["safety_stop"] for x in v),
                      held_s_median=float(np.median(held)), operator_qt_median=float(np.median(oq)) if oq else None,
                      operator_qt_per_min_held_median=float(np.median(rate)) if rate else None,
                      camera_qt_median=float(np.median(cq)) if cq else None,
                      **{k: float(np.nanmedian([x[k] for x in v])) for k in v[0] if k.endswith("%") or k.endswith("rad/s")
                         or k.endswith("mA") or k.endswith(" N")}))
  return table


def main() -> int:
  import argparse

  global RES, FIG
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--trials", nargs="+", help="trial CSV file names (or paths) in LEAP_Hand_RL_Deploy_Kit/logs")
  ap.add_argument("--out", type=Path, help="output folder (results/ and figures/ inside); default: this study")
  ap.add_argument("--no-baseline", action="store_true", help="do not add the 350 mA rows of earlier sessions")
  a = ap.parse_args()
  if a.out:
    RES, FIG = a.out / "results", a.out / "figures"
    RES.mkdir(parents=True, exist_ok=True)
  today, unrecorded = rows_today([Path(t).name for t in a.trials] if a.trials else None)
  base = [] if a.no_baseline else rows_baseline()
  allrows = today + base
  RES.mkdir(exist_ok=True)
  keys = list(today[0].keys())
  with open(RES / "per_run.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["set"] + keys)
    w.writeheader()
    for r in today:
      w.writerow({"set": "30 Nov scaled", **r})
    for r in base:
      w.writerow({"set": "baseline 350 mA (same hand)", **r})
  tab = summarise(allrows)
  # exact tests on 60-s completion (descriptive, small n)
  def comp(pol, lim):
    v = [r for r in allrows if r["policy"] == pol and r["limit_ma"] == lim]
    return sum(r["completed"] for r in v), len(v)
  tests = {}
  for (p1, l1), (p2, l2) in [(("C5s3F", 210), ("C5s3", 210)), (("C5s3F", 210), ("M400", 210)),
                             (("C5s3F", 280), ("C5s3", 280)), (("C5s3F", 210), ("C5s3", 350)),
                             (("C5s3", 210), ("C5s3", 350)), (("C5s3F", 210), ("C5s3F", 280))]:
    a, n1 = comp(p1, l1)
    c, n2 = comp(p2, l2)
    if n1 and n2:
      tests[f"{p1}@{l1} vs {p2}@{l2}"] = dict(a=f"{a}/{n1}", b=f"{c}/{n2}", fisher_p=round(fisher_two_sided(a, n1 - a, c, n2 - c), 4))
  json.dump({"per_group": tab, "completion_tests": tests, "unrecorded_logs": unrecorded}, open(RES / "summary.json", "w"), indent=1)
  # markdown summary
  L = ["| Policy | Current limit | n | Completed 60 s | Safety stops | Held s (median) | Operator quarter turns (median) | "
       "Quarter turns/min while held ≥ 10 s (median) | Camera quarter turns (median) |", "|" + "---|" * 9]
  for t in tab:
    f = lambda x, d=1: "–" if x is None else f"{x:.{d}f}"  # noqa: E731
    L.append(f"| {t['policy']} | {t['limit_ma']} mA ({t['scale']:g}×) | {t['n']} | {t['completed_60s']}/{t['n']} | "
             f"{t['safety_stops']} | {f(t['held_s_median'])} | {f(t['operator_qt_median'])} | "
             f"{f(t['operator_qt_per_min_held_median'])} | {f(t['camera_qt_median'])} |")
  L += ["", "| Policy | Current limit | index MCP at ≥ 90% of limit (% of steps) | index PIP | thumb axial | "
        "finger-joint speed p95 (rad/s) | max joint speed (rad/s) |", "|" + "---|" * 7]
  for t in tab:
    L.append(f"| {t['policy']} | {t['limit_ma']} mA | {t['index MCP at limit %']:.0f} | {t['index PIP at limit %']:.0f} | "
             f"{t['thumb axial at limit %']:.0f} | {t['fingertip-joint speed p95 rad/s']:.2f} | {t['joint speed max rad/s']:.1f} |")
  L += ["", "First 20 s of each run (medians per group):", "",
        "| Policy | Current limit | any motor at ≥ 90% of limit (% of steps) | highest motor current p95 (mA) | "
        "total current, mean (mA) | estimated fingertip force p95 (N) |", "|" + "---|" * 6]
  for t in tab:
    L.append(f"| {t['policy']} | {t['limit_ma']} mA | {t['any motor at >=90% of limit, first 20 s %']:.1f} | "
             f"{t['highest motor current p95 first 20 s mA']:.0f} | {t['total current first 20 s mean mA']:.0f} | "
             f"{t['estimated fingertip force p95 first 20 s N']:.2f} |")
  L += ["", "Exact two-sided Fisher tests on 60-s completion (descriptive; small n):", ""]
  for k, v in tests.items():
    L.append(f"- {k}: {v['a']} vs {v['b']}, p = {v['fisher_p']}")
  L += ["", f"Run logs without an operator row (not counted): {', '.join(unrecorded) or 'none'}"]
  (RES / "summary.md").write_text("\n".join(L) + "\n")
  print("\n".join(L))
  # figure
  try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(exist_ok=True)
    pols, cols = ["C5s3", "C5s3F", "M400"], {"C5s3": "#4C72B0", "C5s3F": "#DD8452", "M400": "#55A868"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for p in pols:
      for r in allrows:
        if r["policy"] != p:
          continue
        h = r["drop_s"] if r["drop_s"] is not None else r["run_s"]
        jitter = {"C5s3": -6, "C5s3F": 0, "M400": 6}[p] + np.random.default_rng(len(r["log"]) + int(h * 10)).uniform(-2, 2)
        ax[0].scatter(r["limit_ma"] + jitter, min(h, 60), color=cols[p], s=28, alpha=0.8,
                      marker="o" if r["completed"] else ("x" if r["safety_stop"] else "v"))
        if r["operator_qt"] is not None:
          ax[1].scatter(r["limit_ma"] + jitter, r["operator_qt"], color=cols[p], s=28, alpha=0.8)
    for a, yl in zip(ax, ["time held / run (s); o = full 60 s, v = ended early, x = safety stop", "operator quarter turns per attempt"]):
      a.set_xlabel("motor current limit (mA)")
      a.set_ylabel(yl, fontsize=9)
      a.set_xticks([210, 245, 280, 350])
      a.grid(alpha=0.3)
    for p in pols:
      ax[1].scatter([], [], color=cols[p], label=p)
    ax[1].legend(fontsize=9)
    ax[0].set_title("Hold time by current limit (350 mA = earlier sessions)", fontsize=10)
    ax[1].set_title("Rotation by current limit", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "current_scaling.png", dpi=130)
  except ImportError:
    print("(matplotlib not available: no figure)")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
