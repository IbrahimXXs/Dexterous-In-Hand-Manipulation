#!/usr/bin/env python3
"""Fast-fingers figures (light + dark), README style (scripts/make_readme_figures.py THEMES/style unchanged).

  figures/response*.png  free-air tracking (17 Nov function test) and a command ramp: real vs old vs fitted motor
  figures/tracking*.png  tracking-error distributions per finger at setting K: real vs old vs fitted motor
(The push/slip and policy-comparison figures belong to Steps 2-3, which F1's failure stopped.)

    uv run --no-project --with matplotlib --with numpy python training_source/project/experiments/fast_fingers/scripts/figure.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parents[1]
ROOT = E.parents[3]
spec = importlib.util.spec_from_file_location("make_readme_figures", ROOT / "scripts" / "make_readme_figures.py")
MRF = importlib.util.module_from_spec(spec)
sys.modules["make_readme_figures"] = MRF
spec.loader.exec_module(MRF)
plt = MRF.plt
FINGERS = ("index", "middle", "ring", "thumb")


def save(fig, stem, name):
  (E / "figures").mkdir(exist_ok=True)
  fig.savefig(E / "figures" / f"{stem}{'' if name == 'light' else '_dark'}.png", dpi=150)
  plt.close(fig)


def fig_response() -> None:
  r = json.loads((E / "results" / "step_response.json").read_text())
  fit = json.loads((E / "results" / "fit.json").read_text())
  ft, rp = r["functest"], r["ramp"]
  t = np.asarray(ft["t"])
  w = (t >= 1.0) & (t <= 7.0)
  for name, th in MRF.THEMES.items():
    MRF.style(th)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.0), gridspec_kw=dict(wspace=0.22, width_ratios=[1.5, 1]))
    ax = axes[0]
    ax.plot(t[w], np.asarray(ft["cmd"])[w], color=th["muted"], lw=1.2, ls="--", label="command")
    ax.plot(t[w], np.asarray(ft["real"])[w], color=th["ink"], lw=2.0, label="real hand (measured)")
    ax.plot(t[w], np.asarray(ft["old"])[w], color=th["RET"], lw=1.8, label="old simulator")
    ax.plot(t[w], np.asarray(ft["fitted"])[w], color=th["A"], lw=1.8, label="fitted motor")
    ax.set_title(f"Free air, function test stage 6 ({r['joint']}): lag 95 ms real, "
                 f"{1000 * fit['current_free_air']['median_lag_s']:.0f} ms old, {1000 * fit['selected_free_air']['median_lag_s']:.0f} ms fitted (all joints)", fontsize=9.5)
    ax.set_xlabel("time (s)", fontsize=9)
    ax.set_ylabel("joint position (rad)", fontsize=9)
    ax = axes[1]
    ax.step(np.asarray(rp["t_cmd"]), rp["cmd"], where="post", color=th["muted"], lw=1.2, ls="--")
    ax.plot(np.asarray(rp["t_sub"]), rp["old"], color=th["RET"], lw=1.8)
    ax.plot(np.asarray(rp["t_sub"]), rp["fitted"], color=th["A"], lw=1.8)
    ax.plot(0.05 * np.arange(1, len(rp["f_real_20hz"]) + 1), rp["f_real_20hz"], color=th["ink"], lw=0, marker="o", ms=4,
            label="f_real (hand model, 20 Hz)")
    ax.set_title(f"Ramp of +1/24 rad per step from rest ({r['joint']})", fontsize=9.5)
    ax.set_xlabel("time (s)", fontsize=9)
    for a in axes:
      a.grid(True)
      a.set_axisbelow(True)
      a.tick_params(labelsize=8.5)
    h, lab = axes[0].get_legend_handles_labels()
    h2, lab2 = axes[1].get_legend_handles_labels()
    fig.legend(h + h2, lab + lab2, loc="upper center", ncol=5, fontsize=8.5, bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.text(0.01, 0.01, "Fitted motor = F1's selected point (measured Kp, Kd × 0.1, passive damping × 0.25, delay 0–10 ms, no setpoint ramping, "
             "friction × 0.5). Descriptive; f_real is a learned model of the hand, not a measured step.", fontsize=7.5, color=th["muted"])
    fig.subplots_adjust(left=0.06, right=0.99, top=0.84, bottom=0.17)
    save(fig, "response", name)


def fig_tracking() -> None:
  d = json.loads((E / "results" / "tracking.json").read_text())
  fit = json.loads((E / "results" / "fit.json").read_text())
  pc = np.asarray(d["percentiles"]) / 100.0
  for name, th in MRF.THEMES.items():
    MRF.style(th)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, f in zip(axes, FINGERS):
      for k, col, lab in (("real", "ink", "Real hand (C5 seeds 1 + 3)"), ("current", "RET", "Old simulator"), ("fitted", "A", "Fitted motor")):
        ax.plot(d[k][f], pc, color=th[col], lw=2.0, label=lab)
      ax.set_xscale("log")
      ax.set_xlim(2e-3, 1.0)
      ok = fit["criteria"]["tracking_within_30pct"][f]
      ax.set_title(f.capitalize() + ("" if f == "thumb" else " finger") + f" ({'within' if ok else 'outside'} ±30%)", fontsize=10)
      ax.set_xlabel("|position − previous command| (rad)", fontsize=8.5)
      ax.grid(True)
      ax.set_axisbelow(True)
      ax.tick_params(labelsize=8)
    axes[0].set_ylabel("fraction of steps ≤ x", fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.text(0.01, 0.01, "Setting K, while held, from step 10; C5 seeds 1 and 3 (simulator: 256 environments × 30 s each). "
             f"F1 (pre-registered): {'PASS' if fit['criteria']['F1_pass'] else 'FAIL'}: lag matches, index and thumb tracking do not.", fontsize=7.5, color=th["muted"])
    fig.subplots_adjust(left=0.06, right=0.99, top=0.82, bottom=0.2)
    save(fig, "tracking", name)


if __name__ == "__main__":
  fig_response()
  fig_tracking()
  print("wrote", E / "figures")
