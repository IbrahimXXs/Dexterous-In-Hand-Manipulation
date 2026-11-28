#!/usr/bin/env python3
"""Real-twin figures (light + dark), README style (scripts/make_readme_figures.py THEMES/style unchanged).

  figures/gap*.png       per-joint error, f_real vs f_sim, held-out 25 Nov session (results/gap.json)
  figures/tracking*.png  tracking-error distributions per finger: real vs old vs grounded simulator (results/twin.json)
  figures/polish*.png    C5s3 vs C5s3-G vs C5s3-O at setting K in both simulators (results/sim.json)

    uv run --no-project --with matplotlib --with numpy python training_source/project/experiments/real_twin/scripts/figure.py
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
JOINTS = ("if_mcp", "if_rot", "if_pip", "if_dip", "mf_mcp", "mf_rot", "mf_pip", "mf_dip",
          "rf_mcp", "rf_rot", "rf_pip", "rf_dip", "th_cmc", "th_axl", "th_mcp", "th_ipl")


def save(fig, stem, name):
  (E / "figures").mkdir(exist_ok=True)
  fig.savefig(E / "figures" / f"{stem}{'' if name == 'light' else '_dark'}.png", dpi=150)
  plt.close(fig)


def fig_gap() -> None:
  g = json.loads((E / "results" / "gap.json").read_text())
  for name, th in MRF.THEMES.items():
    MRF.style(th)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.0), gridspec_kw=dict(wspace=0.18))
    x = np.arange(16)
    for ax, (hz, title) in zip(axes, (("one_step", "One step ahead"), ("ten_step", "Ten steps ahead, open loop"))):
      pj = g["per_joint"][hz]
      for off, key, col, lab in ((-0.2, "mae_sim_model", "RET", "f_sim (what the simulator expects)"), (0.2, "mae_real_model", "A", "f_real (learned from the hand's logs)")):
        ax.bar(x + off, [pj[j][key] for j in JOINTS], width=0.38, color=th[col], label=lab, edgecolor=th["surface"], linewidth=0.8)
      ax.set_xticks(x)
      ax.set_xticklabels(JOINTS, rotation=60, fontsize=7.5)
      p = g["pooled"][hz]
      ax.set_title(f"{title}: error {100 * p['reduction']:.0f}% lower with f_real", fontsize=10)
      ax.grid(True, axis="y")
      ax.set_axisbelow(True)
      ax.tick_params(axis="y", labelsize=8.5)
    axes[0].set_ylabel("mean |predicted − real| joint position (rad)", fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.text(0.01, 0.01, "Held-out 25 Nov session (6 runs, C5 seed 3). Each model is fed the real history and the real commands. T1 (pre-registered): PASS.",
             fontsize=7.5, color=th["muted"])
    fig.subplots_adjust(left=0.06, right=0.99, top=0.84, bottom=0.25)
    save(fig, "gap", name)


def fig_tracking() -> None:
  t = json.loads((E / "results" / "twin.json").read_text())
  q = t["tracking_quantiles"]
  pc = np.asarray(q["percentiles"]) / 100.0
  for name, th in MRF.THEMES.items():
    MRF.style(th)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, fn in zip(axes, ("index", "middle", "ring", "thumb")):
      for key, col, lab, ls in (("real", "ink", "Real hand (C5 seeds 1 + 3)", "-"), ("old", "RET", "Old simulator", "-"), ("grounded", "A", "Grounded simulator", "-")):
        ax.plot(q[fn][key], pc, color=th[col], lw=2.0, ls=ls, label=lab)
      ax.set_xscale("log")
      ax.set_xlim(2e-3, 2.0)
      ax.set_title(fn.capitalize() + ("" if fn == "thumb" else " finger"), fontsize=10)
      ax.set_xlabel("|position − previous command| (rad)", fontsize=8.5)
      ax.grid(True)
      ax.set_axisbelow(True)
      ax.tick_params(labelsize=8)
    axes[0].set_ylabel("fraction of steps ≤ x", fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, 1.0), frameon=False)
    c = t["criteria"]
    fig.text(0.01, 0.01, f"Setting K, while held, from step 10. Grounded simulator closer to the real hand on {c['a_joints_closer']} of 16 joints "
             "(needed ≥ 12). T2 (pre-registered): FAIL." if not c["T2_pass"] else "T2: PASS", fontsize=7.5, color=th["muted"])
    fig.subplots_adjust(left=0.06, right=0.99, top=0.82, bottom=0.2)
    save(fig, "tracking", name)


def fig_polish() -> None:
  f = E / "results" / "sim.json"
  if not f.exists():
    return
  s = json.loads(f.read_text())
  C = s["cells"]
  pols = (("C5s3", "C5", "o", "C5s3 (original, 3000 updates)"), ("C5s3-G", "A", "s", "C5s3-G (+1000 in the grounded simulator)"),
          ("C5s3-O", "RET", "D", "C5s3-O (+1000 in the old simulator)"))
  for name, th in MRF.THEMES.items():
    MRF.style(th)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, gridspec_kw=dict(wspace=0.12))
    for ax, sim in zip(axes, ("old", "grounded")):
      for p, col, mk, lab in pols:
        x = C[f"{sim}/K/{p}"]
        ax.plot(x["survival_60s_ci95"], [x["turns_per_30s"]] * 2, color=th[col], lw=1.2)
        ax.plot([x["survival_60s"]] * 2, x["turns_per_30s_ci95"], color=th[col], lw=1.2)
        ax.scatter([x["survival_60s"]], [x["turns_per_30s"]], s=55, marker=mk, color=th[col], edgecolor=th["surface"], linewidth=1.0, zorder=3, label=lab)
      ax.set_title(f"{'Old' if sim == 'old' else 'Grounded'} simulator, kit starts (K)", fontsize=10)
      ax.set_xlabel("survival at 60 s", fontsize=9)
      ax.grid(True)
      ax.set_axisbelow(True)
      ax.tick_params(labelsize=8.5)
    axes[0].set_ylabel("turns per 30 s", fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.text(0.01, 0.01, f"512 environments × 60 s per point, bars = bootstrap 95% CIs. One PPO seed per fine-tune. T3 (pre-registered): "
             f"{'PASS' if s['criteria']['T3_pass'] else 'FAIL'}.", fontsize=7.5, color=th["muted"])
    fig.subplots_adjust(left=0.07, right=0.99, top=0.84, bottom=0.17)
    save(fig, "polish", name)


if __name__ == "__main__":
  fig_gap()
  fig_tracking()
  fig_polish()
  print("wrote", E / "figures")
