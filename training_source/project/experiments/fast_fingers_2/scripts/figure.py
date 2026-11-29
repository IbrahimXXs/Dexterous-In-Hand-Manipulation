#!/usr/bin/env python3
"""Fast-fingers 2 figures (EXPLORATORY; light + dark), README style (scripts/make_readme_figures.py THEMES/style unchanged).

  figures/fit*.png        simulated / real ratio of the step-2 lag and per-finger tracking: old simulator, fast_fingers'
                          F1 point, this study's wider-fit point (results/fit.json, fast_fingers/results/fit.json)
  figures/pushslip*.png   frozen C5 at setting K: survival at 60 s (old, fast, real) and drops split PUSH / SLIP (results/step2.json)
  figures/policies*.png   setting K: survival at 60 s and turns per 30 s with 95% CIs, fast and old simulator (results/step3.json)

    uv run --no-project --with matplotlib --with numpy python training_source/project/experiments/fast_fingers_2/scripts/figure.py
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
SEEDS = ("C5s1", "C5s2", "C5s3")
NOTE = "EXPLORATORY (fast_fingers' pre-registered F1 failed). One evaluation seed (9961), 512 environments × 60 s per cell."


def save(fig, stem, name):
  (E / "figures").mkdir(exist_ok=True)
  fig.savefig(E / "figures" / f"{stem}{'' if name == 'light' else '_dark'}.png", dpi=150)
  plt.close(fig)


def finish(ax):
  ax.grid(True, axis="x")
  ax.set_axisbelow(True)
  ax.tick_params(labelsize=8.5)


def fig_fit() -> None:
  f2 = json.loads((E / "results" / "fit.json").read_text())
  f1 = json.loads((E.parent / "fast_fingers" / "results" / "fit.json").read_text())
  tg = f2["targets"]
  rows = ["lag at K"] + [f"{f} tracking" for f in FINGERS]

  def ratios(m):
    return [m["lag_K_s"] / tg["lag_K_s"]] + [m["tracking_rad"][f] / tg["tracking_rad"][f] for f in FINGERS]

  series = (("Old simulator", f2["current"], "RET", "o"), ("fast_fingers F1 point", f1["selected_metrics"], "muted", "s"),
            ("Wider fit (this study)", f2["selected_metrics"], "A", "D"))
  y = np.arange(len(rows))[::-1]
  for name, th in MRF.THEMES.items():
    MRF.style(th)
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    ax.axvspan(1 / 1.3, 1.3, color=th["grid"], alpha=0.9, lw=0, label="±30% of the hand (old F1 band)")
    ax.axvline(1.0, color=th["ink2"], lw=1.0)
    for i, (lab, m, col, mk) in enumerate(series):
      ax.plot(ratios(m), y + (1 - i) * 0.22, ls="none", marker=mk, ms=8, color=th[col], mec=th["surface"], mew=1.5, label=lab)
    for yy, r in zip(y, ratios(f2["selected_metrics"])):
      ax.annotate(f"{r:.2f}×", (r, yy - 0.22), xytext=(10, 0), textcoords="offset points", va="center", fontsize=8, color=th["ink2"])
    ax.set_xscale("log")
    ax.set_xticks([0.5, 0.77, 1, 1.3, 2, 3, 5])
    ax.set_xticklabels(["0.5", "0.77", "1", "1.3", "2", "3", "5"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlim(0.45, 6)
    ax.set_yticks(y)
    ax.set_yticklabels(rows, fontsize=9)
    ax.set_xlabel("simulated ÷ real hand (log scale)", fontsize=9)
    ax.set_title("Wider fit: lag matches; index and thumb still too loose (old F1 band: FAIL)", fontsize=10.5)
    finish(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=8.5)
    fig.text(0.01, 0.01, "Frozen C5 seeds 1 and 3 at setting K (fit stage 2, 256 environments × 30 s). Real hand: lag 79 ms, median |position − previous command| per finger. "
             "EXPLORATORY.", fontsize=7.3, color=th["muted"])
    fig.subplots_adjust(left=0.14, right=0.97, top=0.88, bottom=0.31)
    save(fig, "fit", name)


def fig_pushslip() -> None:
  s2 = json.loads((E / "results" / "step2.json").read_text())
  C, R = s2["cells"], s2["real"]
  x = np.arange(len(SEEDS))
  w = 0.26
  for name, th in MRF.THEMES.items():
    MRF.style(th)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0), gridspec_kw=dict(wspace=0.25))
    ax = axes[0]
    for i, (sim, col, lab) in enumerate((("old", "RET", "Old simulator"), ("fast", "A", "Fast simulator"))):
      v = [C[f"{sim}/{p}"]["survival_60s"] for p in SEEDS]
      lo = [C[f"{sim}/{p}"]["survival_60s_ci95"][0] for p in SEEDS]
      hi = [C[f"{sim}/{p}"]["survival_60s_ci95"][1] for p in SEEDS]
      ax.bar(x + (i - 1) * w, v, w - 0.03, color=th[col], label=lab)
      ax.errorbar(x + (i - 1) * w, v, yerr=[np.subtract(v, lo), np.subtract(hi, v)], ls="none", color=th["ink2"], lw=1.0, capsize=2)
    rv = [R[p]["survival"]["60s"] if p in R else np.nan for p in SEEDS]
    ax.bar(x + w, rv, w - 0.03, color=th["ink"], label="Real hand (attempts)")
    for xx, v in zip(x + w, rv):
      ax.text(xx, (0.02 if np.isnan(v) else v + 0.02), "no real data" if np.isnan(v) else f"{v:.2f}", ha="center", fontsize=8, color=th["ink2"])
    ax.set_xticks(x)
    ax.set_xticklabels(SEEDS)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("survival at 60 s", fontsize=9)
    ax.set_title("Faster fingers drop more, but far less than the hand", fontsize=10.5)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=8.5)
    ax = axes[1]
    for i, (sim, col, lab) in enumerate((("old", "RET", "old"), ("fast", "A", "fast"))):
      n = np.array([C[f"{sim}/{p}"]["n_drops"] for p in SEEDS], float)
      ps = np.array([C[f"{sim}/{p}"]["push_share"] for p in SEEDS])
      xx = x + (i - 0.5) * 0.36
      ax.bar(xx, n * ps, 0.32, color=th[col], label=f"PUSH ({lab})")
      ax.bar(xx, n * (1 - ps), 0.32, bottom=n * ps, color=th[col], alpha=0.35, label=f"SLIP ({lab})")
      for a, b, c in zip(xx, n, ps):
        ax.text(a, b + 2, f"{100 * c:.0f}%", ha="center", fontsize=8, color=th["ink2"])
    ax.set_xticks(x)
    ax.set_xticklabels(SEEDS)
    ax.set_ylabel("drops in 512 starts", fontsize=9)
    ax.set_title("Drops by cause (label = PUSH share)", fontsize=10.5)
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=8.5)
    fig.text(0.01, 0.01, "Frozen C5 at setting K. PUSH = a fingertip touching the cube moves a joint at ≥ 1.5 rad/s in the last 0.5 s before the drop; "
             "otherwise SLIP.\nReal: real_twin results/twin.md (no seed-2 hardware data in real_twin). " + NOTE, fontsize=7.0, color=th["muted"])
    fig.subplots_adjust(left=0.06, right=0.99, top=0.9, bottom=0.27)
    save(fig, "pushslip", name)


def fig_policies() -> None:
  p = E / "results" / "step3.json"
  if not p.is_file():
    print("no results/step3.json: policies figure skipped")
    return
  s3 = json.loads(p.read_text())
  C = s3["cells"]
  pols = [q for q in ("C5s1", "C5s2", "C5s3", "C5s3-O", "C5s3-F", "C5-FAST") if f"fast/K/{q}" in C]
  y = np.arange(len(pols))[::-1]
  for name, th in MRF.THEMES.items():
    MRF.style(th)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, k, lab in ((axes[0], "survival_60s", "survival at 60 s"), (axes[1], "turns_per_30s", "turns per 30 s")):
      for i, (sim, col, mk, sl) in enumerate((("fast", "A", "o", "Fast simulator"), ("old", "RET", "s", "Old simulator"))):
        v = np.array([C[f"{sim}/K/{q}"][k] if f"{sim}/K/{q}" in C else np.nan for q in pols])
        ci = np.array([C[f"{sim}/K/{q}"][f"{k}_ci95"] if f"{sim}/K/{q}" in C else [np.nan, np.nan] for q in pols])
        yy = y + (0.13 if i == 0 else -0.13)
        ax.errorbar(v, yy, xerr=[v - ci[:, 0], ci[:, 1] - v], ls="none", marker=mk, ms=8, color=th[col], mec=th["surface"], mew=1.5,
                    elinewidth=1.4, capsize=0, label=sl)
      b = C["fast/K/C5s3"][k]
      ax.axvline(b, color=th["ink2"], lw=1.0, ls="--", label="C5s3, fast simulator" if k == "survival_60s" else None)
      if k == "survival_60s":
        ax.axvline(b + 0.05, color=th["A"], lw=1.0, ls=":", label="promising-rule bar")
        ax.text(b + 0.05, y[0] + 0.55, " C5s3 + 0.05 (promising bar)", fontsize=7.5, color=th["ink2"], va="bottom")
      else:
        ax.axvline(0.9 * b, color=th["A"], lw=1.0, ls=":")
        ax.text(0.9 * b, y[0] + 0.55, " 0.90 × C5s3", fontsize=7.5, color=th["ink2"], va="bottom", ha="right")
      ax.set_xlabel(lab + " (setting K, 95% CI)", fontsize=9)
      finish(ax)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(pols, fontsize=9)
    axes[0].set_ylim(-0.6, len(pols) - 0.1)
    w = s3.get("winner")
    ok = [q for q, r in s3["criteria"].items() if r["promising"]]
    orat = sorted(s3["criteria"][q]["old_sim_turns_ratio"] for q in ok)
    fig.suptitle(f"Setting K. Promising in the fast simulator: {', '.join(ok)} (rule's winner: {w}); in the old simulator they turn "
                 f"{orat[0]:.2f}–{orat[-1]:.2f}× C5s3" if ok else "Setting K: no policy met the promising rule",
                 fontsize=10.5, x=0.08, ha="left")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, 0.06), frameon=False)
    fig.text(0.01, 0.01, "C5-FAST: C5's recipe retrained with the fitted motor; C5s3-F: C5s3 fine-tuned 1000 updates with it; C5s3-O: real_twin's fine-tune "
             "with the old motor. One PPO seed each.\n" + NOTE, fontsize=7.0, color=th["muted"])
    fig.subplots_adjust(left=0.08, right=0.99, top=0.88, bottom=0.3)
    save(fig, "policies", name)


if __name__ == "__main__":
  fig_fit()
  fig_pushslip()
  fig_policies()
  print("wrote", E / "figures")
