#!/usr/bin/env python3
"""Learning curves and reward-term breakdown of baseline A and C5 (three training seeds each).

Reads the committed training logs (``experiments/{hwlimit_ac,grasp_rotation_v2}/logs/train_*.log``) and validation
curves (``results/curves/*.json``, validation seed 7001, 1024 environments).  Writes ``docs/training_curves/``:
``train_log.csv`` (every 10th update), ``validation.csv``, ``reward_terms.csv`` and ``docs/figures/readme/training_curves*.png``.

    uv run --no-project --with matplotlib --with numpy python scripts/make_training_curves.py
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import warnings

import numpy as np

warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="Degrees of freedom")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_readme_figures import EXP, OUT, ROOT, THEMES, plt, style  # noqa: E402

RUNS = {"A": [(s, EXP / "hwlimit_ac" / "logs" / f"train_A_seed{s}.log", EXP / "hwlimit_ac" / "results" / "curves" / f"A{s}.json") for s in (1, 2, 3)],
        "C5": [(s, EXP / "grasp_rotation_v2" / "logs" / f"train_C5_seed{s}.log", EXP / "grasp_rotation_v2" / "results" / "curves" / f"C5_{s}.json") for s in (1, 2, 3)]}
TERMS = [("rotate_finite_diff", "rotation"), ("retention_penalty", "retention penalty"), ("grasp_loss", "grasp loss"),
         ("object_fallen", "cube fallen"), ("object_linvel_penalty", "cube velocity"), ("pose_diff_penalty", "pose deviation"),
         ("torque_penalty", "torque"), ("work_penalty", "work")]
DATA = ROOT / "docs" / "training_curves"


def parse(path: Path) -> dict[str, np.ndarray]:
    rows, cur = [], None
    for line in path.open(errors="replace"):
        line = re.sub(r"\x1b\[[0-9;]*m", "", line)
        m = re.search(r"Learning iteration (\d+)/", line)
        if m:
            cur = {"update": float(m.group(1))}
            rows.append(cur)
            continue
        m = re.match(r"\s*([A-Za-z_/ ]+[A-Za-z_]):\s+(-?[\d.]+(?:e-?\d+)?)\s*$", line)
        if m and cur is not None:
            cur[m.group(1).strip()] = float(m.group(2))
    keys = ["update", "Mean reward", "Mean episode length", "Episode_Metrics/genuine_yaw_rate"] + [f"Episode_Reward/{k}" for k, _ in TERMS]
    return {k: np.array([r.get(k, np.nan) for r in rows]) for k in keys}


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    logs = {p: {s: parse(f) for s, f, _ in r} for p, r in RUNS.items()}
    val = {p: {s: {int(k): v["turns"]["mean"] for k, v in json.loads(c.read_text())["points"].items()} for s, _, c in r} for p, r in RUNS.items()}
    with (DATA / "train_log.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "seed", *next(iter(logs["A"].values())).keys()])
        for p, d in logs.items():
            for s, r in d.items():
                for i in range(0, len(r["update"]), 10):
                    w.writerow([p, s, *[f"{r[k][i]:.5g}" for k in r]])
    with (DATA / "validation.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "seed", "update", "validation_turns_30s"])
        for p, d in val.items():
            for s, r in d.items():
                w.writerows([[p, s, u, f"{t:.5f}"] for u, t in sorted(r.items())])
    terms = {p: {k: np.array([np.nanmean(r[f"Episode_Reward/{k}"][-100:]) for r in d.values()]) for k, _ in TERMS} for p, d in logs.items()}
    with (DATA / "reward_terms.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["policy", "term", "mean_last_100_updates", "std_over_3_seeds", "seed1", "seed2", "seed3"])
        for p, d in terms.items():
            for k, _ in TERMS:
                v = d[k]
                w.writerow([p, k, f"{np.nanmean(v):.5f}", f"{np.nanstd(v, ddof=1):.5f}", *[f"{x:.5f}" for x in v]])
    for name, th in THEMES.items():
        style(th)
        fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.2), gridspec_kw=dict(wspace=0.2, width_ratios=[1, 1, 1.5]))
        fig.subplots_adjust(left=0.04, right=0.99, top=0.88, bottom=0.2)
        for p, lab in (("A", "A (baseline)"), ("C5", "C5")):
            u = sorted(set.intersection(*[set(r) for r in val[p].values()]))
            y = np.array([[r[k] for k in u] for r in val[p].values()])
            ax[0].fill_between(u, y.min(0), y.max(0), color=th[p], alpha=0.18, lw=0)
            ax[0].plot(u, y.mean(0), color=th[p], lw=2, label=lab)
            ax[0].annotate(f"{lab} {y.mean(0)[-1]:.2f}", (u[-1], y.mean(0)[-1]), xytext=(-4, 9), textcoords="offset points", ha="right", fontsize=9, color=th["ink"])
            R = [r for r in logs[p].values()]
            n = min(len(r["update"]) for r in R)
            m = np.array([np.convolve(r["Mean episode length"][:n] * 0.05, np.ones(25) / 25, "valid") for r in R])
            x = R[0]["update"][12:12 + m.shape[1]]
            ax[1].fill_between(x, m.min(0), m.max(0), color=th[p], alpha=0.18, lw=0)
            ax[1].plot(x, m.mean(0), color=th[p], lw=2, label=lab)
        ax[0].set_title("Validation: turns per 30 s")
        ax[1].set_title("Training: episode length (s, max 20)")
        ax[0].legend(loc="upper left", fontsize=9)
        ax[1].legend(loc="lower right", fontsize=9)
        for a in ax[:2]:
            a.set_xlabel("PPO updates (4096 environments)")
            a.set_xlim(0, 3000)
            a.set_ylim(0, None)
            a.grid(axis="y")
            a.set_axisbelow(True)
        ys = np.arange(len(TERMS))[::-1]
        for off, p in ((0.19, "A"), (-0.19, "C5")):
            v = np.array([np.nanmean(terms[p][k]) for k, _ in TERMS])
            v = np.where(np.isnan(v), 0.0, v)
            ax[2].barh(ys + off, v, height=0.34, color=th[p], label="A (baseline)" if p == "A" else "C5")
            for y, (k, _), x in zip(ys, TERMS, v):
                has = not np.all(np.isnan(terms[p][k]))
                ax[2].text(max(x, 0) + 0.004, y + off, f"{x + 0.0:+.3f}".replace("-0.000", "0.000").replace("+0.000", "0.000") if has else "not used", va="center", fontsize=7.5, color=th["ink2"])
        ax[2].axvline(0, color=th["axis"], lw=1)
        ax[2].set_yticks(ys, [t for _, t in TERMS])
        ax[2].tick_params(axis="y", length=0)
        box = ax[2].get_position()
        ax[2].set_position([box.x0 + 0.06, box.y0, box.width - 0.06, box.height])
        ax[2].set_xlim(-0.045, 0.26)
        ax[2].set_title("Reward by term (end of training)")
        ax[2].grid(axis="x")
        ax[2].set_axisbelow(True)
        ax[2].spines["left"].set_visible(False)
        ax[2].legend(loc="lower right", fontsize=9)
        fig.text(0.01, 0.01, "Lines: mean of three training seeds; bands: range over seeds. Bars: mean of the last 100 of 3001 updates, three seeds. "
                 "Same environment, joint limits and budget; C5 raises the rotation clip from 0.25 to 0.5 rad/s.", fontsize=7.5, color=th["muted"])
        fig.savefig(OUT / f"training_curves{'_dark' if name == 'dark' else ''}.png", dpi=170)
        plt.close(fig)
    for p in terms:
        print(p, {k: round(float(np.nanmean(v)), 4) for k, v in terms[p].items()}, "val end", [round(list(sorted(r.items()))[-1][1], 3) for r in val[p].values()])


if __name__ == "__main__":
    main()
