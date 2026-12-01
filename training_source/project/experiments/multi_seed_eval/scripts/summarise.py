#!/usr/bin/env python3
"""Summary table and figure of the multi-seed evaluation (reads results/items/*.json).

    uv run --no-project --with matplotlib --with numpy python training_source/project/experiments/multi_seed_eval/scripts/summarise.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parents[1]
ROOT = E.parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from make_readme_figures import THEMES, plt, style  # noqa: E402

ORDER = ["model_400", "A1", "A2", "A3", "C5s1", "C5s2", "C5s3"]
LABEL = {"model_400": "model_400 (course)", "A1": "A seed 1", "A2": "A seed 2", "A3": "A seed 3", "C5s1": "C5 seed 1", "C5s2": "C5 seed 2", "C5s3": "C5 seed 3"}
GROUP = {"A (3 training seeds)": ["A1", "A2", "A3"], "C5 (3 training seeds)": ["C5s1", "C5s2", "C5s3"]}


def main() -> None:
    items = [json.loads(f.read_text()) for f in sorted((E / "results" / "items").glob("*.json"))]
    seeds = sorted(set.intersection(*[{i["seed"] for i in items if i["policy"] == p} for p in ORDER]))
    per = {}
    for p in ORDER:
        rec = {i["seed"]: i for i in items if i["policy"] == p}
        m = lambda k: np.array([np.mean(rec[s]["per_env"][k]) for s in seeds])  # noqa: E731
        yaw = []
        for s in seeds:
            e = rec[s]["per_env"]
            yaw.append(sum(t * 2 * math.pi for t in e["turns"]) / sum(e["survival_s"]))
        per[p] = {"turns": m("turns"), "failure": m("failure"), "survival": m("survival_s"), "yaw": np.array(yaw)}
    for g, ps in GROUP.items():
        per[g] = {k: np.mean([per[p][k] for p in ps], axis=0) for k in ("turns", "failure", "survival", "yaw")}
    n_env = items[0]["num_envs"]
    f = lambda v, d=2, s=1.0: f"{v.mean() * s:.{d}f} ± {v.std(ddof=1) * s:.{d}f}"  # noqa: E731
    rows = ["model_400", "A (3 training seeds)", "C5 (3 training seeds)", *ORDER[1:]]
    md = [f"{len(seeds)} evaluation seeds ({seeds[0]}–{seeds[-1]}) × {n_env} episodes of 30 s per policy; real joint limits, random start grasps, full domain randomisation. "
          "Mean ± standard deviation over the evaluation seeds.", "",
          "| Policy | Turns in 30 s | Cube lost before 30 s | Time held (s) | Rotation speed while held (rad/s) |", "|---|---|---|---|---|"]
    out = {"seeds": seeds, "num_envs": n_env, "rows": {}}
    for p in rows:
        v = per[p]
        md.append(f"| {LABEL.get(p, p)} | {f(v['turns'])} | {f(v['failure'], 1, 100)} % | {f(v['survival'], 1)} | {f(v['yaw'])} |")
        out["rows"][p] = {k: {"mean": float(x.mean()), "std": float(x.std(ddof=1)), "per_seed": [round(float(y), 4) for y in x]} for k, x in v.items()}
    for a, b in (("C5 (3 training seeds)", "model_400"), ("C5 (3 training seeds)", "A (3 training seeds)")):
        d = per[a]["turns"] - per[b]["turns"]
        se = d.std(ddof=1) / math.sqrt(len(d))
        out[f"{a} - {b}"] = {"mean": float(d.mean()), "se": float(se), "wins": int((d > 0).sum()), "n": len(d), "ratio": float(per[a]["turns"].mean() / per[b]["turns"].mean())}
        md += ["", f"{a} vs {LABEL.get(b, b)}: {d.mean():+.2f} ± {se:.2f} (s.e.) turns, higher on {int((d > 0).sum())} of {len(d)} evaluation seeds, {per[a]['turns'].mean() / per[b]['turns'].mean():.1f}×."]
    (E / "results" / "summary.md").write_text("\n".join(md) + "\n")
    (E / "results" / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\n".join(md))

    show = ["model_400", "A (3 training seeds)", "C5 (3 training seeds)"]
    names = ["model_400\n(course)", "A\n(baseline PPO)", "C5\n(ours)"]
    for tn, th in THEMES.items():
        style(th)
        fig, ax = plt.subplots(1, 3, figsize=(11, 3.7), gridspec_kw=dict(wspace=0.28))
        for a, (k, title, sc, d) in zip(ax, (("turns", "Turns in 30 s", 1, 2), ("failure", "Cube lost before 30 s (%)", 100, 0), ("yaw", "Speed while held (rad/s)", 1, 2))):
            for i, (p, c) in enumerate(zip(show, ("REF", "A", "C5"))):
                v = per[p][k] * sc
                a.bar(i, v.mean(), width=0.56, color=th[c], zorder=2)
                a.errorbar(i, v.mean(), yerr=v.std(ddof=1), color=th["ink2"], lw=1.4, capsize=4, zorder=3)
                a.scatter(i + np.linspace(-0.2, 0.2, v.size), v, s=9, color=th["ink"], alpha=0.45, zorder=4, linewidths=0)
                a.annotate(f"{v.mean():.{d}f}", (i, max(v.max(), v.mean() + v.std(ddof=1))), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9.5, color=th["ink"])
            a.set_xticks(range(3), names)
            a.tick_params(axis="x", length=0)
            a.set_ylim(0, None)
            a.margins(y=0.16)
            a.set_title(title)
            a.grid(axis="y")
            a.set_axisbelow(True)
        fig.text(0.01, 0.01, f"Simulation, real joint limits: {len(seeds)} evaluation seeds × {n_env} episodes per policy (A, C5: three training seeds each). Bars: mean; whiskers: ± 1 s.d. over "
                 "evaluation seeds; dots: one evaluation seed.", fontsize=7.5, color=th["muted"])
        fig.subplots_adjust(left=0.05, right=0.99, top=0.88, bottom=0.22)
        fig.savefig(ROOT / "docs" / "figures" / "readme" / f"multi_seed{'_dark' if tn == 'dark' else ''}.png", dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    main()
