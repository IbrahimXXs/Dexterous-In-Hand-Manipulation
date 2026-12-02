#!/usr/bin/env python3
"""Policy network and rotation reward of the main page (transparent SVG, light and dark)
-> docs/figures/readme/policy_reward{,_dark}.svg

Left: the PPO actor-critic (the same network in the course's model_400 and in our policies; only the output mapping
changed, clip -> tanh).  Right: the rotation reward against cube speed, course clip 0.25 rad/s against C5's 0.5 rad/s,
with the speeds A and C5 run at in the 20-seed evaluation (training_source/project/experiments/multi_seed_eval).
Text is drawn as outlines of Avenir Next (macOS), as in make_pipeline_svg.py.

    uv run --no-project --with fonttools --with uharfbuzz python scripts/make_policy_reward_svg.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_pipeline_svg import Text  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures" / "readme"
BLUE, GREEN, GREY = "#1f6fd1", "#14a06a", "#8b8f96"
THEMES = {
    "light": dict(ink="#15171a", ink2="#363a40", muted="#63686f", box="#e8f0fb", edge="#9dbdea", crit="#f2f4f7", critedge="#c5cad1", grid="#e3e6ea", arrow="#55595f", label="#6f747b"),
    "dark": dict(ink="#f0f2f5", ink2="#c6ccd4", muted="#98a1ac", box="#14243a", edge="#3d6bb0", crit="#1b2028", critedge="#3a414b", grid="#2a323c", arrow="#a3abb5", label="#a3abb5"),
}
W, H = 1800, 600


def speeds() -> tuple[float, float]:
    s = json.loads((ROOT / "training_source/project/experiments/multi_seed_eval/results/summary.json").read_text())["rows"]
    return s["A (3 training seeds)"]["yaw"]["mean"], s["C5 (3 training seeds)"]["yaw"]["mean"]


def build(th: dict) -> str:
    T, o = Text(), []

    def box(x, y, w, h, fill, edge, title, lines, tc, lc, size=28):
        o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="{fill}" stroke="{edge}" stroke-width="2.4"/>')
        o.append(T(x + w / 2, y + 52, title, 36, 700, tc, "middle"))
        for i, s in enumerate(lines):
            o.append(T(x + w / 2, y + 100 + i * 39, s, size, 400, lc, "middle"))

    def arrow(x1, y1, x2, y2):
        o.append(f'<path d="M{x1},{y1} L{x2 - 14},{y2}" stroke="{th["arrow"]}" stroke-width="3.4" fill="none"/><path d="M{x2 - 16},{y2 - 10} L{x2},{y2} L{x2 - 16},{y2 + 10} Z" fill="{th["arrow"]}"/>')

    # left: PPO actor-critic
    o.append(T(0, 34, "PPO actor-critic: the same network in model_400 and in ours", 31, 600, th["ink"]))
    box(0, 74, 300, 230, th["box"], th["edge"], "Input: 320", ["last 10 steps of", "16 joint angles", "+ 16 commands"], th["ink"], th["ink2"])
    arrow(300, 189, 372, 189)
    box(372, 74, 352, 230, BLUE, BLUE, "Actor MLP", ["512 · 512 · 256, ELU", "the policy that runs", "on the hand"], "#ffffff", "#e7efff")
    arrow(724, 189, 796, 189)
    box(796, 74, 330, 230, th["box"], th["edge"], "Output: 16", ["joint steps ≤ 1/24 rad,", "20 times a second"], th["ink"], th["ink2"])
    o.append(T(961, 254, "course: clipped at ±1", 24, 500, th["muted"], "middle") + T(961, 287, "ours: tanh", 28, 700, GREEN, "middle"))
    # critic, fed by the same input plus the simulator's state
    o.append(f'<path d="M150,304 V430 H358" stroke="{th["arrow"]}" stroke-width="3.4" fill="none" stroke-dasharray="10 7"/><path d="M356,420 L372,430 L356,440 Z" fill="{th["arrow"]}"/>')
    o.append(T(0, 478, "+ cube pose, speed,", 24, 500, th["muted"]) + T(0, 510, "size, mass, friction", 24, 500, th["muted"]))
    box(372, 336, 352, 230, th["crit"], th["critedge"], "Critic MLP", ["512 · 512 · 256, ELU", "scores each state;", "used in training only"], th["ink"], th["ink2"])
    # right: rotation reward against cube speed
    xa, ya = speeds()
    x0, x1, yt, yb = 1268, 1770, 110, 500
    X, Y = (lambda v: x0 + v / 0.64 * (x1 - x0)), (lambda v: yb - v / 0.58 * (yb - yt))
    o.append(T(1196, 34, "Rotation reward against cube speed", 31, 600, th["ink"]))
    for v in (0, 0.25, 0.5):
        o.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" stroke="{th["grid"]}" stroke-width="2"/>' + T(x0 - 14, Y(v) + 9, f"{v:g}", 26, 400, th["muted"], "end"))
    for v in (0, 0.2, 0.4, 0.6):
        o.append(T(X(v), yb + 38, f"{v:.1f}", 26, 400, th["muted"], "middle"))
    o.append(T((x0 + x1) / 2, yb + 82, "cube speed (rad/s)", 27, 400, th["ink2"], "middle"))
    o.append(f'<polyline points="{X(0):.1f},{Y(0):.1f} {X(0.25):.1f},{Y(0.25):.1f} {X(0.64):.1f},{Y(0.25):.1f}" fill="none" stroke="{GREY}" stroke-width="6" stroke-linejoin="round" stroke-linecap="round"/>')
    o.append(f'<polyline points="{X(0):.1f},{Y(0):.1f} {X(0.5):.1f},{Y(0.5):.1f} {X(0.64):.1f},{Y(0.5):.1f}" fill="none" stroke="{GREEN}" stroke-width="6.5" stroke-linejoin="round" stroke-linecap="round"/>')
    o.append(T(X(0.64), Y(0.5) - 16, "C5: up to 0.5", 27, 700, GREEN, "end") + T(X(0.64), Y(0.25) - 14, "course, A: 0.25 cap", 26, 600, th["label"], "end"))
    o.append(f'<circle cx="{X(xa):.1f}" cy="{Y(0.25):.1f}" r="9" fill="#fff" stroke="{BLUE}" stroke-width="4.5"/>' + T(X(xa) + 16, Y(0.25) + 38, f"A runs at {xa:.2f}", 26, 700, BLUE))
    o.append(f'<circle cx="{X(xc := min(ya, 0.5)):.1f}" cy="{Y(xc):.1f}" r="9" fill="#fff" stroke="{GREEN}" stroke-width="4.5"/>' + T(X(xc) - 18, Y(xc) - 22, f"C5 runs at {ya:.2f}", 26, 700, GREEN, "end"))
    glyphs = "".join(f'<path id="{k}" d="{v}"/>' for k, v in T.defs.items() if v)
    font = "" if T.ok else " font-family=\"'Avenir Next', 'Helvetica Neue', Helvetica, Arial, sans-serif\""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-4 0 {W + 8} {H}"{font} role="img" aria-label="Left: PPO actor-critic. Input of 320 joint numbers, actor MLP 512-512-256, '
            f'output of 16 joint steps; course clip, ours tanh; the critic is used in training only and also sees the cube state. Right: rotation reward against cube speed; the course reward '
            f'stops at 0.25 rad/s, C5 at 0.5; A runs at {xa:.2f} and C5 at {ya:.2f} rad/s."><defs>{glyphs}</defs>' + "\n".join(o) + "</svg>")


if __name__ == "__main__":
    for name, th in THEMES.items():
        f = OUT / f"policy_reward{'' if name == 'light' else '_dark'}.svg"
        f.write_text(build(th) + "\n")
        print(f.name, f"{f.stat().st_size / 1e3:.0f} kB")
