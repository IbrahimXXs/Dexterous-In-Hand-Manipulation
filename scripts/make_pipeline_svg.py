#!/usr/bin/env python3
"""Pipeline figure of the main page (transparent SVG, light and dark) -> docs/figures/readme/pipeline{,_dark}.svg

    python3 scripts/make_pipeline_svg.py
"""

from __future__ import annotations

import math
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures" / "readme"
THEMES = {
    "light": dict(ink="#0b0b0b", ink2="#4a4945", muted="#898781", line="#6f6d67", sim="#2a78d6", hand="#1baf7a", cam="#d9601f", tint=0.07, face="#ffffff"),
    "dark": dict(ink="#f0efec", ink2="#c9c8c2", muted="#9b9992", line="#9b9992", sim="#5aa2f0", hand="#34c78f", cam="#f08a4f", tint=0.12, face="#1a1a19"),
}
FONT = "'Helvetica Neue', Helvetica, Arial, sans-serif"
CW, GAP, TOP, CH = 270, 84, 46, 404
W, H = 5 * CW + 4 * GAP + 4, 526


def cube(cx: float, cy: float, s: float, c: str, fill: float = 0.16, sw: float = 2.4, yaw: float = 0.0) -> str:
    """Isometric cube of edge s (yaw in degrees about the vertical)."""
    p = []
    for z in (1, -1):
        for k in range(4):
            a = math.radians(45 + 90 * k + yaw)
            p.append((cx + s * math.cos(a), cy + s * math.sin(a) * 0.5 - z * s * 0.6))
    top, bot = p[:4], p[4:]
    f = lambda q: " ".join(f"{x:.1f},{y:.1f}" for x, y in q)  # noqa: E731
    front = sorted(range(4), key=lambda i: -(top[i][1] + top[(i + 1) % 4][1]))[:2]
    o = f'<g stroke="{c}" stroke-width="{sw}" stroke-linejoin="round" fill="{c}">'
    o += f'<polygon points="{f(top)}" fill-opacity="{fill * 2}"/>'
    for i in front:
        j = (i + 1) % 4
        o += f'<polygon points="{f([top[i], top[j], bot[j], bot[i]])}" fill-opacity="{fill}"/>'
    return o + "</g>"


def icon_train(x: float, y: float, c: str, t: dict) -> str:
    o = ""
    for r in range(3):
        for k in range(3):
            o += cube(x - 74 + k * 40, y - 36 + r * 37, 13, c, 0.14, 1.7, yaw=25 * (r * 3 + k))
    ax, ay = x + 32, y + 50
    o += f'<path d="M{ax},{y - 52} V{ay} H{ax + 70}" fill="none" stroke="{t["line"]}" stroke-width="2"/>'
    o += f'<path d="M{ax + 3},{ay - 4} C{ax + 16},{ay - 10} {ax + 18},{y - 26} {ax + 36},{y - 34} S{ax + 58},{y - 42} {ax + 68},{y - 43}" fill="none" stroke="{c}" stroke-width="3.6" stroke-linecap="round"/>'
    o += f'<path d="M{ax + 3},{ay - 4} C{ax + 22},{ay - 8} {ax + 26},{y + 2} {ax + 42},{y - 6} S{ax + 60},{y - 12} {ax + 68},{y - 12}" fill="none" stroke="{t["muted"]}" stroke-width="2.4" stroke-linecap="round"/>'
    return o


def icon_hand(x: float, y: float, c: str, t: dict) -> str:
    o = f'<g stroke="{c}" stroke-width="2.4" fill="{c}" fill-opacity="0.12" stroke-linejoin="round">'
    o += f'<rect x="{x - 46}" y="{y - 60}" width="92" height="50" rx="9"/>'
    for k, fx in enumerate((-44, -13, 18)):  # three fingers
        for j in range(3):
            o += f'<rect x="{x + fx}" y="{y - 5 + j * 24}" width="26" height="20" rx="5"/>'
    for j in range(3):  # thumb
        o += f'<rect x="{x - 100 + j * 18}" y="{y - 50 + j * 4}" width="15" height="22" rx="4"/>'
    o += "</g>"
    for fx in (-31, 0, 31):
        for j in range(3):
            o += f'<circle cx="{x + fx}" cy="{y + 5 + j * 24}" r="3.2" fill="{c}"/>'
    o += cube(x, y - 22, 25, t["cam"], 0.22, 2.4, yaw=18)
    o += f'<path d="M{x + 60},{y - 18} a46,24 0 0 1 -18,32" fill="none" stroke="{t["cam"]}" stroke-width="3" stroke-linecap="round"/>'
    o += f'<path d="M{x + 53},{y + 14} l-13,2 l7,-12" fill="none" stroke="{t["cam"]}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
    return o


def icon_phone(x: float, y: float, c: str, t: dict) -> str:
    o = f'<rect x="{x - 66}" y="{y - 64}" width="72" height="130" rx="13" fill="{c}" fill-opacity="0.08" stroke="{c}" stroke-width="3"/>'
    o += f'<rect x="{x - 42}" y="{y - 58}" width="24" height="6" rx="3" fill="{c}"/>'
    l, r, u, d = x - 57, x - 3, y - 42, y + 24
    for sx, sy, dx, dy in ((l, u, 1, 1), (r, u, -1, 1), (l, d, 1, -1), (r, d, -1, -1)):
        o += f'<path d="M{sx},{sy + 13 * dy} V{sy} H{sx + 13 * dx}" fill="none" stroke="{c}" stroke-width="2.6" stroke-linecap="round"/>'
    o += cube(x - 30, y - 6, 16, c, 0.18, 2, yaw=20)
    o += f'<circle cx="{x - 30}" cy="{y + 47}" r="10" fill="none" stroke="{c}" stroke-width="2.4"/><circle cx="{x - 30}" cy="{y + 47}" r="6" fill="#d03b3b"/>'
    for k, rad in enumerate((20, 36, 52)):
        a = math.radians(38)
        o += f'<path d="M{x + 18 + rad * math.cos(a):.1f},{y - rad * math.sin(a):.1f} A{rad},{rad} 0 0 1 {x + 18 + rad * math.cos(a):.1f},{y + rad * math.sin(a):.1f}" fill="none" stroke="{c}" stroke-width="3.4" stroke-linecap="round" opacity="{1 - 0.22 * k:.2f}"/>'
    o += f'<circle cx="{x + 22}" cy="{y}" r="4.5" fill="{c}"/>'
    return o


def icon_track(x: float, y: float, c: str, t: dict) -> str:
    o = f'<rect x="{x - 88}" y="{y - 62}" width="176" height="106" rx="9" fill="{c}" fill-opacity="0.07" stroke="{c}" stroke-width="3"/>'
    o += f'<path d="M{x - 18},{y + 44} L{x - 24},{y + 62} H{x + 24} L{x + 18},{y + 44} M{x - 46},{y + 63} H{x + 46}" fill="none" stroke="{c}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>'
    o += cube(x - 24, y - 4, 32, c, 0.12, 2.4, yaw=22)
    o += f'<rect x="{x - 73}" y="{y - 52}" width="98" height="86" fill="none" stroke="{t["muted"]}" stroke-width="1.6" stroke-dasharray="5 4"/>'
    cx, cy = x - 24, y - 20
    for dx, dy, col in ((30, 14, "#d03b3b"), (-26, 16, "#0ca30c"), (0, -32, "#2a78d6")):
        n = math.hypot(dx, dy)
        ux, uy = dx / n, dy / n
        o += f'<path d="M{cx},{cy} L{cx + dx},{cy + dy} M{cx + dx - 8 * ux + 5 * uy:.1f},{cy + dy - 8 * uy - 5 * ux:.1f} L{cx + dx},{cy + dy} L{cx + dx - 8 * ux - 5 * uy:.1f},{cy + dy - 8 * uy + 5 * ux:.1f}" stroke="{col}" stroke-width="3" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
    for j, w in enumerate((46, 34, 46, 28)):
        o += f'<rect x="{x + 36}" y="{y - 46 + j * 21}" width="{w * 0.9:.0f}" height="8" rx="4" fill="{c}" fill-opacity="{0.75 if j % 2 == 0 else 0.4}"/>'
    return o


def icon_state(x: float, y: float, c: str, t: dict) -> str:
    cx, cy, r = x - 46, y - 2, 46
    o = f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{c}" fill-opacity="0.07" stroke="{t["muted"]}" stroke-width="2.2"/>'
    for k in range(12):
        a = math.radians(30 * k)
        o += f'<line x1="{cx + (r - 7) * math.cos(a):.1f}" y1="{cy + (r - 7) * math.sin(a):.1f}" x2="{cx + r * math.cos(a):.1f}" y2="{cy + r * math.sin(a):.1f}" stroke="{t["muted"]}" stroke-width="2"/>'
    e = math.radians(200)
    o += f'<path d="M{cx},{cy - 31} A31,31 0 1 1 {cx + 31 * math.sin(e):.1f},{cy - 31 * math.cos(e):.1f}" fill="none" stroke="{c}" stroke-width="5.5" stroke-linecap="round"/>'
    o += f'<line x1="{cx}" y1="{cy}" x2="{cx + 27 * math.sin(e):.1f}" y2="{cy - 27 * math.cos(e):.1f}" stroke="{c}" stroke-width="3.6" stroke-linecap="round"/><circle cx="{cx}" cy="{cy}" r="5" fill="{c}"/>'
    ax, ay = x + 20, y + 44
    o += f'<path d="M{ax},{y - 50} V{ay} H{ax + 80}" fill="none" stroke="{t["line"]}" stroke-width="2"/>'
    o += f'<path d="M{ax + 4},{ay - 6} l12,-5 l9,2 l10,-16 l10,-3 l8,-14 l11,-1 l9,-17 l5,-4" fill="none" stroke="{c}" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round"/>'
    return o


CARDS = [
    ("sim", "Train the policy", icon_train, ["PPO, 4096 hands in MJLab", "Real joint limits, our reward", "Motor fitted to our hand"]),
    ("hand", "Deploy on the hand", icon_hand, ["Joint readings in, 20 Hz", "16 joint steps out", "Shadow run, safety guards"]),
    ("cam", "asMagic app", icon_phone, ["iPhone films the trial", "Records the session data", "Live feed to the computer"]),
    ("cam", "Live cube tracking", icon_track, ["Real time on the computer", "Markers in every frame", "6D cube pose"]),
    ("cam", "Cube state results", icon_state, ["Turns, speed, top face", "Time held in the hand", "When and where it is lost"]),
]
LINKS = ["checkpoint", "motion", "live video", "cube pose"]
LANES = [("sim", "SIMULATION", 0, 0), ("hand", "REAL HAND", 1, 1), ("cam", "MEASUREMENT", 2, 4)]


def build(t: dict) -> str:
    x0 = lambda i: 2 + i * (CW + GAP)  # noqa: E731
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="{FONT}" role="img" aria-label="Pipeline: train the policy, deploy on the LEAP Hand, asMagic app live video feed, live cube tracking, cube state results, feedback to training">']
    for key, name, a, b in LANES:
        l, r, m = x0(a), x0(b) + CW, (x0(a) + x0(b) + CW) / 2
        half = len(name) * 6.6 + 16
        o.append(f'<path d="M{l},30 V18 H{m - half:.0f} M{m + half:.0f},18 H{r} V30" fill="none" stroke="{t[key]}" stroke-width="2.4"/>')
        o.append(f'<text x="{m}" y="24" text-anchor="middle" font-size="18" font-weight="700" letter-spacing="2" fill="{t[key]}">{name}</text>')
    for i, (key, title, icon, lines) in enumerate(CARDS):
        c, x, cx = t[key], x0(i), x0(i) + CW / 2
        o.append(f'<rect x="{x}" y="{TOP}" width="{CW}" height="{CH}" rx="16" fill="{c}" fill-opacity="{t["tint"]}" stroke="{c}" stroke-width="2.6"/>')
        o.append(f'<circle cx="{x + 30}" cy="{TOP + 36}" r="17" fill="{c}"/><text x="{x + 30}" y="{TOP + 43}" text-anchor="middle" font-size="20" font-weight="700" fill="{t["face"]}">{i + 1}</text>')
        o.append(f'<text x="{x + 56}" y="{TOP + 43}" font-size="20.5" font-weight="700" fill="{t["ink"]}">{title}</text>')
        o.append(icon(cx, TOP + 152, c, t))
        o.append(f'<line x1="{x + 20}" y1="{TOP + 252}" x2="{x + CW - 20}" y2="{TOP + 252}" stroke="{c}" stroke-opacity="0.45" stroke-width="1.6"/>')
        for j, s in enumerate(lines):
            y = TOP + 292 + j * 38
            o.append(f'<circle cx="{x + 25}" cy="{y - 6}" r="3.6" fill="{c}"/><text x="{x + 38}" y="{y}" font-size="18" fill="{t["ink2"]}">{s}</text>')
    for i, lab in enumerate(LINKS):
        a, b, y = x0(i) + CW + 6, x0(i + 1) - 7, TOP + 160
        o.append(f'<path d="M{a},{y} H{b - 8}" stroke="{t["line"]}" stroke-width="3.4"/><path d="M{b - 14},{y - 9} L{b},{y} L{b - 14},{y + 9} Z" fill="{t["line"]}"/>')
        o.append(f'<text x="{(a + b) / 2}" y="{y - 16}" text-anchor="middle" font-size="14.5" font-style="italic" fill="{t["ink2"]}">{lab}</text>')
    y, l, r, yb = 506, x0(0) + CW / 2, x0(4) + CW / 2, TOP + CH
    txt, half = "Feedback: the measured motor response and failures guide the next training", 330
    m = (l + r) / 2
    o.append(f'<path d="M{r},{yb + 4} V{y - 14} Q{r},{y} {r - 14},{y} H{m + half} M{m - half},{y} H{l + 14} Q{l},{y} {l},{y - 14} V{yb + 16}" fill="none" stroke="{t["line"]}" stroke-width="3" stroke-dasharray="9 6"/>')
    o.append(f'<path d="M{l - 9},{yb + 19} L{l},{yb + 5} L{l + 9},{yb + 19} Z" fill="{t["line"]}"/>')
    o.append(f'<text x="{m}" y="{y + 6}" text-anchor="middle" font-size="18" font-style="italic" fill="{t["ink2"]}">{txt}</text>')
    o.append("</svg>")
    return "\n".join(o)


if __name__ == "__main__":
    for name, th in THEMES.items():
        f = OUT / f"pipeline{'' if name == 'light' else '_dark'}.svg"
        f.write_text(build(th) + "\n")
        print(f)
