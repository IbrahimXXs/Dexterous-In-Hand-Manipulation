#!/usr/bin/env python3
"""Pipeline figure of the main page (transparent SVG, light and dark) -> docs/figures/readme/pipeline{,_dark}.svg

Photos, renders and the asMagic icon: docs/figures/source/pipeline/ (embedded in the SVG).  Text is drawn as outlines of
Avenir Next (macOS) so that it looks the same everywhere; without that font the script writes plain text instead.

    uv run --no-project --with fonttools --with uharfbuzz python scripts/make_pipeline_svg.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "docs" / "figures" / "source" / "pipeline", ROOT / "docs" / "figures" / "readme"
TTC = Path("/System/Library/Fonts/Avenir Next.ttc")
FACE = {400: "Avenir Next Regular", 500: "Avenir Next Medium", 600: "Avenir Next Demi Bold", 700: "Avenir Next Bold", "i": "Avenir Next Medium Italic"}
BLUE, GREEN, ORNG = "#1f6fd1", "#14a06a", "#dd6a1f"
THEMES = {
    "light": dict(ink="#15171a", ink2="#363a40", muted="#63686f", line="#6a6f76", tint=(0.10, 0.03), edge=0.5, card=0.10, plot="#ffffff", plotedge="#f0c9ae", grid="#ece4dd", curve="#dd6a1f"),
    "dark": dict(ink="#f0f2f5", ink2="#c6ccd4", muted="#98a1ac", line="#98a1ac", tint=(0.20, 0.07), edge=0.65, card=0.15, plot="#151b23", plotedge="#6b4a33", grid="#2a323c", curve="#f08a4f"),
}
W, H = 1800, 1030
LANES = [(0, 500, "Learning", BLUE), (542, 500, "Transfer", GREEN), (1084, 716, "Measurement", ORNG)]


class Text:
    """Shapes text with HarfBuzz and returns reusable outlines."""

    def __init__(self) -> None:
        self.defs: dict[str, str] = {}
        self.ok = False
        try:
            import uharfbuzz as hb
            from fontTools.pens.svgPathPen import SVGPathPen
            from fontTools.ttLib import TTCollection

            names = [f["name"].getDebugName(4) for f in TTCollection(str(TTC)).fonts]
            self.hb, self.pen, blob = hb, SVGPathPen, hb.Blob.from_file_path(str(TTC))
            self.tt = {k: TTCollection(str(TTC)).fonts[names.index(n)] for k, n in FACE.items()}
            self.face = {k: hb.Face(blob, names.index(n)) for k, n in FACE.items()}
            self.gs = {k: f.getGlyphSet() for k, f in self.tt.items()}
            self.ok = True
        except Exception as e:  # noqa: BLE001
            print("outlines not available, writing text:", e)

    def shape(self, s: str, w):
        buf = self.hb.Buffer()
        buf.add_str(s)
        buf.guess_segment_properties()
        self.hb.shape(self.hb.Font(self.face[w]), buf)
        return [(self.tt[w].getGlyphName(i.codepoint), p.x_advance, p.x_offset) for i, p in zip(buf.glyph_infos, buf.glyph_positions)]

    def width(self, s: str, size: float, w=400) -> float:
        return sum(a for _, a, _ in self.shape(s, w)) * size / 1000 if self.ok else 0.53 * size * len(s)

    def __call__(self, x: float, y: float, s: str, size: float, w=400, fill: str = "#000", anchor: str = "start") -> str:
        dx = {"start": 0.0, "middle": -0.5, "end": -1.0}[anchor] * self.width(s, size, w)
        if not self.ok:
            st = ' font-style="italic"' if w == "i" else ""
            return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{500 if w == "i" else w}"{st} text-anchor="{anchor}" fill="{fill}">{s}</text>'
        k, pen_x, o = size / 1000, 0, []
        for g, adv, off in self.shape(s, w):
            gid = f"g{w}-{g}".replace(".", "_")
            if gid not in self.defs:
                p = self.pen(self.gs[w])
                self.gs[w][g].draw(p)
                self.defs[gid] = p.getCommands()
            if self.defs[gid]:
                o.append(f'<use href="#{gid}" x="{pen_x + off}"/>')
            pen_x += adv
        return f'<g transform="translate({x + dx:.2f} {y:.2f}) scale({k:.5f} {-k:.5f})" fill="{fill}">{"".join(o)}</g>'


def uri(name: str) -> str:
    return "data:image/jpeg;base64," + base64.b64encode((SRC / name).read_bytes()).decode()


def rect(x, y, w, h, r, fill, extra="") -> str:
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" {extra}/>'


def build(th: dict) -> str:
    T, o, clips = Text(), [], []

    def image(name, x, y, w, h, r, align="xMidYMid"):
        cid = f"c{len(clips)}"
        clips.append(f'<clipPath id="{cid}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}"/></clipPath>')
        o.append(f'<image href="{uri(name)}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="{align} slice" clip-path="url(#{cid})"/>')

    def step(x, y, n, title, c):
        o.append(f'<circle cx="{x + 22}" cy="{y + 22}" r="22" fill="{c}"/>')
        o.append(T(x + 22, y + 32, str(n), 29, 600, "#fff", "middle"))
        o.append(T(x + 57, y + 34, title, 35, 600, th["ink"]))

    def chip(x, y, s):
        w = T.width(s, 24, 500) + 32
        o.append(rect(x, y - 42, round(w, 1), 42, 21, "#0c0f13", 'fill-opacity=".68"') + T(x + 16, y - 13, s, 24, 500, "#fff"))

    def bullets(x, y, lines, c):
        for i, s in enumerate(lines):
            o.append(f'<circle cx="{x + 6}" cy="{y + i * 41 - 9}" r="5.5" fill="{c}"/>' + T(x + 24, y + i * 41, s, 27, 400, th["ink2"]))

    grads = ""
    # feedback loop
    yb, xl, xr = 26, 250, 1442
    xm = (xl + xr) / 2
    s = "Feedback: the measured motor response and failures guide the next training"
    half = T.width(s, 28, "i") / 2 + 26
    o.append(f'<path d="M{xr},56 V{yb + 12} Q{xr},{yb} {xr - 12},{yb} H{xm + half:.0f} M{xm - half:.0f},{yb} H{xl + 12} Q{xl},{yb} {xl},{yb + 12} V46" fill="none" stroke="{th["line"]}" stroke-width="3.2" stroke-dasharray="11 8"/>')
    o.append(f'<path d="M{xl - 11},42 L{xl},58 L{xl + 11},42 Z" fill="{th["line"]}"/>' + T(xm, yb + 9, s, 28, "i", th["ink2"], "middle"))
    # panels and ribbons
    for k, (x, w, name, c) in enumerate(LANES):
        grads += f'<linearGradient id="p{k}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{c}" stop-opacity="{th["tint"][0]}"/><stop offset=".55" stop-color="{c}" stop-opacity="{th["tint"][1]}"/></linearGradient>'
        o.append(f'<path d="M{x},126 H{x + w} V{H - 18} Q{x + w},{H - 2} {x + w - 16},{H - 2} H{x + 16} Q{x},{H - 2} {x},{H - 18} Z" fill="url(#p{k})" stroke="{c}" stroke-opacity="{th["edge"]}" stroke-width="2.4"/>')
        y0, h, tip = 62, 66, 29
        tail = f"L{x + tip},{y0 + h / 2} Z" if k else "Z"
        d = f"M{x},{y0} H{x + w} L{x + w + tip},{y0 + h / 2} L{x + w},{y0 + h} H{x} {tail}" if k < 2 else f"M{x},{y0} H{x + w - 12} Q{x + w},{y0} {x + w},{y0 + 12} V{y0 + h} H{x} {tail}"
        o.append(f'<path d="{d}" fill="{c}"/>' + T(x + w / 2 + (8 if k else 4), y0 + 46, name, 40, 600, "#fff", "middle"))
    # 1 learning
    step(24, 150, 1, "Train in simulation", BLUE)
    image("simulated_hands.jpg", 24, 212, 452, 640, 16, "xMidYMax")
    chip(38, 838, "MuJoCo simulation")
    bullets(28, 896, ["PPO, 4096 hands in parallel", "Joint limits of the real hand", "Our reward, fitted motors"], BLUE)
    # 2 transfer
    step(566, 150, 2, "Deploy on the real hand", GREEN)
    image("real_hand.jpg", 566, 212, 452, 312, 16)
    chip(580, 510, "real hand")
    image("simulated_twin.jpg", 566, 540, 452, 312, 16)
    chip(580, 838, "simulated twin, same joints")
    bullets(570, 896, ["16 joints in, 16 joint steps out", "20 times per second", "Shadow run first, safety guards"], GREEN)
    # 3-5 measurement
    cx, cw, ch, ys = 1108, 668, 272, (150, 442, 734)
    for i, y in enumerate(ys):
        o.append(rect(cx, y, cw, ch, 16, ORNG, f'fill-opacity="{th["card"]}"'))
        if i:
            m = cx + cw / 2
            o.append(f'<path d="M{m - 15},{y - 15} L{m},{y - 4} L{m + 15},{y - 15}" fill="none" stroke="{ORNG}" stroke-width="4.6" stroke-linecap="round" stroke-linejoin="round"/>')
    # 3 record
    y = ys[0]
    step(cx + 22, y + 20, 3, "Record", ORNG)
    image("asmagic_icon.jpg", cx + 22, y + 90, 82, 82, 18.5)
    o.append(T(cx + 120, y + 124, "asMagic", 28, 600, th["ink"]) + T(cx + 120, y + 160, "4K, 30 fps", 24, 400, th["ink2"]) + T(cx + 22, y + 222, "on an iPhone 17 Pro", 25, 400, th["ink2"]))
    px, py = cx + 268, y + 22
    o.append(rect(px, py, 380, 228, 36, "#17181b", 'stroke="#4a5058" stroke-width="2"') + rect(px + 92, py - 5, 54, 6, 2, "#17181b") + rect(px + 236, py + 227, 70, 6, 2, "#17181b"))
    image("phone_view.jpg", px + 14, py + 14, 352, 200, 24)
    o.append(rect(px + 24, py + 84, 19, 60, 9.5, "#17181b") + rect(px + 262, py + 26, 92, 38, 19, "#000", 'fill-opacity=".66"') + f'<circle cx="{px + 281}" cy="{py + 45}" r="8" fill="#ff3b30"/>' + T(px + 296, py + 53, "REC", 23, 600, "#fff"))
    # 4 track
    y = ys[1]
    step(cx + 22, y + 20, 4, "Track", ORNG)
    for i, s in enumerate(("on the computer:", "ArUco markers,", "6D cube pose")):
        o.append(T(cx + 22, y + 122 + i * 40, s, 27, 400, th["ink2"]))
    px, py = cx + 270, y + 16
    o.append(rect(px, py, 376, 222, 13, "#17181b", 'stroke="#4a5058" stroke-width="2"'))
    image("tracking_dashboard.jpg", px + 10, py + 10, 356, 200, 5)
    o.append(f'<path d="M{px - 18},{py + 222} H{px + 394} L{px + 382},{py + 238} Q{px + 380},{py + 241} {px + 374},{py + 241} H{px + 2} Q{px - 4},{py + 241} {px - 6},{py + 238} Z" fill="#9aa0a8"/>' + rect(px + 150, py + 222, 76, 8, 4, "#7c828a"))
    # 5 read
    y = ys[2]
    step(cx + 22, y + 20, 5, "Read", ORNG)
    for i, s in enumerate(("the cube state:", "turns, speed, tilt,", "time held, losses")):
        o.append(T(cx + 22, y + 122 + i * 40, s, 27, 400, th["ink2"]))
    px, py, pw, ph = cx + 268, y + 20, 380, 232
    o.append(rect(px, py, pw, ph, 16, th["plot"], f'stroke="{th["plotedge"]}" stroke-width="2"'))
    d = json.loads((SRC / "turns_curve.json").read_text())
    x0, x1, yt, yb2 = px + 46, px + pw - 34, py + 62, py + ph - 42
    X, Y = (lambda t: x0 + t / 60 * (x1 - x0)), (lambda v: yb2 - v / 4 * (yb2 - yt))
    for v in (0, 1, 2, 3, 4):
        o.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" stroke="{th["grid"]}" stroke-width="1.6"/>' + T(x0 - 10, Y(v) + 7, str(v), 20, 400, th["muted"], "end"))
    for v in (0, 30, 60):
        o.append(T(X(v), yb2 + 28, f"{v} s" if v == 60 else str(v), 20, 400, th["muted"], "middle"))
    pts = [(X(t), Y(v)) for t, v in zip(d["t"], d["turns"])]
    line = " ".join(f"{a:.1f},{b:.1f}" for a, b in pts)
    o.append(f'<polygon points="{x0},{Y(0):.1f} {line} {pts[-1][0]:.1f},{Y(0):.1f}" fill="{th["curve"]}" fill-opacity=".16"/><polyline points="{line}" fill="none" stroke="{th["curve"]}" stroke-width="5" stroke-linejoin="round" stroke-linecap="round"/><circle cx="{pts[-1][0]:.1f}" cy="{pts[-1][1]:.1f}" r="7.5" fill="{th["curve"]}"/>')
    o.append(T(px + 22, py + 42, "3.8 turns", 31, 700, th["ink"]) + T(px + 178, py + 42, "in 60 s", 25, 500, th["curve"]))
    glyphs = "".join(f'<path id="{k}" d="{v}"/>' for k, v in T.defs.items() if v)
    font = "" if T.ok else " font-family=\"'Avenir Next', 'Helvetica Neue', Helvetica, Arial, sans-serif\""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-2 0 {W + 4} {H}"{font} role="img" aria-label="Pipeline: 1 train in simulation, 2 deploy on the real hand, 3 record with asMagic, '
            f'4 track the cube, 5 read the cube state; feedback to the next training"><defs>{grads}{"".join(clips)}{glyphs}</defs>' + "\n".join(o) + "</svg>")


if __name__ == "__main__":
    for name, th in THEMES.items():
        f = OUT / f"pipeline{'' if name == 'light' else '_dark'}.svg"
        f.write_text(build(th) + "\n")
        print(f.name, f"{f.stat().st_size / 1e6:.2f} MB")
