#!/usr/bin/env python3
"""Lost-grasp maps: where on the hand each policy keeps the cube and where it loses it.

Hand frame (mm): x along the fingers (positive = fingertips), y from index to ring, origin as in the MuJoCo hand model.
Real paths: data/real_paths.json (scripts/track_*.py); simulation paths: data/sim_paths.npz (scripts/collect_sim.py).

* hold area  = smallest area holding 80 % of the cube positions before a loss (or of the whole run when held);
* loss area  = positions from which the grasp is lost within 2 s in at least half of the visits
               (Gaussian kernel, 7 mm; 8 mm in simulation; areas visited for less than 0.3 s are not drawn).

    uv run --no-project --with matplotlib --with numpy --with opencv-python-headless --with mujoco python .../figure.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parents[1]
ROOT = E.parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from make_readme_figures import THEMES, plt, style  # noqa: E402

POL = ["M400", "A3", "R1", "P0", "C5s1", "C5s3", "C5s3F"]
NAME = {"M400": "model_400\n(course)", "A3": "A seed 3", "R1": "R1", "P0": "P0", "C5s1": "C5 seed 1", "C5s3": "C5 seed 3", "C5s3F": "C5s3-F"}
GX, GY = np.meshgrid(np.arange(-150, 126, 3.0), np.arange(-110, 141, 3.0), indexing="ij")
GRID = np.c_[GX.ravel(), GY.ravel()]
W = 2.0


def kde(p: np.ndarray, sig: float, w: np.ndarray | None = None) -> np.ndarray:
    z = np.zeros(len(GRID))
    w = np.ones(len(p)) if w is None else w
    for i in range(0, len(p), 2000):
        d = ((GRID[:, None] - p[None, i:i + 2000]) ** 2).sum(-1)
        z += (np.exp(-d / (2 * sig * sig)) * w[None, i:i + 2000]).sum(1)
    return (z / (2 * np.pi * sig * sig)).reshape(GX.shape)


def areas(runs: list[dict], sig: float, dt: float):
    """hold density level, hazard map, visited mask."""
    hold, near, allp = [], [], []
    for r in runs:
        p, t = np.c_[r["x"], r["y"]], np.asarray(r["t"])
        if r["t_loss"] is None:
            hold.append(p)
            allp.append(p)
            continue
        pre, post = t < r["t_loss"], (t >= r["t_loss"]) & (t <= r["t_loss"] + 1.0)
        nl = (t >= r["t_loss"] - W) & (t <= r["t_loss"] + 1.0)
        hold.append(p[pre & ~nl])
        near.append(p[nl])
        allp.append(p[pre | post])
    hold = np.vstack(hold)
    den = kde(np.vstack(allp), sig)
    num = kde(np.vstack(near), sig) if near else np.zeros_like(den)
    visited = den * dt * (2 * np.pi * sig * sig) > 0.3
    hz = np.where(visited, num / np.maximum(den, 1e-12), np.nan)
    h = kde(hold, sig) if len(hold) else np.zeros_like(den)
    s = np.sort(h.ravel())[::-1]
    lev = s[np.searchsorted(np.cumsum(s) / s.sum(), 0.8)] if h.sum() > 0 else np.inf
    return h, lev, hz


def time_held(rs: list[dict], cap: float) -> np.ndarray:
    """Seconds until the grasp is lost; a run held to the end counts as ``cap``."""
    return np.array([cap if r["t_loss"] is None else min(cap, r["t_loss"]) for r in rs])


def directions(lost: list[dict]) -> dict[str, float]:
    """Share of the simulated losses by the main direction of the shift from the start position."""
    c = Counter()
    for r in lost:
        dx, dy = r["x"][-1] - r["x"][0], r["y"][-1] - r["y"][0]
        c[("wrist" if dx < 0 else "fingertips") if abs(dx) >= abs(dy) else ("ring side" if dy > 0 else "thumb/index side")] += 1
    return {k: c[k] / len(lost) for k in ("wrist", "ring side", "thumb/index side", "fingertips")}


def hand_outline():
    """Top-view boxes of the hand model (flat): list of 4-corner polygons (mm)."""
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "scene_right_mbzuai_cube.xml"))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cube, out = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube"), []
    from itertools import product

    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_bodyid[g] in (0, cube):
            continue
        M, c = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        size = m.geom_size[g] if m.geom_type[g] == 6 else m.geom_rbound[g] * np.array([0.6, 0.6, 0.6])
        v = np.array([c + M @ (np.array(s) * size) for s in product((-1, 1), repeat=3)])[:, :2] * 1000
        lo, hi = v.min(0), v.max(0)
        out.append((lo, hi))
    return out


def load_sim() -> dict[str, list[dict]]:
    f = E / "data" / "sim_paths.npz"
    if not f.exists():
        return {}
    z = np.load(f, allow_pickle=True)
    out = {}
    for p in POL:
        if f"{p}_xy" not in z:
            continue
        xy, end, dt = z[f"{p}_xy"].astype(float), z[f"{p}_end"], float(z["dt"])
        out[p] = []
        for i in range(xy.shape[1]):
            n = xy.shape[0] if end[i] < 0 else max(2, min(xy.shape[0], int(np.ceil(end[i] * 0.05 / dt))))
            t = np.arange(n) * dt
            out[p].append({"x": xy[:n, i, 0], "y": xy[:n, i, 1], "t": t, "t_loss": None if end[i] < 0 else float(end[i] * 0.05)})
    return out


def main() -> None:
    real_all = json.loads((E / "data" / "real_paths.json").read_text())
    real = {p: [r for r in real_all if r["policy"] == p and r["outcome"] in ("held", "lost")] for p in POL}
    sim = load_sim()
    boxes = hand_outline()
    out, cache = {}, {}
    for tn, th in THEMES.items():
        style(th)
        rows = [("Simulation (30 s)", sim, 8.0, 0.2, 30.0)] if sim else []
        rows.append(("Real hand (60 s)", real, 7.0, 0.1, 60.0))
        fig, ax = plt.subplots(len(rows), len(POL), figsize=(15.2, 2.75 * len(rows) + 0.75), squeeze=False)
        for ri, (lab, data, sig, dt, cap) in enumerate(rows):
            for ci, p in enumerate(POL):
                a = ax[ri][ci]
                for lo, hi in boxes:
                    a.add_patch(plt.Rectangle((lo[1], lo[0]), hi[1] - lo[1], hi[0] - lo[0], facecolor=th["grid"], edgecolor="none", zorder=1))
                rs = data.get(p, [])
                if rs:
                    if (lab, p) not in cache:
                        cache[lab, p] = areas(rs, sig, dt)
                    h, lev, hz = cache[lab, p]
                    a.contourf(GY, GX, np.nan_to_num(hz, nan=0.0), levels=[0.5, 1.01], colors=[th["critical"]], alpha=0.55, zorder=3)
                    a.contourf(GY, GX, h, levels=[lev, h.max() * 1.01 + 1e-12], colors=[th["good"]], alpha=0.38, zorder=2)
                    a.contour(GY, GX, h, levels=[lev], colors=[th["good"]], linewidths=1.4, zorder=4)
                    lost = [r for r in rs if r["t_loss"] is not None]
                    if cap == 60.0:
                        q = np.array([r["rest"] for r in lost]) if lost else np.zeros((0, 2))
                        a.scatter(q[:, 1], q[:, 0], s=16, color=th["ink"], edgecolors=th["surface"], linewidths=0.8, zorder=6)
                    else:
                        q = np.array([[r["x"][-1], r["y"][-1]] for r in lost])
                        a.scatter(q[:, 1], q[:, 0], s=7, color=th["ink"], alpha=0.6, linewidths=0, zorder=6)
                    a.text(0.02, 0.02, f"held {100 * (1 - len(lost) / len(rs)):.0f}%, {time_held(rs, cap).mean():.0f} s", transform=a.transAxes, fontsize=8.5, color=th["ink2"])
                    out.setdefault(lab, {})[p] = {"runs": len(rs), "lost": len(lost), "held_ratio": 1 - len(lost) / len(rs), "time_held_s": [float(time_held(rs, cap).mean()), float(time_held(rs, cap).std(ddof=1))]}
                    if cap == 30.0:
                        out[lab][p] |= {"shift_at_loss_mm_median": float(np.median([np.hypot(r["x"][-1] - r["x"][0], r["y"][-1] - r["y"][0]) for r in lost])), "direction_at_loss": directions(lost)}
                else:
                    a.text(0.5, 0.5, "no data", transform=a.transAxes, ha="center", fontsize=8.5, color=th["muted"])
                a.set_xlim(-105, 135)
                a.set_ylim(122, -145)
                a.set_aspect("equal")
                a.set_xticks([])
                a.set_yticks([])
                for s in a.spines.values():
                    s.set_visible(False)
                if ri == 0:
                    a.set_title(NAME[p], fontsize=10.5, loc="center")
                if ci == 0:
                    a.set_ylabel(lab, fontsize=11, fontweight="bold", color=th["ink"])
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch

        fig.legend(handles=[Patch(facecolor=th["good"], alpha=0.45, label="hold area (80% of the time held)"),
                            Patch(facecolor=th["critical"], alpha=0.55, label="loss area (lost within 2 s in at least half of the visits)"),
                            Line2D([], [], marker="o", ls="", color=th["ink"], label="cube when the grasp was lost (simulation) or at rest after it (real hand)")],
                   loc="lower center", ncol=3, fontsize=9, frameon=False)
        fig.subplots_adjust(left=0.03, right=0.995, top=0.92, bottom=0.07, wspace=0.03, hspace=0.04)
        fig.savefig(E / "figures" / f"lost_grasp_maps{'_dark' if tn == 'dark' else ''}.png", dpi=160)
        plt.close(fig)

    # real photo overlay (RealSense, 30 Nov)
    import cv2

    z = np.load(E / "data" / "realsense_to_hand.npz")
    K, off = np.array([[908.8, 0, 644.4], [0, 908.3, 372.1], [0, 0, 1.0]]), np.array([440, 90])
    img = cv2.cvtColor(cv2.imread(str(E / "data" / "hand_empty.jpg")), cv2.COLOR_BGR2RGB)
    P = (z["R"] @ np.c_[GRID / 1000, np.full(len(GRID), 0.226)].T).T + z["t"]
    u = (K @ P.T).T
    u = u[:, :2] / u[:, 2:] - off
    UX, UY = u[:, 0].reshape(GX.shape), u[:, 1].reshape(GX.shape)
    px = lambda q: (lambda v: v[:, :2] / v[:, 2:] - off)((K @ ((z["R"] @ np.c_[np.asarray(q, float) / 1000, np.full(len(q), 0.226)].T).T + z["t"]).T).T)  # noqa: E731
    th = THEMES["light"]
    style(th)
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.95))
    for a, p in zip(ax, ("M400", "C5s3", "C5s3F")):
        rs = [r for r in real[p] if r["source"].startswith("Real")]
        h, lev, hz = areas(rs, 7.0, 0.1)
        a.imshow(np.clip(img * 0.72 + 70, 0, 255).astype(np.uint8))
        a.contourf(UX, UY, np.nan_to_num(hz, nan=0.0), levels=[0.5, 1.01], colors=["#ff3b30"], alpha=0.5)
        a.contourf(UX, UY, h, levels=[lev, h.max() * 1.01], colors=["#34c759"], alpha=0.38)
        a.contour(UX, UY, h, levels=[lev], colors=["#0b8a2f"], linewidths=1.6)
        lost = [r for r in rs if r["outcome"] == "lost"]
        q = px([r["rest"] for r in lost])
        a.scatter(q[:, 0], q[:, 1], s=26, color="white", edgecolors="black", linewidths=1.0, zorder=5)
        a.set_title({"M400": "model_400 (course)", "C5s3": "C5 seed 3", "C5s3F": "C5s3-F (ours, fitted motor)"}[p] + f": held {100 * (1 - len(lost) / len(rs)):.0f}%, {time_held(rs, 60.0).mean():.0f} s on average", fontsize=11.5)
        a.set_xlim(0, img.shape[1])
        a.set_ylim(img.shape[0] - 60, 0)
        a.axis("off")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig.legend(handles=[Patch(facecolor="#34c759", alpha=0.5, label="hold area (80% of the time with the cube held)"),
                        Patch(facecolor="#ff3b30", alpha=0.55, label="loss area (lost within 2 s in at least half of the visits)"),
                        Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="black", label="where a lost cube came to rest")],
               loc="lower center", ncol=3, fontsize=9.5, frameon=False)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.075, wspace=0.02)
    fig.savefig(E / "figures" / "lost_grasp_photo.png", dpi=150)
    plt.close(fig)
    (E / "data" / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
