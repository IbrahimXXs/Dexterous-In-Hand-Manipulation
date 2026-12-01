#!/usr/bin/env python3
"""Outcome and loss time of every filmed run -> data/real_paths.json.

* RealSense (30 Nov): a run that ended early lost the grasp when the cube arrived within 22 mm of where it finally rested.
* asMagic (20-25 Nov): the loss time is asMagic's own "cube lost" label; runs without a label use the arrival rule.
* Guard stops are not losses; damaged clips are cut where they end; full 60-s runs without a label are held.
* Rest side: wrist x < -60 mm, ring side y > 65, thumb/index side y < 0, fingertips x > 10.

    python3 .../losses.py ASMAGIC_DIR
"""

from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parents[1]
POL = {"C5-seed1": "C5s1", "C5-seed3": "C5s3", "A3": "A3", "M400": "M400", "P0": "P0", "R1": "R1", "C5s3": "C5s3", "C5s3F": "C5s3F"}


def resample(t, w, dt=0.1):
  ok = ~np.isnan(w[:, 0])
  t, w = t[ok], w[ok]
  if len(t) < 5:
    return None
  g = np.arange(t[0], t[-1], dt)
  x = np.array([np.median(w[np.abs(t - s) <= 0.3], 0) if (np.abs(t - s) <= 0.3).sum() >= 2 else [np.nan] * 2 for s in g])
  ok = ~np.isnan(x[:, 0])
  return g[ok], x[ok]


def arrival(t, w):
  rest = np.median(w[t > t[-1] - 0.8], 0)
  far = np.where(np.linalg.norm(w - rest, axis=1) > 22)[0]
  return float(t[min(far[-1] + 1, len(t) - 1)] if len(far) else t[0]), rest


def main():
  out = []
  z = np.load(E / "data" / "realsense_paths.npz")
  for name in z.files:
    t, w = resample(z[name][:, 0], z[name][:, 1:3])
    _, pol, ma, end = name.split("_")[:4]
    kind, tl, rest = ("held", None, None) if end == "held60s" else ("guard", None, None) if end == "safetystop" else ("lost", *arrival(t, w))
    out.append(dict(id="30Nov_" + name, source="RealSense 30 Nov", policy=POL[pol], result=end, outcome=kind, t=t, w=w, t_loss=tl, rest=rest))
  z = np.load(E / "data" / "asmagic_paths.npz")
  for row in csv.DictReader(open(os.path.join(sys.argv[1], "videos_index.csv"))):
    k = row["file"]
    if k + "|t" not in z.files or row["policy"] not in POL or row["img"] in ("IMG_5676",):  # 5676 = same attempt as 5677
      continue
    T, w, S = z[k + "|t"], z[k + "|xy"], z[k + "|state"]
    run = np.where(S == "run")[0]
    if not len(run):
      continue
    i0, i1 = run[0], run[-1]
    label = T[i1] - T[i0] if (np.where(S == "lost")[0] > i1).sum() >= 8 else None
    sel = slice(i0, min(len(S), i1 + 30))
    x = resample(T[sel] - T[i0], w[sel])
    if x is None:
      continue
    t, p = x
    kind, tl, rest = "held", None, None
    if "PARTIAL" in k:
      kind = "cut"
    elif row["result"] == "safetystop":
      kind = "guard"
    elif label is not None and label < 59.5:
      a = p[(t > label + 0.8) & (t < label + 2.6)]
      kind, tl, rest = "lost", float(label), np.median(a, 0) if len(a) else p[-1]
    elif label is None and row["result"] != "held60s":
      kind, (tl, rest) = "lost", arrival(t, p)
    out.append(dict(id=os.path.basename(k)[:-4], source=row["session"], policy=POL[row["policy"]], result=row["result"], outcome=kind, t=t, w=p, t_loss=tl, rest=rest))
  js = []
  for r in out:
    f = r["rest"]
    side = None if f is None else "wrist" if f[0] < -60 else "ring side" if f[1] > 65 else "thumb/index side" if f[1] < 0 else "fingertips" if f[0] > 10 else "still over the palm"
    js.append({k: r[k] for k in ("id", "source", "policy", "result", "outcome")} | {
      "t_loss": None if r["t_loss"] is None else round(r["t_loss"], 2), "rest": None if f is None else [round(float(v), 1) for v in f], "side": side,
      "t": [round(float(v), 2) for v in r["t"]], "x": [round(float(v), 1) for v in r["w"][:, 0]], "y": [round(float(v), 1) for v in r["w"][:, 1]]})
  (E / "data" / "real_paths.json").write_text(json.dumps(js))
  for p in ("M400", "A3", "R1", "P0", "C5s1", "C5s3", "C5s3F"):
    q = [r for r in js if r["policy"] == p]
    print(p, len(q), dict(Counter(r["outcome"] for r in q)), dict(Counter(r["side"] for r in q if r["side"])))


if __name__ == "__main__":
  main()
