#!/usr/bin/env python3
"""Cube path on the hand from the asMagic session videos (20, 24 and 25 Nov).

asMagic draws its tracked cube as a cyan wireframe and shows the run state (ramp, policy running, cube lost).
1. One reference frame per session (hand flat, cube placed): the wireframe is fitted with a 58 mm cube and a pinhole camera
   (focal length free: 698 / 676 / 662 px).  The palm normal is the cube's top-face normal; the heading and origin come
   from the index and ring MCP motor boxes (image points below).  Checks: their distance comes out as 91 / 86 / 92 mm
   (90 mm on the hand), and the cube starts at (-38, 29) / (-39, 29) / (-32, 28) mm, against (-44, 31) mm from the
   independent RealSense calibration on another day.
2. Every clip is registered to its session's reference by SIFT + homography (this also handles the rotated IMG_5647).
3. The wireframe centre is intersected with the plane of the cube centre (z = 252 mm).
IMG_5671 is left out (asMagic followed another object).  Damaged clips (PARTIAL) only count until they end.

    uv run --extra vision --with scipy python .../track_asmagic.py asMagic      # -> data/asmagic_paths.npz
"""

from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

E = Path(__file__).resolve().parents[1]
REF = {"Grounding-20-Nov": ("P0/IMG_5639__P0__ended15s.mp4", [(269, 372), (466, 365)]),
       "Learning-24-Nov": ("C5-seed3/IMG_5675__C5-seed3__ended7s.mp4", [(260, 393), (445, 388)]),
       "Decision-25-Nov": ("C5-seed3/IMG_5704__C5-seed3__ended14s.mp4", [(273.6, 381.6), (471.6, 374.4)])}
V = np.array([[(k & 1) * 2 - 1, (k >> 1 & 1) * 2 - 1, (k >> 2 & 1) * 2 - 1] for k in range(8)], float) * 29
EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]


def cyan(im):
  h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
  m = ((h[..., 0] > 86) & (h[..., 0] < 99) & (h[..., 1] > 175) & (h[..., 2] > 160)).astype(np.uint8)
  m[:34] = 0
  m[:, 720:] = 0
  return m


def state(im):
  b, g, r = np.median(im[97:116, 1042:1260].reshape(-1, 3).astype(float), 0)
  return "run" if g > 150 and r < 140 else "lost" if r > 180 and g < 110 else "ramp" if r > 200 and g > 140 else "other"


def project(v):
  R, _ = cv2.Rodrigues(v[:3])
  P = (R @ V.T).T + v[3:6]
  return np.c_[v[6] * P[:, 0] / P[:, 2] + 360, v[6] * P[:, 1] / P[:, 2] + 360]


def edge_points(u, n=24):
  s = np.linspace(0, 1, n)[:, None]
  return np.vstack([u[a] * (1 - s) + u[b] * s for a, b in EDGES])


def fit_wireframe(im):
  ys, xs = np.where(cyan(im))
  pts = np.c_[xs, ys].astype(float)
  pts = pts[np.linalg.norm(pts - np.median(pts, 0), axis=1) < 150]
  tree, best = cKDTree(pts), None

  def res(v):
    e = edge_points(project(v))
    return np.r_[np.minimum(tree.query(e)[0], 25), np.minimum(cKDTree(e).query(pts)[0], 25) * np.sqrt(len(e) / len(pts))]

  for f in (700, 850, 1000):
    r = least_squares(res, np.r_[-0.25, -0.15, -0.29, -2.6, -30.2, 346 * f / 800, f], loss="soft_l1", f_scale=2, diff_step=1e-4, max_nfev=300)
    q = np.sqrt(np.mean(res(r.x) ** 2))
    if best is None or q < best[1]:
      best = (r.x, q)
  return best


def hand_frame(v, mcp):
  R, _ = cv2.Rodrigues(v[:3])
  n, p0 = -R[:, 2] / np.linalg.norm(R[:, 2]), v[3:6]

  def ray(u, h):
    d = np.array([(u[0] - 360) / v[6], (u[1] - 360) / v[6], 1.0])
    return d * ((p0 + n * h) @ n) / (d @ n)

  a, b = (ray(u, 228 - 252) for u in mcp)
  y = b - a
  spacing = np.linalg.norm(y)
  y = y - n * (y @ n)
  y /= np.linalg.norm(y)
  Rw = np.stack([np.cross(y, n), y, n], 1)
  t = (a + b) / 2 - Rw @ np.array([-9, 37, 228.0])
  return {"f": v[6], "R": Rw, "t": t, "spacing": spacing, "start": Rw.T @ (p0 - t)}


def features(sift, im):
  g = cv2.cvtColor(im[34:720, :720], cv2.COLOR_BGR2GRAY)
  m = np.full(g.shape, 255, np.uint8)
  ys, xs = np.where(cyan(im)[34:720])
  if len(xs):
    cv2.circle(m, (int(np.median(xs)), int(np.median(ys))), 140, 0, -1)
  h = cv2.cvtColor(im[34:720, :720], cv2.COLOR_BGR2HSV)
  m[cv2.dilate(((h[..., 0] > 50) & (h[..., 0] < 75) & (h[..., 1] > 150)).astype(np.uint8), np.ones((5, 5))) > 0] = 0
  return sift.detectAndCompute(g, m)


def register(sift, im, ref):
  a, da = features(sift, im)
  b, db = ref
  M = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < 0.75 * n.distance]
  if len(M) < 12:
    return None, 0
  H, inl = cv2.findHomography(np.float32([a[m.queryIdx].pt for m in M]), np.float32([b[m.trainIdx].pt for m in M]), cv2.RANSAC, 4)
  return H, int(inl.sum()) if inl is not None else 0


def track(job):
  f, ref_im, F = job
  sift = cv2.SIFT_create(4000)
  ref, cap, T, U, S, H, best, i = features(sift, ref_im), cv2.VideoCapture(f), [], [], [], None, 0, 0
  while True:
    ok, im = cap.read()
    if not ok:
      break
    if i == 3 or (H is None and i in (30, 90, 200)):
      h, q = register(sift, im, ref)
      if h is not None and q > best:
        H, best = h, q
    if i % 3 == 0:
      m = cyan(im)
      nn, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((7, 7))), 8)
      u = [np.nan, np.nan]
      if nn > 1:
        j = 1 + np.argmax(st[1:, 4])
        if st[j, 2] > 40 and st[j, 3] > 40:
          ys, xs = np.where((lab == j) & (m > 0))
          mo = cv2.moments(cv2.convexHull(np.c_[xs, ys].astype(np.int32)))
          if mo["m00"] > 2000:
            u = [mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]]
      T.append(i / 30.0)
      U.append(u)
      S.append(state(im))
    i += 1
  U, w = np.array(U), np.full((len(U), 2), np.nan)
  ok = ~np.isnan(U[:, 0])
  if ok.any() and H is not None:
    q = cv2.perspectiveTransform((U[ok] - [0, 34]).reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2) + [0, 34]
    d = np.c_[(q[:, 0] - 360) / F["f"], (q[:, 1] - 360) / F["f"], np.ones(len(q))]
    n, p0 = F["R"][:, 2], F["t"] + F["R"] @ np.array([0, 0, 252.0])
    w[ok] = ((d * ((p0 @ n) / (d @ n))[:, None] - F["t"]) @ F["R"])[:, :2]
  return f, np.array(T), w, np.array(S), best


def main():
  from multiprocessing import Pool

  root, jobs = sys.argv[1], []
  for ses, (rf, mcp) in REF.items():
    cap = cv2.VideoCapture(os.path.join(root, ses, rf))
    cap.set(1, 3)
    im = cap.read()[1]
    v, q = fit_wireframe(im)
    F = hand_frame(v, mcp)
    print(ses, "focal %.0f px, fit %.2f px, MCP spacing %.1f mm (90), start %s" % (v[6], q, F["spacing"], F["start"].round(1)))
    jobs += [(f, im, F) for f in sorted(glob.glob(f"{root}/{ses}/*/*.mp4")) if "IMG_5671" not in f]
  with Pool(4) as p:
    res = p.map(track, jobs)
  out = {}
  for f, T, w, S, q in res:
    k = os.path.relpath(f, root)
    out[k + "|t"], out[k + "|xy"], out[k + "|state"] = T, w, S
  np.savez_compressed(E / "data" / "asmagic_paths.npz", **out)
  print(len(res), "clips")


if __name__ == "__main__":
  main()
