#!/usr/bin/env python3
"""Cube path on the hand from the 30 Nov RealSense videos (fixed camera).

1. Cube pose per frame: the project's ArUco tracker (``real_world/cube_vision``), measured cube layout, factory intrinsics.
2. Camera -> hand: the palm normal is the top-face normal of the cube standing on the palm before the runs (30 attempts,
   median spread 1.2 deg); position and heading come from the three MCP motor boxes of the flat hand (image points below).
   Check: the placed cube then sits at (-44, 31, 252) mm, i.e. standing on the palm (palm top 226 mm + 29 mm, 3 mm off).
3. Frames are matched to each run by the recorded host times and the run log.

    uv run --extra vision python .../track_realsense.py VIDEO_DIR TIMESTAMP_DIR      # -> data/realsense_paths.npz
(videos: release real-hand-2026-11-30; timestamps: camera_timestamps_20261130.zip)
"""

from __future__ import annotations

import csv
import glob
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parents[1]
PROJECT = E.parents[1]
ROOT = PROJECT.parents[1]
sys.path.insert(0, str(PROJECT / "real_world"))
K = np.array([[908.8, 0, 644.4], [0, 908.3, 372.1], [0, 0, 1.0]])
MCP_IMAGE = np.array([[640, 405], [748, 412], [857, 400]], float)  # index, middle, ring MCP motor boxes, flat hand (px)
MCP_HAND = np.array([[-9, -8, 228], [-9, 37, 228], [-9, 82, 228]], float) / 1000  # the same points in the hand model (m)
LOGS = ROOT / "LEAP_Hand_RL_Deploy_Kit" / "logs"


def track(job):
  import cv2
  from cube_vision.geometry import load_cube_model
  from cube_vision.intrinsics import CameraIntrinsics
  from cube_vision.tracker import CubeTracker

  f, ts_dir = job
  name = os.path.basename(f)[: -len("_raw.mp4")]
  L = PROJECT / "assets/mbzuai_cube/measured"
  model = load_cube_model(L / "layout.measured_rgb.json", L / "marker_print_layout.measured_perface_20261125.json")
  tr = CubeTracker(model, CameraIntrinsics(K, np.zeros(5), (1280, 720), "device_factory_unverified"))
  ts = list(csv.DictReader(open(os.path.join(ts_dir, name + "_frames.csv"))))
  cap, T, P, R, ok, amb = cv2.VideoCapture(f), [], [], [], [], []
  for row in ts:
    r, im = cap.read()
    if not r:
      break
    m = np.zeros_like(im)
    m[:, 400:] = im[:, 400:]  # the hand region, as in the sessions
    p = tr.process(m, float(row["host_time_s"]), float(row["camera_time_s"])).pose
    good = p is not None and 0.05 < p.t[2] <= 0.7
    T.append(float(row["host_time_s"]))
    ok.append(good)
    amb.append(p is None or bool(p.ambiguous))
    P.append(p.t if good else [np.nan] * 3)
    R.append(p.R if good else np.full((3, 3), np.nan))
  return name, np.array(T), np.array(P), np.array(R), np.array(ok), np.array(amb)


def run_window(name):
  f = LOGS / f"physical_20261130_{name[:6]}.npz"
  if not f.exists():
    return None
  r = np.load(f, allow_pickle=True)
  t0, e = datetime.fromisoformat(str(r["started_at"])).timestamp(), r["elapsed_s"]
  return t0 + float(e[0]), t0 + float(e[-1])


def calibrate(tracks):
  normals = []
  for name, T, P, R, ok, amb in tracks:
    w = run_window(name)
    pre = ok & ~amb & (T < (w[0] if w else 0)) & (T > (w[0] if w else 0) - 1.0)
    if pre.sum() < 3:
      continue
    ax = R[pre].mean(0).T  # cube axes in the camera frame
    b = ax[np.argmax(np.abs(ax[:, 2]))]
    normals.append(-b * np.sign(b[2]) / np.linalg.norm(b))
  n = np.median(normals, 0)
  n /= np.linalg.norm(n)

  def rot(yaw):
    a = np.array([1.0, 0, 0])
    y = a - n * (a @ n)
    y /= np.linalg.norm(y)
    x = np.cross(y, n)
    y = np.cos(yaw) * y + np.sin(yaw) * x
    return np.stack([np.cross(y, n), y, n], 1)

  def res(v):
    u = (K @ ((rot(v[0]) @ MCP_HAND.T).T + v[1:4]).T).T
    return (u[:, :2] / u[:, 2:] - MCP_IMAGE).ravel()

  v = np.array([0, 0, 0, 0.4])
  for _ in range(60):
    r = res(v)
    J = np.array([(res(v + 1e-6 * e) - r) / 1e-6 for e in np.eye(4)]).T
    v = v - np.linalg.lstsq(J, r, rcond=None)[0]
  return rot(v[0]), v[1:4]


def main():
  from multiprocessing import Pool

  videos, ts = sys.argv[1], sys.argv[2]
  with Pool(4) as p:
    tracks = p.map(track, [(f, ts) for f in sorted(glob.glob(videos + "/*_raw.mp4"))])
  R, t = calibrate(tracks)
  np.savez(E / "data" / "realsense_to_hand.npz", R=R, t=t)
  out = {}
  for name, T, P, Rc, ok, amb in tracks:
    w = run_window(name)
    if w is None or "NOT-COUNTED" in name:
      continue
    m = ok & (T >= w[0]) & (T <= w[1])
    out[name] = np.c_[T[m] - w[0], ((P[m] - t) @ R) * 1000]
  np.savez_compressed(E / "data" / "realsense_paths.npz", **out)
  print(len(out), "runs; start", np.median([v[:5, 1:].mean(0) for v in out.values()], 0).round(1))


if __name__ == "__main__":
  main()
