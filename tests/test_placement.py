"""Placement check (cube_vision/placement.py): relative-pose maths, error terms, GO rule, reference marker pose."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("cv2")
sys.path.insert(0, str(ROOT / "training_source" / "project" / "real_world"))

from cube_vision import placement as P  # noqa: E402
from cube_vision.geometry import load_cube_model, rotvec_to_matrix  # noqa: E402

LAYOUT = ROOT / "training_source/project/assets/mbzuai_cube/measured/layout.measured_rgb.json"
PRINT = ROOT / "training_source/project/assets/mbzuai_cube/measured/marker_print_layout.measured_perface_20261125.json"


def _model():
  return load_cube_model(LAYOUT, PRINT)


def _normals(model):
  return {f.letter: np.asarray(f.normal, float) for f in model.faces.values()}


def _target(model, face="M", R_t=None, p_t=None, rule=None):
  return P.PlacementTarget("DICT_6X6_50", 7, 0.04, np.eye(3) if R_t is None else R_t,
                           np.array([0.02, -0.05, 0.10]) if p_t is None else p_t, face, "test", "now", "synthetic",
                           rule or P.PlacementRule())


def test_relative_pose_recovers_marker_frame_pose():
  rng = np.random.default_rng(1)
  R_cm, t_cm = rotvec_to_matrix(rng.normal(size=3)), rng.normal(size=3)
  R_mc, p_mc = rotvec_to_matrix(rng.normal(size=3)), rng.normal(size=3) * 0.1
  R_cc, p_cc = R_cm @ R_mc, R_cm @ p_mc + t_cm   # T_cam_cube = T_cam_marker @ T_marker_cube
  R, p = P.relative_pose(R_cm, t_cm, R_cc, p_cc)
  assert np.allclose(R, R_mc, atol=1e-12) and np.allclose(p, p_mc, atol=1e-12)


@pytest.mark.parametrize("face", ["M", "Z", "A"])
def test_errors_are_in_the_target_cube_axes(face):
  model = _model()
  nrm = _normals(model)
  R_t = rotvec_to_matrix([0.3, -0.5, 0.9])
  tgt = _target(model, face, R_t)
  n = R_t @ nrm[face]
  axes = [R_t[:, k] for k in range(3) if abs(R_t[:, k] @ n) < 0.5]
  e1, e2 = axes[0], np.cross(n, axes[0])
  e = P.placement_error(tgt, nrm, R_t, tgt.p_marker_cube_m + 0.003 * e1 - 0.002 * e2 + 0.004 * n)
  assert e["dx_mm"] == pytest.approx(3.0, abs=1e-9) and e["dy_mm"] == pytest.approx(-2.0, abs=1e-9)
  assert e["dz_mm"] == pytest.approx(4.0, abs=1e-9) and e["inplane_mm"] == pytest.approx(math.hypot(3, 2))
  assert e["yaw_deg"] == pytest.approx(0.0, abs=1e-9) and e["tilt_deg"] == pytest.approx(0.0, abs=1e-6)
  assert e["face_up_ok"]
  # yaw about the up normal, wrapped to the 90-degree period
  for yaw, want in ((7.0, 7.0), (-12.0, -12.0), (92.0, 2.0), (-88.0, 2.0), (180.0, 0.0)):
    e = P.placement_error(tgt, nrm, rotvec_to_matrix(n * math.radians(yaw)) @ R_t, tgt.p_marker_cube_m)
    assert e["yaw_deg"] == pytest.approx(want, abs=1e-6) and e["tilt_deg"] == pytest.approx(0.0, abs=1e-6)
    assert e["face_up_ok"]
  # tilt about an in-plane axis; 90 degrees puts another face up
  e = P.placement_error(tgt, nrm, rotvec_to_matrix(e1 * math.radians(8)) @ R_t, tgt.p_marker_cube_m)
  assert e["tilt_deg"] == pytest.approx(8.0, abs=1e-6) and e["face_up_ok"]
  e = P.placement_error(tgt, nrm, rotvec_to_matrix(e1 * math.radians(90)) @ R_t, tgt.p_marker_cube_m)
  assert not e["face_up_ok"] and e["face_up_now"] != face


def test_yaw_period_360_requires_the_same_face_forward():
  model = _model()
  nrm = _normals(model)
  tgt = _target(model, rule=P.PlacementRule(yaw_period_deg=360.0))
  n = nrm["M"]
  e = P.placement_error(tgt, nrm, rotvec_to_matrix(n * math.radians(92)), tgt.p_marker_cube_m)
  assert e["yaw_deg"] == pytest.approx(92.0, abs=1e-6)


def test_go_rule_thresholds_and_hold_time():
  r = P.PlacementRule()
  base = {"face_up_ok": True, "inplane_mm": 3.9, "yaw_deg": -9.9, "dz_mm": 4.9, "tilt_deg": 9.9}
  assert all(P.criteria(base, r).values())
  for k, v in (("face_up_ok", False), ("inplane_mm", 4.1), ("yaw_deg", 10.1), ("dz_mm", -5.1), ("tilt_deg", 10.1)):
    c = P.criteria({**base, k: v}, r)
    assert not all(c.values())
  clk = P.GoClock(0.5)
  seq = [(0.0, True), (0.2, True), (0.45, True), (0.5, True), (0.6, False), (0.7, True), (1.19, True), (1.2, True)]
  got = [clk.update(t, ok)[0] for t, ok in seq]
  assert got == [False, False, False, True, False, False, False, True]


def _render_marker(dict_name, marker_id, side_m, R, t, K, size=(1280, 720)):
  """A white-bordered ArUco marker rendered into a grey image at pose (R, t)."""
  import cv2

  d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dict_name))
  px = 400
  mk = cv2.aruco.generateImageMarker(d, marker_id, px)
  pad = px // 4
  tile = np.full((px + 2 * pad, px + 2 * pad), 255, np.uint8)
  tile[pad:pad + px, pad:pad + px] = mk
  s = side_m / 2 * (px + 2 * pad) / px   # the white border extends the square
  obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], float)
  img_pts, _ = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t, K, np.zeros(5))
  src = np.array([[0, 0], [tile.shape[1] - 1, 0], [tile.shape[1] - 1, tile.shape[0] - 1], [0, tile.shape[0] - 1]], np.float32)
  H = cv2.getPerspectiveTransform(src, img_pts.reshape(4, 2).astype(np.float32))
  out = cv2.warpPerspective(tile, H, size, borderValue=120)
  return out


class _Intr:
  def __init__(self):
    self.camera_matrix = np.array([[908.8, 0, 644.4], [0, 908.3, 372.1], [0, 0, 1.0]])
    self.dist_coeffs = np.zeros(5)
    self.fx, self.fy, self.cx, self.cy = 908.8, 908.3, 644.4, 372.1


def test_reference_marker_pose_and_depth_fusion():
  intr = _Intr()
  R = rotvec_to_matrix([0.35, -0.2, 0.1]) @ np.diag([1.0, -1.0, -1.0])   # printed face towards the camera
  t = np.array([0.05, -0.08, 0.45])
  img = _render_marker("DICT_6X6_50", 7, 0.04, R, t, intr.camera_matrix)
  ref = P.ReferenceMarker("DICT_6X6_50", 7, 0.04, intr)
  mp = ref.process(img, None)
  assert mp is not None and mp.range_source == "PNP_METRIC"
  assert np.linalg.norm(mp.t - t) < 0.005   # PnP only: ~1% range error from the synthetic rendering (edge/AA bias)
  assert math.degrees(np.linalg.norm(__import__("cv2").Rodrigues(mp.R.T @ R)[0])) < 2.0
  # flat depth map of the marker plane (true depth, plus 1 mm noise): range fused, closer to the truth
  v, u = np.mgrid[0:720, 0:1280]
  ray = np.stack([(u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, np.ones_like(u, float)], -1)
  n = R[:, 2]
  z = (n @ t) / (ray @ n)
  rng = np.random.default_rng(0)
  ref2 = P.ReferenceMarker("DICT_6X6_50", 7, 0.04, intr)
  mp2 = ref2.process(img, z + rng.normal(0, 0.001, z.shape))
  assert mp2.range_source == "RGB_D_FUSED"
  assert abs(np.linalg.norm(mp2.t) - np.linalg.norm(t)) < 0.002
  # wrong id / not in view -> None
  assert P.ReferenceMarker("DICT_6X6_50", 8, 0.04, intr).process(img, None) is None


def test_policy_start_record_median_and_status():
  model = _model()
  mon = P.PlacementMonitor(_target(model), model, _Intr(), None)
  mk = lambda dx, yaw: {"dx_mm": dx, "dy_mm": 0.0, "dz_mm": 0.5, "inplane_mm": abs(dx), "yaw_deg": yaw,  # noqa: E731
                        "tilt_deg": 1.0, "face_up_now": "M", "face_up_ok": True}
  for k in range(20):
    mon.hist.append((100.0 + 0.05 * k, "NOT YET", mk(6.0 if k < 10 else 2.0, 3.0)))
  mon.policy_start = 101.0
  rec = mon._start_record()
  assert rec["status"] == "GO" and rec["dx_mm"] == pytest.approx(2.0) and rec["n_frames"] == 10
  mon2 = P.PlacementMonitor(_target(model), model, _Intr(), None)
  mon2.hist.append((95.0, "NOT YET", mk(1.0, 0.0)))
  mon2.hist.append((100.9, "NO CUBE", None))
  mon2.policy_start = 101.0
  assert mon2._start_record()["status"] == "NO CUBE"


def test_target_roundtrip(tmp_path):
  model = _model()
  t = _target(model, R_t=rotvec_to_matrix([0.1, 0.2, 0.3]))
  t.save(tmp_path / "t.json")
  u = P.PlacementTarget.load(tmp_path / "t.json")
  assert np.allclose(u.R_marker_cube, t.R_marker_cube) and u.rule == t.rule and u.face_up == "M"


@pytest.mark.parametrize("status", ["GO", "NOT YET", "NO CUBE", "NO MARKER"])
def test_panel_renders_every_status(status):
  model = _model()
  mon = P.PlacementMonitor(_target(model), model, _Intr(), None)
  err = {"dx_mm": 5.0, "dy_mm": -1.0, "dz_mm": 0.5, "inplane_mm": 5.1, "yaw_deg": 12.0, "tilt_deg": 2.0,
         "face_up_now": "M", "face_up_ok": True}
  mon.state = {"status": status, "held_s": 0.2, **({**err, "criteria": P.criteria(err, mon.target.rule)}
                                                  if status in ("GO", "NOT YET") else {})}
  img = mon.panel()
  assert img.shape == (360, 480, 3) and img.std() > 5


REC = ROOT / "outputs/cube_vision/live_20261125_111603"


@pytest.mark.skipif(not (REC / "recording" / "rgb.mp4").exists(), reason="25 Nov recording not on this machine (git-ignored)")
def test_replay_25nov_recording_through_the_panel(tmp_path):
  """No reference marker in that recording: every frame must read NO MARKER, and the dashboard must render."""
  import argparse

  from cube_vision import app
  from cube_vision.dashboard import Dashboard, ReplayIndex, ViewInfo

  t = _target(_model())
  t.save(tmp_path / "t.json")
  M = ROOT / "training_source/project/assets/mbzuai_cube/measured"
  ns = argparse.Namespace(layout=str(M / "layout.measured_rgb.json"),
                          print_layout=str(M / "marker_print_layout.measured_perface_20261125.json"),
                          intrinsics=str(REC / "device.intrinsics.json"), camera_to_palm=None, camera_yaw_axis=None,
                          no_twin=True, video=str(REC / "recording/rgb.mp4"), depth=str(REC / "recording/depth"),
                          depth_scale=None, timestamps=str(REC / "recording/frames.csv"), log=None, sync_offset_s=0.0,
                          out=None, max_frames=40, annotated_video=False, roi="400,0,1280,720", max_range_m=0.7,
                          placement_target=str(tmp_path / "t.json"))
  a = app.analyse_recording(ns, progress=False)
  mon = app._placement_monitor(ns, a["model"], a["intr"], None)
  dash = Dashboard(a["model"], a["intr"], with_twin=False)
  idx = ReplayIndex(a["states"])
  info = ViewInfo("REPLAY", "test", True, "none", "none", n_frames=len(a["states"]))
  seen = set()
  for i, st in enumerate(a["states"]):
    f = a["src"].read_at(i)
    seen.add(mon.update(f, st)["status"])
    img = dash.compose(st, mon.annotate_camera(f.bgr), f.depth_m, idx.history(i), a["buf"], a["pipe"].events.events,
                       info, False, side_panel=mon.panel())
    assert img.shape == (1000, 1680, 3)
  assert seen == {"NO MARKER"}


def test_go_clock_short_gaps_do_not_break_but_failures_and_long_gaps_do():
  clk = P.GoClock(0.5, max_gap_s=0.2)
  seq = [(0.0, True), (0.1, None), (0.25, True), (0.35, None), (0.5, True)]   # gaps of <= 0.2 s: held
  assert [clk.update(t, ok)[0] for t, ok in seq] == [False, False, False, False, True]
  clk = P.GoClock(0.5, max_gap_s=0.2)
  seq = [(0.0, True), (0.1, None), (0.35, None), (0.4, True), (0.85, True), (0.9, True)]   # 0.25 s gap: restart
  assert [clk.update(t, ok)[0] for t, ok in seq] == [False, False, False, False, False, True]
  clk = P.GoClock(0.5)
  assert [clk.update(t, ok)[0] for t, ok in [(0.0, True), (0.3, False), (0.6, True), (1.1, True)]] == [False, False, False, True]


def test_placement_pose_needs_depth_fusion():
  from types import SimpleNamespace
  from cube_vision.depth import DepthSource

  pose = SimpleNamespace(R=np.eye(3), t=np.array([0.0, 0.0, 0.5]), inlier_ids=(0,), ambiguous=False)
  mk = lambda src: SimpleNamespace(track=SimpleNamespace(pose=pose, tracking_valid=True, detections=[], host_time_s=0.0),  # noqa: E731
                                   depth=SimpleNamespace(source=src, position_m=np.array([0.0, 0.0, 0.49])))
  R, p = P.cube_pose_for_placement(mk(DepthSource.RGB_D_FUSED), None, None, None, None)
  assert np.allclose(p, [0, 0, 0.49])
  assert P.cube_pose_for_placement(mk(DepthSource.PNP_METRIC), None, None, None, None) is None
