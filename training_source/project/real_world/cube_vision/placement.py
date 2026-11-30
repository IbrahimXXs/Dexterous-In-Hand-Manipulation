"""Placement check: where the cube sits relative to a fixed reference marker, vs a taught target.

Advisory only.  Nothing here talks to the hand; it reads camera frames (and, for the policy-start
record, the kit telemetry the dashboard already receives).

Frames and maths
  T_cam_marker   reference marker pose: IPPE-square PnP on its 4 corners (marker frame: OpenCV
                 ArUco convention, origin at the marker centre, z out of the printed face), range
                 refined with the aligned depth stream exactly as depth.py does for the cube
                 (median depth inside the shrunk quad, MAD and consistency checks, inverse-variance
                 fusion along the PnP ray).  The marker is fixed, so the pose is averaged over the
                 last ``smooth_n`` frames (reset if it jumps: the camera was bumped).
  T_cam_cube     the existing tracker + depth fusion (FrameState.track.pose / FrameState.depth).
  T_marker_cube  = inv(T_cam_marker) @ T_cam_cube.

Errors vs the target pose (R_t, p_t, in the marker frame) are expressed in the TARGET CUBE's own
axes, so they need no palm calibration: the face that must be up defines the palm normal n
(n = R_t @ normal_of_that_face); the two other cube axes at the target span the palm plane
(the photo places the cube edges parallel to the knuckle line).
  dx, dy  position error along those two in-plane axes [mm]
  dz      position error along n [mm]
  tilt    angle between the current and the target direction of that face's normal [deg]
  yaw     rotation about n between current and target [deg], wrapped to +-yaw_period/2
          (default period 90 deg: a cube turned by 90 deg about the up axis is the same placement
          for the edges-parallel rule; set yaw_period_deg 360 to require the same face forward)
  face_up the face whose normal is closest to n now (must equal the taught face)

GO: face_up correct, hypot(dx, dy) <= pos_mm, |yaw| <= yaw_deg, |dz| <= dz_mm, tilt <= tilt_deg,
all continuously for hold_s (any failing or missing frame restarts the clock)."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from .depth import DepthConfig, deproject, quad_mask
from .gapfill import twist_angle

GO, NOT_YET, NO_CUBE, NO_MARKER = "GO", "NOT YET", "NO CUBE", "NO MARKER"
TARGET_FORMAT = "leap_cube_placement_target_v1"


# ----------------------------------------------------------------------------- rule / target
@dataclass
class PlacementRule:
  pos_mm: float = 4.0
  yaw_deg: float = 10.0
  dz_mm: float = 5.0
  tilt_deg: float = 10.0
  hold_s: float = 0.5
  yaw_period_deg: float = 90.0
  note: str = "defaults (placement check spec, 27 Nov)"


@dataclass
class PlacementTarget:
  marker_dictionary: str
  marker_id: int
  marker_side_m: float
  R_marker_cube: np.ndarray          # target orientation, marker frame
  p_marker_cube_m: np.ndarray        # target cube centre, marker frame
  face_up: str                       # cube face letter that must be up (e.g. "M")
  camera_serial: str | None
  taught_at: str
  note: str
  rule: PlacementRule = field(default_factory=PlacementRule)
  T_cam_marker_at_teach: dict | None = None   # for "has the camera moved" checks
  stats: dict | None = None                    # spread of the frames averaged at teach time
  snapshot: str | None = None
  history: list = field(default_factory=list)  # later changes (e.g. tolerance widened by the noise rule)
  exclude_faces: list = field(default_factory=list)   # cube faces (letters) NOT used for the placement pose
  exclude_reason: str = ""

  def to_json(self) -> dict:
    d = asdict(self)
    d["R_marker_cube"] = np.asarray(self.R_marker_cube).tolist()
    d["p_marker_cube_m"] = np.asarray(self.p_marker_cube_m).tolist()
    return {"format": TARGET_FORMAT, **d}

  def save(self, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(self.to_json(), indent=1) + "\n")

  @staticmethod
  def load(path: Path) -> "PlacementTarget":
    d = json.loads(Path(path).read_text())
    if d.get("format") != TARGET_FORMAT:
      raise ValueError(f"{path}: not a placement target ({d.get('format')!r})")
    d.pop("format")
    d["R_marker_cube"] = np.asarray(d["R_marker_cube"], np.float64)
    d["p_marker_cube_m"] = np.asarray(d["p_marker_cube_m"], np.float64)
    d["rule"] = PlacementRule(**d.get("rule", {}))
    return PlacementTarget(**d)


# ----------------------------------------------------------------------------- pure maths
def invert(R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  R = np.asarray(R, np.float64)
  return R.T, -R.T @ np.asarray(t, np.float64).reshape(3)


def relative_pose(R_cam_marker, t_cam_marker, R_cam_cube, p_cam_cube) -> tuple[np.ndarray, np.ndarray]:
  """T_marker_cube = inv(T_cam_marker) @ T_cam_cube."""
  Ri, ti = invert(R_cam_marker, t_cam_marker)
  return Ri @ np.asarray(R_cam_cube, np.float64), Ri @ np.asarray(p_cam_cube, np.float64).reshape(3) + ti


def mean_rotation(Rs) -> np.ndarray:
  """Chordal L2 mean of rotation matrices (projection of the arithmetic mean onto SO(3))."""
  M = np.sum(np.asarray(Rs, np.float64), axis=0)
  U, _, Vt = np.linalg.svd(M)
  D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
  return U @ D @ Vt


def _wrap(a: float, period: float) -> float:
  return (a + period / 2.0) % period - period / 2.0


def placement_error(target: PlacementTarget, face_normals: dict[str, np.ndarray], R_mc, p_mc) -> dict:
  """Errors of the current cube pose (marker frame) vs the target.  ``face_normals``: letter -> unit
  outward normal in the cube frame (from the layout)."""
  R_t, p_t = np.asarray(target.R_marker_cube, np.float64), np.asarray(target.p_marker_cube_m, np.float64)
  R_mc, p_mc = np.asarray(R_mc, np.float64), np.asarray(p_mc, np.float64).reshape(3)
  u = np.asarray(face_normals[target.face_up], np.float64)
  n = R_t @ u                                   # palm normal (target up direction), marker frame
  # in-plane axes: the cube axes at the target that are perpendicular to the up face
  axes = [R_t[:, k] for k in range(3) if abs(float(R_t[:, k] @ n)) < 0.5]
  e1, e2 = axes[0], np.cross(n, axes[0])
  d = p_mc - p_t
  up_now = R_mc @ u
  tilt = math.degrees(math.acos(float(np.clip(up_now @ n, -1.0, 1.0))))
  face_now = max(face_normals, key=lambda k: float((R_mc @ np.asarray(face_normals[k])) @ n))
  yaw = _wrap(math.degrees(twist_angle(R_mc @ R_t.T, n)), target.rule.yaw_period_deg)
  return {"dx_mm": 1000 * float(d @ e1), "dy_mm": 1000 * float(d @ e2), "dz_mm": 1000 * float(d @ n),
          "inplane_mm": 1000 * float(math.hypot(d @ e1, d @ e2)), "yaw_deg": float(yaw), "tilt_deg": float(tilt),
          "face_up_now": face_now, "face_up_ok": face_now == target.face_up}


def criteria(err: dict, rule: PlacementRule) -> dict:
  return {"face": bool(err["face_up_ok"]), "inplane": err["inplane_mm"] <= rule.pos_mm,
          "yaw": abs(err["yaw_deg"]) <= rule.yaw_deg, "dz": abs(err["dz_mm"]) <= rule.dz_mm,
          "tilt": err["tilt_deg"] <= rule.tilt_deg}


class GoClock:
  """GO once every criterion has held for ``hold_s`` without a break.  A failing measurement breaks it; a frame
  WITHOUT a usable measurement (``all_ok`` None: cube hidden for a moment, depth not confirmed) does not, as long
  as the last passing measurement is at most ``max_gap_s`` old."""

  def __init__(self, hold_s: float, max_gap_s: float = 0.2):
    self.hold_s, self.max_gap_s = hold_s, max_gap_s
    self.since: float | None = None
    self.last_ok: float | None = None

  def update(self, t: float, all_ok: bool | None) -> tuple[bool, float]:
    if all_ok is None:
      if self.since is not None and t - self.last_ok <= self.max_gap_s:
        held = self.last_ok - self.since
        return held >= self.hold_s, held
      self.since = None
      return False, 0.0
    if not all_ok:
      self.since = None
      return False, 0.0
    if self.since is None:
      self.since = t
    self.last_ok = t
    held = t - self.since
    return held >= self.hold_s, held

  def holding(self, t: float) -> bool:
    return self.since is not None and self.last_ok is not None and t - self.last_ok <= self.max_gap_s


def cube_pose_for_placement(st, depth_m, tracker, model, intr, exclude_ids=()):
  """(R_cam_cube, p_cam_cube) from the tracker + depth fusion, or None.  Faces in ``exclude_ids`` (marker ids
  whose printed offset is known to disagree with the others) are left out: if the tracker's pose used one, the
  pose is re-estimated from the remaining detections with the same tracker and depth fusion (the tracker's own
  state, and so the trial recording, is not changed).  Only depth-fused poses (RGB_D_FUSED) are used."""
  if st is None:
    return None
  pose = st.track.pose
  if not exclude_ids or pose is None or not (set(pose.inlier_ids) & set(exclude_ids)):
    if not st.track.tracking_valid or st.depth is None or st.depth.source.value != "RGB_D_FUSED":
      return None   # PnP-only range of one small marker is off by up to cm at 0.55 m (27 Nov): not used
    return pose.R, np.asarray(st.depth.position_m, np.float64).reshape(3)
  from types import SimpleNamespace

  from .depth import estimate_depth

  dets = [d for d in st.track.detections if d.marker_id not in exclude_ids]
  if tracker is None or not dets:
    return None
  pose2, _ = tracker.estimate(dets, st.track.host_time_s)
  if pose2 is None or pose2.ambiguous:
    return None
  dr = estimate_depth(SimpleNamespace(pose=pose2, detections=dets), depth_m, intr, model)
  if dr.source.value != "RGB_D_FUSED":
    return None
  return pose2.R, np.asarray(dr.position_m, np.float64).reshape(3)


# ----------------------------------------------------------------------------- reference marker
@dataclass
class MarkerPose:
  R: np.ndarray
  t: np.ndarray
  corners: np.ndarray
  reproj_px: float
  range_source: str          # RGB_D_FUSED | PNP_METRIC
  range_note: str
  sigma_range_m: float


def aruco_dictionary(name: str):
  import cv2

  return cv2.aruco.getPredefinedDictionary(int(getattr(cv2.aruco, name)))


class ReferenceMarker:
  """Detects one fixed ArUco marker and estimates its pose (PnP + depth range), smoothed over time."""

  def __init__(self, dictionary: str, marker_id: int, side_m: float, intr, smooth_n: int = 30,
               depth_cfg: DepthConfig | None = None, jump_reset_m: float = 0.005):
    import cv2

    self.cv2 = cv2
    self.dictionary, self.marker_id, self.side_m = dictionary, int(marker_id), float(side_m)
    self.intr = intr
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
    self.det = cv2.aruco.ArucoDetector(aruco_dictionary(dictionary), p)
    s = self.side_m
    self.obj = np.array([[-s / 2, s / 2, 0], [s / 2, s / 2, 0], [s / 2, -s / 2, 0], [-s / 2, -s / 2, 0]], np.float64)
    self.depth_cfg = depth_cfg or DepthConfig()
    self.buf: deque = deque(maxlen=smooth_n)
    self.jump_reset_m = jump_reset_m
    self.prev_R: np.ndarray | None = None
    self.last: MarkerPose | None = None

  def detect(self, gray: np.ndarray) -> np.ndarray | None:
    """The marker is fixed: search a window around its last position first (much faster than the whole frame
    for large dictionaries such as AprilTag 36h11), the whole frame if it is not found there."""
    if self.last is not None:
      x0, y0 = np.maximum(np.floor(self.last.corners.min(axis=0)) - 80, 0).astype(int)
      x1, y1 = np.ceil(self.last.corners.max(axis=0) + 80).astype(int)
      r = self._detect_in(gray[y0:y1, x0:x1], gray, (x0, y0))
      if r is not None:
        return r
    return self._detect_in(gray, gray, (0, 0))

  def _detect_in(self, roi: np.ndarray, gray: np.ndarray, off) -> np.ndarray | None:
    cv2 = self.cv2
    co, ids, _ = self.det.detectMarkers(np.ascontiguousarray(roi))
    if ids is None:
      return None
    for c, i in zip(co, np.asarray(ids).reshape(-1)):
      if int(i) == self.marker_id:
        q = (np.asarray(c, np.float32).reshape(4, 1, 2) + np.asarray(off, np.float32)).astype(np.float32)
        side = float(np.mean([np.linalg.norm(q[k, 0] - q[(k + 1) % 4, 0]) for k in range(4)]))
        win = int(np.clip(round(side / 12.0), 2, 8))
        r = cv2.cornerSubPix(gray, q.copy(), (win, win), (-1, -1),
                             (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 100, 0.001))
        moved = np.linalg.norm(r - q, axis=2).reshape(4)
        r[moved > 1.5] = q[moved > 1.5]
        return r.reshape(4, 2).astype(np.float64)
    return None

  def _pnp(self, corners: np.ndarray):
    cv2 = self.cv2
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(self.obj, corners.reshape(-1, 1, 2), self.intr.camera_matrix,
                                                self.intr.dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    sols = []
    for k in range(n):
      R, _ = cv2.Rodrigues(rvecs[k])
      sols.append((R, tvecs[k].reshape(3), float(np.ravel(errs)[k]) if errs is not None else float("nan")))
    sols.sort(key=lambda s: s[2])
    if len(sols) > 1 and self.prev_R is not None:  # static marker: keep the solution consistent with the last one
      a = [float(np.linalg.norm(cv2.Rodrigues(self.prev_R.T @ s[0])[0])) for s in sols]
      if sols[1][2] < 4.0 * max(sols[0][2], 1e-6) and a[1] < a[0]:
        sols = [sols[1], sols[0]]
    return sols[0]

  def _depth_range(self, R, t, corners, depth_m) -> tuple[np.ndarray, str, str, float]:
    """Range refinement as depth.py does for the cube (shrunk-quad median, MAD and consistency checks,
    inverse-variance fusion along the PnP ray)."""
    cfg = self.depth_cfg
    r_p = float(np.linalg.norm(t))
    ray = t / r_p
    side_px = float(np.mean([np.linalg.norm(corners[k] - corners[(k + 1) % 4]) for k in range(4)]))
    sig_p = max(r_p * 0.25 / max(side_px, 1.0), 5e-4)   # range from apparent size: dr/r ~ corner noise / side
    if depth_m is None:
      return t, "PNP_METRIC", "no depth stream", sig_p
    m = quad_mask(depth_m.shape, corners, cfg.shrink)
    vv, uu = np.nonzero(m)
    z = depth_m[vv, uu]
    ok = np.isfinite(z) & (z >= cfg.min_depth_m) & (z <= cfg.max_depth_m)
    if ok.sum() < cfg.min_valid_pixels or ok.mean() < cfg.min_valid_ratio:
      return t, "PNP_METRIC", f"valid depth {int(ok.sum())}/{len(z)}", sig_p
    zmed = float(np.median(z[ok]))
    mad = float(1.4826 * np.median(np.abs(z[ok] - zmed)))
    if mad > cfg.max_mad_m:
      return t, "PNP_METRIC", f"depth spread {1000 * mad:.1f} mm", sig_p
    c3 = np.median(deproject(uu[ok], vv[ok], z[ok], self.intr), axis=0)   # marker centre = origin of its frame
    r_d = float(np.linalg.norm(c3))
    sig_d = max(mad / math.sqrt(max(int(ok.sum()), 1)), cfg.depth_noise_floor_m)
    tol = max(cfg.max_range_diff_m, cfg.max_range_diff_rel * r_p)
    if abs(r_d - r_p) > tol:
      return t, "PNP_METRIC", f"depth range differs from PnP by {1000 * (r_d - r_p):+.1f} mm", sig_p
    wp, wd = 1 / sig_p ** 2, 1 / sig_d ** 2
    r_f = (wp * r_p + wd * r_d) / (wp + wd)
    return ray * r_f, "RGB_D_FUSED", f"depth {1000 * (r_d - r_p):+.1f} mm vs PnP", float(math.sqrt(1 / (wp + wd)))

  def process(self, gray: np.ndarray, depth_m: np.ndarray | None) -> MarkerPose | None:
    corners = self.detect(gray)
    if corners is None:
      self.last = None
      return None
    R, t, err = self._pnp(corners)
    t_f, src, note, sig = self._depth_range(R, t, corners, depth_m)
    self.prev_R = R
    if self.buf and float(np.linalg.norm(t_f - np.median([b[1] for b in self.buf], axis=0))) > self.jump_reset_m:
      self.buf.clear()   # the marker (or camera) moved: start averaging again
    self.buf.append((R, t_f))
    R_s = mean_rotation([b[0] for b in self.buf])
    t_s = np.median(np.stack([b[1] for b in self.buf]), axis=0)
    self.last = MarkerPose(R_s, t_s, corners, err, src, note, sig)
    return self.last


# ----------------------------------------------------------------------------- live monitor
class PlacementMonitor:
  """Per frame: reference marker pose, cube pose in the marker frame, errors, GO status.
  Writes <out>/placement_live.json (atomic) for the leap.sh gate and <out>/placement.json at the
  policy start (first kit telemetry packet of type 'step' = end of the closing ramp)."""

  def __init__(self, target: PlacementTarget, model, intr, out_dir: Path | None, start_window_s: float = 0.5,
               start_max_age_s: float = 2.0, tracker=None):
    self.target, self.model, self.intr = target, model, intr
    self.tracker = tracker
    self.exclude_ids = tuple(i for i, f in model.faces.items() if f.letter in set(target.exclude_faces))
    self.ref = ReferenceMarker(target.marker_dictionary, target.marker_id, target.marker_side_m, intr)
    self.normals = {f.letter: np.asarray(f.normal, np.float64) for f in model.faces.values()}
    self.clock = GoClock(target.rule.hold_s)
    self.marker_hold_s = 2.0
    self._ref_held = None
    self._last_err = None
    self.out = Path(out_dir) if out_dir else None
    self.hist: deque = deque(maxlen=600)    # (t, status, err or None)
    self.state: dict = {"status": NO_MARKER}
    self.policy_start: float | None = None
    self.start_record: dict | None = None
    self.start_window_s, self.start_max_age_s = start_window_s, start_max_age_s

  # .. inputs
  def on_telemetry(self, sample) -> None:
    pk = getattr(sample, "packet", {}) or {}
    if self.policy_start is None and pk.get("type", "step") == "step":
      self.policy_start = float(sample.host_time_s)

  def update(self, frame, st) -> dict:
    import cv2

    t = float(frame.host_time_s)
    if self.start_record is not None and t > self.policy_start + 1.0:
      return self.state   # placement recorded at the policy start: stop working so the trial keeps its frame rate
    gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
    mp = self.ref.process(gray, frame.depth_m)
    if mp is None and self._ref_held is not None and t - self._ref_held[0] <= self.marker_hold_s:
      mp = self._ref_held[1]          # fixed marker hidden for a moment (e.g. by the operator's arm): last pose
    elif mp is not None:
      self._ref_held = (t, mp)
    err = None
    cp = None if mp is None else cube_pose_for_placement(st, frame.depth_m, self.tracker, self.model, self.intr,
                                                        self.exclude_ids)
    if mp is None or cp is None:
      gap_go, held = self.clock.update(t, None)
      prev = self.state.get("status")
      shown = None
      if self.clock.holding(t) and prev in (GO, NOT_YET) and self._last_err is not None:
        status, crit = (GO if gap_go else NOT_YET), self.state.get("criteria")   # short gap: keep the last reading
        shown = self._last_err
      else:
        status, crit = (NO_MARKER if mp is None else NO_CUBE), None
    else:
      R_mc, p_mc = relative_pose(mp.R, mp.t, cp[0], cp[1])
      err = placement_error(self.target, self.normals, R_mc, p_mc)
      crit = criteria(err, self.target.rule)
      go, held = self.clock.update(t, all(crit.values()))
      status = GO if go else NOT_YET
    if err is not None:
      self._last_err, shown = err, err
    self.state = {"time": t, "status": status, "held_s": round(held, 3), "hold_s": self.target.rule.hold_s,
                  "held_frame": err is None and shown is not None,
                  "criteria": crit, **({k: (round(v, 3) if isinstance(v, float) else v) for k, v in shown.items()} if shown else {}),
                  "marker_range_source": None if mp is None else mp.range_source,
                  "cube_depth_source": None if (st is None or st.depth is None) else st.depth.source.value}
    self.hist.append((t, status, err))
    self._write_live()
    if self.policy_start is not None and self.start_record is None and t >= self.policy_start:
      self.start_record = self._start_record()
      if self.out is not None:
        (self.out / "placement.json").write_text(json.dumps(self.start_record, indent=1) + "\n")
    return self.state

  def _write_live(self) -> None:
    if self.out is None:
      return
    p = self.out / "placement_live.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({**self.state, "written_at": time.time()}))
    os.replace(tmp, p)

  def _start_record(self) -> dict:
    """Placement at the policy start: median over the measured frames in the last ``start_window_s``
    before it; if none, the latest measured frame up to ``start_max_age_s`` old (its age is reported)."""
    t0 = self.policy_start
    meas = [(t, e) for t, s, e in self.hist if e is not None and t <= t0 + 1e-6]
    win = [(t, e) for t, e in meas if t >= t0 - self.start_window_s]
    rec = {"policy_start_host_time_s": t0, "window_s": self.start_window_s, "rule": asdict(self.target.rule)}
    if not win and meas and t0 - meas[-1][0] <= self.start_max_age_s:
      win = [meas[-1]]
    if not win:
      last = [s for t, s, e in self.hist if t <= t0 + 1e-6]
      rec.update(status=(last[-1] if last else NO_MARKER) if (last and last[-1] in (NO_CUBE, NO_MARKER)) else NO_CUBE,
                 n_frames=0, note="no measured cube pose near the policy start (hidden by the fingers?)")
      return rec
    keys = ("dx_mm", "dy_mm", "dz_mm", "yaw_deg", "tilt_deg")
    med = {k: float(np.median([e[k] for _, e in win])) for k in keys}
    med["inplane_mm"] = float(math.hypot(med["dx_mm"], med["dy_mm"]))
    faces = [e["face_up_now"] for _, e in win]
    med["face_up_now"] = max(set(faces), key=faces.count)
    med["face_up_ok"] = med["face_up_now"] == self.target.face_up
    crit = criteria(med, self.target.rule)
    rec.update(status=GO if all(crit.values()) else NOT_YET, criteria=crit, n_frames=len(win),
               age_s=round(t0 - win[-1][0], 3), **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in med.items()},
               note="status = the GO criteria applied to the median (no hold-time requirement)")
    return rec

  # .. drawing
  def annotate_camera(self, bgr: np.ndarray) -> np.ndarray:
    """Reference marker outline, target cube (green dashed) and an arrow cube -> target, on a copy."""
    import cv2

    img = bgr.copy()
    mp = self.ref.last
    if mp is None:
      return img
    cv2.polylines(img, [np.round(mp.corners).astype(np.int32)], True, (255, 200, 0), 2, cv2.LINE_AA)
    R_ct = mp.R @ self.target.R_marker_cube
    p_ct = mp.R @ self.target.p_marker_cube_m + mp.t
    h = self.model.half_m
    pts = np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)]) @ R_ct.T + p_ct
    uv, _ = cv2.projectPoints(np.vstack([pts, p_ct]), np.zeros(3), np.zeros(3), self.intr.camera_matrix,
                              self.intr.dist_coeffs)
    uv = uv.reshape(-1, 2)
    if not np.isfinite(uv).all() or np.abs(uv).max() > 1e5:
      return img
    col = (80, 220, 80) if self.state.get("status") == GO else (200, 200, 200)
    for i, j in [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]:
      a, b = uv[i], uv[j]
      for s in np.linspace(0, 1, 9)[::2]:
        q0, q1 = a + (b - a) * s, a + (b - a) * min(s + 1 / 8, 1)
        cv2.line(img, tuple(int(v) for v in q0), tuple(int(v) for v in q1), col, 2, cv2.LINE_AA)
    cv2.putText(img, "target", (int(uv[8][0]) + 8, int(uv[8][1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    s = self.state
    if s.get("status") == NOT_YET and s.get("criteria") and not s["criteria"]["inplane"]:
      # arrow from the current cube centre to the target centre (both projected)
      # current centre in the image: the error, mapped back to camera coordinates
      n = R_ct @ self.normals[self.target.face_up]
      axes = [R_ct[:, k] for k in range(3) if abs(float(R_ct[:, k] @ n)) < 0.5]
      e1, e2 = axes[0], np.cross(n, axes[0])
      cur = p_ct + (s["dx_mm"] * e1 + s["dy_mm"] * e2 + s["dz_mm"] * n) / 1000.0
      cu, _ = cv2.projectPoints(cur.reshape(1, 3), np.zeros(3), np.zeros(3), self.intr.camera_matrix,
                                self.intr.dist_coeffs)
      a, b = cu.reshape(2), uv[8]
      cv2.arrowedLine(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (0, 0, 0), 7, cv2.LINE_AA, tipLength=0.3)
      cv2.arrowedLine(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (60, 60, 255), 4, cv2.LINE_AA, tipLength=0.3)
    return img

  def panel(self, w: int = 480, h: int = 360) -> np.ndarray:
    """The GO panel (drawn in the dashboard's twin slot)."""
    import cv2

    p = np.full((h, w, 3), (36, 36, 42), np.uint8)
    s = self.state
    st = s.get("status", NO_MARKER)
    col = {GO: (60, 200, 60), NOT_YET: (50, 50, 220)}.get(st, (110, 110, 110))
    cv2.rectangle(p, (8, 8), (w - 8, 112), col, -1)
    txt = st
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 2.2, 4)
    cv2.putText(p, txt, ((w - tw) // 2, 60 + th // 2), cv2.FONT_HERSHEY_DUPLEX, 2.2, (255, 255, 255), 4, cv2.LINE_AA)
    r = self.target.rule
    sub = f"placement check (advisory)   hold {s.get('held_s', 0):.1f}/{r.hold_s:.1f} s"
    cv2.putText(p, sub, (16, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    y = 140
    def row(label, val, ok):
      nonlocal y
      c = (225, 225, 225) if ok is None else ((90, 220, 90) if ok else (90, 90, 255))
      cv2.putText(p, label, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 165), 1, cv2.LINE_AA)
      cv2.putText(p, val, (150, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2 if ok is False else 1, cv2.LINE_AA)
      y += 30
    c = s.get("criteria")
    if c:
      row("face up", f"{s['face_up_now']}  (need {self.target.face_up})", c["face"])
      row("in plane", f"{s['inplane_mm']:.1f} mm  dx {s['dx_mm']:+.1f} dy {s['dy_mm']:+.1f}  (<= {r.pos_mm:g})", c["inplane"])
      row("height dz", f"{s['dz_mm']:+.1f} mm  (|dz| <= {r.dz_mm:g})", c["dz"])
      turn = ""
      if not c["yaw"] and self.ref.last is not None:
        # yaw > 0: turned counter-clockwise about the up normal -> turn it back clockwise about it;
        # as seen from the camera that is clockwise if the up normal points towards the camera
        mp = self.ref.last
        n_cam = mp.R @ self.target.R_marker_cube @ self.normals[self.target.face_up]
        p_cam = mp.R @ self.target.p_marker_cube_m + mp.t
        cw = (s["yaw_deg"] > 0) == (float(n_cam @ p_cam) < 0)
        turn = "  turn " + ("clockwise" if cw else "counter-cw")
      row("yaw", f"{s['yaw_deg']:+.1f} deg  (<= {r.yaw_deg:g}){turn}", c["yaw"])
      row("tilt", f"{s['tilt_deg']:.1f} deg  (<= {r.tilt_deg:g})", c["tilt"])
      cv2.putText(p, "red arrow on the camera view: move the cube along it", (16, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                  (200, 200, 200), 1, cv2.LINE_AA)
    else:
      msg = {NO_MARKER: f"reference marker {self.target.marker_dictionary} id {self.target.marker_id} not seen",
             NO_CUBE: "cube pose not measured (hidden / one ambiguous face)"}.get(st, "")
      cv2.putText(p, msg, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1, cv2.LINE_AA)
    if self.start_record is not None:
      sr = self.start_record
      txt = f"at policy start: {sr['status']}" + (f"  {sr['inplane_mm']:.1f} mm, yaw {sr['yaw_deg']:+.1f}" if "inplane_mm" in sr else "")
      cv2.putText(p, txt, (16, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
    return p
