"""Placement check (advisory): is the cube at its start position before a run?  GO when it is.

Port of the experiment repo's camera placement check (Dexterous-In-Hand-Manipulation:
training_source/project/real_world/cube_vision/placement.py, docs/placement_check.md) to the iPhone:

  reference   the fixed AprilTag 36h11 id 20 (50 mm) on the hand's backplate: IPPE-square PnP on its
              corners, range fused with the LiDAR depth, averaged over the last frames (reset when it
              jumps: the phone was moved)
  cube        the live cube tracker (asrec.cube), range fused with the LiDAR depth as the repo's depth.py
              does for the RealSense; only depth-fused poses are used (PnP alone is off by mm..cm along
              the viewing ray).  Without depth (a phone without LiDAR) poses from >= 2 faces are used.
  depth       asMagic sends ARKit scene depth (256 x 192, same field of view as the 640 x 480 colour
              image) with a confidence map; only high-confidence pixels are used, each marker is checked
              on its own (flat: MAD <= 4 mm; range within max(10 mm, 3 %) of PnP) before the fusion
  target      the cube pose in the TAG frame, taught once (the repo's taught target loads unchanged:
              same file format, same cube frame); errors are expressed in the target cube's own axes:
                face up    the face that must point along the palm normal (M)
                dx, dy     position error in the palm plane [mm]
                dz         position error along the palm normal [mm]
                yaw        rotation about the palm normal, modulo 90 deg (edges parallel) [deg]
                tilt       angle between the up face's normal now and at the target [deg]

GO: face up correct, hypot(dx, dy) <= 4 mm, |yaw| <= 10 deg, |dz| <= 5 mm, tilt <= 10 deg, all held
for 0.5 s (a gap <= 0.2 s without a measurement does not break the hold; a failing measurement does).
Nothing here talks to the hand.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import datetime as dt
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .cube import CUBE_FACES, R_to_quat, rotvec

GO, NOT_YET, NO_CUBE, NO_MARKER = "GO", "NOT YET", "NO CUBE", "NO MARKER"
TARGET_FORMAT = "leap_cube_placement_target_v1"
MIN_FACES = 2
#: the target taught in the experiment repo on 27 Nov (RealSense, depth fused), copied unchanged
REPO_TARGET = Path(__file__).with_name("targets") / "repo_placement_target_20261127.json"
#: where `asrec placement-teach` saves a target taught with the iPhone (used first when it exists)
TAUGHT_TARGET = Path(__file__).resolve().parents[2] / "placement" / "placement_target.json"
_NORMALS = {f.letter: f.normal for f in CUBE_FACES.values()}


def default_target_path() -> Path:
  return TAUGHT_TARGET if TAUGHT_TARGET.is_file() else REPO_TARGET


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
  R_marker_cube: np.ndarray
  p_marker_cube_m: np.ndarray
  face_up: str
  camera_serial: str | None = None
  taught_at: str = ""
  note: str = ""
  rule: PlacementRule = field(default_factory=PlacementRule)
  T_cam_marker_at_teach: dict | None = None
  stats: dict | None = None
  snapshot: str | None = None
  history: list = field(default_factory=list)
  exclude_faces: list = field(default_factory=list)
  exclude_reason: str = ""
  path: str = ""            # where it was loaded from (not saved)

  def to_json(self) -> dict:
    d = asdict(self)
    d.pop("path")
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
    known = set(PlacementTarget.__dataclass_fields__) - {"path"}
    kw = {k: v for k, v in d.items() if k in known}
    kw["R_marker_cube"] = np.asarray(kw["R_marker_cube"], np.float64)
    kw["p_marker_cube_m"] = np.asarray(kw["p_marker_cube_m"], np.float64)
    r = kw.get("rule", {}) or {}
    kw["rule"] = PlacementRule(**{k: v for k, v in r.items() if k in PlacementRule.__dataclass_fields__})
    return PlacementTarget(**kw, path=str(path))

  @property
  def exclude_ids(self) -> tuple:
    return tuple(i for i, f in CUBE_FACES.items() if f.letter in set(self.exclude_faces))


# ----------------------------------------------------------------------------- maths
def relative_pose(R_cam_marker, t_cam_marker, R_cam_cube, p_cam_cube):
  """T_marker_cube = inv(T_cam_marker) @ T_cam_cube."""
  Ri = np.asarray(R_cam_marker, np.float64).T
  return Ri @ np.asarray(R_cam_cube, np.float64), Ri @ (np.asarray(p_cam_cube, np.float64).reshape(3)
                                                        - np.asarray(t_cam_marker, np.float64).reshape(3))


def mean_rotation(Rs) -> np.ndarray:
  M = np.sum(np.asarray(Rs, np.float64), axis=0)
  U, _, Vt = np.linalg.svd(M)
  return U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt


def twist_angle(R_rel: np.ndarray, axis: np.ndarray) -> float:
  """Rotation of R_rel about ``axis`` (swing-twist decomposition), in (-pi, pi]."""
  q = R_to_quat(R_rel)  # x, y, z, w
  a = np.asarray(axis, np.float64) / np.linalg.norm(axis)
  ang = 2.0 * math.atan2(float(q[:3] @ a), float(q[3]))
  return (ang + math.pi) % (2 * math.pi) - math.pi


def _wrap(a: float, period: float) -> float:
  return (a + period / 2.0) % period - period / 2.0


def _palm_axes(R_t: np.ndarray, face_up: str):
  n = R_t @ _NORMALS[face_up]
  axes = [R_t[:, k] for k in range(3) if abs(float(R_t[:, k] @ n)) < 0.5]
  return n, axes[0], np.cross(n, axes[0])


def placement_error(target: PlacementTarget, R_mc, p_mc) -> dict:
  R_t, p_t = np.asarray(target.R_marker_cube, np.float64), np.asarray(target.p_marker_cube_m, np.float64)
  R_mc, p_mc = np.asarray(R_mc, np.float64), np.asarray(p_mc, np.float64).reshape(3)
  n, e1, e2 = _palm_axes(R_t, target.face_up)
  d = p_mc - p_t
  up_now = R_mc @ _NORMALS[target.face_up]
  tilt = math.degrees(math.acos(float(np.clip(up_now @ n, -1.0, 1.0))))
  face_now = max(_NORMALS, key=lambda k: float((R_mc @ _NORMALS[k]) @ n))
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
  without a measurement (None) does not, as long as the last passing one is at most ``max_gap_s`` old."""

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
    return t - self.since >= self.hold_s, t - self.since

  def holding(self, t: float) -> bool:
    return self.since is not None and self.last_ok is not None and t - self.last_ok <= self.max_gap_s


# ----------------------------------------------------------------------------- LiDAR depth
@dataclass
class DepthConfig:
  shrink: float = 0.6                 # sample inside the marker quad scaled by this about its centre
  min_conf: int = 1                   # ARKit confidence: 0 low, 1 medium, 2 high (on the cube about half of
                                      # the pixels are high, half medium; each marker is checked on its own)
  min_valid_pixels: int = 6
  min_valid_ratio: float = 0.5
  min_depth_m: float = 0.10
  max_depth_m: float = 3.0
  max_mad_m: float = 0.004            # flat marker: robust spread must be small
  max_range_diff_m: float = 0.010     # |depth range - PnP range| allowed: max(this, rel * range)
  max_range_diff_rel: float = 0.03
  max_lateral_m: float = 0.010        # depth-derived centre vs the PnP ray
  noise_floor_m: float = 0.002        # per-marker sigma floor


class Depth:
  """ARKit scene depth in metres (NaN = invalid or below the confidence threshold), aligned to the colour image."""

  def __init__(self, z_m: np.ndarray, conf: np.ndarray | None, rgb_wh, cfg: DepthConfig | None = None):
    self.cfg = cfg or DepthConfig()
    z = np.asarray(z_m, np.float64).copy()
    bad = ~np.isfinite(z) | (z < self.cfg.min_depth_m) | (z > self.cfg.max_depth_m)
    if conf is not None and conf.shape == z.shape:
      bad |= conf < self.cfg.min_conf
    z[bad] = np.nan
    self.z = z
    self.sx, self.sy = z.shape[1] / rgb_wh[0], z.shape[0] / rgb_wh[1]

  @staticmethod
  def from_frame(f, rgb_wh, cfg: DepthConfig | None = None) -> "Depth | None":
    try:
      if not f.has_depth_image or not f.depth_meters_per_unit:
        return None
      raw = f.depth_array
      if raw is None:
        return None
      z = raw.astype(np.float64) * float(f.depth_meters_per_unit)
      z[raw == 0] = np.nan
      if abs(z.shape[1] / z.shape[0] - rgb_wh[0] / rgb_wh[1]) > 0.02:
        return None  # not the colour image's field of view
      return Depth(z, f.depth_confidence_array, rgb_wh, cfg)
    except Exception:
      return None

  def marker_centre(self, quad_rgb: np.ndarray, K: np.ndarray, n_cam: np.ndarray, c_cam: np.ndarray):
    """Depth-corrected centre of a flat marker (camera frame, m), or (None, reason).

    Each pixel's depth is compared with the depth the PnP plane (normal ``n_cam`` through the PnP centre
    ``c_cam``) predicts there, so a marker seen at a slant is not mistaken for a noisy one: the median
    residual shifts the centre along its ray, the residuals' MAD measures flatness / noise."""
    cfg = self.cfg
    qd = (np.asarray(quad_rgb, float) + 0.5) * [self.sx, self.sy] - 0.5
    c = qd.mean(axis=0)
    m = np.zeros(self.z.shape, np.uint8)
    cv2.fillConvexPoly(m, np.round(c + cfg.shrink * (qd - c)).astype(np.int32), 1)
    vv, uu = np.nonzero(m)
    if len(vv) == 0:
      return None, "marker too small for the depth map"
    z = self.z[vv, uu]
    ok = np.isfinite(z)
    if ok.sum() < cfg.min_valid_pixels or ok.mean() < cfg.min_valid_ratio:
      return None, f"high-confidence depth {int(ok.sum())}/{len(z)} px"
    z, uu, vv = z[ok], uu[ok], vv[ok]
    u = (uu + 0.5) / self.sx - 0.5
    v = (vv + 0.5) / self.sy - 0.5
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=1)
    n_cam, c_cam = np.asarray(n_cam, float), np.asarray(c_cam, float)
    den = rays @ n_cam
    if np.any(np.abs(den) < 1e-6):
      return None, "marker seen edge-on"
    res = z - float(n_cam @ c_cam) / den
    dz = float(np.median(res))
    mad = float(1.4826 * np.median(np.abs(res - dz)))
    if mad > cfg.max_mad_m:
      return None, f"depth spread {1000 * mad:.1f} mm"
    return (c_cam * (c_cam[2] + dz) / c_cam[2], max(mad / math.sqrt(len(z)), cfg.noise_floor_m)), ""


def fuse_range(t_pnp: np.ndarray, sig_pnp: float, centres: list, cfg: DepthConfig):
  """Inverse-variance fusion along the PnP ray.  ``centres``: [(depth-derived centre, sigma, label)].
  Returns (position, 'RGB_D_FUSED' | 'PNP', note)."""
  t_pnp = np.asarray(t_pnp, float).reshape(3)
  r_p = float(np.linalg.norm(t_pnp))
  ray = t_pnp / r_p
  tol = max(cfg.max_range_diff_m, cfg.max_range_diff_rel * r_p)
  good, notes = [], []
  for c, sig, label in centres:
    r = float(np.linalg.norm(c))
    lat = float(np.linalg.norm(c - (c @ ray) * ray))
    if abs(r - r_p) > tol:
      notes.append(f"{label}: depth {1000 * (r - r_p):+.0f} mm vs PnP")
    elif lat > cfg.max_lateral_m:
      notes.append(f"{label}: {1000 * lat:.0f} mm off the ray")
    else:
      good.append((r, sig))
  if not good:
    return t_pnp, "PNP", "; ".join(notes) or "no depth"
  w = np.array([1 / s ** 2 for _, s in good])
  r_d = float(np.sum(w * [r for r, _ in good]) / w.sum())
  wp, wd = 1 / sig_pnp ** 2, float(w.sum())
  r_f = (wp * r_p + wd * r_d) / (wp + wd)
  return ray * r_f, "RGB_D_FUSED", f"{len(good)} marker(s), depth {1000 * (r_d - r_p):+.1f} mm vs PnP"


def _side_px(corners: np.ndarray) -> float:
  return float(np.mean([np.linalg.norm(corners[k] - corners[(k + 1) % 4]) for k in range(4)]))


# ----------------------------------------------------------------------------- reference marker
@dataclass
class MarkerPose:
  R: np.ndarray
  t: np.ndarray
  corners: np.ndarray       # (4, 2) sensor-image pixels, this frame (or the last seen)
  reproj_px: float
  range_source: str = "PNP"  # RGB_D_FUSED | PNP
  range_note: str = ""


class ReferenceMarker:
  """One fixed ArUco / AprilTag marker: PnP pose, averaged while it stays put."""

  def __init__(self, dictionary: str, marker_id: int, side_m: float, smooth_n: int = 20,
               jump_reset_m: float = 0.005, jump_reset_deg: float = 2.0):
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
    self.det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(int(getattr(cv2.aruco, dictionary))), p)
    self.marker_id, self.side_m = int(marker_id), float(side_m)
    s = self.side_m / 2
    self.obj = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float64)
    self.buf: deque = deque(maxlen=smooth_n)
    self.jump_reset_m, self.jump_reset_deg = jump_reset_m, jump_reset_deg
    self.prev_R: np.ndarray | None = None
    self.last: MarkerPose | None = None
    self._corners: np.ndarray | None = None

  def detect(self, gray: np.ndarray) -> np.ndarray | None:
    if self._corners is not None:  # fixed marker: look around its last position first
      x0, y0 = np.maximum(np.floor(self._corners.min(axis=0)) - 60, 0).astype(int)
      x1, y1 = np.ceil(self._corners.max(axis=0) + 60).astype(int)
      r = self._detect_in(gray[y0:y1, x0:x1], gray, (x0, y0))
      if r is not None:
        return r
    return self._detect_in(gray, gray, (0, 0))

  def _detect_in(self, roi, gray, off) -> np.ndarray | None:
    co, ids, _ = self.det.detectMarkers(np.ascontiguousarray(roi))
    if ids is None:
      return None
    for c, i in zip(co, np.asarray(ids).reshape(-1)):
      if int(i) != self.marker_id:
        continue
      q = (np.asarray(c, np.float32).reshape(4, 1, 2) + np.asarray(off, np.float32)).astype(np.float32)
      side = float(np.mean([np.linalg.norm(q[k, 0] - q[(k + 1) % 4, 0]) for k in range(4)]))
      win = int(np.clip(round(side / 12.0), 2, 8))
      r = cv2.cornerSubPix(gray, q.copy(), (win, win), (-1, -1),
                           (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 100, 0.001))
      moved = np.linalg.norm(r - q, axis=2).reshape(4)
      r[moved > 1.5] = q[moved > 1.5]
      return r.reshape(4, 2).astype(np.float64)
    return None

  def process(self, gray: np.ndarray, K: np.ndarray, depth: "Depth | None" = None) -> MarkerPose | None:
    corners = self.detect(gray)
    self._corners = corners
    if corners is None:
      return None
    n, rvs, tvs, errs = cv2.solvePnPGeneric(self.obj, corners.reshape(-1, 1, 2), K, np.zeros(5),
                                            flags=cv2.SOLVEPNP_IPPE_SQUARE)
    sols = sorted(((cv2.Rodrigues(rvs[k])[0], np.asarray(tvs[k]).reshape(3), float(np.ravel(errs)[k]))
                   for k in range(int(n))), key=lambda s: s[2])
    if len(sols) > 1 and self.prev_R is not None:  # static marker: keep the solution that matches the last one
      a = [float(np.linalg.norm(rotvec(self.prev_R.T @ s[0]))) for s in sols]
      if sols[1][2] < 4.0 * max(sols[0][2], 1e-6) and a[1] < a[0]:
        sols = [sols[1], sols[0]]
    R, t, err = sols[0]
    self.prev_R = R
    src, note = "PNP", "no depth"
    if depth is not None:
      sig_p = max(float(np.linalg.norm(t)) * 0.25 / max(_side_px(corners), 1.0), 5e-4)
      c, why = depth.marker_centre(corners, K, R[:, 2], t)
      t, src, note = fuse_range(t, sig_p, [] if c is None else [(c[0], c[1], "tag")], depth.cfg)
      note = note if c is not None else why
    if self.buf:
      t_med = np.median([b[1] for b in self.buf], axis=0)
      if (np.linalg.norm(t - t_med) > self.jump_reset_m
              or math.degrees(np.linalg.norm(rotvec(self.buf[-1][0].T @ R))) > self.jump_reset_deg):
        self.buf.clear()  # the phone (or the tag) moved: start averaging again
    self.buf.append((R, t))
    self.last = MarkerPose(mean_rotation([b[0] for b in self.buf]), np.median([b[1] for b in self.buf], axis=0),
                           corners, err, src, note)
    return self.last


def cube_pose_for_placement(obs, tracker, K, exclude_ids=(), depth: "Depth | None" = None,
                            min_faces: int | None = None):
  """((R_cam_cube, t_cam_cube, faces used, range source), "") from the live tracker, or (None, reason).

  With depth: the pose must be unambiguous and its range depth-fused (any number of faces).  Without depth:
  >= 2 faces.  Faces in ``exclude_ids`` (a marker known to disagree with the others) are left out: the pose
  is then re-estimated from the rest (the tracker's own state is not changed)."""
  need = min_faces if min_faces is not None else (1 if depth is not None else MIN_FACES)
  if obs is None or not obs.dets:
    return None, "cube not seen"
  used = tuple(i for i in obs.used if i not in exclude_ids)
  if obs.valid and obs.state == "TRACKING" and len(used) == len(obs.used):
    R, t = obs.R, obs.t
  else:
    dets = [d for d in obs.dets if d.id not in exclude_ids]
    if not dets:
      return None, "only excluded cube faces visible"
    o = tracker._estimate(dets, K, tracker.prev)
    if not o.valid or o.state != "TRACKING":
      return None, "cube pose ambiguous (one face)" if len(dets) == 1 else "cube faces disagree"
    R, t, used = o.R, o.t, tuple(o.used)
  if len(used) < need:
    return None, f"{len(used)} cube face(s) usable, need {need}"
  if depth is None:
    return (R, np.asarray(t, float), used, "PNP"), ""
  side = float(np.mean([_side_px(d.corners) for d in obs.dets if d.id in used]))
  sig_p = max(float(np.linalg.norm(t)) * 0.25 / max(side, 1.0) / math.sqrt(len(used)), 5e-4)
  centres, why = [], []
  for d in obs.dets:
    if d.id not in used:
      continue
    f = CUBE_FACES[d.id]
    c, w = depth.marker_centre(d.corners, K, R @ f.normal, R @ f.center + np.asarray(t, float))
    if c is None:
      why.append(f"ID{d.id}: {w}")
    else:
      centres.append((c[0] - R @ f.center, c[1], f"ID{d.id}"))
  p, src, note = fuse_range(t, sig_p, centres, depth.cfg)
  if src != "RGB_D_FUSED":
    return None, "depth not usable: " + "; ".join(why + ([note] if centres else []))
  return (R, p, used, src), ""


# ----------------------------------------------------------------------------- live monitor
class PlacementMonitor:
  """Per frame: tag pose, cube pose in the tag frame, errors vs the target, GO status."""

  def __init__(self, target: PlacementTarget, min_faces: int | None = None, marker_hold_s: float = 2.0,
               smooth_s: float = 0.4):
    self.target = target
    self.smooth_s = smooth_s                   # GO is decided on the median error of the last smooth_s
    self._recent: deque = deque()              # (t, err) measured
    self.min_faces = min_faces
    self.ref = ReferenceMarker(target.marker_dictionary, target.marker_id, target.marker_side_m)
    self.clock = GoClock(target.rule.hold_s)
    self.marker_hold_s = marker_hold_s
    self._ref_held: tuple | None = None
    self._last_err: dict | None = None
    self.hist: deque = deque(maxlen=400)       # (t, status, err or None)
    self.state: dict = {"status": NO_MARKER}
    self.K: np.ndarray | None = None
    self.cube_t: np.ndarray | None = None      # current cube centre, camera frame (for the arrow)

  def reset(self) -> None:
    self.clock = GoClock(self.target.rule.hold_s)
    self.hist.clear()
    self._recent.clear()

  def _smoothed(self, t: float, err: dict) -> dict:
    """Median of the errors measured in the last ``smooth_s`` (one-face poses jitter by ~2 mm / ~4 deg per frame)."""
    self._recent.append((t, err))
    while self._recent and self._recent[0][0] < t - self.smooth_s:
      self._recent.popleft()
    if len(self._recent) < 2:
      return err
    keys = ("dx_mm", "dy_mm", "dz_mm", "yaw_deg", "tilt_deg")
    out = {**err, **{k: float(np.median([e[k] for _, e in self._recent])) for k in keys}}
    out["inplane_mm"] = float(math.hypot(out["dx_mm"], out["dy_mm"]))
    return out

  def update(self, gray: np.ndarray, K: np.ndarray, obs, tracker, t: float, depth: "Depth | None" = None) -> dict:
    self.K = K
    mp = self.ref.process(gray, K, depth)
    if mp is None and self._ref_held is not None and t - self._ref_held[0] <= self.marker_hold_s:
      mp = self._ref_held[1]          # tag hidden for a moment (an arm in front): keep its last pose
    elif mp is not None:
      self._ref_held = (t, mp)
    cp, why = (None, "reference tag not seen") if mp is None else cube_pose_for_placement(
      obs, tracker, K, self.target.exclude_ids, depth, self.min_faces)
    err = shown = None
    self.cube_t = None
    if cp is None:
      go, held = self.clock.update(t, None)
      if self.clock.holding(t) and self.state.get("status") in (GO, NOT_YET) and self._last_err is not None:
        status, crit, shown = (GO if go else NOT_YET), self.state.get("criteria"), self._last_err
      else:
        status, crit = (NO_MARKER if mp is None else NO_CUBE), None
    else:
      R_c, t_c, used, _ = cp
      self.cube_t = np.asarray(t_c, float)
      R_mc, p_mc = relative_pose(mp.R, mp.t, R_c, t_c)
      err = placement_error(self.target, R_mc, p_mc)
      shown = self._last_err = self._smoothed(t, err)
      crit = criteria(shown, self.target.rule)
      go, held = self.clock.update(t, all(crit.values()))
      status = GO if go else NOT_YET
      why = ""
    turn = ""
    if shown is not None and crit is not None and not crit["yaw"] and mp is not None:
      # yaw > 0: turned counter-clockwise about the palm normal -> turn it back clockwise about it; seen from
      # the camera that is clockwise when the normal points towards the camera
      n_cam = mp.R @ self.target.R_marker_cube @ _NORMALS[self.target.face_up]
      p_cam = mp.R @ self.target.p_marker_cube_m + mp.t
      turn = "clockwise" if (shown["yaw_deg"] > 0) == (float(n_cam @ p_cam) < 0) else "counter-clockwise"
    self.state = {"time": t, "status": status, "held_s": round(held, 3), "hold_s": self.target.rule.hold_s,
                  "criteria": crit, "why": why, "turn": turn, "depth": depth is not None,
                  "cube_faces": list(cp[2]) if cp is not None else [],
                  "tag_range": None if mp is None else mp.range_source,
                  **({k: (round(v, 3) if isinstance(v, float) else v) for k, v in shown.items()} if shown else {})}
    self.hist.append((t, status, err))
    return self.state

  # .. for drawing
  def target_in_camera(self):
    mp = self.ref.last if self._ref_held is not None else None
    if mp is None:
      return None
    return mp.R @ self.target.R_marker_cube, mp.R @ self.target.p_marker_cube_m + mp.t

  def marker_corners(self) -> np.ndarray | None:
    return self.ref._corners

  def start_record(self, t0: float, window_s: float = 0.5, max_age_s: float = 2.0) -> dict:
    """Placement when the run / recording started: median over the measured frames in the last ``window_s``
    before it, else the latest measured frame up to ``max_age_s`` old (its age is reported)."""
    meas = [(t, e) for t, s, e in self.hist if e is not None and t <= t0 + 1e-6]
    win = [(t, e) for t, e in meas if t >= t0 - window_s]
    rec = {"at": dt.datetime.fromtimestamp(t0).astimezone().isoformat(timespec="milliseconds"),
           "target": self.target.path, "rule": asdict(self.target.rule), "window_s": window_s,
           "status_shown": self.state.get("status")}
    if not self.hist:
      rec.update(status="NO DATA", n_frames=0, note="the check had not run before the start")
      return rec
    if not win and meas and t0 - meas[-1][0] <= max_age_s:
      win = [meas[-1]]
    if not win:
      rec.update(status=self.state.get("status", NO_MARKER) if self.state.get("status") in (NO_CUBE, NO_MARKER)
                 else NO_CUBE, n_frames=0, note="no measured cube pose just before the start")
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


def describe(rec: dict | None) -> str:
  if not rec:
    return ""
  s = f"placement at start: {rec['status']}"
  if "inplane_mm" in rec:
    s += f"  ({rec['inplane_mm']:.1f} mm, yaw {rec['yaw_deg']:+.1f}°, dz {rec['dz_mm']:+.1f} mm)"
  return s


# ----------------------------------------------------------------------------- teach
class Teacher:
  """Average N frames of the cube placed on the target (tag and >= 2 cube faces measured) -> a target."""

  def __init__(self, dictionary: str, marker_id: int, side_m: float, frames: int = 60, exclude_faces=(),
               min_faces: int = MIN_FACES):
    self.ref = ReferenceMarker(dictionary, marker_id, side_m, smooth_n=frames)
    self.dictionary, self.marker_id, self.side_m = dictionary, marker_id, side_m
    self.frames = frames
    self.exclude_faces = list(exclude_faces)
    self.exclude_ids = tuple(i for i, f in CUBE_FACES.items() if f.letter in set(self.exclude_faces))
    self.min_faces = min_faces
    self.Rs, self.ps, self.Rm, self.tm, self.sources = [], [], [], [], []
    self.why = ""

  @property
  def done(self) -> bool:
    return len(self.Rs) >= self.frames

  def add(self, gray, K, obs, tracker, depth: "Depth | None" = None) -> bool:
    mp = self.ref.process(gray, K, depth)
    if mp is None:
      self.why = "reference tag not seen"
      return False
    cp, why = cube_pose_for_placement(obs, tracker, K, self.exclude_ids, depth, self.min_faces)
    if cp is None:
      self.why = why
      return False
    self.sources.append((mp.range_source, cp[3]))
    R_mc, p_mc = relative_pose(mp.R, mp.t, cp[0], cp[1])
    self.Rs.append(R_mc)
    self.ps.append(p_mc)
    self.Rm.append(mp.R)
    self.tm.append(mp.t)
    self.why = ""
    return True

  def finish(self, face_up: str, note: str = "", camera: str = "iPhone (asMagic)", max_sd_mm: float = 1.5,
             max_rot_dev_deg: float = 3.0) -> PlacementTarget:
    R_t = mean_rotation(self.Rs)
    p_t = np.mean(self.ps, axis=0)
    sd = 1000 * np.std(np.asarray(self.ps), axis=0)
    ang = [math.degrees(float(np.linalg.norm(rotvec(R_t.T @ R)))) for R in self.Rs]
    stats = {"frames": len(self.Rs), "position_sd_mm_marker_axes": sd.round(3).tolist(),
             "rotation_dev_deg_median": round(float(np.median(ang)), 3), "rotation_dev_deg_max": round(float(np.max(ang)), 3),
             "cube_faces_min": self.min_faces,
             "marker_range_source_share_fused": round(float(np.mean([a == "RGB_D_FUSED" for a, _ in self.sources])), 3),
             "cube_depth_source_share_fused": round(float(np.mean([b == "RGB_D_FUSED" for _, b in self.sources])), 3)}
    if np.max(sd) > max_sd_mm or np.max(ang) > max_rot_dev_deg:
      raise ValueError(f"the cube (or the phone) moved while teaching: position SD {sd.round(2).tolist()} mm, max "
                       f"rotation deviation {np.max(ang):.2f} deg (limits {max_sd_mm} mm, {max_rot_dev_deg} deg)")
    return PlacementTarget(self.dictionary, self.marker_id, self.side_m, R_t, p_t, face_up, camera,
                           dt.datetime.now().astimezone().isoformat(timespec="seconds"), note,
                           PlacementRule(note="defaults (placement check spec, 27 Nov); yaw period 90 deg"),
                           {"R": mean_rotation(self.Rm).tolist(), "t_m": np.mean(self.tm, axis=0).tolist()},
                           stats, None, [], self.exclude_faces,
                           "copied from the repo's target: face A's marker reads ~4 mm off M and U" if self.exclude_faces
                           else "")


def teach_live(ip: str, port: int = 8000, out: Path = TAUGHT_TARGET, frames: int = 60, face_up: str = "M",
               max_seconds: float = 60.0, from_target: Path | None = REPO_TARGET, note: str = "") -> Path | None:
  """Teach a target with the phone: place the cube by eye exactly as it should start (hand at rest), keep the
  cube, the hand and the phone still, then run this.  Uses frames with the tag and >= 2 cube faces measured
  (depth fused when the phone sends depth).  The tag, the excluded faces and the rule come from
  ``from_target`` (default: the repo's target).  An existing target at ``out`` is moved to superseded/."""
  import time

  from asmagic import ARDataSubscriber

  from .cube import CubeAnalyzer

  base = PlacementTarget.load(from_target) if from_target else None
  dictionary, mid, side = ((base.marker_dictionary, base.marker_id, base.marker_side_m) if base
                           else ("DICT_APRILTAG_36h11", 20, 0.05))
  excl = base.exclude_faces if base else []
  teacher = Teacher(dictionary, mid, side, frames, excl, min_faces=MIN_FACES)
  an = CubeAnalyzer()
  sub = ARDataSubscriber(ip, port=port, hwm=64, conflate=False)
  print(f"[placement] teaching from {ip}:{port}: {frames} frames with tag {dictionary} id {mid} and >= "
        f"{MIN_FACES} cube faces; face {face_up} must be up" + (f"; faces {excl} left out" if excl else ""))
  t0 = time.time()
  last_print = 0.0
  depth_seen = 0
  try:
    while not teacher.done and time.time() - t0 < max_seconds:
      f = sub.receive(timeout=200)
      if f is None or not f.has_color_image:
        continue
      try:
        rgb = f.color_array
      except Exception:
        rgb = None
      if rgb is None:  # HEVC: no picture until the first key frame
        continue
      now = time.time()
      a = an.update(rgb, f.camera_intrinsics_matrix, f.local_pose, now)
      dep = Depth.from_frame(f, (rgb.shape[1], rgb.shape[0]))
      depth_seen += dep is not None
      teacher.add(an.gray, a.K, a.obs, an.tracker, dep)
      if now - last_print >= 1.0:
        last_print = now
        print(f"[placement]   {len(teacher.Rs)}/{frames} good frames" + (f"  ({teacher.why})" if teacher.why else ""),
              flush=True)
  finally:
    sub.close()
  if not teacher.done:
    print(f"[placement] ✗ only {len(teacher.Rs)}/{frames} good frames in {max_seconds:.0f} s "
          f"(last reason: {teacher.why or '-'}) - nothing saved")
    return None
  try:
    tgt = teacher.finish(face_up, note or "taught with the iPhone (asrec placement-teach), cube placed by eye")
  except ValueError as e:
    print(f"[placement] ✗ {e} - nothing saved; hold still and teach again")
    return None
  if base is not None:
    tgt.rule = base.rule
    tgt.exclude_reason = base.exclude_reason
  out = Path(out)
  if out.exists():
    old = out.parent / "superseded" / f"{time.strftime('%Y%m%d_%H%M%S')}_{out.name}"
    old.parent.mkdir(parents=True, exist_ok=True)
    out.rename(old)
    print(f"[placement] previous target moved to {old}")
  tgt.save(out)
  print(f"[placement] ✓ saved {out}: cube {np.round(1000 * tgt.p_marker_cube_m, 1).tolist()} mm in the tag frame; "
        f"stats {json.dumps(tgt.stats)}; depth in {depth_seen} frames")
  return out
