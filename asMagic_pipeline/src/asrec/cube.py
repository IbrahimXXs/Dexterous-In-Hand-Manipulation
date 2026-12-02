"""Online cube spin analysis: which way the MBZUAI cube turns, how fast, how far.

Simplified from the experiment repo's offline pipeline
(Dexterous-In-Hand-Manipulation/training_source/project/real_world/cube_vision: tracker.py, yaw.py):

1. ArUco DICT_4X4_50 markers (IDs 0-5, one per face) are detected on the camera image.
2. Each marker gives two IPPE-square pose solutions, converted to a cube pose through the
   cube's marker layout.  With >= 2 faces the hypothesis that fits ALL visible corners best is
   refined (Levenberg-Marquardt); with one face the two-fold ambiguity is resolved by the
   previous pose, otherwise the frame is not used.
3. The frame-to-frame rotation increment of the cube is projected on the spin axis and summed
   (continuous angle, never a wrapped Euler angle).

Difference from the offline version: the axis.  Offline, the palm normal was unknown, so the
axis was estimated from the motion and its sign (= direction) was arbitrary.  asMagic sends the
ARKit camera pose with every frame, and ARKit's world frame is gravity aligned (+Y up), so here
the cube orientation is expressed in the world frame and the spin is measured about the vertical:
positive = counter-clockwise seen from above.  This also cancels any motion of a hand-held phone.
Without a pose the axis falls back to the motion estimate, signed towards the camera
(positive = counter-clockwise as seen from the camera).

Cube layout: copied from the repo's measured candidate (assets/mbzuai_cube/measured/
layout.measured_rgb.json + marker_print_layout.measured_rgb.json, confirmed on all six faces
in docs/realsense_setup_2026-11-25.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

CUBE_SIZE_M = 0.058
MARKER_SIZE_M = 0.01555
MARKER_OFFSET_M = (0.01696, -0.01221)  # marker centre = face centre + off[0] * marker_x + off[1] * marker_y
# id: (letter, colour, BGR, marker_x_in_cube, marker_y_in_cube); face normal = marker_x x marker_y
FACES = {
  0: ("M", "yellow", (0, 215, 255), (-1, 0, 0), (0, -1, 0)),   # +Z
  1: ("B", "red", (50, 40, 220), (0, 1, 0), (0, 0, 1)),     # +X
  2: ("Z", "green", (85, 160, 25), (-1, 0, 0), (0, 0, 1)),    # +Y
  3: ("U", "blue", (210, 95, 35), (-1, 0, 0), (0, 0, -1)),   # -Y
  4: ("A", "white", (240, 245, 245), (0, 1, 0), (0, 0, -1)),  # -X
  5: ("I", "orange", (30, 125, 245), (1, 0, 0), (0, -1, 0)),   # -Z
}
F_ARKIT_CV = np.diag([1.0, -1.0, -1.0])  # OpenCV camera (x right, y down, z forward) <-> ARKit camera (x right, y up, z back)


@dataclass
class Face:
  id: int
  letter: str
  colour: str
  bgr: tuple
  mx: np.ndarray
  my: np.ndarray
  normal: np.ndarray
  center: np.ndarray       # marker centre in the cube frame
  corners: np.ndarray      # (4, 3) marker corners TL, TR, BR, BL in the cube frame
  R_cube_marker: np.ndarray


def _faces() -> dict[int, Face]:
  h, s = CUBE_SIZE_M / 2, MARKER_SIZE_M / 2
  out = {}
  for i, (letter, colour, bgr, mx, my) in FACES.items():
    mx, my = np.array(mx, float), np.array(my, float)
    n = np.cross(mx, my)
    c = h * n + MARKER_OFFSET_M[0] * mx + MARKER_OFFSET_M[1] * my
    corners = np.array([c - s * mx + s * my, c + s * mx + s * my, c + s * mx - s * my, c - s * mx - s * my])
    out[i] = Face(i, letter, colour, bgr, mx, my, n, c, corners, np.stack([mx, my, n], axis=1))
  return out


CUBE_FACES = _faces()
_SQUARE = np.array([[-1, 1, 0], [1, 1, 0], [1, -1, 0], [-1, -1, 0]], float) * MARKER_SIZE_M / 2
_DIST = np.zeros(5)


def rotvec(R: np.ndarray) -> np.ndarray:
  return cv2.Rodrigues(np.asarray(R, np.float64))[0].reshape(3)


def rotmat(rv) -> np.ndarray:
  return cv2.Rodrigues(np.asarray(rv, np.float64).reshape(3, 1))[0]


def angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
  return math.degrees(float(np.linalg.norm(rotvec(Ra @ Rb.T))))


def quat_to_R(q) -> np.ndarray:
  x, y, z, w = (float(v) for v in q)
  n = x * x + y * y + z * z + w * w
  if n < 1e-12:
    raise ValueError("zero quaternion")
  s = 2.0 / n
  return np.array([[1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
                   [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
                   [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)]])


def R_to_quat(R: np.ndarray) -> np.ndarray:
  """[x, y, z, w]."""
  m = np.asarray(R, float)
  tr = np.trace(m)
  if tr > 0:
    s = math.sqrt(tr + 1.0) * 2
    w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
  elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
    s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
    w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
  elif m[1, 1] > m[2, 2]:
    s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
    w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
  else:
    s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
    w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
  return np.array([x, y, z, w])


# ------------------------------------------------------------------------------------------ tracker
@dataclass
class Detection:
  id: int
  corners: np.ndarray  # (4, 2) TL, TR, BR, BL

  @property
  def side_px(self) -> float:
    c = self.corners
    return float(np.mean([np.linalg.norm(c[k] - c[(k + 1) % 4]) for k in range(4)]))


@dataclass
class CubeObs:
  state: str                       # TRACKING | PARTIAL | LOST
  R: np.ndarray | None = None      # camera(OpenCV) <- cube
  t: np.ndarray | None = None      # cube centre in the camera frame [m]
  used: tuple = ()                 # marker ids used for the pose
  rejected: tuple = ()
  dets: list = field(default_factory=list)
  rms_px: float | None = None
  ambiguous: bool = False

  @property
  def valid(self) -> bool:
    return self.R is not None and not self.ambiguous


class CubeTracker:
  """Compact port of the repo's CubeTracker (hypotheses from IPPE, inliers on all corners, LM)."""

  def __init__(self, prior_max_age_s: float = 0.5, prior_max_deg: float = 35.0, ambiguity_ratio: float = 4.0,
               inlier_px: float = 4.0, inlier_rel: float = 3.0, good_rms_px: float = 2.5):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE  # cornerSubPix below, window scaled to marker
    self._det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
    self.prior_max_age_s, self.prior_max_deg, self.ambiguity_ratio = prior_max_age_s, prior_max_deg, ambiguity_ratio
    self.inlier_px, self.inlier_rel, self.good_rms_px = inlier_px, inlier_rel, good_rms_px
    self.prev: tuple[float, np.ndarray, np.ndarray] | None = None

  def detect(self, gray: np.ndarray) -> list[Detection]:
    corners, ids, _ = self._det.detectMarkers(gray)
    if ids is None:
      return []
    best: dict[int, Detection] = {}
    for c, i in zip(corners, np.asarray(ids).reshape(-1)):
      i = int(i)
      if i not in CUBE_FACES:
        continue
      q = np.asarray(c, np.float32).reshape(4, 1, 2)
      d = Detection(i, q.reshape(4, 2).astype(np.float64))
      x, y = d.corners[:, 0], d.corners[:, 1]
      area = 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))
      if area <= 0 or d.side_px < 8:
        continue
      win = int(np.clip(round(d.side_px / 12.0), 2, 5))
      r = cv2.cornerSubPix(gray, q.copy(), (win, win), (-1, -1),
                           (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 50, 0.001))
      moved = np.linalg.norm(r - q, axis=2).reshape(4)
      r[moved > 1.5] = q[moved > 1.5]
      d.corners = r.reshape(4, 2).astype(np.float64)
      if i not in best or d.side_px > best[i].side_px:
        best[i] = d
    return [best[k] for k in sorted(best)]

  @staticmethod
  def _obj(dets) -> np.ndarray:
    return np.concatenate([CUBE_FACES[d.id].corners for d in dets], axis=0)

  def _errors(self, dets, R, t, K) -> dict[int, float]:
    p, _ = cv2.projectPoints(self._obj(dets), rotvec(R), np.asarray(t, float), K, _DIST)
    p = p.reshape(len(dets), 4, 2)
    return {d.id: float(np.sqrt(np.mean(np.sum((p[k] - d.corners) ** 2, axis=1)))) for k, d in enumerate(dets)}

  def _ippe(self, d: Detection, K) -> list[tuple[np.ndarray, np.ndarray, float]]:
    n, rvs, tvs, errs = cv2.solvePnPGeneric(_SQUARE, d.corners, K, _DIST, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    f = CUBE_FACES[d.id]
    out = []
    for k in range(int(n)):
      R = rotmat(rvs[k]) @ f.R_cube_marker.T
      t = np.asarray(tvs[k], float).reshape(3) - R @ f.center
      out.append((R, t, float(np.asarray(errs).reshape(-1)[k])))
    return sorted(out, key=lambda s: s[2])

  def _refine(self, dets, R, t, K):
    img = np.concatenate([d.corners for d in dets], axis=0)
    rv, tv = cv2.solvePnPRefineLM(self._obj(dets), img, K, _DIST, rotvec(R).reshape(3, 1).copy(),
                                  np.asarray(t, float).reshape(3, 1).copy(),
                                  (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 1e-10))
    return rotmat(rv), tv.reshape(3)

  def update(self, gray: np.ndarray, K: np.ndarray, now: float) -> CubeObs:
    dets = self.detect(gray)
    if not dets:
      return CubeObs("LOST")
    prior = self.prev if self.prev is not None and now - self.prev[0] <= self.prior_max_age_s else None
    obs = self._estimate(dets, K, prior)
    obs.dets = dets
    if obs.valid:
      self.prev = (now, obs.R.copy(), obs.t.copy())
    return obs

  def _estimate(self, dets, K, prior) -> CubeObs:
    sols = {d.id: self._ippe(d, K) for d in dets}
    if len(dets) == 1:
      d = dets[0]
      s = sols[d.id]
      best, ambiguous, temporal = s[0], True, False
      if len(s) > 1:
        ambiguous = s[1][2] / max(s[0][2], 1e-9) < self.ambiguity_ratio
        if prior is not None:
          a = [angle_deg(prior[1], x[0]) for x in s[:2]]
          k = int(np.argmin(a))
          if min(a) <= self.prior_max_deg and max(a) > min(a) + 10.0:
            best, ambiguous, temporal = s[k], False, True
      R, t = self._refine([d], best[0], best[1], K)
      rms = self._errors([d], R, t, K)[d.id]
      state = "TRACKING" if temporal and rms <= self.good_rms_px else "PARTIAL"
      return CubeObs(state, R, t, (d.id,), (), [], rms, ambiguous)
    hyps = [(R, t) for v in sols.values() for R, t, _ in v]
    if prior is not None:
      hyps.append((prior[1], prior[2]))
    best = None
    for R0, t0 in hyps:
      e = self._errors(dets, R0, t0, K)
      thr = max(self.inlier_px, self.inlier_rel * min(e.values()))
      inl = [d for d in dets if e[d.id] <= thr]
      score = (len(inl), -float(np.mean([e[d.id] for d in inl])) if inl else -1e9)
      if best is None or score > best[0]:
        best = (score, R0, t0, inl)
    _, R, t, inl = best
    if len(inl) == 1:
      obs = self._estimate(inl, K, prior)
      obs.rejected = tuple(d.id for d in dets if d not in inl)
      return obs
    R, t = self._refine(inl, R, t, K)
    e = self._errors(inl, R, t, K)
    rms = float(np.sqrt(np.mean(np.square(list(e.values())))))
    state = "TRACKING" if rms <= self.good_rms_px else "PARTIAL"
    return CubeObs(state, R, t, tuple(d.id for d in inl), tuple(d.id for d in dets if d not in inl), [], rms, False)


# ------------------------------------------------------------------------------------------ spin
class SpinCounter:
  """Continuous rotation about an axis from successive orientations (port of the repo's YawAccumulator)."""

  def __init__(self, rate_window_s: float = 0.5, max_step_s: float = 0.15, max_bridge_s: float = 0.6,
               max_bridge_deg: float = 120.0, max_rate_rad_s: float = 15.0):
    self.rate_window_s, self.max_step_s = rate_window_s, max_step_s
    self.max_bridge_s, self.max_bridge_deg, self.max_rate = max_bridge_s, max_bridge_deg, max_rate_rad_s
    self.reset()

  def reset(self) -> None:
    self._R = None
    self._t = None
    self.t: list[float] = []
    self.inc: list[np.ndarray] = []
    self.excluded_s = 0.0
    self.excluded_gaps = 0

  def restart_chain(self) -> None:
    """Forget the last orientation (e.g. the reference frame changed); the total is kept."""
    self._R = self._t = None

  def update(self, t: float, R: np.ndarray) -> None:
    if self._R is None:
      self._R, self._t = R, t
      return
    dt = t - self._t
    if dt <= 0:
      return
    rv = rotvec(R @ self._R.T)
    ang = float(np.linalg.norm(rv))
    if dt > self.max_step_s:  # gap (cube hidden): bridge only when short and unambiguous
      if dt <= self.max_bridge_s and math.degrees(ang) < self.max_bridge_deg and ang <= self.max_rate * dt:
        self._add(t, rv)
      else:
        self.excluded_s += dt
        self.excluded_gaps += 1
    elif ang <= self.max_rate * dt:
      self._add(t, rv)
    self._R, self._t = R, t

  def _add(self, t: float, rv: np.ndarray) -> None:
    self.t.append(t)
    self.inc.append(rv)

  def estimated_axis(self) -> np.ndarray | None:
    if len(self.inc) < 5:
      return None
    V = np.asarray(self.inc)
    w, U = np.linalg.eigh(V.T @ V)
    return U[:, -1]

  def series(self, axis: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    if axis is None or not self.inc:
      return np.zeros(0), np.zeros(0)
    return np.asarray(self.t), np.cumsum(np.asarray(self.inc) @ axis)

  @staticmethod
  def rate(t: np.ndarray, y: np.ndarray, now: float, window_s: float) -> float | None:
    if len(t) < 3 or now - t[-1] > 0.3:
      return None
    m = t >= t[-1] - window_s
    if m.sum() < 3:
      return None
    A = np.stack([t[m] - t[m][-1], np.ones(int(m.sum()))], axis=1)
    return float(np.linalg.lstsq(A, y[m], rcond=None)[0][0])


# ------------------------------------------------------------------------------------------ analyzer
STILL_RPM = 2.0  # below this the cube counts as not turning


@dataclass
class Analysis:
  obs: CubeObs
  K: np.ndarray
  frame: str                      # "world" (ARKit, gravity axis) | "camera" (no pose: motion axis)
  yaw_rad: float = 0.0
  rpm: float | None = None
  t_series: np.ndarray = field(default_factory=lambda: np.zeros(0))
  y_series: np.ndarray = field(default_factory=lambda: np.zeros(0))
  top_face: int | None = None
  up_cv: np.ndarray | None = None  # world up in the OpenCV camera frame (for drawing)
  lost_for_s: float = 0.0
  tilt_deg: float | None = None    # angle between the top face's normal and the vertical

  @property
  def quarter_turns(self) -> float:
    return abs(self.yaw_rad) / (math.pi / 2)

  @property
  def direction(self) -> str:
    """'ccw' | 'cw' | 'still' from the current speed; positive = counter-clockwise seen from above."""
    if self.rpm is None or abs(self.rpm) < STILL_RPM:
      return "still"
    return "ccw" if self.rpm > 0 else "cw"


class CubeAnalyzer:
  def __init__(self, up: str = "y"):
    self.tracker = CubeTracker()
    self.spin = SpinCounter()
    self.up_w = np.array([0.0, 1.0, 0.0]) if up == "y" else np.array([0.0, 0.0, 1.0])
    self.frame: str | None = None
    self.last_valid_t: float | None = None
    self.tracked = 0
    self.frames = 0
    self.last: Analysis | None = None
    self.gray: np.ndarray | None = None

  def reset(self) -> None:
    self.spin.reset()
    self.tracked = self.frames = 0

  @staticmethod
  def intrinsics_for(K, w: int, h: int) -> np.ndarray:
    """ARKit K belongs to the sent (sensor-orientation) RGB size; rescale if the size differs."""
    if K is None:
      f = 0.75 * w
      return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    K = np.asarray(K, float).copy()
    if K[0, 2] > 0 and abs(2 * K[0, 2] - w) / w > 0.25:
      sx, sy = w / (2 * K[0, 2]), h / (2 * K[1, 2])
      K[0] *= sx
      K[1] *= sy
    return K

  def update(self, rgb: np.ndarray, K, pose7, t: float) -> Analysis:
    h, w = rgb.shape[:2]
    K = self.intrinsics_for(K, w, h)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    self.gray = gray  # reused by the placement check
    obs = self.tracker.update(gray, K, t)
    self.frames += 1
    R_w_cv = None
    p = np.asarray(pose7, float).ravel() if pose7 is not None else np.zeros(0)
    if p.size == 7 and np.any(p[3:]):
      try:
        R_w_cv = quat_to_R(p[3:]) @ F_ARKIT_CV
      except ValueError:
        R_w_cv = None
    frame = "world" if R_w_cv is not None else "camera"
    if frame != self.frame:
      self.spin.restart_chain()
      self.frame = frame
    up_cv = R_w_cv.T @ self.up_w if R_w_cv is not None else None
    top = None
    tilt = None
    if obs.valid:
      self.tracked += 1
      self.last_valid_t = t
      self.spin.update(t, R_w_cv @ obs.R if R_w_cv is not None else obs.R)
      if up_cv is not None:
        top = max(CUBE_FACES, key=lambda i: float((obs.R @ CUBE_FACES[i].normal) @ up_cv))
        c = float(np.clip((obs.R @ CUBE_FACES[top].normal) @ up_cv / np.linalg.norm(up_cv), -1, 1))
        tilt = math.degrees(math.acos(c))
    if frame == "world":
      axis = self.up_w
    else:
      axis = self.spin.estimated_axis()
      if axis is not None and obs.t is not None and axis @ (-obs.t) < 0:
        axis = -axis  # point towards the camera: positive = counter-clockwise as seen from the camera
    ts, ys = self.spin.series(axis)
    r = SpinCounter.rate(ts, ys, t, self.spin.rate_window_s)
    a = Analysis(obs, K, frame, float(ys[-1]) if len(ys) else 0.0, None if r is None else r * 60 / (2 * math.pi),
                 ts, ys, top, up_cv, 0.0 if self.last_valid_t is None else t - self.last_valid_t, tilt)
    self.last = a
    return a

  def summary(self) -> dict:
    a = self.last
    if a is None:
      return {"frames": 0}
    return {"frames": self.frames, "tracked_fraction": round(self.tracked / max(self.frames, 1), 3),
            "axis": "vertical (ARKit gravity), + = counter-clockwise seen from above" if a.frame == "world"
            else "estimated from motion, + = counter-clockwise seen from the camera",
            "total_deg": round(math.degrees(a.yaw_rad), 1), "quarter_turns": round(a.quarter_turns, 2),
            "revolutions": round(abs(a.yaw_rad) / (2 * math.pi), 3),
            "net_direction": "ccw" if a.yaw_rad > 0 else ("cw" if a.yaw_rad < 0 else "none"),
            "excluded_gaps": self.spin.excluded_gaps, "excluded_s": round(self.spin.excluded_s, 2)}


def up_angle_on_screen(pose7, rotation_q: int, up: str = "y") -> float | None:
  """Angle (deg) between ARKit's vertical and the upright screen's 'up' (0 = straight up, + = tilted clockwise).

  A phone held upright in portrait should give roughly 0; about +-90 or 180 means the axis convention
  (--up) does not match the app's settings.
  """
  p = np.asarray(pose7, float).ravel() if pose7 is not None else np.zeros(0)
  if p.size != 7 or not np.any(p[3:]):
    return None
  up_w = np.array([0.0, 1.0, 0.0]) if up == "y" else np.array([0.0, 0.0, 1.0])
  u = (quat_to_R(p[3:]) @ F_ARKIT_CV).T @ up_w
  dx, dy = float(u[0]), float(u[1])
  for _ in range(rotation_q % 4):  # sensor image -> upright: rotate clockwise
    dx, dy = -dy, dx
  if math.hypot(dx, dy) < 0.2:
    return None  # camera looks straight up/down: no in-image direction
  return math.degrees(math.atan2(dx, -dy))


def gravity_quarter_turns(pose7, up: str = "y", min_in_image: float = 0.35) -> int | None:
  """Clockwise quarter turns that make the sensor image upright with respect to gravity.

  None when the camera looks (nearly) straight up or down: gravity then has no direction in the image.
  """
  p = np.asarray(pose7, float).ravel() if pose7 is not None else np.zeros(0)
  if p.size != 7 or not np.any(p[3:]):
    return None
  up_w = np.array([0.0, 1.0, 0.0]) if up == "y" else np.array([0.0, 0.0, 1.0])
  u = (quat_to_R(p[3:]) @ F_ARKIT_CV).T @ up_w
  dx, dy = float(u[0]), float(u[1])
  if math.hypot(dx, dy) < min_in_image:
    return None
  best, best_q = -2.0, 0
  for q in range(4):
    if -dy > best:  # alignment with screen-up (0, -1)
      best, best_q = -dy, q
    dx, dy = -dy, dx  # rotate the direction one quarter turn clockwise
  return best_q
