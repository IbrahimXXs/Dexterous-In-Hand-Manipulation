"""Stand-in for the iPhone: publishes synthetic asMagic AR messages over ZeroMQ.

Renders the six-marker MBZUAI cube (same layout as asrec.cube) spinning about the vertical axis,
seen by a phone held in portrait above and in front of it, with a matching ARKit camera pose, the
hand's reference tag (AprilTag 36h11 id 20, 50 mm) behind it and a ray-cast depth map (like ARKit's
256 x 192 scene depth, all high confidence).
Uses asMagic's own protobuf schema, so the recorder is exercised exactly as with a phone:

  asrec fake-phone --spin-rpm 10                 # terminal 1 (+ = counter-clockwise seen from above)
  asrec record --ip 127.0.0.1                    # terminal 2
"""

from __future__ import annotations

import math
import time

import cv2
import numpy as np

from .cube import CUBE_FACES, CUBE_SIZE_M, F_ARKIT_CV, R_to_quat


def _rot_y(a: float) -> np.ndarray:
  c, s = math.cos(a), math.sin(a)
  return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


# cube body -> ARKit world (y up): cube +Z (face M) up
_B = np.stack([[1, 0, 0], [0, 0, -1], [0, 1, 0]], axis=1).astype(float)  # columns: cube x, y, z in world
_MARKERS = {}
TAG_ID, TAG_SIDE_M = 20, 0.05
TAG_CENTRE_W = np.array([0.0, 0.06, -0.10])   # reference tag: upright, facing the phone (+z), behind the cube
TAG_R_W = np.eye(3)                             # tag frame (x right, y up, z out of the face) -> world


def _tag_img() -> np.ndarray:
  if "tag" not in _MARKERS:
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    _MARKERS["tag"] = cv2.aruco.generateImageMarker(d, TAG_ID, 200)
  return _MARKERS["tag"]


def _square(c, R, half):
  """Corners TL, TR, BR, BL of a square (OpenCV marker order) in the world."""
  return np.array([c + R @ np.array([x, y, 0.0]) * half for x, y in ((-1, 1), (1, 1), (1, -1), (-1, -1))])


def cube_pose_w(theta: float, offset_m=(0.0, 0.0, 0.0), yaw0_deg: float = 0.0):
  """Cube body -> world rotation and centre."""
  return _rot_y(theta + math.radians(yaw0_deg)) @ _B, np.asarray(offset_m, float)


def _marker_img(i: int) -> np.ndarray:
  if i not in _MARKERS:
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    _MARKERS[i] = cv2.aruco.generateImageMarker(d, i, 120)
  return _MARKERS[i]


def camera_pose(t: float, distance: float = 0.30, elevation_deg: float = 40.0, wobble_deg: float = 0.0):
  """Portrait phone looking at the cube (world origin).  Returns R_w_cv (OpenCV camera -> world), position."""
  el = math.radians(elevation_deg)
  az = math.radians(wobble_deg) * math.sin(0.7 * t)
  p = distance * np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])
  f = -p / np.linalg.norm(p)
  up = np.array([0.0, 1.0, 0.0])
  u = up - (up @ f) * f
  u /= np.linalg.norm(u)
  r = np.cross(f, u)
  # sensor image is landscape; asMagic rotates it 1 quarter turn clockwise to portrait:
  # sensor +x = portrait down, sensor +y = portrait left
  return np.stack([-u, -r, f], axis=1), p


def _warp_into(img, src, quad_px):
  H, W = img.shape[:2]
  s = src.shape[0] - 1
  Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [s, 0], [s, s], [0, s]]), quad_px.reshape(4, 2).astype(np.float32))
  warped = cv2.warpPerspective(cv2.cvtColor(src, cv2.COLOR_GRAY2BGR), Hm, (W, H), flags=cv2.INTER_LINEAR)
  mask = cv2.warpPerspective(np.full_like(src, 255), Hm, (W, H), flags=cv2.INTER_NEAREST)
  img[mask > 0] = warped[mask > 0]


def _planes(theta, R_w_cv, p_w, offset_m, yaw0_deg, tag: bool):
  """Visible flat pieces in the OpenCV camera frame: (corners (4, 3), kind, data)."""
  out = []
  to_cam = lambda X: (np.asarray(X) - p_w) @ R_w_cv
  if tag:
    out.append((to_cam(_square(TAG_CENTRE_W, TAG_R_W, 0.035)), "tag_bg", None))
    out.append((to_cam(_square(TAG_CENTRE_W + TAG_R_W[:, 2] * 1e-4, TAG_R_W, TAG_SIDE_M / 2)), "tag", None))
  R_w_cube, c_w = cube_pose_w(theta, offset_m, yaw0_deg)
  R = R_w_cv.T @ R_w_cube
  t = to_cam(c_w)
  h = CUBE_SIZE_M / 2
  for i, f in CUBE_FACES.items():
    if (R @ f.normal) @ (-(R @ (h * f.normal) + t)) <= 0:
      continue  # back face
    fc = h * f.normal
    quad = np.array([fc - h * f.mx + h * f.my, fc + h * f.mx + h * f.my, fc + h * f.mx - h * f.my, fc - h * f.mx - h * f.my])
    out.append((quad @ R.T + t, "face", i))
    out.append(((f.corners + 1e-4 * f.normal) @ R.T + t, "marker", i))
  return out


def depth_map(theta, R_w_cv, p_w, K, size_wh=(640, 480), dsize=(256, 192), offset_m=(0, 0, 0), yaw0_deg=0.0,
              tag: bool = True, background_m: float = 0.6) -> np.ndarray:
  """Ray-cast z depth (m) at the depth map's resolution, same field of view as the colour image."""
  W, H = size_wh
  dw, dh = dsize
  sx, sy = dw / W, dh / H
  vd, ud = np.mgrid[0:dh, 0:dw]
  u, v = (ud + 0.5) / sx - 0.5, (vd + 0.5) / sy - 0.5
  rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=-1)
  z = np.full((dh, dw), background_m)
  for P, kind, _ in _planes(0.0 if theta is None else theta, R_w_cv, p_w, offset_m, yaw0_deg, tag):
    if kind in ("marker", "tag"):
      continue
    pp = P @ K.T
    px = (pp[:, :2] / pp[:, 2:3] + 0.5) * [sx, sy] - 0.5
    m = np.zeros((dh, dw), np.uint8)
    cv2.fillConvexPoly(m, np.round(px).astype(np.int32), 1)
    n = np.cross(P[1] - P[0], P[3] - P[0])
    zz = float(n @ P[0]) / (rays @ n)
    sel = (m > 0) & (zz > 0)
    z[sel] = np.minimum(z[sel], zz[sel])
  return z


def render(theta: float, R_w_cv: np.ndarray, p_w: np.ndarray, K: np.ndarray, size_wh=(640, 480),
           offset_m=(0.0, 0.0, 0.0), yaw0_deg: float = 0.0, tag: bool = True) -> np.ndarray:
  W, H = size_wh
  img = np.full((H, W, 3), (58, 52, 46), np.uint8)
  cv2.rectangle(img, (0, int(H * 0.0)), (W, H), (70, 64, 58), -1)
  if tag:
    for P, kind, _ in _planes(theta, R_w_cv, p_w, offset_m, yaw0_deg, True)[:2]:
      pp = P @ K.T
      px = pp[:, :2] / pp[:, 2:3]
      if kind == "tag_bg":
        cv2.fillConvexPoly(img, np.round(px).astype(np.int32), (235, 235, 235), cv2.LINE_AA)
      else:
        _warp_into(img, _tag_img(), px)
  R_w_cube, c_w = cube_pose_w(theta, offset_m, yaw0_deg)
  R = R_w_cv.T @ R_w_cube
  t = R_w_cv.T @ (c_w - p_w)
  rv = cv2.Rodrigues(R)[0]
  h = CUBE_SIZE_M / 2
  for i, f in CUBE_FACES.items():
    n_cam = R @ f.normal
    c_cam = R @ (h * f.normal) + t
    if n_cam @ (-c_cam) <= 0:
      continue  # back face
    fc = h * f.normal
    quad = np.array([fc - h * f.mx + h * f.my, fc + h * f.mx + h * f.my, fc + h * f.mx - h * f.my, fc - h * f.mx - h * f.my])
    pq, _ = cv2.projectPoints(quad, rv, t, K, np.zeros(5))
    cv2.fillConvexPoly(img, pq.reshape(-1, 2).astype(np.int32), f.bgr, cv2.LINE_AA)
    pm, _ = cv2.projectPoints(f.corners, rv, t, K, np.zeros(5))
    m = _marker_img(i)
    s = m.shape[0] - 1
    Hm = cv2.getPerspectiveTransform(np.float32([[0, 0], [s, 0], [s, s], [0, s]]), pm.reshape(4, 2).astype(np.float32))
    warped = cv2.warpPerspective(cv2.cvtColor(m, cv2.COLOR_GRAY2BGR), Hm, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full_like(m, 255), Hm, (W, H), flags=cv2.INTER_NEAREST)
    img[mask > 0] = warped[mask > 0]
  return img


def run(bind: str = "127.0.0.1", port: int = 8000, fps: float = 30.0, size_wh=(640, 480),
        seconds: float | None = None, quiet: bool = False, spin_rpm: float = 10.0, wobble_deg: float = 0.0,
        hide_every_s: float | None = None, offset_m=(0.0, 0.0, 0.0), yaw0_deg: float = 0.0) -> int:
  """hide_every_s: every N seconds the cube is hidden for 0.3 s (a finger passing in front).
  offset_m / yaw0_deg: move / turn the cube from its home position (placement-check tests)."""
  import zmq
  from asmagic.proto import phone_msg_pb2

  ctx = zmq.Context()
  ar = ctx.socket(zmq.PUB)
  ar.bind(f"tcp://{bind}:{port}")
  W, H = size_wh
  K = np.array([[0.73 * W, 0, W / 2], [0, 0.73 * W, H / 2], [0, 0, 1.0]])
  dw, dh = 256, 192
  omega = spin_rpm * 2 * math.pi / 60
  if not quiet:
    print(f"[fake-phone] AR on tcp://{bind}:{port}, {fps:g} fps, {W}x{H}, cube {spin_rpm:+g} rpm "
          f"({'counter-clockwise' if spin_rpm > 0 else 'clockwise'} seen from above); Ctrl+C to stop")
  t0 = time.monotonic()
  k = 0
  try:
    while seconds is None or time.monotonic() - t0 < seconds:
      t = time.monotonic() - t0
      R_w_cv, p_w = camera_pose(t, wobble_deg=wobble_deg)
      img = render(omega * t, R_w_cv, p_w, K, size_wh, offset_m, yaw0_deg)
      z = depth_map(omega * t, R_w_cv, p_w, K, size_wh, (dw, dh), offset_m, yaw0_deg)
      if hide_every_s and (t % hide_every_s) < 0.3:
        cv2.rectangle(img, (0, 0), (W, H), (40, 120, 200), -1)  # "finger" covers the view
      ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
      m = phone_msg_pb2.Phone()
      m.timestamp = time.time()
      m.source_timestamp = time.monotonic()
      m.frame_id = k + 1
      m.color_img = jpg.tobytes()
      m.rgb_codec = phone_msg_pb2.RGB_CODEC_JPEG
      m.rgb_width, m.rgb_height = W, H
      m.rgb_is_key_frame = True
      m.depth_img = np.clip(np.round(z / 0.0001), 0, 65535).astype("<u2").tobytes()
      m.depth_confidence = np.full((dh, dw), 2, np.uint8).tobytes()
      m.depth_width, m.depth_height = dw, dh
      m.depth_meters_per_unit = 0.0001
      R_wc = R_w_cv @ F_ARKIT_CV  # ARKit camera (x right, y up, z back) -> world
      pose = [*p_w, *R_to_quat(R_wc)]
      m.local_pose.extend(pose)
      m.global_pose.extend(pose)
      m.velocity.extend([0.0, 0.0, 0.0])
      m.camersIntrinsics.extend([K[0, 0], 0, 0, 0, K[1, 1], 0, K[0, 2], K[1, 2], 1])  # column-major
      m.session_identifier = "fake-session"
      m.image_rotation_quarter_turns_clockwise = 1
      ar.send(m.SerializeToString())
      k += 1
      time.sleep(max(0.0, t0 + k / fps - time.monotonic()))
  except KeyboardInterrupt:
    pass
  finally:
    ar.close(0)
    ctx.term()
  if not quiet:
    print(f"[fake-phone] sent {k} AR frames")
  return k
