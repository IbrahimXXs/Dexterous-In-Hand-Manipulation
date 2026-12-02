"""Live dashboard in the style of the asMagic cube-tracking videos (1280 x 720).

Left (720 x 720): a square crop that follows the cube, with the cube drawn as a translucent cyan box,
its body axes (x red, y green, z blue), the marker outlines with their IDs and a bounding box; a top bar
with the title, time and frame.  Right: a dark panel with the policy / recording, the spin numbers, two
time charts (cumulative yaw and yaw rate), the full camera frame with the crop outlined and a yaw dial.
The same image is shown in the window and written to video_ui.mp4.

Placement check (P key / --placement, before a run): the reference tag outlined, the target cube drawn
dashed (green at GO), a red arrow from the cube to the target, a GO / NOT YET banner, and in the panel
the per-criterion errors in place of the charts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time

import cv2
import numpy as np

from .cube import CUBE_FACES, CUBE_SIZE_M, Analysis, rotvec

WINDOW = "asrec (SPACE record/stop, R reset, P placement, Q quit)"
W, H, LEFT = 1280, 720, 720
FONT_REG = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]
FONT_BOLD = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]

# colours (BGR)
BG = (23, 17, 13)
LABEL = (165, 158, 150)
WHITE = (245, 245, 245)
GREEN_TXT = (110, 220, 120)
RED_TXT = (90, 90, 245)
ORANGE = (0, 165, 255)
CYAN = (230, 220, 60)
PL_COL = {"GO": (60, 175, 60), "NOT YET": (50, 50, 215)}   # banner colours (else grey)
PL_TAG = (0, 200, 255)
PILL = {"run": (80, 175, 76), "rec": (50, 50, 210), "ended": (170, 110, 40), "wait": (90, 90, 90), "idle": (90, 90, 90)}
STATUS_TXT = {"run": (110, 220, 120), "rec": (90, 90, 245), "ended": (230, 170, 90), "wait": LABEL, "idle": LABEL}
CHART_BG = (34, 28, 24)
SHADE_RUN = (40, 72, 40)
SHADE_PRE = (30, 55, 85)
SHADE_POST = (85, 55, 30)
YAW_LINE = (80, 110, 255)
RATE_LINE = (255, 200, 60)
LOST_AFTER_S = 3.0  # cube not seen this long -> "CUBE LOST"
_fonts: dict = {}


def _font(size: int, bold: bool = False):
  key = (size, bold)
  if key not in _fonts:
    from PIL import ImageFont
    f = None
    for p in (FONT_BOLD if bold else FONT_REG):
      if Path(p).is_file():
        f = ImageFont.truetype(p, size)
        break
    _fonts[key] = f
  return _fonts[key]


class Texts:
  """Collect text and draw it in one PIL pass (anti-aliased DejaVu Sans, like the asMagic panel)."""

  def __init__(self):
    self.items = []

  def add(self, s: str, xy, size: int = 14, bgr=WHITE, bold: bool = False, anchor: str = "la"):
    self.items.append((s, (int(xy[0]), int(xy[1])), size, bgr, bold, anchor))

  def render(self, img: np.ndarray) -> np.ndarray:
    if not self.items:
      return img
    if _font(14) is None:  # no TrueType font: OpenCV fallback
      for s, xy, size, bgr, bold, _ in self.items:
        cv2.putText(img, s.encode("ascii", "replace").decode(), (xy[0], xy[1] + size), cv2.FONT_HERSHEY_SIMPLEX,
                    size / 32, bgr, 2 if bold else 1, cv2.LINE_AA)
      return img
    from PIL import Image, ImageDraw
    pil = Image.fromarray(img[..., ::-1])
    d = ImageDraw.Draw(pil)
    for s, xy, size, bgr, bold, anchor in self.items:
      d.text(xy, s, font=_font(size, bold), fill=(bgr[2], bgr[1], bgr[0]), anchor=anchor)
    return np.asarray(pil)[..., ::-1].copy()


@dataclass
class UIContext:
  title: str = "live"                    # big title (policy name in follow mode)
  subtitle: str = "label: manual recording"
  status: str = "PREVIEW"
  status_kind: str = "idle"              # idle | wait | rec | run | ended
  session: str = ""                      # top right, line 1
  rec_name: str = ""                     # top right, bold
  started: str = ""                      # top right, date / time
  source: str = ""                       # top right, e.g. "640x480 @ 19.6 fps"
  frame: int = 0
  hud: list = field(default_factory=list)
  run_start: float | None = None         # absolute times: green chart band while the kit run is active
  run_end: float | None = None
  placement: object = None               # a placement.PlacementMonitor while the check is shown
  placement_note: str = ""               # e.g. "placement at start: GO (1.2 mm ...)" during a recording


_ROT = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)
_EDGES = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * CUBE_SIZE_M / 2
_FACE_QUADS = {i: CUBE_SIZE_M / 2 * np.array([f.normal - f.mx + f.my, f.normal + f.mx + f.my,
                                               f.normal + f.mx - f.my, f.normal - f.mx - f.my])
               for i, f in CUBE_FACES.items()}


def _to_upright(pts: np.ndarray, q: int, Ws: int, Hs: int) -> np.ndarray:
  """Sensor-image pixels -> upright-image pixels (q clockwise quarter turns)."""
  p = np.asarray(pts, float).reshape(-1, 2)
  x, y = p[:, 0], p[:, 1]
  q %= 4
  if q == 1:
    x, y = Hs - 1 - y, x
  elif q == 2:
    x, y = Ws - 1 - x, Hs - 1 - y
  elif q == 3:
    x, y = y, Ws - 1 - x
  return np.stack([x, y], axis=1)


def _blend(img, polys, colour, alpha):
  if not polys:
    return
  over = img.copy()
  for pts in polys:
    cv2.fillConvexPoly(over, pts.astype(np.int32), colour, cv2.LINE_AA)
  cv2.addWeighted(over, alpha, img, 1 - alpha, 0, dst=img)


def _nice_step(span: float, choices=(90, 180, 360, 720, 1440, 2880)) -> float:
  for c in choices:
    if span / c <= 5:
      return c
  return choices[-1]


class Dashboard:
  def __init__(self, t0: float | None = None):
    self.reset(time.time() if t0 is None else t0)

  def reset(self, t0: float) -> None:
    self.t0 = t0
    self.T: list[float] = []
    self.Y: list[float] = []      # cumulative yaw, deg
    self.Rt: list[float] = []     # yaw rate, deg/s (nan when unknown)
    self.first_valid: float | None = None
    self.last_valid: float | None = None
    self.lost_at: float | None = None
    self.crop_c: np.ndarray | None = None

  def update(self, a: Analysis | None, now: float) -> None:
    if a is None:
      return
    self.T.append(now - self.t0)
    self.Y.append(math.degrees(a.yaw_rad))
    self.Rt.append(math.nan if a.rpm is None else a.rpm * 6.0)
    if a.obs.valid:
      if self.first_valid is None:
        self.first_valid = now
      self.last_valid = now
    if self.first_valid is not None and self.lost_at is None and now - self.last_valid > LOST_AFTER_S:
      self.lost_at = self.last_valid

  # ------------------------------------------------------------------------------------------------ render
  def render(self, last, a: Analysis | None, ctx: UIContext, now: float) -> np.ndarray:
    img = np.full((H, W, 3), BG, np.uint8)
    T = Texts()
    t = now - self.t0
    crop = self._left(img, T, last, a, ctx, t)
    self._panel(img, T, a, ctx, t, crop)
    return T.render(img)

  def _left(self, img, T, last, a, ctx, t):
    view = img[:, :LEFT]
    crop = None
    if last is None:
      T.add("Waiting for the phone ...", (LEFT // 2, H // 2), 22, LABEL, anchor="mm")
    else:
      rgb, q = last
      Hs, Ws = rgb.shape[:2]
      up = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
      if _ROT[q % 4] is not None:
        up = cv2.rotate(up, _ROT[q % 4])
      Hu, Wu = up.shape[:2]
      c = min(Hu, Wu)
      # crop centre follows the cube (smoothed)
      target = np.array([Wu / 2, Hu / 2])
      o = a.obs if a is not None else None
      if o is not None and o.R is not None:
        p, _ = cv2.projectPoints(np.zeros((1, 3)), rotvec(o.R), o.t, a.K, np.zeros(5))
        target = _to_upright(p.reshape(-1, 2), q, Ws, Hs)[0]
      self.crop_c = target if self.crop_c is None else 0.85 * self.crop_c + 0.15 * target
      cx = float(np.clip(self.crop_c[0], c / 2, Wu - c / 2))
      cy = float(np.clip(self.crop_c[1], c / 2, Hu - c / 2))
      x0, y0 = int(round(cx - c / 2)), int(round(cy - c / 2))
      crop = (x0, y0, c, up)
      k = LEFT / c
      view[:] = cv2.resize(up[y0:y0 + c, x0:x0 + c], (LEFT, LEFT), interpolation=cv2.INTER_LINEAR)

      def M(pts):
        return (_to_upright(pts, q, Ws, Hs) - np.array([x0, y0])) * k

      if o is not None:
        for d in o.dets:  # marker outlines + IDs
          pm = M(d.corners).astype(np.int32)
          cv2.polylines(view, [pm], True, (250, 250, 250) if d.id in o.used else (0, 160, 255), 2, cv2.LINE_AA)
          T.add(f"ID{d.id}", pm.min(axis=0) + (0, -16), 13, WHITE, True)
        if o.R is not None:
          rv = rotvec(o.R)
          pc, _ = cv2.projectPoints(_CORNERS, rv, o.t, a.K, np.zeros(5))
          pc = M(pc.reshape(-1, 2))
          faces = []
          for i, f in CUBE_FACES.items():
            if (o.R @ f.normal) @ -(o.R @ (CUBE_SIZE_M / 2 * f.normal) + o.t) > 0:  # facing the camera
              pq, _ = cv2.projectPoints(_FACE_QUADS[i], rv, o.t, a.K, np.zeros(5))
              faces.append(M(pq.reshape(-1, 2)))
          col = CYAN if o.valid else (150, 150, 150)
          _blend(view, faces, col, 0.30)
          for i, j in _EDGES:
            cv2.line(view, tuple(pc[i].astype(int)), tuple(pc[j].astype(int)), col, 2, cv2.LINE_AA)
          ax = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float) * 0.045
          pa, _ = cv2.projectPoints(ax, rv, o.t, a.K, np.zeros(5))
          pa = M(pa.reshape(-1, 2)).astype(int)
          for kk, colour in ((1, (40, 40, 230)), (2, (60, 200, 60)), (3, (230, 110, 30))):
            cv2.arrowedLine(view, tuple(pa[0]), tuple(pa[kk]), colour, 3, cv2.LINE_AA, tipLength=0.18)
          lo, hi = pc.min(axis=0).astype(int) - 6, pc.max(axis=0).astype(int) + 6
          cv2.rectangle(view, tuple(lo), tuple(hi), (215, 215, 215), 1, cv2.LINE_AA)
          T.add("cube", (lo[0], hi[1] + 3), 13, (215, 215, 215))
      if ctx.placement is not None:
        self._placement_overlay(view, T, ctx.placement, a, M)
      if self.lost_at is not None and ctx.placement is None:
        T.add("CUBE LOST", (LEFT // 2, H - 90), 30, RED_TXT, True, "mm")
    # top bar
    bar = view[:34].copy()
    view[:34] = cv2.addWeighted(bar, 0.35, np.zeros_like(bar), 0.65, 0)
    names = ctx.title if ctx.rec_name in ("", ctx.title) else f"{ctx.title}   {ctx.rec_name}"
    T.add(f"{names}   t = {max(t, 0):.2f} s   frame {ctx.frame}", (16, 8), 15, WHITE)
    T.add(ctx.status, (LEFT - 12, 8), 15, STATUS_TXT.get(ctx.status_kind, LABEL), True, "ra")
    # bottom: hud + keys
    y = H - 22 - 20 * len(ctx.hud)
    for line in ctx.hud:
      T.add(line, (14, y), 13, (225, 225, 225))
      y += 20
    T.add("SPACE record/stop   R reset   P placement check   Q quit", (14, H - 22), 12, LABEL)
    return crop

  def _placement_overlay(self, view, T, pm, a, M):
    st = pm.state
    status = st.get("status", "NO MARKER")
    K = pm.K if pm.K is not None else (a.K if a is not None else None)
    q = pm.marker_corners()
    if q is not None:
      cv2.polylines(view, [M(q).astype(np.int32)], True, PL_TAG, 2, cv2.LINE_AA)
      T.add(f"reference tag {pm.target.marker_id}", M(q).min(axis=0) + (0, -18), 12, PL_TAG, True)
    tc = pm.target_in_camera()
    if tc is not None and K is not None:
      R_ct, p_ct = tc
      pts = np.vstack([_CORNERS @ R_ct.T + p_ct, p_ct])
      if np.all(pts[:, 2] > 0.02):
        uv, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K, np.zeros(5))
        uv = M(uv.reshape(-1, 2))
        col = (80, 230, 80) if status == "GO" else (215, 215, 215)
        for i, j in _EDGES:  # dashed edges
          p0, p1 = uv[i], uv[j]
          for s_ in np.linspace(0, 1, 9)[:-1:2]:
            a0, a1 = p0 + (p1 - p0) * s_, p0 + (p1 - p0) * (s_ + 1 / 8)
            cv2.line(view, tuple(a0.astype(int)), tuple(a1.astype(int)), col, 2, cv2.LINE_AA)
        T.add("target", uv[8] + (10, -22), 13, col, True)
        crit = st.get("criteria") or {}
        if pm.cube_t is not None and crit and not crit.get("inplane", True):
          cu, _ = cv2.projectPoints(pm.cube_t.reshape(1, 3), np.zeros(3), np.zeros(3), K, np.zeros(5))
          a0, a1 = tuple(M(cu.reshape(-1, 2))[0].astype(int)), tuple(uv[8].astype(int))
          cv2.arrowedLine(view, a0, a1, (0, 0, 0), 7, cv2.LINE_AA, tipLength=0.3)
          cv2.arrowedLine(view, a0, a1, (60, 60, 255), 4, cv2.LINE_AA, tipLength=0.3)
    # banner
    col = PL_COL.get(status, (95, 95, 95))
    w_ = 300 if status == "GO" else 360
    x0, y0 = (LEFT - w_) // 2, H - 150
    over = view[y0:y0 + 58, x0:x0 + w_].copy()
    cv2.rectangle(over, (0, 0), (w_ - 1, 57), col, -1)
    view[y0:y0 + 58, x0:x0 + w_] = cv2.addWeighted(over, 0.85, view[y0:y0 + 58, x0:x0 + w_], 0.15, 0)
    T.add(status, (LEFT // 2, y0 + 29), 34, WHITE, True, "mm")

  def _panel(self, img, T, a, ctx, t, crop):
    x, xr, x2 = LEFT + 18, W - 18, LEFT + 288
    T.add("POLICY", (x, 10), 13, LABEL)
    size = 34  # shrink a long title (e.g. a recording name) so it does not run into the top-right block
    f = _font(size, True)
    while f is not None and size > 16 and f.getlength(ctx.title) > 300:
      size -= 2
      f = _font(size, True)
    T.add(ctx.title, (x - 2, 28 + (34 - size) // 2), size, WHITE, True)
    T.add(ctx.subtitle, (x, 68), 13, ORANGE)
    T.add(ctx.session, (xr, 12), 13, LABEL, anchor="ra")
    T.add(ctx.rec_name, (xr, 31), 13, WHITE, True, "ra")
    T.add(ctx.started, (xr, 51), 12, LABEL, anchor="ra")
    T.add(ctx.source, (xr, 68), 12, LABEL, anchor="ra")
    T.add(f"t =  {max(t, 0):9.2f} s", (x, 97), 15, WHITE)
    T.add(f"frame {ctx.frame}", (x + 160, 98), 14, LABEL)
    cv2.rectangle(img, (W - 240, 94), (xr, 116), PILL.get(ctx.status_kind, PILL["idle"]), -1)
    T.add(ctx.status, ((W - 240 + xr) // 2, 105), 12, WHITE, True, "mm")

    yaw = math.degrees(a.yaw_rad) if a is not None else 0.0
    dps = (a.rpm * 6.0) if (a is not None and a.rpm is not None) else None
    mean_rpm = (yaw / 360.0) / (t / 60.0) if t > 2 else None
    o = a.obs if a is not None else None

    def metric(lx, ly, label, value, colour=WHITE):
      T.add(label, (lx, ly), 13, LABEL)
      T.add(value, (lx + 12, ly + 16), 17, colour, True)

    since = "run start" if ctx.run_start is not None else "start"
    metric(x, 126, f"yaw since {since}", f"{yaw:+.1f}°")
    metric(x2, 126, "quarter turns | full turns", f"{yaw / 90:+.2f}  |  {yaw / 360:+.2f}")
    metric(x, 167, "yaw rate (0.5 s avg)", "—" if dps is None else f"{dps:+.1f} °/s  =  {dps / 6:+.2f} RPM")
    metric(x2, 167, "mean RPM (so far)", "—" if mean_rpm is None else f"{mean_rpm:+.2f}")
    if a is not None and a.top_face is not None:
      f = CUBE_FACES[a.top_face]
      tf = (f"{a.tilt_deg:.1f}°  |  {f.colour} '{f.letter}' (ID{f.id})" if a.tilt_deg is not None
            else f"{f.colour} '{f.letter}' (ID{f.id})")
    else:
      tf = "—"
    metric(x, 208, "tilt | top face", tf)
    if o is None or not o.dets:
      pose = "—  |  no marker"
    else:
      ids = " ".join(str(d.id) for d in o.dets)
      how = ("PnP, ≥2 markers" if len(o.used) >= 2 else "PnP, 1 marker") if o.valid else "1 marker, ambiguous"
      pose = f"{ids}  |  {how}"
    metric(x2, 208, "markers on cube | pose", pose)
    if self.first_valid is None:
      ret, rc = "waiting for the cube", LABEL
    elif self.lost_at is not None:
      ret, rc = f"CUBE LOST at {self.lost_at - self.t0:.1f} s", RED_TXT
    else:
      ret, rc = f"{self.last_valid - self.t0:.1f} s  in hand", GREEN_TXT
    metric(x, 249, f"retention (from {since})", ret, rc)

    if ctx.placement is not None:
      self._placement_panel(img, T, ctx.placement)
    else:
      self._charts(img, T, ctx, t)
    if ctx.placement_note:
      T.add(ctx.placement_note, (x, 284), 12, (120, 220, 120) if " GO" in ctx.placement_note else ORANGE)
    self._bottom(img, T, ctx, crop, yaw, x)

  def _placement_panel(self, img, T, pm):
    st, tg = pm.state, pm.target
    r = tg.rule
    x0, x1, y0 = LEFT + 18, W - 18, 300
    status = st.get("status", "NO MARKER")
    cv2.rectangle(img, (x0, y0), (x1, y0 + 54), PL_COL.get(status, (95, 95, 95)), -1)
    T.add(status, ((x0 + x1) // 2, y0 + 27), 32, WHITE, True, "mm")
    held = st.get("held_s", 0.0) or 0.0
    rng = "depth fused" if st.get("depth") else "PnP only (no depth)"
    T.add(f"placement check (advisory)   hold {min(held, r.hold_s):.1f} / {r.hold_s:.1f} s   cube range: {rng}",
          (x0, y0 + 62), 11, LABEL)
    T.add(f"target: {Path(tg.path).name}  (taught {tg.taught_at[:16].replace('T', ' ')})", (x0, y0 + 78), 11, LABEL)
    c = st.get("criteria")
    y = y0 + 100
    if c:
      turn = f"   turn {st['turn']}" if st.get("turn") else ""
      rows = [("face up", f"{st['face_up_now']}   (need {tg.face_up})", c["face"]),
              ("in plane", f"{st['inplane_mm']:.1f} mm   dx {st['dx_mm']:+.1f}  dy {st['dy_mm']:+.1f}   (≤ {r.pos_mm:g})",
               c["inplane"]),
              ("height dz", f"{st['dz_mm']:+.1f} mm   (|dz| ≤ {r.dz_mm:g})", c["dz"]),
              ("yaw", f"{st['yaw_deg']:+.1f}°   (≤ {r.yaw_deg:g}){turn}", c["yaw"]),
              ("tilt", f"{st['tilt_deg']:.1f}°   (≤ {r.tilt_deg:g})", c["tilt"])]
      for label, val, ok in rows:
        T.add(label, (x0, y), 13, LABEL)
        T.add(("✓  " if ok else "✗  ") + val, (x0 + 110, y - 1), 15, GREEN_TXT if ok else RED_TXT, True)
        y += 23
      T.add("dashed box = target, red arrow: move the cube along it", (x0, y), 11, LABEL)
    else:
      msg = {"NO MARKER": f"reference tag (AprilTag 36h11 id {tg.marker_id}) not seen",
             "NO CUBE": st.get("why") or "cube pose not measured"}.get(status, st.get("why", ""))
      T.add(msg, (x0, y), 14, (225, 225, 225))

  def _charts(self, img, T, ctx, t):
    xmax = max(60.0, math.ceil((t + 5) / 10) * 10)
    run = None
    if ctx.run_start is not None:
      run = (ctx.run_start - self.t0, (ctx.run_end if ctx.run_end is not None else self.t0 + t) - self.t0)
    T.add("cumulative yaw about the vertical (deg, + = counter-clockwise from above)", (LEFT + 64, 300), 10, LABEL)
    self._chart(img, T, (LEFT + 64, 314, 450, 76), np.asarray(self.T), np.asarray(self.Y), xmax, t, run,
                YAW_LINE, kind="yaw")
    T.add("yaw rate (deg/s, 0.5 s average; right axis RPM)", (LEFT + 64, 408), 10, LABEL)
    self._chart(img, T, (LEFT + 64, 422, 450, 76), np.asarray(self.T), np.asarray(self.Rt), xmax, t, run,
                RATE_LINE, kind="rate", xlabels=True)

  def _bottom(self, img, T, ctx, crop, yaw, x):
    # full frame with the crop outlined
    T.add("full camera frame (crop outlined)", (x, 538), 12, LABEL)
    if crop is not None:
      x0, y0, c, up = crop
      bw, bh = 286, 160
      s = min(bw / up.shape[1], bh / up.shape[0])
      th = cv2.resize(up, (int(up.shape[1] * s), int(up.shape[0] * s)), interpolation=cv2.INTER_AREA)
      ty, tx = 554, x
      img[ty:ty + th.shape[0], tx:tx + th.shape[1]] = th
      cv2.rectangle(img, (tx + int(x0 * s), ty + int(y0 * s)), (tx + int((x0 + c) * s) - 1, ty + int((y0 + c) * s) - 1),
                    CYAN, 2, cv2.LINE_AA)
    # yaw dial: needle at the current angle, + = counter-clockwise
    cx, cy, r = 1176, 626, 66
    T.add("yaw dial", (cx, 538), 12, LABEL, anchor="ma")
    cv2.circle(img, (cx, cy), r, (70, 70, 70), 2, cv2.LINE_AA)
    for kk in range(12):
      a_ = math.radians(kk * 30)
      p1 = (int(cx + (r - 2) * math.sin(a_)), int(cy - (r - 2) * math.cos(a_)))
      p2 = (int(cx + (r - 9) * math.sin(a_)), int(cy - (r - 9) * math.cos(a_)))
      cv2.line(img, p1, p2, (120, 120, 120), 2, cv2.LINE_AA)
    a_ = math.radians(yaw)
    tip = (int(cx - 0.82 * r * math.sin(a_)), int(cy - 0.82 * r * math.cos(a_)))
    cv2.line(img, (cx, cy), tip, (70, 70, 240), 4, cv2.LINE_AA)
    cv2.circle(img, tip, 5, (70, 70, 240), -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 5, (230, 230, 230), -1, cv2.LINE_AA)
    T.add(f"{yaw / 90:+.1f} quarter turns", (cx, 702), 14, WHITE, anchor="mm")

  def _chart(self, img, T, box, tt, yy, xmax, t, run, colour, kind, xlabels=False):
    x0, y0, w, h = box
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), CHART_BG, -1)

    def X(v):
      return x0 + np.clip(np.asarray(v, float) / xmax, 0, 1) * w

    if run is not None:  # pre-run / run / post-run bands
      rs, re_ = run
      if rs > 0:
        cv2.rectangle(img, (x0, y0), (int(X(rs)), y0 + h), SHADE_PRE, -1)
      cv2.rectangle(img, (int(X(max(rs, 0))), y0), (int(X(re_)), y0 + h), SHADE_RUN, -1)
      if re_ < t:
        cv2.rectangle(img, (int(X(re_)), y0), (int(X(t)), y0 + h), SHADE_POST, -1)
    vals = yy[np.isfinite(yy)] if len(yy) else yy
    if kind == "yaw":
      lo = min(0.0, float(vals.min()) if len(vals) else 0.0)
      hi = max(360.0, float(vals.max()) if len(vals) else 0.0)
      if lo < 0 and hi == 360.0 and (not len(vals) or vals.max() <= 0):
        hi = 0.0
        lo = min(lo, -360.0)
      step = _nice_step(hi - lo)
      lo, hi = math.floor(lo / step) * step, math.ceil(hi / step) * step
      ticks = np.arange(lo, hi + step / 2, step)
    else:
      m = max(30.0, float(np.abs(vals).max()) * 1.15 if len(vals) else 0.0)
      m = math.ceil(m / 50) * 50
      lo, hi = -m, m
      ticks = np.array([-m, -m / 2, 0, m / 2, m])

    def Y(v):
      return y0 + h - (np.asarray(v, float) - lo) / (hi - lo) * h

    for tv in ticks:
      yy_ = int(Y(tv))
      cv2.line(img, (x0, yy_), (x0 + w, yy_), (95, 95, 95) if tv == 0 else (60, 60, 60), 1)
      T.add(f"{tv:.0f}", (x0 - 5, yy_), 9, LABEL, anchor="rm")
      if kind == "rate":
        T.add(f"{tv / 6:.0f}", (x0 + w + 5, yy_), 9, LABEL, anchor="lm")
    for xv in range(0, int(xmax) + 1, 10):
      xx = int(X(xv))
      cv2.line(img, (xx, y0 + h), (xx, y0 + h + 3), (120, 120, 120), 1)
      if xlabels:
        T.add(f"{xv}", (xx, y0 + h + 5), 9, LABEL, anchor="ma")
    if xlabels:
      T.add("time since start (s)", (x0 + w // 2, y0 + h + 18), 9, LABEL, anchor="ma")
    if len(tt) > 1:  # polyline, broken where the value is unknown
      good = np.isfinite(yy)
      pts = np.stack([X(tt), Y(np.where(good, yy, 0.0))], axis=1).astype(np.int32)
      start = None
      for k_ in range(len(tt) + 1):
        if k_ < len(tt) and good[k_]:
          start = k_ if start is None else start
        elif start is not None:
          if k_ - start > 1:
            cv2.polylines(img, [pts[start:k_]], False, colour, 2, cv2.LINE_AA)
          start = None
    xc = int(X(t))
    cv2.line(img, (xc, y0), (xc, y0 + h), (235, 235, 235), 1)
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (70, 70, 70), 1)
