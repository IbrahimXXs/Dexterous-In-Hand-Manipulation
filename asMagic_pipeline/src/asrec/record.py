"""Receive the iPhone camera stream from asMagic (Stream mode) and save it as a video.

Each recording goes to ``data/rec_<YYYYmmdd_HHMMSS>[_label]/``:

  video_ui.mp4 the same frames as shown in the window: overlay (markers, cube, UP arrow) + analysis panel
  video.mp4    H.264, turned upright (by gravity from the ARKit pose, or as the app says), every received
               frame once with its real timestamp
               (variable frame rate, so playback speed matches reality)
  frames.csv   one row per video frame: host_time_s (this PC's clock at receive),
               sender_time_s (iPhone clock), source_time_s (camera clock), frame_id
  cube.csv     (with cube analysis) per frame: tracking state, visible faces, cumulative spin angle,
               speed (RPM), quarter turns, top face
  meta.json    connection, video size, transmission statistics, cube spin summary

Transmission statistics (printed at the end and stored in meta.json):
  fps, frame interval median/max, stalls (> 3x the median interval), longest stall,
  packets lost in transit (gaps in the phone's frame_id), frames that could not be decoded.
"""

from __future__ import annotations

import csv
import datetime as dt
from fractions import Fraction
import json
import platform
from pathlib import Path
import queue
import signal
import threading
import time

import numpy as np


class VideoWriter:
  """H.264 mp4 with per-frame timestamps; encodes on a background thread."""

  def __init__(self, path: Path, crf: int = 20, preset: str = "veryfast", max_backlog: int = 120):
    self.path = Path(path)
    self.crf, self.preset = crf, preset
    self._q: queue.Queue = queue.Queue(maxsize=max_backlog)
    self._container = None
    self._stream = None
    self._last_pts = -1
    self.frames = 0
    self.size: tuple[int, int] | None = None
    self.max_backlog_seen = 0
    self.error: str | None = None
    self._t = threading.Thread(target=self._run, name="asrec-video", daemon=True)
    self._t.start()

  def write(self, rgb: np.ndarray, t_rel_s: float) -> None:
    self._q.put((rgb, t_rel_s))  # blocks (never drops) if encoding falls far behind
    self.max_backlog_seen = max(self.max_backlog_seen, self._q.qsize())

  def _open(self, w: int, h: int) -> None:
    import av
    self._container = av.open(str(self.path), "w")
    s = self._container.add_stream("libx264", rate=30)
    s.width, s.height = w, h
    s.pix_fmt = "yuv420p"
    s.time_base = Fraction(1, 1000)
    s.codec_context.time_base = Fraction(1, 1000)
    s.options = {"crf": str(self.crf), "preset": self.preset}
    self._stream = s
    self.size = (w, h)

  def _run(self) -> None:
    import av
    try:
      while True:
        item = self._q.get()
        if item is None:
          break
        rgb, t = item
        h, w = rgb.shape[:2]
        if w % 2 or h % 2:  # yuv420p needs even sizes
          rgb = rgb[: h - h % 2, : w - w % 2]
          h, w = rgb.shape[:2]
        if self._container is None:
          self._open(w, h)
        if (w, h) != self.size:  # resolution changed mid-recording: skip (counted as not written)
          continue
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
        pts = max(int(round(t * 1000)), self._last_pts + 1)
        frame.pts, frame.time_base = pts, Fraction(1, 1000)
        self._last_pts = pts
        for packet in self._stream.encode(frame):
          self._container.mux(packet)
        self.frames += 1
    except Exception as e:
      self.error = f"{type(e).__name__}: {e}"
      while self._q.get() is not None:  # keep draining so write() never blocks forever
        pass

  def close(self) -> None:
    self._q.put(None)
    self._t.join()
    if self._container is not None:
      try:
        for packet in self._stream.encode(None):
          self._container.mux(packet)
      finally:
        self._container.close()


class StreamStats:
  """Is the stream stable?  Frame intervals on the phone's camera clock, stalls, lost packets."""

  def __init__(self):
    self.host: list[float] = []
    self.src: list[float] = []
    self.fid: list[int] = []
    self.undecodable = 0

  def add(self, f, host_t: float, decoded: bool) -> None:
    self.host.append(host_t)
    self.src.append(f.source_timestamp)
    self.fid.append(f.frame_id)
    if not decoded:
      self.undecodable += 1

  def summary(self) -> dict:
    n = len(self.host)
    out: dict = {"frames_received": n, "frames_not_decodable": self.undecodable}
    if n < 3:
      return out
    t = np.asarray(self.src) if self.src[0] > 0 else np.asarray(self.host)
    d = np.diff(t)
    med = float(np.median(d))
    out["fps"] = round((n - 1) / (t[-1] - t[0]), 2) if t[-1] > t[0] else None
    out["interval_ms"] = {"median": round(med * 1e3, 1), "p99": round(float(np.percentile(d, 99)) * 1e3, 1),
                          "max": round(float(d.max()) * 1e3, 1)}
    out["stalls_over_3x_median"] = int((d > 3 * med).sum()) if med > 0 else None
    out["longest_receive_gap_s"] = round(float(np.diff(np.asarray(self.host)).max()), 3)
    fid = np.asarray(self.fid, dtype=np.int64)
    ok = fid > 0
    if ok.sum() > 1:
      out["packets_lost"] = int(np.clip(np.diff(fid[ok]) - 1, 0, None).sum())
    return out


def verdict(s: dict) -> str:
  if s.get("frames_received", 0) < 3:
    return "✗ no usable stream"
  lost, stalls, gap = s.get("packets_lost", 0), s.get("stalls_over_3x_median", 0), s.get("longest_receive_gap_s", 0)
  ok = lost == 0 and stalls == 0 and gap < 0.5
  return ("✓ stable" if ok else "⚠ unstable") + (f": {s.get('fps')} fps, lost {lost}, stalls {stalls}, "
                                                 f"longest gap {gap:.2f} s, undecodable {s['frames_not_decodable']}")


class Recording:
  def __init__(self, out_dir: Path, info: dict, rotate_q: int = 0, crf: int = 20, orient: str = "gravity",
               ui_video: bool = True):
    self.dir = Path(out_dir)
    self.dir.mkdir(parents=True, exist_ok=False)
    self.info = info
    self.rotate_q = rotate_q % 4  # fixed for the whole recording (the video size cannot change)
    self.orient = orient
    self.started = time.time()
    self.video = VideoWriter(self.dir / "video.mp4", crf=crf)
    self.ui_video = VideoWriter(self.dir / "video_ui.mp4", crf=crf + 3) if ui_video else None
    self._csv_f = open(self.dir / "frames.csv", "w", newline="")
    self._csv = csv.writer(self._csv_f)
    self._csv.writerow(["video_frame", "host_time_s", "sender_time_s", "source_time_s", "frame_id"])
    self.stats = StreamStats()
    self.n_video = 0
    self.rotation = 0
    self._cube_f = None
    self._cube = None
    self._pl_f = None
    self._pl = None

  def add_cube(self, video_frame: int | None, host_t: float, a) -> None:
    import math
    from .cube import CUBE_FACES
    if self._cube is None:
      self._cube_f = open(self.dir / "cube.csv", "w", newline="")
      self._cube = csv.writer(self._cube_f)
      self._cube.writerow(["video_frame", "host_time_s", "state", "pose_valid", "faces", "spin_deg", "rpm",
                           "quarter_turns", "direction", "top_face", "axis_frame"])
    o = a.obs
    self._cube.writerow(["" if video_frame is None else video_frame, f"{host_t:.6f}", o.state, int(o.valid),
                         "".join(CUBE_FACES[d.id].letter for d in o.dets), f"{math.degrees(a.yaw_rad):.2f}",
                         "" if a.rpm is None else f"{a.rpm:.2f}", f"{a.quarter_turns:.3f}", a.direction,
                         "" if a.top_face is None else CUBE_FACES[a.top_face].letter, a.frame])

  def add(self, f, rgb: np.ndarray | None, host_t: float) -> int | None:
    """Returns the video frame index written (None if the frame had no decodable image)."""
    self.stats.add(f, host_t, rgb is not None)
    if rgb is None:
      return None
    self.rotation = f.image_rotation_quarter_turns_clockwise % 4
    img = np.rot90(rgb, -self.rotate_q) if self.rotate_q else rgb
    self.video.write(img, host_t - self.started)
    self._csv.writerow([self.n_video, f"{host_t:.6f}", f"{f.timestamp:.6f}", f"{f.source_timestamp:.6f}", f.frame_id])
    self.n_video += 1
    return self.n_video - 1

  def add_placement(self, video_frame: int | None, host_t: float, st: dict) -> None:
    """One row per frame of the placement check (only when it runs during the recording)."""
    if self._pl is None:
      self._pl_f = open(self.dir / "placement.csv", "w", newline="")
      self._pl = csv.writer(self._pl_f)
      self._pl.writerow(["video_frame", "host_time_s", "status", "held_s", "face_up_now", "inplane_mm", "dx_mm",
                         "dy_mm", "dz_mm", "yaw_deg", "tilt_deg", "cube_faces", "tag_range", "why"])
    g = lambda k: "" if st.get(k) is None else (f"{st[k]:.2f}" if isinstance(st[k], float) else st[k])
    self._pl.writerow(["" if video_frame is None else video_frame, f"{host_t:.6f}", st.get("status"), g("held_s"),
                       g("face_up_now"), g("inplane_mm"), g("dx_mm"), g("dy_mm"), g("dz_mm"), g("yaw_deg"),
                       g("tilt_deg"), "".join(str(i) for i in st.get("cube_faces") or []), g("tag_range"), g("why")])

  def add_ui(self, bgr: np.ndarray, host_t: float) -> None:
    """One composed window image (BGR) for video_ui.mp4, on the same clock as video.mp4."""
    if self.ui_video is not None:
      self.ui_video.write(np.ascontiguousarray(bgr[..., ::-1]), host_t - self.started)

  def close(self, extra: dict | None = None) -> dict:
    ended = time.time()
    self.video.close()
    if self.ui_video is not None:
      self.ui_video.close()
    self._csv_f.close()
    if self._cube_f is not None:
      self._cube_f.close()
    if self._pl_f is not None:
      self._pl_f.close()
    meta = {
      "format": "asrec_video/v1",
      **self.info,
      "started": dt.datetime.fromtimestamp(self.started).astimezone().isoformat(timespec="seconds"),
      "start_host_time_s": self.started,
      "duration_s": round(ended - self.started, 2),
      "video": {"file": "video.mp4", "frames": self.video.frames, "size_wh": self.video.size,
                "orientation": self.orient, "rotation_applied_quarter_turns_cw": self.rotate_q,
                "app_rotation_quarter_turns_cw": self.rotation,
                "encoder_backlog_max": self.video.max_backlog_seen, "error": self.video.error},
      "ui_video": None if self.ui_video is None else {
        "file": "video_ui.mp4", "frames": self.ui_video.frames, "size_wh": self.ui_video.size,
        "encoder_backlog_max": self.ui_video.max_backlog_seen, "error": self.ui_video.error},
      "transmission": self.stats.summary(),
      **(extra or {}),
      "host": platform.node(),
    }
    (self.dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta


class Orienter:
  """Which way to turn the sensor image: by gravity (default), as the app says, or not at all.

  Gravity mode follows how the phone is held (portrait / landscape), switching only after the new
  orientation has held for hold_s; when the camera looks straight down it keeps the last choice.
  """

  def __init__(self, mode: str = "gravity", up: str = "y", hold_s: float = 1.0):
    self.mode, self.up, self.hold_s = mode, up, hold_s
    self.q: int | None = None
    self._cand: int | None = None
    self._since = 0.0

  def update(self, f, now: float) -> int:
    app_q = f.image_rotation_quarter_turns_clockwise % 4
    if self.mode == "none":
      return 0
    if self.mode == "app":
      return app_q
    from .cube import gravity_quarter_turns
    g = gravity_quarter_turns(f.local_pose, self.up)
    if g is None:
      return self.q if self.q is not None else app_q
    if self.q is None:
      self.q = g
    elif g != self.q:
      if self._cand != g:
        self._cand, self._since = g, now
      elif now - self._since >= self.hold_s:
        self.q, self._cand = g, None
    else:
      self._cand = None
    return self.q


class Meter:
  def __init__(self, window_s: float = 2.0):
    self.w = window_s
    self.t: list[float] = []

  def tick(self, t: float) -> None:
    self.t.append(t)
    while self.t and self.t[0] < t - self.w:
      self.t.pop(0)

  def rate(self, now: float) -> float:
    ts = [x for x in self.t if x >= now - self.w]
    return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else 0.0


def run(ip: str, port: int = 8000, out_root: Path = Path("data"), label: str = "", save: bool = True,
        seconds: float | None = None, gui: bool = True, start_now: bool = False, display_hz: float = 15.0,
        orient: str = "gravity", crf: int = 20, max_run_s: float | None = None, name: str | None = None,
        connect_timeout_s: float | None = None, analyze: bool = False, up: str = "y",
        watcher=None, post_roll_s: float = 2.0, ui_video: bool = True, placement: bool = False,
        placement_target: Path | None = None, placement_always: bool = False) -> dict | None:
  """Live loop.  GUI keys: SPACE start/stop saving, q/ESC quit.  Without GUI saving starts at once.

  name: exact folder name under out_root (default rec_<time>[_label]); refused if it already exists.
  connect_timeout_s: give up (return None) if no video arrives within this time.
  SIGINT (Ctrl+C) and SIGTERM (kill) both stop cleanly: the video and meta.json are finalised.
  analyze: live cube spin analysis (direction / speed / turns) in the window and in cube.csv;
  up: which ARKit world axis is vertical ("y" = asMagic default, "z" = the app's Z-up basis).
  Extra GUI key with analysis: r = reset the spin counter.
  watcher: a watch.KitWatcher -> follow mode: record automatically while a LEAP kit run is active
  (folder = <run log time>_<policy>), keep recording post_roll_s after it ends.
  ui_video: also save video_ui.mp4 = the window as shown (overlay + analysis panel), frame by frame.
  placement: show the placement check (cube at its start position? -> GO) while not recording; the
  status just before each recording starts goes into meta.json ("placement_at_start").  GUI key p
  toggles it.  placement_target: target file (default: placement.default_target_path()).
  placement_always: keep the check running and shown while recording too (testing it): it is then in
  video_ui.mp4 and every frame's result goes to placement.csv.
  """
  import asmagic
  from asmagic import ARDataSubscriber

  out_root = Path(out_root)
  if save and name and (out_root / name).exists():
    print(f"[asrec] ✗ {out_root / name} already exists; choose another --name")
    return None

  print(f"[asrec] asmagic SDK {asmagic.__version__}; connecting to {ip}:{port}")
  sub = ARDataSubscriber(ip, port=port, hwm=64, conflate=False)
  info = {"ip": ip, "port": port, "label": label, "sdk_version": asmagic.__version__}
  analyzer = None
  if analyze:
    from .cube import CubeAnalyzer
    analyzer = CubeAnalyzer(up)
  if gui:
    import cv2
    from .ui import WINDOW
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
  from .ui import Dashboard, UIContext
  dash = Dashboard()
  pm = None          # placement monitor (needs the cube analysis)
  pl_on = False
  pl_start: dict | None = None   # placement at the start of the current recording
  pl_last = None
  if analyzer is not None:
    from . import placement as plc
    try:
      tp = Path(placement_target) if placement_target else plc.default_target_path()
      pm = plc.PlacementMonitor(plc.PlacementTarget.load(tp))
      pl_on = placement
      if placement:
        print(f"[asrec] placement check on: target {tp} (face {pm.target.face_up} up, tag "
              f"{pm.target.marker_dictionary} id {pm.target.marker_id})")
    except Exception as e:
      if placement:
        print(f"[asrec] ✗ placement check off: {type(e).__name__}: {e}")
  elif placement:
    print("[asrec] ✗ placement check needs the cube analysis (drop --no-cube)")
  run_started_at: float | None = None
  last_size = ""
  meter = Meter()
  last_ui = None  # (time, image, rotation) of the last composed recording frame, reused for the window
  session = StreamStats()  # whole run, also when not saving (used by `check`)
  rec: Recording | None = None
  meta: dict | None = None
  last_rgb = None
  orienter = Orienter(orient, up)
  cur_q = 0
  last_rx = None
  t0 = time.time()
  last_draw = last_print = 0.0
  connected = False
  want_start = save and watcher is None and (start_now or not gui)
  segments = 0
  # follow mode state
  pending_run = rec_run = None
  stop_at: float | None = None
  done_pids: set[int] = set()
  last_poll = 0.0
  auto_status = "AUTO: waiting for a kit run (deploy_direct.py)" if watcher is not None else None
  if watcher is not None:
    print(f"[asrec] follow mode: recording starts/stops with the LEAP kit's runs ({', '.join(sorted(watcher.kinds))})")

  def start(folder: str | None = None, extra: dict | None = None) -> Recording:
    nonlocal segments, pl_start
    segments += 1
    pl_start = None
    if pm is not None and pl_on:
      pl_start = pm.start_record(time.time())
      extra = {**(extra or {}), "placement_at_start": pl_start}
      print(f"[asrec] {plc.describe(pl_start)}", flush=True)
    if folder is None and name:  # later segments of the same GUI session get _2, _3, ...
      folder = name if segments == 1 else f"{name}_{segments}"
    elif folder is None:
      folder = f"rec_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}" + (f"_{_safe(label)}" if label else "")
    base, k = folder, 1
    while (out_root / folder).exists():
      k += 1
      folder = f"{base}_{k}"
    r = Recording(out_root / folder, {**info, **(extra or {})}, cur_q, crf, orient, ui_video)
    if analyzer is not None:
      analyzer.reset()  # each recording counts its own turns from 0
    dash.reset(time.time())
    print(f"[asrec] ● recording -> {r.dir}", flush=True)
    return r

  def stop(r: Recording) -> dict:
    m = r.close({"cube": analyzer.summary()} if analyzer is not None else None)
    print(f"[asrec] ■ saved {r.dir / 'video.mp4'}: {m['video']['frames']} frames, {m['duration_s']} s, "
          f"{m['video']['size_wh']}")
    print(f"[asrec]   transmission {verdict(m['transmission'])}")
    if m["video"]["error"]:
      print(f"[asrec]   video encoder error: {m['video']['error']}")
    if "cube" in m:
      c = m["cube"]
      print(f"[asrec]   cube: {c.get('total_deg', 0):+.0f} deg = {c.get('quarter_turns', 0)} quarter turns, "
            f"net {c.get('net_direction')}, tracked {100 * c.get('tracked_fraction', 0):.0f}% of frames")
    return m

  def make_ctx(now: float) -> UIContext:
    hud = [auto_status] if auto_status else []
    if last_rx is not None and now - last_rx > 1.0:
      hud.append(f"NO DATA for {now - last_rx:.1f} s")
    elif last_rx is None:
      hud.append("waiting for data ...")
    run = rec_run or pending_run
    if rec_run is not None and stop_at is None:
      status, kind = "POLICY RUNNING", "run"
    elif rec_run is not None:
      status, kind = "RUN ENDED", "ended"
    elif rec is not None:
      status, kind = "● RECORDING", "rec"
    elif watcher is not None and save:
      status, kind = "WAITING FOR RUN", "wait"
    else:
      status, kind = "PREVIEW", "idle"
    if run is not None:
      title = run.policy
      subtitle = f"label: from the LEAP kit run ({run.kind})"
    else:
      title = name or label or "asMagic live"
      subtitle = "label: follow mode, no run yet" if watcher is not None else "label: manual recording"
    started = rec.started if rec is not None else now
    return UIContext(
      title=title, subtitle=subtitle, status=status, status_kind=kind,
      session=f"asMagic {ip}", rec_name=rec.dir.name if rec is not None else "not recording",
      started=dt.datetime.fromtimestamp(started).strftime("%Y-%m-%d %H:%M:%S"),
      source=f"{last_size} @ {meter.rate(now):.1f} fps" if last_size else "",
      frame=rec.n_video if rec is not None else len(session.host), hud=hud,
      run_start=run_started_at if rec_run is not None else None,
      run_end=(stop_at - post_roll_s) if (rec_run is not None and stop_at is not None) else None,
      placement=pm if (pm is not None and pl_on and (rec is None or placement_always)) else None,
      placement_note=plc.describe(pl_start) if (rec is not None and pl_start) else "")

  stopping = []

  def _on_term(signum, frame):
    if stopping:  # a second Ctrl+C / kill while the files are being finalised: ignore, keep the recording
      return
    stopping.append(signum)
    raise KeyboardInterrupt
  prev_term = prev_int = None
  if threading.current_thread() is threading.main_thread():
    prev_term = signal.signal(signal.SIGTERM, _on_term)
    prev_int = signal.signal(signal.SIGINT, _on_term)

  try:
    while True:
      try:
        f = sub.receive(timeout=100)
      except StopIteration:
        print("[asrec] stream closed")
        break
      except Exception as e:
        print(f"[asrec] receive error: {type(e).__name__}: {e}")
        f = None
      now = time.time()
      if f is not None:
        try:
          rgb = f.color_array if f.has_color_image else None
        except Exception:
          rgb = None
        meter.tick(now)
        session.add(f, now, rgb is not None)
        last_rx = now
        cur_q = orienter.update(f, now)
        if rgb is not None:
          last_rgb = (rgb, cur_q)
        if not connected:
          connected = True
          print(f"[asrec] ✓ receiving video: {f.rgb_codec_name} {f.rgb_width}x{f.rgb_height}")
          from .cube import up_angle_on_screen
          ang = up_angle_on_screen(f.local_pose, cur_q, up)
          if ang is not None:
            print(f"[asrec]   picture turned {cur_q} quarter turn(s) clockwise ({orient}); "
                  f"remaining tilt vs. gravity {ang:+.0f} deg")
          elif analyze:
            print("[asrec]   no usable ARKit pose: spin axis will be estimated from the motion")
        if want_start and rec is None:
          rec = start()
          want_start = False
        last_size = f"{f.rgb_width}x{f.rgb_height}"
        a = None
        if analyzer is not None and rgb is not None:
          try:
            a = analyzer.update(rgb, f.camera_intrinsics_matrix, f.local_pose, now)
          except Exception as e:  # analysis must never stop the recording
            print(f"[asrec] cube analysis error: {type(e).__name__}: {e}")
        dash.update(a, now)
        pl_st = None
        if pm is not None and pl_on and (rec is None or placement_always) and a is not None:
          try:
            from .placement import Depth
            dep = Depth.from_frame(f, (rgb.shape[1], rgb.shape[0]))
            pl_st = pm.update(analyzer.gray, a.K, a.obs, analyzer.tracker, now, dep)
            ps = pl_st["status"]
            if (ps == "GO") != (pl_last == "GO"):
              print(f"[asrec] placement: {ps}" + ("  -> ready, start the run" if ps == "GO" else ""), flush=True)
            pl_last = ps
          except Exception as e:  # the check must never stop the recording
            print(f"[asrec] placement check error: {type(e).__name__}: {e}")
        if rec is not None:
          vf = rec.add(f, rgb, now)
          if a is not None:
            rec.add_cube(vf, now, a)
          if pl_st is not None:
            rec.add_placement(vf, now, pl_st)
          if rec.ui_video is not None and rgb is not None:
            ui_img = dash.render((rgb, rec.rotate_q), analyzer.last if analyzer is not None else None,
                                 make_ctx(now), now)
            rec.add_ui(ui_img, now)
            last_ui = (now, ui_img, rec.rotate_q)
      elif not connected and now - last_print > 5 and now - t0 > 3:
        last_print = now
        err = getattr(sub, "last_error", None)
        print("[asrec] no data yet: phone and PC on the same Wi-Fi, IP from asMagic Stream > Send settings, "
              "'Camera + AR' selected, app in the foreground" + (f"\n[asrec]   SDK says: {err}" if err else ""))

      if watcher is not None and save:
        if now - last_poll >= 0.5:
          last_poll = now
          runs = {r.pid: r for r in watcher.runs()}
          if rec_run is not None:
            if rec_run.pid in runs:
              stop_at = None
            elif stop_at is None:
              stop_at = now + post_roll_s
              print(f"[asrec] kit run {rec_run.policy} ended; stopping in {post_roll_s:g} s", flush=True)
          if pending_run is not None and pending_run.pid not in runs:
            print(f"[asrec] ⚠ kit run {pending_run.policy} ended before any phone video arrived: not recorded")
            pending_run = None
          if rec is None and rec_run is None and pending_run is None:
            new = [r for r in runs.values() if r.pid not in done_pids]
            if new:
              pending_run = new[0]
              done_pids.add(pending_run.pid)
              print(f"[asrec] kit run started: {pending_run.policy} ({pending_run.kind}, "
                    f"log {Path(pending_run.log_file).name if pending_run.log_file else '-'})", flush=True)
              if not connected:
                print("[asrec] ⚠ no phone video yet: recording starts as soon as it arrives")
        if pending_run is not None and rec is None and connected:
          rec = start(pending_run.folder_name, {"kit_run": pending_run.describe()})
          rec_run, pending_run, stop_at = pending_run, None, None
          run_started_at = rec.started
          if gui:
            try:  # bring the window to the front where the backend supports it
              cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
              cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 0)
            except Exception:
              pass
        if rec is not None and rec_run is not None and stop_at is not None and now >= stop_at:
          meta = stop(rec)
          rec, rec_run, stop_at = None, None, None
        if rec_run is not None:
          auto_status = (f"AUTO: kit run {rec_run.policy} ({rec_run.kind})"
                         + (f" ended, stopping in {max(stop_at - now, 0):.1f} s" if stop_at else " - recording"))
        elif pending_run is not None:
          auto_status = f"AUTO: kit run {pending_run.policy} started, waiting for phone video"
        else:
          auto_status = "AUTO: waiting for a kit run (deploy_direct.py)"

      if not connected and connect_timeout_s is not None and now - t0 >= connect_timeout_s:
        print(f"[asrec] ✗ no video within {connect_timeout_s:g} s, giving up", flush=True)
        break
      if rec is not None and seconds is not None and now - rec.started >= seconds:
        meta = stop(rec)
        rec = None
        break
      if max_run_s is not None and now - t0 >= max_run_s:
        break

      if not gui and connected and now - last_print >= 1.0:
        last_print = now
        cube_txt = ""
        if analyzer is not None and analyzer.last is not None:
          la = analyzer.last
          cube_txt = (f"  cube {la.obs.state:8s} {np.degrees(la.yaw_rad):+7.0f} deg "
                      f"{'-' if la.rpm is None else f'{la.rpm:+.1f}'} rpm {la.direction}")
        print(f"[asrec] {meter.rate(now):5.1f} fps  frames {len(session.host)}"
              + (f"  REC {now - rec.started:6.1f} s" if rec else "") + cube_txt, flush=True)

      if gui and now - last_draw >= 1.0 / display_hz:
        last_draw = now
        if rec is not None and last_ui is not None and now - last_ui[0] < 0.25 and last_ui[2] == cur_q:
          img = last_ui[1]  # already composed for video_ui.mp4
        else:
          img = dash.render(last_rgb, analyzer.last if analyzer is not None else None, make_ctx(now), now)
        cv2.imshow(WINDOW, img)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("r"), ord("R")):
          if analyzer is not None:
            analyzer.reset()
          dash.reset(time.time())
        if key in (ord("p"), ord("P")) and pm is not None:
          pl_on = not pl_on
          pm.reset()
          pl_last = None
          print(f"[asrec] placement check {'on' if pl_on else 'off'}", flush=True)
        if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
          break
        if key == ord(" ") and save:
          if rec is None:
            want_start = True
          else:
            meta = stop(rec)
            rec, rec_run, stop_at = None, None, None  # a manual stop also ends an automatic recording
  except KeyboardInterrupt:
    print("\n[asrec] stop requested (Ctrl+C / SIGTERM)", flush=True)
  finally:
    stopping.append(0)  # from here on, Ctrl+C / kill are ignored until the files are closed
    try:
      if rec is not None:
        meta = stop(rec)
      sub.close()
      if gui:
        cv2.destroyAllWindows()
    finally:
      if prev_term is not None:
        signal.signal(signal.SIGTERM, prev_term)
      if prev_int is not None:
        signal.signal(signal.SIGINT, prev_int)
  if not connected:
    print("[asrec] ✗ no video received from the phone")
    return None if save else {"connected": False}
  if not save:
    print(f"[asrec] transmission over {time.time() - t0:.1f} s: {verdict(session.summary())}")
    return {"connected": True, "transmission": session.summary()}
  return meta


def _safe(s: str) -> str:
  return "".join(c if c.isalnum() or c in "-_." else "-" for c in s)[:60]
