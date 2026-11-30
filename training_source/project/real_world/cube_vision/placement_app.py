"""Camera-only placement commands (never touch the hand):

  placement-find      list every ArUco marker in view, in every dictionary (identify the reference marker)
  placement-teach     average N good frames of the cube placed on the target -> placement_target.json (+ snapshot)
  placement-measure   hold / re-place tests: per-frame errors for S seconds -> mean, SD, GO share (+ log line)
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import json
import math
from pathlib import Path
import time

import numpy as np

from .placement import GO, PlacementMonitor, PlacementRule, PlacementTarget, ReferenceMarker, cube_pose_for_placement, \
  mean_rotation, relative_pose

CUBE_DICT = "DICT_4X4_50"
BOARD_DICT = "DICT_5X5_100"
WIN = "placement"


def _open(args):
  from .app import build_model, open_camera, resolve_intrinsics, _guards
  from .extrinsics import load_camera_to_palm
  from .pipeline import PipelineConfig, VisionPipeline

  model = build_model(args)
  src = open_camera(args)
  intr = resolve_intrinsics(args, src.device_intrinsics())
  intr.check_frame(*src.size)
  pipe = VisionPipeline(model, intr, load_camera_to_palm(None), cfg=PipelineConfig(**_guards(args)))
  serial = getattr(src, "camera_id", None)
  return model, src, intr, pipe, serial


def _show(img, scale=0.75):
  import cv2

  cv2.imshow(WIN, cv2.resize(img, None, fx=scale, fy=scale))
  return cv2.waitKey(1) & 0xFF


def run_find(args) -> int:
  """Detect markers in all dictionaries over ~1 s of frames."""
  import cv2

  from .depth import deproject, quad_mask

  _, src, intr, _, serial = _open(args)
  names = [n for n in dir(cv2.aruco) if n.startswith("DICT_")]
  found: dict = {}
  last = None
  try:
    for _ in range(int(args.frames)):
      f = src.read()
      if f is None:
        continue
      last = f
      g = cv2.cvtColor(f.bgr, cv2.COLOR_BGR2GRAY)
      for n in names:
        det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(int(getattr(cv2.aruco, n))),
                                      cv2.aruco.DetectorParameters())
        co, ids, _ = det.detectMarkers(g)
        if ids is None:
          continue
        for c, i in zip(co, np.asarray(ids).reshape(-1)):
          q = c.reshape(4, 2)
          side = float(np.mean([np.linalg.norm(q[k] - q[(k + 1) % 4]) for k in range(4)]))
          rng = None
          if f.depth_m is not None:
            m = quad_mask(f.depth_m.shape, q, 0.6)
            vv, uu = np.nonzero(m)
            z = f.depth_m[vv, uu]
            ok = np.isfinite(z)
            if ok.sum() >= 12:
              rng = float(np.linalg.norm(np.median(deproject(uu[ok], vv[ok], z[ok], intr), axis=0)))
          k = (n, int(i))
          e = found.setdefault(k, {"frames": 0, "centre_px": None, "side_px": [], "range_m": []})
          e["frames"] += 1
          e["centre_px"] = q.mean(axis=0).round(1).tolist()
          e["side_px"].append(side)
          if rng is not None:
            e["range_m"].append(rng)
  finally:
    src.close()
  print(f"[placement] camera {serial}; {args.frames} frames")
  if not found:
    print("[placement] no ArUco/AprilTag marker detected in any dictionary")
  for (n, i), e in sorted(found.items()):
    clash = []
    if n.startswith("DICT_4X4") and i <= 5:
      clash.append(f"CLASH: same code as cube marker {i} ({CUBE_DICT})")
    if n.startswith("DICT_5X5") and i < 100:
      clash.append(f"possible clash with the calibration board ({BOARD_DICT})")
    rng = f"{1000 * np.median(e['range_m']):.0f} mm" if e["range_m"] else "-"
    print(f"  {n:22s} id {i:4d}  seen {e['frames']:3d}x  centre {e['centre_px']}  side {np.median(e['side_px']):.1f} px  "
          f"range (depth) {rng}  {'; '.join(clash)}")
  print("  note: a marker of a small dictionary is also found by the larger dictionaries of the same bit size "
        "(e.g. DICT_4X4_50 codes are the first codes of DICT_4X4_100/250/1000): use the smallest one listed.")
  if last is not None and args.snapshot:
    cv2.imwrite(str(args.snapshot), last.bgr)
    print(f"[placement] snapshot {args.snapshot}")
  return 0


def run_teach(args) -> int:
  import cv2

  from .dashboard import annotate_camera

  model, src, intr, pipe, serial = _open(args)
  letters = {f.letter for f in model.faces.values()}
  if args.face_up not in letters:
    raise SystemExit(f"--face-up must be one of {sorted(letters)}")
  ref = ReferenceMarker(args.marker_dict, args.marker_id, args.marker_side_m, intr, smooth_n=args.frames)
  excl = [x.strip() for x in (args.exclude_faces or "").split(",") if x.strip()]
  excl_ids = tuple(i for i, fc in model.faces.items() if fc.letter in excl)
  Rs, ps, Rm, tm, srcs = [], [], [], [], []
  shot = None
  t_end = time.time() + args.max_seconds
  try:
    while len(Rs) < args.frames and time.time() < t_end:
      f = src.read()
      if f is None:
        continue
      st = pipe.process(f)
      mp = ref.process(cv2.cvtColor(f.bgr, cv2.COLOR_BGR2GRAY), f.depth_m)
      cp = cube_pose_for_placement(st, f.depth_m, pipe.tracker, model, intr, excl_ids)
      ok = mp is not None and cp is not None and (not args.multi_face_only or len(st.track.pose.inlier_ids) >= 2)
      if ok:
        R_mc, p_mc = relative_pose(mp.R, mp.t, cp[0], cp[1])
        Rs.append(R_mc)
        ps.append(p_mc)
        Rm.append(mp.R)
        tm.append(mp.t)
        srcs.append((mp.range_source, st.depth.source.value if st.depth is not None else None))
        shot = (f, st, mp)
      if not args.headless:
        img = annotate_camera(f.bgr, st, model, intr)
        if mp is not None:
          cv2.polylines(img, [np.round(mp.corners).astype(np.int32)], True, (255, 200, 0), 2)
        cv2.putText(img, f"teach: {len(Rs)}/{args.frames} good frames  (marker {'OK' if mp is not None else 'NOT SEEN'}, "
                    f"cube {'OK' if st.track.tracking_valid else 'NOT MEASURED'})", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 255, 255), 2)
        if _show(img) in (ord("q"), 27):
          break
  finally:
    src.close()
    if not args.headless:
      cv2.destroyAllWindows()
  if len(Rs) < args.frames:
    raise SystemExit(f"[placement] only {len(Rs)}/{args.frames} good frames (cube and marker both measured) in "
                     f"{args.max_seconds:.0f} s - nothing saved")
  R_t = mean_rotation(Rs)
  p_t = np.mean(ps, axis=0)
  pos_sd_mm = 1000 * np.std(np.asarray(ps), axis=0)
  ang = [math.degrees(np.linalg.norm(cv2.Rodrigues(R_t.T @ R)[0])) for R in Rs]
  stats = {"frames": len(Rs), "position_sd_mm_marker_axes": pos_sd_mm.round(3).tolist(),
           "rotation_dev_deg_median": round(float(np.median(ang)), 3), "rotation_dev_deg_max": round(float(np.max(ang)), 3),
           "marker_range_source_share_fused": round(float(np.mean([s[0] == "RGB_D_FUSED" for s in srcs])), 3),
           "cube_depth_source_share_fused": round(float(np.mean([s[1] == "RGB_D_FUSED" for s in srcs])), 3)}
  if np.max(pos_sd_mm) > args.max_sd_mm or np.max(ang) > args.max_rot_dev_deg:
    raise SystemExit(f"[placement] the cube (or marker) moved while teaching: position SD {pos_sd_mm.round(2).tolist()} mm, "
                     f"max rotation deviation {np.max(ang):.2f} deg (limits {args.max_sd_mm} mm, {args.max_rot_dev_deg} deg) "
                     "- nothing saved; hold still and teach again")
  out = Path(args.out)
  snap = out.with_name(out.stem + "_snapshot.png")
  rule = PlacementRule(yaw_period_deg=float(args.yaw_period_deg),
                       note=f"defaults (placement check spec, 27 Nov); yaw period {args.yaw_period_deg:g} deg")
  tgt = PlacementTarget(args.marker_dict, int(args.marker_id), float(args.marker_side_m), R_t, p_t, args.face_up,
                        serial, datetime.now().astimezone().isoformat(timespec="seconds"), args.note, rule,
                        {"R": mean_rotation(Rm).tolist(), "t_m": np.mean(tm, axis=0).tolist()}, stats,
                        str(snap.name), [], excl, args.exclude_reason or "")
  tgt.save(out)
  f, st, mp = shot
  img = annotate_camera(f.bgr, st, model, intr)
  cv2.polylines(img, [np.round(mp.corners).astype(np.int32)], True, (255, 200, 0), 2)
  cv2.putText(img, f"TAUGHT TARGET {tgt.taught_at}  face up {args.face_up}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
              (0, 255, 255), 2)
  cv2.imwrite(str(snap), img)
  cv2.imwrite(str(out.with_name(out.stem + "_snapshot_raw.png")), f.bgr)
  facing = max(model.faces.values(), key=lambda fc: float(-(st.track.pose.R @ np.asarray(fc.normal)) @ (
    np.asarray(st.track.pose.t) / np.linalg.norm(st.track.pose.t))))
  print(f"[placement] saved {out} and {snap}")
  print(f"[placement] target in marker frame: p = {np.round(1000 * p_t, 1).tolist()} mm; stats {json.dumps(stats)}")
  print(f"[placement] face most towards the camera now: {facing.letter} (you declared face up = {args.face_up})")
  return 0


def run_measure(args) -> int:
  import cv2

  from .dashboard import fit_into

  model, src, intr, pipe, serial = _open(args)
  tgt = PlacementTarget.load(Path(args.placement_target))
  if serial and tgt.camera_serial and serial != tgt.camera_serial:
    print(f"[placement] WARNING: camera {serial} is not the teaching camera {tgt.camera_serial}")
  mon = PlacementMonitor(tgt, model, intr, None, tracker=pipe.tracker)
  rows, statuses = [], []
  t0 = None
  try:
    while True:
      f = src.read()
      if f is None:
        continue
      t0 = t0 or f.host_time_s
      st = pipe.process(f)
      s = mon.update(f, st)
      statuses.append(s["status"])
      if "dx_mm" in s and not s.get("held_frame"):
        rows.append([s[k] for k in ("dx_mm", "dy_mm", "dz_mm", "yaw_deg", "tilt_deg")])
      if not args.headless:
        cam = fit_into(mon.annotate_camera(f.bgr), 640, 360)[0]
        img = np.hstack([cam, mon.panel(480, 360)])
        cv2.putText(img, f"{args.label}: {f.host_time_s - t0:4.1f}/{args.seconds:g} s", (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2)
        if _show(img, 1.0) in (ord("q"), 27):
          break
      if f.host_time_s - t0 >= args.seconds:
        break
  finally:
    src.close()
    if not args.headless:
      cv2.destroyAllWindows()
  n = len(statuses)
  res = {"time": datetime.now().astimezone().isoformat(timespec="seconds"), "label": args.label,
         "target": str(args.placement_target), "seconds": args.seconds, "frames": n,
         "fps": round(n / max(args.seconds, 1e-6), 1),
         "status_share": {k: round(statuses.count(k) / max(n, 1), 3) for k in sorted(set(statuses))},
         "status_last": statuses[-1] if statuses else None, "rule": asdict(tgt.rule)}
  if rows:
    a = np.asarray(rows)
    res.update(measured_frames=len(rows),
               mean={k: round(float(v), 3) for k, v in zip(("dx_mm", "dy_mm", "dz_mm", "yaw_deg", "tilt_deg"), a.mean(0))},
               sd={k: round(float(v), 3) for k, v in zip(("dx_mm", "dy_mm", "dz_mm", "yaw_deg", "tilt_deg"), a.std(0))},
               inplane_sd_mm=round(float(math.sqrt(a[:, 0].var() + a[:, 1].var())), 3),
               inplane_mean_mm=round(float(math.hypot(a[:, 0].mean(), a[:, 1].mean())), 3))
  print(json.dumps(res, indent=1))
  if args.apply_noise_rule:
    if not rows:
      raise SystemExit("[placement] no measured frames: noise rule not applied")
    sd = res["inplane_sd_mm"]
    if sd > 1.3:
      old = tgt.rule.pos_mm
      tgt.rule.pos_mm = round(3 * sd, 2)
      tgt.rule.note = f"pos_mm widened from {old} to 3 x in-plane SD {sd} mm (rule: SD > 1.3 mm), {res['time']}"
      tgt.history.append({"time": res["time"], "change": "pos_mm", "from": old, "to": tgt.rule.pos_mm,
                          "reason": f"in-plane SD {sd} mm > 1.3 mm over {args.seconds} s ({len(rows)} frames)"})
      tgt.save(Path(args.placement_target))
      print(f"[placement] NOISE RULE: in-plane SD {sd} mm > 1.3 mm -> GO position tolerance {tgt.rule.pos_mm} mm "
            f"(saved in {args.placement_target})")
    else:
      tgt.history.append({"time": res["time"], "change": None,
                          "reason": f"in-plane SD {sd} mm <= 1.3 mm: tolerance stays {tgt.rule.pos_mm} mm"})
      tgt.save(Path(args.placement_target))
      print(f"[placement] NOISE RULE: in-plane SD {sd} mm <= 1.3 mm -> tolerance unchanged ({tgt.rule.pos_mm} mm)")
  if args.log:
    with open(args.log, "a") as fh:
      fh.write(json.dumps(res) + "\n")
    print(f"[placement] appended to {args.log}")
  return 0


STEPS = [("noise", "DO NOT TOUCH: cube still on the target (10 s noise test)", None)] + \
  [(f"re-place {k}", f"RE-PLACE {k}/5: lift the cube off, place it again on the target as in the figure, hands away",
    GO) for k in range(1, 6)] + \
  [("+5 mm sideways", "+5 mm SIDEWAYS: from the target, slide the cube 5 mm along the knuckle line (ruler), hands away",
    "NOT YET"),
   ("+5 mm forward", "+5 mm FORWARD: from the target, slide the cube 5 mm towards the fingertips (ruler), hands away",
    "NOT YET"),
   ("+15 deg yaw", "+15 DEG YAW: from the target, turn the cube about 15 deg about the vertical, hands away", "NOT YET")]


def run_validate(args) -> int:
  """Guided step-2 validation: noise (+ noise rule), five re-placements (expect GO), three offsets (expect NOT YET).
  A step records once the cube was moved (or lifted) and has then been still for settle_s."""
  import cv2

  from .dashboard import fit_into

  model, src, intr, pipe, serial = _open(args)
  tpath = Path(args.placement_target)
  tgt = PlacementTarget.load(tpath)
  mon = PlacementMonitor(tgt, model, intr, None, tracker=pipe.tracker)
  keys = ("dx_mm", "dy_mm", "dz_mm", "yaw_deg", "tilt_deg")
  results, ref = [], None
  stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
  steps = STEPS if not args.skip_noise else STEPS[1:]

  def show(img_cam, banner, sub):
    img = np.hstack([fit_into(img_cam, 853, 480)[0], np.vstack([mon.panel(480, 360), np.zeros((120, 480, 3), np.uint8)])])
    cv2.rectangle(img, (0, 0), (img.shape[1], 64), (20, 20, 20), -1)
    cv2.putText(img, banner[:105], (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)
    cv2.putText(img, sub[:120], (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
    for k, r in enumerate(results[-5:]):
      ok = r["pass"]
      cv2.putText(img, f"{r['step']}: {r['status_end']} ({'ok' if ok else 'FAIL' if ok is False else '-'})",
                  (865, 380 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 220, 90) if ok else (90, 90, 255), 1)
    cv2.imshow(WIN, img)
    return cv2.waitKey(1) & 0xFF

  try:
    for si, (name, instr, expect) in enumerate(steps):
      print(f"[validate] step {si + 1}/{len(steps)}: {instr}", flush=True)
      phase = "settle" if name == "noise" or ref is None else "move"
      lost_since, win, rec, t_rec0, t_step0 = None, [], [], None, time.time()
      settle_s = args.noise_s if name == "noise" else args.settle_s
      while True:
        f = src.read()
        if f is None:
          continue
        st = pipe.process(f)
        s = mon.update(f, st)
        t = f.host_time_s
        meas = "dx_mm" in s and not s.get("held_frame")
        if phase == "move":
          if not meas:
            lost_since = lost_since or t
            if t - lost_since >= 0.3:
              phase = "settle"
          else:
            lost_since = None
            if math.hypot(s["dx_mm"] - ref["dx_mm"], s["dy_mm"] - ref["dy_mm"]) > 3.0 or abs(s["yaw_deg"] - ref["yaw_deg"]) > 5.0:
              phase = "settle"
        elif phase == "settle":
          if meas:
            win.append((t, [s[k] for k in keys]))
          win = [w for w in win if t - w[0] <= 1.0]
          a = np.array([w[1] for w in win]) if win else None
          still = a is not None and len(a) >= 15 and np.ptp([w[0] for w in win]) >= 0.8 and a[:, 0].std() < 0.6 \
            and a[:, 1].std() < 0.6 and a[:, 3].std() < 0.6
          if still or name == "noise":
            phase, t_rec0 = "record", t
        elif phase == "record":
          if meas:
            rec.append([s[k] for k in keys])
          if t - t_rec0 >= settle_s:
            break
        if time.time() - t_step0 > args.step_timeout_s:
          break
        sub = {"move": "waiting for the cube to be moved / lifted ...", "settle": "waiting for the cube to be still ...",
               "record": f"recording {t - (t_rec0 or t):.1f}/{settle_s:g} s"}[phase]
        if not args.headless and show(mon.annotate_camera(f.bgr), f"STEP {si + 1}/{len(steps)}: {instr}", sub) in (ord("q"), 27):
          raise KeyboardInterrupt
      a = np.array(rec) if rec else None
      r = {"time": datetime.now().astimezone().isoformat(timespec="seconds"), "step": name, "expect": expect,
           "status_end": mon.state.get("status") if a is not None else "TIMEOUT", "frames": 0 if a is None else len(a)}
      if a is not None:
        r.update(median={k: round(float(v), 2) for k, v in zip(keys, np.median(a, 0))},
                 sd={k: round(float(v), 2) for k, v in zip(keys, a.std(0))},
                 inplane_median_mm=round(float(math.hypot(*np.median(a[:, :2], 0))), 2),
                 inplane_sd_mm=round(float(math.sqrt(a[:, 0].var() + a[:, 1].var())), 3))
      r["pass"] = None if expect is None else (r["status_end"] == expect)
      if name == "noise" and a is not None:
        sd = r["inplane_sd_mm"]
        old = tgt.rule.pos_mm
        if sd > 1.3:
          tgt.rule.pos_mm = round(3 * sd, 2)
          tgt.rule.note += f"; pos_mm {old} -> {tgt.rule.pos_mm} (3 x in-plane SD {sd} mm > 1.3 mm)"
        tgt.history.append({"time": r["time"], "change": "pos_mm" if sd > 1.3 else None, "from": old, "to": tgt.rule.pos_mm,
                            "reason": f"guided validation noise step: in-plane SD {sd} mm over {settle_s:g} s ({len(a)} frames)"})
        tgt.save(tpath)
        mon.target.rule = tgt.rule
        r["noise_rule"] = f"in-plane SD {sd} mm {'>' if sd > 1.3 else '<='} 1.3 mm -> pos tolerance {tgt.rule.pos_mm} mm"
      results.append(r)
      ref = {k: mon.state[k] for k in keys} if "dx_mm" in mon.state else ref
      print("[validate] " + json.dumps(r), flush=True)
      with open(args.log, "a") as fh:
        fh.write(json.dumps({**r, "run": stamp, "target": str(tpath)}) + "\n")
  except KeyboardInterrupt:
    print("[validate] stopped", flush=True)
  finally:
    src.close()
    if not args.headless:
      cv2.destroyAllWindows()
  out = tpath.with_name(f"validation_{stamp}.json")
  out.write_text(json.dumps({"target": str(tpath), "rule": asdict(tgt.rule), "steps": results}, indent=1) + "\n")
  ok = [r for r in results if r["pass"] is not None]
  print(f"[validate] {sum(r['pass'] for r in ok)}/{len(ok)} checks as expected -> {out}", flush=True)
  return 0
