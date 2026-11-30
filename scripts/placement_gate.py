#!/usr/bin/env python3
"""Placement gate for ``./leap.sh trial`` (only with LEAP_PLACEMENT_GATE=1).  Advisory: the operator decides.

  wait   reads the trial camera's live placement status (<trial dir>/placement_live.json, written by
         cube_vision.py live --placement-target) each time Enter is pressed; returns on GO, or on
         'o' + Enter (override).  'q' + Enter aborts the attempt (exit 3, nothing is run).
         Appends one row to the placement CSV (row = enter).
  start  appends the placement at the policy start (<trial dir>/placement.json, written by the dashboard
         at the first kit telemetry packet = end of the closing ramp) as a second row (row = policy_start).

The CSV is append-only (never rewritten).  Rows are keyed by NTR, the trial number leap.sh computes.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path
import sys
import time

COLUMNS = ["time", "NTR", "policy", "status_at_enter", "dx", "dy", "dz", "yaw", "tilt", "override",
           "start_status", "start_dx", "start_dy", "start_dz", "start_yaw", "start_tilt", "start_n_frames", "start_age_s",
           "row", "trial_dir"]
STALE_S = 1.5


def _line() -> str | None:
  """One line from the terminal WITHOUT read-ahead (leap.sh reads the YES prompt from the same stdin)."""
  buf = b""
  while True:
    c = os.read(0, 1)
    if not c:
      return None if not buf else buf.decode(errors="replace")
    if c == b"\n":
      return buf.decode(errors="replace")
    buf += c


def _append(path: Path, row: dict) -> None:
  new = not path.exists() or path.stat().st_size == 0
  if not new:
    with open(path, newline="") as f:
      head = next(csv.reader(f), [])
    if head != COLUMNS:
      sys.exit(f"[placement] {path} has a different header; not appending (the file is never rewritten)")
  with open(path, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=COLUMNS)
    if new:
      w.writeheader()
    w.writerow({k: row.get(k, "") for k in COLUMNS})


def _fmt(v, nd=2):
  return "" if v is None else (f"{v:.{nd}f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v))


def _live(path: Path) -> dict | None:
  try:
    d = json.loads(path.read_text())
  except (OSError, ValueError):
    return None
  if time.time() - float(d.get("written_at", 0)) > STALE_S:
    d["status"] = "STALE"
  return d


def _show(d: dict | None) -> str:
  if d is None:
    return "no placement status from the camera yet"
  s = f"status {d['status']}"
  if "dx_mm" in d:
    s += (f": in-plane {d['inplane_mm']:.1f} mm (dx {d['dx_mm']:+.1f}, dy {d['dy_mm']:+.1f}), dz {d['dz_mm']:+.1f} mm, "
          f"yaw {d['yaw_deg']:+.1f} deg, tilt {d['tilt_deg']:.1f} deg, face up {d['face_up_now']}")
  return s


def cmd_wait(a) -> int:
  while True:
    ans = _line()
    if ans is None:
      print("[placement] no terminal input: attempt not started", flush=True)
      return 3
    ans = ans.strip().lower()
    if ans == "q":
      print("[placement] aborted by the operator: attempt not started", flush=True)
      return 3
    d = _live(a.live)
    if ans == "o" or (ans == "" and d is not None and d.get("status") == "GO"):
      override = ans == "o"
      d = d or {}
      _append(a.csv, {"time": datetime.now().astimezone().isoformat(timespec="seconds"), "NTR": a.ntr, "policy": a.policy,
                      "status_at_enter": d.get("status", "NO DATA"), "dx": _fmt(d.get("dx_mm")), "dy": _fmt(d.get("dy_mm")),
                      "dz": _fmt(d.get("dz_mm")), "yaw": _fmt(d.get("yaw_deg")), "tilt": _fmt(d.get("tilt_deg")),
                      "override": "y" if override else "n", "row": "enter", "trial_dir": a.trial_dir})
      print(f"[placement] {'OVERRIDE' if override else 'GO'} accepted ({_show(d) if d else 'no camera status'}); "
            f"logged to {a.csv}", flush=True)
      return 0
    print(f"[placement] not GO yet - {_show(d)}.  Adjust; Enter on GO, o + Enter to override, q + Enter to abort.",
          flush=True)


def cmd_start(a) -> int:
  d = None
  if a.json.exists():
    try:
      d = json.loads(a.json.read_text())
    except ValueError:
      d = None
  row = {"time": datetime.now().astimezone().isoformat(timespec="seconds"), "NTR": a.ntr, "policy": a.policy,
         "row": "policy_start", "trial_dir": a.trial_dir}
  if d is None:
    row["start_status"] = "NO DATA"
    msg = "no placement.json (no kit telemetry reached the camera, or the run did not start)"
  else:
    row.update(start_status=d.get("status", ""), start_dx=_fmt(d.get("dx_mm")), start_dy=_fmt(d.get("dy_mm")),
               start_dz=_fmt(d.get("dz_mm")), start_yaw=_fmt(d.get("yaw_deg")), start_tilt=_fmt(d.get("tilt_deg")),
               start_n_frames=_fmt(d.get("n_frames"), 0), start_age_s=_fmt(d.get("age_s"), 3))
    msg = f"{d.get('status')}" + (f", in-plane {d['inplane_mm']:.1f} mm, yaw {d['yaw_deg']:+.1f} deg" if "inplane_mm" in d else "")
  _append(a.csv, row)
  print(f"[placement] at policy start: {msg} (logged)", flush=True)
  return 0


def main() -> int:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest="cmd", required=True)
  for name in ("wait", "start"):
    p = sub.add_parser(name)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--ntr", required=True)
    p.add_argument("--policy", required=True)
    p.add_argument("--trial-dir", default="")
    if name == "wait":
      p.add_argument("--live", type=Path, required=True)
    else:
      p.add_argument("--json", type=Path, required=True)
  a = ap.parse_args()
  return cmd_wait(a) if a.cmd == "wait" else cmd_start(a)


if __name__ == "__main__":
  raise SystemExit(main())
