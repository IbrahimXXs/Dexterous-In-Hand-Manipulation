"""asrec: record the iPhone camera (asMagic, Stream mode) as a video of the experiment.

  asrec check  --ip 192.168.1.193                  connect for 10 s, report whether the stream is stable
  asrec record --ip 192.168.1.193 --label trial1   preview window; SPACE start/stop saving, q quit
  asrec record --ip 192.168.1.193 --no-gui --seconds 120   save 120 s straight away
  asrec record --ip 192.168.1.193 --no-gui --out runs --name 20261201_C5s3F_n3   until Ctrl+C / kill
  asrec watch  --ip 192.168.1.193                  follow the LEAP kit: record every hand run automatically
  asrec watch  --ip 192.168.1.193 --placement      ... and check the cube's start position (GO) before each run
  asrec placement-teach --ip 192.168.1.193         teach the start position with the phone (cube placed by eye)
  asrec info   data/rec_20261201_231816_trial1     print a recording's summary
  asrec fake-phone                                 synthetic phone on 127.0.0.1 (testing without an iPhone)

The IP is shown in asMagic under Stream > Send settings (or set ASREC_IP once).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def _ip(args) -> str:
  ip = args.ip or os.environ.get("ASREC_IP")
  if not ip:
    sys.exit("give the phone's IP with --ip (asMagic: Stream > Send settings) or set ASREC_IP")
  return ip


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(prog="asrec", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest="cmd", required=True)

  p = sub.add_parser("check", help="connect and report whether the stream is stable, without saving")
  p.add_argument("--ip", help="iPhone IP (default $ASREC_IP)")
  p.add_argument("--port", type=int, default=8000)
  p.add_argument("--seconds", type=float, default=10.0)
  p.add_argument("--gui", action="store_true", help="also show the preview window")

  p = sub.add_parser("record", help="preview and save the experiment video")
  p.add_argument("--ip", help="iPhone IP (default $ASREC_IP)")
  p.add_argument("--port", type=int, default=8000)
  p.add_argument("--out", default=os.environ.get("ASREC_DATA", "data"), help="folder for recordings (default ./data)")
  p.add_argument("--label", default="", help="appended to the default folder name rec_<time>_<label>")
  p.add_argument("--name", help="exact folder name under --out (e.g. 20261201_C5s3F_n3); refused if it exists")
  p.add_argument("--connect-timeout", type=float, help="exit with code 1 if no video arrives within this many "
                 "seconds (default: 20 with --no-gui, wait forever with the window)")
  p.add_argument("--seconds", type=float, help="stop saving after this many seconds")
  p.add_argument("--start-now", action="store_true", help="start saving at the first frame (no SPACE)")
  p.add_argument("--no-gui", action="store_true", help="no window; saving starts at once, Ctrl+C stops")
  p.add_argument("--orient", choices=("gravity", "app", "none"), default="gravity",
                 help="how to turn the picture upright: gravity (ARKit pose; works in portrait and landscape, "
                 "default), app (asMagic's portrait rotation), none (sensor orientation)")
  p.add_argument("--crf", type=int, default=20, help="H.264 quality, lower = better / bigger (default 20)")
  p.add_argument("--no-cube", action="store_true", help="no live cube spin analysis (plain preview, no cube.csv)")
  p.add_argument("--no-ui-video", action="store_true", help="save only the plain video.mp4, not video_ui.mp4")
  p.add_argument("--up", choices=("y", "z"), default="y", help="vertical axis of asMagic's world frame: y (default "
                 "ARKit) or z (if the app is set to the 'Z up' basis)")
  p.add_argument("--placement", action="store_true", help="placement check: is the cube at its start position? "
                 "(GO, before recording; key p toggles it)")
  p.add_argument("--placement-target", help="placement target file (default: placement/placement_target.json if "
                 "taught with the phone, else the experiment repo's target of 27 Nov)")
  p.add_argument("--placement-always", action="store_true", help="keep the placement check on while recording "
                 "(testing it: shown in video_ui.mp4, every frame in placement.csv)")

  p = sub.add_parser("watch", help="follow the LEAP kit: record automatically during every hand run")
  p.add_argument("--ip", help="iPhone IP (default $ASREC_IP)")
  p.add_argument("--port", type=int, default=8000)
  p.add_argument("--out", default=os.environ.get("ASREC_DATA", "data"), help="folder for recordings (default ./data)")
  p.add_argument("--post-roll", type=float, default=2.0, help="keep recording this long after a run ends (s)")
  p.add_argument("--include-shadow", action="store_true", help="also record shadow passes (torque off)")
  p.add_argument("--include-sim", action="store_true", help="also record simulated runs (--port SIMULATED)")
  p.add_argument("--no-gui", action="store_true", help="no window (Ctrl+C to quit)")
  p.add_argument("--no-cube", action="store_true", help="no cube spin analysis")
  p.add_argument("--no-ui-video", action="store_true", help="save only the plain video.mp4, not video_ui.mp4")
  p.add_argument("--up", choices=("y", "z"), default="y")
  p.add_argument("--orient", choices=("gravity", "app", "none"), default="gravity")
  p.add_argument("--crf", type=int, default=20)
  p.add_argument("--placement", action="store_true", help="placement check: is the cube at its start position? "
                 "(GO, before recording; key p toggles it)")
  p.add_argument("--placement-target", help="placement target file (default: placement/placement_target.json if "
                 "taught with the phone, else the experiment repo's target of 27 Nov)")
  p.add_argument("--placement-always", action="store_true", help="keep the placement check on while recording "
                 "(testing it: shown in video_ui.mp4, every frame in placement.csv)")

  p = sub.add_parser("placement-teach", help="teach the cube's start position with the phone (placement check target)")
  p.add_argument("--ip", help="iPhone IP (default $ASREC_IP)")
  p.add_argument("--port", type=int, default=8000)
  p.add_argument("--out", help="target file (default placement/placement_target.json in this project)")
  p.add_argument("--frames", type=int, default=60, help="good frames to average (default 60)")
  p.add_argument("--face-up", default="M", help="cube face that must be up (default M)")
  p.add_argument("--max-seconds", type=float, default=60.0)
  p.add_argument("--note", default="")

  p = sub.add_parser("info", help="print a recording's meta.json summary")
  p.add_argument("recording")

  p = sub.add_parser("fake-phone", help="publish a synthetic asMagic stream (testing without an iPhone)")
  p.add_argument("--bind", default="127.0.0.1")
  p.add_argument("--port", type=int, default=8000)
  p.add_argument("--fps", type=float, default=30.0)
  p.add_argument("--seconds", type=float)
  p.add_argument("--spin-rpm", type=float, default=10.0, help="cube speed; + = counter-clockwise seen from above")
  p.add_argument("--wobble-deg", type=float, default=0.0, help="swing the 'phone' around the cube by +- this angle")
  p.add_argument("--hide-every", type=float, help="hide the cube for 0.3 s every N seconds")

  args = ap.parse_args(argv)
  sys.stdout.reconfigure(line_buffering=True)  # a calling program sees each status line immediately
  from . import record

  if args.cmd == "check":
    r = record.run(_ip(args), args.port, save=False, gui=args.gui, max_run_s=args.seconds)
    return 0 if r.get("connected") else 1
  if args.cmd == "record":
    meta = record.run(_ip(args), args.port, out_root=Path(args.out), label=args.label, seconds=args.seconds,
                      gui=not args.no_gui, start_now=args.start_now, orient=args.orient,
                      crf=args.crf, name=args.name,
                      connect_timeout_s=args.connect_timeout if args.connect_timeout is not None
                      else (20.0 if args.no_gui else None),
                      analyze=not args.no_cube, up=args.up, ui_video=not args.no_ui_video,
                      placement=args.placement or args.placement_always, placement_target=args.placement_target,
                      placement_always=args.placement_always)
    return 0 if meta else 1
  if args.cmd == "watch":
    from .watch import KitWatcher
    meta = record.run(_ip(args), args.port, out_root=Path(args.out), gui=not args.no_gui, orient=args.orient,
                      crf=args.crf, analyze=not args.no_cube, up=args.up, post_roll_s=args.post_roll,
                      watcher=KitWatcher(args.include_shadow, args.include_sim), ui_video=not args.no_ui_video,
                      placement=args.placement or args.placement_always, placement_target=args.placement_target,
                      placement_always=args.placement_always)
    return 0
  if args.cmd == "placement-teach":
    from .placement import TAUGHT_TARGET, teach_live
    out = teach_live(_ip(args), args.port, Path(args.out) if args.out else TAUGHT_TARGET, args.frames, args.face_up,
                     args.max_seconds, note=args.note)
    return 0 if out else 1
  if args.cmd == "info":
    m = json.loads((Path(args.recording) / "meta.json").read_text())
    print(json.dumps({k: m.get(k) for k in ("started", "duration_s", "ip", "label", "kit_run", "placement_at_start", "video", "ui_video", "transmission", "cube")},
                     indent=2, ensure_ascii=False))
    print(record.verdict(m.get("transmission", {})))
    return 0
  if args.cmd == "fake-phone":
    from .fake_phone import run
    run(args.bind, args.port, fps=args.fps, seconds=args.seconds, spin_rpm=args.spin_rpm,
        wobble_deg=args.wobble_deg, hide_every_s=args.hide_every)
    return 0
  return 2


if __name__ == "__main__":
  sys.exit(main())
