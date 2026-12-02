#!/usr/bin/env bash
# Test the placement check (GO / NOT YET) with the iPhone.
#
#   scripts/test_placement.sh [phone IP] [target file]
#
# The window opens and recording starts at once, with the placement check shown the whole time.
# Move / turn the cube and watch GO / NOT YET.  Press q (or close the window) to stop: the recording
# is saved under data/tests/placement_test_<time>/ (video.mp4, video_ui.mp4 = window as shown,
# placement.csv = the check's result for every frame) and a summary is printed.
set -euo pipefail
cd "$(dirname "$0")/.."
IP="${1:-${ASREC_IP:-10.127.120.116}}"
NAME="placement_test_$(date +%Y%m%d_%H%M%S)"
OUT="data/tests"
ARGS=(--ip "$IP" --out "$OUT" --name "$NAME" --start-now --placement-always)
[ $# -ge 2 ] && ARGS+=(--placement-target "$2")

uv run asrec record "${ARGS[@]}"

D="$OUT/$NAME"
[ -d "$D" ] || { echo "nothing saved"; exit 1; }
echo
echo "saved in $D:"
ls -lh "$D"
uv run python - "$D/placement.csv" <<'PY'
import csv, sys, statistics as st
rows = list(csv.DictReader(open(sys.argv[1]))) if __import__("os").path.exists(sys.argv[1]) else []
if not rows:
    sys.exit("placement.csv: no rows (no frames while the check was on)")
t0 = float(rows[0]["host_time_s"])
n = len(rows)
count = {}
for r in rows:
    count[r["status"]] = count.get(r["status"], 0) + 1
print(f"\nplacement check over {float(rows[-1]['host_time_s']) - t0:.1f} s, {n} frames:")
for k, v in sorted(count.items(), key=lambda kv: -kv[1]):
    print(f"  {k:8s} {v:5d} frames  {100 * v / n:5.1f} %")
go = [float(r["host_time_s"]) - t0 for r in rows if r["status"] == "GO"]
if go:
    print(f"  first GO at {go[0]:.1f} s")
meas = [r for r in rows if r["inplane_mm"]]
if meas:
    med = lambda k: st.median(float(r[k]) for r in meas)
    print(f"  median while measured: in-plane {med('inplane_mm'):.1f} mm, dz {med('dz_mm'):+.1f} mm, "
          f"yaw {med('yaw_deg'):+.1f} deg, tilt {med('tilt_deg'):.1f} deg")
flips = sum(1 for a, b in zip(rows, rows[1:]) if (a["status"] == "GO") != (b["status"] == "GO"))
print(f"  GO <-> not GO changes: {flips}")
PY
