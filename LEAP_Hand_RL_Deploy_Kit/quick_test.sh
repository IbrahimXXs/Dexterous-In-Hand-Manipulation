#!/usr/bin/env bash
# Quick test run of ONE policy at a scaled motor current limit: no camera, no trial questions, no data kept.
#
#   ./quick_test.sh C5s3F                  60 s at 0.6 x 350 mA = 210 mA
#   ./quick_test.sh C5s3                   any folder in policies/ (C5s3, C5s3F, M400, A3, C5, R1, P0, ...)
#   ./quick_test.sh C5s3F --scale 0.8      other scale (0.1 - 1.0; never above hand.env's limit)
#   ./quick_test.sh C5s3F --seconds 30     other length
#   ./quick_test.sh C5s3F --keep-log       keep the run log in logs/ (default: deleted after the run)
#
# What it runs: ./leap.sh run <policy> with RUN_STEPS = seconds x 20 and "-- --current-limit-ma <scale x 350>".
# Same safety as every powered run: the policy needs a passed torque-off shadow run, you type YES, place the
# cube during the 5-s countdown, and Ctrl+C returns the hand home. configs/hand.env, the guards (450 mA abort,
# 60 C, tracking 0.65 rad, step 0.05 rad) and the policies are unchanged; no file in the kit is edited.
set -euo pipefail
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
usage() { sed -n '2,15p' "$0"; exit "${1:-1}"; }

POL=""; SCALE=0.6; SECS=60; KEEP=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --scale) SCALE="${2:?}"; shift 2 ;;
    --seconds) SECS="${2:?}"; shift 2 ;;
    --keep-log) KEEP=1; shift ;;
    -h|--help) usage 0 ;;
    -*) echo "unknown option $1" >&2; usage ;;
    *) POL="$1"; shift ;;
  esac
done
[[ -n "$POL" ]] || usage

if [[ -d "$KIT/policies/$POL" ]]; then DIR="$KIT/policies/$POL"
elif [[ -d "$POL" ]]; then DIR="$(cd "$POL" && pwd)"
else echo "no policy '$POL' (folders: $(ls "$KIT/policies" | tr '\n' ' '))" >&2; exit 1; fi

BASE="$(sed -n 's/^CURRENT_LIMIT_MA=\([0-9]*\).*/\1/p' "$KIT/configs/hand.env")"
LIMIT="$(awk -v s="$SCALE" -v b="$BASE" 'BEGIN { if (s <= 0.1 - 1e-9 || s > 1.0 + 1e-9) exit 1; printf "%d", s * b + 0.5 }')" \
  || { echo "--scale must be between 0.1 and 1.0 (it never raises the limit above hand.env's ${BASE} mA)" >&2; exit 1; }
[[ "$SECS" =~ ^[0-9]+$ && "$SECS" -ge 1 && "$SECS" -le 600 ]] || { echo "--seconds must be 1-600" >&2; exit 1; }

p=/dev/ttyUSB0; lt=/sys/bus/usb-serial/devices/ttyUSB0/latency_timer
[[ -e "$p" ]] || echo "[test] WARNING: $p not found - plug in the hand's USB adapter"
[[ -e "$p" && ( ! -r "$p" || ! -w "$p" ) ]] && echo "[test] run first: sudo chmod 666 $p"
[[ -r "$lt" && "$(cat "$lt")" != "1" ]] && echo "[test] run first: echo 1 | sudo tee $lt   (latency timer is $(cat "$lt") ms)"

echo "[test] $(basename "$DIR"): ${SECS} s at ${LIMIT} mA (${SCALE} x ${BASE}); no camera, no trial record, log $([[ $KEEP == 1 ]] && echo kept || echo 'deleted after the run')"
MARK="$(mktemp)"
cleanup() {
  if [[ "$KEEP" != "1" ]]; then
    find "$KIT/logs" -maxdepth 1 \( -name 'physical_*.npz' -o -name 'physical_*_part*.npz' \) -newer "$MARK" -print -delete \
      | sed 's/^/[test] deleted /'
  fi
  rm -f "$MARK"
}
trap cleanup EXIT
unset LEAP_USE_VISION LEAP_PLACEMENT_GATE LEAP_PLACEMENT_TARGET
RUN_STEPS=$((SECS * 20)) "$KIT/leap.sh" run "$DIR" -- --current-limit-ma "$LIMIT"
