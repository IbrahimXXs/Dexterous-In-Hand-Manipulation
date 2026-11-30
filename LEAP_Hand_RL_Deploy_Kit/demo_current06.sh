#!/usr/bin/env bash
# Demo: C5s3, C5s3-F and M400 with the motor current limit at 0.6 x 350 mA = 210 mA.
#
#   ./demo_current06.sh plan                 show the 15-attempt order (5 per policy, balanced) and progress
#   ./demo_current06.sh next                 next attempt in that order
#   ./demo_current06.sh C5s3F                one attempt of a named policy (C5s3, C5s3F or M400)
#   ./demo_current06.sh --go next            same, with the camera GO placement check before YES
#   ./demo_current06.sh --dry-run C5s3F      print what would run, run nothing
#   ./demo_current06.sh compare              compare the policies in this demo's trials file (tables + CIs), and
#                                            the per-run analysis with motor and camera data (results next to it)
#
# The 210 mA limit is passed to that run only (leap.sh ... -- --current-limit-ma 210).
# configs/hand.env, the kit guards (450 mA abort, 60 C, tracking 0.65 rad, step 0.05 rad) and the policies are
# unchanged.  The camera records every attempt.  Results: training_source/project/experiments/fast_fingers_2/
# hardware_current_scaling/README.md.  The GO check is an advisory aid and is NOT validated (docs/placement_check.md).
set -euo pipefail
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIMIT_MA=210
GO=0; DRY=0; WHAT=""
for a in "$@"; do
  case "$a" in
    --go) GO=1 ;;
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) WHAT="$a" ;;
  esac
done
[[ -n "$WHAT" ]] || { sed -n '2,17p' "$0"; exit 1; }
[[ "$WHAT" =~ ^(plan|next|compare|C5s3|C5s3F|M400)$ ]] || { echo "unknown: $WHAT (plan, next, compare, C5s3, C5s3F, M400)" >&2; exit 1; }

export LEAP_TRIAL_PLAN=ff3 TRIAL_BLOCKS=5 LEAP_USE_VISION=1
export LEAP_TRIALS_CSV="${LEAP_TRIALS_CSV:-$KIT/logs/trials_$(date +%Y%m%d)_demo_current${LIMIT_MA}.csv}"
if [[ "$GO" == "1" ]]; then
  export LEAP_PLACEMENT_GATE=1
  export LEAP_PLACEMENT_TARGET="$KIT/../training_source/project/real_world/placement/placement_target.json"
else
  unset LEAP_PLACEMENT_GATE LEAP_PLACEMENT_TARGET
fi

# station hints (read-only)
if [[ "$WHAT" != "plan" && "$WHAT" != "compare" ]]; then
  p=/dev/ttyUSB0; lt=/sys/bus/usb-serial/devices/ttyUSB0/latency_timer
  [[ -e "$p" ]] || echo "[demo] WARNING: $p not found - plug in the hand's USB adapter"
  [[ -e "$p" && ( ! -r "$p" || ! -w "$p" ) ]] && echo "[demo] run first: sudo chmod 666 $p"
  [[ -r "$lt" && "$(cat "$lt")" != "1" ]] && echo "[demo] run first: echo 1 | sudo tee $lt   (latency timer is $(cat "$lt") ms)"
fi

if [[ "$WHAT" == "compare" ]]; then
  [[ -f "$LEAP_TRIALS_CSV" ]] || { echo "[demo] no trials yet in $LEAP_TRIALS_CSV" >&2; exit 1; }
  OUT="${LEAP_TRIALS_CSV%.csv}_analysis"
  echo "[demo] comparison of $LEAP_TRIALS_CSV"
  [[ "$DRY" == "1" ]] && { echo "[demo] $KIT/leap.sh compare; analyse.py --trials $(basename "$LEAP_TRIALS_CSV") --out $OUT"; exit 0; }
  "$KIT/leap.sh" compare
  ( cd "$KIT/.." && uv run --no-project --with numpy --with matplotlib python \
      training_source/project/experiments/fast_fingers_2/hardware_current_scaling/scripts/analyse.py \
      --trials "$(basename "$LEAP_TRIALS_CSV")" --out "$OUT" | tail -n 25 )
  echo "[demo] tables: ${LEAP_TRIALS_CSV%.csv}_comparison.md and $OUT/results/summary.md; figure: $OUT/figures/current_scaling.png"
  exit 0
elif [[ "$WHAT" == "plan" ]]; then
  CMD=("$KIT/leap.sh" trial-plan)
else
  CMD=("$KIT/leap.sh" trial "$WHAT" -- --current-limit-ma "$LIMIT_MA")
fi
echo "[demo] current limit ${LIMIT_MA} mA (0.6 x 350) for this run only; GO check: $([[ $GO == 1 ]] && echo ON || echo off); trials file: $LEAP_TRIALS_CSV"
echo "[demo] ${CMD[*]}"
[[ "$DRY" == "1" ]] && exit 0
if [[ "$WHAT" != "plan" ]]; then
  if [[ "$GO" == "1" ]]; then
    echo "[demo] place the cube until the panel shows a green GO, press Enter, then type YES; hold it lightly until the fingers close"
  else
    echo "[demo] type YES, place the cube during the countdown (M on top, centre over the knuckle line), hold it until the fingers close"
  fi
fi
exec "${CMD[@]}"
