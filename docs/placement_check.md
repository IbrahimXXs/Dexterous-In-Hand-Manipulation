# Camera placement check, 27 Nov 2026: NOT VALIDATED, session run with placement by eye

**Status:** the check was built and a target was taught, but its validation failed (4 of 8 checks as expected, and the guided procedure itself was unreliable, below). The fallback rule fixed before the session (10 minutes into the hour) says to run with placement by eye.

**Operator decision, about 10:10:** run the session **with the GO gate anyway** (`LEAP_PLACEMENT_GATE=1`), as an advisory aid. Placement errors are logged at GO and at the policy start in `LEAP_Hand_RL_Deploy_Kit/logs/placement_20261127.csv`. Every attempt's notes should say "placement by camera check (not validated)".

**Change after the first hash, for frame rate only:**
- the tag is searched in a window around its last position;
- the check stops working 1 s after the policy start, so the 60-s run records at the full rate.

With it, the camera ran at 18.9 fps during placement, against 16.7 before the change.

## Target
- **Reference:** AprilTag 36h11, id 20, on the hand's backplate. The black-square side is 50.0 mm, as stated by the operator. It was not confirmed with calipers. Depth implies ~51 mm, and a constant scale error cancels in target-vs-current comparisons.
- **Target file:** `training_source/project/real_world/placement/placement_target.json`.
  - Taught about 09:56 from 60 frames with ≥ 2 cube faces visible and depth fused.
  - Spread: position SD ≤ 0.71 mm, rotation deviation median 0.26°.
  - M face up; yaw checked modulo 90°.
  - Face A is left out of the placement pose: its marker read about 4 mm off M and U.
- **Snapshot:** `placement/placement_target_snapshot.png`.
- **Superseded first teach** (one-face frames mixed in): `placement/superseded/0950_*`.

## Rule
GO requires all of the following, held for 0.5 s:
- the M face up;
- in-plane error ≤ 4 mm;
- |yaw| ≤ 10°;
- |dz| ≤ 5 mm;
- tilt ≤ 10°.

Measurement details:
- Only depth-fused poses are used.
- A gap of ≤ 0.2 s without a measurement does not break the hold; a failing measurement does.
- Noise rule: if the in-plane SD is > 1.3 mm, the tolerance becomes 3 × SD.

## Validation
Source: `placement/validation_20261127_095745.json` and `validation_log.jsonl`.

| step | expected | result | in-plane median | note |
|---|---|---|---|---|
| noise, 10 s still | — | in-plane SD **0.58 mm** → tolerance stays 4 mm | 0.28 mm | valid |
| re-place 1 | GO | GO | 0.88 mm | recorded 9 s after the noise step |
| re-place 2 | GO | GO | 0.77 mm | recorded **3 s** after re-place 1: probably not a real re-placement |
| re-place 3 | GO | GO | 0.76 mm | |
| re-place 4 | GO | **NO CUBE** | 0.46 mm | |
| re-place 5 | GO | GO | 2.03 mm | |
| +5 mm sideways | NOT YET | **GO** | 2.07 mm | same reading as the step before: the cube had not been moved yet |
| +5 mm forward | NOT YET | **GO** | 0.72 mm | not established whether the cube had been moved 5 mm |
| +15° yaw | NOT YET | **timeout** | — | |

**Why the procedure failed:** `placement-validate` treated ≥ 0.3 s without a measurement as "cube moved". Hands approaching the cube cause that, so steps were recorded before the operator acted. The offsets were therefore never properly tested.

**What did work:**
- the reference marker: seen in every frame, smoothed pose SD ≤ 0.1 mm and 0.01°;
- noise with the cube still: 0.58–0.81 mm in-plane;
- the target teach.

A defect found earlier (09:54) was fixed and logged in the target's history: single-marker PnP frames gave 6–65 mm errors, and only depth-fused frames are now used.

## Files hashed
`LEAP_Hand_RL_Deploy_Kit/logs/placement_check.sha256` covers this file, the target, the validation result and the placement code.
