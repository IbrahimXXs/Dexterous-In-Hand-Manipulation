"""leap.sh trial: with LEAP_PLACEMENT_GATE unset the commands are exactly those of the committed leap.sh;
with LEAP_PLACEMENT_GATE=1 the gate waits for Enter/override and writes the placement CSV.

Runs leap.sh in a sandbox copy of the kit.  Every program it would start is a stub that only logs its
arguments: the hand bridge (deploy_direct.py), the viewer, the camera (cube_vision.py) and uv.  No
hardware is touched.  The sandbox hand.env is a copy with LEAP_PORT pointed at a dummy file."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KIT_REL = "LEAP_Hand_RL_Deploy_Kit"

STUB_PY = r"""#!/usr/bin/env bash
# kit python stub: logs, emulates the few outputs leap.sh reads
echo "PY $*" >> "$TRACE"
case "$*" in
  *"trials.py next"*) echo C5s3 ;;
  "-") cat >/dev/null; echo deadbeefdeadbeef ;;
  *deploy_direct.py*)
    prev=""; for a in "$@"; do [[ "$prev" == "--log-file" ]] && : > "$a"; prev="$a"; done ;;
esac
exit 0
"""

STUB_VPY = r"""#!/usr/bin/env bash
# repo-venv python stub: the camera process waits for SIGINT; the placement gate runs for real
echo "VPY $*" >> "$TRACE"
if [[ "$*" == *"placement_gate.py"* ]]; then exec "$REAL_PY" "$@"; fi
if [[ "$1" == "-c" && "$*" == *" live "* ]]; then
  prev=""; for a in "$@"; do [[ "$prev" == "--out" ]] && out="$a"; prev="$a"; done
  mkdir -p "$out"; echo '{}' > "$out/device.intrinsics.json"
  trap 'exit 0' INT TERM
  while true; do sleep 0.1; done
fi
exit 0
"""

STUB_GENERIC = r"""#!/usr/bin/env bash
echo "$(basename "$0") $*" >> "$TRACE"
exit 0
"""


def _sandbox(tmp: Path, leap_text: str) -> Path:
  repo = tmp / "repo"
  kit = repo / KIT_REL
  (kit / "configs").mkdir(parents=True)
  (kit / "logs").mkdir()
  (kit / "monitors").mkdir()
  (kit / "policies" / "C5s3").mkdir(parents=True)
  (kit / "policies" / "C5s3" / "model.pt").write_bytes(b"x")
  (kit / "monitors" / "cube_estimator.npz").write_bytes(b"x")
  (kit / "monitors" / "force_estimator.npz").write_bytes(b"x")
  (kit / "leap.sh").write_text(leap_text)
  (kit / "leap.sh").chmod(0o755)
  env_text = (ROOT / KIT_REL / "configs" / "hand.env").read_text()
  port = tmp / "dummy_port"
  port.write_text("")
  env_text = re.sub(r"(?m)^LEAP_PORT=.*$", f"LEAP_PORT={port}", env_text)
  (kit / "configs" / "hand.env").write_text(env_text)
  bin_ = tmp / "bin"
  bin_.mkdir()
  for name, body in (("py", STUB_PY), ("uv", STUB_GENERIC), ("viewer", STUB_GENERIC)):
    (bin_ / name).write_text(body)
    (bin_ / name).chmod(0o755)
  (kit / ".python").write_text(str(bin_ / "py"))
  (repo / ".venv" / "bin").mkdir(parents=True)
  (repo / ".venv" / "bin" / "python").write_text(STUB_VPY)
  (repo / ".venv" / "bin" / "python").chmod(0o755)
  (repo / "scripts").mkdir()
  shutil.copy(ROOT / "scripts" / "placement_gate.py", repo / "scripts" / "placement_gate.py")
  return kit


def _run(tmp: Path, leap_text: str, extra_env: dict, stdin: str) -> tuple[list[str], subprocess.CompletedProcess]:
  kit = _sandbox(tmp, leap_text)
  trace = tmp / "trace.txt"
  env = {k: v for k, v in os.environ.items() if not k.startswith("LEAP_")}
  env.update(TRACE=str(trace), REAL_PY=str(ROOT / ".venv" / "bin" / "python") if (ROOT / ".venv/bin/python").exists()
             else shutil.which("python3"), PATH=f"{tmp / 'bin'}:{env['PATH']}", LEAP_SKIP_SHADOW_CHECK="1",
             LEAP_VIEWER_PYTHON=str(tmp / "bin" / "viewer"), LEAP_TRIAL_PLAN="final3",
             LEAP_TRIALS_CSV=str(kit / "logs" / "trials_test.csv"), LEAP_VISION_DASHBOARD_VIDEO="1", **extra_env)
  p = subprocess.run(["bash", str(kit / "leap.sh"), "trial", "next"], input=stdin, text=True, capture_output=True,
                     env=env, timeout=120, cwd=kit)
  lines = trace.read_text().splitlines() if trace.exists() else []
  norm = []
  for ln in lines:
    ln = ln.replace(str(tmp), "<TMP>")
    ln = re.sub(r"\d{8}_\d{6}", "<TS>", ln)
    ln = re.sub(r"/tmp/tmp\.\w+", "<MKTEMP>", ln)
    norm.append(ln)
  return sorted(norm), p   # background jobs may interleave: compare as a multiset


def _committed_leap() -> str:
  return subprocess.run(["git", "show", f"HEAD:{KIT_REL}/leap.sh"], cwd=ROOT, capture_output=True, text=True,
                        check=True).stdout


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize("vision", ["1", "0"])
def test_gate_unset_runs_the_same_commands_as_before(tmp_path, vision):
  old_text = _committed_leap()
  if "PLACEMENT_ARGS" in old_text:
    pytest.skip("HEAD already contains the gate; compare against the pre-gate commit instead")
  new_text = (ROOT / KIT_REL / "leap.sh").read_text()
  old, po = _run(tmp_path / "old", old_text, {"LEAP_USE_VISION": vision}, "YES\n")
  new, pn = _run(tmp_path / "new", new_text, {"LEAP_USE_VISION": vision}, "YES\n")
  assert po.returncode == pn.returncode == 0, (po.stderr[-2000:], pn.stderr[-2000:])
  assert any("deploy_direct.py" in ln for ln in new), new          # the run happened (stub)
  if vision == "1":
    assert any(" live " in ln for ln in new)                      # the camera was started (stub)
  assert old == new
  assert not any("placement" in ln for ln in new)


def test_gate_on_waits_and_logs(tmp_path):
  new_text = (ROOT / KIT_REL / "leap.sh").read_text()
  target = tmp_path / "target.json"
  target.write_text("{}")
  # first Enter: no camera status (stub camera writes none) -> not GO; then o + Enter overrides; then YES
  lines, p = _run(tmp_path / "gate", new_text, {"LEAP_USE_VISION": "1", "LEAP_PLACEMENT_GATE": "1",
                                               "LEAP_PLACEMENT_TARGET": str(target)}, "\no\nYES\n")
  assert p.returncode == 0, p.stderr[-2000:]
  assert "Place the cube; press Enter on GO (type o + Enter to override)" in p.stdout
  assert "not GO yet" in p.stdout and "OVERRIDE accepted" in p.stdout
  cam = [ln for ln in lines if " live " in ln]
  assert cam and "--placement-target" in cam[0]
  csvs = list((tmp_path / "gate" / "repo" / KIT_REL / "logs").glob("placement_*.csv"))
  assert len(csvs) == 1
  rows = csvs[0].read_text().splitlines()
  assert rows[0].startswith("time,NTR,policy,status_at_enter,dx,dy,dz,yaw,tilt,override,")
  assert ",1,C5s3,NO DATA," in rows[1] and rows[1].split(",")[9] == "y" and ",enter," in rows[1]
  assert ",policy_start," in rows[2] and ",NO DATA," in rows[2]
  # q aborts: nothing is run
  lines, p = _run(tmp_path / "abort", new_text, {"LEAP_USE_VISION": "1", "LEAP_PLACEMENT_GATE": "1",
                                                "LEAP_PLACEMENT_TARGET": str(target)}, "q\n")
  assert p.returncode != 0 and not any("deploy_direct.py" in ln for ln in lines)


def test_gate_refuses_an_overridden_vision_args(tmp_path):
  new_text = (ROOT / KIT_REL / "leap.sh").read_text()
  target = tmp_path / "target.json"
  target.write_text("{}")
  _, p = _run(tmp_path / "x", new_text, {"LEAP_USE_VISION": "1", "LEAP_PLACEMENT_GATE": "1",
                                         "LEAP_PLACEMENT_TARGET": str(target),
                                         "LEAP_VISION_ARGS": f" --placement-target {target}"}, "YES\n")
  assert p.returncode != 0 and "LEAP_VISION_ARGS has no --camera" in p.stderr
