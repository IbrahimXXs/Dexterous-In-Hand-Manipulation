"""LEAP_Hand_RL_Deploy_Kit/demo_current06.sh: the hand bridge receives --current-limit-ma 210 as the LAST value
(overriding hand.env's 350 for that run only); guards unchanged; --go adds the placement target.  Stubbed sandbox,
no hardware (same stubs as test_leap_placement_gate.py)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import test_leap_placement_gate as T

ROOT = Path(__file__).resolve().parents[1]


def _run(tmp: Path, args: list[str], stdin: str):
  kit = T._sandbox(tmp, (ROOT / T.KIT_REL / "leap.sh").read_text())
  shutil.copy(ROOT / T.KIT_REL / "demo_current06.sh", kit / "demo_current06.sh")
  for pol in ("C5s3F", "M400"):  # dummy checkpoints (the bridge is a stub)
    (kit / "policies" / pol).mkdir(parents=True, exist_ok=True)
    (kit / "policies" / pol / "model.pt").write_bytes(b"x")
  (kit / "kit").mkdir(exist_ok=True)
  target = kit.parent / "training_source/project/real_world/placement"
  target.mkdir(parents=True)
  (target / "placement_target.json").write_text("{}")
  trace = tmp / "trace.txt"
  env = {k: v for k, v in os.environ.items() if not k.startswith("LEAP_")}
  env.update(TRACE=str(trace), REAL_PY=str(ROOT / ".venv/bin/python") if (ROOT / ".venv/bin/python").exists() else shutil.which("python3"),
             PATH=f"{tmp / 'bin'}:{env['PATH']}", LEAP_SKIP_SHADOW_CHECK="1", LEAP_VIEWER_PYTHON=str(tmp / "bin" / "viewer"))
  p = subprocess.run(["bash", str(kit / "demo_current06.sh"), *args], input=stdin, text=True, capture_output=True, env=env,
                     timeout=120, cwd=kit)
  return (trace.read_text().splitlines() if trace.exists() else []), p


def test_demo_passes_210_ma_last_and_keeps_guards(tmp_path):
  lines, p = _run(tmp_path, ["C5s3F"], "YES\n")
  assert p.returncode == 0, p.stderr[-2000:]
  bridge = [ln for ln in lines if "deploy_direct.py" in ln]
  assert len(bridge) == 1
  vals = re.findall(r"--current-limit-ma (\d+)", bridge[0])
  assert vals[-1] == "210" and vals[0] == "350"          # hand.env value first, the demo's override last (argparse: last wins)
  assert "--current-abort-ma 450" in bridge[0] and "--tracking-error-abort-rad 0.65" in bridge[0]
  assert "policies/C5s3F" in bridge[0]
  cam = [ln for ln in lines if " live " in ln]
  assert cam and "--placement-target" not in cam[0]       # GO off by default


def test_demo_go_adds_the_placement_check(tmp_path):
  lines, p = _run(tmp_path, ["--go", "M400"], "o\nYES\n")
  assert p.returncode == 0, p.stderr[-2000:]
  cam = [ln for ln in lines if " live " in ln]
  assert cam and "--placement-target" in cam[0]
  assert "OVERRIDE accepted" in p.stdout
