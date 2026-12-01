"""LEAP_Hand_RL_Deploy_Kit/quick_test.sh: one powered run of a chosen policy at scale x 350 mA (passed last, so it
overrides hand.env for that run only), RUN_STEPS = seconds x 20, no camera, no trial record, and the run log deleted
afterwards (unless --keep-log).  Stubbed sandbox, no hardware (stubs from test_leap_placement_gate.py)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import test_leap_placement_gate as T

ROOT = Path(__file__).resolve().parents[1]


def _run(tmp: Path, args: list[str], stdin: str = "YES\n"):
  kit = T._sandbox(tmp, (ROOT / T.KIT_REL / "leap.sh").read_text())
  shutil.copy(ROOT / T.KIT_REL / "quick_test.sh", kit / "quick_test.sh")
  for pol in ("C5s3F", "M400"):
    (kit / "policies" / pol).mkdir(parents=True, exist_ok=True)
    (kit / "policies" / pol / "model.pt").write_bytes(b"x")
  trace = tmp / "trace.txt"
  env = {k: v for k, v in os.environ.items() if not k.startswith("LEAP_")}
  env.update(TRACE=str(trace), PATH=f"{tmp / 'bin'}:{env['PATH']}", LEAP_SKIP_SHADOW_CHECK="1", LEAP_USE_VISION="1")
  p = subprocess.run(["bash", str(kit / "quick_test.sh"), *args], input=stdin, text=True, capture_output=True, env=env,
                     timeout=120, cwd=kit)
  return kit, (trace.read_text().splitlines() if trace.exists() else []), p


def test_default_is_60s_at_210ma_no_camera_no_record_log_deleted(tmp_path):
  kit, lines, p = _run(tmp_path, ["C5s3F"])
  assert p.returncode == 0, p.stderr[-2000:]
  bridge = [ln for ln in lines if "deploy_direct.py" in ln]
  assert len(bridge) == 1 and "policies/C5s3F" in bridge[0]
  assert re.findall(r"--current-limit-ma (\d+)", bridge[0])[-1] == "210"
  assert "--max-steps 1200" in bridge[0] and "--no-shadow" in bridge[0]
  assert "--current-abort-ma 450" in bridge[0] and "--tracking-error-abort-rad 0.65" in bridge[0]
  assert "--live-udp" not in bridge[0]                                   # no viewer / camera telemetry
  assert not any("trials.py" in ln or " live " in ln or "cube_vision" in ln for ln in lines)
  assert not list((kit / "logs").glob("physical_*.npz"))                 # run log removed
  assert "deleted" in p.stdout


def test_scale_seconds_keep_log_and_limits(tmp_path):
  kit, lines, p = _run(tmp_path / "a", ["M400", "--scale", "0.8", "--seconds", "30", "--keep-log"])
  assert p.returncode == 0, p.stderr[-2000:]
  bridge = [ln for ln in lines if "deploy_direct.py" in ln][0]
  assert re.findall(r"--current-limit-ma (\d+)", bridge)[-1] == "280" and "--max-steps 600" in bridge
  assert len(list((kit / "logs").glob("physical_*.npz"))) == 1
  _, _, p = _run(tmp_path / "b", ["C5s3F", "--scale", "1.2"])
  assert p.returncode != 0 and "never raises" in p.stderr
  _, _, p = _run(tmp_path / "c", ["NoSuchPolicy"])
  assert p.returncode != 0 and "no policy" in p.stderr
