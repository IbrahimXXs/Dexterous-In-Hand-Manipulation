"""Real-twin: shared paths, constants and loaders (PLAN.md)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parents[1]
PROJECT = E.parents[1]
ROOT = PROJECT.parents[1]
KIT = ROOT / "LEAP_Hand_RL_Deploy_Kit"
LOGS = KIT / "logs"
DEPLOY = PROJECT / "experiments" / "grasp_rotation_v2" / "deploy" / "policies"
C5 = {"C5s1": ("C5_seed1/model_2400.pt", "2a932dfe37a5540d"), "C5s2": ("C5_seed2/model_1500.pt", "49579bdf1f598d8c"),
      "C5s3": ("C5_seed3/model_3000.pt", "c221af89199cdeab")}
KIT_POLICY = {"C5": "C5s1", "C5s3": "C5s3"}  # kit folder name -> seed label
SIM_JOINTS = ("if_mcp", "if_rot", "if_pip", "if_dip", "mf_mcp", "mf_rot", "mf_pip", "mf_dip",
              "rf_mcp", "rf_rot", "rf_pip", "rf_dip", "th_cmc", "th_axl", "th_mcp", "th_ipl")
FINGERS = ("index", "middle", "ring", "thumb")  # 4 contiguous joints each, in simulator order too
SESSIONS = ("20261118", "20261120", "20261124", "20261125")  # PLAN 0: logs that confirm H1 / 350 mA
TEST_SESSION = "20261125"
TRIAL_CSVS = {"20261120": "trials.csv", "20261124": "trials_20261124.csv", "20261125": "trials_20261125.csv"}
SPLIT_SEED = 20261129
DT_OK = (0.03, 0.075)  # s, PLAN 1
STEP_BAND = 1.0 / 24.0
GUARD = {"tracking_rad": 0.65, "velocity_rad_s": 8.0, "command_step_rad": 0.05, "from_step": 10}
NEAR_TRIP_RAD = 0.5  # exploratory (PLAN 5c)


def sha(p: Path) -> str:
  return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def c5_checkpoint(label: str) -> str:
  f, h = C5[label]
  p = DEPLOY / f
  assert sha(p).startswith(h), (label, p)
  return str(p)


def load_module(name: str, path: Path):
  spec = importlib.util.spec_from_file_location(name, path)
  mod = importlib.util.module_from_spec(spec)
  sys.modules[name] = mod
  spec.loader.exec_module(mod)
  return mod


def kit_deploy():
  """The kit's deploy_direct (joint maps, limits); dynamixel_sdk stubbed as in seed_jury/scripts/real_replay.py."""
  sys.path.insert(0, str(KIT / "kit"))
  if "dynamixel_sdk" not in sys.modules:
    stub = types.ModuleType("dynamixel_sdk")

    def _attr(name):  # bus classes resolve to ``object``; dunder lookups (e.g. torch's module scan) fail as for a real module
      if name.startswith("__"):
        raise AttributeError(name)
      return object

    stub.__getattr__ = _attr  # type: ignore[attr-defined]
    stub.__file__ = "<dynamixel_sdk import stub>"
    sys.modules["dynamixel_sdk"] = stub
  import deploy_direct as DD  # noqa: E402

  return DD


def run_meta(d) -> dict:
  return json.loads(str(d["run_meta_json"])) if "run_meta_json" in d.files else {}


def boot_rng(*key) -> np.random.Generator:
  """One bootstrap stream per (cell, purpose), base seed 20261129."""
  return np.random.default_rng([SPLIT_SEED, *(int.from_bytes(hashlib.sha256(str(k).encode()).digest()[:4], "little") for k in key)])
