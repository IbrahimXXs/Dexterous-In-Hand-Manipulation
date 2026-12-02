"""Follow the LEAP kit: notice when a hand run starts and ends, without touching the kit.

Every run of the kit (``./leap.sh run`` / ``trial``, ``demo_current06.sh next``, ``quick_test.sh``) is one
``python .../kit/deploy_direct.py --policy <dir> ... --log-file .../physical_<YYYYmmdd_HHMMSS>.npz``
process.  This module only *reads* /proc to see those processes; it never talks to the kit.

  physical run   --no-shadow, real port          recorded by default
  shadow pass    --shadow (torque off)           recorded only with include_shadow
  simulated run  --port SIMULATED                recorded only with include_sim
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import os
from pathlib import Path
import re

MARKER = "deploy_direct.py"


@dataclass
class KitRun:
  pid: int
  policy: str          # policy folder name, e.g. C5s3F
  kind: str            # physical | shadow | sim
  log_file: str | None
  stamp: str           # YYYYmmdd_HHMMSS (from the run log name, else when the process was first seen)
  argv: list

  @property
  def folder_name(self) -> str:
    base = f"{self.stamp}_{self.policy}"
    return base if self.kind == "physical" else f"{self.kind}_{base}"

  def describe(self) -> dict:
    return {"pid": self.pid, "policy": self.policy, "kind": self.kind, "log_file": self.log_file,
            "stamp": self.stamp, "cmdline": " ".join(self.argv)}


def _arg(argv: list, name: str) -> str | None:
  for i, a in enumerate(argv):
    if a == name and i + 1 < len(argv):
      return argv[i + 1]
    if a.startswith(name + "="):
      return a.split("=", 1)[1]
  return None


def parse(pid: int, argv: list) -> KitRun | None:
  if not any(a.endswith(MARKER) for a in argv):
    return None
  pol = _arg(argv, "--policy")
  policy = Path(pol.rstrip("/")).name if pol else "unknown"
  port = _arg(argv, "--port") or ""
  if port == "SIMULATED":
    kind = "sim"
  elif "--shadow" in argv:
    kind = "shadow"
  else:
    kind = "physical"
  log = _arg(argv, "--log-file")
  m = re.search(r"(\d{8}_\d{6})", Path(log).name) if log else None
  stamp = m.group(1) if m else dt.datetime.now().strftime("%Y%m%d_%H%M%S")
  return KitRun(pid, re.sub(r"[^\w.-]", "-", policy), kind, log, stamp, argv)


def list_kit_runs(proc: Path = Path("/proc")) -> list[KitRun]:
  out = []
  me = os.getpid()
  for d in proc.iterdir():
    if not d.name.isdigit() or int(d.name) == me:
      continue
    try:
      raw = (d / "cmdline").read_bytes()
    except OSError:
      continue
    if MARKER.encode() not in raw:
      continue
    argv = [a.decode(errors="replace") for a in raw.split(b"\0") if a]
    r = parse(int(d.name), argv)
    if r is not None:
      out.append(r)
  return sorted(out, key=lambda r: r.pid)


class KitWatcher:
  def __init__(self, include_shadow: bool = False, include_sim: bool = False):
    self.kinds = {"physical"} | ({"shadow"} if include_shadow else set()) | ({"sim"} if include_sim else set())
    self._seen_stamp: dict[int, str] = {}

  def runs(self) -> list[KitRun]:
    runs = [r for r in list_kit_runs() if r.kind in self.kinds]
    for r in runs:  # a run without a log name keeps the time it was first seen
      if r.log_file is None:
        r.stamp = self._seen_stamp.setdefault(r.pid, r.stamp)
    return runs
