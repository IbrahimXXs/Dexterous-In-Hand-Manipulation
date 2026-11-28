"""Real-twin, real-hand data (PLAN.md sections 0-1): the physical logs of 18, 20, 24 and 25 Nov in simulator joint
order, the gate, the run split, per-run trial outcomes and the sample builder shared with the simulator side.

    python experiments/real_twin/scripts/real_data.py     # writes results/real_data.{json,md} (index, gate, split)
"""

from __future__ import annotations

import csv
import glob
import json
import math
import os

import numpy as np

from common import DT_OK, E, LOGS, SESSIONS, SPLIT_SEED, TEST_SESSION, TRIAL_CSVS, kit_deploy, run_meta
from models import scalars, with_onehot


def trial_rows() -> dict:
  out = {}
  for sess, f in TRIAL_CSVS.items():
    for r in csv.DictReader(open(LOGS / f, newline="")):
      out[r["log"]] = {"session": sess, "trial": int(r["trial"]), "policy": r["policy"], "dropped": r["dropped"].strip() == "True",
                       "drop_time_s": float(r["drop_time_s"]) if r["drop_time_s"].strip() else None,
                       "intervened": r["intervened"].strip() == "True", "stop_reason_csv": r["stop_reason"], "notes": r["notes"]}
  return out


def load_runs() -> list[dict]:
  DD = kit_deploy()
  h2s = np.asarray(DD._HW_TO_SERVER)
  trials = trial_rows()
  runs = []
  for f in sorted(glob.glob(str(LOGS / "physical_*.npz"))):
    name = os.path.basename(f)
    sess = name[9:17]
    if sess not in SESSIONS:
      continue
    d = np.load(f, allow_pickle=False)
    m = run_meta(d)
    assert m.get("gain_profile") == "H1" and int(m.get("current_limit_ma")) == 350, (name, m)
    T = d["q_hw"].shape[0]
    stop = str(d["stop_reason"])
    guard = "guard" in stop or name == "physical_20261120_094641.npz"  # 09:46: pre-patch "error" = tracking-error trip (audit)
    runs.append({"log": name, "session": sess, "policy": os.path.basename(m["policy_dir"]), "T": T,
                 "q": d["q_hw"][:, h2s].astype(np.float64), "c": d["command_hw"][:, h2s].astype(np.float64),
                 "qd": d["qd_hw"][:, h2s].astype(np.float64), "cur": d["current_ma"][:, h2s].astype(np.float64),
                 "el": d["elapsed_s"].astype(np.float64), "te_logged": d["tracking_error_rad"].astype(np.float64),
                 "q_hw": d["q_hw"].astype(np.float64), "c_hw": d["command_hw"].astype(np.float64),
                 "stop_reason": stop, "guard_stop": bool(guard), "completed": bool(d["completed"]), "trial": trials.get(name)})
  return runs


def gate(runs: list[dict]) -> dict:
  worst = 0.0
  for r in runs:
    te = np.max(np.abs(r["q_hw"][1:] - r["c_hw"][:-1]), axis=1)
    worst = max(worst, float(np.max(np.abs(te - r["te_logged"][1:]))) if len(te) else 0.0)
  return {"max_abs_diff_rad": worst, "tolerance_rad": 1e-5, "passed": bool(worst <= 1e-5), "steps_checked": int(sum(r["T"] - 1 for r in runs))}


def split(runs: list[dict]) -> dict:
  rng = np.random.default_rng(SPLIT_SEED)
  out = {"test": [r["log"] for r in runs if r["session"] == TEST_SESSION], "train": [], "val": []}
  for sess in SESSIONS:
    if sess == TEST_SESSION:
      continue
    names = sorted(r["log"] for r in runs if r["session"] == sess)
    k = math.ceil(0.2 * len(names))
    val = set(np.asarray(names)[rng.choice(len(names), k, replace=False)].tolist())
    out["val"] += sorted(val)
    out["train"] += [n for n in names if n not in val]
  return out


def valid_starts(r: dict, H: int) -> tuple[np.ndarray, int]:
  """Steps k (3 <= k, k + H < T) whose intervals k-3 .. k+H all lie in DT_OK; also returns the count before timing."""
  T = r["T"]
  k = np.arange(3, T - H)
  if len(k) == 0:
    return k, 0
  dt = np.diff(r["el"])
  ok_dt = (dt >= DT_OK[0]) & (dt <= DT_OK[1])
  bad = np.concatenate([[0], np.cumsum(~ok_dt)])  # bad[i] = number of bad intervals among 0..i-1
  lo, hi = k - 3, k + H  # intervals lo .. hi-1
  good = (bad[hi] - bad[lo]) == 0
  return k[good], len(k)


def forward_samples(r: dict, H: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  k, _ = valid_starts(r, H)
  if len(k) == 0:
    return np.zeros((0, 23), np.float32), np.zeros(0, np.float32), k
  q, c = r["q"], r["c"]
  X = with_onehot(scalars(q, c, k, c[k] - q[k]))
  y = (q[k + 1] - q[k]).reshape(-1).astype(np.float32)
  return X, y, k


def main() -> None:
  runs = load_runs()
  g = gate(runs)
  sp = split(runs)
  tot, kept = 0, 0
  for r in runs:
    k, n = valid_starts(r, 1)
    tot, kept = tot + n, kept + len(k)
  idx = [{k: r[k] for k in ("log", "session", "policy", "T", "stop_reason", "guard_stop", "completed")} | {"trial": r["trial"]} for r in runs]
  out = {"label": "real-hand logs used by real_twin (PLAN.md sections 0-1)", "n_logs": len(runs),
         "per_session": {s: sum(r["session"] == s for r in runs) for s in SESSIONS}, "gate": g, "split": sp,
         "n_steps_total": int(sum(r["T"] for r in runs)),
         "timing": {"one_step_samples_before": int(tot), "kept": int(kept), "excluded_share": float(1 - kept / tot), "dt_ok_s": list(DT_OK)},
         "runs": idx}
  (E / "results").mkdir(exist_ok=True)
  (E / "results" / "real_data.json").write_text(json.dumps(out, indent=1) + "\n")
  L = ["# Real-twin: real-hand data", "", "Generated by `scripts/real_data.py`.", "",
       f"- Logs: {len(runs)} ({', '.join(f'{s}: {n}' for s, n in out['per_session'].items())}); {out['n_steps_total']} steps at 20 Hz.",
       f"- Gate (recomputed max_j |q_k − c_k−1| vs logged `tracking_error_rad`): max difference {g['max_abs_diff_rad']:.2e} rad over {g['steps_checked']} steps: "
       f"**{'PASSED' if g['passed'] else 'FAILED'}** (tolerance 1e-5).",
       f"- Split: {len(sp['train'])} training, {len(sp['val'])} validation (20% of runs per session, rng {SPLIT_SEED}), {len(sp['test'])} test (25 Nov).",
       f"- Timing exclusion (an interval outside {DT_OK[0]}–{DT_OK[1]} s in the sample window): {100 * out['timing']['excluded_share']:.1f}% of one-step samples.",
       "", "| Split | Logs |", "|---|---|"]
  for s in ("train", "val", "test"):
    L.append(f"| {s} | {', '.join(x[9:24] for x in sp[s])} |")
  (E / "results" / "real_data.md").write_text("\n".join(L) + "\n")
  print("\n".join(L[:7]))


if __name__ == "__main__":
  main()
