#!/usr/bin/env python3
"""Fast-fingers 2, Step 4 (PLAN.md section 4; EXPLORATORY; offline only, CPU, no hand): does the kit's loader run the
Step-3 winner, on replayed real observations, fast enough?

Kit code used, unchanged and read only: LEAP_Hand_RL_Deploy_Kit/kit/policy_runtime.py (LeapPolicy) and
kit/deploy_direct.py (joint maps, limits, --limit-margin-rad default); dynamixel_sdk is stubbed for the import only
(real_twin ``common.kit_deploy``).  The winner is loaded straight from its training run folder
(``logs/rsl_rl/...``); **nothing is copied into the kit**.

1. Loader: ``LeapPolicy(<checkpoint>)`` loads; its ``describe()`` matches the kit's C5s3 folder on every interface field
   (observation terms, history, action mode, squash, delta range, rate, default pose).
2. Training equivalence: the kit's NumPy actor equals the RSL-RL training actor on 512 observations drawn around the
   training normaliser (max |raw action difference| <= 3e-5, as C5-HW-V2's build check).
3. Replay: every non-intervened real C5s1 / C5s3 run of 20, 24 and 25 Nov (seed_jury's ``load_runs``).  The executing
   policy's kit folder is replayed alongside (gate: it reproduces the logged raw action within 1e-4, so the observation
   pipeline is the one that ran).  The winner sees the same real observations (open loop: the logged positions and
   applied commands) and must give finite actions, executed steps <= 1/24 rad per joint (below the 0.05 rad command-step
   guard).  Descriptive: how often deploy_direct's limit clip (hardware limits minus the margin, applied by the bridge
   to every command) would act on its targets, against the executing policy on the same steps, and how far its
   commands are from the logged ones.
4. Latency: wall time of ``LeapPolicy.step`` per control step (CPU), against the 50 ms control period.

    python experiments/fast_fingers_2/scripts/kit_check.py [--policy C5s3-F]     # results/kit_check.{json,md}
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

E = Path(__file__).resolve().parents[1]
PROJECT = E.parents[1]
sys.path.insert(0, str(PROJECT / "experiments" / "real_twin" / "scripts"))
sys.path.insert(0, str(E / "scripts"))
from common import KIT, load_module, sha  # noqa: E402

INTERFACE = ("obs_normalizer", "obs_terms", "history_length", "action_mode", "action_squash", "cube_estimator", "delta_range_rad",
             "policy_hz", "default_joint_pos", "network")
GATE_TOL, EQUIV_TOL, STEP_TOL = 1e-4, 3e-5, 1e-6
PERIOD_MS = 50.0


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--policy", default=None, help="default: results/step3.json winner")
  a = ap.parse_args()
  pol_name = a.policy or json.loads((E / "results" / "step3.json").read_text())["winner"]
  if pol_name is None:
    raise SystemExit("no Step-3 winner: Step 4 is not run (PLAN.md section 4)")
  import torch
  from tensordict import TensorDict

  from common import kit_deploy

  DD = kit_deploy()
  from policy_runtime import LeapPolicy

  EV = load_module("ff2_eval", E / "scripts" / "eval_ff2.py")
  SJ = load_module("seed_jury_real_replay", PROJECT / "experiments" / "seed_jury" / "scripts" / "real_replay.py")
  B = load_module("hw_build_deploy", PROJECT / "experiments" / "hwlimit_ac" / "scripts" / "build_deploy.py")
  ck = Path(EV.checkpoint(pol_name))
  cand = LeapPolicy(ck)
  kit_c5s3 = LeapPolicy(KIT / "policies" / "C5s3")
  dc, dk = cand.describe(), kit_c5s3.describe()
  iface = {k: dc[k] == dk[k] for k in INTERFACE}

  # 2. kit NumPy actor vs RSL-RL training actor
  ref, sd = B.reference_actor(ck, "A")
  g = torch.Generator().manual_seed(7)
  obs = sd["obs_normalizer._mean"] + sd["obs_normalizer._std"] * torch.randn(512, 320, generator=g)
  with torch.no_grad():
    u_ref = ref(TensorDict({"actor": obs}, batch_size=[512])).numpy()
  u_kit = np.stack([cand.actor(o, None) for o in obs.numpy().astype(np.float32)])
  equiv = float(np.abs(u_kit - u_ref).max())

  # 3-4. replay real observations
  lower, upper = DD._HW_LIMIT_LO + SJ.margin(), DD._HW_LIMIT_HI - SJ.margin()
  lo_s, hi_s = DD._hw_to_server(lower), DD._hw_to_server(upper)
  execs = {"C5s1": LeapPolicy(KIT / "policies" / "C5"), "C5s3": kit_c5s3}
  runs = SJ.load_runs()
  gate_err, n_steps, nonfinite, max_step, clip_c, clip_e, lat_c, lat_e, dist = 0.0, 0, 0, 0.0, 0, 0, [], [], []
  per_run = {}
  for r in runs:
    ex = execs[r["seed"]]
    assert sha(Path(ex.checkpoint_path)) == r["csv_sha256"], r
    d = np.load(SJ.LOGS / r["log"], allow_pickle=False)
    q_hw, cmd_hw, raw_log = d["q_hw"], d["command_hw"], d["raw_action_server"]
    T = len(q_hw)
    cmd0 = DD._hw_to_server(cmd_hw[0])
    q_reset = (cmd0 - SJ.delta(raw_log[0], ex.spec)).astype(np.float32)
    at_lim = ((np.abs(cmd0 - ex.lower_limits) < 1e-6) | (np.abs(cmd0 - ex.upper_limits) < 1e-6)
              | (np.abs(cmd0 - lo_s) < 1e-6) | (np.abs(cmd0 - hi_s) < 1e-6))
    q_reset[at_lim] = DD._hw_to_server(q_hw[0])[at_lim]
    ex.reset(q_reset)
    cand.reset(q_reset)
    g_run = 0.0
    for k in range(T):
      q = DD._hw_to_server(q_hw[k])
      applied = q_reset if k == 0 else DD._hw_to_server(cmd_hw[k - 1])
      t0 = time.perf_counter()
      tgt_e, raw_e = ex.step(q, None, applied)
      t1 = time.perf_counter()
      tgt_c, raw_c = cand.step(q, None, applied)
      t2 = time.perf_counter()
      lat_e.append(1000 * (t1 - t0))
      lat_c.append(1000 * (t2 - t1))
      g_run = max(g_run, float(np.abs(raw_e - raw_log[k]).max()))
      nonfinite += int(not (np.isfinite(raw_c).all() and np.isfinite(tgt_c).all()))
      max_step = max(max_step, float(np.abs(tgt_c - applied).max()))
      hw = DD._server_to_hw(tgt_c)
      he = DD._server_to_hw(tgt_e)
      clip_c += int(((hw < lower - 1e-6) | (hw > upper + 1e-6)).any())
      clip_e += int(((he < lower - 1e-6) | (he > upper + 1e-6)).any())
      dist.append(float(np.linalg.norm(np.clip(hw, lower, upper) - cmd_hw[k])))
    gate_err = max(gate_err, g_run)
    n_steps += T
    per_run[f"{r['session']} t{r['trial']} ({r['seed']})"] = {"steps": T, "gate_raw_max_err": g_run}
  lat_c, lat_e = np.asarray(lat_c), np.asarray(lat_e)
  bound = 1.0 / 24.0
  res = {"label": "EXPLORATORY Step 4 (PLAN.md section 4): offline kit-loader check, CPU, no hand; nothing copied into the kit",
         "policy": pol_name, "checkpoint": str(ck.relative_to(PROJECT)), "checkpoint_sha256": sha(ck),
         "loader": {"loads": True, "describe": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in dc.items()},
                    "interface_matches_kit_C5s3": iface, "all_interface_fields_match": bool(all(iface.values()))},
         "training_equivalence": {"max_abs_raw_action_diff": equiv, "tolerance": EQUIV_TOL, "pass": bool(equiv <= EQUIV_TOL)},
         "replay": {"runs": len(runs), "steps": n_steps, "gate_raw_max_err": gate_err, "gate_tolerance": GATE_TOL, "gate_pass": bool(gate_err <= GATE_TOL),
                    "nonfinite_steps": nonfinite, "max_executed_step_rad": max_step, "step_bound_rad": bound,
                    "steps_pass": bool(max_step <= bound + STEP_TOL), "bridge_clip_step_share": clip_c / n_steps,
                    "bridge_clip_step_share_executing_policy": clip_e / n_steps,
                    "median_dist_to_logged_command_rad": float(np.median(dist)), "p95_dist_to_logged_command_rad": float(np.percentile(dist, 95)),
                    "per_run": per_run},
         "latency_ms": {"candidate": {"median": float(np.median(lat_c)), "p99": float(np.percentile(lat_c, 99)), "max": float(lat_c.max())},
                        "executing_kit_policy": {"median": float(np.median(lat_e)), "p99": float(np.percentile(lat_e, 99)), "max": float(lat_e.max())},
                        "control_period_ms": PERIOD_MS}}
  res["pass"] = bool(res["loader"]["all_interface_fields_match"] and res["training_equivalence"]["pass"] and res["replay"]["gate_pass"]
                     and nonfinite == 0 and res["replay"]["steps_pass"] and res["latency_ms"]["candidate"]["p99"] < PERIOD_MS)
  (E / "results" / "kit_check.json").write_text(json.dumps(res, indent=1) + "\n")
  R, L = res["replay"], res["latency_ms"]
  md = ["# Fast-fingers 2, Step 4: kit-loader check (EXPLORATORY, offline)", "",
        f"Generated by `scripts/kit_check.py`. Policy **{pol_name}** (`{res['checkpoint']}`, sha256 `{res['checkpoint_sha256'][:16]}…`), loaded by the kit's "
        "unchanged `policy_runtime.LeapPolicy` from its training folder; nothing was copied into the kit. CPU only; the hand was not used.", "",
        "| Check | Result |", "|---|---|",
        f"| Loads; interface fields equal to the kit's C5s3 folder ({', '.join(INTERFACE)}) | {'✓' if res['loader']['all_interface_fields_match'] else '✗ ' + str([k for k, v in iface.items() if not v])} |",
        f"| Kit NumPy actor = training actor (512 observations), max \\|Δraw action\\| ≤ {EQUIV_TOL:g} | {equiv:.1e} {'✓' if res['training_equivalence']['pass'] else '✗'} |",
        f"| Replay gate: the executing kit policy reproduces the logged raw action (≤ {GATE_TOL:g}), {R['runs']} real runs, {R['steps']} steps | {gate_err:.1e} {'✓' if R['gate_pass'] else '✗'} |",
        f"| Winner on the same real observations: non-finite steps | {nonfinite} {'✓' if nonfinite == 0 else '✗'} |",
        f"| Largest executed step (bound 1/24 = {bound:.4f} rad; command-step guard 0.05 rad) | {max_step:.4f} rad {'✓' if R['steps_pass'] else '✗'} |",
        f"| Latency of `LeapPolicy.step`, winner: median / p99 / max (control period {PERIOD_MS:.0f} ms) | {L['candidate']['median']:.2f} / {L['candidate']['p99']:.2f} / {L['candidate']['max']:.2f} ms "
        f"{'✓' if L['candidate']['p99'] < PERIOD_MS else '✗'} |",
        f"| Same, the executing kit policy (reference) | {L['executing_kit_policy']['median']:.2f} / {L['executing_kit_policy']['p99']:.2f} / {L['executing_kit_policy']['max']:.2f} ms |", "",
        f"**Overall: {'PASS' if res['pass'] else 'FAIL'}.** Descriptive: the winner's commands on the real observations are a median "
        f"{R['median_dist_to_logged_command_rad']:.3f} rad (p95 {R['p95_dist_to_logged_command_rad']:.3f}) from the logged ones (16-joint norm, open loop: "
        "the real hand did not respond to them). deploy_direct's limit clip would act on at least one joint in "
        f"{100 * R['bridge_clip_step_share']:.0f}% of the winner's steps, against {100 * R['bridge_clip_step_share_executing_policy']:.0f}% for the policy that ran "
        "(the bridge clips every command to the hardware limits minus the margin, so this is expected and not a criterion). This checks software only; it says nothing about how the winner would behave on the hand."]
  (E / "results" / "kit_check.md").write_text("\n".join(md) + "\n")
  print("\n".join(md))


if __name__ == "__main__":
  main()
