#!/usr/bin/env python3
"""Real-twin Step 3 (PLAN.md section 5): does the grounded simulator predict the real hand?  (T2)  Also the Step 1
current-vs-effort diagnostic (added to results/gap.json).

    python experiments/real_twin/scripts/analyse_twin.py     # results/twin.{json,md}; gap.json "current_diagnostic"
"""

from __future__ import annotations

import json

import numpy as np
from scipy.stats import wasserstein_distance

import real_data as RD
from common import E, GUARD, NEAR_TRIP_RAD, PROJECT, SIM_JOINTS, boot_rng, load_module

T2_SEEDS = (9801, 9802)
NBOOT = 10000
SURV_T = (10.0, 20.0, 60.0)
MIN_HELD_S = 20.0
REAL_LABEL = {"C5": "C5s1", "C5s3": "C5s3"}


# ------------------------------------------------------------------ real side
def real_c5_runs() -> dict:
  out = {"C5s1": [], "C5s3": []}
  for r in RD.load_runs():
    if r["policy"] in REAL_LABEL:
      t = r["el"] - r["el"][0]
      tr = r["trial"]
      dropped = bool(tr and tr["dropped"] and tr["drop_time_s"] is not None)
      held_end = int(np.searchsorted(t, tr["drop_time_s"])) if dropped else r["T"]
      r["t"], r["held_end"], r["dropped"] = t, held_end, dropped
      r["run_s"] = r["T"] * 0.05
      out[REAL_LABEL[r["policy"]]].append(r)
  return out


def real_te(r: dict) -> np.ndarray:
  """|q_k - c_k-1| per joint for k in [10, held_end)."""
  k = np.arange(GUARD["from_step"], r["held_end"])
  k = k[k >= 1]
  return np.abs(r["q"][k] - r["c"][k - 1])


def real_summary(runs: list[dict]) -> dict:
  minutes = sum(r["run_s"] for r in runs) / 60
  stops = sum(r["guard_stop"] for r in runs)
  surv = {}
  for T in SURV_T:
    ok = [(r["run_s"] >= T - 1e-6) and not (r["dropped"] and r["trial"]["drop_time_s"] < T) for r in runs]
    surv[f"{T:g}s"] = float(np.mean(ok))
  mirrored, near, near_exp = 0, 0, 0.0
  for r in runs:
    te = np.max(np.abs(r["q"][1:] - r["c"][:-1]), axis=1)  # index k-1 for step k
    ks = np.arange(1, r["T"])
    trk = (te > GUARD["tracking_rad"]) & (ks >= GUARD["from_step"])
    vel = np.max(np.abs(r["qd"]), axis=1)[1:] > GUARD["velocity_rad_s"]
    cs = np.max(np.abs(np.diff(r["c"], axis=0)), axis=1) > GUARD["command_step_rad"]
    mirrored += int(bool((trk | vel | cs).any()))
    nt = (te >= NEAR_TRIP_RAD) & (ks >= GUARD["from_step"])
    if nt.any():
      near += 1
      near_exp += (int(np.argmax(nt)) + 1) * 0.05 / 60
    else:
      near_exp += r["run_s"] / 60
  return {"attempts": len(runs), "minutes": minutes, "guard_stops": int(stops), "guard_stops_per_min": stops / minutes,
          "mirrored_guard_runs": mirrored, "near_trip_runs": near, "near_trip_per_min": near / near_exp, "survival": surv}


# ------------------------------------------------------------------ simulator side
def sim_item(sim: str, pol: str, seed: int, prefix: str = "t2", cond: str = "K") -> dict:
  d = np.load(E / "data" / "eval" / f"{prefix}_{sim}_{cond}_{pol}_s{seed}.npz")
  return {k: d[k] for k in d.files}


def alive_bounds(tr: dict) -> np.ndarray:
  T = int(tr["T"])
  e = tr["end_step"]
  return np.where(e < 0, T, e)  # steps t < t_end are inside the first episode (t_end itself is post-reset)


def sim_te_samples(tr: dict, max_per_joint: int = 400000, rng=None) -> np.ndarray:
  te = tr["te"].astype(np.float32)  # (T, n, 16), index t = |q_t+1 - c_t| = the kit's step k = t+1
  T, n, _ = te.shape
  tend = alive_bounds(tr)
  t = np.arange(T)[:, None]
  m = (t >= GUARD["from_step"] - 1) & (t < tend[None, :])
  x = te[m]  # (M, 16)
  if rng is not None and len(x) > max_per_joint:
    x = x[rng.choice(len(x), max_per_joint, replace=False)]
  return x


def sim_events(tr: dict, near: bool = False) -> tuple[np.ndarray, np.ndarray]:
  """Per environment: event flag and exposure minutes (to the first event, the end of the first episode or 60 s)."""
  te = tr["te"].astype(np.float32).max(-1)  # (T, n)
  T, n = te.shape
  t = np.arange(T)[:, None]
  if near:
    ev = (te >= NEAR_TRIP_RAD) & (t >= GUARD["from_step"] - 1)
  else:
    ev = ((te > GUARD["tracking_rad"]) & (t >= GUARD["from_step"] - 1)) | (tr["qdmax"].astype(np.float32) > GUARD["velocity_rad_s"]) | \
         (tr["cmdstep"].astype(np.float32) > GUARD["command_step_rad"] + 1e-6)
  tend = alive_bounds(tr)
  ev &= t < tend[None, :]
  has = ev.any(0)
  first = np.where(has, np.argmax(ev, 0) + 1, tend)
  return has.astype(float), first * float(tr["dt"]) / 60.0


def rate_ci(parts: list[tuple[np.ndarray, np.ndarray]], rng) -> tuple[float, list[float], np.ndarray]:
  ev = np.concatenate([p[0] for p in parts])
  ex = np.concatenate([p[1] for p in parts])
  r0 = ev.sum() / ex.sum()
  bs = np.empty(NBOOT)
  for i in range(NBOOT):
    j = np.concatenate([o + rng.integers(0, len(p[0]), len(p[0])) for o, p in zip(np.cumsum([0] + [len(p[0]) for p in parts[:-1]]), parts)])
    bs[i] = ev[j].sum() / ex[j].sum()
  return float(r0), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], bs


def sim_survival(tr: dict) -> dict:
  s = alive_bounds(tr) * float(tr["dt"])
  return {f"{T:g}s": (s >= T - 1e-6).astype(float) for T in SURV_T}


def gait(tr: dict, PT, V1, G) -> dict:
  pe = PT.per_env(tr, V1, G)
  g = [x for x in pe["gait"] if x["held_s"] >= MIN_HELD_S and x["status"] == "ok"]
  return {"n_envs_held_20s": len(g), "qturns_per_cycle": float(sum(x["qturns"] for x in g) / sum(x["cycles"] for x in g)) if g else float("nan"),
          "rhythm_hz_median": float(np.median([x["rhythm_hz"] for x in g])) if g else float("nan")}


def util_quantiles(hist: np.ndarray) -> dict:
  """Per joint median / p95 / share >= 0.98 of the utilisation histogram (1000 bins on [0, 1))."""
  h = hist.reshape(16, 1000)
  out = {"median": [], "p95": [], "share_ge_098": []}
  for j in range(16):
    c = np.cumsum(h[j]) / max(h[j].sum(), 1)
    out["median"].append(float((np.searchsorted(c, 0.5) + 0.5) / 1000))
    out["p95"].append(float((np.searchsorted(c, 0.95) + 0.5) / 1000))
    out["share_ge_098"].append(float(h[j, 980:].sum() / max(h[j].sum(), 1)))
  return out


def main() -> None:
  V2 = load_module("c5_hw_v2_eval_items", PROJECT / "experiments" / "c5_hw_v2" / "scripts" / "eval_items.py")
  V1 = V2.V1
  G = load_module("gait", PROJECT / "experiments" / "gait_efficiency" / "scripts" / "gait.py")
  PT = load_module("pt_student_eval_items", PROJECT / "experiments" / "pt_student" / "scripts" / "eval_items.py")
  real = real_c5_runs()
  gait_real = json.loads((PROJECT / "experiments" / "gait_efficiency" / "results" / "real_hand.json").read_text())
  out = {"label": "PRE-REGISTERED T2 (PLAN.md section 5); simulation + offline logs; f_real and g_sim one fitting seed; "
                  "f_real's training split contains the 20 and 24 Nov C5 runs", "real": {}, "sim": {}, "w1": {}, "criteria": {}}
  for s, runs in real.items():
    out["real"][s] = real_summary(runs)
  try:
    gv = gait_real["variants"]["held"]["policies"]
    out["real_gait_held"] = {s: {"qturns_per_cycle": gv[s]["qturns_per_cycle"], "rhythm_hz_median": gv[s]["rhythm_hz_median"]} for s in ("C5s1", "C5s3")}
  except KeyError:
    out["real_gait_held"] = {"C5s3": {"qturns_per_cycle": 1.08, "rhythm_hz_median": 0.30}, "C5s1": {"qturns_per_cycle": 0.73, "rhythm_hz_median": 0.34},
                             "note": "from gait_efficiency/results/real_hand.md (held variant)"}
  real_te_all = {s: np.concatenate([real_te(r) for r in runs]) for s, runs in real.items()}
  real_te_test = np.concatenate([real_te(r) for r in real["C5s3"] if r["session"] == "20261125"])
  sims = ("old", "grounded")
  te_s = {}
  for sim in sims:
    for pol in ("C5s1", "C5s2", "C5s3"):
      trs = [sim_item(sim, pol, s) for s in T2_SEEDS]
      cell = {}
      ev = [sim_events(tr) for tr in trs]
      cell["guard_like_per_min"], cell["guard_like_per_min_ci95"], bs = rate_ci(ev, boot_rng("T2", sim, pol, "guard"))
      cell["guard_like_envs"] = int(sum(e[0].sum() for e in ev))
      nt = [sim_events(tr, near=True) for tr in trs]
      cell["near_trip_per_min"], cell["near_trip_per_min_ci95"], bsn = rate_ci(nt, boot_rng("T2", sim, pol, "near"))
      cell["_bs"], cell["_bsn"] = bs, bsn
      sv = [sim_survival(tr) for tr in trs]
      cell["survival"] = {k: float(np.mean(np.concatenate([x[k] for x in sv]))) for k in sv[0]}
      gs = [gait(tr, PT, V1, G) for tr in trs]
      n = sum(g["n_envs_held_20s"] for g in gs)
      cell["gait"] = {"n_envs_held_20s": n, "qturns_per_cycle": float(np.mean([g["qturns_per_cycle"] for g in gs])),
                      "rhythm_hz_median": float(np.mean([g["rhythm_hz_median"] for g in gs]))}
      cell["util"] = util_quantiles(sum(tr["h1200_hist"] for tr in trs))
      items = [json.loads((E / "results" / "items" / f"t2_{sim}_K_{pol}_s{s}.json").read_text()) for s in T2_SEEDS]
      if sim == "grounded":
        gst = [x["grounding"] for x in items]
        cell["grounding"] = {k: float(np.mean([g[k] for g in gst])) for k in ("outside_step_band_share", "clipped_share", "grounding_error_mean_rad")}
      out["sim"][f"{sim}/{pol}"] = cell
      te_s[(sim, pol)] = np.concatenate([sim_te_samples(tr, rng=boot_rng("W1", sim, pol, tr_i)) for tr_i, tr in enumerate(trs)])
  # (a) W1 per joint
  for sim in sims:
    per = {}
    for j, name in enumerate(SIM_JOINTS):
      w = [wasserstein_distance(real_te_all[s][:, j], te_s[(sim, s)][:, j]) for s in ("C5s1", "C5s3")]
      per[name] = {"C5s1": w[0], "C5s3": w[1], "mean": float(np.mean(w)),
                   "test_25nov_C5s3": float(wasserstein_distance(real_te_test[:, j], te_s[(sim, "C5s3")][:, j]))}
    out["w1"][sim] = per
  # tracking-error quantiles per finger (seeds 1 and 3 pooled), for the figure
  qs = np.linspace(0, 100, 101)
  out["tracking_quantiles"] = {"percentiles": qs.tolist()}
  for f, fn in enumerate(("index", "middle", "ring", "thumb")):
    cols = slice(4 * f, 4 * f + 4)
    out["tracking_quantiles"][fn] = {
        "real": np.percentile(np.concatenate([real_te_all[s][:, cols].ravel() for s in ("C5s1", "C5s3")]), qs).tolist(),
        **{sim: np.percentile(np.concatenate([te_s[(sim, s)][:, cols].ravel() for s in ("C5s1", "C5s3")]), qs).tolist() for sim in sims}}
  closer = [j for j in SIM_JOINTS if out["w1"]["grounded"][j]["mean"] < out["w1"]["old"][j]["mean"]]
  closer_test = [j for j in SIM_JOINTS if out["w1"]["grounded"][j]["test_25nov_C5s3"] < out["w1"]["old"][j]["test_25nov_C5s3"]]
  g1, g3 = out["sim"]["grounded/C5s1"], out["sim"]["grounded/C5s3"]
  diff_bs = g1["_bs"] - g3["_bs"]
  diff = g1["guard_like_per_min"] - g3["guard_like_per_min"]
  diff_ci = [float(np.percentile(diff_bs, 2.5)), float(np.percentile(diff_bs, 97.5))]
  nd_bs = g1["_bsn"] - g3["_bsn"]
  out["criteria"] = {
      "a_joints_closer": len(closer), "a_joints_closer_list": closer, "a_pass": bool(len(closer) >= 12),
      "a_joints_closer_25nov_only": len(closer_test),
      "c_grounded_s1_minus_s3_per_min": diff, "c_ci95": diff_ci, "c_pass": bool(diff > 0 and diff_ci[0] > 0),
      "near_trip_grounded_s1_minus_s3_per_min": g1["near_trip_per_min"] - g3["near_trip_per_min"],
      "near_trip_ci95": [float(np.percentile(nd_bs, 2.5)), float(np.percentile(nd_bs, 97.5))]}
  out["criteria"]["T2_pass"] = bool(out["criteria"]["a_pass"] and out["criteria"]["c_pass"])
  for c in out["sim"].values():
    c.pop("_bs"), c.pop("_bsn")
  # diagnostic: real current / 350 mA vs simulated utilisation, old simulator, K
  diag = {"label": "descriptive (PLAN.md section 3 diagnostic)", "real": {}, "sim_old": {}}
  for s, runs in real.items():
    u = np.concatenate([np.abs(r["cur"][GUARD["from_step"]:r["held_end"]]) / 350.0 for r in runs])
    diag["real"][s] = {"median": np.median(u, 0).tolist(), "p95": np.percentile(u, 95, 0).tolist(), "share_ge_098": (u >= 0.98).mean(0).tolist()}
    diag["sim_old"][s] = out["sim"][f"old/{s}"]["util"]
  out["current_diagnostic"] = diag
  (E / "results" / "twin.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
  gap = json.loads((E / "results" / "gap.json").read_text()) if (E / "results" / "gap.json").exists() else {}
  gap["current_diagnostic"] = {**diag, "md": diag_md(diag)}
  (E / "results" / "gap.json").write_text(json.dumps(gap, indent=1) + "\n")
  write_md(out)
  print((E / "results" / "twin.md").read_text())


def diag_md(d: dict) -> str:
  L = ["Real |current| / 350 mA (while held, from step 10) against the old simulator's actuator utilisation (|force| / effort limit, "
       "350 mA-equivalent) for the same policy at K. Median / 95th percentile / share ≥ 0.98.", "",
       "| Joint | Real C5s1 | Sim C5s1 | Real C5s3 | Sim C5s3 |", "|---|---|---|---|---|"]
  for j, name in enumerate(SIM_JOINTS):
    cells = []
    for s in ("C5s1", "C5s3"):
      for src in ("real", "sim_old"):
        x = d[src][s]
        cells.append(f"{x['median'][j]:.2f} / {x['p95'][j]:.2f} / {x['share_ge_098'][j]:.3f}")
    L.append(f"| {name} | " + " | ".join(cells) + " |")
  return "\n".join(L)


def write_md(o: dict) -> None:
  c = o["criteria"]
  L = ["# Real-twin Step 3 (T2): does the grounded simulator predict the real hand?", "",
       f"Generated by `scripts/analyse_twin.py`. **{o['label']}.** Setting K, 512 environments × 60 s per cell (seeds 9801 + 9802).", "",
       f"## (a) Tracking error |q_k − c_k−1| while held: Wasserstein-1 to the real hand (rad; mean of seeds 1 and 3)", "",
       "| Joint | Old simulator | Grounded simulator | Closer | Old, 25 Nov only (C5s3) | Grounded, 25 Nov only |", "|---|---|---|---|---|---|"]
  for j in SIM_JOINTS:
    a, b = o["w1"]["old"][j], o["w1"]["grounded"][j]
    L.append(f"| {j} | {a['mean']:.4f} | {b['mean']:.4f} | {'✓' if b['mean'] < a['mean'] else '✗'} | {a['test_25nov_C5s3']:.4f} | {b['test_25nov_C5s3']:.4f} |")
  L += ["", f"Grounded closer on **{c['a_joints_closer']} of 16** joints (needed ≥ 12): **{'✓' if c['a_pass'] else '✗'}**. "
        f"On the held-out 25 Nov runs alone: {c['a_joints_closer_25nov_only']} of 16.", "",
        "## (b) Gait, (c) guard-like events, (d) survival", "",
        "| | Quarter turns / cycle | Rhythm Hz | Guard-like events / min [95% CI] | Near trips / min [95% CI] (exploratory) | Survival 10 / 20 / 60 s |",
        "|---|---|---|---|---|---|"]
  for s in ("C5s1", "C5s3"):
    r, g = o["real"][s], o["real_gait_held"][s]
    sv = r["survival"]
    L.append(f"| **Real {s}** ({r['attempts']} attempts, {r['minutes']:.1f} min) | {g['qturns_per_cycle']:.2f} | {g['rhythm_hz_median']:.2f} | "
             f"guard stops {r['guard_stops_per_min']:.3f} ({r['guard_stops']}); mirrored guards fired in {r['mirrored_guard_runs']} runs | "
             f"{r['near_trip_per_min']:.3f} ({r['near_trip_runs']} runs) | {sv['10s']:.2f} / {sv['20s']:.2f} / {sv['60s']:.2f} |")
  for sim in ("old", "grounded"):
    for s in ("C5s1", "C5s2", "C5s3"):
      x = o["sim"][f"{sim}/{s}"]
      sv = x["survival"]
      L.append(f"| {sim} sim {s} | {x['gait']['qturns_per_cycle']:.2f} | {x['gait']['rhythm_hz_median']:.2f} | {x['guard_like_per_min']:.4f} "
               f"[{x['guard_like_per_min_ci95'][0]:.4f}, {x['guard_like_per_min_ci95'][1]:.4f}] ({x['guard_like_envs']} envs) | "
               f"{x['near_trip_per_min']:.3f} [{x['near_trip_per_min_ci95'][0]:.3f}, {x['near_trip_per_min_ci95'][1]:.3f}] | "
               f"{sv['10s']:.3f} / {sv['20s']:.3f} / {sv['60s']:.3f} |")
  L += ["", f"Guard-like events = the computable kit guards mirrored on the simulator traces (tracking error > 0.65 rad from step 10, |qd| > 8 rad/s, "
        "policy-command step > 0.05 rad). Current and temperature cannot be mirrored.", "",
        f"(c) Grounded simulator, seed 1 − seed 3: {c['c_grounded_s1_minus_s3_per_min']:.4f} per min [{c['c_ci95'][0]:.4f}, {c['c_ci95'][1]:.4f}]: "
        f"**{'✓' if c['c_pass'] else '✗'}** (needed > 0 with the CI above 0). Near trips (exploratory): "
        f"{c['near_trip_grounded_s1_minus_s3_per_min']:.3f} [{c['near_trip_ci95'][0]:.3f}, {c['near_trip_ci95'][1]:.3f}].", "",
        f"**T2: {'PASS' if c['T2_pass'] else 'FAIL'}.**", "", "## Grounding wrapper (grounded cells)", "",
        "| Policy | Setpoint steps outside ±1/24 rad | Setpoints clipped at a limit | Grounding error \\|q_k+1 − q*_k+1\\| (rad) |", "|---|---|---|---|"]
  for s in ("C5s1", "C5s2", "C5s3"):
    g = o["sim"][f"grounded/{s}"]["grounding"]
    L.append(f"| {s} | {100 * g['outside_step_band_share']:.1f}% | {100 * g['clipped_share']:.2f}% | {g['grounding_error_mean_rad']:.4f} |")
  (E / "results" / "twin.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
  main()
