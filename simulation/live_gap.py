#!/usr/bin/env python3
"""How much of the live-vs-MJLab gap does the motor, delay and contact model close?

Runs ``model_400`` in native MuJoCo (CPU) from 20 start grasps of the task's cache, 30 s each, at the five model
levels of ``simulation/mjlab_actuator.py``.  Rotation = summed yaw increments of the cube (z component of the relative
rotation vector), counted until the cube leaves the hand (height < 0.10 m) or the run ends.

    uv run python simulation/live_gap.py            # writes docs/live_gap/{results.json,table.md}
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from policy.yaw_policy import ContinuousYawPolicy  # noqa: E402
from simulation.mjlab_actuator import LEVELS, LiveActuator, match_training_policy  # noqa: E402
from simulation.run_yaw_rotation import CACHE, JOINTS, MODEL, WEIGHTS, joint_addresses  # noqa: E402


def yaw_increment(q: np.ndarray, p: np.ndarray) -> float:
    """z component of the rotation vector of q * p^-1 (wxyz)."""
    r, d, v = np.zeros(4), np.zeros(4), np.zeros(3)
    mujoco.mju_negQuat(r, p)
    mujoco.mju_mulQuat(d, q, r)
    if d[0] < 0:
        d = -d
    mujoco.mju_quat2Vel(v, d, 1.0)
    return float(v[2])


def run(level: str, grasp: int, duration_s: float = 30.0, trace: list | None = None) -> dict:
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    model.opt.timestep = 0.005
    data = mujoco.MjData(model)
    act = LiveActuator(model, JOINTS, level)
    policy = ContinuousYawPolicy(WEIGHTS)
    if level not in ("original", "mass"):
        match_training_policy(policy)
    qadr = joint_addresses(model)
    cq = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_joint")])
    c = np.load(CACHE)
    q0, target = c["joint_pos"][grasp].astype(np.float32), c["joint_pos_target"][grasp].astype(np.float32)
    policy.reset(q0)
    policy._prev_command = np.clip(target, policy.lower_limits, policy.upper_limits).copy()
    if level not in ("original", "mass"):
        policy._cmd_history[:] = policy._prev_command.reshape(1, -1)
    data.qpos[qadr] = q0
    data.qpos[cq:cq + 7] = c["cube_pose_rel"][grasp]
    act.reset(data, policy._prev_command)
    mujoco.mj_forward(model, data)
    prev, yaw, t = data.qpos[cq + 3:cq + 7].copy(), 0.0, 0.0
    for _ in range(round(duration_s * 20)):
        cmd, _, _ = policy.step(data.qpos[qadr])
        act.command(cmd, 10)
        for _ in range(10):
            act.apply(data)
            mujoco.mj_step(model, data)
        if trace is not None:
            trace.append(data.qpos[qadr].copy())
        if data.qpos[cq + 2] < 0.10:
            break
        q = data.qpos[cq + 3:cq + 7].copy()
        yaw += yaw_increment(q, prev)
        prev, t = q, data.time
    return {"level": level, "grasp": grasp, "turns": yaw / (2 * math.pi), "held_s": t, "dropped": bool(data.qpos[cq + 2] < 0.10)}


def joint_error(level: str, ref: np.ndarray, grasp: int, steps: int = 20) -> list[float]:
    """Mean |joint angle - MJLab| (rad) after each of the first control steps, same start."""
    trace: list = []
    run(level, grasp, steps * 0.05, trace)
    return [float(np.abs(np.asarray(q) - r).mean()) for q, r in zip(trace, ref[1:steps + 1])]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--starts", type=int, default=20)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "live_gap")
    a = ap.parse_args()
    n = np.load(CACHE)["joint_pos"].shape[0]
    grasps = [312] + [int(g) for g in np.random.default_rng(0).choice(np.setdiff1d(np.arange(n), [312]), a.starts - 1, replace=False)]
    rows = [run(lv, g) for lv in LEVELS for g in grasps]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(json.dumps({"grasps": grasps, "rows": rows}, indent=1) + "\n")
    ref_file, traj = ROOT / "docs" / "live_gap" / "mjlab_reference.json", ROOT / "docs" / "live_gap" / "mjlab_reference_joints.npy"
    ref = json.loads(ref_file.read_text()) if ref_file.exists() else None
    assert ref is None or ref["grasps"] == grasps
    label = {"original": "First live script", "mass": "+ real cube mass (0.085 kg, was 0.280 kg)", "motor": "+ motor model, observation scaling, command limits",
             "delay": "+ 50 ms delay and command interpolation", "mjlab": "+ MJLab contact and solver settings"}
    md = ["| Live model (native MuJoCo, CPU) | Turns in 30 s, mean ± s.d. | Cube dropped | MJLab ÷ live | Joint error after 0.5 s (rad) |", "|---|---|---|---|---|"]
    m_ref = float(np.mean(ref["turns"])) if ref else float("nan")
    for lv in LEVELS:
        r = [x for x in rows if x["level"] == lv]
        t = np.array([x["turns"] for x in r])
        err = joint_error(lv, np.load(traj), 312)[9] if traj.exists() else float("nan")
        md.append(f"| {label[lv]} | {t.mean():.2f} ± {t.std(ddof=1):.2f} | {sum(x['dropped'] for x in r)}/{len(r)} | {m_ref / t.mean():.1f}× | {err:.3f} |")
    if ref:
        t = np.array(ref["turns"])
        md.append(f"| **MJLab reference** (same policy, starts and rule) | {t.mean():.2f} ± {t.std(ddof=1):.2f} | {sum(ref['dropped'])}/{len(t)} | 1 | 0 |")
    (a.out / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
