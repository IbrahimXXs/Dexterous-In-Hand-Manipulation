"""Live viewer motor/delay/contact model (simulation/mjlab_actuator.py). No hardware."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest

from policy.yaw_policy import ContinuousYawPolicy
from simulation.mjlab_actuator import JOINT_ORDER, LEVELS, PARAMS, LiveActuator, match_training_policy

ROOT = Path(__file__).resolve().parents[1]


def load():
    m = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "scene_right_mbzuai_cube.xml"))
    m.opt.timestep = 0.005
    return m, mujoco.MjData(m)


def cube_mass(m):
    return float(m.body_mass[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cube")])


def test_scene_has_the_real_cube_mass_and_original_level_restores_the_old_one():
    m, _ = load()
    assert cube_mass(m) == pytest.approx(0.085, abs=1e-6)
    LiveActuator(m, JOINT_ORDER, "original")
    assert cube_mass(m) == pytest.approx(0.280112, abs=1e-5)


@pytest.mark.parametrize("level", LEVELS)
def test_every_level_runs_and_keeps_finite_state(level):
    m, d = load()
    a = LiveActuator(m, JOINT_ORDER, level)
    a.reset(d, np.full(16, 0.3))
    a.command(np.full(16, 0.35), 10)
    for _ in range(20):
        a.apply(d)
        mujoco.mj_step(m, d)
    assert np.isfinite(d.qpos).all()


def test_delay_and_interpolation():
    p = json.loads(PARAMS.read_text())
    m, d = load()
    a = LiveActuator(m, JOINT_ORDER, "delay")
    a.reset(d, np.zeros(16))
    a.command(np.ones(16), 10)
    seen = []
    for _ in range(p["delay_steps"] + 10):
        a.apply(d)
        seen.append(float(d.ctrl[a._ctrl][0]))
    assert seen[: p["delay_steps"]] == [0.0] * p["delay_steps"]  # 50 ms later
    assert np.allclose(np.diff(seen[p["delay_steps"] - 1 :]), 0.1)  # ten equal sub-steps
    assert seen[-1] == pytest.approx(1.0)


def test_policy_uses_training_scaling_and_soft_limits():
    pol = ContinuousYawPolicy(ROOT / "checkpoint" / "policy_weights.npz")
    match_training_policy(pol)
    assert pol._eps == 1e-2
    assert pol.upper_limits[2] == pytest.approx(1.8255, abs=1e-3)  # if_pip soft limit
