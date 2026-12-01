"""MJLab-like motor, delay and contact model for the light native-MuJoCo viewer (CPU, no MJLab needed).

Parameters come from ``models/mjlab_nominal_params.json`` (exported from the compiled MJLab task by
``training_source/project/scripts/export_live_model_params.py``).  Each level adds one part to the one before:

* ``original``  the first live script: cube 0.280 kg (its visual mesh added 0.195 kg), position actuators (kp 3, kv 0.01);
* ``mass``      + the real cube mass, 0.085 kg;
* ``motor``     + per-joint PD gains, torque limits, armature, damping and friction loss, and the training stack's
  observation scaling and command limits;
* ``delay``     + the 50 ms action delay and the 10-substep command interpolation;
* ``mjlab``     + MJLab's contact friction, contact softness and solver settings.
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

JOINT_ORDER = tuple(f"{f}_{j}" for f in ("if", "mf", "rf") for j in ("mcp", "rot", "pip", "dip")) + ("th_cmc", "th_axl", "th_mcp", "th_ipl")
PARAMS = Path(__file__).resolve().parents[1] / "models" / "mjlab_nominal_params.json"
LEVELS = ("original", "mass", "motor", "delay", "mjlab")
ORIGINAL_CUBE = (0.2801120, 1.5705e-4)  # mass (kg) and inertia (kg m^2) of the first portable scene


def match_training_policy(policy) -> None:
    """Use the training stack's observation scaling (std + 0.01) and command limits (soft joint limits)."""
    p = json.loads(PARAMS.read_text())
    lim = np.array([p["joints"][j]["command_limits"] for j in JOINT_ORDER], dtype=np.float32)
    policy._eps = 1e-2
    policy.lower_limits, policy.upper_limits = lim[:, 0].copy(), lim[:, 1].copy()


class LiveActuator:
    """Applies the chosen level to ``model`` and feeds delayed, interpolated commands to ``data.ctrl``."""

    def __init__(self, model: mujoco.MjModel, joints: tuple[str, ...], level: str = "mjlab"):
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")
        self.level, p = level, json.loads(PARAMS.read_text())
        rank = LEVELS.index(level)
        self.lag = p["delay_steps"] if rank >= 3 else 0
        self.interpolate = rank >= 3
        if rank == 0:
            b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
            model.body_mass[b], model.body_inertia[b] = ORIGINAL_CUBE[0], ORIGINAL_CUBE[1]
            mujoco.mj_setConst(model, mujoco.MjData(model))
        if rank >= 2:
            for a, j in enumerate(joints):
                q = p["joints"][j]
                dof = int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)])
                act = next(i for i in range(model.nu) if model.actuator_trnid[i, 0] == model.dof_jntid[dof])
                model.actuator_gainprm[act, 0] = q["kp"]
                model.actuator_biasprm[act, 1], model.actuator_biasprm[act, 2] = -q["kp"], -q["kd"]
                model.actuator_forcelimited[act] = 1
                model.actuator_forcerange[act] = (-q["effort_limit"], q["effort_limit"])
                model.dof_armature[dof], model.dof_damping[dof] = q["armature"], q["damping"]
                model.dof_frictionloss[dof] = q["frictionloss"]
        if rank >= 4:
            model.opt.impratio, model.opt.cone, model.opt.integrator = p["impratio"], p["cone"], p["integrator"]
            model.opt.iterations, model.opt.ls_iterations = p["iterations"], p["ls_iterations"]
            for name, g in p["geoms"].items():
                i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
                if i < 0:
                    continue
                model.geom_friction[i], model.geom_solref[i], model.geom_solimp[i] = g["friction"], g["solref"], g["solimp"]
                model.geom_condim[i], model.geom_priority[i] = g["condim"], g["priority"]
                model.geom_contype[i], model.geom_conaffinity[i] = g["contype"], g["conaffinity"]
        # ctrl order of the model -> policy joint order
        self._ctrl = np.array([next(i for i in range(model.nu) if model.actuator_trnid[i, 0] == mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_JOINT, j)) for j in joints])

    def reset(self, data: mujoco.MjData, target: np.ndarray) -> None:
        self._prev = self._target = np.asarray(target, dtype=np.float64).copy()
        # MJLab's delay buffer starts empty (zeros), so the first delayed commands are zero; reproduced here.
        self._queue = deque([np.zeros_like(self._target)] * self.lag + [self._target.copy()], maxlen=self.lag + 1)
        self._sub = self._n = 1
        data.ctrl[self._ctrl] = self._target

    def command(self, target: np.ndarray, substeps: int) -> None:
        """New policy target; it is reached over ``substeps`` physics steps when interpolation is on."""
        self._prev, self._target = self._target, np.asarray(target, dtype=np.float64).copy()
        self._sub, self._n = 0, substeps

    def apply(self, data: mujoco.MjData) -> None:
        """Call once before every ``mj_step``."""
        self._sub = min(self._sub + 1, self._n)
        f = self._sub / self._n if self.interpolate else 1.0
        self._queue.append(self._prev + f * (self._target - self._prev))
        data.ctrl[self._ctrl] = self._queue[0]
