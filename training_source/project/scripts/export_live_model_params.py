"""Export the MJLab task's nominal motor, delay, solver and contact parameters for the light live viewer.

Writes ``models/mjlab_nominal_params.json`` (read by ``simulation/run_yaw_rotation.py --actuator mjlab``).  Values are
the compiled model's own; randomised quantities use the middle of the task's randomisation range.

    cd training_source/project && uv run python scripts/export_live_model_params.py
"""
import json
from pathlib import Path

import mujoco

from in_hand_rotation_mjlab.estimation.sim import _import_tasks

_import_tasks()
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

TASK = "Mjlab-Leap-Right-HandCube-MBZUAI-Rotate"


def mid(r):
  return 0.5 * (float(r[0]) + float(r[1]))


cfg = load_env_cfg(TASK)
cfg.scene.num_envs, cfg.seed = 1, 1
acts = {}
for a in cfg.scene.entities["robot"].articulation.actuators:
  b = a.base_cfg
  (j,) = b.target_names_expr
  acts[j] = {"kp": float(b.stiffness), "kd": float(b.damping)}
ev = cfg.events
raw = ManagerBasedRlEnv(cfg=cfg, device="cpu")
m = raw.sim.mj_model
name = lambda t, i: mujoco.mj_id2name(m, t, i) or ""  # noqa: E731
for i in range(m.njnt):
  n = name(mujoco.mjtObj.mjOBJ_JOINT, i).split("/")[-1]
  if n in acts:
    d = m.jnt_dofadr[i]
    acts[n] |= {"damping": float(m.dof_damping[d]), "frictionloss": float(m.dof_frictionloss[d]),
                "armature": mid(ev["dr_reflected_inertia"].params["ranges"]), "effort_limit": mid(ev["dr_effort_limits"].params["effort_limit"])}
lim = raw.scene["robot"].data.soft_joint_pos_limits[0].cpu().numpy()
for n, i in zip(raw.scene["robot"].joint_names, range(16)):
  acts[n]["command_limits"] = [float(lim[i, 0]), float(lim[i, 1])]
mu = mid(ev["dr_shared_contact_friction"].params["friction_range"])
geoms = {}
for g in range(m.ngeom):
  if m.geom_contype[g] or m.geom_conaffinity[g]:
    geoms[name(mujoco.mjtObj.mjOBJ_GEOM, g).split("/")[-1]] = {
      "friction": [mu, *[float(x) for x in m.geom_friction[g][1:]]], "solref": m.geom_solref[g].tolist(),
      "solimp": m.geom_solimp[g].tolist(), "condim": int(m.geom_condim[g]), "priority": int(m.geom_priority[g]),
      "contype": int(m.geom_contype[g]), "conaffinity": int(m.geom_conaffinity[g])}
out = {"source": f"{TASK}, compiled nominal model; randomised values = middle of the task's range",
       "timestep": float(m.opt.timestep), "impratio": float(m.opt.impratio), "cone": int(m.opt.cone), "integrator": int(m.opt.integrator),
       "iterations": int(m.opt.iterations), "ls_iterations": int(m.opt.ls_iterations), "ccd_iterations": int(m.opt.ccd_iterations),
       "delay_steps": round(mid(ev["dr_action_delay"].params["lag_range"])), "interpolate_decimation": True, "joints": acts, "geoms": geoms}
p = Path(__file__).resolve().parents[3] / "models" / "mjlab_nominal_params.json"
p.write_text(json.dumps(out, indent=1) + "\n")
print(p, len(acts), "joints", len(geoms), "geoms; friction", mu, "delay", out["delay_steps"])
