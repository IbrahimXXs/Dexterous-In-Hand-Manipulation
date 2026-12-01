"""MJLab reference for ``simulation/live_gap.py``: model_400 in the course task from the same 20 start grasps (CPU).

Nominal physics (randomised quantities at the middle of their range, no observation noise or delay), and the same
counting rule as the live script: summed yaw increments until the cube falls.  Only the cube-fell termination is kept.

    cd training_source/project && uv run python scripts/live_gap_reference.py ../../docs/live_gap/results.json OUT.json
"""
import json
import math
import sys

import numpy as np
import torch

if not torch.cuda.is_available():
  _load = torch.load
  torch.load = lambda *a, **k: _load(*a, **{**k, "map_location": "cpu"})
from in_hand_rotation_mjlab.estimation.sim import _import_tasks

_import_tasks()
from in_hand_rotation_mjlab.grasp_rotation_v2.rollout import assigned_reset  # noqa: E402
from in_hand_rotation_mjlab.scratch_study.evaluation import load_study_policy  # noqa: E402
from in_hand_rotation_mjlab.scratch_study.geometry import yaw_increment  # noqa: E402
from in_hand_rotation_mjlab.tasks.hand_cube.mdp import events as ev_mod  # noqa: E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg  # noqa: E402

TASK = "Mjlab-Leap-Right-HandCube-MBZUAI-Rotate"
src, out = sys.argv[1], sys.argv[2]
dr = len(sys.argv) > 3 and sys.argv[3] == "dr"
g = json.load(open(src))["grasps"]
n = len(g)
cfg, agent = load_env_cfg(TASK), load_rl_cfg(TASK)
cfg.scene.num_envs, cfg.seed, cfg.curriculum = n, 12001, {}
cfg.episode_length_s = 40.0
print("terminations", list(cfg.terminations), "events", list(cfg.events))
for k in list(cfg.terminations):
  if k != "cube_fell":
    del cfg.terminations[k]
e = cfg.events["reset_from_grasp_cache"]
print({k: v for k, v in e.params.items() if k != "asset_cfg"})
e.func = assigned_reset
if not dr:
  for k in ("dr_cube_com", "dr_cube_mass", "dr_robot_link_masses", "dr_motor_friction", "dr_motor_damping", "dr_robot_pd_gains"):
    cfg.events.pop(k, None)
  mid = lambda r: ((r[0] + r[1]) / 2,) * 2  # noqa: E731
  cfg.events["dr_shared_contact_friction"].params["friction_range"] = mid(cfg.events["dr_shared_contact_friction"].params["friction_range"])
  cfg.events["dr_reflected_inertia"].params["ranges"] = mid(cfg.events["dr_reflected_inertia"].params["ranges"])
  cfg.events["dr_effort_limits"].params["effort_limit"] = mid(cfg.events["dr_effort_limits"].params["effort_limit"])
  cfg.events["dr_action_delay"].params["lag_range"] = (10, 10)
  cfg.observations["actor"].enable_corruption = False
  for t in cfg.observations["actor"].terms.values():
    for a in ("delay_min_lag", "delay_max_lag"):
      if hasattr(t, a):
        setattr(t, a, 0)
raw = ManagerBasedRlEnv(cfg=cfg, device="cpu")
raw._gr2_assignment = torch.as_tensor(g)
env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
actor = load_study_policy(env, agent, "../../checkpoint/model_400.pt", "cpu")
cube = raw.scene["cube"]
env.reset()
obs = env.get_observations()
q = cube.data.root_link_quat_w.clone()
yaw, alive, held = torch.zeros(n), torch.ones(n, dtype=torch.bool), torch.zeros(n)
qj = [raw.scene["robot"].data.joint_pos[0].numpy().copy()]
with torch.no_grad():
  for t in range(600):
    obs, _, d, _ = env.step(actor(obs))
    alive &= ~d.bool()
    w = cube.data.root_link_quat_w
    if t > 0:
      yaw += torch.where(alive, yaw_increment(w, q), 0.0)
    q = w.clone()
    held += alive * 0.05
    qj.append(raw.scene["robot"].data.joint_pos[0].numpy().copy())
T = (yaw / (2 * math.pi)).numpy()
json.dump({"task": TASK, "dr": dr, "grasps": g, "turns": T.tolist(), "held_s": held.tolist(), "dropped": (~alive).tolist()}, open(out, "w"), indent=1)
np.save(out.replace(".json", "_joints.npy"), np.array(qj))
print("RESULT dr", dr, "turns mean %.3f +- %.3f median %.3f dropped %d/%d; grasp312 %.3f" % (T.mean(), T.std(ddof=1), np.median(T), int((~alive).sum()), n, T[0]))
