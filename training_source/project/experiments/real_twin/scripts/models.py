"""Real-twin joint models (PLAN.md section 2): forward f(history, next command) -> next position change, and the
inverse g(history, desired change) -> next setpoint (relative to the current position).

Per joint j at step k (positions q, commands c; c_k is written after q_k is read):
  forward  x = [q_k, q_k - q_k-1, q_k-1 - q_k-2, c_k-1 - q_k, c_k-2 - q_k, c_k-3 - q_k, c_k - q_k, one-hot(j)] -> q_k+1 - q_k
  inverse  x = [q_k, q_k - q_k-1, q_k-1 - q_k-2, s_k-1 - q_k, s_k-2 - q_k, s_k-3 - q_k, dq_desired, one-hot(j)] -> s_k - q_k
Both share one layout: the 7th scalar is the "next" quantity.  MLP 23 -> 128 -> 128 -> 1 (SiLU), standardised inputs and
output, Adam 1e-3, batch 4096, <= 60 epochs, early stopping on validation one-step MSE (patience 5), seed 1.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn

NJ = 16
NX = 7 + NJ


def scalars(q: np.ndarray, c: np.ndarray, k: np.ndarray, nxt: np.ndarray) -> np.ndarray:
  """q, c: (T, 16) trajectories; k: (M,) step indices (k >= 3); nxt: (M, 16) the 7th scalar (absolute next command or
  desired change, see ``layout``).  Returns (M, 16, 7)."""
  qk, q1, q2 = q[k], q[k - 1], q[k - 2]
  return np.stack([qk, qk - q1, q1 - q2, c[k - 1] - qk, c[k - 2] - qk, c[k - 3] - qk, nxt], axis=-1)


def with_onehot(s: np.ndarray, joints: np.ndarray | None = None) -> np.ndarray:
  """(M, J, 7) -> (M*J, 23), joint one-hot appended (joints = the joint indices of the J columns)."""
  M, J, _ = s.shape
  joints = np.arange(J) if joints is None else np.asarray(joints)
  oh = np.zeros((M, J, NJ), np.float32)
  oh[:, np.arange(J), joints] = 1.0
  return np.concatenate([s.astype(np.float32), oh], axis=-1).reshape(M * J, NX)


class MLP(nn.Module):
  def __init__(self, hidden: int = 128):
    super().__init__()
    self.net = nn.Sequential(nn.Linear(NX, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
    self.register_buffer("x_mu", torch.zeros(NX))
    self.register_buffer("x_sd", torch.ones(NX))
    self.register_buffer("y_mu", torch.zeros(1))
    self.register_buffer("y_sd", torch.ones(1))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return (self.net((x - self.x_mu) / self.x_sd) * self.y_sd + self.y_mu).squeeze(-1)


class JointModel(nn.Module):
  """Shared network (``per_finger=False``) or one network per finger, dispatched on the joint one-hot."""

  def __init__(self, per_finger: bool = False):
    super().__init__()
    self.per_finger = per_finger
    self.nets = nn.ModuleList([MLP() for _ in range(4 if per_finger else 1)])

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    if not self.per_finger:
      return self.nets[0](x)
    finger = torch.argmax(x[:, 7:], dim=1) // 4
    out = torch.empty(x.shape[0], device=x.device, dtype=x.dtype)
    for f, net in enumerate(self.nets):
      m = finger == f
      if bool(m.any()):
        out[m] = net(x[m])
    return out


def _fit_one(net: MLP, Xtr, ytr, Xva, yva, *, seed: int, max_epochs: int, patience: int, device: str, log=print, tag="") -> dict:
  g = torch.Generator().manual_seed(seed)
  net.x_mu.copy_(torch.as_tensor(Xtr.mean(0)))
  sd = Xtr.std(0)
  sd[sd < 1e-6] = 1.0
  net.x_sd.copy_(torch.as_tensor(sd))
  net.y_mu.fill_(float(ytr.mean()))
  net.y_sd.fill_(float(max(ytr.std(), 1e-6)))
  net.to(device)
  opt = torch.optim.Adam(net.parameters(), lr=1e-3)
  Xt, yt = torch.as_tensor(Xtr, device=device), torch.as_tensor(ytr, device=device)
  Xv, yv = torch.as_tensor(Xva, device=device), torch.as_tensor(yva, device=device)
  best, best_state, bad, hist = math.inf, None, 0, []
  n = Xt.shape[0]
  for ep in range(max_epochs):
    net.train()
    perm = torch.randperm(n, generator=g).to(device)
    for i in range(0, n, 4096):
      b = perm[i:i + 4096]
      loss = torch.mean(((net(Xt[b]) - yt[b]) / net.y_sd) ** 2)
      opt.zero_grad()
      loss.backward()
      opt.step()
    net.eval()
    with torch.no_grad():
      v = float(torch.cat([torch.square(net(Xv[i:i + 65536]) - yv[i:i + 65536]) for i in range(0, Xv.shape[0], 65536)]).mean())
    hist.append(v)
    if v < best - 1e-12:
      best, best_state, bad = v, copy.deepcopy(net.state_dict()), 0
    else:
      bad += 1
    if bad >= patience:
      break
  net.load_state_dict(best_state)
  log(f"  fit{tag}: {len(hist)} epochs, best val MSE {best:.3e} (n_train {n}, n_val {Xv.shape[0]})")
  return {"epochs": len(hist), "best_val_mse": best, "val_mse_curve": hist, "n_train": int(n), "n_val": int(Xv.shape[0])}


def fit(Xtr, ytr, Xva, yva, *, per_finger: bool = False, seed: int = 1, max_epochs: int = 60, patience: int = 5,
        device: str = "cpu", log=print) -> tuple[JointModel, dict]:
  torch.manual_seed(seed)
  model = JointModel(per_finger)
  info = {}
  if not per_finger:
    info["shared"] = _fit_one(model.nets[0], Xtr, ytr, Xva, yva, seed=seed, max_epochs=max_epochs, patience=patience, device=device, log=log)
  else:
    ftr, fva = np.argmax(Xtr[:, 7:], 1) // 4, np.argmax(Xva[:, 7:], 1) // 4
    for f in range(4):
      info[f"finger{f}"] = _fit_one(model.nets[f], Xtr[ftr == f], ytr[ftr == f], Xva[fva == f], yva[fva == f], seed=seed,
                                    max_epochs=max_epochs, patience=patience, device=device, log=log, tag=f" finger {f}")
  return model.cpu().eval(), info


@torch.no_grad()
def predict(model: JointModel, X: np.ndarray, device: str = "cpu") -> np.ndarray:
  model = model.to(device)
  out = [model(torch.as_tensor(X[i:i + 262144], device=device)).cpu().numpy() for i in range(0, X.shape[0], 262144)]
  return np.concatenate(out) if out else np.zeros(0, np.float32)


def open_loop(model: JointModel, q: np.ndarray, c: np.ndarray, k: np.ndarray, H: int, device: str = "cpu") -> np.ndarray:
  """Forward model rolled out H steps from each start k: real positions up to q_k, the model's own predictions after,
  real commands throughout.  Returns predicted positions (M, H, 16) for q_k+1 .. q_k+H."""
  M = len(k)
  hist = [q[k - 2].astype(np.float64), q[k - 1].astype(np.float64), q[k].astype(np.float64)]  # oldest -> newest
  out = np.zeros((M, H, NJ), np.float64)
  for h in range(H):
    q2, q1, q0 = hist
    kk = k + h
    s = np.stack([q0, q0 - q1, q1 - q2, c[kk - 1] - q0, c[kk - 2] - q0, c[kk - 3] - q0, c[kk] - q0], axis=-1)
    d = predict(model, with_onehot(s), device).reshape(M, NJ)
    qn = q0 + d
    out[:, h] = qn
    hist = [q1, q0, qn]
  return out


def save(model: JointModel, path, meta: dict) -> None:
  torch.save({"per_finger": model.per_finger, "state_dict": model.state_dict(), "meta": meta}, path)


def load(path, device: str = "cpu") -> JointModel:
  d = torch.load(path, map_location="cpu", weights_only=False)
  m = JointModel(d["per_finger"])
  m.load_state_dict(d["state_dict"])
  return m.to(device).eval()
