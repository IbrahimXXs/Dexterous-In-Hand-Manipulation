"""Real-twin (experiments/real_twin/PLAN.md section 4): the grounding wrapper is the identity when f_real = f_sim and
g_sim is f_sim's exact inverse; feature layout; open-loop rollout; deterministic run split.  CPU only."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

SCRIPTS = Path(__file__).resolve().parents[1] / "experiments" / "real_twin" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import models as M  # noqa: E402
import twin as TW  # noqa: E402

A, B_, C_ = 0.6, 0.3, 0.1  # analytic forward model on relative inputs (no absolute-position term)


def f_analytic(x):  # x: (N, 23) = [q0, q0-q1, q1-q2, h1-q0, h2-q0, h3-q0, nxt, onehot]
  return A * x[:, 6] + B_ * x[:, 1] + C_ * x[:, 3]


def g_analytic(x):  # exact inverse of f_analytic: next - q0 such that f(...) = desired change x[:, 6]
  return (x[:, 6] - B_ * x[:, 1] - C_ * x[:, 3]) / A


def test_identity_when_forward_equals_sim_and_inverse_is_exact():
  g = torch.Generator().manual_seed(0)
  n = 64
  gr = TW.Grounder(f_analytic, g_analytic, "cpu")
  qh = torch.randn((n, 16, 3), generator=g) * 0.3
  ch = qh[..., :1] + torch.randn((n, 16, 3), generator=g) * 0.05
  sh = ch.clone()  # identity so far: every past sent setpoint equals the policy command (bias 0)
  c_k = qh[..., 0] + torch.randn((n, 16), generator=g) * 0.04
  lo, hi = torch.full((n, 16), -5.0), torch.full((n, 16), 5.0)
  s_k, q_star, clipped = gr.ground(qh, ch, sh, c_k, torch.zeros((n, 16)), lo, hi)
  assert torch.allclose(s_k, c_k, atol=1e-6)
  assert not bool(clipped.any())


def test_identity_holds_over_a_closed_loop_sequence():
  """Run the wrapper's history bookkeeping on a toy plant that obeys the analytic model: sent setpoints stay equal to
  the policy commands at every step."""
  g = torch.Generator().manual_seed(1)
  n = 8
  gr = TW.Grounder(f_analytic, g_analytic, "cpu")
  q = torch.zeros((n, 16))
  qh = torch.zeros((n, 16, 3))
  ch = torch.zeros((n, 16, 3))
  sh = torch.zeros((n, 16, 3))
  c = torch.zeros((n, 16))
  lo, hi = torch.full((n, 16), -5.0), torch.full((n, 16), 5.0)
  for _ in range(50):
    c = c + (torch.rand((n, 16), generator=g) * 2 - 1) / 24
    s, q_star, _ = gr.ground(qh, ch, sh, c, torch.zeros((n, 16)), lo, hi)
    assert torch.allclose(s, c, atol=1e-5)
    x = TW._features(qh[..., 0], qh[..., 1], qh[..., 2], sh[..., 0], sh[..., 1], sh[..., 2], s - qh[..., 0], gr.eye)
    q = qh[..., 0] + f_analytic(x).reshape(n, 16)  # toy plant = the sim model
    assert torch.allclose(q, q_star, atol=1e-5)
    qh = torch.cat([q.unsqueeze(-1), qh[..., :2]], -1)
    ch = torch.cat([c.unsqueeze(-1), ch[..., :2]], -1)
    sh = torch.cat([s.unsqueeze(-1), sh[..., :2]], -1)


def test_clip_to_limits_is_reported():
  gr = TW.Grounder(lambda x: x[:, 6] * 0 + 1.0, g_analytic, "cpu")  # forward predicts +1 rad: setpoint beyond the limit
  n = 2
  z = torch.zeros((n, 16, 3))
  s, _, clipped = gr.ground(z, z, z, torch.zeros((n, 16)), torch.zeros((n, 16)), torch.full((n, 16), -0.5), torch.full((n, 16), 0.5))
  assert bool(clipped.all()) and torch.allclose(s, torch.full((n, 16), 0.5))


def test_feature_layout_matches_numpy_builder():
  rng = np.random.default_rng(2)
  T = 20
  q, c = rng.normal(size=(T, 16)), rng.normal(size=(T, 16))
  k = np.array([3, 7, 15])
  X = M.with_onehot(M.scalars(q, c, k, c[k] - q[k]))
  eye = torch.eye(16)
  t = lambda a: torch.as_tensor(a, dtype=torch.float32)  # noqa: E731
  Xt = TW._features(t(q[k]), t(q[k - 1]), t(q[k - 2]), t(c[k - 1]), t(c[k - 2]), t(c[k - 3]), t(c[k] - q[k]), eye)
  assert np.allclose(X, Xt.numpy(), atol=1e-6)
  assert X.shape == (3 * 16, M.NX)


def test_open_loop_one_step_equals_direct_prediction():
  rng = np.random.default_rng(3)
  T = 30
  q, c = np.cumsum(rng.normal(size=(T, 16)) * 0.01, 0), np.cumsum(rng.normal(size=(T, 16)) * 0.01, 0)
  torch.manual_seed(0)
  m = M.JointModel(False).eval()
  k = np.arange(3, T - 10)
  p1 = M.open_loop(m, q, c, k, 1)[:, 0]
  d = M.predict(m, M.with_onehot(M.scalars(q, c, k, c[k] - q[k]))).reshape(len(k), 16)
  assert np.allclose(p1, q[k] + d, atol=1e-5)
  p10 = M.open_loop(m, q, c, k, 10)
  assert p10.shape == (len(k), 10, 16)


def test_per_finger_model_dispatches_by_joint():
  torch.manual_seed(0)
  m = M.JointModel(True).eval()
  x = torch.zeros((16, M.NX))
  x[torch.arange(16), 7 + torch.arange(16)] = 1.0
  x[:, 0] = 0.3
  out = m(x)
  for f in range(4):
    ref = m.nets[f](x[4 * f:4 * f + 4])
    assert torch.allclose(out[4 * f:4 * f + 4], ref)
