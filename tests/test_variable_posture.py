"""Tests for MotionBrick variable_posture extraction, interpolation, and reward integration."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.data.extract_variable_posture import build_posture_table
from src.tasks.supermimic.config.morphology import robot_layout
from src.tasks.supermimic.config.task_cfg import MOTION_ANCHOR_INDEX, STEP_DT
from src.tasks.supermimic.config.velocity_cfg import VelocityConfig
from src.tasks.supermimic.mdp.variable_posture import VariablePostureTable
from src.tasks.supermimic.mdp.velocity import velocity_reward
from src.tasks.supermimic.rl.metric_schema import (
  classified_metrics,
  completed_episode_metrics,
)


def _synthetic_table():
  vx = torch.tensor([-1.0, 0.0, 1.0])
  vy = torch.tensor([-0.5, 0.5])
  wz = torch.tensor([-0.5, 0.0, 0.5])
  gx, gy, gz = torch.meshgrid(vx, vy, wz, indexing="ij")
  # Linear function of (vx, vy, wz) so trilinear interpolation is exact everywhere.
  q0 = 0.2 * gx - 0.1 * gy + 0.3 * gz
  q1 = -0.15 * gx + 0.25 * gy - 0.05 * gz
  q_mean = torch.stack((q0, q1), dim=-1)
  s0 = 0.1 + 0.05 * gx.abs()
  s1 = 0.02 + 0.02 * gy.abs()  # Intentionally below 0.05 to test min_std clamp.
  q_std = torch.stack((s0, s1), dim=-1)
  return VariablePostureTable((vx, vy, wz), q_mean, q_std, ["j0", "j1"])


class VariablePostureTests(unittest.TestCase):
  def test_trilinear_interpolation_exact_and_clamped(self):
    table = _synthetic_table()
    # Interior arbitrary point.
    cmd = torch.tensor([[0.25, 0.1, -0.2], [5.0, -5.0, 2.0]])
    mean, std = table.query(cmd, min_std=0.05)
    expected_q0 = 0.2 * 0.25 - 0.1 * 0.1 + 0.3 * (-0.2)
    expected_q1 = -0.15 * 0.25 + 0.25 * 0.1 - 0.05 * (-0.2)
    self.assertAlmostEqual(float(mean[0, 0]), expected_q0, places=5)
    self.assertAlmostEqual(float(mean[0, 1]), expected_q1, places=5)
    # Second command clamps to (1.0, -0.5, 0.5).
    clamped_mean, clamped_std = table.query(torch.tensor([[1.0, -0.5, 0.5]]), min_std=0.05)
    self.assertTrue(torch.allclose(mean[1], clamped_mean[0], atol=1e-6))
    self.assertTrue(torch.allclose(std[1], clamped_std[0], atol=1e-6))
    # min_std floor applied on j1.
    self.assertTrue((std >= 0.05 - 1e-7).all())

  def test_differentiable_in_q_and_command(self):
    table = _synthetic_table()
    q = torch.tensor([[0.1, -0.05]], requires_grad=True)
    cmd = torch.tensor([[0.3, 0.1, -0.1]], requires_grad=True)
    rew = table.reward(q, cmd, min_std=0.05)
    self.assertTrue(0.0 < float(rew.detach()) <= 1.0)
    rew.sum().backward()
    self.assertIsNotNone(q.grad)
    self.assertIsNotNone(cmd.grad)
    self.assertTrue(torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0)
    self.assertTrue(torch.isfinite(cmd.grad).all() and cmd.grad.abs().sum() > 0)

  def test_select_joints_and_roundtrip_save_load(self):
    table = _synthetic_table()
    reordered = table.select_joints(["j1", "j0"])
    self.assertEqual(reordered.joint_names, ["j1", "j0"])
    m0, _ = table.query(torch.tensor([[0.4, 0.0, 0.2]]))
    m1, _ = reordered.query(torch.tensor([[0.4, 0.0, 0.2]]))
    self.assertAlmostEqual(float(m0[0, 0]), float(m1[0, 1]), places=6)
    self.assertAlmostEqual(float(m0[0, 1]), float(m1[0, 0]), places=6)
    with self.assertRaises(ValueError):
      table.select_joints(["j0", "missing_joint"])
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp) / "table.pt"
      table.save(path)
      loaded = VariablePostureTable.load(path, joint_names=["j1"])
      self.assertEqual(loaded.joint_names, ["j1"])
      self.assertIn("source_sha256", loaded.metadata)

  def test_build_posture_table_fills_missing_cells_symmetrically(self):
    # 3x3x1 grid missing center (0, 0, 0); symmetric neighbors have mean 0.4, std 0.1.
    stats = {}
    for vx in (-0.2, 0.0, 0.2):
      for vy in (-0.2, 0.0, 0.2):
        if vx == 0.0 and vy == 0.0:
          continue
        q = np.array([[0.3, -0.2], [0.5, 0.0]], dtype=np.float64)
        stats[(vx, vy, 0.0)] = [q.sum(axis=0), np.square(q).sum(axis=0), len(q)]
    table = build_posture_table(["j0", "j1"], stats, {"source_kind": "test"})
    self.assertEqual(table.grid_shape, (3, 3, 1))
    self.assertEqual(table.metadata["observed_cells"], 8)
    self.assertEqual(table.metadata["filled_cells"], 1)
    self.assertFalse(bool(table.observed_mask[1, 1, 0]))
    mean, std = table.query(torch.tensor([[0.0, 0.0, 0.0]]), min_std=0.05)
    self.assertAlmostEqual(float(mean[0, 0]), 0.4, places=5)
    self.assertAlmostEqual(float(mean[0, 1]), -0.1, places=5)
    self.assertAlmostEqual(float(std[0, 0]), 0.1, places=5)

  def test_velocity_reward_and_metric_schema_integration(self):
    layout = robot_layout("g1_29dof")
    j = layout.num_joints
    state = torch.zeros(2, layout.state_dim, requires_grad=True)
    with torch.no_grad():
      state[:, 2] = 0.8
      state[:, 3] = 1.0
    bodies = {
      "body_quat_w": torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(
        2, MOTION_ANCHOR_INDEX + 1, 4
      ),
      "body_ang_vel_w": torch.zeros(2, MOTION_ANCHOR_INDEX + 1, 3),
    }
    command = torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    action = torch.zeros(2, j)
    prev_action = torch.zeros(2, j)
    limits = torch.stack((-torch.ones(j), torch.ones(j)), dim=-1)
    default_q = torch.zeros(j)
    axes = (
      torch.tensor([0.0, 1.0]),
      torch.tensor([0.0]),
      torch.tensor([0.0]),
    )
    q_mean = torch.zeros(2, 1, 1, j)
    q_mean[1] = 0.2  # non-zero target at vx=1.0
    q_std = torch.full((2, 1, 1, j), 0.1)
    table = VariablePostureTable(axes, q_mean, q_std, [f"j{i}" for i in range(j)])

    cfg_off = VelocityConfig(variable_posture_weight=0.0)
    r_off, m_off = velocity_reward(
      state, bodies, command, action, prev_action, limits, default_q, cfg_off,
      variable_posture=table,
    )
    self.assertNotIn("variable_posture", m_off)

    cfg_on = VelocityConfig(variable_posture_weight=1.0, variable_posture_min_std=0.05)
    r_on, m_on = velocity_reward(
      state, bodies, command, action, prev_action, limits, default_q, cfg_on,
      variable_posture=table,
    )
    self.assertIn("variable_posture", m_on)
    # At command=(0,0,0), q == q_mean == 0, so variable_posture == 1.0 * STEP_DT.
    self.assertAlmostEqual(float(m_on["variable_posture"][1]), STEP_DT, places=6)
    self.assertTrue(torch.allclose(r_on - r_off, m_on["variable_posture"], atol=1e-6))
    m_on["variable_posture"].sum().backward()
    self.assertIsNotNone(state.grad)
    self.assertTrue(state.grad[:, layout.q].abs().sum() > 0)

    # Metric schema classifies variable_posture cleanly.
    ep = completed_episode_metrics(
      {
        "velocity": {
          "count": 1,
          "terminated": 0,
          "time_out": 1,
          "motion_end": 0,
          "normalization_s": 10.0,
          "duration_s_sum": 10.0,
          "steps_sum": 500,
          "metric_sums": {"variable_posture": 8.0, "reward_per_step": 30.0},
          "metric_mean_sums": {"variable_posture": 0.016, "reward_per_step": 0.06},
        }
      }
    )
    self.assertAlmostEqual(ep["reward/velocity/variable_posture_per_second"], 0.8)
    # Legacy flat record without variable_posture still computes total_per_step.
    flat = {
      f"velocity/{k}": 0.01
      for k in (
        "linear_tracking",
        "yaw_tracking",
        "action_smoothness",
        "joint_limit",
        "torso_sideways",
        "torso_angular_velocity",
        "stand_still",
      )
    }
    self.assertIn("reward/velocity/total_per_step", classified_metrics(flat))


if __name__ == "__main__":
  unittest.main()
