"""Tests for MotionBrick variable_posture extraction, interpolation, and reward integration."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.data.extract_variable_posture import (
  _clip_phase_posture_stats,
  build_posture_table,
  build_posture_table_from_measured,
)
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
  def test_grouped_posture_independent_scales_and_gradients(self):
    names = ["right_wrist_roll_joint", "waist_pitch_joint", "left_knee_joint"]
    axes = (torch.zeros(1),) * 3
    mean = torch.zeros(1, 1, 1, 4, 3)
    std = torch.full_like(mean, 0.01)
    std[..., 1] = 0.4
    table = VariablePostureTable(axes, mean, std, names).select_joints(names[::-1])
    q = torch.tensor([[0.1, 0.4, 10.0]], requires_grad=True)
    command = torch.zeros(1, 3)
    phase = torch.tensor([0.125])
    scores = table.grouped_rewards(q, command, VelocityConfig(), phase)
    self.assertAlmostEqual(scores["variable_posture_lower"].item(), 0.5 / np.e)
    self.assertAlmostEqual(scores["variable_posture_waist"].item(), 0.2 / np.e)
    self.assertEqual(scores["variable_posture_arms"].item(), 0.0)
    sum(scores.values()).backward()
    self.assertTrue((q.grad[0, :2] < 0).all())
    cfg = VelocityConfig(
      variable_posture_lower_weight=0.0,
      variable_posture_waist_weight=0.0,
      variable_posture_arms_min_std=0.2,
      variable_posture_arms_weight=1.5,
    )
    scores = table.grouped_rewards(torch.full_like(q, 0.2), command, cfg, phase)
    self.assertEqual(set(scores), {"variable_posture_arms"})
    self.assertAlmostEqual(scores["variable_posture_arms"].item(), 1.5 / np.e)
    with self.assertRaises(ValueError):
      VelocityConfig(variable_posture_arms_min_std=0)
    with self.assertRaises(ValueError):
      VelocityConfig(variable_posture_lower_weight=-1)

  def test_upper_min_overrides_global_floor_after_joint_selection(self):
    names = [
      "waist_pitch_joint",
      "left_shoulder_pitch_joint",
      "right_elbow_joint",
      "waist_roll_joint",
      "waist_yaw_joint",
      "right_wrist_roll_joint",
      "left_knee_joint",
    ]
    axes = (torch.arange(2.0),) * 3
    q = torch.zeros(2, 2, 2, len(names))
    std = torch.full_like(q, 0.01)
    std[..., 0] = 0.4
    std[..., 1] = 0.08
    table = VariablePostureTable(axes, q, std, names).select_joints(names[::-1])
    command = torch.zeros(1, 3)
    _, base = table.query(command, min_std=0.1)
    torch.testing.assert_close(base, torch.tensor([[0.1] * 6 + [0.4]]))
    _, upper = table.query(command, min_std=0.1, upper_min=0.05)
    expected = torch.tensor([[0.1, 0.1, 0.05, 0.05, 0.05, 0.08, 0.4]])
    torch.testing.assert_close(upper, expected)
    reward = table.reward(expected, command, min_std=0.1, upper_min=0.05)
    torch.testing.assert_close(reward, torch.exp(torch.tensor([-1.0])))
    for value in (0, -1, float("nan"), float("inf")):
      with self.assertRaises(ValueError):
        VelocityConfig(variable_posture_upper_min=value)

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

  def test_build_posture_table_from_measured_snaps_exact_points(self):
    axes = (
      np.array([-0.5, 0.0, 0.5]),
      np.array([0.0]),
      np.array([0.0]),
    )
    coords = np.array([[-0.5, 0.0, 0.0], [1e-5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    means = np.array([[0.1, -0.1], [0.0, 0.0], [0.3, -0.3]])
    stds = np.array([[0.2, 0.2], [0.01, 0.01], [0.4, 0.4]])
    table = build_posture_table_from_measured(
      ["j0", "j1"], axes, coords, means, stds, {"velocity_key": "measured_velocity"}
    )
    m0, s0 = table.query(torch.tensor([[0.0, 0.0, 0.0]]), min_std=0.05)
    self.assertAlmostEqual(float(m0[0, 0]), 0.0, places=5)
    self.assertAlmostEqual(float(s0[0, 0]), 0.05, places=5)
    m1, s1 = table.query(torch.tensor([[0.5, 0.0, 0.0]]), min_std=0.05)
    self.assertAlmostEqual(float(m1[0, 0]), 0.3, places=5)
    self.assertAlmostEqual(float(s1[0, 0]), 0.4, places=5)

  def test_4d_phase_table_circular_interp_differentiable_and_roundtrip(self):
    vx = torch.tensor([0.0, 1.0])
    vy = torch.tensor([0.0])
    wz = torch.tensor([0.0])
    phase_bins = 4  # centers at 0.0, 0.25, 0.5, 0.75
    phases = torch.arange(phase_bins, dtype=torch.float32) / phase_bins
    # Sinusoidal gait in joint 0 at vx=1, zero at vx=0.
    q_mean = torch.zeros(2, 1, 1, phase_bins, 2)
    q_mean[1, 0, 0, :, 0] = torch.sin(2 * torch.pi * phases)
    q_mean[1, 0, 0, :, 1] = torch.cos(2 * torch.pi * phases)
    q_std = torch.full_like(q_mean, 0.1)
    table = VariablePostureTable((vx, vy, wz), q_mean, q_std, ["j0", "j1"])
    self.assertTrue(table.has_phase)
    self.assertEqual(table.phase_bins, 4)
    # Missing phase raises.
    with self.assertRaises(ValueError):
      table.query(torch.tensor([[1.0, 0.0, 0.0]]))
    # Wrap-around midpoint between bin 3 (0.75 -> sin=-1, cos=0) and bin 0 (0.0 -> sin=0, cos=1).
    cmd = torch.tensor([[1.0, 0.0, 0.0]])
    ph = torch.tensor([0.875])
    m, s = table.query(cmd, phase=ph, min_std=0.05)
    self.assertAlmostEqual(float(m[0, 0]), -0.5, places=5)
    self.assertAlmostEqual(float(m[0, 1]), 0.5, places=5)
    # Interior command & phase carry non-zero gradients in q, command, and phase.
    cmd_g = torch.tensor([[0.6, 0.0, 0.0]], requires_grad=True)
    ph_g = torch.tensor([0.80], requires_grad=True)
    q = torch.tensor([[0.0, 0.0]], requires_grad=True)
    rew = table.reward(q, cmd_g, phase=ph_g, min_std=0.05)
    rew.sum().backward()
    self.assertTrue(q.grad is not None and q.grad.abs().sum() > 0)
    self.assertTrue(cmd_g.grad is not None and cmd_g.grad.abs().sum() > 0)
    self.assertTrue(ph_g.grad is not None and ph_g.grad.abs().sum() > 0)
    # Save/load roundtrip preserves 4D schema_version=2 and phase_bins.
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp) / "table4d.pt"
      table.save(path)
      loaded = VariablePostureTable.load(path, joint_names=["j1", "j0"])
      self.assertTrue(loaded.has_phase)
      self.assertEqual(loaded.phase_bins, 4)
      m2, _ = loaded.query(torch.tensor([[1.0, 0.0, 0.0]]), phase=torch.tensor([0.875]))
      self.assertAlmostEqual(float(m2[0, 0]), 0.5, places=5)
      self.assertAlmostEqual(float(m2[0, 1]), -0.5, places=5)

  def test_clip_phase_posture_stats_aligns_to_left_foot_touchdown(self):
    # 50 Hz, 1.0s period (50 frames), 3 full strides = 150 frames.
    t = np.arange(150, dtype=np.float64)
    q = np.stack((np.cos(2 * np.pi * t / 50.0), np.sin(2 * np.pi * t / 50.0)), axis=-1)
    ev_frame = np.array([0, 50, 100, 150], dtype=np.int64)
    ev_foot = np.zeros(4, dtype=np.int64)
    ev_kind = np.ones(4, dtype=np.int64)
    means, stds, had = _clip_phase_posture_stats(
      q, ev_frame, ev_foot, ev_kind, fps=50.0, phase_bins=8
    )
    self.assertTrue(had)
    self.assertEqual(means.shape, (8, 2))
    # Bin 0 is centered at phase=0 (cos=1, sin=0); bin 4 at phase=0.5 (cos=-1, sin=0).
    self.assertGreater(means[0, 0], 0.9)
    self.assertLess(means[4, 0], -0.9)
    self.assertLess(stds[0, 0], 0.15)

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

    names = [f"left_hip_{i}" for i in range(12)]
    names += [f"waist_{i}" for i in range(3)]
    names += [f"right_shoulder_{i}" for i in range(14)]
    grouped = VariablePostureTable(axes, q_mean, q_std, names)
    reward, metrics = velocity_reward(
      state, bodies, command, action, prev_action, limits, default_q, VelocityConfig(),
      variable_posture=grouped,
    )
    torch.testing.assert_close(reward - r_off, metrics["variable_posture"])
    for group, weight in (("lower", 0.5), ("waist", 0.2), ("arms", 0.3)):
      score = metrics[f"variable_posture_{group}"]
      self.assertAlmostEqual(score[1].item(), weight * STEP_DT)
    flat_metrics = {f"velocity/{k}": v[1].item() for k, v in metrics.items()}
    logged = classified_metrics(flat_metrics)
    self.assertAlmostEqual(logged["reward/velocity/total_per_step"], reward[1].item())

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
