"""Tests for velocity-conditioned gait phase table, foot_contact_head, and feet_gait training."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.data.extract_gait_phase import (
  build_gait_phase_table,
  build_gait_phase_table_from_measured,
)
from src.tasks.supermimic.config.rl_cfg import OnlineConfig
from src.tasks.supermimic.config.task_cfg import FoundationConfig, STEP_DT
from src.tasks.supermimic.config.velocity_cfg import VelocityConfig
from src.tasks.supermimic.mdp.gait_phase import GaitPhaseTable
from src.tasks.supermimic.models.kinematics import robot_metadata
from src.tasks.supermimic.models.world_model import WorldModel
from src.tasks.supermimic.rl.metric_schema import (
  classified_metrics,
  completed_episode_metrics,
)
from src.tasks.supermimic.rl.velocity_inference import load_velocity_actor
from src.tasks.supermimic.rl.velocity_training import VelocityTrainer
from src.tasks.supermimic.velocity_env import VelocityEnv


def _synthetic_gait_table():
  vx = torch.tensor([-1.0, 0.0, 1.0, 2.0])
  vy = torch.tensor([-0.5, 0.5])
  wz = torch.tensor([-0.5, 0.5])
  gx, gy, gz = torch.meshgrid(vx, vy, wz, indexing="ij")
  # Faster speed -> shorter period, lower stance ratio.
  speed = torch.sqrt(gx.square() + gy.square() + 0.25 * gz.square())
  period = (1.2 - 0.25 * speed).clamp(0.5, 1.5)
  stance = (0.70 - 0.12 * speed).clamp(0.35, 0.85)
  return GaitPhaseTable((vx, vy, wz), period, stance)


class GaitPhaseTests(unittest.TestCase):
  def test_query_integrator_continuity_and_standing_mask(self):
    table = _synthetic_gait_table()
    cfg = VelocityConfig(feet_gait_weight=0.5)
    # Phase integrator advances smoothly even when command jumps from slow to fast.
    phase = torch.tensor([0.25, 0.25])
    slow = torch.tensor([[0.4, 0.0, 0.0], [0.0, 0.0, 0.0]])
    fast = torch.tensor([[1.6, 0.0, 0.0], [0.0, 0.0, 0.0]])
    p1 = table.advance(phase, slow, dt=STEP_DT)
    p2 = table.advance(p1, fast, dt=STEP_DT)
    # No discontinuity: each step advances by dt / period (< 0.05 cycles).
    self.assertTrue(0.0 < float(p1[0] - phase[0]) < 0.05)
    self.assertTrue(0.0 < float(p2[0] - p1[0]) < 0.05)
    # Faster speed advances phase faster per step.
    self.assertGreater(float(p2[0] - p1[0]), float(p1[0] - phase[0]))
    # Standing command encodes to [0, 0]; moving command lies on unit circle.
    enc = table.encode(p2, slow, cfg)
    self.assertAlmostEqual(float(enc[0].norm()), 1.0, places=5)
    self.assertTrue(torch.allclose(enc[1], torch.zeros(2)))

  def test_feet_gait_reward_exact_binary_and_differentiable(self):
    table = _synthetic_gait_table()
    cfg = VelocityConfig(feet_gait_weight=0.5)
    cmd = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    phase = torch.tensor([0.1, 0.1])  # left leg in stance, right leg (+0.5=0.6) near swing
    expected = table.expected_stance(phase, cmd)
    # Exact match gives 1.0 for moving, 0.0 for standing.
    exact = table.feet_gait_reward(expected, phase, cmd, cfg)
    self.assertAlmostEqual(float(exact[0]), 1.0, places=6)
    self.assertAlmostEqual(float(exact[1]), 0.0, places=6)
    # Complete mismatch gives 0.0.
    mismatch = table.feet_gait_reward(1.0 - expected, phase, cmd, cfg)
    self.assertAlmostEqual(float(mismatch[0]), 0.0, places=6)
    # Differentiable w.r.t. continuous contact probabilities.
    probs = torch.tensor([[0.6, 0.4], [0.5, 0.5]], requires_grad=True)
    rew = table.feet_gait_reward(probs, phase, cmd, cfg)
    rew.sum().backward()
    self.assertIsNotNone(probs.grad)
    self.assertTrue(probs.grad[0].abs().sum() > 0)
    self.assertTrue(torch.allclose(probs.grad[1], torch.zeros(2)))

  def test_build_gait_phase_table_fills_missing_and_roundtrips(self):
    all_cmds = set()
    stats = {}
    for vx in (-0.2, 0.0, 0.2):
      for vy in (-0.2, 0.0, 0.2):
        all_cmds.add((vx, vy, 0.0))
        if vx == 0.0 and vy == 0.0:
          continue
        stats[(vx, vy, 0.0)] = [[np.array([1.2, 1.2])], 60.0, 100]
    table = build_gait_phase_table(all_cmds, stats, {"source_kind": "test"})
    self.assertEqual(table.grid_shape, (3, 3, 1))
    self.assertEqual(table.metadata["observed_cells"], 8)
    self.assertEqual(table.metadata["filled_cells"], 1)
    per, st = table.query(torch.tensor([[0.0, 0.0, 0.0]]))
    self.assertAlmostEqual(float(per[0]), 1.2, places=5)
    self.assertAlmostEqual(float(st[0]), 0.6, places=5)
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp) / "gait.pt"
      table.save(path)
      loaded = GaitPhaseTable.load(path)
      self.assertEqual(loaded.grid_shape, (3, 3, 1))
      self.assertIn("source_sha256", loaded.metadata)

  def test_build_gait_phase_table_from_measured_interpolates_scattered(self):
    axes = (np.array([0.5, 1.5]), np.array([0.0]), np.array([0.0]))
    coords = np.array([[0.5, 0.0, 0.0], [1.5, 0.0, 0.0]])
    periods = np.array([1.2, 0.6])
    stances = np.array([0.7, 0.4])
    table = build_gait_phase_table_from_measured(
      axes, coords, periods, stances, {"velocity_key": "measured_velocity"}
    )
    per, st = table.query(torch.tensor([[1.0, 0.0, 0.0]]))
    self.assertAlmostEqual(float(per[0]), 0.9, places=5)
    self.assertAlmostEqual(float(st[0]), 0.55, places=5)

  def test_world_model_foot_contact_head_and_end_to_end_training_resume(self):
    metadata = robot_metadata("g1_29dof", self_collisions=False)
    world = WorldModel(
      metadata,
      hidden_dims=(64,),
      amp="none",
      world_model_normalization=True,
      foot_contacts=True,
    )
    state = torch.zeros(4, world.kinematics.layout.state_dim, requires_grad=True)
    action = torch.zeros(4, world.kinematics.layout.num_joints, requires_grad=True)
    context = torch.zeros(4, 3 + world.kinematics.layout.num_joints + 1)
    prob = world.foot_contact_prob(state, action, context)
    self.assertEqual(tuple(prob.shape), (4, 2))
    self.assertTrue(((prob > 0) & (prob < 1)).all())
    prob.sum().backward()
    self.assertTrue(state.grad is not None and state.grad.abs().sum() > 0)
    self.assertTrue(action.grad is not None and action.grad.abs().sum() > 0)

    # End-to-end CPU smoke test with real MuJoCo feet_ground_contact sensor.
    table = _synthetic_gait_table()
    vel_cfg = VelocityConfig(warmup_updates=1, feet_gait_weight=0.5)
    cfg = OnlineConfig(
      num_envs=4,
      capacity=32,
      warmup_steps=8,
      collect_steps=2,
      updates_per_collect=1,
      wm_batches=1,
      wm_batch_size=4,
      policy_batch_size=4,
      horizon=4,
      critic_epochs=1,
      critic_minibatches=1,
      world_dims=(64,),
      actor_dims=(64,),
      critic_dims=(64,),
      compile=False,
      amp="none",
      clips=("walk1_subject1",),
      actor_input_normalization=True,
      critic_input_normalization=True,
      world_model_normalization=True,
      foot_contacts=True,
    )
    env = VelocityEnv(
      FoundationConfig.training(
        robot="g1_29dof",
        foot_contacts=True,
        clips=cfg.clips,
        num_envs=cfg.num_envs,
        seed=0,
      ),
      vel_cfg,
      "cpu",
      motion_envs=2,
      training=True,
      gait_phase_table=table,
    )
    try:
      trainer = VelocityTrainer(
        env, metadata, cfg, total_iterations=3, stage="joint"
      )
      trainer.bootstrap()
      m1 = trainer.train_iteration()  # warmup
      m2 = trainer.train_iteration()  # joint with feet_gait imagination
      self.assertIn("wm_foot_contact", m1)
      self.assertIn("wm_foot_contact", m2)
      self.assertIn("velocity/objective", m2)

      # Save full training state + standalone velocity policy export and reload.
      with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "last.pt"
        policy_path = Path(tmp) / "velocity_policy_last.pt"
        torch.save(trainer.state_dict(), ckpt_path)
        torch.save(trainer.velocity_policy_state_dict(), policy_path)
        saved = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        trainer.load_state_dict(saved)
        actor, policy_saved = load_velocity_actor(policy_path, "cpu")
        self.assertIsNotNone(actor.gait_phase_table)
        inputs = env.policy_input()
        act = actor(
          inputs["history"][env.velocity_ids],
          inputs["command"],
          inputs["phase"],
        )
        self.assertEqual(tuple(act.shape), (2, 29))
        self.assertIn("gait_phase_table", policy_saved)
    finally:
      env.close()

    # Metric schema classifies feet_gait and wm_foot_contact.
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
          "metric_sums": {"feet_gait": 4.0, "reward_per_step": 30.0},
          "metric_mean_sums": {"feet_gait": 0.008, "reward_per_step": 0.06},
        }
      }
    )
    self.assertAlmostEqual(ep["reward/velocity/feet_gait_per_second"], 0.4)
    classified = classified_metrics({"wm_foot_contact": 0.12})
    self.assertAlmostEqual(classified["loss/world_model/foot_contact"], 0.12)


if __name__ == "__main__":
  unittest.main()
