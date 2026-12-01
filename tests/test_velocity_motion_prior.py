"""Pose reward causality, replay reconstruction, gradients and portable resume."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.tasks.motion_prior.config import ModelConfig
from src.tasks.motion_prior.model import MotionContactMLP
from src.tasks.motion_prior.prepare import state_features
from src.tasks.supermimic.mdp.motion_prior import (
  MotionPriorReward,
  prior_state_features,
)
from src.tasks.supermimic.mdp.state import rotvec_to_quat
from src.tasks.supermimic.models.kinematics import robot_metadata
from src.tasks.supermimic.models.velocity_policy import VelocityCritic
from src.tasks.supermimic.rl.imagination import frozen_parameters
from src.tasks.supermimic.rl.metric_schema import classified_metrics
from src.tasks.supermimic.rl.velocity_imagination import imagine_velocity
from src.tasks.supermimic.rl.velocity_inference import load_velocity_actor
from src.tasks.supermimic.rl.velocity_training import VelocityTrainer
from tests import test_velocity_training as training_fixtures


def make_prior(metadata):
  config = ModelConfig(hidden=(16, 8))
  model = MotionContactMLP(config)
  return MotionPriorReward(
    {
      "version": 1,
      "config": config.to_dict(),
      "model": model.state_dict(),
      "joint_names": metadata["joint_names"],
    },
    metadata["joint_names"],
  )


class PriorSignalTests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    torch.set_num_threads(2)
    cls.metadata = robot_metadata()

  def test_feature_parity_and_rotation(self):
    torch.manual_seed(11)
    state = torch.randn(8, 71)
    state[:, 3:7] = rotvec_to_quat(torch.randn(8, 3))
    reference = state_features(
      state[:, 7:36].numpy(),
      state[:, 42:].numpy(),
      state[:, :7].numpy(),
      state[:, 36:42].numpy(),
      0,
    )
    np.testing.assert_allclose(
      prior_state_features(state).numpy(), reference, atol=2e-6
    )

  def test_history_timing_cancellation_and_pose_gradients(self):
    prior = make_prior(self.metadata)
    state = torch.zeros(1, 71)
    state[:, 3] = 1
    runtime = prior.empty(state)
    command, remaining = torch.zeros(1, 3), torch.tensor([100])
    for step in range(9):
      prior.prepare(runtime, command, remaining - step)
      self.assertFalse(runtime["valid"].any())
      prior.advance(runtime, state)
    prior.prepare(runtime, command, remaining - 9)
    targets = runtime["targets"].clone()
    self.assertTrue(runtime["valid"].all())
    self.assertFalse(targets.requires_grad)
    self.assertFalse(prior.prepare(runtime, command, remaining - 9).logical_not().any())
    due = []
    for step in range(30):
      prior.prepare(runtime, command, remaining - 9 - step)
      next_state = state.clone()
      next_state[:, 7:36] = 0.1
      next_state.requires_grad_()
      reward, metrics = prior.reward(runtime, next_state)
      if metrics["prior_target_due"].any():
        due.append(step + 1)
        self.assertAlmostEqual(float(reward.detach()), -0.1 * 0.1 * 0.5 * 0.1**2)
        reward.sum().backward()
        self.assertGreater(float(next_state.grad.abs().sum()), 0)
      else:
        self.assertEqual(float(reward.detach()), 0)
      prior.advance(runtime, next_state.detach())
    self.assertEqual(due, [5, 10, 15, 20, 25, 30])
    self.assertTrue(all(p.grad is None for p in prior.model.parameters()))
    command[:, 0] = 1
    prior.prepare(runtime, command, remaining - 40)
    self.assertFalse(runtime["valid"].any())
    for step in range(9):
      prior.advance(runtime, state)
      prior.prepare(runtime, command, remaining - 41 - step)
      self.assertEqual(bool(runtime["valid"].any()), step == 8)

  def test_checkpoint_schema_and_critic_context(self):
    prior = make_prior(self.metadata)
    state = torch.zeros(2, 71)
    state[:, 3] = 1
    schedule = {
      "command_remaining": torch.full((2,), 100),
      "command_source": torch.zeros(2, dtype=torch.bool),
      "reference_motion": torch.full((2,), -1),
      "reference_frame": torch.full((2,), -1),
    }
    features = prior.critic_features(prior.empty(state), schedule)
    self.assertEqual(features.shape, (2, prior.critic_dim))
    critic = VelocityCritic(self.metadata["default_q"], prior_dim=prior.critic_dim)
    with self.assertRaisesRegex(ValueError, "prior context"):
      critic.features(state, torch.zeros(2, 3), torch.zeros(2, 29), torch.ones(2, 33))
    payload = prior.checkpoint()
    payload["joint_names"] = list(reversed(payload["joint_names"]))
    with self.assertRaisesRegex(ValueError, "matching joints"):
      MotionPriorReward(payload, self.metadata["joint_names"])

  def test_resampling_cancels_plan_even_with_unchanged_command(self):
    prior = make_prior(self.metadata)
    state = torch.zeros(1, 71)
    state[:, 3] = 1
    runtime = prior.empty(state)
    runtime["count"].fill_(10)
    command = torch.zeros(1, 3)
    prior.prepare(runtime, command, torch.tensor([1]))
    prior.advance(runtime, state)
    prior.prepare(runtime, command, torch.tensor([100]))
    self.assertFalse(runtime["valid"].any())
    self.assertEqual(int(runtime["cooldown"]), 9)
    self.assertEqual(float(prior.reward(runtime, state)[0]), 0)

  def test_real_and_imagined_metrics_remain_separate(self):
    report = {
      "velocity": {
        "count": 2,
        "normalization_s": 10,
        "terminated": 0,
        "duration_s_sum": 20,
        "steps_sum": 1000,
        "metric_sums": {
          "reward_per_step": 7.8,
          "base_reward": 8,
          "prior_reward": -0.2,
          "prior_pose_mae": 1,
          "prior_target_due": 10,
          "prior_refresh": 2,
        },
        "metric_mean_sums": {
          "reward_per_step": 0.0156,
          "prior_reward": -0.0004,
          "prior_valid": 1.8,
          "prior_target_due": 0.36,
        },
      }
    }
    metrics = classified_metrics(
      {
        "statistics_scope": "completed_episodes",
        "episode_statistics": report,
        "velocity/imagined_prior_reward": -0.005,
      }
    )
    self.assertAlmostEqual(metrics["reward/velocity/base_per_second"], 0.4)
    self.assertAlmostEqual(metrics["reward/velocity/prior_reward_per_second"], -0.01)
    self.assertAlmostEqual(metrics["error/velocity/prior_pose_mae_rad"], 0.1)
    self.assertEqual(
      metrics["diagnostic/velocity/imagined_prior_reward_per_step"], -0.005
    )


class PriorTrainingTests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    training_fixtures.VelocityTrainingTests.setUpClass.__func__(cls)

  @classmethod
  def tearDownClass(cls):
    training_fixtures.VelocityTrainingTests.tearDownClass.__func__(cls)

  def setUp(self):
    training_fixtures.VelocityTrainingTests.setUp(self)
    self.config = replace(self.config, horizon=32, warmup_steps=16)
    self.velocity = replace(
      self.velocity,
      warmup_updates=0,
      reference_probability=0,
      resampling_time_range=(10.0, 10.0),
      randomize_initial_episode_progress=False,
    )
    self.env.velocity_config = self.env.commands.cfg = self.velocity
    self.prior = make_prior(self.metadata)
    self.trainer = VelocityTrainer(
      self.env, self.metadata, self.config, motion_prior=self.prior, total_iterations=3
    )

  def test_replay_reconstruction_imagination_and_full_resume(self):
    trainer = self.trainer
    trainer.collect(90)
    starts = trainer.velocity_replay.sample_starts(64)
    runtime = self.prior.restore_starts(starts)
    reward, _ = self.prior.reward(runtime, starts["next_state"])
    bodies = trainer.world.kinematics(starts["next_state"])
    from src.tasks.supermimic.mdp.velocity import velocity_reward

    base, _ = velocity_reward(
      starts["next_state"],
      bodies,
      starts["command"],
      starts["action"],
      starts["previous_action"],
      trainer.world.kinematics.joint_limits,
      trainer.actor.default_q,
      self.velocity,
    )
    torch.testing.assert_close(starts["reward"], base + reward, atol=1e-6, rtol=1e-5)
    self.assertGreater(int(starts["prior_valid"].sum()), 0)
    # The fresh dynamics output layer is zero-initialized. Fit real transitions
    # before checking the pose -> dynamics -> action gradient path.
    trainer.update_world()
    frozen = {k: v.clone() for k, v in self.prior.model.state_dict().items()}
    with frozen_parameters(trainer.actor, trainer.world, trainer.velocity_critic):
      trace = imagine_velocity(
        trainer.actor,
        trainer.velocity_encoder,
        trainer.world,
        trainer.velocity_critic,
        self.env.commands,
        starts,
        horizon=32,
        sensor_noise=False,
        motion_prior=self.prior,
      )
      self.assertEqual(trace["critic_features"].shape[-1], 136 + self.prior.critic_dim)
      self.assertTrue(torch.isfinite(trace["objective"]))
      prior_gradients = torch.autograd.grad(
        trace["prior_reward"],
        tuple(trainer.velocity_encoder.parameters()),
        retain_graph=True,
      )
      self.assertGreater(sum(float(g.abs().sum()) for g in prior_gradients), 0)
      (-trace["objective"]).backward()
    self.assertGreater(
      sum(
        float(p.grad.abs().sum())
        for p in trainer.velocity_encoder.parameters()
        if p.grad is not None
      ),
      0,
    )
    for key, value in frozen.items():
      torch.testing.assert_close(
        value, self.prior.model.state_dict()[key], rtol=0, atol=0
      )
    self.assertTrue(all(p.grad is None for p in self.prior.model.parameters()))
    # Both optimization and value fitting must see the augmented critic context.
    metrics = trainer.update_velocity()
    self.assertTrue(np.isfinite(metrics["velocity/critic_loss"]))
    saved = trainer.state_dict()
    baseline = VelocityTrainer(self.env, self.metadata, self.config)
    with self.assertRaisesRegex(ValueError, "prior/critic"):
      baseline.load_state_dict(saved)
    restored_prior = MotionPriorReward(
      saved["motion_prior"], self.metadata["joint_names"]
    )
    restored = VelocityTrainer(
      self.env, self.metadata, self.config, motion_prior=restored_prior
    )
    restored.load_state_dict(saved)
    batch = restored.velocity_replay.sample_starts(16)
    expected = self.prior.restore_starts(batch)
    actual = restored_prior.restore_starts(batch)
    torch.testing.assert_close(expected["targets"], actual["targets"])
    with tempfile.TemporaryDirectory() as directory:
      checkpoint = Path(directory) / "actor.pt"
      export = restored.velocity_policy_state_dict()
      self.assertNotIn("motion_prior", export)
      self.assertFalse(any("prior" in key for key in export["actor"]))
      torch.save(export, checkpoint)
      actor, _ = load_velocity_actor(checkpoint)
      with torch.no_grad():
        self.assertEqual(actor(batch["history"], batch["command"]).shape, (16, 29))


if __name__ == "__main__":
  unittest.main()
