"""Contact-derived phase, conditioned gradients, ablations and v1 migration."""

import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.tasks.motion_prior.config import LossConfig, ModelConfig
from src.tasks.motion_prior.data import MotionDataset
from src.tasks.motion_prior.evaluate import evaluate, load_model
from src.tasks.motion_prior.model import (
  MotionContactMLP,
  initialize_from_payload,
  model_from_payload,
  pose_loss,
  training_loss,
)
from src.tasks.motion_prior.phase import PHASE_SCHEMA, phase_targets
from src.tasks.motion_prior.prepare import prepare
from src.tasks.motion_prior.tests.test_pipeline import fixture_export
from src.tasks.supermimic.mdp.motion_prior import MotionPriorReward


class PhaseTests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    torch.set_num_threads(2)
    cls.temp = tempfile.TemporaryDirectory()
    cls.root = Path(cls.temp.name)
    fixture_export(cls.root / "export")
    cls.cache = cls.root / "phase_cache"
    prepare(cls.root / "export", cls.cache, with_phase=True)
    cls.config = ModelConfig(hidden=(32, 16), phase_mode="conditioned")
    cls.data = MotionDataset(cls.cache, cls.config)

  @classmethod
  def tearDownClass(cls):
    cls.temp.cleanup()

  def batch(self):
    d = self.data
    return d.batch([d.offsets[1] + 60, d.offsets[2] + 65, d.offsets[0] + 9])

  def model(self):
    return MotionContactMLP(
      self.config, joint_names=self.data.joint_names, loss_config=LossConfig()
    )

  def test_labels_wrap_duty_boundary_and_bad_cycles(self):
    contact = np.zeros((200, 2), bool)
    contact[10:40, 0] = contact[60:100, 0] = contact[130:160, 0] = True
    frames = np.array([10, 40, 60, 100, 130, 160])
    feet = np.zeros(len(frames), int)
    kinds = np.array([1, -1, 1, -1, 1, -1])
    valid = np.ones_like(contact)
    phase, mask, report = phase_targets(
      contact, frames, feet, kinds, 50, valid, np.zeros(200, bool)
    )
    self.assertAlmostEqual(float(phase[40, 0]), 0.6)
    self.assertEqual(float(phase[60, 0]), 0)
    self.assertFalse(mask[:10].any())
    self.assertFalse(mask[130:].any())
    self.assertFalse(mask[:, 1].any())
    self.assertEqual(report["accepted_cycles"], 2)
    # A suspect middle touchdown invalidates both neighbors, without bridging.
    valid[60, 0] = False
    _, mask, report = phase_targets(
      contact, frames, feet, kinds, 50, valid, np.zeros(200, bool)
    )
    self.assertFalse(mask.any())
    self.assertEqual(report["rejected_quality"], 2)
    # A missing liftoff rejects the cycle rather than inventing phase=0.5.
    _, mask, report = phase_targets(
      contact,
      frames[[0, 2]],
      feet[:2],
      np.array([1, 1]),
      50,
      np.ones_like(contact),
      np.zeros(200, bool),
    )
    self.assertFalse(mask.any())
    self.assertEqual(report["rejected_order"], 1)

  def test_current_future_alignment_and_standing_zero(self):
    b = self.batch()
    self.assertEqual(b["gait_phase_vec"].shape, (3, 21, 2, 2))
    expected = np.array([0.2, 0.7]) * (2 * np.pi)
    np.testing.assert_allclose(
      b["gait_phase_vec"][0, 0].numpy(),
      np.stack((np.sin(expected), np.cos(expected)), -1),
      atol=2e-6,
    )
    self.assertTrue(b["gait_phase_valid"][0, 0].all())
    self.assertTrue(b["gait_phase_standing"][2, 0].all())
    self.assertTrue(b["gait_phase_mask"][2, 0].all())
    self.assertFalse(b["gait_phase_vec"][2, 0].any())
    self.assertFalse(b["gait_phase_valid"][2, 0].any())
    self.assertFalse(
      b["gait_phase_mask"][2, 3:5].any()
    )  # 24/29: zero command but moving.
    self.assertEqual(self.data.specification["phase_schema"], PHASE_SCHEMA)
    with self.assertRaisesRegex(ValueError, "Phase model requires"):
      prepare(self.root / "export", self.root / "legacy_cache")
      MotionDataset(self.root / "legacy_cache", self.config)

  def test_weighted_pose_loss_normalization(self):
    m = self.model()
    early = torch.zeros(1, 20, 29)
    early[0, 0, 0] = 0.2
    late = torch.zeros_like(early)
    late[0, 10, 0] = 0.2
    self.assertAlmostEqual(float(pose_loss(m, early) / pose_loss(m, late)), 3)
    legs = torch.zeros_like(early)
    legs[..., :2] = 0.2
    arms = torch.zeros_like(early)
    arms[..., 3:] = 0.2
    self.assertAlmostEqual(
      float(pose_loss(m, legs) / pose_loss(m, arms)), 0.6 / 0.25, places=5
    )

  def test_conditioning_gradients_empty_masks_and_auxiliary(self):
    m, b = self.model(), self.batch()
    with torch.no_grad():
      m.pose.weight[:, 16:].fill_(0.01)
    pred = m(b["history"], b["command"])
    self.assertEqual(pred["gait_phase_vec"].shape, (3, 21, 2, 2))
    grads = torch.autograd.grad(
      pred["joint_pos"].square().sum(),
      tuple(m.phase_head.parameters()),
      retain_graph=True,
    )
    self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0)
    loss, terms = training_loss(m, b)
    self.assertTrue(torch.isfinite(loss))
    self.assertIn("phase", terms)
    loss.backward()
    changed = m(
      b["history"],
      b["command"],
      phase_override=torch.zeros_like(pred["gait_phase_vec"]),
    )
    self.assertGreater(
      float((pred["joint_pos"] - changed["joint_pos"]).abs().sum().detach()), 0
    )
    b["gait_phase_mask"].zero_()
    _, terms = training_loss(m, b)
    self.assertEqual(float(terms["phase"].detach()), 0)
    auxiliary = MotionContactMLP(replace(self.config, phase_mode="auxiliary"))
    before = auxiliary(b["history"], b["command"])
    after = auxiliary(
      b["history"],
      b["command"],
      phase_override=torch.zeros_like(before["gait_phase_vec"]),
    )
    torch.testing.assert_close(before["joint_pos"], after["joint_pos"], rtol=0, atol=0)

  def test_v1_initialization_loader_evaluation_and_velocity_adapter(self):
    old = MotionContactMLP(
      replace(self.config, phase_mode="none"), joint_names=self.data.joint_names
    )
    with torch.no_grad():
      old.pose.weight.normal_(std=0.01)
    legacy = {
      "version": 1,
      "config": {k: v for k, v in old.config.to_dict().items() if k != "phase_mode"},
      "model": old.state_dict(),
      "joint_names": self.data.joint_names,
    }
    m, b = self.model(), self.batch()
    initialize_from_payload(m, legacy)
    torch.testing.assert_close(
      m(b["history"], b["command"])["joint_pos"],
      old(b["history"], b["command"])["joint_pos"],
      rtol=0,
      atol=0,
    )
    self.assertFalse(m.pose.weight[:, 16:].any())
    payload = {
      "version": 2,
      "config": m.config.to_dict(),
      "loss_config": m.loss_config.to_dict(),
      "model": m.state_dict(),
      "joint_names": self.data.joint_names,
      "phase_schema": PHASE_SCHEMA,
    }
    checkpoint = self.root / "phase.pt"
    torch.save(payload, checkpoint)
    loaded, _ = load_model(checkpoint)
    torch.testing.assert_close(
      loaded(b["history"], b["command"])["joint_pos"],
      m(b["history"], b["command"])["joint_pos"],
    )
    model_from_payload(legacy)
    adapter = MotionPriorReward(payload, self.data.joint_names)
    self.assertEqual(adapter.predict(b["history"], b["command"]).shape, (3, 6, 29))
    MotionPriorReward(adapter.checkpoint(), self.data.joint_names)
    clips = self.data.split(42)["validation"]
    metrics = evaluate(m, self.data, clips, max_samples=16, batch_size=5)
    all_anchors = self.data.evaluation_anchors(clips, 16)
    loss, _ = training_loss(m, self.data.batch(all_anchors))
    self.assertAlmostEqual(metrics["selection_score"], float(loss.detach()), places=6)
    self.assertIn("adjacent_window_vector_mse", metrics["phase"])
    self.assertEqual(metrics["phase_ablation"]["zero"]["prediction_change_rad"], 0)
    self.assertTrue(np.isfinite(metrics["phase"]["circular_mae_cycles"]))

  def test_fractional_phase_weights_preserve_normalization(self):
    m, b = self.model(), self.batch()
    m.loss_config = replace(m.loss_config, short_weight=0.01)
    with torch.no_grad():
      for parameter in m.phase_head.parameters():
        parameter.zero_()
    b["gait_phase_mask"].zero_()
    b["gait_phase_mask"][0, 1, 0] = True
    _, terms = training_loss(m, b)
    self.assertAlmostEqual(float(terms["phase"].detach()), 0.5, places=6)

  def test_cli_phase_resume_exact_and_initialization(self):
    def run(name, steps, *extra):
      args = [
        sys.executable,
        "-m",
        "src.tasks.motion_prior.train",
        "--cache",
        str(self.cache),
        "--output",
        str(self.root / name),
        "--hidden",
        "16",
        "--steps",
        str(steps),
        "--batch-size",
        "8",
        "--validation-samples",
        "8",
        "--eval-every",
        "1",
        "--device",
        "cpu",
        "--threads",
        "1",
        "--no-tensorboard",
        *extra,
      ]
      result = subprocess.run(
        args, capture_output=True, text=True, timeout=60, check=False
      )
      self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
      return torch.load(self.root / name / "last.pt", weights_only=True)

    full = run("phase_full", 2, "--phase-mode", "conditioned")
    run("phase_resume", 1, "--phase-mode", "conditioned")
    resumed = run(
      "phase_resume", 2, "--resume", str(self.root / "phase_resume/last.pt")
    )
    for key, value in full["model"].items():
      torch.testing.assert_close(value, resumed["model"][key], rtol=0, atol=0)
    self.assertEqual(resumed["config"]["phase_mode"], "conditioned")
    old = run("phase_init_old", 1)
    old["version"] = 1
    old["config"].pop("phase_mode")
    old.pop("loss_config")
    old.pop("clip_names")
    old.pop("data_identity", None)
    torch.save(old, self.root / "legacy.pt")
    initialized = run(
      "phase_initialized",
      1,
      "--phase-mode",
      "conditioned",
      "--init-checkpoint",
      str(self.root / "legacy.pt"),
    )
    self.assertEqual(initialized["step"], 1)
    self.assertEqual(initialized["loss_config"]["short_weight"], 3)
    old_last = json.loads(
      (self.root / "phase_init_old/metrics.jsonl").read_text().splitlines()[-1]
    )
    initial_first = json.loads(
      (self.root / "phase_initialized/metrics.jsonl").read_text().splitlines()[0]
    )
    self.assertEqual(
      old_last["validation"]["pose_mae_rad"],
      initial_first["validation"]["pose_mae_rad"],
    )


if __name__ == "__main__":
  unittest.main()
