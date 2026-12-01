"""Causality, standing targets, holdouts, normalization and checkpoint recovery."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.tasks.motion_prior.config import ModelConfig
from src.tasks.motion_prior.data import MotionDataset
from src.tasks.motion_prior.model import MotionContactMLP, training_loss
from src.tasks.motion_prior.prepare import event_targets, prepare, state_features


def fixture_export(folder):
  folder.mkdir()
  (folder / "clips").mkdir()
  joints = ["left_knee_joint", "right_knee_joint", "waist_yaw_joint"] + [
    f"left_arm_{i}_joint" for i in range(26)
  ]
  count, fps = 180, 50
  clips = {}
  for index in range(7):
    name = "locomotion_vx_0_vy_0" if index == 0 else f"locomotion_vx_{index}_vy_0"
    t = np.arange(count, dtype=np.float32) / fps
    q = (np.sin(2 * np.pi * t[:, None] + np.arange(29)[None] * 0.1) * 0.1).astype(
      np.float32
    )
    qd = np.gradient(q, 1 / fps, axis=0)
    contact = np.stack(
      (np.arange(count) % 50 < 25, np.arange(count) % 50 >= 25), axis=-1
    )
    pose = np.zeros((count, 7), dtype=np.float32)
    pose[:, 2], pose[:, 3] = 0.8, 1
    velocity = np.zeros((count, 6), dtype=np.float32)
    velocity[:, 0] = index
    if index == 0:
      contact[:] = True
      q[:] = 0.1
      qd[:] = 0
      velocity[20:30, 0] = 0.2  # Zero command is not itself a standing label.
    frames, feet = np.nonzero(np.diff(contact.astype(np.int8), axis=0))
    frames += 1
    kind = np.where(contact[frames, feet], 1, -1)
    path = folder / "clips" / f"{name}.npz"
    np.savez(
      path,
      fps=np.array(fps, dtype=np.float32),
      joint_pos=q,
      joint_vel=qd,
      joint_names=joints,
      root_pose=pose,
      root_velocity=velocity,
      contact=contact,
      contact_ambiguous=np.zeros_like(contact),
      penetration=np.zeros_like(contact),
      event_frame=frames,
      event_foot=feet,
      event_kind=kind,
    )
    clips[name] = {
      "name": name,
      "file": f"clips/{name}.npz",
      "frames": count,
      "fps": fps,
      "joints": 29,
      "command": [index, 0, 0],
    }
  (folder / "config.json").write_text(json.dumps({"ground_z": 0}))
  (folder / "manifest.json").write_text(
    json.dumps({"last_run_complete": True, "config_sha256": "fixture", "clips": clips})
  )


class MotionPriorTests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    torch.set_num_threads(1)
    cls.temporary = tempfile.TemporaryDirectory()
    cls.folder = Path(cls.temporary.name)
    cls.source = cls.folder / "export"
    cls.cache = cls.folder / "cache"
    fixture_export(cls.source)
    prepare(cls.source, cls.cache)
    cls.config = ModelConfig(hidden=(32, 16))
    cls.dataset = MotionDataset(cls.cache, cls.config)

  @classmethod
  def tearDownClass(cls):
    cls.temporary.cleanup()

  def test_history_future_alignment_and_clip_boundaries(self):
    data = self.dataset
    moving = next(i for i, c in enumerate(data.commands) if c[0] == 1)
    anchor = data.starts[moving]
    batch = data.batch([anchor])
    feature = data.arrays["features"]
    np.testing.assert_array_equal(
      batch["history"][0].numpy(), feature[anchor - 9 : anchor + 1]
    )
    np.testing.assert_array_equal(
      batch["joint_pos"][0, 0].numpy(), feature[anchor + 5, :29]
    )
    np.testing.assert_array_equal(
      batch["joint_pos"][0, -1].numpy(), feature[anchor + 100, :29]
    )
    # Current support does not reset the walking next-touchdown target to zero.
    np.testing.assert_allclose(batch["time"].numpy(), [[0.82, 0.32]], atol=1e-6)
    for bad in (data.starts[moving] - 1, data.ends[moving] + 1):
      with self.assertRaises(ValueError):
        data.batch([bad])

  def test_standing_is_positive_and_zero_time(self):
    data = self.dataset
    index = next(i for i, c in enumerate(data.commands) if np.linalg.norm(c) == 0)
    batch = data.batch([data.starts[index], data.ends[index]])
    self.assertTrue(batch["standing"].all())
    self.assertTrue((batch["target_probability"] == 1).all())
    self.assertTrue((batch["time"] == 0).all())
    self.assertTrue(batch["time_mask"].all())
    self.assertTrue((batch["contact"] == 1).all())
    moving_with_zero_command = data.batch([data.offsets[index] + 25])
    self.assertFalse(moving_with_zero_command["standing"].any())
    self.assertFalse(moving_with_zero_command["time_mask"].any())

  def test_split_and_normalization_only_use_training_clips(self):
    data = self.dataset
    split = data.split(42)
    train, val, test = (set(split[k]) for k in ("train", "validation", "test"))
    self.assertFalse(train & val or train & test or val & test)
    self.assertEqual(train | val | test, set(range(7)))
    self.assertTrue(any(np.linalg.norm(data.commands[i]) == 0 for i in train))
    mean, std, _ = data.normalization(split["train"])
    expected = np.concatenate(
      [data.arrays["features"][data.offsets[i] : data.stops[i]] for i in split["train"]]
    ).mean(axis=0, dtype=np.float64)
    np.testing.assert_allclose(mean, expected, atol=1e-6)
    self.assertTrue((std[:29] >= 0.05).all())
    self.assertTrue((std[29:58] >= 0.2).all())

  def test_uncertain_event_not_replaced_by_later_event(self):
    contact = np.zeros((180, 2), dtype=bool)
    contact[10:15, 0] = contact[20:25, 0] = contact[100:, 0] = True
    frames, feet = np.nonzero(np.diff(contact.astype(np.int8), axis=0))
    frames += 1
    kind = np.where(contact[frames, feet], 1, -1)
    next_frame, mask, _, quality = event_targets(
      contact, frames, feet, kind, 50, np.ones_like(contact), 0.3, 1.5
    )
    self.assertEqual(next_frame[11, 0], 20)
    self.assertFalse(mask[11, 0])
    self.assertFalse(mask[40, 0])
    self.assertEqual(quality, {"short_intervals": 1, "long_intervals": 1})

  def test_heading_invariance(self):
    q = qd = np.zeros((3, 29), dtype=np.float32)
    pose = np.zeros((3, 7), dtype=np.float32)
    pose[:, 2], pose[:, 3] = 0.8, 1
    vel = np.zeros((3, 6), dtype=np.float32)
    vel[:, 0], vel[:, 5] = 1, 0.2
    original = state_features(q, qd, pose, vel, 0)
    pose[:, 3], pose[:, 6] = np.sqrt(0.5), np.sqrt(0.5)
    pose[:, :2] += 100
    vel[:, 0], vel[:, 1] = 0, 1
    np.testing.assert_allclose(state_features(q, qd, pose, vel, 0), original, atol=1e-6)

  def test_shapes_gradients_empty_masks_and_state_roundtrip(self):
    cfg = ModelConfig(hidden=(32, 16), predict_velocity=True)
    data = MotionDataset(self.cache, cfg)
    split = data.split(42)
    model = MotionContactMLP(cfg, *data.normalization(split["train"]))
    batch = data.batch(data.sample(split["train"], 8, np.random.default_rng(42)))
    pred = model.predict(batch["history"], batch["command"])
    self.assertEqual(pred["joint_pos"].shape, (8, 20, 29))
    self.assertEqual(pred["joint_vel"].shape, (8, 20, 29))
    self.assertEqual(pred["contact_probability"].shape, (8, 20, 2))
    self.assertTrue(((pred["time"] >= 0) & (pred["time"] <= 2)).all())
    batch["contact_mask"][:] = batch["time_mask"][:] = batch["probability_mask"][:] = (
      False
    )
    loss, _ = training_loss(model, batch)
    self.assertTrue(torch.isfinite(loss))
    loss.backward()
    self.assertTrue(
      all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    )
    copy = MotionContactMLP(cfg)
    copy.load_state_dict(model.state_dict())
    torch.testing.assert_close(
      copy(batch["history"], batch["command"])["joint_pos"], pred["joint_pos"]
    )

  def test_cache_resume_and_source_change_guard(self):
    prepare(self.source, self.cache, resume=True)
    with self.assertRaises(FileExistsError):
      prepare(self.source, self.cache)
    with self.assertRaisesRegex(ValueError, "changed"):
      prepare(self.source, self.cache, resume=True, min_stride_s=0.4)

  def test_optimizer_resume_matches_uninterrupted_training(self):
    def run(folder, steps, resume=None):
      args = [
        sys.executable,
        "-B",
        "-m",
        "src.tasks.motion_prior.train",
        "--cache",
        str(self.cache),
        "--output",
        str(folder),
        "--steps",
        str(steps),
        "--batch-size",
        "8",
        "--hidden",
        "16",
        "--eval-every",
        "1",
        "--validation-samples",
        "8",
        "--threads",
        "1",
        "--device",
        "cpu",
      ]
      if resume:
        args += ["--resume", str(resume)]
      result = subprocess.run(
        args, capture_output=True, text=True, env=os.environ.copy(), check=False
      )
      self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    full, resumed = self.folder / "full", self.folder / "resumed"
    run(full, 2)
    run(resumed, 1)
    run(resumed, 2, resumed / "last.pt")
    a = torch.load(full / "last.pt", weights_only=True)
    b = torch.load(resumed / "last.pt", weights_only=True)
    self.assertEqual(a["step"], b["step"])
    for name in a["model"]:
      torch.testing.assert_close(a["model"][name], b["model"][name], rtol=0, atol=0)
    record = json.loads((full / "metrics.jsonl").read_text().splitlines()[-1])[
      "validation"
    ]
    self.assertEqual(record["clips"], len(a["split"]["validation"]))
    self.assertEqual(sum(c["samples"] for c in record["per_clip"]), record["samples"])
    weighted = (
      sum(c["samples"] * c["pose_mae_rad"] for c in record["per_clip"])
      / record["samples"]
    )
    self.assertAlmostEqual(weighted, record["pose_mae_rad"], places=7)
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = EventAccumulator(str(resumed / "tensorboard")).Reload()
    self.assertEqual(
      [e.step for e in events.Scalars("validation/pose_mae_rad")], [0, 1, 2]
    )
    self.assertEqual(events.Scalars("train/loss")[-1].step, 2)

  def test_epoch_cli_and_resume_legacy_checkpoint(self):
    folder = self.folder / "epochs"
    common = [
      sys.executable,
      "-B",
      "-m",
      "src.tasks.motion_prior.train",
      "--cache",
      str(self.cache),
      "--output",
      str(folder),
      "--batch-size",
      "32",
      "--hidden",
      "16",
      "--validation-samples",
      "8",
      "--threads",
      "1",
      "--device",
      "cpu",
      "--no-tensorboard",
    ]
    result = subprocess.run(
      common + ["--steps", "2", "--eval-every", "1"],
      capture_output=True,
      text=True,
      check=False,
    )
    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
    snapshot = torch.load(folder / "last.pt", weights_only=True)
    # Simulate checkpoints written before epoch/progress metadata existed.
    for key in ("epoch", "samples_seen", "training_budget"):
      snapshot.pop(key, None)
    torch.save(snapshot, folder / "legacy.pt")
    result = subprocess.run(
      common
      + [
        "--epochs",
        "1",
        "--eval-every-epochs",
        "0.5",
        "--resume",
        str(folder / "legacy.pt"),
      ],
      capture_output=True,
      text=True,
      check=False,
    )
    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
    snapshot = torch.load(folder / "last.pt", weights_only=True)
    run = json.loads((folder / "run.json").read_text())
    anchors = run["training_budget"]["anchors_per_epoch"]
    self.assertGreaterEqual(snapshot["samples_seen"], anchors)
    self.assertLess(snapshot["samples_seen"] - anchors, 32)
    self.assertEqual(snapshot["samples_seen"], snapshot["step"] * 32)
    self.assertGreaterEqual(snapshot["epoch"], 1)
    self.assertEqual(
      run["validation_schedule"], {"every_steps": None, "every_epochs": 0.5}
    )
    records = [
      json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()
    ]
    self.assertEqual(records[-1]["epoch"], snapshot["epoch"])


if __name__ == "__main__":
  unittest.main()
