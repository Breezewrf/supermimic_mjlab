"""Event-file content, replay/purge semantics and detached window averages."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from src.tasks.motion_prior.tensorboard import TensorBoardLogger, TrainingWindow


class TensorBoardTests(unittest.TestCase):
  def test_history_backfill_and_resume_purge(self):
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder)
      metrics = {
        "pose_mae_rad": 0.1,
        "pose_mae_per_horizon_rad": [0.1, 0.2],
        "pose_mae_per_joint_rad": [0.1],
        "time_mae_per_foot_ms": [10.0, None],
        "contact": {"f1": 0.9},
      }
      records = [
        {"step": 0, "validation": metrics},
        {"step": 10, "validation": metrics, "train": {"loss": 0.5}},
      ]
      (path / "metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n"
      )
      (path / "train_metrics.jsonl").write_text(
        json.dumps({"step": 5, "train": {"loss": 0.4}}) + "\n"
      )
      logger = TensorBoardLogger(
        path, {"spacing_s": 0.1}, ["left_knee"], through_step=10
      )
      logger.close()
      events = EventAccumulator(str(path / "tensorboard")).Reload()
      self.assertEqual(
        [e.step for e in events.Scalars("validation/pose_mae_rad")], [0, 10]
      )
      self.assertAlmostEqual(events.Scalars("train_snapshot/loss")[0].value, 0.5)
      self.assertAlmostEqual(events.Scalars("train/loss")[0].value, 0.4, places=6)
      self.assertIn("validation/horizon/0.200s/pose_mae_rad", events.Tags()["scalars"])
      self.assertIn("validation/time/left_mae_ms", events.Tags()["scalars"])
      self.assertNotIn("validation/time/right_mae_ms", events.Tags()["scalars"])
      # Replay is idempotent; resuming step 5 must hide stale step 10 events.
      logger = TensorBoardLogger(
        path, {"spacing_s": 0.1}, ["left_knee"], through_step=5
      )
      logger.close()
      events = EventAccumulator(str(path / "tensorboard")).Reload()
      self.assertEqual([e.step for e in events.Scalars("validation/pose_mae_rad")], [0])
      self.assertEqual([e.step for e in events.Scalars("train/loss")], [5])

  def test_training_window_means_and_gradient_max(self):
    window = TrainingWindow()
    window.add(
      torch.tensor(1.0, requires_grad=True),
      {"position": torch.tensor(0.5, requires_grad=True)},
      torch.tensor(2.0),
    )
    window.add(
      torch.tensor(3.0, requires_grad=True),
      {"position": torch.tensor(1.5, requires_grad=True)},
      torch.tensor(4.0),
    )
    self.assertFalse(window.total.requires_grad)
    metrics = window.finish(step=100, batch_size=10, eligible_anchors=1000, lr=3e-4)
    self.assertEqual(metrics["loss"], 2)
    self.assertEqual(metrics["position"], 1)
    self.assertEqual(metrics["grad_norm"], 3)
    self.assertEqual(metrics["grad_norm_max"], 4)
    self.assertEqual(metrics["window_steps"], 2)
    self.assertEqual(metrics["sampling_passes_equivalent"], 1)
    self.assertEqual(metrics["epoch"], 1)
    with self.assertRaises(ValueError):
      window.finish(step=100, batch_size=10, eligible_anchors=1000, lr=3e-4)


if __name__ == "__main__":
  unittest.main()
