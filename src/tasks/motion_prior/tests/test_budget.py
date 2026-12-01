"""Batch-independent epoch budgets, legacy steps and validation boundaries."""

import unittest

from src.tasks.motion_prior.budget import TrainingBudget, ValidationSchedule


class BudgetTests(unittest.TestCase):
  def test_epoch_budget_changes_steps_with_batch_size(self):
    for batch, steps in ((4, 75), (16, 19), (64, 5)):
      budget = TrainingBudget.resolve(
        epochs=3, steps=None, anchors=100, batch_size=batch
      )
      self.assertEqual(budget.target_steps, steps)
      self.assertGreaterEqual(steps * batch, 300)
      self.assertLess(steps * batch - 300, batch)
      self.assertEqual(budget.to_dict()["target_samples"], steps * batch)

  def test_legacy_default_and_old_checkpoint_progress(self):
    legacy = TrainingBudget.resolve(
      epochs=None, steps=1000, anchors=100, batch_size=8, completed_steps=999
    )
    self.assertEqual(legacy.mode, "steps")
    self.assertEqual(legacy.target_steps, 1000)
    self.assertEqual(ValidationSchedule(legacy).every_steps, 500)
    default = TrainingBudget.resolve(epochs=None, steps=None, anchors=100, batch_size=8)
    self.assertEqual(default.epochs_requested, 10)
    self.assertEqual(ValidationSchedule(default).every_epochs, 1)
    resumed = TrainingBudget.resolve(
      epochs=10, steps=None, anchors=100, batch_size=8, completed_steps=100
    )
    self.assertEqual(resumed.epoch(100), 8)
    with self.assertRaises(ValueError):
      TrainingBudget.resolve(
        epochs=8, steps=None, anchors=100, batch_size=8, completed_steps=100
      )

  def test_epoch_validation_crossings_and_final_step(self):
    budget = TrainingBudget.resolve(epochs=3, steps=None, anchors=100, batch_size=16)
    schedule = ValidationSchedule(budget)
    self.assertEqual([s for s in range(1, 20) if schedule.due(s)], [7, 13, 19])
    # Validation after a mid-epoch resume uses the global epoch boundary.
    self.assertEqual([s for s in range(10, 20) if schedule.due(s)], [13, 19])
    small = TrainingBudget.resolve(epochs=1, steps=None, anchors=100, batch_size=16)
    interval = ValidationSchedule(small, every_epochs=0.25)
    self.assertEqual([s for s in range(1, 8) if interval.due(s)], [2, 4, 5, 7])

  def test_invalid_or_conflicting_budgets(self):
    for epochs in (0, -1, float("nan"), float("inf")):
      with self.assertRaises(ValueError):
        TrainingBudget.resolve(epochs=epochs, steps=None, anchors=100, batch_size=8)
    with self.assertRaises(ValueError):
      TrainingBudget.resolve(epochs=1, steps=100, anchors=100, batch_size=8)
    budget = TrainingBudget.resolve(epochs=1, steps=None, anchors=100, batch_size=8)
    for interval in (0, -1, float("nan")):
      with self.assertRaises(ValueError):
        ValidationSchedule(budget, every_epochs=interval)
    with self.assertRaises(ValueError):
      ValidationSchedule(budget, every_steps=10, every_epochs=1)


if __name__ == "__main__":
  unittest.main()
