"""Epoch-based budgets for the existing replacement sampler."""

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class TrainingBudget:
  mode: str
  epochs_requested: float | None
  target_steps: int
  anchors_per_epoch: int
  batch_size: int

  @classmethod
  def resolve(cls, *, epochs, steps, anchors, batch_size, completed_steps=0):
    if anchors < 1 or batch_size < 1 or completed_steps < 0:
      raise ValueError(
        "Anchor count/batch must be positive and completed steps nonnegative"
      )
    if epochs is not None and steps is not None:
      raise ValueError("Choose --epochs or --steps, not both")
    if epochs is None and steps is None:
      epochs = 10.0
    if epochs is not None:
      if not math.isfinite(epochs) or epochs <= 0:
        raise ValueError("Epochs must be finite and positive")
      total = math.ceil(epochs * anchors / batch_size)
    else:
      if steps < 1:
        raise ValueError("Steps must be positive")
      total = steps
    if total <= completed_steps:
      raise ValueError(
        f"Training budget ends at step {total}, already at step {completed_steps}; increase total epochs/steps"
      )
    return cls(
      "epochs" if epochs is not None else "steps", epochs, total, anchors, batch_size
    )

  def epoch(self, step):
    return step * self.batch_size / self.anchors_per_epoch

  def to_dict(self):
    return asdict(self) | {
      "target_samples": self.target_steps * self.batch_size,
      "epochs_at_final_batch": self.epoch(self.target_steps),
      "definition": "sampling draws / eligible training anchors; with replacement and standing oversampling",
    }


class ValidationSchedule:
  def __init__(self, budget, *, every_steps=None, every_epochs=None):
    if every_steps is not None and every_epochs is not None:
      raise ValueError("Choose --eval-every or --eval-every-epochs, not both")
    if every_steps is None and every_epochs is None:
      if budget.mode == "epochs":
        every_epochs = 1.0
      else:
        every_steps = 500
    if every_steps is not None and every_steps < 1:
      raise ValueError("Validation step interval must be positive")
    if every_epochs is not None and (
      not math.isfinite(every_epochs) or every_epochs <= 0
    ):
      raise ValueError("Validation epoch interval must be finite and positive")
    self.budget, self.every_steps, self.every_epochs = budget, every_steps, every_epochs

  def due(self, step):
    if step == self.budget.target_steps:
      return True
    if self.every_steps is not None:
      return step % self.every_steps == 0
    # Compare crossed boundaries instead of rounding an interval to optimizer
    # steps, so large batches and partial-epoch resumes cannot skip validation.
    before = self.budget.epoch(step - 1) / self.every_epochs
    after = self.budget.epoch(step) / self.every_epochs
    return math.floor(after + 1e-10) > math.floor(before + 1e-10)

  def to_dict(self):
    return {"every_steps": self.every_steps, "every_epochs": self.every_epochs}
