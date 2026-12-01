"""Explicit input/output schema for the supervised motion prior."""

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelConfig:
  num_joints: int = 29
  history: int = 10
  fps: float = 50.0
  horizon_s: float = 2.0
  spacing_s: float = 0.1
  hidden: tuple[int, ...] = (512, 256, 256)
  predict_velocity: bool = False

  def __post_init__(self):
    if (
      self.num_joints < 1 or self.history < 1 or not self.hidden or min(self.hidden) < 1
    ):
      raise ValueError("Joint, history and hidden dimensions must be positive")
    if not all(
      math.isfinite(v) and v > 0 for v in (self.fps, self.horizon_s, self.spacing_s)
    ):
      raise ValueError("Timing parameters must be finite and positive")
    for value in (
      self.horizon_s * self.fps,
      self.spacing_s * self.fps,
      self.horizon_s / self.spacing_s,
    ):
      if not math.isclose(value, round(value), abs_tol=1e-6):
        raise ValueError("Prediction grid must align with source frames")
    if self.spacing_s > self.horizon_s:
      raise ValueError("Prediction spacing exceeds horizon")

  @property
  def feature_dim(self):
    return 2 * self.num_joints + 10

  @property
  def future_steps(self):
    return round(self.horizon_s / self.spacing_s)

  @property
  def horizon_frames(self):
    return round(self.horizon_s * self.fps)

  @property
  def spacing_frames(self):
    return round(self.spacing_s * self.fps)

  def to_dict(self):
    return asdict(self)

  @classmethod
  def from_dict(cls, values):
    return cls(**(values | {"hidden": tuple(values["hidden"])}))
