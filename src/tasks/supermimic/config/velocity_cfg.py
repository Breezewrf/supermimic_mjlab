"""Velocity interface settings, independent of motion observation options."""

import math
from dataclasses import dataclass


POSTURE_GROUPS = ("lower", "waist", "arms")
POSTURE_FIELDS = tuple(
  f"variable_posture_{group}_{suffix}"
  for group in POSTURE_GROUPS
  for suffix in ("weight", "min_std")
)


@dataclass(frozen=True)
class VelocityConfig:
  command_scale: tuple[float, float, float] = (2.0, 1.32, 3.35)
  initial_ranges: tuple[tuple[float, float], ...] = (
    (-0.5, 1.0),
    (-0.5, 0.5),
    (-1.0, 1.0),
  )
  final_ranges: tuple[tuple[float, float], ...] = (
    (-1.5, 2.0),
    (-1.32, 1.32),
    (-3.35, 3.35),
  )
  curriculum_steps: int = 5_000
  resampling_time_range: tuple[float, float] = (3.0, 8.0)
  randomize_initial_episode_progress: bool = True
  reference_probability: float = 0.5
  standing_probability: float = 0.1
  axis_command_probability: float = 0.0
  command_deadband: float = 0.0
  standing_reset_probability: float = 0.5
  min_height: float = 0.35
  tilt_degrees: float = 70.0
  height_softness: float = 0.02
  tilt_softness: float = 0.04
  stand_still_weight: float = 0.0
  stand_still_reference: str = "unitree"
  self_collision_weight: float = -1.0
  standing_linear_threshold: float = 0.1
  standing_angular_threshold: float = 0.1
  tracking_vertical_weight: float = 0.0
  tracking_angular_xy_weight: float = 0.0
  alignment_weight: float = 0.1
  warmup_updates: int = 500
  variable_posture_lower_weight: float = 0.5
  variable_posture_waist_weight: float = 0.2
  variable_posture_arms_weight: float = 0.3
  variable_posture_lower_min_std: float = 0.1
  variable_posture_waist_min_std: float = 0.1
  variable_posture_arms_min_std: float = 0.1
  # A numeric global weight identifies a legacy full-body checkpoint.
  variable_posture_weight: float | None = None
  variable_posture_min_std: float = 0.05
  variable_posture_upper_min: float | None = None
  feet_gait_weight: float = 0.0
  gait_phase_offset: tuple[float, float] = (0.0, 0.5)

  def __post_init__(self):
    for group in POSTURE_GROUPS:
      floor = getattr(self, f"variable_posture_{group}_min_std")
      if not math.isfinite(floor) or floor <= 0:
        raise ValueError(f"variable_posture_{group}_min_std must be positive and finite")
    if self.variable_posture_upper_min is not None and (
      not math.isfinite(self.variable_posture_upper_min)
      or self.variable_posture_upper_min <= 0
    ):
      raise ValueError("variable_posture_upper_min must be positive and finite")
    if self.stand_still_reference not in ("motionbrick", "unitree"):
      raise ValueError("stand_still_reference must be motionbrick or unitree")
    if len(self.command_scale) != 3 or any(
      not math.isfinite(x) or x <= 0 for x in self.command_scale
    ):
      raise ValueError("command_scale must contain three positive finite scales")
    for ranges in (self.initial_ranges, self.final_ranges):
      if len(ranges) != 3 or any(
        len(r) != 2 or not all(map(math.isfinite, r)) or r[0] > r[1] for r in ranges
      ):
        raise ValueError("Command ranges must contain three finite intervals")
    for probability in (
      self.reference_probability,
      self.standing_probability,
      self.axis_command_probability,
      self.standing_reset_probability,
    ):
      if not 0 <= probability <= 1:
        raise ValueError("Probabilities must be in [0, 1]")
    if (
      len(self.resampling_time_range) != 2
      or not all(map(math.isfinite, self.resampling_time_range))
      or not 0 < self.resampling_time_range[0] <= self.resampling_time_range[1]
    ):
      raise ValueError("Command holding times must be positive finite seconds")
    if any(
      type(steps) is not int or steps < 0
      for steps in (self.curriculum_steps, self.warmup_updates)
    ):
      raise ValueError("Invalid velocity schedule")
    if any(
      not math.isfinite(value) or value < 0
      for value in (
        self.command_deadband,
        self.tracking_vertical_weight,
        self.tracking_angular_xy_weight,
        self.variable_posture_weight or 0.0,
        self.variable_posture_lower_weight,
        self.variable_posture_waist_weight,
        self.variable_posture_arms_weight,
        self.feet_gait_weight,
      )
    ):
      raise ValueError(
        "Command deadband and tracking weights must be finite and nonnegative"
      )
    if len(self.gait_phase_offset) != 2 or any(
      not math.isfinite(value) or not 0 <= value < 1
      for value in self.gait_phase_offset
    ):
      raise ValueError("gait_phase_offset must contain two finite values in [0, 1)")
    if (
      not math.isfinite(self.variable_posture_min_std)
      or self.variable_posture_min_std <= 0
    ):
      raise ValueError("variable_posture_min_std must be positive and finite")
    if self.axis_command_probability and any(
      not low <= 0 <= high
      for ranges in (self.initial_ranges, self.final_ranges)
      for low, high in ranges
    ):
      raise ValueError("Single-axis sampling requires ranges containing zero")
    if (
      not 0 < self.tilt_degrees < 180
      or min(self.min_height, self.height_softness, self.tilt_softness) <= 0
    ):
      raise ValueError("Invalid fall thresholds")
    if self.stand_still_weight > 0 or self.alignment_weight < 0:
      raise ValueError("Invalid velocity loss weights")
    if not math.isfinite(self.self_collision_weight) or self.self_collision_weight > 0:
      raise ValueError("self_collision_weight must be finite and nonpositive")
