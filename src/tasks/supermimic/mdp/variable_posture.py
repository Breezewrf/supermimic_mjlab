"""Differentiable 3D/4D variable-posture table extracted from MotionBrick.

Supports:
  - schema_version 1: 3D (vx, vy, wz) -> (q_mean, q_std) via trilinear interpolation.
  - schema_version 2: 4D (vx, vy, wz, phase) -> (q_mean, q_std) via 3D trilinear
    interpolation in velocity and circular linear interpolation in gait phase [0, 1),
    where phase=0 aligns with left-foot touchdown (matching GaitPhaseTable offset=(0, 0.5)).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import Tensor

from ..config.velocity_cfg import POSTURE_GROUPS, VelocityConfig

SCHEMA_VERSION = 1
PHASE_SCHEMA_VERSION = 2


def _axis_brackets(axis: Tensor, coord: Tensor) -> tuple[Tensor, Tensor, Tensor]:
  clamped = coord.clamp(axis[0], axis[-1])
  if axis.numel() == 1:
    zeros = torch.zeros_like(clamped, dtype=torch.long)
    return zeros, zeros, torch.zeros_like(clamped)
  right = torch.searchsorted(axis, clamped, right=True)
  i0 = (right - 1).clamp(0, axis.numel() - 2)
  i1 = i0 + 1
  span = (axis[i1] - axis[i0]).clamp_min(1e-8)
  weight = ((clamped - axis[i0]) / span).clamp(0.0, 1.0)
  return i0, i1, weight


class VariablePostureTable:
  """Command (and optionally phase) conditioned (q_mean, q_std) differentiable lookup."""

  def __init__(
    self,
    axes: tuple[Tensor, Tensor, Tensor],
    q_mean: Tensor,
    q_std: Tensor,
    joint_names: list[str] | tuple[str, ...],
    *,
    observed_mask: Tensor | None = None,
    metadata: dict | None = None,
    device: str | torch.device = "cpu",
  ):
    if len(axes) != 3:
      raise ValueError("Expected three command axes (vx, vy, wz)")
    parsed_axes = tuple(
      torch.as_tensor(ax, dtype=torch.float32, device=device) for ax in axes
    )
    for ax in parsed_axes:
      if ax.ndim != 1 or ax.numel() < 1 or not torch.isfinite(ax).all():
        raise ValueError("Each command axis must be a nonempty finite 1D tensor")
      if ax.numel() > 1 and not (ax[1:] > ax[:-1]).all():
        raise ValueError("Command axes must be strictly increasing")
    grid_shape = tuple(int(ax.numel()) for ax in parsed_axes)
    mean = torch.as_tensor(q_mean, dtype=torch.float32, device=device)
    std = torch.as_tensor(q_std, dtype=torch.float32, device=device)
    names = list(joint_names)
    if mean.shape != std.shape:
      raise ValueError(
        f"q_mean shape {tuple(mean.shape)} does not match q_std shape {tuple(std.shape)}"
      )
    if mean.ndim == 4:
      expected_shape = (*grid_shape, len(names))
      phase_bins = 0
    elif mean.ndim == 5:
      phase_bins = int(mean.shape[3])
      if phase_bins < 2:
        raise ValueError("4D phase posture table requires at least 2 phase bins")
      expected_shape = (*grid_shape, phase_bins, len(names))
    else:
      raise ValueError(
        f"Expected 4D [Nx,Ny,Nz,J] or 5D [Nx,Ny,Nz,P,J] tensor, got {tuple(mean.shape)}"
      )
    if mean.shape != expected_shape:
      raise ValueError(
        f"Expected posture grid shape {expected_shape}, got {tuple(mean.shape)}"
      )
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
      raise ValueError("Posture table contains nonfinite values")
    if (std < 0).any():
      raise ValueError("Posture std must be nonnegative")
    if observed_mask is None:
      mask = torch.ones(grid_shape, dtype=torch.bool, device=device)
    else:
      mask = torch.as_tensor(observed_mask, dtype=torch.bool, device=device)
      if mask.shape != grid_shape:
        raise ValueError(
          f"Expected observed_mask shape {grid_shape}, got {tuple(mask.shape)}"
        )
    self.axes = parsed_axes
    self.q_mean = mean.contiguous()
    self.q_std = std.contiguous()
    self.joint_names = names
    self._upper_mask = torch.tensor(
      [
        name in ("waist_yaw_joint", "waist_roll_joint")
        or name.startswith(("left_shoulder_", "right_shoulder_"))
        or name in ("left_elbow_joint", "right_elbow_joint")
        for name in names
      ],
      device=mean.device,
      dtype=torch.bool,
    )
    # Rebuild on device transfer and joint selection, including wrist-free G1.
    groups = {
      "lower": ("hip", "knee", "ankle"),
      "waist": ("waist",),
      "arms": ("shoulder", "elbow", "wrist"),
    }
    parts = [
      name.removeprefix("left_").removeprefix("right_").split("_")[0]
      for name in names
    ]
    self._group_indices = {
      group: torch.tensor(
        [i for i, part in enumerate(parts) if part in members],
        device=mean.device,
        dtype=torch.long,
      )
      for group, members in groups.items()
    }
    self.phase_bins = phase_bins
    self.observed_mask = mask.contiguous()
    self.metadata = dict(metadata or {})
    self._packed = torch.cat((self.q_mean, self.q_std), dim=-1).contiguous()

  @property
  def has_phase(self) -> bool:
    return self.phase_bins > 0

  @property
  def device(self) -> torch.device:
    return self.q_mean.device

  @property
  def num_joints(self) -> int:
    return len(self.joint_names)

  @property
  def grid_shape(self) -> tuple[int, int, int]:
    return tuple(int(ax.numel()) for ax in self.axes)

  def to(self, device: str | torch.device) -> VariablePostureTable:
    return VariablePostureTable(
      self.axes,
      self.q_mean,
      self.q_std,
      self.joint_names,
      observed_mask=self.observed_mask,
      metadata=self.metadata,
      device=device,
    )

  def select_joints(
    self, joint_names: list[str] | tuple[str, ...]
  ) -> VariablePostureTable:
    target = list(joint_names)
    if target == self.joint_names:
      return self
    index = {name: i for i, name in enumerate(self.joint_names)}
    missing = [name for name in target if name not in index]
    if missing:
      raise ValueError(f"Variable posture table missing joints: {missing}")
    order = torch.tensor(
      [index[name] for name in target], dtype=torch.long, device=self.device
    )
    return VariablePostureTable(
      self.axes,
      self.q_mean.index_select(-1, order),
      self.q_std.index_select(-1, order),
      target,
      observed_mask=self.observed_mask,
      metadata=self.metadata,
      device=self.device,
    )

  def _trilinear_3d(
    self,
    x0: Tensor,
    x1: Tensor,
    wx0: Tensor,
    wx1: Tensor,
    y0: Tensor,
    y1: Tensor,
    wy0: Tensor,
    wy1: Tensor,
    z0: Tensor,
    z1: Tensor,
    wz0: Tensor,
    wz1: Tensor,
    p: Tensor | None = None,
  ) -> Tensor:
    packed = self._packed
    if p is None:
      c00 = packed[x0, y0, z0] * wz0 + packed[x0, y0, z1] * wz1
      c01 = packed[x0, y1, z0] * wz0 + packed[x0, y1, z1] * wz1
      c10 = packed[x1, y0, z0] * wz0 + packed[x1, y0, z1] * wz1
      c11 = packed[x1, y1, z0] * wz0 + packed[x1, y1, z1] * wz1
    else:
      c00 = packed[x0, y0, z0, p] * wz0 + packed[x0, y0, z1, p] * wz1
      c01 = packed[x0, y1, z0, p] * wz0 + packed[x0, y1, z1, p] * wz1
      c10 = packed[x1, y0, z0, p] * wz0 + packed[x1, y0, z1, p] * wz1
      c11 = packed[x1, y1, z0, p] * wz0 + packed[x1, y1, z1, p] * wz1
    c0 = c00 * wy0 + c01 * wy1
    c1 = c10 * wy0 + c11 * wy1
    return c0 * wx0 + c1 * wx1

  def query(
    self,
    command: Tensor,
    *,
    phase: Tensor | None = None,
    min_std: float = 0.05,
    upper_min: float | None = None,
  ) -> tuple[Tensor, Tensor]:
    if command.shape[-1] != 3:
      raise ValueError(f"Expected command shape [..., 3], got {tuple(command.shape)}")
    ax_x, ax_y, ax_z = self.axes
    x0, x1, wx = _axis_brackets(ax_x, command[..., 0])
    y0, y1, wy = _axis_brackets(ax_y, command[..., 1])
    z0, z1, wz = _axis_brackets(ax_z, command[..., 2])
    wx1 = wx.unsqueeze(-1)
    wy1 = wy.unsqueeze(-1)
    wz1 = wz.unsqueeze(-1)
    wx0 = 1.0 - wx1
    wy0 = 1.0 - wy1
    wz0 = 1.0 - wz1
    if self.has_phase:
      if phase is None:
        raise ValueError(
          "4D phase-conditioned VariablePostureTable requires gait_phase input"
        )
      if phase.shape != command.shape[:-1]:
        raise ValueError(
          f"Expected phase shape {tuple(command.shape[:-1])}, got {tuple(phase.shape)}"
        )
      pos = torch.remainder(phase, 1.0) * self.phase_bins
      floor_pos = torch.floor(pos)
      p0 = floor_pos.long() % self.phase_bins
      p1 = (p0 + 1) % self.phase_bins
      wp1 = (pos - floor_pos).unsqueeze(-1)
      wp0 = 1.0 - wp1
      v0 = self._trilinear_3d(x0, x1, wx0, wx1, y0, y1, wy0, wy1, z0, z1, wz0, wz1, p0)
      v1 = self._trilinear_3d(x0, x1, wx0, wx1, y0, y1, wy0, wy1, z0, z1, wz0, wz1, p1)
      interpolated = v0 * wp0 + v1 * wp1
    else:
      interpolated = self._trilinear_3d(
        x0, x1, wx0, wx1, y0, y1, wy0, wy1, z0, z1, wz0, wz1
      )
    q_mean, q_std = interpolated.split(self.num_joints, dim=-1)
    floor = (
      min_std
      if upper_min is None
      else torch.where(self._upper_mask, upper_min, min_std)
    )
    return q_mean, q_std.clamp_min(floor)

  def reward(
    self,
    q: Tensor,
    command: Tensor,
    *,
    phase: Tensor | None = None,
    min_std: float = 0.05,
    upper_min: float | None = None,
  ) -> Tensor:
    q_mean, q_std = self.query(
      command, phase=phase, min_std=min_std, upper_min=upper_min
    )
    normalized_error_sq = ((q - q_mean) / q_std).square().mean(dim=-1)
    return torch.exp(-normalized_error_sq)

  def grouped_rewards(
    self, q: Tensor, command: Tensor, cfg: VelocityConfig, phase: Tensor | None = None
  ) -> dict[str, Tensor]:
    """Weighted per-group scores before time scaling. Interpolate just once."""
    mean, std = self.query(command, phase=phase, min_std=0.0)
    delta = q - mean
    scores = {}
    for group in POSTURE_GROUPS:
      weight = getattr(cfg, f"variable_posture_{group}_weight")
      if weight == 0:
        continue
      indices = self._group_indices[group]
      if not indices.numel():
        raise ValueError(f"No joints found for posture group {group}")
      floor = getattr(cfg, f"variable_posture_{group}_min_std")
      scale = std.index_select(-1, indices).clamp_min(floor)
      error = delta.index_select(-1, indices) / scale
      scores[f"variable_posture_{group}"] = weight * torch.exp(
        -error.square().mean(dim=-1)
      )
    return scores

  def to_dict(self) -> dict:
    return {
      "kind": "supermimic_variable_posture_table",
      "schema_version": PHASE_SCHEMA_VERSION if self.has_phase else SCHEMA_VERSION,
      "axes": [ax.detach().cpu().clone() for ax in self.axes],
      "q_mean": self.q_mean.detach().cpu().clone(),
      "q_std": self.q_std.detach().cpu().clone(),
      "observed_mask": self.observed_mask.detach().cpu().clone(),
      "joint_names": list(self.joint_names),
      "metadata": dict(self.metadata),
    }

  def save(self, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(self.to_dict(), destination)
    return destination

  @classmethod
  def from_dict(
    cls,
    payload: dict,
    *,
    joint_names: list[str] | tuple[str, ...] | None = None,
    device: str | torch.device = "cpu",
  ) -> VariablePostureTable:
    if payload.get("kind") != "supermimic_variable_posture_table":
      raise ValueError("Expected a supermimic_variable_posture_table checkpoint")
    if payload.get("schema_version") not in (SCHEMA_VERSION, PHASE_SCHEMA_VERSION):
      raise ValueError(
        f"Unsupported variable posture schema version: {payload.get('schema_version')}"
      )
    table = cls(
      tuple(payload["axes"]),
      payload["q_mean"],
      payload["q_std"],
      payload["joint_names"],
      observed_mask=payload.get("observed_mask"),
      metadata=payload.get("metadata"),
      device=device,
    )
    if joint_names is not None:
      table = table.select_joints(joint_names)
    return table

  @classmethod
  def load(
    cls,
    path: str | Path,
    *,
    joint_names: list[str] | tuple[str, ...] | None = None,
    device: str | torch.device = "cpu",
  ) -> VariablePostureTable:
    source_path = Path(path)
    payload = torch.load(source_path, map_location="cpu", weights_only=True)
    digest = hashlib.sha256()
    with source_path.open("rb") as handle:
      for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
    metadata = dict(payload.get("metadata") or {})
    metadata["source_file"] = str(source_path.resolve())
    metadata["source_sha256"] = digest.hexdigest()
    payload = dict(payload)
    payload["metadata"] = metadata
    return cls.from_dict(payload, joint_names=joint_names, device=device)
