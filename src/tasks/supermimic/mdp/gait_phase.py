"""Velocity-conditioned gait phase table, phase integrator, and differentiable feet_gait reward."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch
from torch import Tensor

from ..config.task_cfg import STEP_DT
from ..config.velocity_cfg import VelocityConfig
from .variable_posture import _axis_brackets

SCHEMA_VERSION = 1


class GaitPhaseTable:
  """Command-conditioned (period, stance_ratio) lookup with 3D trilinear interpolation."""

  def __init__(
    self,
    axes: tuple[Tensor, Tensor, Tensor],
    period: Tensor,
    stance_ratio: Tensor,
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
    per = torch.as_tensor(period, dtype=torch.float32, device=device)
    stance = torch.as_tensor(stance_ratio, dtype=torch.float32, device=device)
    if per.shape != grid_shape or stance.shape != grid_shape:
      raise ValueError(
        f"Expected gait grid shape {grid_shape}, got {tuple(per.shape)} and {tuple(stance.shape)}"
      )
    if not torch.isfinite(per).all() or not torch.isfinite(stance).all():
      raise ValueError("Gait phase table contains nonfinite values")
    if (per <= 0).any():
      raise ValueError("Gait period must be strictly positive")
    if ((stance <= 0) | (stance > 1)).any():
      raise ValueError("Gait stance_ratio must lie in (0, 1]")
    if observed_mask is None:
      mask = torch.ones(grid_shape, dtype=torch.bool, device=device)
    else:
      mask = torch.as_tensor(observed_mask, dtype=torch.bool, device=device)
      if mask.shape != grid_shape:
        raise ValueError(
          f"Expected observed_mask shape {grid_shape}, got {tuple(mask.shape)}"
        )
    self.axes = parsed_axes
    self.period = per.contiguous()
    self.stance_ratio = stance.contiguous()
    self.observed_mask = mask.contiguous()
    self.metadata = dict(metadata or {})
    self._packed = torch.stack((self.period, self.stance_ratio), dim=-1).contiguous()

  @property
  def device(self) -> torch.device:
    return self.period.device

  @property
  def grid_shape(self) -> tuple[int, int, int]:
    return tuple(int(ax.numel()) for ax in self.axes)

  def to(self, device: str | torch.device) -> GaitPhaseTable:
    return GaitPhaseTable(
      self.axes,
      self.period,
      self.stance_ratio,
      observed_mask=self.observed_mask,
      metadata=self.metadata,
      device=device,
    )

  def query(self, command: Tensor) -> tuple[Tensor, Tensor]:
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
    packed = self._packed
    c00 = packed[x0, y0, z0] * wz0 + packed[x0, y0, z1] * wz1
    c01 = packed[x0, y1, z0] * wz0 + packed[x0, y1, z1] * wz1
    c10 = packed[x1, y0, z0] * wz0 + packed[x1, y0, z1] * wz1
    c11 = packed[x1, y1, z0] * wz0 + packed[x1, y1, z1] * wz1
    c0 = c00 * wy0 + c01 * wy1
    c1 = c10 * wy0 + c11 * wy1
    interpolated = c0 * wx0 + c1 * wx1
    return interpolated[..., 0], interpolated[..., 1]

  def advance(self, phase: Tensor, command: Tensor, dt: float = STEP_DT) -> Tensor:
    period, _ = self.query(command)
    return (phase + dt / period.clamp_min(1e-3)) % 1.0

  def encode(
    self, phase: Tensor, command: Tensor, cfg: VelocityConfig
  ) -> Tensor:
    angle = phase * (2.0 * math.pi)
    encoded = torch.stack((torch.sin(angle), torch.cos(angle)), dim=-1)
    standing = (command[..., :2].norm(dim=-1) <= cfg.standing_linear_threshold) & (
      command[..., 2].abs() <= cfg.standing_angular_threshold
    )
    return torch.where(standing.unsqueeze(-1), torch.zeros_like(encoded), encoded)

  def expected_stance(
    self,
    phase: Tensor,
    command: Tensor,
    offset: tuple[float, float] = (0.0, 0.5),
  ) -> Tensor:
    _, stance_ratio = self.query(command)
    offsets = phase.new_tensor(offset)
    leg_phase = (phase.unsqueeze(-1) + offsets) % 1.0
    return (leg_phase < stance_ratio.unsqueeze(-1)).float()

  def feet_gait_reward(
    self,
    contact_prob: Tensor,
    phase: Tensor,
    command: Tensor,
    cfg: VelocityConfig,
    offset: tuple[float, float] = (0.0, 0.5),
  ) -> Tensor:
    is_stance = self.expected_stance(phase, command, offset=offset)
    match = (
      is_stance * contact_prob + (1.0 - is_stance) * (1.0 - contact_prob)
    ).mean(dim=-1)
    standing = (command[..., :2].norm(dim=-1) <= cfg.standing_linear_threshold) & (
      command[..., 2].abs() <= cfg.standing_angular_threshold
    )
    return match * (~standing).float()

  def to_dict(self) -> dict:
    return {
      "kind": "supermimic_gait_phase_table",
      "schema_version": SCHEMA_VERSION,
      "axes": [ax.detach().cpu().clone() for ax in self.axes],
      "period": self.period.detach().cpu().clone(),
      "stance_ratio": self.stance_ratio.detach().cpu().clone(),
      "observed_mask": self.observed_mask.detach().cpu().clone(),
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
    device: str | torch.device = "cpu",
  ) -> GaitPhaseTable:
    if payload.get("kind") != "supermimic_gait_phase_table":
      raise ValueError("Expected a supermimic_gait_phase_table checkpoint")
    if payload.get("schema_version") != SCHEMA_VERSION:
      raise ValueError(
        f"Unsupported gait phase schema version: {payload.get('schema_version')}"
      )
    return cls(
      tuple(payload["axes"]),
      payload["period"],
      payload["stance_ratio"],
      observed_mask=payload.get("observed_mask"),
      metadata=payload.get("metadata"),
      device=device,
    )

  @classmethod
  def load(
    cls,
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
  ) -> GaitPhaseTable:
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
    return cls.from_dict(payload, device=device)
