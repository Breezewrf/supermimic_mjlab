"""Causal histories, fixed future grids and clip-level holdouts from mmap arrays."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .config import ModelConfig
from .phase import PHASE_SCHEMA


def data_identity(specification):
  """Stable source identity across legacy/phase cache schema upgrades."""
  return {
    key: specification[key]
    for key in ("extraction_sha256", "joint_names", "fps", "features", "ground_z")
  } | {
    "clips": [
      {key: c[key] for key in ("name", "frames", "command")}
      for c in specification["clips"]
    ]
  }


class MotionDataset:
  def __init__(self, path, config: ModelConfig):
    self.path = Path(path)
    self.metadata = json.loads((self.path / "metadata.json").read_text())
    if not self.metadata["complete"]:
      raise ValueError("Cache preparation is incomplete")
    self.specification = self.metadata["specification"]
    self.config = config
    self.clips = self.specification["clips"]
    self.joint_names = self.specification["joint_names"]
    if (
      len(self.joint_names) != config.num_joints
      or self.specification["fps"] != config.fps
    ):
      raise ValueError("Cache/config joint count or fps mismatch")
    self.arrays = {
      key: np.load(self.path / f"{key}.npy", mmap_mode="r", allow_pickle=False)
      for key in (
        "features",
        "contact",
        "contact_valid",
        "next_frame",
        "time_valid",
        "standing",
      )
    }
    if config.phase_mode != "none":
      if self.specification.get("phase_schema") != PHASE_SCHEMA:
        raise ValueError("Phase model requires a --phase cache (td_linear_v1)")
      for key in ("gait_phase", "gait_phase_valid"):
        self.arrays[key] = np.load(
          self.path / f"{key}.npy", mmap_mode="r", allow_pickle=False
        )
    self.offsets = np.array([c["offset"] for c in self.clips], dtype=np.int64)
    self.stops = self.offsets + np.array([c["frames"] for c in self.clips])
    self.starts = self.offsets + config.history - 1
    self.ends = self.stops - config.horizon_frames - 1
    self.commands = np.asarray([c["command"] for c in self.clips], dtype=np.float32)
    if (self.starts > self.ends).any():
      raise ValueError("Clip too short for history plus prediction horizon")

  @property
  def fingerprint(self):
    return self.metadata["fingerprint"]

  def split(self, seed):
    # All takes sharing a command stay together, even in a future larger corpus.
    groups = {}
    for index, command in enumerate(self.commands):
      groups.setdefault(tuple(np.round(command, 6)), []).append(index)
    standing = [i for i, c in enumerate(self.commands) if np.linalg.norm(c) < 1e-6]
    moving = [key for key in groups if np.linalg.norm(key) >= 1e-6]
    if len(moving) < 3:
      raise ValueError("Need at least three moving command groups")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(moving))
    n_test = max(1, round(len(moving) * 0.1))
    n_val = max(1, round(len(moving) * 0.1))
    slices = {
      "test": order[:n_test],
      "validation": order[n_test : n_test + n_val],
      "train": order[n_test + n_val :],
    }
    result = {
      key: sorted(i for g in positions for i in groups[moving[g]])
      for key, positions in slices.items()
    }
    result["train"] = sorted(result["train"] + standing)
    result["seed"] = seed
    result["fingerprint"] = self.fingerprint
    result["standing_evaluation"] = (
      "zero-command clip belongs to train; standing metrics are training diagnostics"
    )
    return result

  def sample(self, clip_ids, size, rng, *, standing_probability=0.0):
    chosen = rng.choice(clip_ids, size=size)
    static = [i for i in clip_ids if np.linalg.norm(self.commands[i]) < 1e-6]
    if static and standing_probability:
      flags = rng.random(size) < standing_probability
      chosen[flags] = rng.choice(static, size=int(flags.sum()))
    return rng.integers(self.starts[chosen], self.ends[chosen] + 1)

  def evaluation_anchors(self, clip_ids, max_samples=4096):
    if not clip_ids:
      return np.empty(0, dtype=np.int64)
    stride = max(1, round(self.config.fps * 0.5))
    anchors = np.concatenate(
      [np.arange(self.starts[i], self.ends[i] + 1, stride) for i in clip_ids]
    )
    if max_samples and len(anchors) > max_samples:
      anchors = anchors[np.linspace(0, len(anchors) - 1, max_samples, dtype=int)]
    return anchors

  def batch(self, anchors, device="cpu"):
    anchors = np.asarray(anchors, dtype=np.int64)
    clip_ids = np.searchsorted(self.stops, anchors, side="right")
    if (
      (clip_ids >= len(self.clips)).any()
      or (anchors < self.starts[clip_ids]).any()
      or (anchors > self.ends[clip_ids]).any()
    ):
      raise ValueError("Anchor crosses a clip boundary or lacks history/future")
    cfg, arrays = self.config, self.arrays
    history_ids = anchors[:, None] + np.arange(1 - cfg.history, 1)
    future_ids = (
      anchors[:, None] + np.arange(1, cfg.future_steps + 1) * cfg.spacing_frames
    )
    future = arrays["features"][future_ids]
    next_frame = arrays["next_frame"][anchors]
    presence = (next_frame >= 0) & (next_frame - anchors[:, None] <= cfg.horizon_frames)
    time = np.where(presence, (next_frame - anchors[:, None]) / cfg.fps, 0).astype(
      np.float32
    )
    standing = arrays["standing"][anchors]
    presence[standing] = True
    time[standing] = 0
    valid = np.array(arrays["time_valid"][anchors], copy=True)
    valid[standing] = True
    values = {
      "history": arrays["features"][history_ids],
      "command": self.commands[clip_ids],
      "joint_pos": future[..., : cfg.num_joints],
      "joint_vel": future[..., cfg.num_joints : 2 * cfg.num_joints],
      "contact": arrays["contact"][future_ids].astype(np.float32),
      "contact_mask": arrays["contact_valid"][future_ids],
      "time": time,
      "target_probability": presence.astype(np.float32),
      "probability_mask": valid,
      "time_mask": valid & presence,
      "standing": standing,
    }
    if cfg.phase_mode != "none":
      indices = np.concatenate((anchors[:, None], future_ids), axis=1)
      angle = 2 * np.pi * arrays["gait_phase"][indices]
      valid = arrays["gait_phase_valid"][indices]
      static = np.broadcast_to(arrays["standing"][indices][..., None], valid.shape)
      vectors = np.stack((np.sin(angle), np.cos(angle)), axis=-1)
      values.update(
        gait_phase_vec=np.where(valid[..., None], vectors, 0).astype(np.float32),
        gait_phase_mask=valid | static,
        gait_phase_valid=valid,
        gait_phase_standing=static,
      )
    return {
      key: torch.from_numpy(np.ascontiguousarray(value)).to(device)
      for key, value in values.items()
    }

  def normalization(self, train_clips):
    feature = self.arrays["features"]
    total = np.zeros(self.config.feature_dim, dtype=np.float64)
    square = np.zeros_like(total)
    count = 0
    for i in train_clips:
      for start in range(int(self.offsets[i]), int(self.stops[i]), 65536):
        value = np.asarray(
          feature[start : min(start + 65536, self.stops[i])], dtype=np.float64
        )
        total += value.sum(axis=0)
        square += np.square(value).sum(axis=0)
        count += len(value)
    mean = total / count
    std = np.sqrt(np.maximum(square / count - mean**2, 0))
    floor = np.full(self.config.feature_dim, 0.01)
    floor[: self.config.num_joints] = 0.05
    floor[self.config.num_joints : 2 * self.config.num_joints] = 0.2
    return (
      mean.astype(np.float32),
      np.maximum(std, floor).astype(np.float32),
      np.maximum(np.abs(self.commands[train_clips]).max(axis=0), 0.1).astype(
        np.float32
      ),
    )
