"""Full-body future poses, contact occupancy and next-touchdown heads."""

from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig


class MotionContactMLP(nn.Module):
  def __init__(self, config: ModelConfig, mean=None, std=None, command_scale=None):
    super().__init__()
    self.config = config
    self.register_buffer(
      "feature_mean",
      torch.zeros(config.feature_dim)
      if mean is None
      else torch.as_tensor(mean).clone(),
    )
    self.register_buffer(
      "feature_std",
      torch.ones(config.feature_dim) if std is None else torch.as_tensor(std).clone(),
    )
    self.register_buffer(
      "command_scale",
      torch.ones(3)
      if command_scale is None
      else torch.as_tensor(command_scale).clone(),
    )
    self.register_buffer(
      "future_times",
      torch.arange(1, config.future_steps + 1).float() * config.spacing_s,
    )
    layers = []
    dimensions = (config.history * config.feature_dim + 3, *config.hidden)
    for left, right in pairwise(dimensions):
      layers.extend((nn.Linear(left, right), nn.SiLU()))
    self.trunk = nn.Sequential(*layers)
    hidden = config.hidden[-1]
    self.pose = nn.Linear(hidden, config.future_steps * config.num_joints)
    self.contact = nn.Linear(hidden, config.future_steps * 2)
    self.time = nn.Linear(hidden, 2)
    self.target = nn.Linear(hidden, 2)
    self.velocity = (
      nn.Linear(hidden, config.future_steps * config.num_joints)
      if config.predict_velocity
      else None
    )
    # Start at the current-pose baseline; other heads retain trainable gradients.
    nn.init.zeros_(self.pose.weight)
    nn.init.zeros_(self.pose.bias)

  def forward(self, history, command):
    cfg = self.config
    if history.shape[-2:] != (cfg.history, cfg.feature_dim) or command.shape != (
      *history.shape[:-2],
      3,
    ):
      raise ValueError("History/command shape does not match model schema")
    normalized = (history - self.feature_mean) / self.feature_std
    latent = self.trunk(
      torch.cat((normalized.flatten(-2), command / self.command_scale), dim=-1)
    )
    shape = (*history.shape[:-2], cfg.future_steps, cfg.num_joints)
    qscale = self.feature_std[: cfg.num_joints]
    result = {
      "joint_pos": history[..., -1, : cfg.num_joints].unsqueeze(-2)
      + self.pose(latent).reshape(shape) * qscale,
      "contact_logits": self.contact(latent).reshape(
        *history.shape[:-2], cfg.future_steps, 2
      ),
      "time": self.time(latent).sigmoid() * cfg.horizon_s,
      "target_logits": self.target(latent),
    }
    if self.velocity is not None:
      result["joint_vel"] = (
        self.feature_mean[cfg.num_joints : 2 * cfg.num_joints]
        + self.velocity(latent).reshape(shape)
        * self.feature_std[cfg.num_joints : 2 * cfg.num_joints]
      )
    return result

  @torch.no_grad()
  def predict(self, history, command):
    result = self(history, command)
    return {
      **{key: value for key, value in result.items() if not key.endswith("logits")},
      "contact_probability": result["contact_logits"].sigmoid(),
      "target_probability": result["target_logits"].sigmoid(),
    }


def masked_mean(value, mask):
  return (value * mask).sum() / mask.sum().clamp_min(1)


def training_loss(model, batch):
  cfg = model.config
  pred = model(batch["history"], batch["command"])
  position = F.huber_loss(
    (pred["joint_pos"] - batch["joint_pos"]) / model.feature_std[: cfg.num_joints],
    torch.zeros_like(pred["joint_pos"]),
  )
  occupancy = masked_mean(
    F.binary_cross_entropy_with_logits(
      pred["contact_logits"], batch["contact"], reduction="none"
    ),
    batch["contact_mask"],
  )
  timing = masked_mean(
    F.huber_loss(
      pred["time"] / cfg.horizon_s, batch["time"] / cfg.horizon_s, reduction="none"
    ),
    batch["time_mask"],
  )
  probability = masked_mean(
    F.binary_cross_entropy_with_logits(
      pred["target_logits"], batch["target_probability"], reduction="none"
    ),
    batch["probability_mask"],
  )
  velocity = position.new_zeros(())
  if cfg.predict_velocity:
    velocity = F.huber_loss(
      (pred["joint_vel"] - batch["joint_vel"])
      / model.feature_std[cfg.num_joints : 2 * cfg.num_joints],
      torch.zeros_like(pred["joint_vel"]),
    )
  loss = position + 0.25 * velocity + 0.5 * occupancy + 0.5 * timing + 0.1 * probability
  return loss, {
    "position": position,
    "velocity": velocity,
    "contact": occupancy,
    "time": timing,
    "target_probability": probability,
  }
