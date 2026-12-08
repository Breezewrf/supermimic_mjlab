"""Full-body future poses, contact occupancy and next-touchdown heads."""

from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F

from .config import LossConfig, ModelConfig
from .phase import PHASE_SCHEMA


class MotionContactMLP(nn.Module):
  def __init__(
    self,
    config: ModelConfig,
    mean=None,
    std=None,
    command_scale=None,
    *,
    loss_config=None,
    joint_names=None,
  ):
    super().__init__()
    self.config = config
    self.loss_config = loss_config or LossConfig.legacy()
    self.joint_names = joint_names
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
    phase_dim = (config.future_steps + 1) * 4
    self.phase_head = (
      nn.Sequential(nn.Linear(hidden, 128), nn.SiLU(), nn.Linear(128, phase_dim))
      if config.phase_mode != "none"
      else None
    )
    pose_input = hidden + (phase_dim if config.phase_mode == "conditioned" else 0)
    self.pose = nn.Linear(pose_input, config.future_steps * config.num_joints)
    self.contact = nn.Linear(pose_input, config.future_steps * 2)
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

  def forward(self, history, command, *, phase_override=None):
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
    phase = None
    pose_features = latent
    if self.phase_head is not None:
      phase = self.phase_head(latent).reshape(
        *history.shape[:-2], cfg.future_steps + 1, 2, 2
      )
      if phase_override is not None:
        if phase_override.shape != phase.shape:
          raise ValueError("Phase ablation shape mismatch")
        phase = phase_override
      if cfg.phase_mode == "conditioned":
        pose_features = torch.cat((latent, phase.flatten(-3)), -1)
    elif phase_override is not None:
      raise ValueError("Phase override requires a phase model")
    shape = (*history.shape[:-2], cfg.future_steps, cfg.num_joints)
    qscale = self.feature_std[: cfg.num_joints]
    result = {
      "joint_pos": history[..., -1, : cfg.num_joints].unsqueeze(-2)
      + self.pose(pose_features).reshape(shape) * qscale,
      "contact_logits": self.contact(pose_features).reshape(
        *history.shape[:-2], cfg.future_steps, 2
      ),
      "time": self.time(latent).sigmoid() * cfg.horizon_s,
      "target_logits": self.target(latent),
    }
    if phase is not None:
      result["gait_phase_vec"] = phase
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


def time_weights(model, *, current=False):
  cfg = model.loss_config
  weights = torch.where(
    model.future_times <= cfg.short_horizon_s + 1e-6, cfg.short_weight, 1.0
  )
  return torch.cat((weights.new_ones(1), weights)) if current else weights


def pose_loss(model, difference):
  error = F.huber_loss(
    difference / model.feature_std[: model.config.num_joints],
    torch.zeros_like(difference),
    reduction="none",
  )
  groups = model.loss_config.body_weights
  if groups is None:
    per_time = error.mean(-1)
  else:
    if model.joint_names is None:
      raise ValueError("Body-weighted loss requires joint names")
    ids = body_groups(model.joint_names)
    present = [
      (weight, indices)
      for weight, indices in zip(groups, ids.values())
      if indices and weight
    ]
    if not present:
      raise ValueError("No joints with nonzero body loss weight")
    per_time = sum(
      weight * error[..., indices].mean(-1) for weight, indices in present
    ) / sum(w for w, _ in present)
  weights = time_weights(model)
  return (per_time * weights).sum() / (per_time.numel() / len(weights) * weights.sum())


def body_groups(names):
  legs = [
    i for i, n in enumerate(names) if any(k in n for k in ("hip_", "knee_", "ankle_"))
  ]
  waist = [i for i, n in enumerate(names) if n.startswith("waist_")]
  arms = [i for i in range(len(names)) if i not in legs and i not in waist]
  return {"legs": legs, "waist": waist, "arms": arms}


def phase_loss_parts(model, pred, batch):
  error = (pred["gait_phase_vec"] - batch["gait_phase_vec"]).square().mean(-1)
  weights = batch["gait_phase_mask"] * time_weights(model, current=True)[:, None]
  return (error * weights).sum(), weights.sum()


def model_from_payload(payload, device="cpu"):
  if payload.get("version") not in (1, 2):
    raise ValueError("Unsupported checkpoint version")
  config = ModelConfig.from_dict(payload["config"])
  if config.phase_mode != "none" and payload.get("phase_schema") != PHASE_SCHEMA:
    raise ValueError("Unsupported gait phase schema")
  model = MotionContactMLP(
    config,
    loss_config=LossConfig.from_dict(payload["loss_config"])
    if "loss_config" in payload
    else LossConfig.legacy(),
    joint_names=payload.get("joint_names"),
  )
  model.load_state_dict(payload["model"])
  return model.to(device)


def initialize_from_payload(model, payload):
  old = model_from_payload(payload)
  if old.joint_names != model.joint_names or {
    k: v for k, v in old.config.to_dict().items() if k != "phase_mode"
  } != {k: v for k, v in model.config.to_dict().items() if k != "phase_mode"}:
    raise ValueError("Initialization requires matching joints, trunk and time grid")
  state = model.state_dict()
  for key, value in old.state_dict().items():
    if key in ("pose.weight", "contact.weight") and state[key].shape != value.shape:
      if state[key].shape[1] < value.shape[1]:
        raise ValueError("Cannot remove conditioned phase inputs during initialization")
      state[key].zero_()
      state[key][:, : value.shape[1]] = value
    else:
      if key not in state or state[key].shape != value.shape:
        raise ValueError(f"Incompatible initialization tensor: {key}")
      state[key] = value
  model.load_state_dict(state)


def training_loss(model, batch):
  cfg = model.config
  pred = model(batch["history"], batch["command"])
  position = pose_loss(model, pred["joint_pos"] - batch["joint_pos"])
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
  terms = {
    "position": position,
    "velocity": velocity,
    "contact": occupancy,
    "time": timing,
    "target_probability": probability,
  }
  if cfg.phase_mode != "none":
    numerator, denominator = phase_loss_parts(model, pred, batch)
    phase = numerator / denominator.clamp_min(1e-8)
    terms["phase"] = phase
    loss = loss + model.loss_config.phase_weight * phase
  return loss, terms
