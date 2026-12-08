"""Frozen, causal pose targets shared by simulation and imagined rollouts."""

import hashlib
import time

import torch
from torch.nn import functional as F

from ...motion_prior.config import ModelConfig
from ...motion_prior.model import model_from_payload
from ...motion_prior.phase import PHASE_SCHEMA
from ..config.morphology import state_layout
from .state import quat_inverse_apply, yaw_quat


def prior_state_features(state):
  """Match motion_prior.prepare.state_features, using environment-local height."""
  layout = state_layout(state)
  rotation = F.normalize(state[..., 3:7], dim=-1)
  gravity = state.new_tensor([0, 0, -1]).expand(*state.shape[:-1], 3)
  return torch.cat(
    (
      state[..., layout.q],
      state[..., layout.qd],
      quat_inverse_apply(yaw_quat(rotation), state[..., layout.v]),
      quat_inverse_apply(rotation, state[..., layout.w]),
      quat_inverse_apply(rotation, gravity),
      state[..., 2:3],
    ),
    -1,
  )


class MotionPriorReward:
  """Targets are detached; only the physical pose error carries policy gradients."""

  def __init__(self, payload, joint_names, device="cpu", weight=0.1):
    if payload.get("version") not in (1, 2):
      raise ValueError("Unsupported motion prior version")
    cfg = ModelConfig.from_dict(payload["config"])
    if (
      cfg.history != 10
      or cfg.fps != 50
      or cfg.spacing_s != 0.1
      or cfg.horizon_s < 0.6
      or list(payload["joint_names"]) != list(joint_names)
    ):
      raise ValueError(
        "Motion prior requires matching joints, 10 frames, 50 Hz and 0.1 s targets"
      )
    self.model = model_from_payload(payload, device)
    self.model.eval().requires_grad_(False)
    if not all(torch.isfinite(x).all() for x in self.model.state_dict().values()):
      raise ValueError("Nonfinite motion prior checkpoint")
    if (self.model.feature_std <= 0).any() or (self.model.command_scale <= 0).any():
      raise ValueError("Motion prior scales must be positive")
    self.weight = weight
    self.joint_names = list(joint_names)
    self.source = payload.get("source", {})
    self.inference_seconds = 0.0
    self.inference_calls = 0
    self.feature_dim = cfg.feature_dim
    # history, fixed six-pose plan, anchor command, phase/valid/cooldown,
    # command remaining/source/reference motion/reference frame.
    self.critic_dim = 10 * cfg.feature_dim + 6 * cfg.num_joints + 11

  @classmethod
  def load(cls, path, joint_names, device="cpu", weight=0.1):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    digest = hashlib.sha256()
    with open(path, "rb") as source:
      for block in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(block)
    payload["source"] = {"path": str(path), "sha256": digest.hexdigest()}
    return cls(payload, joint_names, device, weight)

  def checkpoint(self):
    return {
      "version": 2,
      "config": self.model.config.to_dict(),
      "loss_config": self.model.loss_config.to_dict(),
      "phase_schema": PHASE_SCHEMA if self.model.config.phase_mode != "none" else None,
      "joint_names": self.joint_names,
      "source": self.source,
      "model": {
        k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
      },
    }

  @torch.no_grad()
  def predict(self, history, command):
    started = time.perf_counter()
    result = self.model(history, command)["joint_pos"][:, :6].detach()
    self.inference_seconds += time.perf_counter() - started
    self.inference_calls += 1
    return result

  def empty(self, state):
    feature = prior_state_features(state)
    count = len(state)
    return {
      "history": feature[:, None].expand(-1, 10, -1).clone(),
      "targets": state.new_zeros(count, 6, self.model.config.num_joints),
      "anchor_command": state.new_zeros(count, 3),
      "phase": torch.zeros(count, device=state.device, dtype=torch.long),
      "cooldown": torch.zeros(count, device=state.device, dtype=torch.long),
      "valid": torch.zeros(count, device=state.device, dtype=torch.bool),
      "count": torch.ones(count, device=state.device, dtype=torch.long),
      "previous_remaining": torch.full(
        (count,), -1, device=state.device, dtype=torch.long
      ),
      "prepared": torch.zeros(count, device=state.device, dtype=torch.bool),
      "refreshed": torch.zeros(count, device=state.device, dtype=torch.bool),
    }

  @torch.no_grad()
  def prepare(self, runtime, command, remaining):
    work = ~runtime["prepared"]
    resampled = runtime["previous_remaining"] == 1
    drift = (
      (command - runtime["anchor_command"]) / self.model.command_scale
    ).abs().amax(-1) > 0.1
    cancel = work & (resampled | (runtime["valid"] & drift))
    runtime["valid"] &= ~cancel
    runtime["cooldown"] = torch.where(cancel, 9, runtime["cooldown"])
    ready = (runtime["count"] >= 10) & (runtime["cooldown"] == 0)
    refresh = work & ready & (~runtime["valid"] | (runtime["phase"] >= 30))
    if refresh.any():
      runtime["targets"][refresh] = self.predict(
        runtime["history"][refresh], command[refresh]
      )
      runtime["anchor_command"][refresh] = command[refresh]
      runtime["phase"][refresh] = 0
      runtime["valid"][refresh] = True
    runtime["previous_remaining"] = remaining.clone()
    runtime["refreshed"] = torch.where(work, refresh, runtime["refreshed"])
    runtime["prepared"].fill_(True)
    return runtime["refreshed"]

  def reward(self, runtime, next_state):
    due = runtime["valid"] & (runtime["phase"] < 30) & ((runtime["phase"] + 1) % 5 == 0)
    index = (runtime["phase"] // 5).clamp(0, 5)
    target = runtime["targets"][
      torch.arange(len(next_state), device=next_state.device), index
    ]
    q = next_state[..., state_layout(next_state).q]
    scale = self.model.feature_std[: q.shape[-1]].clamp_min(0.05)
    error = F.huber_loss(
      (q - target) / scale, torch.zeros_like(q), reduction="none"
    ).mean(-1)
    reward = -self.weight * 0.1 * error * due
    return reward, {
      "prior_reward": reward,
      "prior_pose_mae": (q - target).abs().mean(-1) * due,
      "prior_target_due": due.float(),
      "prior_valid": runtime["valid"].float(),
    }

  def advance(self, runtime, next_state):
    # Keep imagined history differentiable for the terminal critic. Prediction
    # itself always runs without gradients and returns fixed targets.
    runtime["history"] = torch.cat(
      (runtime["history"][:, 1:], prior_state_features(next_state)[:, None]), 1
    )
    runtime["phase"] = (runtime["phase"] + 1).clamp_max(30)
    runtime["cooldown"] = (runtime["cooldown"] - 1).clamp_min(0)
    runtime["count"] = (runtime["count"] + 1).clamp_max(10)
    runtime["prepared"] = torch.zeros_like(runtime["prepared"])

  def critic_features(self, runtime, schedule):
    normalized = (runtime["history"] - self.model.feature_mean) / self.model.feature_std
    qscale = self.model.feature_std[: self.model.config.num_joints].clamp_min(0.05)
    targets = (
      runtime["targets"] - self.model.feature_mean[: self.model.config.num_joints]
    ) / qscale
    # Invalid targets have no semantic meaning; do not expose stale plan values.
    targets = targets * runtime["valid"][:, None, None]
    scalars = torch.stack(
      (runtime["phase"] / 30, runtime["valid"].float(), runtime["cooldown"] / 9), -1
    )
    scheduler = torch.stack(
      (
        schedule["command_remaining"] / 400,
        schedule["command_source"].float(),
        schedule["reference_motion"].float(),
        schedule["reference_frame"] / 1000,
        runtime["count"] / 10,
      ),
      -1,
    )
    return torch.cat(
      (
        normalized.flatten(1),
        targets.flatten(1),
        runtime["anchor_command"] / self.model.command_scale,
        scalars,
        scheduler,
      ),
      -1,
    )

  def replay_metadata(self, runtime):
    return {
      "prior_" + k: runtime[k].clone()
      for k in ("phase", "cooldown", "valid", "anchor_command", "previous_remaining")
    }

  def restore_starts(self, starts):
    runtime = self.empty(starts["state"])
    runtime["history"] = prior_state_features(starts["state_history"])
    runtime["count"] = (starts["episode_step"] + 1).clamp_max(10)
    for key in ("phase", "cooldown", "valid", "anchor_command", "previous_remaining"):
      runtime[key] = starts["prior_" + key].clone()
    runtime["prepared"].fill_(True)
    valid = runtime["valid"]
    if valid.any():
      runtime["targets"][valid] = self.predict(
        prior_state_features(starts["prior_anchor_history"][valid]),
        runtime["anchor_command"][valid],
      )
    return runtime
