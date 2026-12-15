"""Staged velocity adaptation and joint motion/velocity analytic policy training."""

import math
import time
from dataclasses import asdict

import torch

from ..config.task_cfg import DEFAULT_RESET_SOFTMAX_CAP
from ..config.velocity_cfg import POSTURE_FIELDS, VelocityConfig
from ..data.episode_statistics import EpisodeSummary
from ..data.replay_buffer import ReplayBuffer
from ..mdp.velocity import measured_velocity
from ..models.kinematics import validate_robot_metadata
from ..models.velocity_policy import VelocityActor, VelocityCritic, VelocityEncoder
from ..models.world_model import normalized_state_error
from .imagination import critic_loss, frozen_parameters, gae_targets, imagine
from .online_training import OnlineTrainer, checked_step, restore_rng
from .velocity_imagination import VelocityKernels, imagine_velocity
from .world_model_training import rollout, world_model_loss


class VelocityTrainer(OnlineTrainer):
  def __init__(
    self,
    env,
    metadata,
    config,
    *,
    total_iterations=1000,
    stage="joint",
    freeze_world_model=False,
  ):
    if stage not in ("motion", "warmup", "joint", "velocity"):
      raise ValueError("Unknown velocity training stage")
    if stage == "velocity":
      if env.motion_count or freeze_world_model:
        raise ValueError(
          "Velocity stage requires only velocity environments and an online world model"
        )
    else:
      if env.motion_count != config.num_envs // 2 or config.num_envs % 2:
        raise ValueError(
          "Mixed collection requires an even environment count split equally"
        )
      if config.policy_batch_size < 2 or config.wm_batch_size < 2:
        raise ValueError("Mixed batches require at least two samples")
      if config.critic_minibatches > config.policy_batch_size // 2:
        raise ValueError("Too many critic minibatches for each interface")
    if env.foundation_config.self_collisions != config.self_collisions:
      raise ValueError("Environment and world model self-collision settings differ")
    if env.foundation_config.foot_contacts != config.foot_contacts:
      raise ValueError("Environment and world model foot-contact settings differ")
    super().__init__(env, metadata, config, total_iterations=total_iterations)
    self.stage = stage
    self.freeze_world_model = freeze_world_model
    if self.freeze_world_model:
      self.world.requires_grad_(False)
    self.velocity_config = env.velocity_config
    self.gait_phase_table = getattr(env, "gait_phase_table", None)
    phase_dim = 2 if self.gait_phase_table is not None else 0
    self.velocity_encoder = VelocityEncoder(
      self.velocity_config.command_scale,
      config.amp,
      self.actor.observation_dim,
      phase_dim=phase_dim,
    ).to(self.device)
    self.velocity_update_modules = self.velocity_encoder
    if stage == "velocity":
      self.actor.encoder.requires_grad_(False)
      self.velocity_update_modules = torch.nn.ModuleList(
        [self.velocity_encoder, self.actor.decoder]
      )
    self.velocity_critic = VelocityCritic(
      metadata["default_q"],
      self.velocity_config.command_scale,
      config.critic_dims,
      config.amp,
      phase_dim=phase_dim,
    ).to(self.device)
    self.velocity_optimizer = torch.optim.Adam(
      self.velocity_update_modules.parameters(),
      lr=config.learning_rate,
      betas=(0.9, 0.95),
    )
    self.velocity_critic_optimizer = torch.optim.Adam(
      self.velocity_critic.parameters(), lr=config.learning_rate
    )
    self.replay = (
      ReplayBuffer(env.motion_count, config.capacity, self.device, config.seed + 10)
      if env.motion_count
      else None
    )
    self.velocity_replay = ReplayBuffer(
      len(env.velocity_ids),
      config.capacity,
      self.device,
      config.seed + 20,
      task="velocity",
    )
    self.variable_posture = getattr(env, "variable_posture", None)
    self.velocity_kernels = VelocityKernels(
      self.actor,
      self.velocity_encoder,
      self.world,
      self.velocity_config,
      variable_posture=self.variable_posture,
      enabled=config.compile and self.device.startswith("cuda"),
    )
    self.velocity_updates = 0
    self.warmup_completed = 0
    self.velocity_critic_updates = 0
    self.world_pretrained = False
    self.env.reference_only = self.training_stage in ("motion", "warmup")
    self.env.reset()
    self.env.randomize_initial_episode_progress()

  @property
  def training_stage(self):
    if self.stage in ("motion", "velocity"):
      return self.stage
    if (
      self.stage == "warmup"
      or self.warmup_completed < self.velocity_config.warmup_updates
    ):
      return "warmup"
    return "joint"

  @torch.no_grad()
  def collect(self, steps):
    started = time.perf_counter()
    episodes = EpisodeSummary()
    command_resamples = 0
    stage = self.training_stage
    self.env.reference_only = stage in ("motion", "warmup")
    m, v = self.env.motion_ids, self.env.velocity_ids
    for _ in range(steps):
      inputs = self.env.policy_input()
      if stage != "warmup" and self.actor.input_normalization:
        observations = (
          inputs["history"][m, -1] if stage == "motion" else inputs["history"][:, -1]
        )
        self.actor.obs_norm.update(observations)
      physical = self.env.read_state()
      self.velocity_critic.input_norm.update(
        self.velocity_critic.features(
          physical[v],
          inputs["command"],
          self.env.previous_action[v],
          self.env.context[v],
          inputs.get("phase"),
        )
      )
      action = torch.empty(
        self.env.num_envs, self.actor.default_q.numel(), device=self.device
      )
      if self.replay is not None:
        reference = inputs["future_reference"]
        goal = self.actor.reference_features(reference, self.actor.default_q)
        if stage != "warmup" and self.actor.input_normalization:
          self.actor.goal_norm.update(goal)
        self.critic.update_normalization(
          self.critic.features(physical[m], reference, self.env.context[m], goal)
        )
        action[m] = self.actor.forward_features(inputs["history"][m], goal)
      # During motion-only adaptation, collect velocity-side dynamics with the
      # motion teacher too. Velocity optimization starts in the next stage/run.
      if stage == "motion":
        source = self.env.command_state
        reference = self.env.library.get_future(
          source["reference_motion"], source["reference_frame"], 10
        )
        action[v] = self.actor(inputs["history"][v], reference)
      else:
        latent = self.velocity_encoder(
          self.actor.normalize_history(inputs["history"][v]),
          inputs["command"],
          inputs.get("phase"),
        )
        action[v] = self.actor.decode(inputs["history"][v], latent)
      noise = torch.randn(action.shape, device=self.device, generator=self.noise_rng)
      _, _, _, _, extras = self.env.step(action + self.config.action_noise * noise)
      if self.replay is not None:
        self.replay.append(extras["motion_transition"])
      self.velocity_replay.append(extras["velocity_transition"])
      if self.config.world_model_normalization and not self.freeze_world_model:
        self.world.update_normalization(
          **{
            key: extras["transition"][key]
            for key in ("state", "action", "context", "next_state")
          }
        )
      episodes.add(extras["episode_statistics"])
      command_resamples += extras["command_resamples"]
      self.environment_steps += self.env.num_envs
    summary = episodes.summary()
    # Keep historical reward/error names, now sampled only from finished episodes.
    aliases = {
      f"{task}/{key}": value / row["count"]
      for task, row in summary.items()
      for key, value in row["metric_mean_sums"].items()
    }
    self.last_collection = {
      **aliases,
      "statistics_scope": "completed_episodes",
      "episode_statistics": summary,
      "command_resamples": command_resamples,
      "collection_seconds": time.perf_counter() - started,
      "collected_transitions": steps * self.env.num_envs,
    }
    return self.last_collection

  def bootstrap(self):
    if self.initialized:
      raise ValueError("Trainer is already initialized")
    if self.freeze_world_model and not self.world_pretrained:
      raise ValueError("Freezing the world model requires pretrained weights")
    self.collect(self.config.warmup_steps)
    replays = [
      replay for replay in (self.replay, self.velocity_replay) if replay is not None
    ]
    for replay in replays:
      if not len(replay.window_indices(8)):
        raise ValueError(f"Bootstrap needs eight-step windows for {replay.task}")
    if not self.config.world_model_normalization and not self.world_pretrained:
      transitions = {
        key: torch.cat(
          [
            replay.data[key][: min(replay.steps, replay.capacity)].flatten(0, 1)
            for replay in replays
          ]
        )
        for key in ("state", "action", "context", "next_state")
      }
      self.world.fit_normalization(**transitions)
    self.initialized = True

  @torch.no_grad()
  def velocity_diagnostics(self, batch_size=64):
    """Logged-action endpoint errors; this is an in-replay diagnostic, not holdout."""
    rng = self.velocity_replay.generator.get_state()
    report = {
      "scope": "velocity replay, logged-action prediction; not held-out",
      "horizons": {},
    }
    try:
      for horizon in (1, 8, 32):
        try:
          batch = self.velocity_replay.sample_windows(
            batch_size, horizon, require_full=True
          )
        except ValueError as error:
          report["horizons"][str(horizon)] = {
            "available": False,
            "reason": str(error),
          }
          continue
        predicted = self.kernels.world_rollout(
          batch["state"][:, 0],
          batch["action"],
          batch["context"],
          batch["mask"],
        )
        target = batch["next_state"][:, -1]
        error = measured_velocity(predicted[:, -1]) - measured_velocity(target)
        report["horizons"][str(horizon)] = {
          "available": True,
          "samples": batch_size,
          "normalized_state_mse": float(
            normalized_state_error(predicted[:, -1], target).mean()
          ),
          "linear_velocity_rmse": float(error[:, :2].square().mean().sqrt()),
          "yaw_rate_rmse": float(error[:, 2].square().mean().sqrt()),
        }
        if self.config.self_collisions:
          collision = self.world.collision_cost(
            batch["state"], batch["action"], batch["context"]
          )
          report["horizons"][str(horizon)]["self_collision_cost_mae"] = float(
            ((collision - batch["self_collision_cost"]).abs() * batch["mask"]).sum()
            / batch["mask"].sum().clamp_min(1)
          )
    finally:
      self.velocity_replay.generator.set_state(rng)
    return report

  def update_world(self):
    if self.freeze_world_model:
      return {}
    cfg = self.config
    totals = {}
    motion_batch_size = cfg.wm_batch_size // 2 if self.replay is not None else 0
    for _ in range(cfg.wm_batches):
      self.world_optimizer.zero_grad(set_to_none=True)
      batches = {}
      if self.replay is not None:
        motion = self.replay.sample_windows(motion_batch_size, 8)
        batches["motion"] = (
          rollout(
            self.world,
            motion,
            self.env.library,
            diagnostics=False,
            dynamics=self.kernels.world_rollout,
          ),
          motion,
        )
      velocity = self.velocity_replay.sample_windows(
        cfg.wm_batch_size - motion_batch_size, 8
      )
      # Velocity failures use analytic height/tilt checks. The motion termination
      # head is trained only on motion tracking labels.
      velocity_prediction = {
        "next_state": self.kernels.world_rollout(
          velocity["state"][:, 0],
          velocity["action"],
          velocity["context"],
          velocity["mask"],
        )
      }
      batches["velocity"] = (velocity_prediction, velocity)
      losses, collision_losses, foot_losses = [], [], []
      update_row = {}
      for task, (prediction, batch) in batches.items():
        if cfg.self_collisions:
          prediction["collision_logit"] = self.world.collision_logit(
            batch["state"], batch["action"], batch["context"]
          )
        if cfg.foot_contacts:
          prediction["foot_contact_logit"] = self.world.foot_contact_logit(
            batch["state"], batch["action"], batch["context"]
          )
        task_loss, parts = world_model_loss(prediction, batch, analytic_losses=False)
        size = len(batch["state"])
        update_row[f"wm_{task}_loss"] = float(task_loss.detach())
        losses.append(task_loss * size)
        collision_losses.append(parts["collision"].detach() * size)
        foot_losses.append(parts["foot_contact"].detach() * size)
      loss = sum(losses) / cfg.wm_batch_size
      norm = checked_step(loss, self.world, self.world_optimizer)
      update_row.update(
        {
          "wm_loss": float(loss.detach()),
          "wm_gradient_norm": norm,
          "wm_collision": float(sum(collision_losses)) / cfg.wm_batch_size,
        }
      )
      if cfg.foot_contacts:
        update_row["wm_foot_contact"] = float(sum(foot_losses)) / cfg.wm_batch_size
      for key, value in update_row.items():
        totals[key] = totals.get(key, 0.0) + value / cfg.wm_batches
      self.world_updates += 1
    self.world_optimizer.zero_grad(set_to_none=True)
    return totals

  def _fit_critic(self, trace, critic, optimizer):
    cfg = self.config
    targets = gae_targets(
      trace["rewards"],
      trace["continuation"],
      trace["values"],
      cfg.gamma,
      cfg.gae_lambda,
    )
    features, mask = trace["critic_features"].detach(), trace["mask"]
    losses = []
    for _ in range(cfg.critic_epochs):
      order = torch.randperm(
        len(targets), device=self.device, generator=self.critic_rng
      )
      for ids in order.tensor_split(cfg.critic_minibatches):
        optimizer.zero_grad(set_to_none=True)
        value = critic.forward_features(features[ids])
        if value.ndim == 3:
          value = value.squeeze(-1)
        loss = critic_loss(value, targets[ids], mask[ids])
        checked_step(loss, critic, optimizer)
        losses.append(float(loss.detach()))
    optimizer.zero_grad(set_to_none=True)
    return sum(losses) / len(losses), len(losses)

  def update_motion(self):
    cfg = self.config
    starts = self.replay.sample_starts(
      cfg.policy_batch_size // 2,
      10,
      horizon=cfg.horizon,
      clip_lengths=self.env.library.lengths,
    )
    self.actor_optimizer.zero_grad(set_to_none=True)
    self.critic_optimizer.zero_grad(set_to_none=True)
    with frozen_parameters(self.world, self.critic):
      trace = imagine(
        self.actor,
        self.world,
        self.critic,
        self.env.library,
        starts,
        horizon=cfg.horizon,
        gamma=cfg.gamma,
        generator=self.imagination_rng,
        sensor_noise=self.env.foundation_config.sensor_noise,
        kernels=self.kernels,
      )
      norm = checked_step(
        -trace["objective"], self.actor, self.actor_optimizer, element_clip=0.1
      )
    objective = float(trace["objective"].detach())
    raw_value_max = float(trace["critic_raw_value_max"])
    value_above_cap_fraction = float(trace["critic_value_above_cap_fraction"])
    critic_trace = {
      key: trace[key].detach()
      for key in ("rewards", "continuation", "values", "critic_features", "mask")
    }
    del trace
    loss, count = self._fit_critic(critic_trace, self.critic, self.critic_optimizer)
    self.actor_optimizer.zero_grad(set_to_none=True)
    self.actor_updates += 1
    self.critic_updates += count
    return {
      "motion/objective": objective,
      "motion/actor_gradient_norm": norm,
      "motion/critic_loss": loss,
      "motion/critic_raw_value_max": raw_value_max,
      "motion/critic_value_above_cap_fraction": value_above_cap_fraction,
    }

  def update_velocity(self):
    cfg = self.config
    velocity_only = self.stage == "velocity"
    batch_size = cfg.policy_batch_size
    frozen = (self.world, self.velocity_critic)
    if not velocity_only:
      batch_size -= cfg.policy_batch_size // 2
      frozen += (self.actor,)
    starts = self.velocity_replay.sample_starts(batch_size, 10)
    self.velocity_optimizer.zero_grad(set_to_none=True)
    self.velocity_critic_optimizer.zero_grad(set_to_none=True)
    with frozen_parameters(*frozen):
      if self.training_stage == "warmup":
        selected = starts["command_source"]
        if not selected.any():
          # This can occur when explicitly restarting warmup from a joint run.
          return {"velocity/warmup_skipped": 1.0}
        history = starts["history"][selected]
        with torch.no_grad():
          reference = self.env.library.get_future(
            starts["reference_motion"][selected],
            starts["reference_frame"][selected],
            10,
          )
          target = self.actor.encode_motion(
            self.actor.reference_features(reference, self.actor.default_q)
          )
        phase_obs = (
          self.gait_phase_table.encode(
            starts["gait_phase"][selected],
            starts["command"][selected],
            self.velocity_config,
          )
          if self.gait_phase_table is not None
          else None
        )
        latent = self.velocity_encoder(
          self.actor.normalize_history(history),
          starts["command"][selected],
          phase_obs,
        )
        loss = (latent - target).square().mean()
        norm = checked_step(
          loss,
          self.velocity_encoder,
          self.velocity_optimizer,
          element_clip=0.1,
        )
        self.warmup_completed += 1
        self.velocity_updates += 1
        return {
          "velocity/alignment_loss": float(loss.detach()),
          "velocity/actor_gradient_norm": norm,
        }
      trace = imagine_velocity(
        self.actor,
        self.velocity_encoder,
        self.world,
        self.velocity_critic,
        self.env.commands,
        starts,
        horizon=cfg.horizon,
        gamma=cfg.gamma,
        generator=self.imagination_rng,
        sensor_noise=self.env.foundation_config.sensor_noise,
        control_step=self.env.control_steps,
        kernels=self.velocity_kernels,
        variable_posture=self.variable_posture,
        gait_phase_table=self.gait_phase_table,
        align_motion=not velocity_only,
      )
      loss = -trace["objective"]
      if not velocity_only:
        loss = loss + self.velocity_config.alignment_weight * trace["alignment_loss"]
      norm = checked_step(
        loss, self.velocity_update_modules, self.velocity_optimizer, element_clip=0.1
      )
    metrics = {
      "velocity/" + key: float(trace[key].detach())
      for key in (
        "objective",
        "alignment_loss",
        "reward_objective",
        "bootstrap_objective",
      )
    }
    metrics["velocity/survival"] = float(trace["survival"].detach().mean())
    metrics["velocity/actor_gradient_norm"] = norm
    critic_trace = {
      key: trace[key].detach()
      for key in ("rewards", "continuation", "values", "critic_features", "mask")
    }
    del trace
    value_loss, count = self._fit_critic(
      critic_trace, self.velocity_critic, self.velocity_critic_optimizer
    )
    self.velocity_critic_updates += count
    self.velocity_updates += 1
    metrics["velocity/critic_loss"] = value_loss
    return metrics

  def train_iteration(self):
    if not self.initialized:
      raise ValueError("Bootstrap or resume before training")
    started = time.perf_counter()
    stage = self.training_stage
    collected = self.iteration % self.config.updates_per_collect == 0
    if collected:
      self.collect(self.config.collect_steps)
    fraction = min(self.iteration / max(self.total_iterations - 1, 1), 1.0)
    lr = self.config.learning_rate * (
      0.03 + 0.97 * (1 + math.cos(math.pi * fraction)) / 2
    )
    for name in (
      "world_optimizer",
      "actor_optimizer",
      "critic_optimizer",
      "velocity_optimizer",
      "velocity_critic_optimizer",
    ):
      for group in getattr(self, name).param_groups:
        group["lr"] = lr
    metrics = self.update_world()
    if self.iteration >= self.config.wm_only_iters:
      if stage in ("motion", "joint"):
        metrics.update(self.update_motion())
      if stage in ("warmup", "joint", "velocity"):
        metrics.update(self.update_velocity())
    self.iteration += 1
    return {
      "iteration": self.iteration,
      "stage": stage,
      "collected_this_iteration": collected,
      "learning_rate": lr,
      "environment_steps": self.environment_steps,
      "control_steps": self.env.control_steps,
      "warmup_completed": self.warmup_completed,
      "seconds": time.perf_counter() - started,
      **self.last_collection,
      **metrics,
    }

  def velocity_policy_state_dict(self):
    result = {
      "kind": "supermimic_velocity_actor",
      "schema_version": 1,
      "observation_schema": f"proprioceptive_{self.actor.observation_dim}_v1",
      "history_length": 10,
      "config": asdict(self.config),
      "velocity_config": asdict(self.velocity_config),
      "robot_metadata": self.metadata,
      "simulation": self.simulation_parameters,
      "iteration": self.iteration,
      "velocity_updates": self.velocity_updates,
      "actor": VelocityActor(self.actor, self.velocity_encoder).state_dict(),
    }
    if self.gait_phase_table is not None:
      result["gait_phase_table"] = self.gait_phase_table.to_dict()
    return result

  def state_dict(self):
    result = super().state_dict()
    result.update(
      {
        "kind": "supermimic_velocity_online",
        "stage": self.stage,
        "freeze_world_model": self.freeze_world_model,
        "initialization_collision_transfer": getattr(
          self, "initialization_collision_transfer", {}
        ),
        "velocity_config": asdict(self.velocity_config),
        "control_steps": self.env.control_steps,
        "warmup_completed": self.warmup_completed,
        "velocity_updates": self.velocity_updates,
        "velocity_critic_updates": self.velocity_critic_updates,
        "velocity_replay": self.velocity_replay.state_dict(),
        "command_state": {
          k: v.cpu().clone() for k, v in self.env.command_state.items()
        },
        "command_rng": self.env.command_rng.get_state().cpu(),
        "episode_rng": self.env.episode_rng.get_state().cpu(),
      }
    )
    for name in (
      "velocity_encoder",
      "velocity_critic",
      "velocity_optimizer",
      "velocity_critic_optimizer",
    ):
      result[name] = getattr(self, name).state_dict()
    if self.variable_posture is not None:
      result["variable_posture"] = self.variable_posture.to_dict()
    if self.gait_phase_table is not None:
      result["gait_phase_table"] = self.gait_phase_table.to_dict()
      result["gait_phase"] = self.env.gait_phase.cpu().clone()
    return result

  def load_state_dict(self, saved, *, allow_timing_override=False):
    if saved.get("kind") != "supermimic_velocity_online":
      raise ValueError("Expected a velocity training checkpoint")
    saved_velocity = saved["velocity_config"]
    current_velocity = asdict(self.velocity_config)
    timing = {
      "resampling_time_range",
      "randomize_initial_episode_progress",
    }
    added_fields = {
      "axis_command_probability",
      "command_deadband",
      "tracking_vertical_weight",
      "tracking_angular_xy_weight",
      "self_collision_weight",
      "stand_still_reference",
      *POSTURE_FIELDS,
      "variable_posture_weight",
      "variable_posture_min_std",
      "variable_posture_upper_min",
      "feet_gait_weight",
      "gait_phase_offset",
    }
    if (
      saved_velocity.keys() - current_velocity.keys()
      or current_velocity.keys() - saved_velocity.keys() - added_fields
    ):
      raise ValueError("Velocity checkpoint/configuration mismatch")
    saved_velocity = asdict(VelocityConfig(**saved_velocity))
    differences = {
      key for key in current_velocity if current_velocity[key] != saved_velocity[key]
    }
    if differences and (not allow_timing_override or not differences <= timing):
      raise ValueError("Velocity checkpoint/configuration mismatch")
    if saved["stage"] != self.stage:
      raise ValueError(
        "Resume preserves stage; use initialization for a new training stage"
      )
    if saved.get("freeze_world_model", False) != self.freeze_world_model:
      raise ValueError("Resume requires the saved world model freeze setting")
    self.initialization_collision_transfer = saved.get(
      "initialization_collision_transfer", {}
    )
    # Base resume expects one replay row per environment; mixed replay only has
    # the motion half, so restore the common pieces explicitly here.
    clips = self.env.library.names if self.env.library is not None else ()
    if (
      {
        "robot": "g1_29dof",
        "motion_storage": "full",
        "motion_fk_cache_frames": 262144,
        "reset_softmax_cap": DEFAULT_RESET_SOFTMAX_CAP,
        "self_collisions": False,
        "foot_contacts": False,
        **saved["config"],
      }
    ) != asdict(self.config) or saved["clips"] != clips:
      raise ValueError("Training configuration or motion library mismatch")
    validate_robot_metadata(saved["robot_metadata"], self.metadata)
    if saved["simulation"] != self.simulation_parameters:
      raise ValueError("Simulation mismatch")
    if saved["device_type"] != torch.device(self.device).type:
      raise ValueError("Training resume requires the same RNG backend")
    for name in (
      "actor",
      "world",
      "critic",
      "world_optimizer",
      "actor_optimizer",
      "critic_optimizer",
      "velocity_encoder",
      "velocity_critic",
      "velocity_optimizer",
      "velocity_critic_optimizer",
    ):
      getattr(self, name).load_state_dict(saved[name])
    if self.replay is not None:
      self.replay = ReplayBuffer.from_state_dict(saved["replay"], self.device)
    self.velocity_replay = ReplayBuffer.from_state_dict(
      saved["velocity_replay"], self.device
    )
    if self.env.sampler is not None:
      self.env.sampler.load_state_dict(saved["sampler"])
    for name in (
      "iteration",
      "environment_steps",
      "world_updates",
      "actor_updates",
      "critic_updates",
      "last_collection",
      "initialized",
      "warmup_completed",
      "velocity_updates",
      "velocity_critic_updates",
    ):
      setattr(self, name, saved[name])
    self.env.control_steps = saved["control_steps"]
    self.env.reference_only = self.training_stage in ("motion", "warmup")
    self.env.generator.set_state(saved["env_rng"].cpu())
    self.env.episode_rng.set_state(saved["episode_rng"].cpu())
    self.env.reset()
    self.env.randomize_initial_episode_progress()
    for ids, buffer in (
      (self.env.motion_ids, self.replay),
      (self.env.velocity_ids, self.velocity_replay),
    ):
      if buffer is None:
        continue
      count = min(buffer.steps, buffer.capacity)
      self.env.episode_id[ids] = buffer.data["episode_id"][:count].max(0).values + 1
    for key, value in saved["command_state"].items():
      self.env.command_state[key].copy_(value)
    if "gait_phase" in saved:
      self.env.gait_phase.copy_(saved["gait_phase"])
    self.env.command_rng.set_state(saved["command_rng"].cpu())
    restore_rng(saved["rng"])
    for name in ("noise_rng", "imagination_rng", "critic_rng"):
      getattr(self, name).set_state(saved[name].cpu())
