"""Evaluate a saved supervised motion prior on complete held-out clips.

Run: python -m src.tasks.motion_prior.evaluate --help
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import MotionDataset
from .model import model_from_payload, phase_loss_parts, pose_loss
from .prepare import write_json


def load_model(checkpoint, device="cpu"):
  payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
  return model_from_payload(payload, device).eval(), payload


@torch.no_grad()
def evaluate(
  model,
  dataset,
  clip_ids,
  *,
  max_samples=4096,
  batch_size=512,
  device="cpu",
  predictions=None,
):
  was_training = model.training
  model.eval()
  cfg = model.config
  requested_clips = list(clip_ids)
  anchors = dataset.evaluation_anchors(requested_clips, max_samples)
  if not len(anchors):
    raise ValueError("No evaluation samples")
  abs_error = np.zeros((cfg.future_steps, cfg.num_joints), dtype=np.float64)
  base_error = np.zeros_like(abs_error)
  qd_error = 0.0
  time_error = np.zeros(2)
  time_count = np.zeros(2)
  confusion = np.zeros((2, 4), dtype=np.int64)  # TP,FP,FN,TN
  target_confusion = np.zeros_like(confusion)
  sums = {key: 0.0 for key in ("pose", "velocity", "contact", "time", "target")}
  counts = dict.fromkeys(sums, 0)
  contact_slots = probability_slots = 0
  clip_count = np.zeros(len(dataset.clips), dtype=np.int64)
  clip_pose = np.zeros(len(dataset.clips))
  clip_copy = np.zeros(len(dataset.clips))
  clip_time = np.zeros(len(dataset.clips))
  clip_time_count = np.zeros(len(dataset.clips), dtype=np.int64)
  examples = []
  phase_numerator = phase_denominator = 0.0
  phase_angle = np.zeros((cfg.future_steps + 1, 2))
  phase_count = np.zeros_like(phase_angle)
  phase_static_norm = phase_static_count = phase_slots = phase_valid_slots = 0.0
  consistency_sum = consistency_count = 0.0
  ablation = {"zero": [0.0, 0.0], "shuffle": [0.0, 0.0]}
  transition = np.zeros(3, dtype=np.int64)
  chosen = set(np.linspace(0, len(anchors) - 1, min(8, len(anchors)), dtype=int))
  for start in range(0, len(anchors), batch_size):
    batch = dataset.batch(anchors[start : start + batch_size], device)
    pred = model(batch["history"], batch["command"])
    difference = pred["joint_pos"] - batch["joint_pos"]
    abs_error += difference.abs().sum(dim=0).cpu().numpy()
    copy_difference = (
      batch["history"][:, -1, : cfg.num_joints].unsqueeze(1) - batch["joint_pos"]
    )
    base_error += copy_difference.abs().sum(dim=0).cpu().numpy()
    batch_clips = np.searchsorted(
      dataset.stops, anchors[start : start + batch_size], side="right"
    )
    np.add.at(clip_count, batch_clips, 1)
    np.add.at(clip_pose, batch_clips, difference.abs().mean(dim=(1, 2)).cpu().numpy())
    np.add.at(
      clip_copy, batch_clips, copy_difference.abs().mean(dim=(1, 2)).cpu().numpy()
    )
    sums["pose"] += float(pose_loss(model, difference)) * len(batch["history"])
    counts["pose"] += len(batch["history"])
    if cfg.phase_mode != "none":
      numerator, denominator = phase_loss_parts(model, pred, batch)
      phase_numerator += float(numerator)
      phase_denominator += float(denominator)
      vector = pred["gait_phase_vec"]
      target_vector = batch["gait_phase_vec"]
      angle = torch.atan2(vector[..., 0], vector[..., 1])
      target_angle = torch.atan2(target_vector[..., 0], target_vector[..., 1])
      circular = (
        (angle - target_angle + torch.pi) % (2 * torch.pi) - torch.pi
      ).abs() / (2 * torch.pi)
      valid = batch["gait_phase_valid"]
      phase_angle += (circular * valid).sum(0).cpu().numpy()
      phase_count += valid.sum(0).cpu().numpy()
      phase_static_norm += float(
        (vector.norm(dim=-1) * batch["gait_phase_standing"]).sum()
      )
      phase_static_count += int(batch["gait_phase_standing"].sum())
      phase_slots += valid.numel()
      phase_valid_slots += int(valid.sum())
      # Same absolute future time from adjacent 0.1-second anchor windows.
      selected = (
        anchors[start : start + batch_size] + cfg.spacing_frames
        <= dataset.ends[batch_clips]
      )
      if selected.any():
        other = dataset.batch(
          anchors[start : start + batch_size][selected] + cfg.spacing_frames, device
        )
        next_vector = model(other["history"], other["command"])["gait_phase_vec"][
          :, :-1
        ]
        keep = batch["gait_phase_mask"][selected, 1:] & other["gait_phase_mask"][:, :-1]
        consistency_sum += float(
          ((vector[selected, 1:] - next_vector).square().mean(-1) * keep).sum()
        )
        consistency_count += int(keep.sum())
      for name, replacement in (
        ("zero", torch.zeros_like(vector)),
        ("shuffle", vector.roll(1, 0)),
      ):
        alternate = model(
          batch["history"], batch["command"], phase_override=replacement
        )["joint_pos"]
        ablation[name][0] += float((alternate - pred["joint_pos"]).abs().sum())
        ablation[name][1] += float((alternate - batch["joint_pos"]).abs().sum())
      target_transition = batch["contact"][:, 1:] - batch["contact"][:, :-1]
      predicted_contact = (pred["contact_logits"] >= 0).float()
      predicted_transition = predicted_contact[:, 1:] - predicted_contact[:, :-1]
      keep = batch["contact_mask"][:, 1:] & batch["contact_mask"][:, :-1]
      match = (
        (target_transition == predicted_transition) & (target_transition != 0) & keep
      )
      transition += np.array(
        [
          int(match.sum()),
          int(((predicted_transition != 0) & keep & ~match).sum()),
          int(((target_transition != 0) & keep & ~match).sum()),
        ]
      )
    for name, logits, target, mask in (
      ("contact", pred["contact_logits"], batch["contact"], batch["contact_mask"]),
      (
        "target",
        pred["target_logits"],
        batch["target_probability"],
        batch["probability_mask"],
      ),
    ):
      sums[name] += float(
        (
          F.binary_cross_entropy_with_logits(logits, target, reduction="none") * mask
        ).sum()
      )
      counts[name] += int(mask.sum())
      p, y = logits >= 0, target >= 0.5
      cm = confusion if name == "contact" else target_confusion
      reduce_dims = tuple(range(p.ndim - 1))
      for i, condition in enumerate((p & y, p & ~y, ~p & y, ~p & ~y)):
        cm[:, i] += (condition & mask).sum(dim=reduce_dims).cpu().numpy()
    mask = batch["time_mask"]
    time_delta = pred["time"] - batch["time"]
    time_error += (time_delta.abs() * mask).sum(dim=0).cpu().numpy()
    time_count += mask.sum(dim=0).cpu().numpy()
    np.add.at(
      clip_time, batch_clips, (time_delta.abs() * mask).sum(dim=1).cpu().numpy()
    )
    np.add.at(clip_time_count, batch_clips, mask.sum(dim=1).cpu().numpy())
    sums["time"] += float(
      (
        F.huber_loss(
          pred["time"] / cfg.horizon_s, batch["time"] / cfg.horizon_s, reduction="none"
        )
        * mask
      ).sum()
    )
    counts["time"] += int(mask.sum())
    contact_slots += batch["contact_mask"].numel()
    probability_slots += batch["probability_mask"].numel()
    if cfg.predict_velocity:
      delta = pred["joint_vel"] - batch["joint_vel"]
      qd_error += float(delta.abs().sum())
      sums["velocity"] += float(
        F.huber_loss(
          delta / model.feature_std[cfg.num_joints : 2 * cfg.num_joints],
          torch.zeros_like(delta),
          reduction="sum",
        )
      )
      counts["velocity"] += delta.numel()
    keep = [
      i - start for i in chosen if start <= i < min(start + batch_size, len(anchors))
    ]
    if predictions is not None and keep:
      example = {"anchor_frame": anchors[start : start + batch_size][keep]}
      example["clip_name"] = np.asarray(
        [dataset.clips[batch_clips[k]]["name"] for k in keep]
      )
      example["input_joint_pos"] = (
        batch["history"][keep, -1, : cfg.num_joints].cpu().numpy()
      )
      for key in (
        "joint_pos",
        "joint_vel",
        "contact",
        "contact_mask",
        "time",
        "time_mask",
        "target_probability",
        "probability_mask",
        "command",
      ):
        if key in batch:
          example[f"true_{key}"] = batch[key][keep].cpu().numpy()
      for key, value in pred.items():
        example[f"pred_{key}"] = value[keep].cpu().numpy()
      if cfg.phase_mode != "none":
        for key in (
          "gait_phase_vec",
          "gait_phase_mask",
          "gait_phase_valid",
          "gait_phase_standing",
        ):
          example["true_" + key] = batch[key][keep].cpu().numpy()
      examples.append(example)
  count = len(anchors)
  mae = abs_error / count
  losses = {key: sums[key] / max(counts[key], 1) for key in sums}

  def rates(cm):
    tp, fp, fn, tn = cm.sum(axis=0).tolist()
    return {
      "precision": tp / max(tp + fp, 1),
      "recall": tp / max(tp + fn, 1),
      "f1": 2 * tp / max(2 * tp + fp + fn, 1),
      "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
    }

  groups = {
    "legs": [
      i
      for i, n in enumerate(dataset.joint_names)
      if any(k in n for k in ("hip_", "knee_", "ankle_"))
    ],
    "waist": [i for i, n in enumerate(dataset.joint_names) if n.startswith("waist_")],
    "arms": [
      i
      for i, n in enumerate(dataset.joint_names)
      if not any(k in n for k in ("hip_", "knee_", "ankle_", "waist_"))
    ],
  }
  metrics = {
    "samples": count,
    "clips": len(requested_clips),
    "pose_mae_rad": float(mae.mean()),
    "pose_mae_deg": float(np.rad2deg(mae.mean())),
    "copy_current_pose_mae_rad": float(base_error.mean() / count),
    "pose_mae_per_horizon_rad": mae.mean(axis=-1).tolist(),
    "copy_mae_per_horizon_rad": (base_error.mean(axis=-1) / count).tolist(),
    "pose_mae_per_joint_rad": mae.mean(axis=0).tolist(),
    "pose_mae_groups_rad": {
      key: float(mae[:, indices].mean()) for key, indices in groups.items() if indices
    },
    "time_mae_ms": float(time_error.sum() / time_count.sum() * 1000)
    if time_count.sum()
    else None,
    "time_mae_per_foot_ms": [
      float(e / c * 1000) if c else None for e, c in zip(time_error, time_count)
    ],
    "contact": rates(confusion),
    "target_probability": rates(target_confusion),
    "contact_confusion_per_foot": confusion.tolist(),
    "target_confusion_per_foot": target_confusion.tolist(),
    "contact_valid_fraction": counts["contact"] / contact_slots,
    "probability_valid_fraction": counts["target"] / probability_slots,
    "losses": losses,
    "per_clip": [
      {
        "name": dataset.clips[i]["name"],
        "command": dataset.clips[i]["command"],
        "samples": int(clip_count[i]),
        "pose_mae_rad": float(clip_pose[i] / clip_count[i]),
        "copy_current_pose_mae_rad": float(clip_copy[i] / clip_count[i]),
        "time_mae_ms": float(1000 * clip_time[i] / clip_time_count[i])
        if clip_time_count[i]
        else None,
      }
      for i in requested_clips
      if clip_count[i]
    ],
    "selection_score": losses["pose"]
    + 0.25 * losses["velocity"]
    + 0.5 * losses["contact"]
    + 0.5 * losses["time"]
    + 0.1 * losses["target"],
  }
  if cfg.predict_velocity:
    metrics["velocity_mae_rad_s"] = qd_error / counts["velocity"]
  short = model.future_times.cpu().numpy() <= model.loss_config.short_horizon_s + 1e-6
  metrics["pose_short_mae_rad"] = float(mae[short].mean()) if short.any() else None
  metrics["pose_short_mae_groups_rad"] = {
    name: float(mae[short][:, indices].mean())
    for name, indices in groups.items()
    if indices and short.any()
  }
  if cfg.phase_mode != "none":
    phase_loss = phase_numerator / max(phase_denominator, 1e-8)
    metrics["losses"]["phase"] = phase_loss
    metrics["selection_score"] += model.loss_config.phase_weight * phase_loss
    per_horizon = [
      float(a.sum() / c.sum()) if c.sum() else None
      for a, c in zip(phase_angle, phase_count)
    ]
    metrics["phase"] = {
      "circular_mae_cycles": float(phase_angle.sum() / phase_count.sum())
      if phase_count.sum()
      else None,
      "current_mae_cycles": per_horizon[0],
      "valid_fraction": phase_valid_slots / phase_slots,
      "standing_vector_norm": phase_static_norm / phase_static_count
      if phase_static_count
      else None,
      "adjacent_window_vector_mse": consistency_sum / consistency_count
      if consistency_count
      else None,
    }
    metrics["phase_mae_per_horizon_cycles"] = per_horizon
    metrics["phase_mae_per_foot_cycles"] = [
      float(phase_angle[:, i].sum() / phase_count[:, i].sum())
      if phase_count[:, i].sum()
      else None
      for i in range(2)
    ]
    metrics["phase_ablation"] = {
      name: {
        "prediction_change_rad": values[0]
        / (count * cfg.future_steps * cfg.num_joints),
        "pose_mae_rad": values[1] / (count * cfg.future_steps * cfg.num_joints),
      }
      for name, values in ablation.items()
    }
    tp, fp, fn = transition.tolist()
    metrics["contact_transition_0p1s"] = {
      "precision": tp / max(tp + fp, 1),
      "recall": tp / max(tp + fn, 1),
      "f1": 2 * tp / max(2 * tp + fp + fn, 1),
    }
  if predictions is not None:
    arrays = {
      key: np.concatenate([example[key] for example in examples]) for key in examples[0]
    }
    arrays.update(
      joint_names=np.asarray(dataset.joint_names),
      future_times=model.future_times.cpu().numpy(),
    )
    np.savez_compressed(predictions, **arrays)
  model.train(was_training)
  return metrics


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--cache", type=Path)
  parser.add_argument("--split", choices=("validation", "test"), default="test")
  parser.add_argument("--output", type=Path)
  parser.add_argument("--device", default="cpu")
  parser.add_argument(
    "--max-samples",
    type=int,
    default=4096,
    help="0 evaluates all deterministic anchors",
  )
  parser.add_argument("--batch-size", type=int, default=512)
  parser.add_argument("--threads", type=int, default=4)
  args = parser.parse_args()
  if args.max_samples < 0 or min(args.batch_size, args.threads) < 1:
    parser.error("Invalid sample/batch/thread count")
  torch.set_num_threads(args.threads)
  model, payload = load_model(args.checkpoint, args.device)
  dataset = MotionDataset(args.cache or payload["cache"], model.config)
  if dataset.fingerprint != payload["fingerprint"]:
    parser.error("Checkpoint/cache fingerprint mismatch")
  folder = args.output or args.checkpoint.parent / f"evaluation_{args.split}"
  if folder.exists():
    parser.error(f"Output exists: {folder}; choose a new directory")
  folder.mkdir(parents=True)
  result = evaluate(
    model,
    dataset,
    payload["split"][args.split],
    max_samples=args.max_samples,
    batch_size=args.batch_size,
    device=args.device,
    predictions=folder / "predictions.npz",
  )
  result.update(
    split=args.split,
    checkpoint=str(args.checkpoint.resolve()),
    checkpoint_step=payload["step"],
    fingerprint=dataset.fingerprint,
    joint_names=dataset.joint_names,
    future_times=model.future_times.cpu().tolist(),
    label_semantics="agreement with kinematic candidate labels, not force ground truth",
  )
  static = [
    i for i in payload["split"]["train"] if np.linalg.norm(dataset.commands[i]) < 1e-6
  ]
  if static:
    result["standing_training_diagnostic"] = evaluate(
      model,
      dataset,
      static,
      max_samples=256,
      batch_size=args.batch_size,
      device=args.device,
    )
  write_json(folder / "metrics.json", result)
  print(
    {
      key: result[key]
      for key in (
        "split",
        "pose_mae_rad",
        "copy_current_pose_mae_rad",
        "time_mae_ms",
        "contact",
      )
    }
  )


if __name__ == "__main__":
  main()
