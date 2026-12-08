"""Train/resume the standalone two-second pose/contact MLP.

Run: python -m src.tasks.motion_prior.train --help
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .budget import TrainingBudget, ValidationSchedule
from .config import LossConfig, ModelConfig
from .data import MotionDataset, data_identity
from .evaluate import evaluate
from .model import (
  MotionContactMLP,
  initialize_from_payload,
  model_from_payload,
  training_loss,
)
from .phase import PHASE_SCHEMA
from .prepare import ROOT, write_json
from .tensorboard import TensorBoardLogger, TrainingWindow


def save_checkpoint(path, payload):
  with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
    temporary = Path(file.name)
  try:
    torch.save(payload, temporary)
    os.replace(temporary, path)
  finally:
    temporary.unlink(missing_ok=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--cache", type=Path, default=ROOT / "outputs/motion_prior/cache")
  parser.add_argument(
    "--output", type=Path, default=ROOT / "outputs/motion_prior/train"
  )
  duration = parser.add_mutually_exclusive_group()
  duration.add_argument(
    "--epochs",
    type=float,
    help="Total equivalent sampling epochs, including a resumed run (default: 10)",
  )
  duration.add_argument(
    "--steps",
    type=int,
    help="Legacy total optimizer-step budget; mutually exclusive with --epochs",
  )
  parser.add_argument("--batch-size", type=int, default=1024)
  parser.add_argument("--lr", type=float, default=3e-4)
  parser.add_argument("--weight-decay", type=float, default=1e-4)
  parser.add_argument("--history", type=int, default=10)
  parser.add_argument("--horizon-s", type=float, default=2.0)
  parser.add_argument("--spacing-s", type=float, default=0.1)
  parser.add_argument("--hidden", nargs="+", type=int, default=[512, 256, 256])
  parser.add_argument("--predict-velocity", action="store_true")
  parser.add_argument("--standing-probability", type=float, default=0.05)
  validation = parser.add_mutually_exclusive_group()
  validation.add_argument(
    "--eval-every",
    type=int,
    help="Validation interval in optimizer steps (step-budget default: 500)",
  )
  validation.add_argument(
    "--eval-every-epochs",
    type=float,
    help="Validation interval in equivalent epochs (epoch-budget default: 1)",
  )
  parser.add_argument(
    "--log-every", type=int, default=50, help="Training window logging interval"
  )
  parser.add_argument(
    "--tensorboard", action=argparse.BooleanOptionalAction, default=True
  )
  parser.add_argument("--validation-samples", type=int, default=2048)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--threads", type=int, default=4)
  parser.add_argument("--device", default="auto")
  startup = parser.add_mutually_exclusive_group()
  startup.add_argument("--resume", type=Path)
  startup.add_argument(
    "--init-checkpoint",
    type=Path,
    help="Initialize weights with a fresh optimizer and budget",
  )
  parser.add_argument("--phase-mode", choices=("none", "auxiliary", "conditioned"))
  parser.add_argument("--phase-weight", type=float)
  loss_options = parser.add_mutually_exclusive_group()
  loss_options.add_argument(
    "--loss-config", type=Path, help="JSON LossConfig overrides"
  )
  loss_options.add_argument("--loss-preset", choices=("locomotion", "legacy"))
  args = parser.parse_args()
  if (
    min(
      args.batch_size,
      args.validation_samples,
      args.threads,
      args.log_every,
    )
    < 1
    or not 0 <= args.standing_probability <= 1
    or not math.isfinite(args.lr)
    or args.lr <= 0
    or not math.isfinite(args.weight_decay)
    or args.weight_decay < 0
  ):
    parser.error("Invalid step/batch/optimizer/sampling parameters")
  device = (
    ("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.device == "auto"
    else args.device
  )
  if device.startswith("cuda") and not torch.cuda.is_available():
    parser.error(
      "CUDA is unavailable in this process; use --device cpu or check GPU visibility"
    )
  torch.set_num_threads(args.threads)
  torch.manual_seed(args.seed)
  rng = np.random.default_rng(args.seed)
  metadata = json.loads((args.cache / "metadata.json").read_text())["specification"]
  resumed = (
    torch.load(args.resume, map_location="cpu", weights_only=True)
    if args.resume
    else None
  )
  phase_mode = args.phase_mode or (
    resumed["config"].get("phase_mode", "none") if resumed else "none"
  )
  if args.loss_config:
    loss_config = LossConfig.from_dict(json.loads(args.loss_config.read_text()))
  elif args.loss_preset:
    loss_config = LossConfig.legacy() if args.loss_preset == "legacy" else LossConfig()
  elif resumed:
    loss_config = (
      LossConfig.from_dict(resumed["loss_config"])
      if "loss_config" in resumed
      else LossConfig.legacy()
    )
  else:
    loss_config = LossConfig()
  if args.phase_weight is not None:
    loss_config = replace(loss_config, phase_weight=args.phase_weight)
  config = ModelConfig(
    num_joints=len(metadata["joint_names"]),
    fps=metadata["fps"],
    history=args.history,
    horizon_s=args.horizon_s,
    spacing_s=args.spacing_s,
    hidden=tuple(args.hidden),
    predict_velocity=args.predict_velocity,
    phase_mode=phase_mode,
  )
  dataset = MotionDataset(args.cache, config)
  settings = {
    "batch_size": args.batch_size,
    "lr": args.lr,
    "weight_decay": args.weight_decay,
    "standing_probability": args.standing_probability,
    "seed": args.seed,
  }
  if args.output.exists() and args.resume is None:
    parser.error(f"Output exists: {args.output}; use --resume or a new directory")
  if args.resume:
    if (
      resumed["fingerprint"] != dataset.fingerprint
      or ModelConfig.from_dict(resumed["config"]) != config
      or resumed["settings"] != settings
      or loss_config
      != (
        LossConfig.from_dict(resumed["loss_config"])
        if "loss_config" in resumed
        else LossConfig.legacy()
      )
    ):
      parser.error("Resume cache/model/optimizer settings mismatch")
    split = resumed["split"]
    model = model_from_payload(resumed)
    rng.bit_generator.state = resumed["numpy_rng"]
    torch.random.set_rng_state(resumed["torch_rng"])
    if device.startswith("cuda") and resumed.get("cuda_rng") is not None:
      torch.cuda.set_rng_state_all(resumed["cuda_rng"])
  else:
    split = dataset.split(args.seed)
    mean, std, scale = dataset.normalization(split["train"])
    model = MotionContactMLP(
      config, mean, std, scale, loss_config=loss_config, joint_names=dataset.joint_names
    )
    if args.init_checkpoint:
      initial = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
      # Preserve the exact clip split and ensure legacy index-based splits refer
      # to the same motions. An unavailable old manifest is not silently guessed.
      if "clip_names" in initial:
        old_names = initial["clip_names"]
      else:
        old_metadata = json.loads(
          (Path(initial["cache"]) / "metadata.json").read_text()
        )
        old_names = [c["name"] for c in old_metadata["specification"]["clips"]]
      if "data_identity" in initial:
        old_identity = initial["data_identity"]
      else:
        old_metadata = json.loads(
          (Path(initial["cache"]) / "metadata.json").read_text()
        )
        old_identity = data_identity(old_metadata["specification"])
      if old_identity != data_identity(dataset.specification):
        parser.error(
          "Initialization source features, commands or motion metadata differ"
        )
      if old_names != [c["name"] for c in dataset.clips]:
        parser.error("Initialization requires the original ordered clip set")
      expected = dataset.split(initial["split"]["seed"])
      if any(
        initial["split"][key] != expected[key]
        for key in ("train", "validation", "test")
      ):
        parser.error(
          "Initialization command-group split differs from the current cache"
        )
      initialize_from_payload(model, initial)
      split = expected
  model = model.to(device)
  optimizer = torch.optim.AdamW(
    model.parameters(), lr=args.lr, weight_decay=args.weight_decay
  )
  step = resumed["step"] if resumed else 0
  best = resumed["best_score"] if resumed else float("inf")
  if resumed:
    optimizer.load_state_dict(resumed["optimizer"])
  eligible_anchors = int(
    (dataset.ends[split["train"]] - dataset.starts[split["train"]] + 1).sum()
  )
  try:
    budget = TrainingBudget.resolve(
      epochs=args.epochs,
      steps=args.steps,
      anchors=eligible_anchors,
      batch_size=args.batch_size,
      completed_steps=step,
    )
    schedule = ValidationSchedule(
      budget, every_steps=args.eval_every, every_epochs=args.eval_every_epochs
    )
  except ValueError as error:
    parser.error(str(error))
  if (
    resumed
    and resumed.get("samples_seen", step * args.batch_size) != step * args.batch_size
  ):
    parser.error(
      "Checkpoint sample count does not match its full-batch optimizer steps"
    )
  args.output.mkdir(parents=True, exist_ok=True)
  print(
    f"Budget: {budget.mode}; {eligible_anchors} draws/epoch; target step={budget.target_steps}, epoch={budget.epoch(budget.target_steps):.6f}; current step={step}, epoch={budget.epoch(step):.6f}",
    flush=True,
  )
  write_json(
    args.output / "split.json",
    split
    | {
      "names": {
        k: [dataset.clips[i]["name"] for i in split[k]]
        for k in ("train", "validation", "test")
      }
    },
  )
  write_json(
    args.output / "run.json",
    {
      "config": config.to_dict(),
      "settings": settings,
      "loss_config": loss_config.to_dict(),
      "phase_schema": PHASE_SCHEMA if config.phase_mode != "none" else None,
      "cache": str(args.cache.resolve()),
      "fingerprint": dataset.fingerprint,
      "device": device,
      "torch": str(torch.__version__),
      "threads": args.threads,
      "joint_names": dataset.joint_names,
      "resumed_from": str(args.resume) if args.resume else None,
      "initialized_from": str(args.init_checkpoint) if args.init_checkpoint else None,
      "label_semantics": "kinematic candidate contacts; standing target probability=1 and time=0",
      "tensorboard": args.tensorboard,
      "log_every": args.log_every,
      "training_budget": budget.to_dict(),
      "validation_schedule": schedule.to_dict(),
    },
  )
  started = time.monotonic()
  reporter = (
    TensorBoardLogger(
      args.output, config.to_dict(), dataset.joint_names, through_step=step
    )
    if args.tensorboard
    else None
  )
  window = TrainingWindow()

  def payload():
    return {
      "version": 2,
      "config": config.to_dict(),
      "loss_config": loss_config.to_dict(),
      "phase_schema": PHASE_SCHEMA if config.phase_mode != "none" else None,
      "clip_names": [c["name"] for c in dataset.clips],
      "data_identity": data_identity(dataset.specification),
      "settings": settings,
      "model": model.state_dict(),
      "optimizer": optimizer.state_dict(),
      "step": step,
      "samples_seen": step * args.batch_size,
      "epoch": budget.epoch(step),
      "training_budget": budget.to_dict(),
      "best_score": best,
      "fingerprint": dataset.fingerprint,
      "cache": str(args.cache.resolve()),
      "split": split,
      "joint_names": dataset.joint_names,
      "numpy_rng": rng.bit_generator.state,
      "torch_rng": torch.random.get_rng_state(),
      "cuda_rng": torch.cuda.get_rng_state_all() if device.startswith("cuda") else None,
    }

  def validate(log, train_metrics=None):
    nonlocal best
    metrics = evaluate(
      model,
      dataset,
      split["validation"],
      max_samples=args.validation_samples,
      batch_size=min(args.batch_size, 512),
      device=device,
    )
    metrics.update(epoch=budget.epoch(step), samples_seen=step * args.batch_size)
    record = {
      "step": step,
      "epoch": budget.epoch(step),
      "elapsed_s": time.monotonic() - started,
      "validation": metrics,
    }
    if train_metrics is not None:
      record["train"] = train_metrics
    log.write(json.dumps(record, allow_nan=False) + "\n")
    log.flush()
    if reporter is not None:
      reporter.validation(record)
    improved = metrics["selection_score"] < best
    if improved:
      best = metrics["selection_score"]
    snapshot = payload()
    save_checkpoint(args.output / "last.pt", snapshot)
    if improved:
      save_checkpoint(args.output / "best.pt", snapshot)
    print(
      f"step={step} epoch={budget.epoch(step):.4f} val_pose={metrics['pose_mae_rad']:.4f} rad copy={metrics['copy_current_pose_mae_rad']:.4f} contact_F1={metrics['contact']['f1']:.3f} time={metrics['time_mae_ms']} ms",
      flush=True,
    )

  try:
    with (
      (args.output / "metrics.jsonl").open("a" if resumed else "w") as log,
      (args.output / "train_metrics.jsonl").open(
        "a" if resumed else "w"
      ) as training_log,
    ):
      if not resumed:
        validate(log)
      while step < budget.target_steps:
        model.train()
        anchors = dataset.sample(
          split["train"],
          args.batch_size,
          rng,
          standing_probability=args.standing_probability,
        )
        batch = dataset.batch(anchors, device)
        optimizer.zero_grad(set_to_none=True)
        loss, terms = training_loss(model, batch)
        if not torch.isfinite(loss):
          raise FloatingPointError("Nonfinite loss; last checkpoint preserved")
        loss.backward()
        if model.phase_head is not None:
          terms["phase_head_grad_norm"] = torch.stack(
            [
              p.grad.detach().norm()
              for p in model.phase_head.parameters()
              if p.grad is not None
            ]
          ).norm()
          if config.phase_mode == "conditioned":
            terms["pose_phase_input_grad_norm"] = (
              model.pose.weight.grad[:, config.hidden[-1] :].detach().norm()
            )
        norm = torch.nn.utils.clip_grad_norm_(
          model.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        step += 1
        window.add(loss, terms, norm)
        if step % args.log_every == 0 or step == budget.target_steps:
          record = {
            "step": step,
            "epoch": budget.epoch(step),
            "train": window.finish(
              step=step,
              batch_size=args.batch_size,
              eligible_anchors=eligible_anchors,
              lr=optimizer.param_groups[0]["lr"],
            ),
          }
          training_log.write(json.dumps(record, allow_nan=False) + "\n")
          training_log.flush()
          if reporter is not None:
            reporter.training(record)
        if schedule.due(step):
          validate(
            log,
            {
              "loss": float(loss.detach()),
              "grad_norm": float(norm),
              **{key: float(value.detach()) for key, value in terms.items()},
            },
          )
  finally:
    if reporter is not None:
      reporter.close()
  print(
    f"Finished {budget.epoch(step):.6f} equivalent epochs ({step} steps) on {device}; checkpoints: {args.output}"
  )


if __name__ == "__main__":
  main()
