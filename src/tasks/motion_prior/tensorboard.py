"""Live TensorBoard scalars and reproducible backfill from saved JSONL logs.

Run: python -m src.tasks.motion_prior.tensorboard --run outputs/motion_prior/train
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch


def scalar_metrics(prefix, metrics, config, joint_names):
  """Name only meaningful numeric scalars; omit huge per-clip tables."""
  result = {}

  def walk(values, path):
    for key, value in values.items():
      name = f"{path}/{key}"
      if isinstance(value, dict):
        walk(value, name)
      elif (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
      ):
        result[name] = value

  walk(metrics, prefix)
  for key in ("pose_mae_per_horizon_rad", "copy_mae_per_horizon_rad"):
    for i, value in enumerate(metrics.get(key, []), 1):
      result[
        f"{prefix}/horizon/{i * config['spacing_s']:.3f}s/{key.removesuffix('_per_horizon_rad')}_rad"
      ] = value
  for name, value in zip(joint_names, metrics.get("pose_mae_per_joint_rad", [])):
    result[f"{prefix}/joints/{name}/pose_mae_rad"] = value
  for side, value in zip(("left", "right"), metrics.get("time_mae_per_foot_ms", [])):
    if value is not None:
      result[f"{prefix}/time/{side}_mae_ms"] = value
  for i, value in enumerate(metrics.get("phase_mae_per_horizon_cycles", [])):
    if value is not None:
      result[f"{prefix}/phase/horizon/{i * config['spacing_s']:.3f}s/mae_cycles"] = (
        value
      )
  for side, value in zip(
    ("left", "right"), metrics.get("phase_mae_per_foot_cycles", [])
  ):
    if value is not None:
      result[f"{prefix}/phase/{side}_mae_cycles"] = value
  return result


def read_records(path, through_step=None):
  """Last record wins at repeated steps, e.g. after resuming an old checkpoint."""
  records = {}
  if Path(path).exists():
    lines = Path(path).read_text().splitlines()
    for index, line in enumerate(lines):
      if not line.strip():
        continue
      try:
        record = json.loads(line)
      except json.JSONDecodeError:
        if index == len(lines) - 1:
          # A process can die while appending the last JSONL line.
          continue
        raise
      if through_step is None or record["step"] <= through_step:
        records[record["step"]] = record
  return [records[step] for step in sorted(records)]


class TensorBoardLogger:
  def __init__(self, run, config, joint_names, *, directory=None, through_step=None):
    from torch.utils.tensorboard import SummaryWriter

    self.run = Path(run)
    self.config = config
    self.joint_names = joint_names
    self.directory = (
      Path(directory) if directory is not None else self.run / "tensorboard"
    )
    # Reconstruct committed JSONL history on each launch. START at step 0 purges
    # old displayed scalars before replay, preventing duplicates/stale futures.
    self.writer = SummaryWriter(str(self.directory), purge_step=0, flush_secs=10)
    for record in read_records(self.run / "metrics.jsonl", through_step):
      self.validation(record)
    for record in read_records(self.run / "train_metrics.jsonl", through_step):
      self.training(record)
    self.writer.add_text(
      "run/schema",
      json.dumps(
        {
          "config": config,
          "joint_names": joint_names,
          "contact_labels": "kinematic candidates",
          "historical_train_snapshot": "one batch at validation; not a window average",
        },
        indent=2,
      ),
      global_step=through_step or 0,
    )
    self.writer.flush()

  def write(self, values, step):
    for name, value in values.items():
      if math.isfinite(value):
        self.writer.add_scalar(name, value, global_step=step)

  def validation(self, record):
    values = scalar_metrics(
      "validation", record["validation"], self.config, self.joint_names
    )
    # Legacy training records describe just the final batch of each interval.
    values.update(
      {
        f"train_snapshot/{name}": value
        for name, value in record.get("train", {}).items()
      }
    )
    self.write(values, record["step"])
    self.writer.flush()

  def training(self, record):
    self.write(
      {f"train/{name}": value for name, value in record["train"].items()},
      record["step"],
    )

  def close(self):
    self.writer.flush()
    self.writer.close()


class TrainingWindow:
  """Accumulate detached device scalars; synchronize once per logging window."""

  def __init__(self):
    self.total = None
    self.maximum = None
    self.count = 0
    self.names = None

  @torch.no_grad()
  def add(self, loss, terms, gradient_norm):
    values = {"loss": loss, **terms, "grad_norm": gradient_norm}
    self.names = list(values)
    vector = torch.stack([value.detach() for value in values.values()])
    self.total = vector.clone() if self.total is None else self.total + vector
    self.maximum = (
      gradient_norm.detach().clone()
      if self.maximum is None
      else torch.maximum(self.maximum, gradient_norm.detach())
    )
    self.count += 1

  def finish(self, *, step, batch_size, eligible_anchors, lr):
    if not self.count:
      raise ValueError("Empty training window")
    values = (self.total / self.count).cpu().tolist()
    result = dict(zip(self.names, values))
    result.update(
      grad_norm_max=float(self.maximum),
      window_steps=self.count,
      lr=lr,
      samples_seen=step * batch_size,
      sampling_passes_equivalent=step * batch_size / eligible_anchors,
      epoch=step * batch_size / eligible_anchors,
    )
    self.__init__()
    return result


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--run", type=Path, required=True)
  parser.add_argument("--output", type=Path)
  args = parser.parse_args()
  run = json.loads((args.run / "run.json").read_text())
  logger = TensorBoardLogger(
    args.run, run["config"], run["joint_names"], directory=args.output
  )
  logger.close()
  print(f"TensorBoard logs: {logger.directory}")


if __name__ == "__main__":
  main()
