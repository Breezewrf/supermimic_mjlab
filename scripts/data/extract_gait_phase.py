"""Extract a 3D (vx, vy, wz) -> (period, stance_ratio) gait phase table from MotionBrick."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.data.extract_variable_posture import _grid_resample_idw
from src.tasks.supermimic.mdp.gait_phase import GaitPhaseTable


def _accumulate_from_dataset(
  dataset_dir: Path,
  *,
  velocity_key: str = "measured",
  min_stride_s: float = 0.3,
  max_stride_s: float = 3.0,
):
  manifest = json.loads((dataset_dir / "manifest.json").read_text())
  if not manifest.get("last_run_complete", True):
    raise ValueError("Source MotionBrick export has not completed")
  clips = manifest["clips"]
  names = sorted(clips)
  if not names:
    raise ValueError("No clips found in MotionBrick manifest")
  nominal_commands = np.asarray(
    [clips[name]["command"] for name in names], dtype=np.float64
  )
  nominal_axes = tuple(
    np.unique(np.round(nominal_commands[:, d], 6)) for d in range(3)
  )
  all_commands: set[tuple[float, float, float]] = set()
  stats: dict[tuple[float, float, float], list] = {}
  coords, periods, stances = [], [], []
  total_strides = 0
  skipped_no_stride = 0
  for name in tqdm(
    names, desc=f"Extract gait phase ({velocity_key})", mininterval=2
  ):
    entry = clips[name]
    cmd = tuple(float(round(x, 6)) for x in entry["command"])
    all_commands.add(cmd)
    with np.load(dataset_dir / entry["file"], allow_pickle=False) as source:
      fps = float(source["fps"])
      contact = np.asarray(source["contact"], dtype=np.float64)
      ambiguous = np.asarray(source["contact_ambiguous"], dtype=bool)
      penetration = np.asarray(source["penetration"], dtype=bool)
      valid = ~(ambiguous | penetration)
      ev_frame = np.asarray(source["event_frame"], dtype=np.int64)
      ev_foot = np.asarray(source["event_foot"], dtype=np.int64)
      ev_kind = np.asarray(source["event_kind"], dtype=np.int64)
      mv = (
        np.asarray(source["measured_velocity"], dtype=np.float64)
        if velocity_key == "measured"
        else None
      )
    gaps_all = []
    for foot in (0, 1):
      td = ev_frame[(ev_foot == foot) & (ev_kind == 1)]
      if len(td) > 1:
        gaps = np.diff(td) / fps
        ok = (gaps >= min_stride_s) & (gaps <= max_stride_s)
        if ok.any():
          gaps_all.append(gaps[ok])
    if not gaps_all:
      skipped_no_stride += 1
      continue
    strides = np.concatenate(gaps_all)
    total_strides += len(strides)
    valid_count = int(valid.sum())
    if valid_count > 0:
      stance_sum = float(contact[valid].sum())
      stance_count = valid_count
    else:
      stance_sum = float(contact.sum())
      stance_count = int(contact.size)
    if velocity_key == "measured":
      if mv is None or mv.ndim != 2 or mv.shape != (len(contact), 3) or not np.isfinite(mv).all():
        raise ValueError(f"Invalid measured_velocity array in clip: {name}")
      coords.append(mv.mean(axis=0))
      periods.append(float(np.median(strides)))
      stances.append(float(np.clip(stance_sum / stance_count, 0.05, 0.95)))
    else:
      bucket = stats.get(cmd)
      if bucket is None:
        bucket = [[], 0.0, 0]
        stats[cmd] = bucket
      bucket[0].append(strides)
      bucket[1] += stance_sum
      bucket[2] += stance_count
  metadata = {
    "source_kind": "motionbrick_dataset",
    "velocity_key": "measured_velocity" if velocity_key == "measured" else "command",
    "source_dir": str(dataset_dir.resolve()),
    "extraction_sha256": manifest.get("config_sha256"),
    "num_clips": len(names),
    "total_valid_strides": total_strides,
    "clips_without_strides": skipped_no_stride,
    "min_stride_s": min_stride_s,
    "max_stride_s": max_stride_s,
  }
  if velocity_key == "measured":
    scattered = (
      np.asarray(coords, dtype=np.float64),
      np.asarray(periods, dtype=np.float64),
      np.asarray(stances, dtype=np.float64),
    )
    return nominal_axes, all_commands, None, scattered, metadata
  return nominal_axes, all_commands, stats, None, metadata


def build_gait_phase_table(
  all_commands: set[tuple[float, float, float]],
  stats: dict[tuple[float, float, float], list],
  metadata: dict,
  *,
  fill_neighbors: int = 8,
) -> GaitPhaseTable:
  if not stats:
    raise ValueError("Cannot build gait phase table from empty stride statistics")
  commands = np.asarray(sorted(all_commands | set(stats.keys())), dtype=np.float64)
  axes = tuple(np.unique(commands[:, axis]) for axis in range(3))
  index_maps = [{float(val): idx for idx, val in enumerate(ax)} for ax in axes]
  grid_shape = tuple(len(ax) for ax in axes)
  period = np.zeros(grid_shape, dtype=np.float64)
  stance_ratio = np.zeros(grid_shape, dtype=np.float64)
  observed = np.zeros(grid_shape, dtype=bool)
  for cmd, (stride_lists, stance_sum, stance_count) in stats.items():
    if not stride_lists or stance_count < 1:
      continue
    ix, iy, iz = (index_maps[d][cmd[d]] for d in range(3))
    strides = np.concatenate(stride_lists)
    period[ix, iy, iz] = float(np.median(strides))
    stance_ratio[ix, iy, iz] = float(np.clip(stance_sum / stance_count, 0.05, 0.95))
    observed[ix, iy, iz] = True

  missing_indices = np.argwhere(~observed)
  if len(missing_indices):
    obs_indices = np.argwhere(observed)
    scales = np.array(
      [max(float(ax[-1] - ax[0]), 1.0) for ax in axes], dtype=np.float64
    )
    obs_coords = np.stack(
      [axes[d][obs_indices[:, d]] / scales[d] for d in range(3)], axis=-1
    )
    obs_period = period[observed]
    obs_stance = stance_ratio[observed]
    k = min(fill_neighbors, len(obs_indices))
    for ix, iy, iz in missing_indices:
      point = np.array(
        [axes[0][ix] / scales[0], axes[1][iy] / scales[1], axes[2][iz] / scales[2]],
        dtype=np.float64,
      )
      dist_sq = np.square(obs_coords - point).sum(axis=-1)
      nearest = np.argpartition(dist_sq, k - 1)[:k]
      weights = 1.0 / np.maximum(dist_sq[nearest], 1e-12)
      weights /= weights.sum()
      period[ix, iy, iz] = float((weights * obs_period[nearest]).sum())
      stance_ratio[ix, iy, iz] = float((weights * obs_stance[nearest]).sum())

  full_metadata = {
    **metadata,
    "grid_shape": list(grid_shape),
    "observed_cells": int(observed.sum()),
    "filled_cells": int(len(missing_indices)),
    "fill_neighbors": fill_neighbors,
  }
  return GaitPhaseTable(
    tuple(torch.from_numpy(ax.astype(np.float32)) for ax in axes),
    torch.from_numpy(period.astype(np.float32)),
    torch.from_numpy(stance_ratio.astype(np.float32)),
    observed_mask=torch.from_numpy(observed),
    metadata=full_metadata,
  )


def build_gait_phase_table_from_measured(
  axes: tuple[np.ndarray, np.ndarray, np.ndarray],
  sample_coords: np.ndarray,
  sample_periods: np.ndarray,
  sample_stances: np.ndarray,
  metadata: dict,
  *,
  fill_neighbors: int = 8,
) -> GaitPhaseTable:
  if not len(sample_coords):
    raise ValueError("Cannot build gait phase table from empty measured samples")
  (period, stance_ratio), nearest_dist = _grid_resample_idw(
    axes, sample_coords, [sample_periods, sample_stances], k=fill_neighbors
  )
  observed = nearest_dist <= 1.0
  full_metadata = {
    **metadata,
    "num_samples": int(len(sample_coords)),
    "grid_shape": [len(ax) for ax in axes],
    "observed_cells": int(observed.sum()),
    "filled_cells": int((~observed).sum()),
    "fill_neighbors": fill_neighbors,
    "nearest_normalized_dist_median": float(np.median(nearest_dist)),
    "nearest_normalized_dist_max": float(np.max(nearest_dist)),
  }
  return GaitPhaseTable(
    tuple(torch.from_numpy(ax.astype(np.float32)) for ax in axes),
    torch.from_numpy(period.astype(np.float32)),
    torch.from_numpy(stance_ratio.astype(np.float32)),
    observed_mask=torch.from_numpy(observed),
    metadata=full_metadata,
  )


def parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument(
    "--dataset",
    type=Path,
    default=Path("outputs/motionbrick_joint_states_combined"),
    help="MotionBrick exported joint-states directory containing manifest.json",
  )
  p.add_argument(
    "--velocity-key",
    choices=("measured", "command"),
    default="measured",
    help="Key table by each clip's actual mean measured_velocity (default) or nominal filename command",
  )
  p.add_argument(
    "--output",
    type=Path,
    help="Destination .pt file (default: outputs/variable_posture/<velocity-key>/gait_phase.pt)",
  )
  p.add_argument("--min-stride-s", type=float, default=0.3)
  p.add_argument("--max-stride-s", type=float, default=3.0)
  p.add_argument("--fill-neighbors", type=int, default=8)
  return p


def main():
  args = parser().parse_args()
  if not 0 < args.min_stride_s < args.max_stride_s:
    raise ValueError("Stride bounds must be positive and ordered")
  if args.fill_neighbors < 1:
    raise ValueError("--fill-neighbors must be positive")
  axes, all_commands, stats, scattered, metadata = _accumulate_from_dataset(
    args.dataset,
    velocity_key=args.velocity_key,
    min_stride_s=args.min_stride_s,
    max_stride_s=args.max_stride_s,
  )
  if scattered is not None:
    coords, periods, stances = scattered
    table = build_gait_phase_table_from_measured(
      axes,
      coords,
      periods,
      stances,
      metadata,
      fill_neighbors=args.fill_neighbors,
    )
  else:
    table = build_gait_phase_table(
      all_commands, stats, metadata, fill_neighbors=args.fill_neighbors
    )
  output = args.output or Path("outputs/variable_posture") / args.velocity_key / "gait_phase.pt"
  out_path = table.save(output)
  summary = {
    "output": str(out_path.resolve()),
    "grid_shape": list(table.grid_shape),
    "axes": {
      name: [float(v) for v in ax.tolist()]
      for name, ax in zip(("vx", "vy", "wz"), table.axes)
    },
    "period_min_s": float(table.period.min()),
    "period_median_s": float(table.period.median()),
    "period_max_s": float(table.period.max()),
    "stance_ratio_min": float(table.stance_ratio.min()),
    "stance_ratio_median": float(table.stance_ratio.median()),
    "stance_ratio_max": float(table.stance_ratio.max()),
    "metadata": table.metadata,
  }
  out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
  print(
    f"Saved gait phase table to {out_path} "
    f"(key={table.metadata['velocity_key']}, grid={table.grid_shape}, "
    f"observed={table.metadata['observed_cells']}, "
    f"filled={table.metadata['filled_cells']}, "
    f"period=[{summary['period_min_s']:.3f}, {summary['period_max_s']:.3f}]s, "
    f"stance=[{summary['stance_ratio_min']:.3f}, {summary['stance_ratio_max']:.3f}])"
  )


if __name__ == "__main__":
  main()
