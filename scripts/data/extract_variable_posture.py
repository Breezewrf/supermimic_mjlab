"""Extract a 3D (vx, vy, wz) -> (q_mean, q_std) variable-posture table from MotionBrick."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.tasks.supermimic.mdp.variable_posture import VariablePostureTable


def _accumulate_from_dataset(dataset_dir: Path):
  manifest = json.loads((dataset_dir / "manifest.json").read_text())
  if not manifest.get("last_run_complete", True):
    raise ValueError("Source MotionBrick export has not completed")
  clips = manifest["clips"]
  names = sorted(clips)
  if not names:
    raise ValueError("No clips found in MotionBrick manifest")
  with np.load(dataset_dir / clips[names[0]]["file"], allow_pickle=False) as first:
    joint_names = first["joint_names"].tolist()
  num_joints = len(joint_names)
  stats: dict[tuple[float, float, float], list] = {}
  total_frames = 0
  for name in tqdm(names, desc="Extract variable posture (dataset)", mininterval=2):
    entry = clips[name]
    cmd = tuple(float(round(x, 6)) for x in entry["command"])
    with np.load(dataset_dir / entry["file"], allow_pickle=False) as source:
      if source["joint_names"].tolist() != joint_names:
        raise ValueError(f"Joint order mismatch in clip: {name}")
      q = np.asarray(source["joint_pos"], dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != num_joints or not np.isfinite(q).all():
      raise ValueError(f"Invalid joint_pos array in clip: {name}")
    bucket = stats.get(cmd)
    if bucket is None:
      bucket = [
        np.zeros(num_joints, dtype=np.float64),
        np.zeros(num_joints, dtype=np.float64),
        0,
      ]
      stats[cmd] = bucket
    bucket[0] += q.sum(axis=0)
    bucket[1] += np.square(q).sum(axis=0)
    bucket[2] += len(q)
    total_frames += len(q)
  metadata = {
    "source_kind": "motionbrick_dataset",
    "source_dir": str(dataset_dir.resolve()),
    "extraction_sha256": manifest.get("config_sha256"),
    "num_clips": len(names),
    "total_frames": total_frames,
  }
  return joint_names, stats, metadata


def _accumulate_from_cache(cache_dir: Path):
  meta = json.loads((cache_dir / "metadata.json").read_text())
  if not meta.get("complete"):
    raise ValueError("Motion prior cache is incomplete")
  spec = meta["specification"]
  joint_names = list(spec["joint_names"])
  num_joints = len(joint_names)
  features = np.load(cache_dir / "features.npy", mmap_mode="r", allow_pickle=False)
  stats: dict[tuple[float, float, float], list] = {}
  total_frames = 0
  for clip in tqdm(spec["clips"], desc="Extract variable posture (cache)", mininterval=2):
    cmd = tuple(float(round(x, 6)) for x in clip["command"])
    start = int(clip["offset"])
    stop = start + int(clip["frames"])
    q = np.asarray(features[start:stop, :num_joints], dtype=np.float64)
    if not np.isfinite(q).all():
      raise ValueError(f"Nonfinite joint_pos in cached clip: {clip['name']}")
    bucket = stats.get(cmd)
    if bucket is None:
      bucket = [
        np.zeros(num_joints, dtype=np.float64),
        np.zeros(num_joints, dtype=np.float64),
        0,
      ]
      stats[cmd] = bucket
    bucket[0] += q.sum(axis=0)
    bucket[1] += np.square(q).sum(axis=0)
    bucket[2] += len(q)
    total_frames += len(q)
  metadata = {
    "source_kind": "motion_prior_cache",
    "source_dir": str(cache_dir.resolve()),
    "cache_fingerprint": meta.get("fingerprint"),
    "extraction_sha256": spec.get("extraction_sha256"),
    "num_clips": len(spec["clips"]),
    "total_frames": total_frames,
  }
  return joint_names, stats, metadata


def build_posture_table(
  joint_names: list[str],
  stats: dict[tuple[float, float, float], list],
  metadata: dict,
  *,
  fill_neighbors: int = 8,
) -> VariablePostureTable:
  if not stats:
    raise ValueError("Cannot build posture table from empty statistics")
  commands = np.asarray(list(stats.keys()), dtype=np.float64)
  axes = tuple(np.unique(commands[:, axis]) for axis in range(3))
  index_maps = [{float(val): idx for idx, val in enumerate(ax)} for ax in axes]
  grid_shape = tuple(len(ax) for ax in axes)
  num_joints = len(joint_names)
  q_mean = np.zeros((*grid_shape, num_joints), dtype=np.float64)
  q_std = np.zeros((*grid_shape, num_joints), dtype=np.float64)
  observed = np.zeros(grid_shape, dtype=bool)
  for cmd, (sum_q, sum_q2, count) in stats.items():
    if count < 1:
      continue
    ix, iy, iz = (index_maps[d][cmd[d]] for d in range(3))
    mean = sum_q / count
    var = np.maximum(sum_q2 / count - np.square(mean), 0.0)
    q_mean[ix, iy, iz] = mean
    q_std[ix, iy, iz] = np.sqrt(var)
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
    obs_mean = q_mean[observed]
    obs_std = q_std[observed]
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
      q_mean[ix, iy, iz] = (weights[:, None] * obs_mean[nearest]).sum(axis=0)
      q_std[ix, iy, iz] = (weights[:, None] * obs_std[nearest]).sum(axis=0)

  full_metadata = {
    **metadata,
    "unique_commands": len(stats),
    "grid_shape": list(grid_shape),
    "observed_cells": int(observed.sum()),
    "filled_cells": int(len(missing_indices)),
    "fill_neighbors": fill_neighbors,
  }
  return VariablePostureTable(
    tuple(torch.from_numpy(ax.astype(np.float32)) for ax in axes),
    torch.from_numpy(q_mean.astype(np.float32)),
    torch.from_numpy(q_std.astype(np.float32)),
    joint_names,
    observed_mask=torch.from_numpy(observed),
    metadata=full_metadata,
  )


def parser() -> argparse.ArgumentParser:
  p = argparse.ArgumentParser(description=__doc__)
  source = p.add_mutually_exclusive_group()
  source.add_argument(
    "--dataset",
    type=Path,
    default=Path("outputs/motionbrick_joint_states_combined"),
    help="MotionBrick exported joint-states directory containing manifest.json",
  )
  source.add_argument(
    "--cache",
    type=Path,
    help="Optional precomputed motion_prior cache directory (faster mmap read)",
  )
  p.add_argument(
    "--output",
    type=Path,
    default=Path("outputs/variable_posture/motionbrick_posture_table.pt"),
    help="Destination .pt file for the extracted posture table",
  )
  p.add_argument(
    "--fill-neighbors",
    type=int,
    default=8,
    help="Number of nearest observed grid cells for IDW filling of missing cells",
  )
  return p


def main():
  args = parser().parse_args()
  if args.fill_neighbors < 1:
    raise ValueError("--fill-neighbors must be positive")
  if args.cache is not None:
    joint_names, stats, metadata = _accumulate_from_cache(args.cache)
  else:
    joint_names, stats, metadata = _accumulate_from_dataset(args.dataset)
  table = build_posture_table(
    joint_names, stats, metadata, fill_neighbors=args.fill_neighbors
  )
  out_path = table.save(args.output)
  summary = {
    "output": str(out_path.resolve()),
    "grid_shape": list(table.grid_shape),
    "joint_names": table.joint_names,
    "axes": {
      name: [float(v) for v in ax.tolist()]
      for name, ax in zip(("vx", "vy", "wz"), table.axes)
    },
    "q_std_min_rad": float(table.q_std.min()),
    "q_std_median_rad": float(table.q_std.median()),
    "q_std_max_rad": float(table.q_std.max()),
    "metadata": table.metadata,
  }
  summary_path = out_path.with_suffix(".summary.json")
  summary_path.write_text(json.dumps(summary, indent=2) + "\n")
  print(
    f"Saved variable posture table to {out_path} "
    f"(grid={table.grid_shape}, observed={table.metadata['observed_cells']}, "
    f"filled={table.metadata['filled_cells']}, joints={table.num_joints})"
  )


if __name__ == "__main__":
  main()
