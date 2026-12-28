"""Extract MotionBrick posture statistics by velocity and optional gait phase."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.tasks.supermimic.mdp.variable_posture import VariablePostureTable


def _grid_resample_idw(
  axes: tuple[np.ndarray, np.ndarray, np.ndarray],
  sample_coords: np.ndarray,
  sample_values: list[np.ndarray],
  *,
  k: int = 8,
  snap_tol: float = 1e-3,
  scales: tuple[float, float, float] = (0.2, 0.2, 0.1),
) -> tuple[list[np.ndarray], np.ndarray]:
  """Resample scattered 3D velocity points onto a rectilinear grid via k-NN IDW."""
  grid_shape = tuple(len(ax) for ax in axes)
  gx, gy, gz = np.meshgrid(*axes, indexing="ij")
  grid_points = np.stack((gx, gy, gz), axis=-1).reshape(-1, 3)
  scale_vec = np.asarray(scales, dtype=np.float64)
  norm_samples = sample_coords / scale_vec
  norm_grid = grid_points / scale_vec
  k_eff = min(k, len(sample_coords))
  outputs = [
    np.zeros((len(grid_points), *val.shape[1:]), dtype=np.float64)
    for val in sample_values
  ]
  nearest_dist = np.zeros(len(grid_points), dtype=np.float64)
  # Chunked distance computation keeps memory small (~4959 x 4951 floats ~ 190 MB).
  chunk_size = 512
  for start in range(0, len(grid_points), chunk_size):
    stop = min(start + chunk_size, len(grid_points))
    diff = norm_grid[start:stop, None, :] - norm_samples[None, :, :]
    dist_sq = np.square(diff).sum(axis=-1)
    idx = np.argpartition(dist_sq, k_eff - 1, axis=1)[:, :k_eff]
    row = np.arange(stop - start)[:, None]
    d2 = dist_sq[row, idx]
    order = np.argsort(d2, axis=1)
    idx = idx[row, order]
    d2 = d2[row, order]
    min_d = np.sqrt(d2[:, 0])
    nearest_dist[start:stop] = min_d
    weights = 1.0 / np.maximum(d2, 1e-12)
    weights /= weights.sum(axis=1, keepdims=True)
    snapped = min_d < snap_tol
    if snapped.any():
      weights[snapped] = 0.0
      weights[snapped, 0] = 1.0
    for out, val in zip(outputs, sample_values):
      gathered = val[idx]  # [chunk, k, ...]
      w = weights.reshape(*weights.shape, *([1] * (val.ndim - 1)))
      out[start:stop] = (w * gathered).sum(axis=1)
  reshaped = [out.reshape(*grid_shape, *val.shape[1:]) for out, val in zip(outputs, sample_values)]
  return reshaped, nearest_dist.reshape(grid_shape)


def _clip_phase_posture_stats(
  q: np.ndarray,
  ev_frame: np.ndarray,
  ev_foot: np.ndarray,
  ev_kind: np.ndarray,
  fps: float,
  phase_bins: int,
  *,
  min_stride_s: float = 0.3,
  max_stride_s: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, bool]:
  """Compute [P, J] (mean, std) per left-foot touchdown phase bin for one clip."""
  num_frames, num_joints = q.shape
  td = ev_frame[(ev_foot == 0) & (ev_kind == 1)]
  phase = np.empty(num_frames, dtype=np.float64)
  valid = np.zeros(num_frames, dtype=bool)
  for i in range(len(td) - 1):
    start, stop = int(td[i]), int(td[i + 1])
    if start < 0 or stop > num_frames or stop <= start:
      continue
    gap = (stop - start) / fps
    if min_stride_s <= gap <= max_stride_s:
      phase[start:stop] = np.arange(stop - start, dtype=np.float64) / (stop - start)
      valid[start:stop] = True
  if not valid.any():
    # Standing or stride-free clip: phase-invariant posture broadcast across all bins.
    overall_mean = q.mean(axis=0)
    overall_std = np.sqrt(np.maximum(np.square(q - overall_mean).mean(axis=0), 0.0))
    return (
      np.broadcast_to(overall_mean[None, :], (phase_bins, num_joints)).copy(),
      np.broadcast_to(overall_std[None, :], (phase_bins, num_joints)).copy(),
      False,
    )
  bins = np.floor(phase[valid] * phase_bins + 0.5).astype(np.int64) % phase_bins
  q_valid = q[valid]
  mean_bins = np.zeros((phase_bins, num_joints), dtype=np.float64)
  std_bins = np.zeros((phase_bins, num_joints), dtype=np.float64)
  populated = np.zeros(phase_bins, dtype=bool)
  for b in range(phase_bins):
    sel = bins == b
    if sel.any():
      qb = q_valid[sel]
      mb = qb.mean(axis=0)
      mean_bins[b] = mb
      std_bins[b] = np.sqrt(np.maximum(np.square(qb - mb).mean(axis=0), 0.0))
      populated[b] = True
  if not populated.all():
    known = np.flatnonzero(populated)
    for b in np.flatnonzero(~populated):
      circ_dist = np.minimum(np.abs(known - b), phase_bins - np.abs(known - b))
      w = 1.0 / np.maximum(np.square(circ_dist.astype(np.float64)), 1e-12)
      w /= w.sum()
      mean_bins[b] = (w[:, None] * mean_bins[known]).sum(axis=0)
      std_bins[b] = (w[:, None] * std_bins[known]).sum(axis=0)
  return mean_bins, std_bins, True


def _accumulate_from_dataset(
  dataset_dir: Path,
  *,
  velocity_key: str = "measured",
  phase_bins: int = 0,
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
  with np.load(dataset_dir / clips[names[0]]["file"], allow_pickle=False) as first:
    joint_names = first["joint_names"].tolist()
  num_joints = len(joint_names)
  nominal_commands = np.asarray(
    [clips[name]["command"] for name in names], dtype=np.float64
  )
  nominal_axes = tuple(
    np.unique(np.round(nominal_commands[:, d], 6)) for d in range(3)
  )
  total_frames = 0
  stats: dict[tuple[float, float, float], list] = {}
  if velocity_key == "command" and phase_bins == 0:
    for name in tqdm(names, desc="Extract variable posture (command)", mininterval=2):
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
      "velocity_key": "command",
      "source_dir": str(dataset_dir.resolve()),
      "extraction_sha256": manifest.get("config_sha256"),
      "num_clips": len(names),
      "total_frames": total_frames,
    }
    return joint_names, nominal_axes, stats, None, metadata

  coords = []
  means = []
  stds = []
  phase_clips = 0
  desc = (
    f"Extract 4D variable posture ({velocity_key}, P={phase_bins})"
    if phase_bins > 0
    else "Extract variable posture (measured)"
  )
  for name in tqdm(names, desc=desc, mininterval=2):
    entry = clips[name]
    with np.load(dataset_dir / entry["file"], allow_pickle=False) as source:
      if source["joint_names"].tolist() != joint_names:
        raise ValueError(f"Joint order mismatch in clip: {name}")
      q = np.asarray(source["joint_pos"], dtype=np.float64)
      if velocity_key == "measured":
        mv = np.asarray(source["measured_velocity"], dtype=np.float64)
      if phase_bins > 0:
        fps = float(source["fps"])
        ev_frame = np.asarray(source["event_frame"], dtype=np.int64)
        ev_foot = np.asarray(source["event_foot"], dtype=np.int64)
        ev_kind = np.asarray(source["event_kind"], dtype=np.int64)
    if q.ndim != 2 or q.shape[1] != num_joints or not np.isfinite(q).all():
      raise ValueError(f"Invalid joint_pos array in clip: {name}")
    if phase_bins > 0:
      mean_q, std_q, had_strides = _clip_phase_posture_stats(
        q,
        ev_frame,
        ev_foot,
        ev_kind,
        fps,
        phase_bins,
        min_stride_s=min_stride_s,
        max_stride_s=max_stride_s,
      )
      phase_clips += int(had_strides)
    else:
      mean_q = q.mean(axis=0)
      std_q = np.sqrt(np.maximum(np.square(q - mean_q).mean(axis=0), 0.0))
    if velocity_key == "command":
      cmd = tuple(float(round(value, 6)) for value in entry["command"])
      # Combine clips with the same command using their per-phase second moments.
      bucket = stats.setdefault(cmd, [np.zeros_like(mean_q), np.zeros_like(mean_q), 0])
      bucket[0] += mean_q
      bucket[1] += np.square(mean_q) + np.square(std_q)
      bucket[2] += 1
    else:
      if mv.shape != (len(q), 3) or not np.isfinite(mv).all():
        raise ValueError(f"Invalid measured_velocity array in clip: {name}")
      coords.append(mv.mean(axis=0))
      means.append(mean_q)
      stds.append(std_q)
    total_frames += len(q)
  metadata = {
    "source_kind": "motionbrick_dataset",
    "velocity_key": "command" if velocity_key == "command" else "measured_velocity",
    "source_dir": str(dataset_dir.resolve()),
    "extraction_sha256": manifest.get("config_sha256"),
    "num_clips": len(names),
    "total_frames": total_frames,
  }
  if phase_bins > 0:
    metadata.update(
      phase_bins=phase_bins,
      phase_reference="left_foot_touchdown",
      phase_clips=phase_clips,
      min_stride_s=min_stride_s,
      max_stride_s=max_stride_s,
    )
  if velocity_key == "command":
    return joint_names, nominal_axes, stats, None, metadata
  scattered = (
    np.asarray(coords, dtype=np.float64),
    np.asarray(means, dtype=np.float64),
    np.asarray(stds, dtype=np.float64),
  )
  return joint_names, nominal_axes, None, scattered, metadata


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
    "velocity_key": "command",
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
  posture_shape = stats[next(iter(stats))][0].shape
  q_mean = np.zeros((*grid_shape, *posture_shape), dtype=np.float64)
  q_std = np.zeros_like(q_mean)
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
      q_mean[ix, iy, iz] = np.tensordot(weights, obs_mean[nearest], axes=1)
      q_std[ix, iy, iz] = np.tensordot(weights, obs_std[nearest], axes=1)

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


def build_posture_table_from_measured(
  joint_names: list[str],
  axes: tuple[np.ndarray, np.ndarray, np.ndarray],
  sample_coords: np.ndarray,
  sample_means: np.ndarray,
  sample_stds: np.ndarray,
  metadata: dict,
  *,
  fill_neighbors: int = 8,
) -> VariablePostureTable:
  if not len(sample_coords):
    raise ValueError("Cannot build posture table from empty measured samples")
  (q_mean, q_std), nearest_dist = _grid_resample_idw(
    axes, sample_coords, [sample_means, sample_stds], k=fill_neighbors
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
    help="Optional precomputed motion_prior cache directory (only with --velocity-key command)",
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
    help="Destination .pt file (default: outputs/variable_posture/<velocity-key>/posture_3d.pt or posture_4d_p<N>.pt)",
  )
  p.add_argument(
    "--phase-bins",
    type=int,
    default=0,
    help="With --dataset, extract a 4D (vx, vy, wz, phase) table aligned to left-foot touchdown (e.g. 16)",
  )
  p.add_argument(
    "--waist-pitch-std",
    type=float,
    help="Override waist_pitch_joint std in radians for every cell and phase",
  )
  p.add_argument("--min-stride-s", type=float, default=0.3)
  p.add_argument("--max-stride-s", type=float, default=3.0)
  p.add_argument(
    "--fill-neighbors",
    type=int,
    default=8,
    help="Number of nearest samples for IDW resampling/filling",
  )
  return p


def main(argv=None):
  args = parser().parse_args(argv)
  if args.waist_pitch_std is not None and (
    not np.isfinite(args.waist_pitch_std) or args.waist_pitch_std <= 0
  ):
    raise ValueError("--waist-pitch-std must be positive and finite")
  if args.fill_neighbors < 1:
    raise ValueError("--fill-neighbors must be positive")
  if args.phase_bins < 0 or args.phase_bins == 1:
    raise ValueError("--phase-bins must be 0 (3D) or >= 2 (4D)")
  if not 0 < args.min_stride_s < args.max_stride_s:
    raise ValueError("Stride bounds must be positive and ordered")
  if args.cache is not None:
    if args.velocity_key != "command" or args.phase_bins > 0:
      raise ValueError(
        "--velocity-key measured and --phase-bins require --dataset"
      )
    joint_names, stats, metadata = _accumulate_from_cache(args.cache)
    table = build_posture_table(
      joint_names, stats, metadata, fill_neighbors=args.fill_neighbors
    )
  else:
    joint_names, axes, stats, scattered, metadata = _accumulate_from_dataset(
      args.dataset,
      velocity_key=args.velocity_key,
      phase_bins=args.phase_bins,
      min_stride_s=args.min_stride_s,
      max_stride_s=args.max_stride_s,
    )
    if scattered is not None:
      coords, means, stds = scattered
      table = build_posture_table_from_measured(
        joint_names,
        axes,
        coords,
        means,
        stds,
        metadata,
        fill_neighbors=args.fill_neighbors,
      )
    else:
      table = build_posture_table(
        joint_names, stats, metadata, fill_neighbors=args.fill_neighbors
      )
  stem = f"posture_4d_p{table.phase_bins}" if table.has_phase else "posture_3d"
  if args.waist_pitch_std is not None:
    joint = "waist_pitch_joint"
    if joint not in table.joint_names:
      raise ValueError(f"--waist-pitch-std requires {joint} in the dataset")
    # Rebuild the packed lookup tensor together with the serialized statistics.
    payload = table.to_dict()
    payload["q_std"][..., table.joint_names.index(joint)] = args.waist_pitch_std
    payload["metadata"]["joint_std_overrides_rad"] = {joint: args.waist_pitch_std}
    table = VariablePostureTable.from_dict(payload)
    stem += f"_waist_pitch_std_{args.waist_pitch_std}"
  output = args.output or Path("outputs/variable_posture") / args.velocity_key / f"{stem}.pt"
  out_path = table.save(output)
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
    f"(key={table.metadata['velocity_key']}, grid={table.grid_shape}, "
    f"phase_bins={table.phase_bins}, "
    f"observed={table.metadata['observed_cells']}, "
    f"filled={table.metadata['filled_cells']}, joints={table.num_joints})"
  )


if __name__ == "__main__":
  main()
