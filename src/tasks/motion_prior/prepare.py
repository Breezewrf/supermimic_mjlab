"""Prepare an atomic, resumable NumPy cache of exported MotionBrick states.

Run: python -m src.tasks.motion_prior.prepare --help
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .phase import PHASE_SCHEMA, phase_targets

ROOT = Path(__file__).resolve().parents[3]
CACHE_VERSION = 1


def write_json(path, value):
  path = Path(path)
  with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as file:
    temporary = Path(file.name)
    try:
      json.dump(value, file, indent=2, allow_nan=False)
      file.write("\n")
      file.flush()
      os.fsync(file.fileno())
    except BaseException:
      temporary.unlink(missing_ok=True)
      raise
  os.replace(temporary, path)


def inverse_rotate(quaternion, vectors):
  # wxyz, world vector -> body frame.
  axis = -quaternion[..., 1:]
  cross = 2 * np.cross(axis, vectors)
  return vectors + quaternion[..., :1] * cross + np.cross(axis, cross)


def state_features(q, qd, root_pose, root_velocity, ground_z):
  quaternion = root_pose[:, 3:7]
  quaternion = quaternion / np.linalg.norm(quaternion, axis=-1, keepdims=True)
  w, x, y, z = quaternion.T
  yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
  c, s = np.cos(yaw), np.sin(yaw)
  vx, vy, vz = root_velocity[:, :3].T
  velocity = np.stack((c * vx + s * vy, -s * vx + c * vy, vz), axis=-1)
  omega = inverse_rotate(quaternion, root_velocity[:, 3:])
  gravity = inverse_rotate(quaternion, np.array([0, 0, -1], dtype=np.float32))
  return np.concatenate(
    (q, qd, velocity, omega, gravity, root_pose[:, 2:3] - ground_z), axis=-1
  ).astype(np.float32)


def event_targets(
  contact,
  event_frame,
  event_foot,
  event_kind,
  fps,
  contact_valid,
  min_stride_s,
  max_stride_s,
):
  """Strictly future touchdown indices; suspect events are masked, never skipped."""
  count = len(contact)
  next_frame = np.full((count, 2), -1, dtype=np.int32)
  time_valid = np.ones((count, 2), dtype=bool)
  short_count = long_count = 0
  valid = contact_valid.copy()
  for foot in range(2):
    events = event_frame[(event_foot == foot) & (event_kind == 1)]
    if not len(events):
      continue
    gaps = np.diff(events) / fps
    suspect = np.zeros(len(events), dtype=bool)
    short = np.flatnonzero(gaps < min_stride_s)
    short_count += len(short)
    suspect[short] = suspect[short + 1] = True
    for index in short:
      start = max(0, events[index] - round(0.1 * fps))
      stop = min(count, events[index + 1] + round(0.1 * fps) + 1)
      valid[start:stop, foot] = False
    long = np.flatnonzero(gaps > max_stride_s)
    long_count += len(long)
    for index in long:
      time_valid[events[index] : events[index + 1], foot] = False
      valid[events[index] : events[index + 1], foot] = False
    lookup = np.searchsorted(events, np.arange(count), side="right")
    next_frame[:, foot] = np.r_[events, -1][lookup]
    event_ok = ~suspect & contact_valid[events, foot]
    time_valid[:, foot] &= np.r_[event_ok, True][lookup]
  return (
    next_frame,
    time_valid,
    valid,
    {"short_intervals": short_count, "long_intervals": long_count},
  )


def prepare(
  dataset,
  output,
  *,
  limit=None,
  resume=False,
  min_stride_s=0.3,
  max_stride_s=3.0,
  with_phase=False,
):
  dataset, output = Path(dataset).resolve(), Path(output).resolve()
  manifest = json.loads((dataset / "manifest.json").read_text())
  extraction = json.loads((dataset / "config.json").read_text())
  if not manifest["last_run_complete"]:
    raise ValueError("Source export has not completed")
  names = sorted(manifest["clips"])
  if limit is not None:
    if limit < 6:
      raise ValueError("Use at least six clips for train/validation/test")
    chosen = {
      names[i]
      for i in np.linspace(0, len(names) - 1, min(limit, len(names)), dtype=int)
    }
    chosen.add("locomotion_vx_0_vy_0")
    chosen.add("locomotion_vx_-0.2_vy_-0.2")
    names = sorted(chosen & set(names))
  if not 0 < min_stride_s < max_stride_s:
    raise ValueError("Stride bounds must be positive and ordered")
  with np.load(
    dataset / manifest["clips"][names[0]]["file"], allow_pickle=False
  ) as first:
    joint_names = first["joint_names"].tolist()
    fps = float(first["fps"])
  clips, offset = [], 0
  for name in names:
    entry = manifest["clips"][name]
    path = dataset / entry["file"]
    stat = path.stat()
    if entry["fps"] != fps or entry["joints"] != len(joint_names):
      raise ValueError(f"Inconsistent joint count or fps: {name}")
    clips.append(
      {
        "name": name,
        "path": str(path),
        "offset": offset,
        "frames": entry["frames"],
        "command": entry["command"],
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
      }
    )
    offset += entry["frames"]
  specification = {
    "version": 2 if with_phase else CACHE_VERSION,
    "extraction_sha256": manifest["config_sha256"],
    "dataset": str(dataset),
    "joint_names": joint_names,
    "fps": fps,
    "features": "q,qd,heading_v,body_omega,body_gravity,height",
    "ground_z": extraction["ground_z"],
    "min_stride_s": min_stride_s,
    "max_stride_s": max_stride_s,
    "clips": clips,
  }
  if with_phase:
    specification["phase_schema"] = PHASE_SCHEMA
  fingerprint = hashlib.sha256(
    json.dumps(specification, sort_keys=True).encode()
  ).hexdigest()
  dtypes = {
    "features": np.float32,
    "contact": np.uint8,
    "contact_valid": bool,
    "next_frame": np.int32,
    "time_valid": bool,
    "standing": bool,
  }
  if with_phase:
    dtypes.update(gait_phase=np.float32, gait_phase_valid=bool)
  shapes = {key: (offset, 2) for key in dtypes}
  shapes["features"] = (offset, 2 * len(joint_names) + 10)
  shapes["standing"] = (offset,)
  if output.exists():
    if not resume:
      raise FileExistsError(f"Output exists: {output}; use --resume or a new directory")
    status = json.loads((output / "metadata.json").read_text())
    if status["fingerprint"] != fingerprint:
      raise ValueError("Cache source/configuration changed; use a new output")
    if status["complete"]:
      print(f"Cache already complete: {output}")
      return output
    mode = "r+"
  else:
    output.mkdir(parents=True)
    status = {
      "specification": specification,
      "fingerprint": fingerprint,
      "complete": False,
      "completed_clips": [],
      "quality": {},
    }
    mode = "w+"
    write_json(output / "metadata.json", status)
  # An incomplete initialization can be safely resumed: missing arrays are new.
  arrays = {}
  for key, dtype in dtypes.items():
    path = output / f"{key}.npy"
    if not path.exists() and status["completed_clips"]:
      raise ValueError(f"Committed cache array missing: {key}; use a new output")
    array_mode = mode if path.exists() else "w+"
    arrays[key] = np.lib.format.open_memmap(
      path, mode=array_mode, dtype=dtype, shape=shapes[key]
    )
    if arrays[key].shape != shapes[key] or arrays[key].dtype != np.dtype(dtype):
      raise ValueError(f"Invalid cached array: {key}")
  write_json(output / "metadata.json", status)
  completed = set(status["completed_clips"])
  for index, clip in enumerate(
    tqdm(clips, desc="Prepare motion prior", mininterval=2), 1
  ):
    if clip["name"] in completed:
      continue
    path = Path(clip["path"])
    with np.load(path, allow_pickle=False) as source:
      if float(source["fps"]) != fps:
        raise ValueError(f"Source/manifest fps mismatch: {path}")
      if source["joint_names"].tolist() != joint_names:
        raise ValueError(f"Joint order mismatch: {path}")
      feature = state_features(
        source["joint_pos"],
        source["joint_vel"],
        source["root_pose"],
        source["root_velocity"],
        extraction["ground_z"],
      )
      if (
        feature.shape != (clip["frames"], shapes["features"][1])
        or not np.isfinite(feature).all()
      ):
        raise ValueError(f"Invalid state features: {path}")
      contact = source["contact"]
      mask = ~(source["contact_ambiguous"] | source["penetration"])
      if contact.shape != (clip["frames"], 2) or mask.shape != contact.shape:
        raise ValueError(f"Invalid contact arrays: {path}")
      actual_frames, actual_feet = np.nonzero(np.diff(contact.astype(np.int8), axis=0))
      actual_frames += 1
      if not (
        np.array_equal(source["event_frame"], actual_frames)
        and np.array_equal(source["event_foot"], actual_feet)
        and np.array_equal(
          source["event_kind"], np.where(contact[actual_frames, actual_feet], 1, -1)
        )
      ):
        raise ValueError(f"Contact/event alignment mismatch: {path}")
      frames, time_mask, mask, quality = event_targets(
        contact,
        source["event_frame"],
        source["event_foot"],
        source["event_kind"],
        fps,
        mask,
        min_stride_s,
        max_stride_s,
      )
      # Command zero alone does not imply that a moving robot is already standing.
      j = len(joint_names)
      standing = (
        (np.linalg.norm(clip["command"]) < 1e-6)
        & (np.linalg.norm(feature[:, 2 * j : 2 * j + 3], axis=-1) < 0.05)
        & (np.linalg.norm(feature[:, 2 * j + 3 : 2 * j + 6], axis=-1) < 0.1)
        & contact.all(axis=-1)
        & (mask.all(axis=-1) if with_phase else True)
      )
      section = slice(clip["offset"], clip["offset"] + clip["frames"])
      arrays["features"][section] = feature
      arrays["contact"][section] = contact
      arrays["contact_valid"][section] = mask
      arrays["next_frame"][section] = np.where(frames >= 0, frames + clip["offset"], -1)
      arrays["time_valid"][section] = time_mask
      arrays["standing"][section] = standing
      if with_phase:
        phase, phase_valid, phase_report = phase_targets(
          contact,
          source["event_frame"],
          source["event_foot"],
          source["event_kind"],
          fps,
          mask,
          standing,
          min_stride_s,
          max_stride_s,
        )
        arrays["gait_phase"][section] = phase
        arrays["gait_phase_valid"][section] = phase_valid
        quality["phase"] = phase_report
    if (
      path.stat().st_size != clip["source_size"]
      or path.stat().st_mtime_ns != clip["source_mtime_ns"]
    ):
      raise ValueError(f"Source changed during preparation: {path}")
    completed.add(clip["name"])
    status["completed_clips"] = sorted(completed)
    status["quality"][clip["name"]] = quality
    if index % 25 == 0 or index == len(clips):
      # Flush arrays before committing completion markers for this group.
      for array in arrays.values():
        array.flush()
      write_json(output / "metadata.json", status)
  for array in arrays.values():
    array.flush()
  status["complete"] = True
  write_json(output / "metadata.json", status)
  if with_phase:
    from .phase import cache_report

    cache_report(output)
  print(f"Prepared {len(clips)} clips / {offset} frames: {output}")
  return output


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--dataset", type=Path, default=ROOT / "outputs/motionbrick_joint_states_combined"
  )
  parser.add_argument("--output", type=Path)
  parser.add_argument(
    "--phase",
    action="store_true",
    help="Build td_linear_v1 phase labels in a separate cache",
  )
  parser.add_argument("--limit", type=int)
  parser.add_argument("--resume", action="store_true")
  parser.add_argument("--min-stride-s", type=float, default=0.3)
  parser.add_argument("--max-stride-s", type=float, default=3.0)
  args = parser.parse_args()
  prepare(
    args.dataset,
    args.output
    or ROOT
    / (
      "outputs/motion_prior/cache_phase" if args.phase else "outputs/motion_prior/cache"
    ),
    limit=args.limit,
    resume=args.resume,
    min_stride_s=args.min_stride_s,
    max_stride_s=args.max_stride_s,
    with_phase=args.phase,
  )


if __name__ == "__main__":
  main()
