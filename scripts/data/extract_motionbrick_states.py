"""Export full-body joint states and geometric foot-contact events from MotionBrick.

No simulation, GPU or policy checkpoint is required. See
doc/motionbrick_joint_states_zh.md for the schema and contact-label limitations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
NUMBER = r"(-?\d+(?:\.\d+)?)"
COMMAND_PATTERN = re.compile(
  rf"^locomotion_vx_{NUMBER}_vy_{NUMBER}(?:_yaw_rate_{NUMBER})?$"
)
SCHEMA_VERSION = 2


def parse_command(name):
  match = COMMAND_PATTERN.fullmatch(name)
  if match is None:
    raise ValueError(f"Not a constant locomotion command: {name}")
  vx, vy, wz = match.groups()
  return np.array([float(vx), float(vy), float(wz or 0)], dtype=np.float32)


def foot_geometry(model_xml):
  """Read direct sphere geoms on the ankle links; reject unsupported geometry."""
  tree = ET.parse(model_xml)
  points, radii = [], []
  for side in ("left", "right"):
    body = tree.find(f".//body[@name='{side}_ankle_roll_link']")
    if body is None:
      raise ValueError(f"Missing {side} ankle body in {model_xml}")
    centers, sizes = [], []
    for geom in body.findall("geom"):
      if int(geom.get("contype", "1")) == 0 and int(geom.get("conaffinity", "1")) == 0:
        continue
      if geom.get("type", "sphere") != "sphere":
        raise ValueError("Extractor currently supports sphere foot collisions only")
      center = np.fromstring(geom.get("pos", "0 0 0"), sep=" ")
      size = np.fromstring(geom.get("size", ""), sep=" ")
      if center.shape != (3,) or size.shape != (1,) or size[0] <= 0:
        raise ValueError("Invalid foot sphere")
      centers.append(center.tolist())
      sizes.append(float(size[0]))
    if len(centers) != 4:
      raise ValueError(f"Expected four {side} foot spheres, found {len(centers)}")
    points.append(centers)
    radii.append(sizes)
  joints = [
    j.attrib["name"]
    for j in tree.findall(".//joint")
    if "name" in j.attrib and j.get("type") != "free"
  ]
  return points, radii, joints


def rotate(quat, vector):
  axis = quat[..., 1:]
  cross = 2 * np.cross(axis, vector)
  return vector + quat[..., :1] * cross + np.cross(axis, cross)


def contact_sequence(height, enter, leave, min_frames):
  """Hysteresis with confirmed transitions backdated to the candidate first frame.

  Initial contact is inferred, not counted as a touchdown. The last unconfirmed
  candidate keeps the previous label. Positive height is above the ground.
  """
  contact = np.zeros(height.shape, dtype=bool)
  for foot in range(2):
    active = bool(height[0, foot] <= enter)
    pending = 0
    for frame, h in enumerate(height[:, foot]):
      candidate = bool(h <= enter) if not active else bool(h < leave)
      if candidate == active:
        pending = 0
      else:
        pending += 1
        if pending >= min_frames:
          active = candidate
          contact[frame - pending + 1 : frame + 1, foot] = active
          pending = 0
      contact[frame, foot] = active
  return contact


def smooth_signal(value, frames):
  """Centered box filter with replicated endpoints, for offline labels only."""
  padding = frames // 2
  padded = np.pad(value, ((padding, padding), (0, 0)), mode="edge")
  return np.stack(
    [
      np.convolve(padded[:, foot], np.ones(frames) / frames, mode="valid")
      for foot in range(2)
    ],
    axis=-1,
  ).astype(np.float32)


def combined_contact(height, speed, fps, cfg):
  """Offline flat-ground phase inference using speed, height and height slope.

  Relative heights use each foot's low clip-wide quantile. Clear horizontal
  motion preserves swing through its apex; a zero height derivative alone
  cannot create a touchdown. Ambiguous frames hold the previous state.
  """
  filtered_height = smooth_signal(height, cfg["smooth_frames"])
  filtered_speed = smooth_signal(speed, cfg["smooth_frames"])
  derivative = np.gradient(filtered_height, 1 / fps, axis=0).astype(np.float32)
  baseline = np.quantile(filtered_height, cfg["baseline_quantile"], axis=0).astype(
    np.float32
  )
  relative = filtered_height - baseline
  amplitude = np.maximum(np.quantile(filtered_height, 0.95, axis=0) - baseline, 0)
  enter_height = np.maximum(
    cfg["relative_enter_height"], cfg["relative_enter_fraction"] * amplitude
  ).astype(np.float32)
  leave_height = np.maximum(
    cfg["relative_leave_height"], cfg["relative_leave_fraction"] * amplitude
  ).astype(np.float32)
  # Retargeted fast motions have a nonzero stance-speed/vertical-noise floor.
  # Scale thresholds from the low-speed mode; never lower the configured floors.
  speed_floor = np.quantile(filtered_speed, cfg["speed_floor_quantile"], axis=0)
  speed_upper = np.quantile(filtered_speed, 0.9, axis=0)
  speed_enter = np.maximum(
    cfg["speed_enter"],
    np.minimum(cfg["speed_enter_multiplier"] * speed_floor, 0.25 * speed_upper),
  ).astype(np.float32)
  speed_leave = np.maximum(
    cfg["speed_leave"],
    np.minimum(cfg["speed_leave_multiplier"] * speed_floor, 0.5 * speed_upper),
  ).astype(np.float32)
  settle_speed = np.full(2, cfg["settle_vertical_speed"], dtype=np.float32)
  for foot in range(2):
    low = (filtered_speed[:, foot] <= speed_enter[foot]) & (
      relative[:, foot] <= enter_height[foot]
    )
    if low.any():
      settle_speed[foot] = max(
        settle_speed[foot],
        float(np.quantile(np.abs(derivative[low, foot]), cfg["settle_quantile"])),
      )
  support = (
    (filtered_speed <= speed_enter)
    & (relative <= enter_height)
    & (np.abs(derivative) <= settle_speed)
    & (filtered_height <= cfg["absolute_height_limit"])
  )
  swing = (
    (filtered_speed >= speed_leave)
    | (relative >= leave_height)
    | (filtered_height > cfg["absolute_height_limit"])
    | (
      (derivative >= cfg["rise_vertical_speed"])
      & (filtered_speed > speed_enter)
      & (relative > cfg["rise_height"])
    )
  )
  contact = np.zeros(height.shape, dtype=bool)
  for foot in range(2):
    active = bool(support[0, foot])
    pending = 0
    for frame in range(len(height)):
      opposite = swing[frame, foot] if active else support[frame, foot]
      if opposite:
        pending += 1
        if pending >= cfg["min_frames"]:
          active = not active
          contact[frame - pending + 1 : frame + 1, foot] = active
          pending = 0
      else:
        pending = 0
      contact[frame, foot] = active
  ambiguous = np.where(contact, ~support, ~swing)
  return contact, {
    "contact_ambiguous": ambiguous,
    "contact_support_evidence": support,
    "contact_swing_evidence": swing,
    "foot_height_smoothed": filtered_height,
    "foot_height_velocity": derivative,
    "foot_relative_height": relative,
    "foot_height_baseline": baseline,
    "foot_relative_enter_height": enter_height,
    "foot_relative_leave_height": leave_height,
    "foot_speed_smoothed": filtered_speed,
    "foot_speed_enter": speed_enter,
    "foot_speed_leave": speed_leave,
    "foot_settle_vertical_speed": settle_speed,
  }


def event_arrays(contact, window_frames):
  frames, feet = np.nonzero(np.diff(contact.astype(np.int8), axis=0))
  frames = frames.astype(np.int32) + 1
  kind = np.where(contact[frames, feet], 1, -1).astype(np.int8)
  windows = frames[:, None] + np.arange(-window_frames, window_frames + 1)
  valid = (windows >= 0) & (windows < len(contact))
  windows = np.where(valid, windows, -1).astype(np.int32)
  intervals, bounded = [], []
  for foot in range(2):
    edges = np.diff(np.r_[False, contact[:, foot], False].astype(np.int8))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    for start, stop in zip(starts, stops):
      intervals.append((foot, start, stop))
      bounded.append((start > 0, stop < len(contact)))
  return {
    "event_frame": frames,
    "event_foot": feet.astype(np.int8),
    "event_kind": kind,
    "event_window_frame": windows,
    "event_window_valid": valid,
    "contact_intervals": np.asarray(intervals, dtype=np.int32).reshape(-1, 3),
    "contact_interval_bounded": np.asarray(bounded, dtype=bool).reshape(-1, 2),
  }


def atomic_json(path, value):
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
    temporary = Path(f.name)
    try:
      json.dump(value, f, indent=2, allow_nan=False)
      f.write("\n")
      f.flush()
      os.fsync(f.fileno())
    except BaseException:
      temporary.unlink(missing_ok=True)
      raise
  os.replace(temporary, path)


def atomic_npz(path, arrays):
  temporary = None
  try:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
      temporary = Path(f.name)
      np.savez_compressed(f, **arrays)
      f.flush()
      os.fsync(f.fileno())
    os.replace(temporary, path)
  finally:
    if temporary is not None:
      temporary.unlink(missing_ok=True)


def signature(path):
  stat = path.stat()
  return {
    "path": str(path.resolve()),
    "size": stat.st_size,
    "mtime_ns": stat.st_mtime_ns,
  }


def validate_kinematics(paths, model_xml):
  """Check sampled root/joint poses against recorded foot transforms on CPU.

  Converter model_sha256 hashes a compiled MJB, not the XML text. Keep those
  provenance hashes separate and verify the transforms used by this exporter.
  """
  import mujoco

  model = mujoco.MjModel.from_xml_path(str(model_xml))
  data = mujoco.MjData(model)
  maximum_position = maximum_quaternion = 0.0
  checked = []
  for path in dict.fromkeys((paths[0], paths[len(paths) // 2], paths[-1])):
    with np.load(path, allow_pickle=False) as source:
      joints, bodies = source["joint_names"].tolist(), source["body_names"].tolist()
      addresses = [model.jnt_qposadr[model.joint(n).id] for n in joints]
      selected = [
        bodies.index(n)
        for n in ("pelvis", "left_ankle_roll_link", "right_ankle_roll_link")
      ]
      ids = [model.body(bodies[i]).id for i in selected]
      q, pos, quat = source["joint_pos"], source["body_pos_w"], source["body_quat_w"]
      for frame in dict.fromkeys((0, len(q) // 2, len(q) - 1)):
        data.qpos[:3] = pos[frame, selected[0]]
        data.qpos[3:7] = quat[frame, selected[0]]
        data.qpos[addresses] = q[frame]
        mujoco.mj_kinematics(model, data)
        maximum_position = max(
          maximum_position, float(np.abs(data.xpos[ids] - pos[frame, selected]).max())
        )
        actual, expected = data.xquat[ids], quat[frame, selected]
        distance = np.minimum(
          np.linalg.norm(actual - expected, axis=-1),
          np.linalg.norm(actual + expected, axis=-1),
        )
        maximum_quaternion = max(maximum_quaternion, float(distance.max()))
    checked.append(path.stem)
  if maximum_position > 1e-4 or maximum_quaternion > 1e-4:
    raise ValueError(
      f"Source/model foot transforms disagree: position={maximum_position:g} m, quaternion={maximum_quaternion:g}"
    )
  return {
    "clips": checked,
    "max_position_error_m": maximum_position,
    "max_quaternion_error": maximum_quaternion,
    "mujoco_version": mujoco.__version__,
  }


def extract_clip(job):
  path, destination, command, config, config_hash, resume = job
  path, destination = Path(path), Path(destination)
  source_signature = signature(path)
  if destination.exists():
    if not resume:
      raise FileExistsError(destination)
    with np.load(destination, allow_pickle=False) as previous:
      metadata = json.loads(previous["metadata_json"].item())
    if (
      metadata["config_sha256"] != config_hash or metadata["source"] != source_signature
    ):
      raise ValueError(f"Resume source/config mismatch: {path.name}; use a new output")
    return metadata["summary"], True

  with np.load(path, allow_pickle=False) as source:
    fps = float(source["fps"].item())
    if not math.isfinite(fps) or fps <= 0:
      raise ValueError(f"Invalid fps: {path}")
    if source["quaternion_order"].item() != "wxyz":
      raise ValueError(f"Expected wxyz quaternion order: {path}")
    if str(source["model_sha256"].item()) != config["source_model_sha256"]:
      raise ValueError(f"Source/manifest model mismatch: {path}")
    joints, bodies = source["joint_names"].tolist(), source["body_names"].tolist()
    if len(set(joints)) != len(joints) or set(joints) != set(
      config["model_joint_names"]
    ):
      raise ValueError(f"Joint names do not match extraction model: {path}")
    if len(set(bodies)) != len(bodies):
      raise ValueError(f"Duplicate body names: {path}")
    # Preserve every joint in source order, including waist, arms and wrists.
    arrays = {key: source[key].astype(np.float32) for key in ("joint_pos", "joint_vel")}
    count = len(arrays["joint_pos"])
    if count < 2:
      raise ValueError(f"Clip needs at least two frames: {path}")
    for key, value in arrays.items():
      if value.shape != (count, len(joints)) or not np.isfinite(value).all():
        raise ValueError(f"Invalid {key}: {path}")
    selected = [
      bodies.index(name)
      for name in ("pelvis", "left_ankle_roll_link", "right_ankle_roll_link")
    ]
    fields = {}
    for key in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
      value = source[key]
      expected = (count, len(bodies), 4 if key == "body_quat_w" else 3)
      if value.shape != expected:
        raise ValueError(f"Invalid shape for {key}: {path}")
      fields[key] = value[:, selected].astype(np.float32)
      if not np.isfinite(fields[key]).all():
        raise ValueError(f"Non-finite {key}: {path}")
    provenance = {
      key: str(source[key].item())
      for key in ("source_file", "source_sha256")
      if key in source
    }
  quat = fields["body_quat_w"]
  norm = np.linalg.norm(quat, axis=-1, keepdims=True)
  if np.max(np.abs(norm - 1)) > 0.01:
    raise ValueError(f"Invalid quaternion norm: {path}")
  quat = quat / norm
  offsets = rotate(
    quat[:, 1:, None, :], np.asarray(config["foot_points"], dtype=np.float32)
  )
  point_pos = fields["body_pos_w"][:, 1:, None, :] + offsets
  point_velocity = fields["body_lin_vel_w"][:, 1:, None, :] + np.cross(
    fields["body_ang_vel_w"][:, 1:, None, :], offsets
  )
  point_height = (
    point_pos[..., 2]
    - np.asarray(config["foot_radii"], dtype=np.float32)
    - config["ground_z"]
  )
  height = point_height.min(axis=-1)
  # Only inspect low points for slip, so a rotating raised toe is not a slip.
  low_points = point_height <= height[..., None] + config["enter_height"]
  speed_xy = np.linalg.norm(point_velocity[..., :2], axis=-1)
  slip_speed = np.where(low_points, speed_xy, np.inf).min(axis=-1)
  diagnostics = {}
  if config.get("contact_method", "height") == "combined":
    contact, diagnostics = combined_contact(height, slip_speed, fps, config)
    ambiguous = diagnostics["contact_ambiguous"]
  else:
    contact = contact_sequence(
      height, config["enter_height"], config["leave_height"], config["min_frames"]
    )
    ambiguous = np.where(
      contact, height > config["enter_height"], height < config["leave_height"]
    )
  penetration = height < -config["penetration_depth"]
  slip = contact & (slip_speed > config["slip_speed"])
  events = event_arrays(contact, round(config["window_s"] * fps))
  event_frames = events["event_frame"]
  root_pose = np.concatenate((fields["body_pos_w"][:, 0], quat[:, 0]), axis=-1)
  root_velocity = np.concatenate(
    (fields["body_lin_vel_w"][:, 0], fields["body_ang_vel_w"][:, 0]), axis=-1
  )
  # Match the repository's heading-frame planar velocity and world omega_z.
  w, x, y, z = quat[:, 0].T
  yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
  c, s = np.cos(yaw), np.sin(yaw)
  vx, vy = root_velocity[:, :2].T
  measured = np.stack((c * vx + s * vy, -s * vx + c * vy, root_velocity[:, 5]), axis=-1)
  arrays.update(
    fps=np.asarray(fps, dtype=np.float32),
    joint_names=np.asarray(joints),
    quaternion_order=np.asarray("wxyz"),
    frame_id=np.arange(count, dtype=np.int32),
    time_s=np.arange(count, dtype=np.float64) / fps,
    command=np.broadcast_to(np.asarray(command, dtype=np.float32), (count, 3)),
    root_pose=root_pose,
    root_velocity=root_velocity,
    measured_velocity=measured,
    foot_point_height=point_height,
    foot_point_velocity=point_velocity,
    foot_height=height,
    contact=contact,
    contact_ambiguous=ambiguous,
    penetration=penetration,
    slip=slip,
    foot_slip_speed=slip_speed,
    event_joint_pos=arrays["joint_pos"][event_frames],
    event_joint_vel=arrays["joint_vel"][event_frames],
    event_root_pose=root_pose[event_frames],
    event_root_velocity=root_velocity[event_frames],
    **events,
    **{key: value for key, value in diagnostics.items() if key != "contact_ambiguous"},
  )
  summary = {
    "name": path.stem,
    "file": f"clips/{destination.name}",
    "frames": count,
    "fps": fps,
    "joints": len(joints),
    "command": list(command),
    "touchdowns": int((events["event_kind"] == 1).sum()),
    "liftoffs": int((events["event_kind"] == -1).sum()),
    "contact_fraction": contact.mean(axis=0).tolist(),
    "ambiguous_fraction": ambiguous.mean(axis=0).tolist(),
    "penetration_fraction": penetration.mean(axis=0).tolist(),
    "slip_fraction": slip.mean(axis=0).tolist(),
    "foot_height_quantiles_m": np.quantile(
      height, [0, 0.05, 0.5, 0.95, 1], axis=0
    ).tolist(),
    "mean_measured_velocity": measured.mean(axis=0).tolist(),
    "always_both_contact": bool(contact.all()),
    "no_transitions_with_nonzero_command": bool(
      not len(event_frames) and np.linalg.norm(command) > 1e-6
    ),
    "contact_method": config.get("contact_method", "height"),
    "both_air_fraction": float((~contact).all(axis=1).mean()),
  }
  if diagnostics:
    summary["relative_height_baseline_m"] = diagnostics["foot_height_baseline"].tolist()
    summary["relative_enter_height_m"] = diagnostics[
      "foot_relative_enter_height"
    ].tolist()
    summary["relative_leave_height_m"] = diagnostics[
      "foot_relative_leave_height"
    ].tolist()
    summary["speed_enter_mps"] = diagnostics["foot_speed_enter"].tolist()
    summary["speed_leave_mps"] = diagnostics["foot_speed_leave"].tolist()
    summary["settle_vertical_speed_mps"] = diagnostics[
      "foot_settle_vertical_speed"
    ].tolist()
  metadata = {
    "config_sha256": config_hash,
    "source": source_signature,
    "provenance": provenance,
    "summary": summary,
  }
  arrays["metadata_json"] = np.asarray(json.dumps(metadata, allow_nan=False))
  if signature(path) != source_signature:
    raise RuntimeError(f"Source changed during extraction: {path}")
  atomic_npz(destination, arrays)
  return summary, False


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--input-dir",
    type=Path,
    default=ROOT / "src/assets/motions/g1/MotionBrick_180/npz",
  )
  parser.add_argument("--commands-json", type=Path)
  parser.add_argument(
    "--model-xml",
    type=Path,
    default=ROOT / "src/assets/robots/g1/g1_29dof_rev_1_0.xml",
  )
  parser.add_argument("--output", type=Path)
  parser.add_argument(
    "--contact-method", choices=("height", "combined"), default="combined"
  )
  parser.add_argument(
    "--clips",
    nargs="+",
    help="Exact clip stems (otherwise all constant locomotion clips)",
  )
  parser.add_argument("--limit", type=int)
  parser.add_argument("--workers", type=int, default=4)
  parser.add_argument("--resume", action="store_true")
  parser.add_argument("--ground-z", type=float, default=0.0)
  parser.add_argument("--enter-height", type=float, default=0.008)
  parser.add_argument("--leave-height", type=float, default=0.018)
  parser.add_argument("--min-frames", type=int, default=3)
  parser.add_argument("--window-s", type=float, default=0.2)
  parser.add_argument("--penetration-depth", type=float, default=0.03)
  parser.add_argument("--slip-speed", type=float, default=0.3)
  parser.add_argument("--smooth-frames", type=int, default=5)
  parser.add_argument("--baseline-quantile", type=float, default=0.1)
  parser.add_argument("--speed-enter", type=float, default=0.12)
  parser.add_argument("--speed-leave", type=float, default=0.25)
  parser.add_argument("--relative-enter-height", type=float, default=0.008)
  parser.add_argument("--relative-leave-height", type=float, default=0.012)
  parser.add_argument("--relative-enter-fraction", type=float, default=0.35)
  parser.add_argument("--relative-leave-fraction", type=float, default=0.65)
  parser.add_argument("--rise-vertical-speed", type=float, default=0.02)
  parser.add_argument("--settle-vertical-speed", type=float, default=0.04)
  parser.add_argument("--rise-height", type=float, default=0.002)
  parser.add_argument("--absolute-height-limit", type=float, default=0.08)
  parser.add_argument("--speed-floor-quantile", type=float, default=0.2)
  parser.add_argument("--speed-enter-multiplier", type=float, default=3.0)
  parser.add_argument("--speed-leave-multiplier", type=float, default=6.0)
  parser.add_argument("--settle-quantile", type=float, default=0.9)
  args = parser.parse_args()
  if args.output is None:
    suffix = "combined" if args.contact_method == "combined" else "height_v2"
    args.output = ROOT / "outputs" / f"motionbrick_joint_states_{suffix}"
  combined_keys = (
    "smooth_frames",
    "baseline_quantile",
    "speed_enter",
    "speed_leave",
    "relative_enter_height",
    "relative_leave_height",
    "relative_enter_fraction",
    "relative_leave_fraction",
    "rise_vertical_speed",
    "settle_vertical_speed",
    "rise_height",
    "absolute_height_limit",
    "speed_floor_quantile",
    "speed_enter_multiplier",
    "speed_leave_multiplier",
    "settle_quantile",
  )
  values = [
    args.ground_z,
    args.enter_height,
    args.leave_height,
    args.window_s,
    args.penetration_depth,
    args.slip_speed,
    *(getattr(args, key) for key in combined_keys),
  ]
  if (
    not all(map(math.isfinite, values))
    or not 0 < args.enter_height < args.leave_height
    or min(args.min_frames, args.workers) < 1
    or min(args.window_s, args.penetration_depth, args.slip_speed) < 0
    or (args.limit is not None and args.limit < 1)
    or args.smooth_frames < 1
    or args.smooth_frames % 2 != 1
    or not 0 <= args.baseline_quantile < 0.5
    or not 0 < args.speed_floor_quantile < 0.5
    or not 0 < args.speed_enter_multiplier < args.speed_leave_multiplier
    or not 0 < args.settle_quantile < 1
    or not 0 < args.speed_enter < args.speed_leave
    or not 0 < args.relative_enter_height < args.relative_leave_height
    or not 0 < args.relative_enter_fraction < args.relative_leave_fraction < 1
    or min(
      args.rise_vertical_speed,
      args.settle_vertical_speed,
      args.rise_height,
      args.absolute_height_limit,
    )
    <= 0
  ):
    parser.error("Invalid thresholds, window, worker count or limit")
  args.input_dir = args.input_dir.resolve()
  commands_path = (
    args.commands_json or args.input_dir.parent / "commands.json"
  ).resolve()
  commands = json.loads(commands_path.read_text())["clips"]
  files = sorted(args.input_dir.glob("*.npz"))
  if not files:
    parser.error(f"No NPZ files in {args.input_dir}")
  skipped = [p.stem for p in files if not COMMAND_PATTERN.fullmatch(p.stem)]
  selected = [p for p in files if COMMAND_PATTERN.fullmatch(p.stem)]
  if args.clips:
    requested = set(args.clips)
    missing = requested - {p.stem for p in selected}
    if missing:
      parser.error(f"Unknown/non-constant command clips: {sorted(missing)}")
    selected = [p for p in selected if p.stem in requested]
  if args.limit:
    selected = selected[: args.limit]
  if not selected:
    parser.error("No constant-command locomotion files selected")
  points, radii, joints = foot_geometry(args.model_xml)
  source_manifest = json.loads((args.input_dir / "manifest.json").read_text())
  config = {
    "schema_version": SCHEMA_VERSION,
    "input_dir": str(args.input_dir),
    "commands_json": str(commands_path),
    "commands_sha256": hashlib.sha256(commands_path.read_bytes()).hexdigest(),
    "model_xml": str(args.model_xml.resolve()),
    "model_sha256": hashlib.sha256(args.model_xml.read_bytes()).hexdigest(),
    "source_model_sha256": source_manifest["model_sha256"],
    "model_joint_names": joints,
    "foot_points": points,
    "foot_radii": radii,
    "contact_method": args.contact_method,
    **{key: getattr(args, key) for key in combined_keys},
    **{
      key: getattr(args, key)
      for key in (
        "ground_z",
        "enter_height",
        "leave_height",
        "min_frames",
        "window_s",
        "penetration_depth",
        "slip_speed",
      )
    },
  }
  config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
  jobs = []
  for path in selected:
    command = parse_command(path.stem)
    segments = commands.get(path.stem, [])
    if len(segments) != 1:
      parser.error(f"Expected one command segment: {path.stem}")
    segment = segments[0]
    expected = [
      float(segment["vx"]),
      float(segment["vy"]),
      float(segment.get("yaw_rate", 0)),
    ]
    if (
      not np.allclose(command, expected, rtol=0, atol=1e-6)
      or segment.get("heading_change_deg", 0) != 0
    ):
      parser.error(f"Filename/command metadata mismatch: {path.stem}")
    jobs.append(
      (
        str(path),
        str(args.output / "clips" / path.name),
        command.tolist(),
        config,
        config_hash,
        args.resume,
      )
    )
  manifest_path = args.output / "manifest.json"
  if args.output.exists():
    if not args.resume:
      parser.error(f"Output exists: {args.output}; use --resume or a new directory")
    previous = json.loads((args.output / "config.json").read_text())
    if previous != config:
      parser.error("Resume configuration changed; use a new output directory")
  else:
    (args.output / "clips").mkdir(parents=True)
    atomic_json(args.output / "config.json", config)
  atomic_json(
    args.output / "kinematics_validation.json",
    validate_kinematics(selected, args.model_xml),
  )
  manifest = (
    json.loads(manifest_path.read_text())
    if manifest_path.exists()
    else {
      "schema_version": SCHEMA_VERSION,
      "config_sha256": config_hash,
      "contact_semantics": "kinematic phase inference; not force or load bearing ground truth",
      "contact_method": args.contact_method,
      "foot_order": ["left", "right"],
      "clips": {},
    }
  )
  manifest.update(
    skipped_nonconstant_clips=skipped,
    last_requested_clips=[p.stem for p in selected],
    last_run_complete=False,
  )
  atomic_json(manifest_path, manifest)
  pool = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
  resumed = 0
  try:
    results = (
      pool.map(extract_clip, jobs, chunksize=1) if pool else map(extract_clip, jobs)
    )
    for index, (summary, reused) in enumerate(
      tqdm(results, total=len(jobs), desc="Extract joint states", mininterval=2), 1
    ):
      manifest["clips"][summary["name"]] = summary
      resumed += reused
      if index % 25 == 0:
        atomic_json(manifest_path, manifest)
    manifest["last_run_complete"] = True
  finally:
    if pool:
      pool.shutdown(wait=True, cancel_futures=True)
    atomic_json(manifest_path, manifest)
  clips = list(manifest["clips"].values())
  summary = {
    "clips": len(clips),
    "frames": sum(c["frames"] for c in clips),
    "touchdowns": sum(c["touchdowns"] for c in clips),
    "liftoffs": sum(c["liftoffs"] for c in clips),
    "last_run_resumed_clips": resumed,
    "always_both_contact_clips": sum(
      c.get("always_both_contact", False) for c in clips
    ),
    "nonzero_command_without_transitions_clips": [
      c["name"] for c in clips if c.get("no_transitions_with_nonzero_command", False)
    ],
    "skipped_nonconstant_clips": skipped,
  }
  atomic_json(args.output / "summary.json", summary)
  display = dict(summary)
  display["nonzero_command_without_transitions_clips"] = len(
    summary["nonzero_command_without_transitions_clips"]
  )
  print(json.dumps(display, indent=2))


if __name__ == "__main__":
  main()
