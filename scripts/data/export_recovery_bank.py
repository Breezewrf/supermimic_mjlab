"""Extract standalone prone get-up and roll-over segments into a compact NPZ."""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.tasks.supermimic.config.morphology import robot_layout
from src.tasks.supermimic.config.robot_cfg import get_supermimic_spec
from src.tasks.supermimic.config.task_cfg import TRACKED_BODIES
from src.tasks.supermimic.data.motion_library import MotionLibrary
from src.tasks.supermimic.mdp.state import quat_apply
from src.tasks.supermimic.models.kinematics import G1Kinematics, robot_metadata
from src.tasks.supermimic.rl.recovery import (
  CLIPS,
  DEFAULT_RECOVERY_BANK,
  HOLD,
  LEAD,
  MAX_RISE_SPEED,
  finish,
  poses,
  rises,
  rollovers,
  smooth,
)


def _foot_soles(robot_name: str, body_names: tuple[str, ...]):
  model = get_supermimic_spec(robot_name).compile()
  soles = []
  for side in ("left", "right"):
    ankle = body_names.index(side + "_ankle_roll_link")
    ids = [
      i
      for i in range(model.ngeom)
      if model.geom(i).name.split("/")[-1]
      in {f"{side}_foot{k}_collision" for k in range(1, 5)}
    ]
    if len(ids) != 4:
      raise ValueError(f"Expected four foot spheres on the {side} G1 ankle")
    soles.append((ankle, model.geom_pos[ids], model.geom_size[ids, 0]))
  return soles


def _ground(fk: G1Kinematics, soles, segments: np.ndarray, weight: np.ndarray):
  flat = segments.reshape(-1, segments.shape[-1])
  q = torch.as_tensor(flat, dtype=torch.float32, device=fk.default_q.device)
  bodies = fk(torch.cat((q, torch.zeros_like(q[:, 1:])), dim=-1))
  gaps = []
  for ankle, points, radii in soles:
    rot = bodies["body_quat_w"][:, ankle, None]
    feet = quat_apply(rot, q.new_tensor(points))
    height = (
      bodies["body_pos_w"][:, ankle, 2, None] + feet[..., 2] - q.new_tensor(radii)
    )
    gaps.append(height.amin(-1))
  gap = torch.minimum(*gaps).cpu().numpy().reshape(segments.shape[:2])
  segments[..., 2] -= weight * gaussian_filter1d(gap, 1, axis=1, mode="nearest")


def export_recovery_bank(motion_dir: Path, output: Path, robot: str = "g1_29dof"):
  layout = robot_layout(robot)
  fk = G1Kinematics(robot_metadata(layout.robot), TRACKED_BODIES)
  default_q = fk.default_q.cpu().numpy()
  soles = _foot_soles(layout.robot, TRACKED_BODIES)
  lib = MotionLibrary(
    None,
    fk.joint_names,
    TRACKED_BODIES,
    device="cpu",
    motion_dir=motion_dir,
    clips=CLIPS,
  )
  q_all = poses(lib.data).numpy()
  clip_names = list(lib.names)
  segments = []
  seg_offsets = []
  seg_lengths = []
  rise_candidates = []
  roll_candidates = []
  cursor = 0

  for clip_idx, (offset, length) in enumerate(
    zip(lib.offsets.tolist(), lib.lengths.tolist(), strict=True)
  ):
    clip = q_all[offset : offset + length].copy()
    velocity = lib.data["body_lin_vel_w"][offset : offset + length, 0].numpy()

    # Extract roll-over segments from unmodified poses.
    for frames, a, end in list(rollovers(clip, velocity)):
      start = int(frames[0])
      seg = clip[start : end + 1].copy()
      seg_offsets.append(cursor)
      seg_lengths.append(len(seg))
      segments.append(seg)
      for i in frames:
        roll_candidates.append(
          (cursor + int(i) - start, cursor + int(a) - start, cursor + int(end) - start, clip_idx, int(i))
        )
      cursor += len(seg)

    # Extract rise segments, apply braking + foot-sphere grounding.
    for frames, a in list(rises(clip, velocity)):
      finish(clip, a, default_q)
      ground_offsets = np.arange(-LEAD, HOLD + 1)
      rows = int(a) + ground_offsets
      tail = clip[rows][None]
      _ground(fk, soles, tail, smooth((ground_offsets + LEAD) / (LEAD - 1)))
      tail[:, LEAD - 1 :] = tail[:, -1:]
      clip[rows] = tail[0]
      start = int(frames[0])
      seg = clip[start : int(a) + HOLD + 1].copy()
      seg_offsets.append(cursor)
      seg_lengths.append(len(seg))
      segments.append(seg)
      for i in frames:
        rise_candidates.append(
          (cursor + int(i) - start, cursor + int(a) - start, clip_idx, int(i))
        )
      cursor += len(seg)

  if not rise_candidates:
    raise ValueError("No usable LAFAN1 get-up references found")

  q_out = np.concatenate(segments, axis=0).astype(np.float32)
  output.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(
    output,
    joint_names=np.asarray(fk.joint_names),
    q=q_out,
    segment_offsets=np.asarray(seg_offsets, dtype=np.int32),
    segment_lengths=np.asarray(seg_lengths, dtype=np.int32),
    clip_names=np.asarray(clip_names),
    rise_candidates=np.asarray(rise_candidates, dtype=np.int32),
    roll_candidates=np.asarray(roll_candidates, dtype=np.int32),
    max_rise_speed=np.float32(MAX_RISE_SPEED),
  )
  size_kb = output.stat().st_size / 1024
  print(
    f"Exported {output} ({size_kb:.1f} KiB): {len(q_out)} frames in {len(segments)} segments | "
    f"{len({x[1] for x in rise_candidates})} rises ({len(rise_candidates)} frames), "
    f"{len({x[1] for x in roll_candidates})} roll-overs ({len(roll_candidates)} frames)",
    flush=True,
  )


def main():
  layout = robot_layout("g1_29dof")
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--motion-dir", type=Path, default=layout.manifest.parent, help="LAFAN1 NPZ folder"
  )
  parser.add_argument(
    "--output", type=Path, default=DEFAULT_RECOVERY_BANK, help="Output NPZ path"
  )
  args = parser.parse_args()
  export_recovery_bank(args.motion_dir, args.output)


if __name__ == "__main__":
  main()
