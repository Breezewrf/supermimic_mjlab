"""MuJoCo reference/MLP kinematic playback for a fixed future prediction window.

Run: python -m src.tasks.motion_prior.play --help
The prediction is made once per anchor. Both robots borrow the reference root
trajectory; this viewer does not test closed-loop control or dynamic feasibility.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from pathlib import Path
from queue import Empty, SimpleQueue

import mujoco
import numpy as np
import torch

from .data import MotionDataset
from .evaluate import load_model
from .prepare import ROOT, write_json


class PredictionWindow:
  def __init__(self, model, dataset, clip_id, frame, device="cpu"):
    clip = dataset.clips[clip_id]
    anchor = clip["offset"] + frame
    batch = dataset.batch([anchor], device)
    with torch.no_grad():
      result = model.predict(batch["history"], batch["command"])
    self.prediction = {key: value[0].cpu().numpy() for key, value in result.items()}
    self.targets = {
      key: value[0].cpu().numpy() for key, value in batch.items() if key != "history"
    }
    self.clip, self.frame = clip, frame
    self.fps, self.horizon = model.config.fps, model.config.horizon_s
    self.future_times = model.future_times.cpu().numpy()
    self.times = np.arange(model.config.horizon_frames + 1) / self.fps
    current_q = batch["history"][0, -1, : model.config.num_joints].cpu().numpy()
    self.q = interpolate_poses(
      current_q, self.prediction["joint_pos"], self.future_times, self.times
    )
    # No contact at t=0 is predicted. Hold the first predicted occupancy for
    # display before its first 0.1s sample; do not borrow a ground-truth label.
    self.probability = np.stack(
      [
        np.interp(
          self.times, self.future_times, self.prediction["contact_probability"][:, i]
        )
        for i in range(2)
      ],
      axis=-1,
    )
    with np.load(clip["path"], allow_pickle=False) as source:
      if (
        source["joint_names"].tolist() != dataset.joint_names
        or float(source["fps"]) != self.fps
        or len(source["joint_pos"]) != clip["frames"]
      ):
        raise ValueError("Reference/cache joint order, fps or frame count mismatch")
      section = slice(frame, frame + len(self.times))
      self.reference_q = source["joint_pos"][section].copy()
      self.root = source["root_pose"][section].copy()
      self.contact = source["contact"][section].copy()
      self.contact_valid = dataset.arrays["contact_valid"][
        anchor : anchor + len(self.times)
      ].copy()
    # Display in anchor-local XY, keeping the real future root rotation/height.
    self.root[:, :2] -= self.root[0, :2].copy()

  def summary(self):
    error = np.abs(self.prediction["joint_pos"] - self.targets["joint_pos"])
    valid = self.targets["time_mask"]
    result = {
      "clip": self.clip["name"],
      "anchor_frame": self.frame,
      "anchor_time_s": self.frame / self.fps,
      "command": self.targets["command"].tolist(),
      "pose_mae_rad": float(error.mean()),
      "pose_mae_per_future_time_rad": error.mean(axis=-1).tolist(),
      "predicted_next_touchdown_s": self.prediction["time"].tolist(),
      "reference_next_touchdown_s": [
        float(t) if ok else None for t, ok in zip(self.targets["time"], valid)
      ],
      "predicted_target_probability": self.prediction["target_probability"].tolist(),
      "root_source": "same reference future root for both robots, translated to anchor-local XY",
      "playback": "fixed-anchor kinematic preview; no physics stepping or recursive prediction",
      "interpolation": "linear joint interpolation between 0.1s predictions; initial q is the observed current pose",
    }
    if "gait_phase_vec" in self.prediction:
      vector = self.prediction["gait_phase_vec"][0]
      angles = np.arctan2(vector[:, 0], vector[:, 1]) / (2 * np.pi) % 1
      result["predicted_current_phase_vec"] = vector.tolist()
      norms = np.linalg.norm(vector, axis=-1)
      result["predicted_current_phase_norm"] = norms.tolist()
      result["predicted_current_phase_cycles"] = [
        float(a) if n > 1e-6 else None for a, n in zip(angles, norms)
      ]
      result["reference_current_phase_vec"] = self.targets["gait_phase_vec"][0].tolist()
      result["reference_current_phase_valid"] = self.targets["gait_phase_valid"][
        0
      ].tolist()
      result["reference_current_standing"] = self.targets["gait_phase_standing"][
        0
      ].tolist()
    return result

  def save(self, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
      path,
      times=self.times,
      predicted_joint_pos=self.q,
      reference_joint_pos=self.reference_q,
      reference_root_pose=self.root,
      predicted_contact=self.probability,
      reference_contact=self.contact,
      reference_contact_valid=self.contact_valid,
      future_times=self.future_times,
      **{f"sample_prediction_{key}": value for key, value in self.prediction.items()},
      **{
        f"sample_target_{key}": value
        for key, value in self.targets.items()
        if key.startswith("gait_phase")
      },
    )
    write_json(path.with_suffix(".json"), self.summary())


def interpolate_poses(current, future, future_times, times):
  source_times = np.r_[0.0, future_times]
  source = np.concatenate((current[None], future), axis=0)
  return np.stack(
    [np.interp(times, source_times, source[:, i]) for i in range(source.shape[-1])],
    axis=-1,
  )


class PlaybackScene:
  def __init__(self, xml, joint_names, *, overlay=False):
    self.model = mujoco.MjModel.from_xml_path(str(xml))
    self.reference = mujoco.MjData(self.model)
    self.prediction = mujoco.MjData(self.model)
    self.offset = np.array([0, 0 if overlay else 1.2, 0])
    self.alpha = 0.4 if overlay else 0.95
    self.qadr = np.array(
      [self.model.jnt_qposadr[self.model.joint(name).id] for name in joint_names]
    )
    free = np.flatnonzero(self.model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if len(free) != 1 or len(self.qadr) != self.model.nq - 7:
      raise ValueError("Expected one free root and the complete robot joint list")
    self.root_adr = int(self.model.jnt_qposadr[free[0]])
    self.feet = []
    for side in ("left", "right"):
      body = self.model.body(f"{side}_ankle_roll_link").id
      ids = np.flatnonzero(
        (self.model.geom_bodyid == body)
        & (self.model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
      )
      if not len(ids):
        raise ValueError(f"Foot sphere geometry not found: {side}")
      self.feet.append(ids)
    for geom in range(self.model.ngeom):
      if self.model.geom_bodyid[geom] != 0:
        if self.model.geom_contype[geom] or self.model.geom_conaffinity[geom]:
          self.model.geom_rgba[geom, 3] = 0
        else:
          self.model.geom_rgba[geom] = [0.65, 0.68, 0.72, 1]
    self.option = mujoco.MjvOption()
    self.perturb = mujoco.MjvPerturb()

  def update(self, window, index):
    for data, q, offset in (
      (self.reference, window.reference_q[index], np.zeros(3)),
      (self.prediction, window.q[index], self.offset),
    ):
      data.qpos[:] = self.model.qpos0
      data.qpos[self.root_adr : self.root_adr + 7] = window.root[index]
      data.qpos[self.root_adr : self.root_adr + 3] += offset
      data.qpos[self.qadr] = q
      data.qvel[:] = 0
      data.time = window.frame / window.fps + window.times[index]
      mujoco.mj_forward(self.model, data)

  def decorate(self, scene, window, index):
    scene.ngeom = 0
    mujoco.mjv_addGeoms(
      self.model,
      self.prediction,
      self.option,
      self.perturb,
      mujoco.mjtCatBit.mjCAT_DYNAMIC,
      scene,
    )
    for i in range(scene.ngeom):
      geom = scene.geoms[i]
      # Preserve visibility of visual-only geoms, keep hidden collisions hidden.
      if geom.rgba[3] > 0:
        geom.rgba[:] = [0.15, 0.55, 1.0, self.alpha]
      geom.matid = -1
      geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    for data, probabilities in (
      (self.reference, window.contact[index]),
      (self.prediction, window.probability[index]),
    ):
      for foot, (ids, probability) in enumerate(zip(self.feet, probabilities)):
        if scene.ngeom >= scene.maxgeom:
          break
        bottom = data.geom_xpos[ids, 2] - self.model.geom_size[ids, 0]
        which = int(np.argmin(bottom))
        pos = data.geom_xpos[ids[which]].copy()
        pos[2] = bottom[which] + 0.025
        rgba = np.array(
          [1 - float(probability), float(probability), 0.05, 1], dtype=np.float32
        )
        if data is self.reference and not window.contact_valid[index, foot]:
          rgba[:] = [0.5, 0.5, 0.5, 1]
        mujoco.mjv_initGeom(
          scene.geoms[scene.ngeom],
          mujoco.mjtGeom.mjGEOM_SPHERE,
          np.full(3, 0.022),
          pos,
          np.eye(3).ravel(),
          rgba,
        )
        scene.ngeom += 1


def run_viewer(scene, get_window, frame, *, speed=0.5, loop=False, duration=None):
  import mujoco.viewer

  commands = SimpleQueue()
  window, index, paused = get_window(frame), 0, False
  scene.update(window, index)
  existing = set(threading.enumerate())
  viewer = mujoco.viewer.launch_passive(
    scene.model,
    scene.reference,
    key_callback=commands.put,
    show_left_ui=False,
    show_right_ui=False,
  )
  threads = set(threading.enumerate()) - existing
  viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 4.0, 130, -18
  started = time.monotonic()
  try:
    while viewer.is_running() and (
      duration is None or time.monotonic() - started < duration
    ):
      tick = time.monotonic()
      while True:
        try:
          key = commands.get_nowait()
        except Empty:
          break
        if key == 32:
          paused = not paused
        elif key in (262, 263):
          paused = True
          index = min(max(index + (1 if key == 262 else -1), 0), len(window.times) - 1)
        elif key == ord("R"):
          index = 0
        elif key in (ord("N"), ord("P")):
          stride = round(window.horizon * window.fps)
          frame += stride if key == ord("N") else -stride
          window, index = get_window(frame), 0
          frame = window.frame
      with viewer.lock():
        scene.update(window, index)
        viewer.cam.lookat[:] = window.root[index, :3] + scene.offset / 2
        scene.decorate(viewer.user_scn, window, index)
      reference_time = [
        f"{t:.3f}" if ok else "masked/none"
        for t, ok in zip(window.targets["time"], window.targets["time_mask"])
      ]
      summary = window.summary()
      viewer.set_texts(
        (
          mujoco.mjtFontScale.mjFONTSCALE_100.value,
          mujoco.mjtGridPos.mjGRID_TOPLEFT.value,
          "Mode\nClip\nAnchor\nFuture\nCommand\nPose error\nReference next L/R\nMLP next L/R\nTarget probability\nPhase at anchor\nControls",
          "KINEMATIC: grey=reference, blue=MLP; SHARED REFERENCE ROOT\n"
          + f"{window.clip['name']}\n{window.frame / window.fps:.2f}s\n{window.times[index]:.2f}/{window.horizon:.2f}s ({'PAUSED' if paused else 'PLAYING'}, {speed:g}x)\n"
          + f"{', '.join(f'{float(v):.2f}' for v in window.targets['command'])}\n"
          + f"2s joint MAE={summary['pose_mae_rad']:.4f} rad\n"
          + f"{' / '.join(reference_time)} s from anchor\n"
          + f"{window.prediction['time'][0]:.3f} / {window.prediction['time'][1]:.3f} s from anchor\n"
          + f"{window.prediction['target_probability'][0]:.2f} / {window.prediction['target_probability'][1]:.2f}\n"
          + (
            f"MLP L/R={summary['predicted_current_phase_cycles']}; ref valid={summary['reference_current_phase_valid']}\n"
            if "predicted_current_phase_cycles" in summary
            else "disabled\n"
          )
          + "Space pause | arrows step | R replay | N/P next/previous 2s anchor; dots green=contact, red=swing, grey=masked ref",
        )
      )
      viewer.sync()
      if not paused:
        if index < len(window.times) - 1:
          index += 1
        elif loop:
          index = 0
        else:
          paused = True
      time.sleep(max(0, 1 / window.fps / speed - (time.monotonic() - tick)))
  finally:
    viewer.close()
    for thread in threads:
      thread.join(timeout=5)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--cache", type=Path)
  parser.add_argument(
    "--clip", help="Exact clip name; defaults to first held-out test clip"
  )
  parser.add_argument("--start-time", type=float, default=2.0)
  parser.add_argument("--speed", type=float, default=0.5)
  parser.add_argument(
    "--overlay",
    action="store_true",
    help="Overlay the blue prediction instead of offsetting it",
  )
  parser.add_argument("--loop", action="store_true")
  parser.add_argument(
    "--headless",
    action="store_true",
    help="Validate CPU MuJoCo poses without opening a window",
  )
  parser.add_argument(
    "--save", type=Path, help="Save initial prediction window NPZ and JSON summary"
  )
  parser.add_argument(
    "--duration",
    type=float,
    help="Automatically close GUI after this many wall-clock seconds",
  )
  parser.add_argument("--device", default="cpu")
  parser.add_argument(
    "--model-xml", type=Path, default=ROOT / "src/assets/robots/g1/g1_29dof_rev_1_0.xml"
  )
  args = parser.parse_args()
  if (
    not math.isfinite(args.start_time)
    or args.start_time < 0
    or not math.isfinite(args.speed)
    or args.speed <= 0
    or (
      args.duration is not None
      and (not math.isfinite(args.duration) or args.duration <= 0)
    )
  ):
    parser.error("Invalid start time, speed or duration")
  torch.set_num_threads(2)
  model, payload = load_model(args.checkpoint, args.device)
  dataset = MotionDataset(args.cache or payload["cache"], model.config)
  if dataset.fingerprint != payload["fingerprint"]:
    parser.error("Checkpoint/cache fingerprint mismatch")
  names = [c["name"] for c in dataset.clips]
  if args.clip is not None and args.clip not in names:
    parser.error(f"Unknown clip: {args.clip}")
  clip_id = (
    names.index(args.clip) if args.clip is not None else payload["split"]["test"][0]
  )
  clip = dataset.clips[clip_id]
  low, high = model.config.history - 1, clip["frames"] - model.config.horizon_frames - 1

  def get_window(frame):
    return PredictionWindow(
      model, dataset, clip_id, min(max(frame, low), high), args.device
    )

  frame = round(args.start_time * model.config.fps)
  window = get_window(frame)
  scene = PlaybackScene(args.model_xml, dataset.joint_names, overlay=args.overlay)
  for index in range(len(window.times)):
    scene.update(window, index)
    if (
      not np.isfinite(scene.reference.xpos).all()
      or not np.isfinite(scene.prediction.xpos).all()
    ):
      raise ValueError("Nonfinite MuJoCo body poses")
  summary = window.summary() | {
    "checkpoint": str(args.checkpoint.resolve()),
    "checkpoint_step": payload["step"],
    "split": next(
      (s for s in ("train", "validation", "test") if clip_id in payload["split"][s]),
      "unknown",
    ),
  }
  print(json.dumps(summary, indent=2), flush=True)
  if args.save:
    window.save(args.save)
    write_json(args.save.with_suffix(".json"), summary)
  if not args.headless:
    run_viewer(
      scene,
      get_window,
      window.frame,
      speed=args.speed,
      loop=args.loop,
      duration=args.duration,
    )


if __name__ == "__main__":
  main()
