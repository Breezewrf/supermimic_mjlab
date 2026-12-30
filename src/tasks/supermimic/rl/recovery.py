"""Single-robot playback recovery. Reference switches never reset physics."""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..config.task_cfg import MOTION_ANCHOR_INDEX as TORSO
from ..config.task_cfg import STEP_DT
from ..data.motion_library import MotionLibrary
from ..mdp.state import quat_apply, quat_conjugate, quat_mul, quat_to_rotvec
from ..models.kinematics import G1Kinematics, robot_metadata

# Exclude the two takes that accelerate forward after standing.
CLIPS = (
  "fallAndGetUp1_subject1",
  "fallAndGetUp1_subject5",
  "fallAndGetUp2_subject3",
  "fallAndGetUp3_subject1",
)
LEAD, HOLD, BRIDGE = 30, 65, 25


def rotation(q):
  return Rotation.from_quat(q, scalar_first=True)


def smooth(t):
  t = np.clip(t, 0, 1)
  return t**3 * (10 - 15 * t + 6 * t * t)


def blend(source, target, w):
  q = source + w[:, None] * (target - source)
  r = rotation(source[:, 3:7])
  delta = r.inv() * rotation(target[:, 3:7])
  q[:, 3:7] = (r * Rotation.from_rotvec(delta.as_rotvec() * w[:, None])).as_quat(
    scalar_first=True
  )
  return q


def standing(pose, default_q):
  forward = rotation(pose[3:7]).as_matrix()[:, 0]
  yaw = np.arctan2(forward[1], forward[0])
  return np.r_[pose[:2], 0.757, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2), default_q]


def finish(q, upright, default_q):
  """Brake before standing, with zero XY displacement throughout the hold."""
  src = q[upright - LEAD : upright + 1].astype(float)
  t = np.arange(-LEAD, HOLD + 1)
  u = np.clip((t + LEAD) / (2 * LEAD), 0, 1)
  sample = LEAD * (u + np.sin(np.pi * u) / np.pi)
  k = np.minimum(sample.astype(int), LEAD - 1)
  slowed = blend(src[k], src[k + 1], sample - k)
  stand = standing(src[-1], default_q)
  poses = blend(slowed, stand[None], smooth((t + LEAD - 3) / (LEAD - 4)))
  brake = 1 - smooth(np.arange(1, LEAD + 1) / (LEAD - 1))
  poses[1 : LEAD + 1, :2] = src[0, :2] + np.cumsum(
    np.diff(src[:, :2], axis=0) * brake[:, None], axis=0
  )
  stand[:2] = poses[LEAD, :2]
  poses[t >= -1] = stand
  q[upright - LEAD : upright + HOLD + 1] = poses


def rises(q, velocity):
  z = q[:, 2]
  upright = (z > 0.69) & (rotation(q[:, 3:7]).as_matrix()[:, 2, 2] > 0.8)
  previous = 0
  for a, b in np.flatnonzero(np.diff(np.r_[0, upright, 0])).reshape(-1, 2):
    if b - a < 25:
      continue
    first = max(previous, a - 200)
    previous = b
    low = np.flatnonzero(z[first:a] < 0.36)
    if not len(low) or a < LEAD or a + HOLD >= len(q):
      continue
    frames = np.arange(max(first, first + low[-1] - 55), a)
    frames = frames[(z[frames] < 0.62) & (velocity[frames, 2] > -0.35)]
    if len(frames):
      yield frames, a


def poses(data):
  return torch.cat(
    (data["body_pos_w"][:, 0], data["body_quat_w"][:, 0], data["joint_pos"]), -1
  )


def features(q, torso, omega, qd):
  p = rotation(q[..., 3:7])
  return np.concatenate(
    (
      3 * p.as_matrix()[..., 2, :],
      2 * rotation(torso).as_matrix()[..., 2, :],
      5 * q[..., 2:3],
      0.45 * q[..., 7:],
      0.09 * p.inv().apply(omega),
      0.025 * qd,
    ),
    axis=-1,
  )


def reference(fk, q):
  """Rebuild all six SuperMimic tensors, including world-frame velocities."""
  v = torch.gradient(q, spacing=STEP_DT, dim=0)[0]
  prev = torch.cat((q[:1, 3:7], q[:-1, 3:7]))
  nxt = torch.cat((q[1:, 3:7], q[-1:, 3:7]))
  omega = quat_to_rotvec(quat_mul(nxt, quat_conjugate(prev))) / (2 * STEP_DT)
  omega[[0, -1]] *= 2
  state = torch.cat((q, v[:, :3], omega, v[:, 7:]), -1)
  return {**fk(state), "joint_pos": q[:, 7:], "joint_vel": v[:, 7:]}


def align(data, frame, position, torso):
  """Rigid XY/yaw alignment including all links and world velocity vectors."""
  source = data["body_quat_w"][frame, TORSO]
  rel = quat_mul(torso, quat_conjugate(source))
  yaw = rel.clone()
  yaw[1:3] = 0
  yaw = yaw / yaw.norm().clamp_min(1e-7)
  if yaw.norm() < 0.9:
    yaw.zero_()
    yaw[0] = 1
  origin = data["body_pos_w"][frame, 0].clone()
  target = position.clone()
  target[2] = origin[2]
  data["body_pos_w"] = quat_apply(yaw, data["body_pos_w"] - origin) + target
  data["body_quat_w"] = quat_mul(
    yaw.expand_as(data["body_quat_w"]), data["body_quat_w"]
  )
  for key in ("body_lin_vel_w", "body_ang_vel_w"):
    data[key] = quat_apply(yaw, data[key])


class PlaybackView:
  """Replace one clip only. Automatic resets may sample a different clip."""

  def __init__(self, base, clip, data):
    self.base, self.clip, self.data = base, clip, data
    self.names = base.names
    self.lengths = base.lengths.clone()
    self.lengths[clip] = len(data["joint_pos"])

  def get_frame(self, motion_id, frame_id):
    if int(motion_id[0]) != self.clip:
      return self.base.get_frame(motion_id, frame_id)
    return {k: v[frame_id] for k, v in self.data.items()}

  def get_future(self, motion_id, frame_id, horizon=10):
    if int(motion_id[0]) != self.clip:
      return self.base.get_future(motion_id, frame_id, horizon)
    idx = frame_id[:, None] + torch.arange(horizon, device=frame_id.device)
    idx = idx.clamp_max(len(self.data["joint_pos"]) - 1)
    return {k: v[idx] for k, v in self.data.items()}

  def root_state(self, motion_id, frame_id):
    frame = self.get_frame(motion_id, frame_id)
    return torch.cat(
      [
        frame[k][:, 0]
        for k in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")
      ],
      dim=-1,
    )


class PlaybackRecovery:
  def __init__(self, env, push=0.0, start_prone=False):
    self.base = env.library
    self.push = push
    self.start_prone = start_prone
    self.events = []
    layout = env.layout
    bank = MotionLibrary(
      None,
      self.base.joint_names,
      self.base.body_names,
      device="cpu",
      motion_dir=layout.manifest.parent,
      clips=CLIPS,
    )
    self.fk = G1Kinematics(robot_metadata(layout.robot), self.base.body_names).to(
      env.device
    )
    if self.fk.joint_names != self.base.joint_names:
      raise ValueError("Recovery FK joint order differs from playback")
    self.default = self.fk.default_q.cpu().numpy()
    q = poses(bank.data).numpy()
    candidates = []
    standing_frames = []
    for name, offset, length in zip(
      bank.names, bank.offsets.tolist(), bank.lengths.tolist(), strict=True
    ):
      clip = q[offset : offset + length]
      velocity = bank.data["body_lin_vel_w"][offset : offset + length, 0].numpy()
      for frames, a in list(rises(clip, velocity)):
        finish(clip, a, self.default)
        standing_frames.append(offset + a)
        candidates.extend((offset + i, offset + a, name, int(i)) for i in frames)
    if not candidates:
      raise ValueError("No usable LAFAN1 get-up references")
    self.candidates = candidates
    # mjlab uses four spheres per foot. Align the morphed poses to their
    # lowest contact point before differentiating velocities.
    self.soles = []
    model = env.sim.mj_model
    for side in ("left", "right"):
      ankle = self.base.body_names.index(side + "_ankle_roll_link")
      ids = [
        i
        for i in range(model.ngeom)
        if model.geom(i).name.split("/")[-1]
        in {f"{side}_foot{k}_collision" for k in range(1, 5)}
      ]
      if len(ids) != 4:
        raise ValueError(f"Expected four foot spheres on the {side} G1 ankle")
      self.soles.append((ankle, model.geom_pos[ids], model.geom_size[ids, 0]))
    offsets = np.arange(-LEAD, HOLD + 1)
    rows = np.array(standing_frames)[:, None] + offsets
    segment = q[rows]
    self.ground(segment, smooth((offsets + LEAD) / (LEAD - 1)))
    segment[:, LEAD - 1 :] = segment[:, -1:]
    q[rows] = segment
    self.bank = reference(self.fk, torch.from_numpy(q).to(env.device))
    indices = np.array([x[0] for x in candidates])
    data = self.bank
    self.tree = cKDTree(
      features(
        q[indices],
        data["body_quat_w"][indices, TORSO].cpu().numpy(),
        data["body_ang_vel_w"][indices, 0].cpu().numpy(),
        data["joint_vel"][indices].cpu().numpy(),
      )
    )
    print(
      f"Recovery: {len({x[1] for x in candidates})} rises, {len(indices)} candidates",
      flush=True,
    )

  def ground(self, segments, weight):
    flat = segments.reshape(-1, segments.shape[-1])
    q = torch.as_tensor(flat, dtype=torch.float32, device=self.fk.default_q.device)
    bodies = self.fk(torch.cat((q, torch.zeros_like(q[:, 1:])), dim=-1))
    gaps = []
    for ankle, points, radii in self.soles:
      rot = bodies["body_quat_w"][:, ankle, None]
      feet = quat_apply(rot, q.new_tensor(points))
      height = (
        bodies["body_pos_w"][:, ankle, 2, None] + feet[..., 2] - q.new_tensor(radii)
      )
      gaps.append(height.amin(-1))
    gap = torch.minimum(*gaps).cpu().numpy().reshape(segments.shape[:2])
    segments[..., 2] -= weight * gaussian_filter1d(gap, 1, axis=1, mode="nearest")

  def begin(self, env, clip):
    self.clip = clip
    self.failed = self.stable = self.attempt = 0
    self.resume = None
    if self.start_prone:
      root = env.read_state().new_zeros((1, 13))
      root[0, 2] = 0.26
      root[0, 3] = root[0, 5] = 2**-0.5
      joints = env.robot.data.default_joint_pos
      env._apply_reset_state(
        env.motion_id.new_zeros(1), root, joints, torch.zeros_like(joints)
      )
      self.refresh(env, initial=True)

  def refresh(self, env, initial=False):
    clean, noisy = env._observations(env.read_state())
    for obs, history, value in (
      (env.current_observation, env.history, noisy),
      (env.clean_observation, env.clean_history, clean),
    ):
      obs.copy_(value)
      history.data[:, 0 if initial else -1 :] = value[:, None]
    env.obs_buf = env.policy_input()
    return env.obs_buf

  def install(self, env, data, frame):
    env.library = PlaybackView(self.base, self.clip, data)
    env.frame_id.fill_(frame)
    self.stable = 0
    return self.refresh(env)

  def record(self, step, **info):
    event = dict(clip=self.base.names[self.clip], step=step, **info)
    self.events.append(event)
    print(f"Recovery {step * STEP_DT:.2f}s {info}", flush=True)

  def step(self, env, step, action):
    # Add to the viewer's mouse forces, then restore them even on interruption.
    if not self.push or not 100 <= step < 110:
      return env.step(action)
    force = env.sim.data.qfrc_applied[0]
    saved = force[0].clone()
    force[0] += self.push
    try:
      return env.step(action)
    finally:
      force[0] = saved

  def update(self, env, step, inputs):
    state = env.read_state()[0]
    layout = env.layout
    frame = int(env.frame_id[0])
    z = state[2]
    tilt = 1 - 2 * state[4:6].square().sum()
    if self.resume is None:
      ref = inputs["future_reference"]
      height = ref["body_pos_w"][0, 0, 0, 2]
      up = 1 - 2 * ref["body_quat_w"][0, 0, 0, 1:3].square().sum()
      fallen = (z < 0.56) & ((height - z > 0.25) | ((tilt - up).abs() > 0.8))
      self.failed = self.failed + 1 if fallen else 0
      if self.failed < 12:
        return inputs
      self.resume = frame
      self.attempt = 0
    else:
      if frame >= self.upright and z > 0.67:
        if self.hold_start is None:
          self.hold_start = state[:2].clone()
        self.drift = max(self.drift, float((state[:2] - self.hold_start).norm()))
      speed = state[layout.v][:2].norm()
      up = (z > 0.67) & (tilt > 0.8) & (state[layout.w].norm() < 2) & (speed < 0.45)
      self.stable = self.stable + 1 if up else 0
      if self.stable >= 15 and frame >= self.upright + 25:
        return self.rejoin(env, step, state)
      if frame < self.upright + 40:
        return inputs
      if (z > 0.58) & (tilt > 0.6):
        env.frame_id.fill_(self.upright + 40)
        return env.policy_input()
    torso = env.read_bodies()["body_quat_w"][0, TORSO]
    s = state.cpu().numpy()
    x = features(s[: layout.v.start], torso.cpu().numpy(), s[layout.w], s[layout.qd])
    _, k = self.tree.query(x)
    first, a, name, local = self.candidates[k]
    if self.attempt:
      back = min(15 * (self.attempt % 4), local)
      while back and (k < back or self.candidates[k - back][1] != a):
        back -= 1
      first, a, name, local = self.candidates[k - back]
    self.attempt += 1
    self.upright = a - first
    self.hold_start = None
    self.drift = 0.0
    data = {key: value[first : a + HOLD + 1] for key, value in self.bank.items()}
    align(data, 0, state[:3], torso)
    self.record(
      step, getup=name, frame=local, attempt=self.attempt, pelvis_z=round(float(z), 3)
    )
    return self.install(env, data, 0)

  def rejoin(self, env, step, state):
    length = int(self.base.lengths[self.clip])
    ids = torch.arange(length, device=env.device)
    data = self.base.get_frame(env.motion_id.expand_as(ids), ids)
    lo, hi = max(0, self.resume - 25), min(length - 1, self.resume + 51)
    cost = (data["joint_pos"][lo:hi] - state[env.layout.q]).square().sum(-1)
    j = lo + int(cost.argmin())
    count = min(BRIDGE + 2, length - j)
    src = poses({k: v[j : j + count] for k, v in data.items()}).cpu().numpy()
    stand = standing(src[0], self.default)
    q = blend(
      np.broadcast_to(stand, src.shape).copy(), src, smooth(np.arange(count) / BRIDGE)
    )
    w = smooth((np.arange(count - 1) + 0.5) / BRIDGE)
    q[1:, :2] = q[0, :2] + np.cumsum(w[:, None] * np.diff(src[:, :2], axis=0), axis=0)
    self.ground(q[None], 1 - smooth(np.arange(count) / BRIDGE))
    n = min(BRIDGE, count)
    if n < count:
      data["body_pos_w"][j + n :, :, :2] += state.new_tensor(q[n, :2] - src[n, :2])
    bridge = reference(
      self.fk, torch.as_tensor(q, dtype=state.dtype, device=env.device)
    )
    for key, v in bridge.items():
      data[key][j : j + n] = v[:n]
    anchor = env.library.data["body_quat_w"][self.upright, TORSO]
    align(data, j, state[:3], anchor)
    self.record(
      step,
      resume=j,
      resume_speed_m_s=round(float(state[env.layout.v][:2].norm()), 3),
      hold_drift_m=round(self.drift, 4),
      pelvis_z=round(float(state[2]), 3),
    )
    self.resume = None
    self.failed = 0
    return self.install(env, data, j)
