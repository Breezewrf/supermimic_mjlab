"""Event alignment, foot geometry and full-body preservation for offline export."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/data"))
from extract_motionbrick_states import (
  ROOT,
  combined_contact,
  contact_sequence,
  event_arrays,
  extract_clip,
  foot_geometry,
  parse_command,
  rotate,
  smooth_signal,
)


class MotionBrickStatesTests(unittest.TestCase):
  def combined_config(self):
    return {
      "smooth_frames": 5,
      "baseline_quantile": 0.1,
      "relative_enter_height": 0.008,
      "relative_leave_height": 0.012,
      "relative_enter_fraction": 0.35,
      "relative_leave_fraction": 0.65,
      "speed_enter": 0.12,
      "speed_leave": 0.25,
      "rise_vertical_speed": 0.02,
      "settle_vertical_speed": 0.04,
      "rise_height": 0.002,
      "absolute_height_limit": 0.08,
      "min_frames": 3,
      "speed_floor_quantile": 0.2,
      "speed_enter_multiplier": 3.0,
      "speed_leave_multiplier": 6.0,
      "settle_quantile": 0.9,
    }

  def test_low_clearance_horizontal_swing_and_height_offset(self):
    height = np.full((100, 2), -0.005, dtype=np.float32)
    speed = np.full((100, 2), 0.03, dtype=np.float32)
    # Horizontal swing with zero vertical derivative, including at its apex.
    speed[25:60, 0] = 0.7
    contact, diagnostics = combined_contact(height, speed, 50, self.combined_config())
    self.assertTrue(contact[:20].all())
    self.assertFalse(contact[30:55, 0].any())
    self.assertTrue(contact[65:, 0].all())
    self.assertTrue(contact[:, 1].all())
    events = event_arrays(contact, 10)
    np.testing.assert_array_equal(events["event_kind"], [-1, 1])
    self.assertTrue((diagnostics["foot_height_velocity"] == 0).all())
    shifted, _ = combined_contact(height + 0.02, speed, 50, self.combined_config())
    np.testing.assert_array_equal(contact, shifted)
    # Replication avoids creating spurious low-speed edges on a moving signal.
    np.testing.assert_allclose(smooth_signal(np.ones((8, 2)), 5), 1)

  def test_combined_standing_apex_and_absolute_height_guard(self):
    t = np.arange(100) / 50
    height = np.broadcast_to(0.001 * np.sin(t[:, None] * 8), (100, 2)).copy()
    speed = np.full((100, 2), 0.03)
    contact, _ = combined_contact(height, speed, 50, self.combined_config())
    self.assertTrue(contact.all())
    # An elevated foot with no vertical/horizontal speed is not grounded.
    height[:, 1] = 0.2
    contact, _ = combined_contact(height, speed, 50, self.combined_config())
    self.assertTrue(contact[:, 0].all())
    self.assertFalse(contact[:, 1].any())
    # A stationary swing apex is excluded by relative height, not speed.
    height[:, 1] = 0
    height[30:65, 1] = 0.06
    contact, _ = combined_contact(height, speed, 50, self.combined_config())
    self.assertFalse(contact[40:55, 1].any())
    self.assertTrue(contact[75:, 1].all())

  def test_combined_adapts_stance_speed_without_absorbing_swing(self):
    height = np.full((100, 2), -0.005, dtype=np.float32)
    speed = np.full((100, 2), 0.2, dtype=np.float32)
    speed[25:60, 0] = 0.8
    contact, diagnostics = combined_contact(height, speed, 50, self.combined_config())
    self.assertGreater(diagnostics["foot_speed_enter"][0], 0.12)
    self.assertTrue(contact[5:20, 0].all())
    self.assertFalse(contact[30:55, 0].any())
    self.assertTrue(contact[70:, 0].all())

  def test_combined_rise_evidence_before_large_height_or_speed(self):
    height = np.zeros((120, 2), dtype=np.float32)
    speed = np.full((120, 2), 0.03, dtype=np.float32)
    height[30:36, 0] = np.arange(6) * 0.0012
    height[36:55, 0] = 0.006
    height[55:61, 0] = np.arange(6)[::-1] * 0.0012
    speed[30:61, 0] = 0.16
    contact, diagnostic = combined_contact(height, speed, 50, self.combined_config())
    # Height never reaches 8 mm, speed never reaches 0.25 m/s.
    self.assertFalse(contact[36:50, 0].any())
    self.assertTrue(contact[70:, 0].all())
    self.assertTrue(diagnostic["contact_swing_evidence"][33:36, 0].any())

  def test_commands_include_sign_yaw_and_reject_turn(self):
    np.testing.assert_allclose(
      parse_command("locomotion_vx_-0.2_vy_1_yaw_rate_-0.5"), [-0.2, 1, -0.5]
    )
    np.testing.assert_array_equal(parse_command("locomotion_vx_0_vy_0"), [0, 0, 0])
    with self.assertRaises(ValueError):
      parse_command("turn_angle_180deg")

  def test_hysteresis_backdating_and_boundary_windows(self):
    h = np.array([0.04, 0.0, 0.04, 0.0, 0.0, 0.0, 0.012, 0.04, 0.04, 0.04, 0.0])
    contact = contact_sequence(np.stack((h, np.zeros_like(h)), -1), 0.008, 0.018, 3)
    # One-frame touchdown noise and the unfinished final candidate are ignored.
    np.testing.assert_array_equal(contact[:, 0], [0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0])
    self.assertTrue(contact[:, 1].all())
    events = event_arrays(contact, 4)
    np.testing.assert_array_equal(events["event_frame"], [3, 7])
    np.testing.assert_array_equal(events["event_kind"], [1, -1])
    np.testing.assert_array_equal(events["event_foot"], [0, 0])
    self.assertEqual(events["event_window_frame"][0, 0], -1)
    self.assertFalse(events["event_window_valid"][0, 0])
    np.testing.assert_array_equal(events["contact_intervals"], [[0, 3, 7], [1, 0, 11]])
    np.testing.assert_array_equal(events["contact_interval_bounded"], [[1, 1], [0, 0]])
    standing = event_arrays(np.ones((5, 2), dtype=bool), 10)
    self.assertEqual(standing["event_window_frame"].shape, (0, 21))
    self.assertEqual(standing["contact_intervals"].shape, (2, 3))

  def test_rotated_foot_point_and_angular_velocity(self):
    # 90 degrees around z rotates a forward offset toward world +y.
    q = np.array([np.sqrt(0.5), 0, 0, np.sqrt(0.5)])
    offset = rotate(q, np.array([0.12, 0, -0.03]))
    np.testing.assert_allclose(offset, [0, 0.12, -0.03], atol=1e-12)
    np.testing.assert_allclose(np.cross([0, 0, 2], offset), [-0.24, 0, 0], atol=1e-12)

  def test_full_joints_event_values_and_resume_source_guard(self):
    model = ROOT / "src/assets/robots/g1/g1_29dof_rev_1_0.xml"
    points, radii, joints = foot_geometry(model)
    # Deliberately reverse source joint order: the exporter must preserve it.
    joints.reverse()
    count = 9
    q = np.arange(count * len(joints), dtype=np.float32).reshape(count, -1) / 100
    qd = -q
    pos = np.zeros((count, 3, 3), dtype=np.float32)
    pos[:, 0, 2] = 0.8
    pos[:, 1:, 2] = 0.1
    pos[3:, 1, 2] = 0.035
    quat = np.zeros((count, 3, 4), dtype=np.float32)
    quat[..., 0] = 1
    cfg = {
      "model_joint_names": joints,
      "source_model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
      "foot_points": points,
      "foot_radii": radii,
      "ground_z": 0.0,
      "enter_height": 0.008,
      "leave_height": 0.018,
      "min_frames": 3,
      "window_s": 0.2,
      "penetration_depth": 0.03,
      "slip_speed": 0.3,
    }
    with tempfile.TemporaryDirectory() as folder:
      source = Path(folder) / "source.npz"
      destination = Path(folder) / "export.npz"
      np.savez(
        source,
        fps=np.array([50]),
        joint_pos=q,
        joint_vel=qd,
        joint_names=joints,
        body_names=["pelvis", "left_ankle_roll_link", "right_ankle_roll_link"],
        body_pos_w=pos,
        body_quat_w=quat,
        body_lin_vel_w=np.zeros_like(pos),
        body_ang_vel_w=np.zeros_like(pos),
        quaternion_order="wxyz",
        model_sha256=cfg["source_model_sha256"],
      )
      job = (str(source), str(destination), [1, 0, 0], cfg, "test-config", False)
      summary, reused = extract_clip(job)
      self.assertFalse(reused)
      self.assertEqual(summary["joints"], 29)
      with np.load(destination, allow_pickle=False) as exported:
        np.testing.assert_array_equal(exported["joint_pos"], q)
        np.testing.assert_array_equal(exported["joint_vel"], qd)
        self.assertEqual(exported["joint_names"].tolist(), joints)
        np.testing.assert_array_equal(exported["event_frame"], [3])
        np.testing.assert_array_equal(exported["event_joint_pos"], q[[3]])
        np.testing.assert_array_equal(exported["event_joint_vel"], qd[[3]])
        np.testing.assert_allclose(exported["foot_height"][3:, 0], 0, atol=1e-8)
        self.assertEqual(exported["event_window_frame"][0, 10], 3)
        self.assertEqual(
          json.loads(exported["metadata_json"].item())["summary"], summary
        )
      self.assertTrue(extract_clip((*job[:-1], True))[1])
      combined_cfg = cfg | self.combined_config() | {"contact_method": "combined"}
      combined_path = Path(folder) / "combined.npz"
      extract_clip(
        (
          str(source),
          str(combined_path),
          [1, 0, 0],
          combined_cfg,
          "combined-test",
          False,
        )
      )
      with np.load(combined_path, allow_pickle=False) as exported:
        np.testing.assert_array_equal(exported["joint_pos"], q)
        np.testing.assert_array_equal(exported["joint_vel"], qd)
        self.assertEqual(exported["foot_height_velocity"].shape, (count, 2))
        np.testing.assert_array_equal(
          exported["event_joint_pos"], q[exported["event_frame"]]
        )
      with self.assertRaises(FileExistsError):
        extract_clip(job)
      with self.assertRaisesRegex(ValueError, "mismatch"):
        extract_clip((*job[:4], "different-config", True))
      source.touch()
      with self.assertRaisesRegex(ValueError, "mismatch"):
        extract_clip((*job[:-1], True))


if __name__ == "__main__":
  unittest.main()
