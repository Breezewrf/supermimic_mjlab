"""Reference and state-machine invariants for playback-only recovery."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from src.tasks.supermimic.rl.recovery import (
  CLIPS,
  DEFAULT_RECOVERY_BANK,
  HOLD,
  LEAD,
  PlaybackView,
  align,
  features,
  finish,
  load_recovery_bank,
  rises,
)


class RecoveryTests(unittest.TestCase):
  def test_lafan_selection_and_stop(self):
    self.assertNotIn("fallAndGetUp2_subject2", CLIPS)
    self.assertNotIn("fallAndGetUp1_subject4", CLIPS)
    for dofs in (23, 29):
      q = np.zeros((180, 7 + dofs))
      q[:, 3] = 1
      q[:40, 3] = q[:40, 5] = 2**-0.5
      q[:, 0] = np.arange(len(q)) * 0.04
      q[:, 2] = np.interp(np.arange(len(q)), [0, 30, 80], [0.12, 0.12, 0.77])
      q[:, 7:] = 0.3
      frames, a = next(rises(q, np.zeros((len(q), 3))))
      self.assertLess(frames[-1], a)
      original = q.copy()
      finish(q, a, np.zeros(dofs))
      np.testing.assert_array_equal(q[: a - LEAD], original[: a - LEAD])
      self.assertTrue(np.all(q[a - 1 : a + HOLD + 1] == q[a]))
      self.assertTrue(np.all(q[a, 7:] == 0))

  def test_running_and_supine_direct_rises_are_filtered(self):
    q = np.zeros((180, 7 + 29))
    q[:, 3] = 1
    q[:40, 3] = q[:40, 5] = 2**-0.5
    q[:, 2] = np.interp(np.arange(len(q)), [0, 30, 80], [0.12, 0.12, 0.77])
    calm = np.zeros((len(q), 3))
    self.assertEqual(len(list(rises(q, calm))), 1)
    running_during = calm.copy()
    running_during[60:80, 0] = 1.5
    self.assertEqual(list(rises(q, running_during)), [])
    running_after = calm.copy()
    running_after[80:95, 0] = 1.5
    self.assertEqual(list(rises(q, running_after)), [])
    supine_direct = q.copy()
    supine_direct[:40, 5] = -(2**-0.5)
    self.assertEqual(list(rises(supine_direct, calm)), [])

  def test_alignment_preserves_match(self):
    data = {
      "body_pos_w": torch.zeros(4, 14, 3),
      "body_quat_w": torch.zeros(4, 14, 4),
      "body_lin_vel_w": torch.zeros(4, 14, 3),
      "body_ang_vel_w": torch.zeros(4, 14, 3),
    }
    data["body_quat_w"][:, :, 0] = 1.0
    data["body_ang_vel_w"][:, :, 0] = 1.0

    def query():
      return features(
        np.r_[data["body_pos_w"][0, 0], data["body_quat_w"][0, 0], np.zeros(29)],
        data["body_quat_w"][0, 7].numpy(),
        data["body_ang_vel_w"][0, 0].numpy(),
        np.zeros(29),
      )

    before = query()
    align(
      data,
      0,
      torch.tensor([5.0, 2.0, 0.0]),
      torch.tensor([0.7071068, 0.0, 0.0, 0.7071068]),
    )
    np.testing.assert_allclose(query(), before, atol=1e-6)
    torch.testing.assert_close(data["body_pos_w"][0, 0], torch.tensor([5.0, 2.0, 0.0]))

  def test_future_is_clamped_and_original_library_intact(self):
    base = SimpleNamespace(names=["a", "b"], lengths=torch.tensor([42, 99]))
    view = PlaybackView(base, 1, {"joint_pos": torch.arange(5)})
    future = view.get_future(torch.tensor([1]), torch.tensor([3]), 4)
    self.assertEqual(future["joint_pos"].tolist(), [[3, 4, 4, 4]])
    clamped = view.get_frame(torch.tensor([1]), torch.tensor([5]))
    self.assertEqual(clamped["joint_pos"].tolist(), [4])
    self.assertEqual(base.lengths.tolist(), [42, 99])

  def test_bundled_recovery_bank_loads(self):
    self.assertTrue(DEFAULT_RECOVERY_BANK.is_file())
    from src.tasks.supermimic.config.morphology import robot_layout
    from src.tasks.supermimic.models.kinematics import G1Kinematics, robot_metadata

    for robot in ("g1_29dof", "g1_23dof"):
      layout = robot_layout(robot)
      meta = robot_metadata(layout.robot)
      fk = G1Kinematics(meta, meta["body_names"])
      q, bank, cands, rolls = load_recovery_bank(
        DEFAULT_RECOVERY_BANK, fk, fk.joint_names, "cpu"
      )
      self.assertEqual(q.shape[1], 7 + len(fk.joint_names))
      self.assertEqual(bank["joint_pos"].shape, (len(q), len(fk.joint_names)))
      self.assertGreater(len(cands), 0)
      self.assertGreater(len(rolls), 0)


if __name__ == "__main__":
  unittest.main()
