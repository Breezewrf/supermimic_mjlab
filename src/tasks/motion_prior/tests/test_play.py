"""Fixed-anchor prediction, interpolation and native MuJoCo joint mapping."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

from src.tasks.motion_prior.config import ModelConfig
from src.tasks.motion_prior.data import MotionDataset
from src.tasks.motion_prior.model import MotionContactMLP
from src.tasks.motion_prior.play import (
  PlaybackScene,
  PredictionWindow,
  interpolate_poses,
)
from src.tasks.motion_prior.prepare import ROOT, prepare
from src.tasks.motion_prior.tests.test_pipeline import fixture_export


class PlaybackTests(unittest.TestCase):
  def test_interpolation_preserves_current_and_future_sample_times(self):
    current = np.array([0, 10])
    future = np.array([[1, 12], [3, 16]])
    output = interpolate_poses(
      current, future, np.array([0.1, 0.2]), np.array([0, 0.05, 0.1, 0.15, 0.2])
    )
    np.testing.assert_allclose(output, [[0, 10], [0.5, 11], [1, 12], [2, 14], [3, 16]])

  def test_fixed_anchor_uses_one_prediction_and_correct_reference_frames(self):
    with tempfile.TemporaryDirectory() as folder:
      root = Path(folder)
      fixture_export(root / "export")
      prepare(root / "export", root / "cache")
      cfg = ModelConfig(hidden=(16,))
      dataset = MotionDataset(root / "cache", cfg)
      model = MotionContactMLP(cfg)
      clip_id = next(i for i, command in enumerate(dataset.commands) if command[0] == 1)
      with patch.object(model, "predict", wraps=model.predict) as predict:
        window = PredictionWindow(model, dataset, clip_id, 30)
        self.assertEqual(predict.call_count, 1)
      self.assertEqual(window.q.shape, (101, 29))
      with np.load(dataset.clips[clip_id]["path"]) as source:
        np.testing.assert_array_equal(window.reference_q, source["joint_pos"][30:131])
        np.testing.assert_array_equal(window.q[0], source["joint_pos"][30])
      np.testing.assert_allclose(
        window.q[5::5], window.prediction["joint_pos"], atol=1e-6
      )
      window.save(root / "window.npz")
      self.assertTrue((root / "window.json").exists())

  def test_scene_joint_order_shared_root_offset_and_contact_markers(self):
    xml = ROOT / "src/assets/robots/g1/g1_29dof_rev_1_0.xml"
    model = mujoco.MjModel.from_xml_path(str(xml))
    names = [
      model.joint(i).name
      for i in range(model.njnt)
      if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE
    ][::-1]
    reference = np.arange(len(names), dtype=float)[None] * 0.01
    prediction = reference + 0.02
    window = SimpleNamespace(
      root=np.array([[0, 0, 0.8, 1, 0, 0, 0]]),
      reference_q=reference,
      q=prediction,
      times=np.array([0]),
      frame=30,
      fps=50,
      contact=np.array([[1, 0]]),
      probability=np.array([[0.25, 0.75]]),
      contact_valid=np.array([[True, False]]),
    )
    scene = PlaybackScene(xml, names)
    scene.update(window, 0)
    np.testing.assert_array_equal(scene.reference.qpos[scene.qadr], reference[0])
    np.testing.assert_array_equal(scene.prediction.qpos[scene.qadr], prediction[0])
    np.testing.assert_allclose(
      scene.prediction.qpos[:3] - scene.reference.qpos[:3], [0, 1.2, 0]
    )
    geoms = mujoco.MjvScene(scene.model, maxgeom=1000)
    scene.decorate(geoms, window, 0)
    self.assertGreater(geoms.ngeom, 4)
    np.testing.assert_allclose(geoms.geoms[geoms.ngeom - 4].rgba, [0, 1, 0.05, 1])
    np.testing.assert_allclose(geoms.geoms[geoms.ngeom - 3].rgba, [0.5, 0.5, 0.5, 1])
    np.testing.assert_allclose(geoms.geoms[geoms.ngeom - 2].rgba, [0.75, 0.25, 0.05, 1])
    overlay = PlaybackScene(xml, names, overlay=True)
    overlay.update(window, 0)
    np.testing.assert_array_equal(
      overlay.reference.qpos[:7], overlay.prediction.qpos[:7]
    )


if __name__ == "__main__":
  unittest.main()
