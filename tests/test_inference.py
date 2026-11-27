"""Inference checks using synthetic images and generated checkpoints."""

import tempfile
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

import run
from registration.mri.data import prepare_mri_2d, prepare_mri_3d


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_aerial_registration_with_training_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            moving, fixed = root / "moving.png", root / "fixed.png"
            Image.fromarray(np.random.default_rng(1).integers(0, 256, (32, 40), dtype=np.uint8)).save(moving)
            Image.fromarray(np.random.default_rng(2).integers(0, 256, (32, 40), dtype=np.uint8)).save(fixed)
            weights, output = root / "weights.pth", root / "registered.png"

            model, _, _ = run.build_model("aerial-conv", weights, None)
            torch.save({"model": model.state_dict(), "epoch": 0}, weights)
            run.main([
                "--pipeline", "aerial-conv", "--moving", str(moving),
                "--fixed", str(fixed), "--weights", str(weights),
                "--output", str(output), "--device", "cpu",
            ])

            with Image.open(output) as image:
                self.assertEqual(image.size, (40, 32))
                self.assertEqual(image.mode, "L")

    def test_raw_state_dict_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / "weights.pth"
            model, _, _ = run.build_model("mri-2d-conv", weights, None)
            torch.save(model.state_dict(), weights)
            loaded, _, _ = run.build_model("mri-2d-conv", weights, None)
            run.load_weights(loaded, weights, torch.device("cpu"))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), loaded.state_dict().values())))

    def test_aerial_experiment_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            moving, fixed = root / "moving.png", root / "fixed.png"
            pixels = np.random.default_rng(6).integers(0, 256, (32, 40), dtype=np.uint8)
            Image.fromarray(pixels).save(moving)
            Image.fromarray(pixels).save(fixed)
            weights, output = root / "weights.pth", root / "experiment.png"
            model, _, _ = run.build_model("aerial-experiment", weights, "conv_sep")
            torch.save(model.state_dict(), weights)
            run.main([
                "--pipeline", "aerial-experiment", "--config", "conv_sep",
                "--moving", str(moving), "--fixed", str(fixed),
                "--weights", str(weights), "--output", str(output),
                "--device", "cpu",
            ])
            with Image.open(output) as image:
                self.assertEqual(image.size, (40, 32))

    def test_mri_preprocessing_shapes(self):
        rng = np.random.default_rng(3)
        slice_2d, mask_2d = prepare_mri_2d(rng.random((20, 24)), (16, 16))
        volume_3d, mask_3d = prepare_mri_3d(rng.random((12, 14, 16)), (8, 8, 8))
        self.assertEqual(tuple(slice_2d.shape), (1, 16, 16))
        self.assertEqual(tuple(mask_2d.shape), (1, 16, 16))
        self.assertEqual(tuple(volume_3d.shape), (1, 8, 8, 8))
        self.assertEqual(tuple(mask_3d.shape), (1, 8, 8, 8))

    def test_mri_3d_uses_fixed_grid_for_nifti_output(self):
        moving = np.random.default_rng(4).random((12, 14, 16))
        fixed = np.random.default_rng(5).random((10, 11, 12))
        saved = {}

        class FakeImage:
            def __init__(self, data, affine, header=None):
                self.dataobj = data
                self.shape = data.shape
                self.affine = affine
                self.header = header or self

            def copy(self):
                return self

        images = {
            "moving.nii.gz": FakeImage(moving, np.eye(4)),
            "fixed.nii.gz": FakeImage(fixed, np.diag([2, 2, 2, 1])),
        }
        nibabel = types.ModuleType("nibabel")
        nibabel.load = lambda path: images[path]
        nibabel.Nifti1Image = FakeImage
        nibabel.save = lambda image, path: saved.update(image=image, path=path)
        with patch.dict(sys.modules, {"nibabel": nibabel}):
            source, target, native_size, reference = run.load_mri_pair(
                Path("moving.nii.gz"), Path("fixed.nii.gz"), (8, 8, 8),
            )
            self.assertEqual(tuple(source.shape), (1, 1, 8, 8, 8))
            self.assertEqual(tuple(target.shape), (1, 1, 8, 8, 8))
            run.save_result(source, native_size, reference, Path("registered.nii.gz"), "mri-3d-conv")
        self.assertEqual(saved["image"].shape, fixed.shape)
        np.testing.assert_array_equal(saved["image"].affine, images["fixed.nii.gz"].affine)


if __name__ == "__main__":
    unittest.main()
