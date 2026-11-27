"""Smoke checks for the shared Conv architectures and registration outputs."""

import unittest

import torch

from registration.aerial.models import AffineRegistrationNetwork, RegNet
from registration.mri.models import RegistrationNetwork2D
from registration.mri.models import RegistrationNetwork3D, RegNet3D


class RegistrationModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def check_outputs(self, model, shape, affine_shape, displacement_shape):
        source = torch.rand(shape)
        target = torch.rand(shape)
        model.eval()
        theta, displacement, warped, warped_affine = model(source, target)
        self.assertEqual(tuple(theta.shape), affine_shape)
        self.assertEqual(tuple(displacement.shape), displacement_shape)
        self.assertEqual(tuple(warped.shape), shape)
        self.assertEqual(tuple(warped_affine.shape), shape)
        self.assertTrue(torch.isfinite(warped).all())
        warped.mean().backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters()))

    def test_mri_2d(self):
        self.check_outputs(
            RegistrationNetwork2D((32, 32)), (1, 1, 32, 32),
            (1, 2, 3), (1, 2, 32, 32),
        )

    def test_mri_3d(self):
        self.check_outputs(
            RegistrationNetwork3D((16, 16, 16)), (1, 1, 16, 16, 16),
            (1, 3, 4), (1, 3, 16, 16, 16),
        )

    def test_aerial(self):
        self.check_outputs(
            AffineRegistrationNetwork((32, 32), (16, 16), 1, 1),
            (1, 1, 32, 32), (1, 2, 3), (1, 2, 32, 32),
        )

    def test_mri_experiment_model(self):
        self.check_outputs(
            RegNet3D((16, 16, 16), kan="none", iters=1, fine=1, separate=False),
            (1, 1, 16, 16, 16), (1, 3, 4), (1, 3, 16, 16, 16),
        )

    def test_aerial_experiment_model(self):
        self.check_outputs(
            RegNet((32, 32), kan="none", separate=False),
            (1, 1, 32, 32), (1, 2, 3), (1, 2, 32, 32),
        )


if __name__ == "__main__":
    unittest.main()
