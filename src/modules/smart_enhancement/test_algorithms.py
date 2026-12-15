"""Tests for the pure-NumPy enhancement algorithms."""

import unittest

import numpy as np

from modules.smart_enhancement import algorithms


class EnhancementAlgorithmTests(unittest.TestCase):
    def setUp(self):
        self.gradient = np.tile(np.arange(256, dtype=np.uint8), (32, 1))

    def assert_preserved(self, source, result):
        self.assertEqual(source.shape, result.shape)
        self.assertEqual(source.dtype, result.dtype)

    def test_brightness_clips_and_preserves_dtype(self):
        source = np.array([[0, 250]], dtype=np.uint8)
        result = algorithms.adjust_brightness(source, 10)
        np.testing.assert_array_equal(result, [[26, 255]])
        self.assert_preserved(source, result)

    def test_contrast_stretch_uses_full_range(self):
        source = np.arange(50, 151, dtype=np.uint8).reshape(1, -1)
        result = algorithms.contrast_stretch(source, 0, 100)
        self.assertEqual(int(result.min()), 0)
        self.assertEqual(int(result.max()), 255)

    def test_contrast_stretch_leaves_flat_image_unchanged(self):
        source = np.full((5, 5), 80, dtype=np.uint8)
        np.testing.assert_array_equal(algorithms.contrast_stretch(source), source)

    def test_gamma_below_one_brightens_midtones(self):
        source = np.array([[0, 64, 255]], dtype=np.uint8)
        result = algorithms.gamma_correction(source, 0.5)
        self.assertGreater(int(result[0, 1]), 64)
        self.assertEqual(int(result[0, 0]), 0)
        self.assertEqual(int(result[0, 2]), 255)

    def test_histogram_equalization_expands_narrow_distribution(self):
        source = np.tile(np.arange(100, 121, dtype=np.uint8), (10, 1))
        result = algorithms.histogram_equalization(source)
        self.assertGreater(np.ptp(result), np.ptp(source))

    def test_histogram_equalization_handles_constant_image(self):
        source = np.full((5, 5), 42, dtype=np.uint8)
        np.testing.assert_array_equal(algorithms.histogram_equalization(source), source)

    def test_median_filter_removes_impulse_noise(self):
        source = np.full((7, 7), 100, dtype=np.uint8)
        source[3, 3] = 255
        result = algorithms.median_denoise(source, 3)
        self.assertEqual(int(result[3, 3]), 100)

    def test_median_filter_rejects_even_size(self):
        with self.assertRaises(ValueError):
            algorithms.median_denoise(self.gradient, 4)

    def test_sharpen_keeps_constant_image_constant(self):
        source = np.full((9, 9), 120, dtype=np.uint8)
        np.testing.assert_array_equal(algorithms.sharpen(source), source)

    def test_rgba_alpha_is_unchanged_for_every_operation(self):
        rgb = np.dstack((self.gradient, self.gradient, self.gradient))
        alpha = np.tile(np.arange(256, dtype=np.uint8), (32, 1))
        source = np.dstack((rgb, alpha))
        operations = [
            algorithms.adjust_brightness,
            algorithms.contrast_stretch,
            algorithms.gamma_correction,
            algorithms.histogram_equalization,
            algorithms.median_denoise,
            algorithms.sharpen,
            algorithms.automatic_enhancement,
        ]
        for operation in operations:
            with self.subTest(operation=operation.__name__):
                result = operation(source)
                np.testing.assert_array_equal(result[..., 3], alpha)
                self.assert_preserved(source, result)

    def test_float_image_stays_in_unit_range(self):
        source = np.linspace(0, 1, 100, dtype=np.float32).reshape(10, 10)
        result = algorithms.sharpen(source, 2.0)
        self.assert_preserved(source, result)
        self.assertGreaterEqual(float(result.min()), 0.0)
        self.assertLessEqual(float(result.max()), 1.0)

    def test_automatic_enhancement_expands_low_contrast_image(self):
        source = np.tile(np.arange(90, 131, dtype=np.uint8), (32, 1))
        result = algorithms.automatic_enhancement(source)
        self.assert_preserved(source, result)
        self.assertGreater(float(result.std()), float(source.std()))

    def test_invalid_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            algorithms.adjust_brightness(np.zeros((2, 3, 4, 5), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
