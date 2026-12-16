"""
Unit tests for the Yousef Sameh module's algorithms.

Run them from the src folder:
    python -m unittest modules.yousef_sameh.test_algorithms -v
"""
import unittest

import numpy as np

from modules.yousef_sameh import algorithms as alg


def gradient_image(size=64):
    """Horizontal ramp from 0 to 255, uint8."""
    row = np.linspace(0, 255, size).round().astype(np.uint8)
    return np.tile(row, (size, 1))


class IntensityTests(unittest.TestCase):
    def setUp(self):
        self.gradient = gradient_image()

    def assert_same_layout(self, result, source):
        self.assertEqual(result.dtype, source.dtype)
        self.assertEqual(result.shape, source.shape)

    def test_negative(self):
        result, _ = alg.run(alg.op_negative, self.gradient)
        self.assert_same_layout(result, self.gradient)
        np.testing.assert_array_equal(result, 255 - self.gradient)

    def test_gamma_one_is_identity(self):
        result, _ = alg.run(alg.op_gamma, self.gradient, gamma=1.0)
        np.testing.assert_array_equal(result, self.gradient)

    def test_gamma_below_one_brightens(self):
        result, _ = alg.run(alg.op_gamma, self.gradient, gamma=0.5)
        self.assertTrue(np.all(result >= self.gradient))

    def test_log_maps_brightest_to_255(self):
        result, _ = alg.run(alg.op_log, self.gradient)
        self.assertEqual(result.max(), 255)
        self.assertEqual(result.min(), 0)

    def test_contrast_stretching_uses_full_range(self):
        low_contrast = (self.gradient // 4 + 50).astype(np.uint8)        # values 50..113
        result, _ = alg.run(alg.op_contrast_stretch, low_contrast, new_min=0, new_max=255)
        self.assertEqual((result.min(), result.max()), (0, 255))
        expected = (low_contrast.astype(float) - 50) * 255 / (low_contrast.max() - 50)
        np.testing.assert_allclose(result, expected.round(), atol=1)

    def test_histogram_equalization_spreads_values(self):
        dark = (self.gradient // 8).astype(np.uint8)                     # values 0..31
        result, _ = alg.run(alg.op_hist_eq, dark)
        self.assertEqual(result.max(), 255)
        self.assertGreater(result.std(), dark.std() * 4)

    def test_otsu_splits_two_groups(self):
        image = np.full((40, 40), 40, np.uint8)
        image[:, 20:] = 200
        threshold = alg.otsu_threshold(image / 255.0)
        self.assertTrue(40 <= threshold < 200)
        result, _ = alg.run(alg.op_threshold, image, method="Otsu (automatic)", threshold=128, invert=False)
        np.testing.assert_array_equal(result, np.where(image > threshold, 255, 0))

    def test_manual_threshold_and_invert(self):
        result, _ = alg.run(alg.op_threshold, self.gradient, method="Manual", threshold=128, invert=True)
        np.testing.assert_array_equal(result == 255, self.gradient <= 128)

    def test_bit_planes(self):
        top, _ = alg.run(alg.op_bitplane, self.gradient, bit=7)
        bottom, _ = alg.run(alg.op_bitplane, self.gradient, bit=0)
        np.testing.assert_array_equal(top == 255, self.gradient >= 128)
        np.testing.assert_array_equal(bottom == 255, self.gradient % 2 == 1)


class ColourTests(unittest.TestCase):
    def test_hue_shift_turns_red_into_green(self):
        red = np.zeros((4, 4, 3), np.uint8)
        red[..., 0] = 255
        result, _ = alg.run(alg.op_hsv_adjust, red, hue=120.0, saturation=100.0, brightness=100.0)
        self.assertEqual(result[0, 0].tolist(), [0, 255, 0])

    def test_rgb_adjust_100_percent_is_identity(self):
        image = np.random.default_rng(0).integers(0, 256, (16, 16, 3), dtype=np.uint8)
        result, _ = alg.run(alg.op_rgb_adjust, image, red=100.0, green=100.0, blue=100.0)
        np.testing.assert_array_equal(result, image)

    def test_replace_colour_keeps_alpha(self):
        image = np.zeros((10, 10, 4), np.uint8)
        image[..., 3] = 255
        image[:5, :, :3] = 255                                           # top half white, bottom black
        result, info = alg.run(alg.op_replace_colour, image, from_colour=(0, 0, 0), to_colour=(220, 20, 60),
                               tolerance=60.0, keep_shading=False)
        self.assertEqual(result[9, 0].tolist(), [220, 20, 60, 255])
        self.assertEqual(result[0, 0].tolist(), [255, 255, 255, 255])
        self.assertIn("50", info[0])                                     # 50 pixels changed

    def test_colourize_turns_gray_into_rgb(self):
        gray = np.array([[0, 255]], np.uint8)
        result, _ = alg.run(alg.op_colourize, gray, dark_colour=(25, 25, 112), bright_colour=(255, 215, 0))
        self.assertEqual(result.shape, (1, 2, 3))
        self.assertEqual(result[0, 0].tolist(), [25, 25, 112])
        self.assertEqual(result[0, 1].tolist(), [255, 215, 0])

    def test_intensity_slicing_gives_requested_number_of_colours(self):
        result, _ = alg.run(alg.op_pseudocolour, gradient_image(), colormap="Rainbow", levels=4)
        self.assertEqual(len(np.unique(result.reshape(-1, 3), axis=0)), 4)

    def test_swap_red_and_blue(self):
        image = np.random.default_rng(1).integers(0, 256, (8, 8, 3), dtype=np.uint8)
        result, _ = alg.run(alg.op_channels, image, mode="Swap red and blue")
        np.testing.assert_array_equal(result, image[..., ::-1])


class FilterTests(unittest.TestCase):
    def test_median_removes_salt_and_pepper(self):
        clean = np.full((50, 50), 120, np.uint8)
        noisy, _ = alg.run(alg.op_noise, clean, type="Salt & Pepper", density=10.0, sigma=0.0)
        self.assertGreater(np.count_nonzero(noisy != clean), 100)
        filtered, _ = alg.run(alg.op_median, noisy, size=3)
        self.assertLess(np.count_nonzero(filtered != clean), np.count_nonzero(noisy != clean) / 10)

    def test_mean_filter_keeps_flat_image(self):
        flat = np.full((20, 20), 77, np.uint8)
        result, _ = alg.run(alg.op_mean, flat, size=5)
        np.testing.assert_array_equal(result, flat)

    def test_sobel_finds_vertical_edge(self):
        image = np.zeros((32, 32), np.uint8)
        image[:, 16:] = 255
        result, _ = alg.run(alg.op_edges, image, operator="Sobel", threshold=0.0, sigma=1.5)
        self.assertEqual(result[:, 15:17].min(), 255)                    # edge columns are brightest
        self.assertEqual(result[:, :10].max(), 0)                        # flat area has no edges

    def test_lowpass_with_huge_cutoff_changes_nothing(self):
        image = gradient_image()
        result, _ = alg.run(alg.op_frequency_filter, image, type="Gaussian", band="Low-pass",
                            cutoff=2000.0, order=2)
        self.assertLessEqual(np.abs(result.astype(int) - image).max(), 2)

    def test_erosion_shrinks_and_dilation_grows(self):
        image = np.zeros((21, 21), np.uint8)
        image[8:13, 8:13] = 255                                          # 5x5 white square
        eroded, _ = alg.run(alg.op_morphology, image, morph_op="Erosion", shape="Square", size=3)
        dilated, _ = alg.run(alg.op_morphology, image, morph_op="Dilation", shape="Square", size=3)
        self.assertEqual(np.count_nonzero(eroded), 9)                    # 3x3
        self.assertEqual(np.count_nonzero(dilated), 49)                  # 7x7

    def test_flip_and_scale(self):
        image = gradient_image()
        flipped, _ = alg.run(alg.op_geometric, image, angle=0.0, scale=1.0, interpolation="Bilinear",
                             flip_h=True, flip_v=False)
        np.testing.assert_array_equal(flipped, image[:, ::-1])
        half, _ = alg.run(alg.op_geometric, image, angle=0.0, scale=0.5, interpolation="Bilinear",
                          flip_h=False, flip_v=False)
        self.assertEqual(half.shape, (32, 32))


class CreateImageTests(unittest.TestCase):
    def test_every_shape(self):
        for shape in alg.SHAPES:
            for transparent in (False, True):
                with self.subTest(shape=shape, transparent=transparent):
                    image = alg.create_shape_image(shape, 120, 6, (220, 20, 60), (255, 255, 255), transparent)
                    channels = 4 if transparent and shape != "Gradient" else 3
                    self.assertEqual(image.shape, (120, 120, channels))
                    self.assertEqual(image.dtype, np.uint8)

    def test_heart_is_centred(self):
        image = alg.create_shape_image("Heart", 400, 1, (255, 0, 0), (255, 255, 255), False)
        inside = np.all(image == [255, 0, 0], axis=-1)
        rows, cols = np.flatnonzero(inside.any(1)), np.flatnonzero(inside.any(0))
        self.assertGreater(rows[0], 5)
        self.assertLess(rows[-1], 394)
        self.assertAlmostEqual((cols[0] + cols[-1]) / 2, 199.5, delta=2)

    def test_checkerboard_has_alternating_squares(self):
        image = alg.create_shape_image("Checkerboard", 80, 8, (0, 0, 0), (255, 255, 255), False)
        self.assertEqual(image[5, 5].tolist(), [0, 0, 0])                # first square: shape colour
        self.assertEqual(image[5, 15].tolist(), [255, 255, 255])         # next square: background

    def test_transparent_background(self):
        image = alg.create_shape_image("Circle", 100, 1, (0, 0, 255), (255, 255, 255), True)
        self.assertEqual(image[50, 50, 3], 255)                          # centre of the circle
        self.assertEqual(image[0, 0, 3], 0)                              # corner is see-through


class DataTypeTests(unittest.TestCase):
    def test_run_accepts_the_settings_the_app_sends(self):
        image = gradient_image()
        result, info = alg.run(alg.op_negative, image, operation="Image Negative", chain=False)
        np.testing.assert_array_equal(result, 255 - image)
        self.assertTrue(info)

    def test_every_operation_keeps_dtype_and_alpha(self):
        rgba = np.random.default_rng(2).integers(0, 256, (24, 24, 4), dtype=np.uint8)
        defaults = {
            'gamma': 0.5, 'new_min': 0, 'new_max': 255, 'method': "Otsu (automatic)", 'threshold': 0.0,
            'invert': False, 'bit': 7, 'hue': 90.0, 'saturation': 100.0, 'brightness': 100.0,
            'red': 100.0, 'green': 60.0, 'blue': 60.0, 'from_colour': (0, 0, 0), 'to_colour': (255, 0, 0),
            'tolerance': 60.0, 'keep_shading': True, 'dark_colour': (0, 0, 0), 'bright_colour': (255, 255, 0),
            'colormap': "Jet", 'levels': 0, 'mode': "Sepia", 'size': 3, 'sigma': 1.0, 'kernel': "4-neighbour",
            'strength': 1.0, 'show_laplacian': False, 'amount': 1.5, 'operator': "Sobel", 'type': "Gaussian",
            'band': "Low-pass", 'cutoff': 20.0, 'order': 2, 'morph_op': "Opening", 'shape': "Disk",
            'density': 5.0, 'angle': 0.0, 'scale': 1.0, 'interpolation': "Bilinear", 'flip_h': False,
            'flip_v': False,
        }
        operations = [getattr(alg, name) for name in dir(alg) if name.startswith("op_")]
        self.assertEqual(len(operations), 24)
        for operation in operations:
            with self.subTest(operation=operation.__name__):
                result, _ = alg.run(operation, rgba, **defaults)
                self.assertEqual(result.dtype, np.uint8)
                self.assertEqual(result.shape, rgba.shape)
                np.testing.assert_array_equal(result[..., 3], rgba[..., 3])


if __name__ == "__main__":
    unittest.main()
