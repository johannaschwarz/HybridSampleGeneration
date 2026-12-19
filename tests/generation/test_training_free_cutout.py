"""Tests for the cutout inputs and outputs of training-free generators."""

import unittest
from unittest.mock import patch

import numpy as np

from hybrid_sample_generator.configuration.extraction import ExtractionConfiguration
from hybrid_sample_generator.extraction.extraction import crop_and_center_anomalies
from hybrid_sample_generator.extraction.normalization import apply_normalization
from hybrid_sample_generator.fusion.preprocessing import denormalize_anomaly
from hybrid_sample_generator.generation.training_free import (
    BACKGROUNDS,
    TrainingFreeCutout,
    background_function,
    mean_colour_background,
    _label_mask,
)


def _extraction(**changes):
    config = ExtractionConfiguration()
    config.anomaly_size = (1, 16, 16)
    config.min_coverage_ratio = 0.0
    config.add_background_noise = False
    config.roi.fixed_size = (40, 40)
    for name, value in changes.items():
        setattr(config, name, value)
    return config


def _textured_image(shape=(64, 80)):
    rows, cols = np.mgrid[: shape[0], : shape[1]].astype(np.float32)
    return (40 + rows + 0.5 * cols + 10 * np.sin(rows / 3) * np.cos(cols / 4))[None]


def _sample(config=None, rows=slice(10, 40), cols=slice(10, 30)):
    """Extract one real anomaly and return it as the generation service loads it."""
    config = _extraction() if config is None else config
    image = _textured_image()
    segmentation = np.zeros_like(image, dtype=np.uint8)
    segmentation[:, rows, cols] = 2
    anomalies, rois, masks, roi_masks = crop_and_center_anomalies(
        image, segmentation, config
    )
    (cutout, metadata), mask = anomalies[0], masks[0]
    return {
        "img": cutout,
        "ori_mask": mask,
        "anomaly_meta": metadata,
        "anomaly_roi": rois[0],
        "anomaly_roi_mask": roi_masks[0],
    }, config


class TrainingFreeInputsTests(unittest.TestCase):
    def test_inputs_hold_the_cutout_in_real_pixel_values(self):
        sample, config = _sample()
        cutout = TrainingFreeCutout(sample, config)
        target = np.zeros((16, 16), dtype=np.uint8)
        target[4:12, 4:12] = 1

        inputs = cutout.inputs(target)

        np.testing.assert_allclose(
            inputs.image, denormalize_anomaly(sample["img"], sample["anomaly_meta"]), rtol=1e-5
        )
        self.assertGreater(float(inputs.image.min()), 30.0)
        np.testing.assert_array_equal(inputs.mask, sample["ori_mask"])
        self.assertEqual(inputs.target_mask.shape, (1, 16, 16))
        self.assertEqual(int(inputs.target_mask.sum()), 64)

    def test_background_is_the_mean_colour_around_the_anomaly(self):
        sample, config = _sample()
        roi, roi_mask = sample["anomaly_roi"], sample["anomaly_roi_mask"]
        expected = roi[:, roi_mask[0] == 0].mean()

        background = TrainingFreeCutout(sample, config).inputs(sample["ori_mask"]).background

        self.assertEqual(background.shape, sample["img"].shape)
        np.testing.assert_allclose(background, expected, rtol=1e-5)
        self.assertEqual(
            TrainingFreeCutout(sample, config).inputs(sample["ori_mask"]).background_type,
            "mean_colour",
        )
        self.assertNotAlmostEqual(float(expected), float(roi.mean()), places=2)

    def test_inputs_are_copies(self):
        sample, config = _sample()
        cutout = TrainingFreeCutout(sample, config)
        inputs = cutout.inputs(sample["ori_mask"])
        inputs.background[:] = 0
        inputs.image[:] = 0
        again = cutout.inputs(sample["ori_mask"])
        self.assertNotEqual(float(again.background.mean()), 0.0)
        self.assertNotEqual(float(again.image.mean()), 0.0)

    def test_mean_colour_uses_every_pixel_when_the_region_is_all_anomaly(self):
        roi = np.stack([np.full((4, 4), 2.0), np.full((4, 4), 6.0)])
        background = mean_colour_background(np.zeros((2, 3, 3)), roi, np.ones((1, 4, 4)))
        np.testing.assert_array_equal(background[:, 0, 0], [2.0, 6.0])
        self.assertEqual(background.shape, (2, 3, 3))

    def test_backgrounds_are_chosen_by_name(self):
        sample, config = _sample()
        calls = []

        def striped(cutout, roi_image, roi_mask):
            calls.append((cutout.shape, roi_image.shape, roi_mask.shape))
            return np.zeros_like(cutout)

        with patch.dict(BACKGROUNDS, {"striped": striped}):
            inputs = TrainingFreeCutout(sample, config, background="striped").inputs(
                sample["ori_mask"]
            )
        np.testing.assert_array_equal(inputs.background, 0)
        self.assertEqual(inputs.background_type, "striped")
        self.assertEqual(calls, [((1, 16, 16), (1, 40, 40), (1, 40, 40))])
        self.assertIs(background_function("mean_colour"), mean_colour_background)
        with self.assertRaisesRegex(ValueError, "Unknown background 'striped'"):
            TrainingFreeCutout(sample, config, background="striped")

    def test_the_background_setting_offers_every_registered_background(self):
        from hybrid_sample_generator.configuration.generation import (
            GenerationConfiguration,
        )
        from hybrid_sample_generator.configuration.parameters import describe_class

        setting = describe_class(GenerationConfiguration)["background"]
        self.assertEqual(set(setting["choices"]), set(BACKGROUNDS))
        with self.assertRaisesRegex(ValueError, "background"):
            GenerationConfiguration(background="striped").validate()


class StoredCutoutTests(unittest.TestCase):
    def _painted(self, cutout, value):
        """A model result: ``value`` inside the target mask, grey elsewhere."""
        target = np.zeros((1, 16, 16), dtype=np.uint8)
        target[:, 5:11, 5:11] = 2
        image = np.full(cutout.image.shape, 70.0, dtype=np.float32)
        image[:, target[0] > 0] = value
        return image, target

    def test_outside_the_mask_holds_the_fill_and_fusion_restores_the_pixels(self):
        sample, config = _sample()
        cutout = TrainingFreeCutout(sample, config)
        image, target = self._painted(cutout, 55.0)

        stored, mask = cutout.to_stored_cutout(image, target)

        self.assertEqual(stored.dtype, sample["img"].dtype)
        np.testing.assert_array_equal(mask, target)
        restored = denormalize_anomaly(stored, sample["anomaly_meta"])
        np.testing.assert_allclose(restored[:, target[0] > 0], 55.0, rtol=1e-5)
        real_fill = denormalize_anomaly(sample["img"], sample["anomaly_meta"]).min()
        np.testing.assert_allclose(restored[:, target[0] == 0], real_fill, rtol=1e-5)

    def test_background_noise_reaches_the_fill_even_below_a_dark_anomaly(self):
        sample, config = _sample(_extraction(add_background_noise=True))
        cutout = TrainingFreeCutout(sample, config)
        image, target = self._painted(cutout, cutout.fill - 5.0)

        np.random.seed(0)
        stored, _mask = cutout.to_stored_cutout(image, target)

        restored = denormalize_anomaly(stored, sample["anomaly_meta"])
        outside = restored[:, target[0] == 0]
        self.assertGreater(float(outside.std()), 0.0)
        self.assertAlmostEqual(float(outside.mean()), cutout.fill, delta=0.5)
        np.testing.assert_allclose(restored[:, target[0] > 0], cutout.fill - 5.0, rtol=1e-5)

    def test_median_normalization_is_applied(self):
        sample, config = _sample(_extraction(normalization="zscore_median"))
        cutout = TrainingFreeCutout(sample, config)
        image, target = self._painted(cutout, 60.0)
        stored, _mask = cutout.to_stored_cutout(image, target)
        self.assertEqual(sample["anomaly_meta"]["norm_type"], "zscore_median")
        np.testing.assert_allclose(
            denormalize_anomaly(stored, sample["anomaly_meta"])[:, target[0] > 0], 60.0, rtol=1e-5
        )

    def test_without_normalization_values_stay_as_they_are(self):
        sample, config = _sample(_extraction(normalization=None))
        cutout = TrainingFreeCutout(sample, config)
        np.testing.assert_allclose(cutout.image, sample["img"])
        image, target = self._painted(cutout, 60.0)
        stored, _mask = cutout.to_stored_cutout(image, target)
        np.testing.assert_allclose(stored[:, target[0] > 0], 60.0)

    def test_results_of_the_wrong_shape_are_rejected(self):
        sample, config = _sample()
        cutout = TrainingFreeCutout(sample, config)
        with self.assertRaisesRegex(ValueError, "expected the cutout shape"):
            cutout.to_stored_cutout(np.zeros((1, 32, 32)), np.zeros((1, 32, 32)))
        with self.assertRaisesRegex(ValueError, "expected the cutout shape"):
            cutout.to_stored_cutout(np.zeros((3, 16, 16)), np.zeros((1, 16, 16)))


class HelperTests(unittest.TestCase):
    def test_label_masks_get_one_channel(self):
        self.assertEqual(_label_mask(np.zeros((4, 4))).shape, (1, 4, 4))
        mask = np.zeros((3, 4, 4))
        mask[1, 0, 0] = 2
        np.testing.assert_array_equal(_label_mask(mask)[0, 0, 0], 2)
        with self.assertRaisesRegex(ValueError, "2D mask"):
            _label_mask(np.zeros((1, 1, 4, 4)))

    def test_normalization_inverts_denormalization(self):
        values = np.linspace(-3, 5, 12).reshape(1, 3, 4)
        for metadata in (
            {"norm_type": "zscore", "norm_mean": 2.0, "norm_std": 4.0},
            {"norm_type": "zscore_median", "norm_median": 1.0, "norm_mad": 0.5},
            {"norm_type": None},
        ):
            with self.subTest(metadata=metadata):
                np.testing.assert_allclose(
                    apply_normalization(denormalize_anomaly(values, metadata), metadata),
                    values,
                )
        with self.assertRaisesRegex(ValueError, "Unknown normalization type"):
            apply_normalization(values, {"norm_type": "minmax"})


if __name__ == "__main__":
    unittest.main()
