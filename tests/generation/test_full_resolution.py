"""Tests for converting between real anomaly cutouts and original-size images."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from hybrid_sample_generator.configuration.extraction import ExtractionConfiguration
from hybrid_sample_generator.extraction.extraction import crop_and_center_anomalies
from hybrid_sample_generator.extraction.normalization import apply_normalization
from hybrid_sample_generator.fusion.preprocessing import denormalize_anomaly
from hybrid_sample_generator.generation.full_resolution import (
    BACKGROUNDS,
    CutoutFrame,
    FullResolutionSource,
    background_function,
    mean_colour_background,
    _component_mask,
    _label_mask,
    _resize,
)


def _extraction(size=16, **changes):
    config = ExtractionConfiguration()
    config.anomaly_size = (1, size, size)
    config.min_coverage_ratio = 0.0
    config.add_background_noise = False
    for name, value in changes.items():
        setattr(config, name, value)
    return config


def _textured_image(shape=(64, 80)):
    rows, cols = np.mgrid[: shape[0], : shape[1]].astype(np.float32)
    return (40 + rows + 0.5 * cols + 10 * np.sin(rows / 3) * np.cos(cols / 4))[None]


def _iou(first, second):
    first, second = np.asarray(first) > 0, np.asarray(second) > 0
    return np.logical_and(first, second).sum() / np.logical_or(first, second).sum()


class CutoutRoundTripTests(unittest.TestCase):
    """Converting the original image itself must give back the real cutout."""

    def _check_round_trip(self, region, *, size=16, **changes):
        image = _textured_image()
        segmentation = np.zeros_like(image, dtype=np.uint8)
        segmentation[(slice(None), *region)] = 1
        config = _extraction(size, **changes)
        anomalies, _rois, masks, _roi_masks = crop_and_center_anomalies(
            image, segmentation, config
        )
        (cutout, metadata), mask = anomalies[0], masks[0]

        source = FullResolutionSource(image, segmentation, cutout, mask, metadata, config)
        self.assertGreater(_iou(source.to_full_size(mask), segmentation), 0.8)
        np.testing.assert_array_equal(source.mask, segmentation)

        converted, converted_mask = source.to_cutout(image, source.mask)
        self.assertEqual(converted.shape, cutout.shape)
        self.assertEqual(converted_mask.shape, mask.shape)
        np.testing.assert_array_equal(converted_mask, mask)
        difference = np.abs(
            denormalize_anomaly(converted, metadata) - denormalize_anomaly(cutout, metadata)
        )
        # Identical up to interpolation rounding (the image spans about 110 values).
        self.assertLess(float(difference.max()), 0.5)
        return source

    def test_large_anomaly_is_downscaled_like_extraction(self):
        source = self._check_round_trip((slice(10, 50), slice(20, 40)))
        # 16 cutout pixels cover the 40 rows; columns use the same scale.
        self.assertEqual(source.frame.size[0], 40)
        self.assertAlmostEqual(source.frame.size[1], 40, delta=2)

    def test_small_anomaly_keeps_its_scale(self):
        source = self._check_round_trip((slice(20, 26), slice(30, 37)))
        self.assertEqual(source.frame.size, (16, 16))

    def test_anomaly_at_the_border_keeps_its_frame_partly_outside(self):
        source = self._check_round_trip((slice(0, 5), slice(74, 80)))
        self.assertLess(source.frame.origin[0], 0)
        self.assertGreater(source.frame.origin[1] + source.frame.size[1], 80)

    def test_stretched_cutouts_use_one_scale_per_axis(self):
        source = self._check_round_trip(
            (slice(5, 45), slice(30, 50)), preserve_aspect_ratio=False
        )
        self.assertEqual(source.frame.size[0], 40)
        self.assertAlmostEqual(source.frame.size[1], 20, delta=2)

    def test_median_normalization_and_background_noise_are_applied(self):
        image = _textured_image()
        segmentation = np.zeros_like(image, dtype=np.uint8)
        segmentation[:, 10:40, 10:30] = 2
        config = _extraction(16, normalization="zscore_median", add_background_noise=True)
        anomalies, _rois, masks, _roi_masks = crop_and_center_anomalies(
            image, segmentation, config
        )
        (cutout, metadata), mask = anomalies[0], masks[0]
        source = FullResolutionSource(image, segmentation, cutout, mask, metadata, config)
        converted, converted_mask = source.to_cutout(image, source.mask)
        self.assertEqual(set(np.unique(converted_mask)), {0, 2})
        background = denormalize_anomaly(converted, metadata)[:, converted_mask[0] == 0]
        real_background = denormalize_anomaly(cutout, metadata)[:, mask[0] == 0]
        self.assertAlmostEqual(float(background.mean()), float(real_background.mean()), delta=1.0)
        self.assertGreater(float(background.std()), 0.0)


class FullResolutionSourceTests(unittest.TestCase):
    def _source(self, segmentation=None, **changes):
        image = _textured_image()
        if segmentation is None:
            segmentation = np.zeros_like(image, dtype=np.uint8)
            segmentation[:, 10:30, 10:30] = 1
            segmentation[:, 40:60, 50:70] = 1
        config = _extraction(16, **changes)
        anomalies, _rois, masks, _roi_masks = crop_and_center_anomalies(
            image, segmentation, config
        )
        (cutout, metadata), mask = anomalies[-1], masks[-1]
        return FullResolutionSource(image, segmentation, cutout, mask, metadata, config), image

    def test_inputs_hold_a_mean_colour_background_and_the_target_at_the_anomaly(self):
        source, image = self._source()
        target = np.zeros((1, 16, 16), dtype=np.uint8)
        target[:, 4:12, 4:12] = 1

        inputs = source.inputs(target)

        self.assertEqual(inputs.background.shape, image.shape)
        np.testing.assert_allclose(inputs.background, image.mean())
        np.testing.assert_array_equal(inputs.image, image)
        rows, cols = np.nonzero(inputs.target_mask[0])
        self.assertTrue(40 <= rows.mean() <= 60 and 50 <= cols.mean() <= 70)
        inputs.background[:] = 0
        self.assertNotEqual(float(source.inputs(target).background.mean()), 0.0)

    def test_backgrounds_are_chosen_by_name(self):
        image = _textured_image()
        segmentation = np.zeros_like(image, dtype=np.uint8)
        segmentation[:, 10:30, 10:30] = 1
        config = _extraction(16)
        anomalies, _rois, masks, _roi_masks = crop_and_center_anomalies(
            image, segmentation, config
        )
        (cutout, metadata), mask = anomalies[0], masks[0]
        calls = []

        def striped(image, mask, frame):
            calls.append((image.shape, int(mask.sum()), frame))
            return np.zeros_like(image)

        with patch.dict(BACKGROUNDS, {"striped": striped}):
            source = FullResolutionSource(
                image, segmentation, cutout, mask, metadata, config, background="striped"
            )
            inputs = source.inputs(mask)
        np.testing.assert_array_equal(inputs.background, 0)
        self.assertEqual(calls, [((1, 64, 80), 400, source.frame)])
        self.assertIs(background_function("mean_colour"), mean_colour_background)
        with self.assertRaisesRegex(ValueError, "Unknown background 'striped'"):
            FullResolutionSource(
                image, segmentation, cutout, mask, metadata, config, background="striped"
            )

    def test_the_background_setting_offers_every_registered_background(self):
        from hybrid_sample_generator.configuration.generation import (
            GenerationConfiguration,
        )
        from hybrid_sample_generator.configuration.parameters import describe_class

        setting = describe_class(GenerationConfiguration)["background"]
        self.assertEqual(set(setting["choices"]), set(BACKGROUNDS))
        configuration = GenerationConfiguration(background="striped")
        with self.assertRaisesRegex(ValueError, "background"):
            configuration.validate()

    def test_mask_holds_only_the_component_of_the_real_anomaly(self):
        source, _image = self._source()
        self.assertEqual(int(source.mask[:, :35].sum()), 0)
        self.assertEqual(int(source.mask[:, 40:60, 50:70].sum()), 400)

    def test_joined_components_keep_the_whole_segmentation(self):
        segmentation = np.zeros((1, 64, 80), dtype=np.uint8)
        segmentation[:, 10:20, 10:20] = 1
        segmentation[:, 40:50, 50:60] = 1
        source, _image = self._source(segmentation, separate_components=False)
        np.testing.assert_array_equal(source.mask, segmentation)

    def test_unmatched_components_fall_back_to_the_cutout_mask(self):
        guide = np.zeros((1, 8, 8), dtype=np.uint8)
        guide[:, 2:4, 2:4] = 1
        segmentation = np.zeros((1, 8, 8), dtype=np.uint8)
        segmentation[:, 6:, 6:] = 1
        np.testing.assert_array_equal(
            _component_mask(segmentation, guide, separate_components=True), guide
        )

    def test_results_of_the_wrong_shape_are_rejected(self):
        source, image = self._source()
        with self.assertRaisesRegex(ValueError, "expected the original shape"):
            source.to_cutout(image[:, :10], source.mask)

    def test_only_2d_images_are_supported(self):
        with self.assertRaisesRegex(ValueError, "2D images"):
            FullResolutionSource(
                np.zeros((1, 4, 4, 4)), np.zeros((1, 4, 4, 4)), np.zeros((1, 2, 2)),
                np.zeros((1, 2, 2)),
                {"centroid_voxel": (1, 1, 1), "scale_factor": 1.0},
                _extraction(2),
            )

    def test_load_reads_the_original_of_a_real_anomaly(self):
        image = _textured_image()
        segmentation = np.zeros_like(image, dtype=np.uint8)
        segmentation[:, 10:30, 10:30] = 1
        config = _extraction(16)
        anomalies, _rois, masks, _roi_masks = crop_and_center_anomalies(
            image, segmentation, config
        )
        real = SimpleNamespace(
            id="real", original_sample_id="original", metadata=anomalies[0][1]
        )
        repository = Mock()
        repository.get_original_sample.return_value = SimpleNamespace(
            id="original", image_path="image", segmentation_path="segmentation"
        )
        store = Mock()
        store.load_array.side_effect = {"image": image, "segmentation": segmentation}.get

        source = FullResolutionSource.load(
            real, anomalies[0][0], masks[0], repository, store, config
        )

        repository.get_original_sample.assert_called_once_with("original")
        np.testing.assert_array_equal(source.image, image)

        repository.get_original_sample.return_value = SimpleNamespace(
            id="original", image_path="image", segmentation_path=None
        )
        with self.assertRaisesRegex(ValueError, "has no segmentation"):
            FullResolutionSource.load(
                real, anomalies[0][0], masks[0], repository, store, config
            )


class CutoutFrameTests(unittest.TestCase):
    def test_frame_is_rebuilt_from_scalar_or_per_axis_scale(self):
        frame = CutoutFrame.from_metadata(
            {"centroid_voxel": (20, 30), "scale_factor": 0.5}, (1, 16, 16)
        )
        self.assertEqual(frame.size, (32, 32))
        self.assertEqual(frame.origin, (5, 15))
        frame = CutoutFrame.from_metadata(
            {"centroid_voxel": (20, 30), "scale_factor": (0.5, 1.0)}, (16, 16)
        )
        self.assertEqual(frame.size, (32, 16))

    def test_cut_and_paste_fill_what_lies_outside_the_image(self):
        frame = CutoutFrame(origin=(-2, 6), size=(4, 4))
        array = np.arange(64, dtype=np.float32).reshape(1, 8, 8)
        region = frame.cut(array, fill=-1)
        np.testing.assert_array_equal(region[0, :2], -1)
        np.testing.assert_array_equal(region[0, 2:, :2], array[0, :2, 6:])
        np.testing.assert_array_equal(region[0, 2:, 2:], -1)
        pasted = frame.paste(region, (8, 8), fill=0)
        np.testing.assert_array_equal(pasted[0, :2, 6:], array[0, :2, 6:])
        self.assertEqual(int(np.count_nonzero(pasted)), 4)

    def test_frames_without_overlap_give_only_fill(self):
        frame = CutoutFrame(origin=(10, 10), size=(2, 2))
        np.testing.assert_array_equal(frame.cut(np.ones((1, 4, 4)), fill=0), 0)
        np.testing.assert_array_equal(frame.paste(np.ones((1, 2, 2)), (4, 4), fill=0), 0)


class HelperTests(unittest.TestCase):
    def test_label_masks_get_one_channel(self):
        self.assertEqual(_label_mask(np.zeros((4, 4))).shape, (1, 4, 4))
        mask = np.zeros((3, 4, 4))
        mask[1, 0, 0] = 2
        np.testing.assert_array_equal(_label_mask(mask)[0, 0, 0], 2)
        with self.assertRaisesRegex(ValueError, "2D mask"):
            _label_mask(np.zeros((1, 1, 4, 4)))

    def test_resize_hits_the_exact_shape(self):
        array = np.random.default_rng(0).random((2, 7, 9)).astype(np.float32)
        for shape in ((3, 5), (13, 4), (7, 9)):
            with self.subTest(shape=shape):
                self.assertEqual(_resize(array, shape, order=1).shape, (2, *shape))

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
