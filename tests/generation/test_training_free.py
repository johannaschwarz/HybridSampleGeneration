"""Tests for generators that need no training."""

import contextlib
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from hybrid_sample_generator.configuration.parameters import param
from hybrid_sample_generator.configuration.root import Configuration
from hybrid_sample_generator.fusion.preprocessing import denormalize_anomaly
from hybrid_sample_generator.generation.interfaces import TrainingFreeBackend
from hybrid_sample_generator.generation.model_settings import SearchSpace
from hybrid_sample_generator.generation.registry import (
    MODEL_REGISTRY,
    ModelSpec,
    get_model_spec,
    registered_model_names,
)
from hybrid_sample_generator.generation.service import GenerationService
from hybrid_sample_generator.generation.training_free import TrainingFreeInputs
from hybrid_sample_generator.pipeline.hybrid_data_generator import HybridDataGenerator
from tests.pipeline.support import _anomaly_samples, _control_samples


@dataclass
class StandInConfig:
    noise: float = param(0.01, ge=0.0, doc="Noise added to the painted anomaly.")


class StandInModel:
    """Copies the original pixels under the target mask onto the background."""

    def __init__(self, config, *, external_models_dir):
        self.config = config
        self.external_models_dir = external_models_dir
        self.seeds = []
        self.inputs = []
        self.closed = 0

    def generate(self, sample, *, mode, inputs, **kwargs):
        seed = int(np.random.randint(0, 2**31 - 1))
        self.seeds.append(seed)
        self.inputs.append((sample, inputs, kwargs))
        image = inputs.background.copy()
        inside = inputs.target_mask[0] > 0
        image[:, inside] = inputs.image[:, inside]
        noise = np.random.default_rng(seed).normal(0, self.config.noise, image.shape)
        return (image + noise).astype(image.dtype), inputs.target_mask

    def close(self):
        self.closed += 1


STAND_IN = ModelSpec(
    "StandIn_2D",
    StandInModel,
    StandInConfig,
    lambda spatial_dims: StandInConfig(),
    None,
    2,
    ("img", "fname", "ori_mask"),
    uses_masks=True,
    trainable=False,
)


@contextlib.contextmanager
def registered_stand_in():
    with patch.dict(MODEL_REGISTRY, {STAND_IN.name: STAND_IN}), patch(
        "hybrid_sample_generator.configuration.root.ALLOWED_MODELS",
        [*registered_model_names(), STAND_IN.name],
    ):
        yield


def _config(root, **generation):
    config = Configuration("training-free", study_folder=str(Path(root) / "study"))
    config.extraction.anomaly_size = (1, 8, 8)
    config.model.set_model(STAND_IN.name)
    config.extraction.min_coverage_ratio = 0.0
    config.extraction.roi.fixed_size = (8, 8)
    config.matching.routine = "fixed_from_extraction_control_fusion"
    for name, value in generation.items():
        setattr(config.generation, name, value)
    config.validate()
    return config


def _study(root, **generation):
    config = _config(root, **generation)
    HybridDataGenerator(config).ingest_dataset([*_anomaly_samples(), *_control_samples()])
    HybridDataGenerator(config).extract_anomalies()
    return config


class TrainingFreeRegistryTests(unittest.TestCase):
    def test_models_are_listed_by_whether_they_need_training(self):
        self.assertEqual(registered_model_names(trainable=False), ["TFIDG_2D"])
        self.assertTrue(
            all(get_model_spec(name).trainable for name in registered_model_names(trainable=True))
        )
        with registered_stand_in():
            self.assertEqual(
                registered_model_names(trainable=False), ["TFIDG_2D", STAND_IN.name]
            )
            self.assertNotIn(STAND_IN.name, registered_model_names(trainable=True))

    def test_training_free_models_are_built_from_parameters(self):
        model = STAND_IN.build_training_free({"noise": 0.5}, external_models_dir="models")
        self.assertIsInstance(model, TrainingFreeBackend)
        self.assertEqual(model.config.noise, 0.5)
        self.assertEqual(model.external_models_dir, "models")
        self.assertEqual(STAND_IN.build_training_free(StandInConfig(0.2), external_models_dir="models").config.noise, 0.2)
        with self.assertRaisesRegex(ValueError, "must be trained"):
            get_model_spec("VAE_ResNet_2D").build_training_free({}, external_models_dir="models")

    def test_models_without_a_search_factory_keep_every_parameter_fixed(self):
        search = STAND_IN.build_search_space(StandInConfig())
        self.assertIsInstance(search, SearchSpace)
        self.assertEqual(search.to_dict(), {})
        with registered_stand_in(), tempfile.TemporaryDirectory() as root:
            config = _config(root)
            self.assertEqual(config.model.search.to_dict(), {})


class TrainingFreeServiceTests(unittest.TestCase):
    def test_load_builds_the_model_without_an_optuna_study(self):
        with registered_stand_in(), tempfile.TemporaryDirectory() as root:
            config = _config(root)
            config.model.parameters.noise = 0.3
            service = GenerationService(config, Mock(), Mock(), Mock())
            with patch("hybrid_sample_generator.generation.service.optuna") as optuna:
                model = service.load()
            optuna.load_study.assert_not_called()
            self.assertIs(service.model, model)
            self.assertEqual(model.config.noise, 0.3)

    def test_training_is_refused(self):
        with registered_stand_in(), tempfile.TemporaryDirectory() as root:
            pipeline = HybridDataGenerator(_config(root))
            with patch(
                "hybrid_sample_generator.generation.service.optimize"
            ) as optimize, self.assertRaisesRegex(ValueError, "needs no training"):
                pipeline.train_generator()
            optimize.assert_not_called()

    def test_variants_go_through_the_cutout_of_their_real_anomaly(self):
        with registered_stand_in(), tempfile.TemporaryDirectory() as root:
            config = _study(root, variants_per_real_anomaly=2)
            pipeline = HybridDataGenerator(config)
            model = pipeline.load_generator()

            synthetic = pipeline.generate_synthetic_anomalies()

            self.assertEqual(len(synthetic), 8)
            self.assertEqual(model.closed, 1)
            self.assertEqual(len(set(model.seeds)), 8)
            sample, inputs, kwargs = model.inputs[0]
            self.assertIsInstance(inputs, TrainingFreeInputs)
            self.assertEqual(inputs.image.shape, (1, 8, 8))
            self.assertEqual(inputs.background.shape, (1, 8, 8))
            self.assertEqual(inputs.target_mask.shape, (1, 8, 8))
            self.assertEqual(inputs.background_type, config.generation.background)
            np.testing.assert_array_equal(inputs.mask, sample["ori_mask"])
            self.assertNotIn("target_mask_generator", kwargs)
            store = pipeline.artifact_store
            for record in synthetic:
                real = pipeline.repository.get_real_anomaly(record.real_anomaly_id)
                image = store.load_array(record.image_path)
                mask = store.load_array(record.segmentation_path)
                real_image = store.load_array(real.image_path)
                self.assertEqual(image.shape, real_image.shape)
                self.assertGreater(int(np.count_nonzero(mask)), 0)
                # Outside the mask the variant holds the fill value of the real cutout.
                fill = float(denormalize_anomaly(real_image, real.metadata).min())
                outside = denormalize_anomaly(image, real.metadata)[:, mask[0] == 0]
                self.assertAlmostEqual(float(outside.mean()), fill, delta=0.5)

            planned = pipeline.plan_hybrid_samples()
            self.assertTrue(planned)

    def test_generation_is_reproducible_and_feedback_attempts_differ(self):
        with registered_stand_in(), tempfile.TemporaryDirectory() as root:
            config = _study(root, variants_per_real_anomaly=1)
            config.generation.feedback.enabled = True
            config.generation.feedback.max_attempts = 3
            config.generation.feedback.similarity_threshold = 1.0
            config.generation.feedback.relaxation_interval = 10
            runs = []
            for _ in range(2):
                pipeline = HybridDataGenerator(config)
                model = pipeline.load_generator()
                pipeline.generate_synthetic_anomalies()
                runs.append(model.seeds)
            self.assertEqual(runs[0], runs[1])
            self.assertEqual(len(runs[0]), 12)
            self.assertEqual(len(set(runs[0][:3])), 3)

    def test_model_is_closed_when_generation_fails(self):
        with registered_stand_in(), tempfile.TemporaryDirectory() as root:
            config = _study(root, variants_per_real_anomaly=1)
            model = StandInModel(StandInConfig(), external_models_dir="models")
            model.generate = Mock(side_effect=RuntimeError("worker crashed"))
            pipeline = HybridDataGenerator(config, generator_model=model)
            with self.assertRaisesRegex(RuntimeError, "worker crashed"):
                pipeline.generate_synthetic_anomalies()
            self.assertEqual(model.closed, 1)


if __name__ == "__main__":
    unittest.main()
