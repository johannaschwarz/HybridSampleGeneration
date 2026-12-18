"""TF-IDG generator and worker, with a stand-in for TF-IDG's run_inference."""

import contextlib
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import numpy as np

from hybrid_sample_generator.configuration.root import Configuration
from hybrid_sample_generator.generation.diffusion.tfidg.model import CHECKPOINTS
from hybrid_sample_generator.generation.external_process import ExternalProcessError
from hybrid_sample_generator.generation.full_resolution import FullResolutionInputs
from hybrid_sample_generator.generation.registry import get_model_spec
from hybrid_sample_generator.pipeline.hybrid_data_generator import HybridDataGenerator
from tests.pipeline.support import _anomaly_samples, _control_samples

# Copies the reference pixels under the target mask, plus seeded noise, onto the
# target image; refuses an empty target mask. Counts how often it is loaded.
FAKE_RUN_INFERENCE = textwrap.dedent(
    """
    import numpy as np

    with open("loads.txt", "a") as log:
        log.write("loaded\\n")


    class Sampler:
        guidance_eta = 0.08
        guidance_steps = 30


    ddim_sampler = Sampler()
    guidance_scale = 3.5


    def inference_single_image(ref_image, ref_mask, tar_image, tar_mask):
        for image in (ref_image, tar_image):
            assert image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] == 3
        for mask in (ref_mask, tar_mask):
            assert mask.dtype == np.uint8 and set(np.unique(mask)) <= {0, 1}
        if not tar_mask.any():
            raise ValueError("empty target mask")
        result = tar_image.astype(np.float32)
        inside = tar_mask > 0
        noise = np.random.uniform(0, 20, size=(int(inside.sum()), 3))
        result[inside] = np.clip(ref_image[inside] * 0.9 + noise, 0, 255)
        return result, {}
    """
)


def _install(models_dir):
    """A TF-IDG folder whose Python is this interpreter and run_inference a stand-in."""
    folder = Path(models_dir) / "tfidg"
    (folder / ".venv" / "bin").mkdir(parents=True)
    (folder / "checkpoint").mkdir()
    for name in CHECKPOINTS:
        (folder / "checkpoint" / name).touch()
    python = folder / ".venv" / "bin" / "python"
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    (folder / "run_inference.py").write_text(FAKE_RUN_INFERENCE)
    return folder


def _inputs(channels=3, high=255.0):
    rng = np.random.default_rng(0)
    image = rng.uniform(0, high, (channels, 24, 32)).astype(np.float32)
    mask = np.zeros((1, 24, 32), dtype=np.float32)
    mask[:, 8:14, 10:18] = 1
    background = np.broadcast_to(image.mean(axis=(1, 2), keepdims=True), image.shape)
    return FullResolutionInputs(image, mask, background.astype(np.float32), mask.copy())


@contextlib.contextmanager
def _generator():
    with tempfile.TemporaryDirectory() as root:
        folder = _install(root)
        model = get_model_spec("TFIDG_2D").build_training_free({}, external_models_dir=root)
        try:
            yield model, folder
        finally:
            model.close()


class TFIDGGeneratorTests(unittest.TestCase):
    def test_variants_are_painted_by_one_worker_and_follow_the_seed(self):
        with _generator() as (model, folder):
            inputs = _inputs()
            results = []
            for seed in (1, 1, 2):
                np.random.seed(seed)
                image, mask = model.generate({}, mode="posterior", full_resolution=inputs)
                results.append(image)

            self.assertIs(mask, inputs.target_mask)
            self.assertEqual(results[0].shape, inputs.image.shape)
            self.assertEqual(results[0].dtype, np.float32)
            np.testing.assert_array_equal(results[0], results[1])
            self.assertFalse(np.array_equal(results[0], results[2]))
            outside = inputs.target_mask[0] == 0
            np.testing.assert_allclose(
                results[0][:, outside], inputs.background[:, outside], atol=0.5
            )
            self.assertEqual((folder / "loads.txt").read_text(), "loaded\n")
            self.assertEqual(
                {key: model._process.ready_info[key] for key in ("guidance_scale", "guidance_eta", "guidance_steps")},
                {"guidance_scale": 4.5, "guidance_eta": 0.02, "guidance_steps": 30},
            )
            self.assertTrue(
                model._process.env["LD_LIBRARY_PATH"].startswith(str(folder.resolve() / ".libs"))
            )
            exchange = model._exchange
            self.assertEqual(list(exchange.iterdir()), [])

            model.close()
            self.assertIsNone(model._process)
            self.assertFalse(exchange.exists())

    def test_worker_errors_are_reported_and_the_worker_keeps_serving(self):
        with _generator() as (model, folder):
            inputs = _inputs()
            empty = FullResolutionInputs(
                inputs.image, inputs.mask, inputs.background, np.zeros_like(inputs.mask)
            )
            with self.assertRaisesRegex(ExternalProcessError, "empty target mask"):
                model.generate({}, full_resolution=empty)
            image, _mask = model.generate({}, full_resolution=inputs)
            self.assertEqual(image.shape, inputs.image.shape)
            self.assertEqual((folder / "loads.txt").read_text(), "loaded\n")

    def test_inputs_and_output_are_saved_when_asked(self):
        with tempfile.TemporaryDirectory() as root:
            _install(root)
            output_dir = Path(root) / "outputs"
            model = get_model_spec("TFIDG_2D").build_training_free(
                {"output_dir": str(output_dir)}, external_models_dir=root
            )
            try:
                for _ in range(2):
                    model.generate({"real_anomaly_id": "real_1"}, full_resolution=_inputs())
            finally:
                model.close()
            self.assertEqual(sorted(p.name for p in output_dir.iterdir()), ["real_1_00", "real_1_01"])
            folder = output_dir / "real_1_00"
            self.assertEqual(
                sorted(p.name for p in folder.iterdir()),
                ["background.png", "info.json", "reference.png", "target_mask.png", "tfidg_output.png"],
            )
            from PIL import Image

            self.assertEqual(Image.open(folder / "tfidg_output.png").size, (32, 24))
            self.assertIn('"guidance_eta": 0.02', (folder / "info.json").read_text())

    def test_grey_images_in_zero_to_one_keep_channels_and_range(self):
        with _generator() as (model, _folder):
            inputs = _inputs(channels=1, high=1.0)
            image, _mask = model.generate({}, full_resolution=inputs)
            self.assertEqual(image.shape, (1, 24, 32))
            self.assertLessEqual(float(image.max()), 1.0)
            inside = inputs.target_mask[0] > 0
            self.assertGreater(float(np.abs(image[:, inside] - inputs.background[:, inside]).max()), 0.05)

    def test_more_than_three_channels_are_refused(self):
        with _generator() as (model, _folder):
            with self.assertRaisesRegex(ValueError, "grey or RGB"):
                model.generate({}, full_resolution=_inputs(channels=4))

    def test_a_missing_install_names_the_setup_script(self):
        with tempfile.TemporaryDirectory() as root:
            model = get_model_spec("TFIDG_2D").build_training_free({}, external_models_dir=root)
            with self.assertRaisesRegex(FileNotFoundError, "setup.sh"):
                model.generate({}, full_resolution=_inputs())
            model.close()


class TFIDGPipelineTests(unittest.TestCase):
    def test_pipeline_generates_with_tfidg_without_training(self):
        with tempfile.TemporaryDirectory() as root:
            folder = _install(Path(root) / "models")
            config = Configuration("tfidg", study_folder=str(Path(root) / "study"))
            config.extraction.anomaly_size = (1, 8, 8)
            config.model.set_model("TFIDG_2D")
            config.extraction.min_coverage_ratio = 0.0
            config.extraction.roi.fixed_size = (8, 8)
            config.matching.routine = "fixed_from_extraction_control_fusion"
            config.generation.variants_per_real_anomaly = 2
            config.generation.external_models_dir = str(Path(root) / "models")
            pipeline = HybridDataGenerator(config)
            pipeline.ingest_dataset([*_anomaly_samples(), *_control_samples()])
            pipeline.extract_anomalies()
            config.model.parameters.guidance_steps = 12
            model = pipeline.load_generator()

            synthetic = pipeline.generate_synthetic_anomalies()

            self.assertEqual(len(synthetic), 8)
            self.assertIsNone(model._process)
            self.assertEqual(model.config.guidance_steps, 12)
            self.assertEqual((folder / "loads.txt").read_text(), "loaded\n")
            self.assertTrue(pipeline.plan_hybrid_samples())


if __name__ == "__main__":
    unittest.main()
