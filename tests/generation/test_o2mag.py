"""O2MAG generator and worker, with a stand-in for O2MAG's code and Stable Diffusion."""

import contextlib
import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import numpy as np

from hybrid_sample_generator.configuration.root import Configuration
from hybrid_sample_generator.generation.diffusion.o2mag.model import (
    BACKGROUND_PROMPTS,
    NEGATIVE_PROMPT,
    STABLE_DIFFUSION_FILES,
    STABLE_DIFFUSION_FOLDER,
)
from hybrid_sample_generator.generation.external_process import ExternalProcessError
from hybrid_sample_generator.generation.registry import get_model_spec
from hybrid_sample_generator.generation.training_free import TrainingFreeInputs
from hybrid_sample_generator.pipeline.hybrid_data_generator import HybridDataGenerator
from tests.pipeline.support import _anomaly_samples, _control_samples

# Stand-ins for the parts of diffusers and O2MAG's triag package the worker uses.
# The pipeline pastes the reference into the background under the target mask
# and logs its call; the prompt tuning learns a seeded value. Both log how often
# they are built.
FAKE_MODULES = {
    "diffusers.py": """
        class DDIMScheduler:
            def __init__(self, **settings):
                self.settings = settings
        """,
    "triag/__init__.py": "",
    "triag/diffuser_utils.py": """
        import json

        import torch


        class LocalBlend:
            def __init__(self, mask):
                self.mask = mask


        class _VAE:
            def to(self, dtype=None):
                return self


        class _UNet(torch.nn.Linear):
            dtype = torch.float32

            def __init__(self):
                super().__init__(1, 1)


        class McaPipeline_Replace:
            @classmethod
            def from_pretrained(cls, path, scheduler):
                assert scheduler.settings["beta_schedule"] == "scaled_linear"
                with open("loads.txt", "a") as log:
                    log.write("loaded\\n")
                return cls()

            def __init__(self):
                self.vae = _VAE()
                self.tokenizer = object()
                self.unet = _UNet()

            def to(self, device):
                return self

            def enable_vae_slicing(self):
                pass

            def invert(self, image, prompt, guidance_scale, num_inference_steps,
                       return_intermediates):
                assert image.shape == (1, 3, 512, 512) and prompt == ""
                assert "forward" not in self.unet.__dict__, "inversion with attention control"
                return image, [image]

            def __call__(self, prompts, latents, num_inference_steps, guidance_scale,
                         ref_intermediate_latents, lbl, neg_prompt, mask_r, mask_t,
                         opt_embeddings, output_type):
                if not mask_t.any():
                    raise ValueError("empty target mask")
                with open("calls.jsonl", "a") as log:
                    log.write(json.dumps({
                        "prompts": prompts,
                        "negative_prompt": neg_prompt,
                        "steps": num_inference_steps,
                        "embedding": None if opt_embeddings is None else float(opt_embeddings.sum()),
                    }) + "\\n")
                reference = ref_intermediate_latents[0][-1]
                background = ref_intermediate_latents[-1][-1]
                image = background * (1 - lbl.mask) + reference * lbl.mask
                return (image / 2 + 0.5).clamp(0, 1).expand(len(prompts), -1, -1, -1)
        """,
    "triag/mca_utils.py": """
        def regiter_attention_editor_diffusers(model, editor):
            model.unet.forward = lambda *args: None
            model.editor = editor
        """,
    "triag/mca_p2p.py": """
        class McaControlReplace:
            def __init__(self, prompts, tokenizer, replace_idx, **settings):
                assert settings["start_layer"] == 9 and settings["end_layer"] == 16
                assert settings["mask_s"].shape == settings["mask_t"].shape == (512, 512)
                self.settings = settings
        """,
    "triag/ptp_utils.py": """
        import torch


        def get_equalizer(text, word_select, values, tokenizer):
            assert word_select[0] in text.split(" ") and values == (100,)
            return torch.ones(1, 77)
        """,
    "triag/prompt_optimize.py": """
        import torch


        class StableDiffusion(torch.nn.Module):
            def __init__(self, device="cuda", fp16=True, model_path=None):
                super().__init__()
                assert not fp16
                with open("tunings.txt", "a") as log:
                    log.write("tuned\\n")
                self.weight = torch.nn.Parameter(torch.ones(1))
                self.embeddings = {}

            def get_text_embeds(self, prompts, negative_prompts):
                self.embeddings["pos"] = torch.zeros(1, 4)
                self.embeddings["neg"] = torch.zeros(1, 4)

            def get_embedding(self):
                return self.embeddings["pos"].detach().clone()

            def train_step(self, pred_rgb):
                assert pred_rgb.shape == (1, 3, 512, 512)
                target = pred_rgb.float().mean() + torch.rand(1)
                return ((self.embeddings["pos"] - target) ** 2).mean()
        """,
}


def _install(models_dir):
    """An O2MAG folder whose Python is this interpreter and whose O2MAG is a stand-in."""
    folder = Path(models_dir) / "o2mag"
    (folder / ".venv" / "bin").mkdir(parents=True)
    python = folder / ".venv" / "bin" / "python"
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    for name, source in FAKE_MODULES.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(textwrap.dedent(source))
    for name in STABLE_DIFFUSION_FILES:
        path = folder / STABLE_DIFFUSION_FOLDER / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return folder


def _inputs(channels=3, high=255.0, background_type="mean_colour", seed=0):
    rng = np.random.default_rng(seed)
    image = rng.uniform(0, high, (channels, 24, 32)).astype(np.float32)
    mask = np.zeros((1, 24, 32), dtype=np.float32)
    mask[:, 8:14, 10:18] = 1
    background = np.broadcast_to(image.mean(axis=(1, 2), keepdims=True), image.shape)
    return TrainingFreeInputs(
        image, mask, background.astype(np.float32), mask.copy(), background_type
    )


def _calls(folder):
    return [json.loads(line) for line in (folder / "calls.jsonl").read_text().splitlines()]


def _count(folder, name):
    path = folder / name
    return len(path.read_text().splitlines()) if path.exists() else 0


@contextlib.contextmanager
def _generator(**parameters):
    with tempfile.TemporaryDirectory() as root:
        folder = _install(root)
        model = get_model_spec("O2MAG_2D").build_training_free(
            {"tuning_steps": 3, **parameters}, external_models_dir=root
        )
        try:
            yield model, folder
        finally:
            model.close()


class O2MAGPromptTests(unittest.TestCase):
    def test_prompts_name_the_object_and_describe_the_background(self):
        model = get_model_spec("O2MAG_2D").build_training_free(
            {"object_name": "wall plug"}, external_models_dir="/nowhere"
        )
        self.assertEqual(
            model.prompts("mean_colour"),
            [
                "a photo of a defect on a wall plug",
                BACKGROUND_PROMPTS["mean_colour"],
                "a photo of a defect on a wall plug",
            ],
        )
        self.assertEqual(model.prompts("striped")[1], "")
        self.assertEqual(model.prompts(None)[1], "")

    def test_the_cache_file_follows_everything_the_tuning_uses(self):
        spec = get_model_spec("O2MAG_2D")
        model = spec.build_training_free({}, external_models_dir="/models")
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        name = model.embedding_file(image, "a photo of a defect on a object")
        self.assertEqual(name.parent, Path("/models/o2mag/embeddings"))
        self.assertEqual(name, model.embedding_file(image.copy(), "a photo of a defect on a object"))
        changed = image.copy()
        changed[0, 0, 0] = 1
        others = {
            model.embedding_file(changed, "a photo of a defect on a object"),
            model.embedding_file(image, "a photo of a defect on a vial"),
            spec.build_training_free({"tuning_steps": 10}, external_models_dir="/models")
            .embedding_file(image, "a photo of a defect on a object"),
            spec.build_training_free({"tuning_seed": 1}, external_models_dir="/models")
            .embedding_file(image, "a photo of a defect on a object"),
        }
        self.assertEqual(len(others), 4)
        self.assertNotIn(name, others)
        self.assertEqual(
            spec.build_training_free({"num_inference_steps": 20}, external_models_dir="/models")
            .embedding_file(image, "a photo of a defect on a object"),
            name,
        )


def _grow(mask, pixels):
    grown = mask.copy()
    for _ in range(pixels):
        padded = np.pad(grown, 1)
        grown = (
            padded[1:-1, 1:-1] | padded[:-2, 1:-1] | padded[2:, 1:-1]
            | padded[1:-1, :-2] | padded[1:-1, 2:]
        )
    return grown


class O2MAGGeneratorTests(unittest.TestCase):
    def test_variants_reuse_the_worker_and_the_tuned_embedding(self):
        with _generator(object_name="vial") as (model, folder):
            inputs = _inputs()
            first, mask = model.generate({}, mode="posterior", inputs=inputs)
            second, _mask = model.generate({}, inputs=inputs)

            self.assertIs(mask, inputs.target_mask)
            self.assertEqual(first.shape, inputs.image.shape)
            self.assertEqual(first.dtype, np.float32)
            np.testing.assert_array_equal(first, second)
            # Resizing to 512 px and back blurs the mask edge, so compare away from it.
            outside = ~_grow(inputs.target_mask[0] > 0, 2)
            np.testing.assert_allclose(first[:, outside], inputs.background[:, outside], atol=1.0)
            inside = inputs.target_mask[0] > 0
            self.assertGreater(
                float(np.abs(first[:, inside] - inputs.background[:, inside]).max()), 5.0
            )
            self.assertEqual(_count(folder, "loads.txt"), 1)
            self.assertEqual(_count(folder, "tunings.txt"), 1)
            calls = _calls(folder)
            self.assertEqual(
                calls[0]["prompts"],
                [
                    "a photo of a defect on a vial",
                    "a plain, uniform surface",
                    "a photo of a defect on a vial",
                ],
            )
            self.assertEqual(calls[0]["negative_prompt"], NEGATIVE_PROMPT)
            self.assertEqual(calls[0]["steps"], 50)
            self.assertIsNotNone(calls[0]["embedding"])
            self.assertEqual(calls[0]["embedding"], calls[1]["embedding"])
            self.assertEqual(len(list((folder / "embeddings").iterdir())), 1)
            self.assertEqual(model._process.ready_info["tuning_steps"], 3)
            exchange = model._exchange
            self.assertEqual(list(exchange.iterdir()), [])

            model.close()
            self.assertIsNone(model._process)
            self.assertFalse(exchange.exists())

    def test_the_cached_embedding_serves_later_runs(self):
        with tempfile.TemporaryDirectory() as root:
            folder = _install(root)
            embeddings = []
            for _run in range(2):
                model = get_model_spec("O2MAG_2D").build_training_free(
                    {"tuning_steps": 3}, external_models_dir=root
                )
                try:
                    model.generate({}, inputs=_inputs())
                finally:
                    model.close()
                embeddings.append(_calls(folder)[-1]["embedding"])
            self.assertEqual(_count(folder, "loads.txt"), 2)
            self.assertEqual(_count(folder, "tunings.txt"), 1)
            self.assertEqual(embeddings[0], embeddings[1])

    def test_a_new_reference_is_tuned_again_with_the_same_seed(self):
        with _generator() as (model, folder):
            model.generate({}, inputs=_inputs(seed=0))
            model.generate({}, inputs=_inputs(seed=1))
            self.assertEqual(_count(folder, "tunings.txt"), 2)
            self.assertEqual(len(list((folder / "embeddings").iterdir())), 2)

    def test_without_tuning_steps_the_plain_prompt_is_used(self):
        with _generator(tuning_steps=0) as (model, folder):
            model.generate({}, inputs=_inputs())
            self.assertEqual(_count(folder, "tunings.txt"), 0)
            self.assertIsNone(_calls(folder)[0]["embedding"])
            self.assertFalse((folder / "embeddings").exists())

    def test_worker_errors_are_reported_and_the_worker_keeps_serving(self):
        with _generator() as (model, folder):
            inputs = _inputs()
            empty = TrainingFreeInputs(
                inputs.image, inputs.mask, inputs.background, np.zeros_like(inputs.mask),
                "mean_colour",
            )
            with self.assertRaisesRegex(ExternalProcessError, "empty target mask"):
                model.generate({}, inputs=empty)
            image, _mask = model.generate({}, inputs=inputs)
            self.assertEqual(image.shape, inputs.image.shape)
            self.assertEqual(_count(folder, "loads.txt"), 1)

    def test_inputs_output_and_prompts_are_saved_when_asked(self):
        with tempfile.TemporaryDirectory() as root:
            _install(root)
            output_dir = Path(root) / "outputs"
            model = get_model_spec("O2MAG_2D").build_training_free(
                {"output_dir": str(output_dir), "tuning_steps": 3, "object_name": "vial"},
                external_models_dir=root,
            )
            try:
                for _ in range(2):
                    model.generate({"real_anomaly_id": "real_1"}, inputs=_inputs())
            finally:
                model.close()
            self.assertEqual(sorted(p.name for p in output_dir.iterdir()), ["real_1_00", "real_1_01"])
            folder = output_dir / "real_1_00"
            self.assertEqual(
                sorted(p.name for p in folder.iterdir()),
                ["background.png", "info.json", "o2mag_output.png", "reference.png", "target_mask.png"],
            )
            from PIL import Image

            self.assertEqual(Image.open(folder / "o2mag_output.png").size, (32, 24))
            first = json.loads((folder / "info.json").read_text())
            second = json.loads((output_dir / "real_1_01" / "info.json").read_text())
            self.assertEqual(first["prompts"]["output"], "a photo of a defect on a vial")
            self.assertEqual(first["background_type"], "mean_colour")
            self.assertEqual(first["boosted_word"], "defect")
            self.assertEqual(first["embedding_source"], "tuned")
            self.assertEqual(second["embedding_source"], "cache")
            self.assertEqual(first["embedding"], second["embedding"])

    def test_grey_images_in_zero_to_one_keep_channels_and_range(self):
        with _generator() as (model, _folder):
            inputs = _inputs(channels=1, high=1.0)
            image, _mask = model.generate({}, inputs=inputs)
            self.assertEqual(image.shape, (1, 24, 32))
            self.assertLessEqual(float(image.max()), 1.0)
            inside = inputs.target_mask[0] > 0
            self.assertGreater(float(np.abs(image[:, inside] - inputs.background[:, inside]).max()), 0.05)

    def test_more_than_three_channels_are_refused(self):
        with _generator() as (model, _folder):
            with self.assertRaisesRegex(ValueError, "grey or RGB"):
                model.generate({}, inputs=_inputs(channels=4))

    def test_a_missing_install_names_the_setup_script(self):
        with tempfile.TemporaryDirectory() as root:
            model = get_model_spec("O2MAG_2D").build_training_free({}, external_models_dir=root)
            with self.assertRaisesRegex(FileNotFoundError, "setup.sh"):
                model.generate({}, inputs=_inputs())
            model.close()


class O2MAGPipelineTests(unittest.TestCase):
    def test_pipeline_generates_with_o2mag_without_training(self):
        with tempfile.TemporaryDirectory() as root:
            folder = _install(Path(root) / "models")
            config = Configuration("o2mag", study_folder=str(Path(root) / "study"))
            config.extraction.anomaly_size = (1, 8, 8)
            config.model.set_model("O2MAG_2D")
            config.extraction.min_coverage_ratio = 0.0
            config.extraction.roi.fixed_size = (8, 8)
            config.matching.routine = "fixed_from_extraction_control_fusion"
            config.generation.variants_per_real_anomaly = 2
            config.generation.external_models_dir = str(Path(root) / "models")
            pipeline = HybridDataGenerator(config)
            pipeline.ingest_dataset([*_anomaly_samples(), *_control_samples()])
            pipeline.extract_anomalies()
            config.model.parameters.tuning_steps = 2
            config.model.parameters.object_name = "wall plug"
            model = pipeline.load_generator()

            synthetic = pipeline.generate_synthetic_anomalies()

            self.assertEqual(len(synthetic), 8)
            self.assertIsNone(model._process)
            self.assertEqual(model.config.tuning_steps, 2)
            self.assertEqual(_count(folder, "loads.txt"), 1)
            calls = _calls(folder)
            self.assertEqual(len(calls), 8)
            self.assertEqual(calls[0]["prompts"][1], "a plain, uniform surface")
            self.assertEqual(calls[0]["prompts"][2], "a photo of a defect on a wall plug")
            # One tuning per distinct reference; variants reuse the embedding. Two of the
            # four test anomalies are identical squares and share one cached embedding.
            self.assertEqual(_count(folder, "tunings.txt"), 3)
            self.assertEqual(len(list((folder / "embeddings").glob("*.pt"))), 3)
            self.assertTrue(pipeline.plan_hybrid_samples())


if __name__ == "__main__":
    unittest.main()
