"""O2MAG as a generator that needs no training.

O2MAG (One-to-More Anomaly Generation, Rao et al. 2026) paints a variant of a
real defect with a pretrained Stable Diffusion 1.5 and attention control. It
denoises three images side by side, in this order:

0. the background the new defect is painted on,
1. the real defect (the reference), and
2. the output, which starts from the background and borrows the reference's
   attention features inside the target mask.

Before that it tunes the text embedding of the output prompt on the reference
(500 steps). ``O2MAGGenerator`` sends O2MAG the cutout of the real anomaly with
its mask, the background with the target mask and the three prompts below, and
returns O2MAG's image with the target mask. The generation service stores both
like the real anomaly's cutout.

O2MAG starts from the inverted background instead of random noise, so the
variants of one real anomaly differ only by their target masks. The tuned
embedding is saved in ``<generation.external_models_dir>/o2mag/embeddings``
under a name derived from everything the tuning depends on, so every study
reuses it and a changed input never picks up a stale file.

O2MAG needs Python 3.10 and its own packages, so it runs in its own interpreter:
``worker.py`` loads Stable Diffusion once and answers one request per variant
(``ExternalProcess``). ``examples/external_models/o2mag/setup.sh`` installs it
into ``<generation.external_models_dir>/o2mag``. The worker runs on the GPUs
that ``CUDA_VISIBLE_DEVICES`` allows for this process.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

from hybrid_sample_generator.generation.diffusion.o2mag.configuration import Config
from hybrid_sample_generator.generation.external_process import ExternalProcess

WORKER_SCRIPT = Path(__file__).with_name("worker.py")
INSTALL_FOLDER = "o2mag"
EMBEDDINGS_FOLDER = "embeddings"
# Stable Diffusion 1.5 as setup.sh downloads it, in the diffusers folder layout.
STABLE_DIFFUSION_FOLDER = Path("checkpoint") / "stable-diffusion-v1-5"
STABLE_DIFFUSION_SOURCE = "stable-diffusion-v1-5/stable-diffusion-v1-5"
STABLE_DIFFUSION_FILES = (
    "model_index.json",
    "unet/diffusion_pytorch_model.safetensors",
    "vae/diffusion_pytorch_model.safetensors",
    "text_encoder/model.safetensors",
)
# Commit of https://github.com/echrao/O2MAG that setup.sh installs.
O2MAG_COMMIT = "ff4d678"
# Fixed in the original code; the worker uses the same value.
TUNING_LEARNING_RATE = 3e-3

# MVTec AD 2 calls every defect "bad", so the prompts name only the object.
# The defect word is the one O2MAG boosts inside the target mask.
DEFECT_WORD = "defect"
DEFECT_PROMPT = "a photo of a defect on a {object_name}"
NEGATIVE_PROMPT = "intact, smooth surface, pristine, flawless, clean, perfect condition"
# Prompt of the background branch for each generation.background. It describes
# what the background shows; a background showing the object itself would use
# "a photo of a {object_name}". Unknown backgrounds get an empty prompt, as the
# original code uses for the inversion.
BACKGROUND_PROMPTS = {
    "mean_colour": "a plain, uniform surface",
}


class O2MAGGenerator:
    """Paints a variant of a real anomaly onto a background with O2MAG."""

    def __init__(self, config: Config | None = None, *, external_models_dir) -> None:
        self.config = Config() if config is None else config
        self.install_dir = Path(external_models_dir).expanduser().resolve() / INSTALL_FOLDER
        self.embeddings_dir = self.install_dir / EMBEDDINGS_FOLDER
        self._process: ExternalProcess | None = None
        self._exchange: Path | None = None
        self._requests = 0
        self._calls: dict[str, int] = {}

    def prompts(self, background_type: str | None) -> list[str]:
        """Prompts of the reference, the background and the output, as O2MAG's authors pass them.

        O2MAG's pipeline runs the background image first and the reference second, but the
        authors' scripts pass the defect prompt first. We keep their order, so results stay
        comparable with the released ones.
        """
        defect = DEFECT_PROMPT.format(object_name=self.config.object_name)
        background = BACKGROUND_PROMPTS.get(background_type, "").format(
            object_name=self.config.object_name
        )
        return [defect, background, defect]

    def embedding_file(self, ref_image: np.ndarray, prompt: str) -> Path:
        """Cache file of the tuned embedding: a hash of everything the tuning uses."""
        fingerprint = hashlib.sha256()
        fingerprint.update(json.dumps(
            {
                "shape": list(ref_image.shape),
                "prompt": prompt,
                "negative_prompt": NEGATIVE_PROMPT,
                "tuning_steps": self.config.tuning_steps,
                "learning_rate": TUNING_LEARNING_RATE,
                "tuning_seed": self.config.tuning_seed,
                "stable_diffusion": STABLE_DIFFUSION_SOURCE,
                "o2mag": O2MAG_COMMIT,
            },
            sort_keys=True,
        ).encode())
        fingerprint.update(np.ascontiguousarray(ref_image, dtype=np.uint8).tobytes())
        return self.embeddings_dir / f"{fingerprint.hexdigest()[:32]}.pt"

    def generate(self, sample, *, mode: str = "posterior", inputs, **_kwargs):
        """Return O2MAG's image (C,H,W, cutout size) and the target mask."""
        scale = _value_scale(inputs.image)
        prompts = self.prompts(inputs.background_type)
        exchange = self._exchange_folder()
        self._requests += 1
        request_file = exchange / f"request_{self._requests}.npz"
        answer_file = exchange / f"answer_{self._requests}.npz"
        request = {
            "ref_image": _to_rgb_uint8(inputs.image, scale),
            "ref_mask": _plane(inputs.mask),
            "tar_image": _to_rgb_uint8(inputs.background, scale),
            "tar_mask": _plane(inputs.target_mask),
        }
        embedding = self.embedding_file(request["ref_image"], prompts[2])
        np.savez(request_file, **request)
        try:
            reply = self._worker().request(
                {
                    "command": "generate",
                    "request": str(request_file),
                    "answer": str(answer_file),
                    "prompts": prompts,
                    "negative_prompt": NEGATIVE_PROMPT,
                    "boost_word": DEFECT_WORD,
                    "embedding": str(embedding),
                }
            )
            with np.load(answer_file) as answer:
                output = answer["image"]
            image = _from_rgb(output, inputs.image, scale)
            if self.config.output_dir is not None:
                self._save(
                    sample,
                    request,
                    output,
                    {
                        "background_type": inputs.background_type,
                        "prompts": dict(zip(("reference", "background", "output"), prompts)),
                        "negative_prompt": NEGATIVE_PROMPT,
                        "boosted_word": DEFECT_WORD,
                        "embedding": embedding.name,
                        "embedding_source": reply.get("embedding_source"),
                    },
                )
        finally:
            request_file.unlink(missing_ok=True)
            answer_file.unlink(missing_ok=True)
        return image, inputs.target_mask

    def _save(self, sample, request, output, info) -> None:
        """Write O2MAG's inputs and output for looking at."""
        real_id = str(sample.get("real_anomaly_id", "variant"))
        call = self._calls.get(real_id, 0)
        self._calls[real_id] = call + 1
        # Without feedback, the n-th call for a real anomaly is its variant n.
        folder = Path(self.config.output_dir).expanduser() / f"{real_id}_{call:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(_outline(request["ref_image"], request["ref_mask"])).save(
            folder / "reference.png"
        )
        Image.fromarray(request["tar_image"]).save(folder / "background.png")
        Image.fromarray(request["tar_mask"] * 255).save(folder / "target_mask.png")
        Image.fromarray(np.clip(np.rint(output), 0, 255).astype(np.uint8)).save(
            folder / "o2mag_output.png"
        )
        (folder / "info.json").write_text(
            json.dumps(
                {
                    "real_anomaly_id": real_id,
                    "call": call,
                    **info,
                    "num_inference_steps": self.config.num_inference_steps,
                    "tuning_steps": self.config.tuning_steps,
                    "tuning_seed": self.config.tuning_seed,
                },
                indent=2,
            )
            + "\n"
        )

    def close(self) -> None:
        """Stop the worker, free the GPU and remove the exchange folder."""
        if self._process is not None:
            self._process.close()
            self._process = None
        if self._exchange is not None:
            shutil.rmtree(self._exchange, ignore_errors=True)
            self._exchange = None

    def _worker(self) -> ExternalProcess:
        if self._process is None:
            python = self.install_dir / ".venv" / "bin" / "python"
            model_path = self.install_dir / STABLE_DIFFUSION_FOLDER
            missing = [
                path
                for path in (
                    python,
                    self.install_dir / "triag",
                    *(model_path / name for name in STABLE_DIFFUSION_FILES),
                )
                if not path.exists()
            ]
            if missing:
                raise FileNotFoundError(
                    f"O2MAG is not installed completely in {self.install_dir}; missing "
                    + ", ".join(str(path) for path in missing)
                    + ". Run examples/external_models/o2mag/setup.sh with the folder "
                    "set in generation.external_models_dir."
                )
            self._process = ExternalProcess(
                [
                    python,
                    WORKER_SCRIPT,
                    "--o2mag-dir",
                    self.install_dir,
                    "--model-path",
                    model_path,
                    "--num-inference-steps",
                    str(self.config.num_inference_steps),
                    "--tuning-steps",
                    str(self.config.tuning_steps),
                    "--tuning-seed",
                    str(self.config.tuning_seed),
                    "--learning-rate",
                    str(TUNING_LEARNING_RATE),
                ],
                cwd=self.install_dir,
                env={
                    "PYTHONUNBUFFERED": "1",
                    # setup.sh puts a libcuda.so link here where the system lacks one.
                    "LD_LIBRARY_PATH": os.pathsep.join(
                        filter(None, [str(self.install_dir / ".libs"), os.environ.get("LD_LIBRARY_PATH")])
                    ),
                },
                name="O2MAG worker",
            )
        return self._process

    def _exchange_folder(self) -> Path:
        if self._exchange is None:
            self._exchange = Path(tempfile.mkdtemp(prefix="o2mag-"))
        return self._exchange


def _value_scale(image) -> float:
    """Factor to 8-bit values: images up to 1 are taken as 0-1, others as 0-255."""
    return 255.0 if float(np.max(image)) <= 1.0 else 1.0


def _to_rgb_uint8(image, scale: float) -> np.ndarray:
    """(C,H,W) with 1 or 3 channels to (H,W,3) uint8, as O2MAG expects."""
    image = np.asarray(image, dtype=np.float32)
    if image.shape[0] == 1:
        image = np.repeat(image, 3, axis=0)
    elif image.shape[0] != 3:
        raise ValueError(f"O2MAG needs grey or RGB images, got {image.shape[0]} channels.")
    return np.clip(np.rint(np.moveaxis(image, 0, -1) * scale), 0, 255).astype(np.uint8)


def _from_rgb(rgb, like, scale: float) -> np.ndarray:
    """O2MAG's (H,W,3) result in the channels, range and dtype of ``like``."""
    image = np.moveaxis(np.asarray(rgb, dtype=np.float32), -1, 0) / scale
    if np.asarray(like).shape[0] == 1:
        image = image.mean(axis=0, keepdims=True)
    return image.astype(np.asarray(like).dtype)


def _outline(rgb, mask) -> np.ndarray:
    """``rgb`` with the border of ``mask`` drawn in red."""
    inside = mask > 0
    border = inside & ~binary_erosion(inside, iterations=2)
    marked = rgb.copy()
    marked[border] = (255, 0, 0)
    return marked


def _plane(mask) -> np.ndarray:
    """(1,H,W) mask to the (H,W) 0/1 mask O2MAG expects."""
    return (np.asarray(mask)[0] > 0).astype(np.uint8)


__all__ = ["O2MAGGenerator"]
