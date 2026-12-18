"""TF-IDG as a generator that needs no training and works on full-size images.

TF-IDG (Training-Free Industrial Defect Generation, ICCV 2025) copies a real
defect into another image with a pretrained diffusion model. For each variant
``TFIDGGenerator`` sends TF-IDG

* the original image with the mask of the real anomaly as the reference, and
* the background with the target mask as the image to paint on,

and returns TF-IDG's image with the target mask. The generation service turns
both into the real anomaly's cutout.

TF-IDG needs Python 3.8 and old packages, so it runs in its own interpreter:
``worker.py`` loads the model once and answers one request per variant
(``ExternalProcess``). ``examples/external_models/tfidg/setup.sh`` installs it
into ``<generation.external_models_dir>/tfidg``. The worker runs on the GPUs
that ``CUDA_VISIBLE_DEVICES`` allows for this process.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

from hybrid_sample_generator.generation.diffusion.tfidg.configuration import Config
from hybrid_sample_generator.generation.external_process import ExternalProcess

WORKER_SCRIPT = Path(__file__).with_name("worker.py")
INSTALL_FOLDER = "tfidg"
CHECKPOINTS = ("epoch=1-step=8687.ckpt", "dinov2_vitg14_pretrain.pth")


class TFIDGGenerator:
    """Paints a variant of a real anomaly onto a background with TF-IDG."""

    def __init__(self, config: Config | None = None, *, external_models_dir) -> None:
        self.config = Config() if config is None else config
        self.install_dir = Path(external_models_dir).expanduser().resolve() / INSTALL_FOLDER
        self._process: ExternalProcess | None = None
        self._exchange: Path | None = None
        self._requests = 0
        self._calls: dict[str, int] = {}

    def generate(self, sample, *, mode: str = "posterior", full_resolution, **_kwargs):
        """Return TF-IDG's image (C,H,W, original size) and the target mask."""
        inputs = full_resolution
        scale = _value_scale(inputs.image)
        # The worker seeds TF-IDG with a value drawn from the pipeline's seeded
        # random numbers, so every variant and feedback attempt differs and a
        # run with the same study seed repeats exactly.
        seed = int(np.random.randint(0, 2**31 - 1))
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
        np.savez(request_file, **request)
        try:
            self._worker().request(
                {
                    "command": "generate",
                    "request": str(request_file),
                    "answer": str(answer_file),
                    "seed": seed,
                }
            )
            with np.load(answer_file) as answer:
                output = answer["image"]
            image = _from_rgb(output, inputs.image, scale)
            if self.config.output_dir is not None:
                self._save(sample, request, output, seed)
        finally:
            request_file.unlink(missing_ok=True)
            answer_file.unlink(missing_ok=True)
        return image, inputs.target_mask

    def _save(self, sample, request, output, seed: int) -> None:
        """Write TF-IDG's inputs and full-size output for looking at."""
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
            folder / "tfidg_output.png"
        )
        (folder / "info.json").write_text(
            json.dumps(
                {
                    "real_anomaly_id": real_id,
                    "call": call,
                    "seed": seed,
                    "guidance_scale": self.config.guidance_scale,
                    "guidance_eta": self.config.guidance_eta,
                    "guidance_steps": self.config.guidance_steps,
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
            missing = [
                path
                for path in (
                    python,
                    *(self.install_dir / "checkpoint" / name for name in CHECKPOINTS),
                )
                if not path.exists()
            ]
            if missing:
                raise FileNotFoundError(
                    f"TF-IDG is not installed completely in {self.install_dir}; missing "
                    + ", ".join(str(path) for path in missing)
                    + ". Run examples/external_models/tfidg/setup.sh with the folder "
                    "set in generation.external_models_dir."
                )
            self._process = ExternalProcess(
                [
                    python,
                    WORKER_SCRIPT,
                    "--tfidg-dir",
                    self.install_dir,
                    "--guidance-scale",
                    str(self.config.guidance_scale),
                    "--guidance-eta",
                    str(self.config.guidance_eta),
                    "--guidance-steps",
                    str(self.config.guidance_steps),
                ],
                cwd=self.install_dir,
                env={
                    "PYTHONUNBUFFERED": "1",
                    # setup.sh puts a libcuda.so link here where the system lacks one.
                    "LD_LIBRARY_PATH": os.pathsep.join(
                        filter(None, [str(self.install_dir / ".libs"), os.environ.get("LD_LIBRARY_PATH")])
                    ),
                },
                name="TF-IDG worker",
            )
        return self._process

    def _exchange_folder(self) -> Path:
        if self._exchange is None:
            self._exchange = Path(tempfile.mkdtemp(prefix="tfidg-"))
        return self._exchange


def _value_scale(image) -> float:
    """Factor to 8-bit values: images up to 1 are taken as 0-1, others as 0-255."""
    return 255.0 if float(np.max(image)) <= 1.0 else 1.0


def _to_rgb_uint8(image, scale: float) -> np.ndarray:
    """(C,H,W) with 1 or 3 channels to (H,W,3) uint8, as TF-IDG expects."""
    image = np.asarray(image, dtype=np.float32)
    if image.shape[0] == 1:
        image = np.repeat(image, 3, axis=0)
    elif image.shape[0] != 3:
        raise ValueError(f"TF-IDG needs grey or RGB images, got {image.shape[0]} channels.")
    return np.clip(np.rint(np.moveaxis(image, 0, -1) * scale), 0, 255).astype(np.uint8)


def _from_rgb(rgb, like, scale: float) -> np.ndarray:
    """TF-IDG's (H,W,3) result in the channels, range and dtype of ``like``."""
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
    """(1,H,W) mask to the (H,W) 0/1 mask TF-IDG expects."""
    return (np.asarray(mask)[0] > 0).astype(np.uint8)


__all__ = ["TFIDGGenerator"]
