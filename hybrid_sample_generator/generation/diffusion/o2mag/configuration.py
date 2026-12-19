"""Parameters of the O2MAG generator."""

from __future__ import annotations

from dataclasses import dataclass

from hybrid_sample_generator.configuration.parameters import param


@dataclass
class Config:
    """Settings of O2MAG; everything else keeps the values of the original code."""

    object_name: str = param(
        "object",
        min_length=1,
        doc="Name of the inspected object in the prompts, for example 'wall plug': 'a photo of a defect on a <object_name>'.",
    )
    num_inference_steps: int = param(
        50, ge=1, doc="Denoising steps of Stable Diffusion (paper and original code: 50).",
    )
    tuning_steps: int = param(
        500,
        ge=0,
        doc="Steps of the prompt-embedding tuning on the real anomaly (paper and original code: 500); 0 uses the plain prompt.",
    )
    tuning_seed: int = param(
        0,
        ge=0,
        doc="Seed of the prompt-embedding tuning; fixed so that the tuned embedding of a real anomaly is reused from the cache.",
    )
    output_dir: str | None = param(
        None,
        doc="Folder for O2MAG's own inputs and output as PNG images, one subfolder per call; None saves nothing.",
    )


def get_o2mag_configuration(spatial_dims: int) -> Config:
    if spatial_dims != 2:
        raise ValueError("O2MAG supports 2D images only.")
    return Config()
