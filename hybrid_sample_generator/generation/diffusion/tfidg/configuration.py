"""Parameters of the TF-IDG generator."""

from __future__ import annotations

from dataclasses import dataclass

from hybrid_sample_generator.configuration.parameters import param
from hybrid_sample_generator.generation.model_settings import SearchSpace


@dataclass
class Config:
    """Sampling settings of TF-IDG; the original code fixes 3.5, 0.08 and 30."""

    guidance_scale: float = param(
        4.5, gt=0.0, doc="Classifier-free guidance scale (paper: 4.5, original code: 3.5).",
    )
    guidance_eta: float = param(
        0.02,
        ge=0.0,
        doc="Strength of the energy guidance that pulls the new defect towards the real one (paper: 0.04, original code: 0.08). Larger values make defects darker and less stable.",
    )
    guidance_steps: int = param(
        30, ge=0, le=50, doc="Number of the 50 sampling steps with energy guidance (Tn).",
    )
    output_dir: str | None = param(
        None,
        doc="Folder for TF-IDG's own inputs and full-size output as PNG images, one subfolder per call; None saves nothing.",
    )


def get_tfidg_configuration(spatial_dims: int) -> Config:
    if spatial_dims != 2:
        raise ValueError("TF-IDG supports 2D images only.")
    return Config()


def get_tfidg_search(parameters: Config, spatial_dims: int) -> SearchSpace:
    """TF-IDG is not trained, so there is nothing to search."""
    return SearchSpace(parameters)
