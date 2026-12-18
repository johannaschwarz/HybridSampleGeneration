"""TF-IDG (training-free industrial defect generation) as a full-resolution generator."""

from hybrid_sample_generator.generation.diffusion.tfidg.configuration import Config
from hybrid_sample_generator.generation.diffusion.tfidg.model import TFIDGGenerator

__all__ = ["Config", "TFIDGGenerator"]
