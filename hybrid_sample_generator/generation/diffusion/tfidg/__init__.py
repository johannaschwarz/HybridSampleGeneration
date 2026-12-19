"""TF-IDG (training-free industrial defect generation) as a generator that needs no training."""

from hybrid_sample_generator.generation.diffusion.tfidg.configuration import Config
from hybrid_sample_generator.generation.diffusion.tfidg.model import TFIDGGenerator

__all__ = ["Config", "TFIDGGenerator"]
