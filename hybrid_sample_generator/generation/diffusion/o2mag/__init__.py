"""O2MAG (one-to-more anomaly generation) as a generator that needs no training."""

from hybrid_sample_generator.generation.diffusion.o2mag.configuration import Config
from hybrid_sample_generator.generation.diffusion.o2mag.model import O2MAGGenerator

__all__ = ["Config", "O2MAGGenerator"]
