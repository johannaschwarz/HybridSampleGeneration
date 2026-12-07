"""Run one iteration: a small generator study with the frozen VAE and the fixed slots."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from tqdm import tqdm

from examples.mvtec_ad2.data.dataset import MVTecAD2Dataloader
from hybrid_sample_generator import HybridDataGenerator
from hybrid_sample_generator.configuration.root import Configuration
from hybrid_sample_generator.domain.records import SyntheticAnomaly
from hybrid_sample_generator.generation.service import _validate_generated_variant
from hybrid_sample_generator.imaging.masks.transform_generator import TransformGenerator
from hybrid_sample_generator.persistence.identifiers import stable_id, stable_seed
from hybrid_sample_generator.randomness import seeded_random


def prepare_study(config: Configuration, sources, controls, vae_database: Path) -> HybridDataGenerator:
    """Ingest the source photos and controls, extract the real anomalies and load the VAE."""
    if Path(config.study.folder).exists() and any(Path(config.study.folder).iterdir()):
        raise FileExistsError(f"Iteration study folder is not empty: {config.study.folder}")
    generator = HybridDataGenerator(config)
    generator.ingest_dataset(MVTecAD2Dataloader([*sources, *controls]))
    generator.extract_anomalies()
    generator.load_generator(path_to_db_file=vae_database)
    return generator


def generate_slots(generator: HybridDataGenerator, slots: list[dict]) -> list[SyntheticAnomaly]:
    """Generate exactly one variation per slot.

    Same per-variant code path and seeds as GenerationService.generate, but for the
    fixed (real anomaly, variant index) pairs of the slot plan instead of
    variants_per_real_anomaly variations of every real anomaly.
    """
    service = generator._generation_service
    config = generator.config
    dataset = generator.datasets.real_anomalies(
        return_artifacts=("img", "fname", "ori_mask", "real_anomaly_id"), load_to_ram=False, numpy_mode=True)
    samples = {dataset[i]["real_anomaly_id"]: dataset[i] for i in range(len(dataset))}
    missing = sorted({s["real_anomaly_id"] for s in slots} - set(samples))
    if missing:
        raise ValueError(f"Slot anomalies missing after extraction (extraction settings changed?): {missing}")
    generator.repository.clear_synthetic_and_downstream()
    generated = []
    for slot in tqdm(slots, desc="Generating slot variations", unit="variant"):
        sample = samples[slot["real_anomaly_id"]]
        real_id, variant_index = slot["real_anomaly_id"], int(slot["variant_index"])
        seed = stable_seed(config.study.seed, real_id, variant_index)
        target_masks = TransformGenerator.from_config(
            config.augmentation.mask_transforms,
            anomaly_size=config.extraction.anomaly_size,
            background_threshold=config.generation.background_threshold,
            seed=seed,
        )
        with seeded_random(seed):
            image, mask = service._generate_variant(sample, sample["img"], target_masks)
        image, mask = _validate_generated_variant(image, mask, sample["img"])
        synthetic_id = stable_id("synthetic", real_id, variant_index)
        store = generator.artifact_store
        record = SyntheticAnomaly(
            id=synthetic_id,
            real_anomaly_id=real_id,
            variant_index=variant_index,
            image_path=store.save_entity_array("synthetic_anomalies", synthetic_id, "image", np.asarray(image)),
            segmentation_path=store.save_entity_array("synthetic_anomalies", synthetic_id, "segmentation", np.asarray(mask)),
            seed=seed,
        )
        generator.repository.upsert_synthetic_anomaly(record)
        generated.append(record)
    return generated


def place_and_fuse(generator: HybridDataGenerator) -> None:
    generator.plan_hybrid_samples()
    generator.materialize_hybrid_samples()
    generator.postprocess_hybrid_samples()
    generator.config.save_config_file()
