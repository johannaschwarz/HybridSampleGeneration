"""Train the category's VAE once, with the unchanged HSG category configuration.

    python -m examples.mvtec_ad2.llm_loop.train_vae --category vial
Smoke test (1 trial, 2 epochs, separate folder; only to check the loop wiring):
    python -m examples.mvtec_ad2.llm_loop.train_vae --category vial --smoke

Trains on all acquisition variants of the training-partition defects (validation
defects are never used) and writes the study to the category's study folder, the
same place examples/mvtec_ad2/run.py uses.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from examples.mvtec_ad2.data.dataset import MVTecAD2Dataloader
from examples.mvtec_ad2.data.splits import load_or_create_manifest, manifest_samples
from examples.mvtec_ad2.llm_loop.run import SPLIT
from examples.mvtec_ad2.llm_loop.settings import LoopSettings
from examples.mvtec_ad2.settings import OUTPUT_ROOT, category_root
from examples.mvtec_ad2.synthetic_data_generation.hybrid.pipeline import CATEGORIES, category_configuration
from hybrid_sample_generator import HybridDataGenerator


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--category", required=True, choices=CATEGORIES)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--controls", type=int, default=5, help="healthy images ingested (unused by training)")
    args = parser.parse_args(argv)

    settings = LoopSettings(category=args.category)
    manifest = load_or_create_manifest(settings.manifest_path(), category_root(args.category), SPLIT, grouped=True)
    config = category_configuration(args.category)
    if args.smoke:
        config.study.folder = str(Path(OUTPUT_ROOT) / args.category / "llm_loop_smoke_vae")
        config.training.num_trials = 1
        config.training.epochs = 2
    folder = Path(config.study.folder)
    if (folder / f"{config.study.name}.db").exists():
        raise FileExistsError(f"A trained study already exists in {folder}; delete it to retrain.")
    defects = [s for s in manifest_samples(manifest, "train") if s.label != "good"]
    goods = sorted(manifest_samples(manifest, "train", healthy_only=True), key=lambda s: s.sample_id)[:args.controls]
    print(f"{len(defects)} training defect photos, {len(goods)} controls, {config.training.num_trials} trials, "
          f"{config.training.epochs} max epochs -> {folder}", flush=True)
    generator = HybridDataGenerator(config)
    generator.ingest_dataset(MVTecAD2Dataloader([*defects, *goods]))
    generator.extract_anomalies()
    generator.train_generator()
    config.save_config_file()
    print(f"trained VAE study: {folder}", flush=True)


if __name__ == "__main__":
    main()
