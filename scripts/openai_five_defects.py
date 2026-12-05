"""One hybrid per presentation defect with the OpenAI image model instead of the cVAE.

Mirrors ~/annosynth/scripts/vae_five.py: each defect gets its own small study with one healthy
control and the one real anomaly, the pipeline's default hazelnut configuration (extraction,
target masks, matching, classical fusion; harmonization and postprocessing off) and
``variants_per_defect`` variants. Only the generator differs: ``OpenAIImageGenerator``
replaces the trained cVAE (no training, no checkpoint).

Without ``--call-api`` nothing is sent: the API inputs are written and the real defect stands in
for every variant, so the run checks matching and fusion end to end. Those placeholder studies
go to ``<study_dir>_dryrun``. Answers are cached in ``[pipeline] cache_dir`` and reused.

    PYTHONPATH=. .venv/bin/python scripts/openai_five_defects.py                  # dry run
    PYTHONPATH=. .venv/bin/python scripts/openai_five_defects.py --call-api crack_014
"""
from __future__ import annotations

import argparse
import json
import shutil
import tomllib
from pathlib import Path

from examples.mvtec_ad import hazelnut as hz
from examples.mvtec_ad2.data.dataset import MVTecAD2Dataloader, MVTecAD2Sample
from hybrid_sample_generator import HybridDataGenerator
from hybrid_sample_generator.generation.openai_image import OpenAIImageGenerator

DEFAULT_CONFIG = Path(__file__).resolve().parent / "openai_defects" / "config.toml"
DATASET_NAMES = {"mvtec_ad": "MVTec AD", "mvtec_ad2": "MVTec AD 2"}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("defects", nargs="*", help="only these, e.g. crack_014")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--call-api", action="store_true", help="send requests (default: dry run)")
    args = parser.parse_args(argv)

    config_path = args.config.expanduser().resolve()
    settings = tomllib.loads(config_path.read_text())
    pipeline = settings["pipeline"]
    template_path = Path(settings["prompt"]["template"]).expanduser()
    template = (template_path if template_path.is_absolute() else config_path.parent / template_path).read_text()
    study_root = Path(pipeline["study_dir"]).expanduser()
    cache_root = Path(pipeline["cache_dir"]).expanduser()
    if not args.call_api:
        study_root = study_root.with_name(study_root.name + "_dryrun")
        cache_root = cache_root.with_name(cache_root.name + "_dryrun")
    root = hz.DATA_ROOT / hz.CATEGORY

    for label, index, good in pipeline["defects"]:
        name = f"{label}_{index}"
        if args.defects and name not in args.defects:
            continue
        folder = study_root / name
        if folder.exists():
            shutil.rmtree(folder)  # the study only; cached API answers live in cache_dir
        folder.mkdir(parents=True)
        image = root / "test" / label / f"{index}.png"
        control_path = root / "train" / "good" / f"{good}.png"
        control = MVTecAD2Sample(control_path, None, hz._sample_id("train", "good", control_path), "train", "good")
        anomaly = MVTecAD2Sample(image, root / "ground_truth" / label / f"{index}_mask.png",
                                 hz._sample_id("test", label, image), "test", label)

        # Same configuration as the VAE run. The model name stays the cVAE's so the pipeline
        # treats the generator as mask-conditioned (it returns the target mask); it is not used.
        config = hz.create_configuration(folder, num_trials=1, epochs=1)
        config.generation.variants_per_real_anomaly = int(pipeline["variants_per_defect"])
        if config.generation.feedback.enabled:
            raise ValueError("generation.feedback would call the API repeatedly; disable it.")
        config.validate()

        backend = OpenAIImageGenerator(
            settings["api"], template, cache_root / name, call_api=args.call_api,
            prompt_fields={"category": hz.CATEGORY,
                           "dataset": DATASET_NAMES.get(settings["inputs"]["dataset"], settings["inputs"]["dataset"])},
        )
        print(f"[openai-five] {name} on good {good} -> {folder} ({'API' if args.call_api else 'dry run'})", flush=True)
        generator = HybridDataGenerator(config, generator_model=backend)
        backend.bind(generator.repository, generator.artifact_store)
        generator.ingest_dataset(MVTecAD2Dataloader([control, anomaly]))
        generator.extract_anomalies()
        generator.generate_synthetic_anomalies()
        generator.plan_hybrid_samples()
        generator.materialize_hybrid_samples()
        config.save_config_file()
        (folder / "generator.json").write_text(json.dumps({
            "generator": "OpenAIImageGenerator", "call_api": args.call_api,
            "parameters": backend.parameters, "cache_dir": str(cache_root / name),
            "config_file": str(config_path), "note": "configuration.json names the cVAE; it was not used.",
        }, indent=2) + "\n")
        print(f"[openai-five] {name} done", flush=True)


if __name__ == "__main__":
    main()
