"""Hybrid generation with O2MAG on MVTec AD 2.

    python -m examples.external_models.o2mag.run --category wallplugs
    python -m examples.external_models.o2mag.run --category wallplugs --defects 1 --variants 1
    python -m examples.external_models.o2mag.run --category vial --object-name "glass vial"

O2MAG needs no training (install it first with
``examples/external_models/o2mag/setup.sh``). It uses the category settings and
the train split of the MVTec AD 2 example, so its variants and hybrids can be
compared with the other generators. The study is written to
``<MVTECAD2_OUTPUT>/<category>/o2mag_generation``.

O2MAG describes the defect in a text prompt, "a photo of a defect on a
<object>". The object name comes from the category (``OBJECT_NAMES``) unless
``--object-name`` sets it.
"""

import argparse
from pathlib import Path

from hybrid_sample_generator import HybridDataGenerator
from hybrid_sample_generator.configuration.root import Configuration

from examples.mvtec_ad2.data.dataset import MVTecAD2Dataloader
from examples.mvtec_ad2.data.splits import load_or_create_manifest, manifest_samples
from examples.mvtec_ad2.run import SPLIT
from examples.mvtec_ad2.settings import OUTPUT_ROOT, category_root, study_folder
from examples.mvtec_ad2.synthetic_data_generation.hybrid.pipeline import (
    CATEGORIES,
    category_configuration,
)

O2MAG = "O2MAG_2D"
STUDY_FOLDER = "o2mag_generation"
# The object in each category's photos, as the prompt names it. Categories that are
# missing here use their folder name with spaces.
OBJECT_NAMES = {
    "fruit_jelly": "fruit jelly",
    "sheet_metal": "sheet metal",
    "wallplugs": "wall plug",
    "walnuts": "walnut",
}


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--category", required=True, choices=CATEGORIES)
    parser.add_argument(
        "--object-name", help="object named in the prompt (default: from the category)"
    )
    parser.add_argument(
        "--variants", type=int, help="variants per real anomaly (default: the category setting)"
    )
    parser.add_argument(
        "--defects", type=int, help="use only the first N defect images, for a quick test"
    )
    parser.add_argument(
        "--external-models-dir", help="folder O2MAG was installed into (default: external_models)"
    )
    return parser.parse_args(argv)


def object_name(category: str) -> str:
    """The object named in the prompt for an MVTec AD 2 category."""
    return OBJECT_NAMES.get(category, category.replace("_", " "))


def o2mag_configuration(
    category, *, object_name_override=None, external_models_dir=None
) -> Configuration:
    """The MVTec AD 2 category's configuration with O2MAG as the generator."""
    config = category_configuration(category)
    config.study.folder = str(OUTPUT_ROOT / category / STUDY_FOLDER)
    config.model.set_model(O2MAG)
    if external_models_dir is not None:
        config.generation.external_models_dir = external_models_dir
    config.model.parameters.object_name = object_name_override or object_name(category)
    # O2MAG's own inputs, prompts and output, next to the study.
    config.model.parameters.output_dir = str(Path(config.study.folder) / "o2mag_outputs")
    return config


def first_defects(samples, defects=None):
    """All healthy samples and only the first ``defects`` annotated ones."""
    if defects is None:
        return list(samples)
    healthy = [sample for sample in samples if sample.mask_path is None]
    annotated = [sample for sample in samples if sample.mask_path is not None]
    return healthy + annotated[:defects]


def main(argv=None):
    args = parse_arguments(argv)
    config = o2mag_configuration(
        args.category,
        object_name_override=args.object_name,
        external_models_dir=args.external_models_dir,
    )
    if args.variants is not None:
        config.generation.variants_per_real_anomaly = args.variants
    config.validate()
    config.save_config_file()

    # The split of the MVTec AD 2 example, so all generators use the same real anomalies.
    manifest = load_or_create_manifest(
        study_folder(args.category) / "split_manifest.json",
        category_root(args.category),
        SPLIT,
        grouped=True,
    )
    samples = first_defects(manifest_samples(manifest, "train"), args.defects)

    generator = HybridDataGenerator(config)
    generator.ingest_dataset(MVTecAD2Dataloader(samples))
    generator.extract_anomalies()
    generator.load_generator()
    generator.generate_synthetic_anomalies()
    generator.plan_hybrid_samples()
    generator.materialize_hybrid_samples()
    generator.postprocess_hybrid_samples()
    return generator


if __name__ == "__main__":
    main()
