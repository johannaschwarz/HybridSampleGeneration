"""Hybrid generation with TF-IDG or the cVAE, on MVTec AD 2 or MVTec AD.

    python -m examples.external_models.tfidg.run --dataset mvtec_ad2 --category vial
    python -m examples.external_models.tfidg.run --dataset mvtec_ad2 --category vial \\
        --model cVAE_ConvNeXt_2D
    python -m examples.external_models.tfidg.run --dataset mvtec_ad --category hazelnut \\
        --data-root /path/to/mvtec_ad --defects 1 --variants 1

Both models see the same data, so their variants and hybrids can be compared.
TF-IDG needs no training (install it first with
``examples/external_models/tfidg/setup.sh``); the cVAE is trained with the
training settings of the category.

MVTec AD 2 uses the category settings and the train split of the MVTec AD 2
example; the study is written to ``<MVTECAD2_OUTPUT>/<category>/<model>_generation``.

MVTec AD uses the MVTec AD 2 defaults with 128-pixel RGB cutouts. Every
annotated test defect is a real anomaly; the first ``--controls`` healthy train
images receive the hybrids. The study is written to ``--output``.
"""

import argparse
import os
import re
from pathlib import Path

from hybrid_sample_generator import HybridDataGenerator
from hybrid_sample_generator.configuration.root import Configuration

from examples.common.image_io import IMAGE_EXTENSIONS
from examples.mvtec_ad2.data.dataset import MVTecAD2Dataloader, MVTecAD2Sample
from examples.mvtec_ad2.data.splits import load_or_create_manifest, manifest_samples
from examples.mvtec_ad2.run import SPLIT
from examples.mvtec_ad2.settings import OUTPUT_ROOT, category_root, study_folder
from examples.mvtec_ad2.synthetic_data_generation.hybrid.configuration import (
    apply_generator_defaults,
)
from examples.mvtec_ad2.synthetic_data_generation.hybrid.pipeline import (
    category_configuration,
)

MVTEC_AD_ROOT = os.environ.get("MVTEC_AD_ROOT")
MVTEC_AD_ANOMALY_SIZE = (3, 128, 128)
CVAE = "cVAE_ConvNeXt_2D"
TFIDG = "TFIDG_2D"
STUDY_FOLDERS = {TFIDG: "tfidg_generation", CVAE: "cvae_generation"}


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", required=True, choices=("mvtec_ad2", "mvtec_ad"))
    parser.add_argument("--category", required=True, help="for example vial or hazelnut")
    parser.add_argument("--model", default=TFIDG, choices=tuple(STUDY_FOLDERS))
    parser.add_argument(
        "--variants", type=int, help="variants per real anomaly (default: 5, as for MVTec AD 2)"
    )
    parser.add_argument(
        "--defects", type=int, help="use only the first N defect images, for a quick test"
    )
    parser.add_argument(
        "--external-models-dir", help="folder TF-IDG was installed into (default: external_models)"
    )
    mvtec_ad = parser.add_argument_group("MVTec AD")
    mvtec_ad.add_argument(
        "--data-root",
        type=Path,
        default=MVTEC_AD_ROOT,
        help="folder with the MVTec AD categories (default: $MVTEC_AD_ROOT)",
    )
    mvtec_ad.add_argument(
        "--output",
        type=Path,
        help="study folder (default: results/mvtec_ad/<category>/<model>_generation)",
    )
    mvtec_ad.add_argument(
        "--controls", type=int, default=1, help="healthy train images that receive hybrids"
    )
    return parser.parse_args(argv)


def mvtec_ad2_configuration(category, model=TFIDG) -> Configuration:
    """The MVTec AD 2 category's generator configuration."""
    config = category_configuration(category)
    config.study.folder = str(OUTPUT_ROOT / category / STUDY_FOLDERS[model])
    return config


def mvtec_ad_configuration(category, study_folder) -> Configuration:
    """MVTec AD 2 defaults for one MVTec AD category."""
    config = Configuration(f"mvtecad_{category}", study_folder=str(study_folder))
    config.extraction.anomaly_size = MVTEC_AD_ANOMALY_SIZE
    config.model.set_model(CVAE)
    apply_generator_defaults(config)
    config.extraction.roi.min_size = (1, 128, 128)
    return config


def use_tfidg(config, *, external_models_dir=None) -> Configuration:
    """Replace the configured model with TF-IDG."""
    config.model.set_model(TFIDG)
    if external_models_dir is not None:
        config.generation.external_models_dir = external_models_dir
    return config


def mvtec_ad_samples(category_root, controls) -> list[MVTecAD2Sample]:
    """The first ``controls`` healthy train images and the annotated test defects."""
    root = Path(category_root)
    if not (root / "train" / "good").is_dir():
        raise FileNotFoundError(f"No MVTec AD category at {root} (missing train/good).")
    samples = [
        MVTecAD2Sample(path, None, _sample_id("train", "good", path), "train", "good")
        for path in _images(root / "train" / "good")[:controls]
    ]
    for folder in sorted(path for path in (root / "test").iterdir() if path.is_dir()):
        if folder.name == "good":
            continue
        for image in _images(folder):
            mask = root / "ground_truth" / folder.name / f"{image.stem}_mask.png"
            if not mask.is_file():
                raise FileNotFoundError(f"Test image {image} has no ground-truth mask {mask}.")
            samples.append(
                MVTecAD2Sample(
                    image, mask, _sample_id("test", folder.name, image), "test", folder.name
                )
            )
    return samples


def first_defects(samples, defects=None) -> list[MVTecAD2Sample]:
    """All healthy samples and only the first ``defects`` annotated ones."""
    if defects is None:
        return list(samples)
    healthy = [sample for sample in samples if sample.mask_path is None]
    annotated = [sample for sample in samples if sample.mask_path is not None]
    return healthy + annotated[:defects]


def _images(folder: Path) -> list[Path]:
    return sorted(
        path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _sample_id(split: str, label: str, path: Path) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", f"{split}_{label}_{path.stem}".lower()) + path.suffix.lower()


def main(argv=None):
    args = parse_arguments(argv)
    if args.dataset == "mvtec_ad2":
        config = mvtec_ad2_configuration(args.category, args.model)
        # The split of the MVTec AD 2 example, so all models use the same real anomalies.
        manifest = load_or_create_manifest(
            study_folder(args.category) / "split_manifest.json",
            category_root(args.category),
            SPLIT,
            grouped=True,
        )
        samples = manifest_samples(manifest, "train")
    else:
        if args.data_root is None:
            raise SystemExit("MVTec AD needs --data-root or MVTEC_AD_ROOT.")
        output = args.output or (
            Path("results") / "mvtec_ad" / args.category / STUDY_FOLDERS[args.model]
        )
        config = mvtec_ad_configuration(args.category, output)
        samples = mvtec_ad_samples(Path(args.data_root) / args.category, args.controls)
    samples = first_defects(samples, args.defects)
    if args.model == TFIDG:
        use_tfidg(config, external_models_dir=args.external_models_dir)
        # TF-IDG's own inputs and outputs, next to the study.
        config.model.parameters.output_dir = str(Path(config.study.folder) / "tfidg_outputs")
    if args.variants is not None:
        config.generation.variants_per_real_anomaly = args.variants
    config.validate()
    config.save_config_file()

    generator = HybridDataGenerator(config)
    generator.ingest_dataset(MVTecAD2Dataloader(samples))
    generator.extract_anomalies()
    if args.model == TFIDG:
        generator.load_generator()
    else:
        generator.train_generator()
    generator.generate_synthetic_anomalies()
    generator.plan_hybrid_samples()
    generator.materialize_hybrid_samples()
    generator.postprocess_hybrid_samples()
    return generator


if __name__ == "__main__":
    main()
