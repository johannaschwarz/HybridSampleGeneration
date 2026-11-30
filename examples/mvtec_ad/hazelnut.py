"""Run the unchanged hybrid pipeline (cVAE_ConvNeXt_2D) on MVTec AD hazelnut.

Expects the official MVTec AD layout below ``--data-root``:

    hazelnut/train/good/*.png
    hazelnut/test/<defect>/*.png            (crack, cut, hole, print, good)
    hazelnut/ground_truth/<defect>/*_mask.png

The cVAE is trained on the cutouts of every annotated test defect, then its
variants are fused into ``--controls`` healthy train images (default: one
hazelnut). Generator, matching and fusion settings are the shared MVTec AD 2
defaults of this repository; only the training budget can be reduced.

    python -m examples.mvtec_ad.hazelnut --check     # validate data, no training
    python -m examples.mvtec_ad.hazelnut             # full run
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

from examples.common.image_io import IMAGE_EXTENSIONS
from examples.mvtec_ad2.data.dataset import MVTecAD2Dataloader, MVTecAD2Sample
from examples.mvtec_ad2.synthetic_data_generation.hybrid.configuration import apply_generator_defaults
from hybrid_sample_generator import HybridDataGenerator
from hybrid_sample_generator.configuration.root import Configuration

CATEGORY = "hazelnut"
ANOMALY_SIZE = (3, 128, 128)
_ANNOSYNTH = Path(__file__).resolve().parents[3]
DATA_ROOT = Path(os.environ.get("MVTEC_AD_ROOT", _ANNOSYNTH / "data" / "mvtec_ad"))
OUTPUT_ROOT = Path(os.environ.get("MVTEC_AD_OUTPUT", _ANNOSYNTH / "results" / "mvtec_ad"))


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def _sample_id(split: str, label: str, path: Path) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", f"{split}_{label}_{path.stem}".lower()) + path.suffix.lower()


def discover(category_root: Path, n_controls: int) -> tuple[list[MVTecAD2Sample], list[MVTecAD2Sample]]:
    """Return (controls, anomalies) for one MVTec AD category."""
    if not (category_root / "train" / "good").is_dir():
        raise FileNotFoundError(f"No MVTec AD category at {category_root} (missing train/good).")
    controls = [MVTecAD2Sample(p, None, _sample_id("train", "good", p), "train", "good")
                for p in _images(category_root / "train" / "good")][:n_controls]
    anomalies, missing = [], []
    for folder in sorted(p for p in (category_root / "test").iterdir() if p.is_dir() and p.name != "good"):
        for image in _images(folder):
            mask = category_root / "ground_truth" / folder.name / f"{image.stem}_mask.png"
            if not mask.is_file():
                missing.append(image)
                continue
            anomalies.append(MVTecAD2Sample(image, mask, _sample_id("test", folder.name, image), "test", folder.name))
    if missing:
        raise FileNotFoundError(f"{len(missing)} test images have no ground-truth mask, e.g. {missing[0]}.")
    if not controls or not anomalies:
        raise ValueError(f"Found {len(controls)} controls and {len(anomalies)} anomalies; need at least one of each.")
    return controls, anomalies


def create_configuration(study_folder: Path, num_trials: int, epochs: int) -> Configuration:
    config = Configuration(f"mvtecad_{CATEGORY}", study_folder=str(study_folder))
    config.extraction.anomaly_size = ANOMALY_SIZE
    config.model.set_model("cVAE_ConvNeXt_2D")
    apply_generator_defaults(config)
    config.extraction.roi.min_size = (1, 128, 128)
    config.matching.hybrids_per_original = 1
    config.matching.anomalies_per_hybrid = 1
    config.training.num_trials = num_trials
    config.training.epochs = epochs
    return config


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT, help="folder that contains hazelnut/")
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / CATEGORY / "hybrid_generation")
    parser.add_argument("--controls", type=int, default=1, help="healthy hazelnuts to place anomalies into")
    parser.add_argument("--num-trials", type=int, default=1, help="Optuna trials (MVTec AD 2 runs use 10)")
    parser.add_argument("--epochs", type=int, default=1000, help="max epochs per trial (early stopping applies)")
    parser.add_argument("--load-generator", action="store_true", help="reuse the trained cVAE in --output")
    parser.add_argument("--check", action="store_true", help="validate data and configuration, then exit")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_arguments(argv)
    controls, anomalies = discover(args.data_root / CATEGORY, args.controls)
    config = create_configuration(args.output, args.num_trials, args.epochs)
    config.validate()
    defects = sorted({s.label for s in anomalies})
    print(f"{len(anomalies)} annotated anomalies ({', '.join(defects)}), {len(controls)} control(s): "
          f"{', '.join(s.image_path.name for s in controls)}")
    print(f"Study folder: {args.output}")
    if args.check:
        return

    generator = HybridDataGenerator(config)
    generator.ingest_dataset(MVTecAD2Dataloader([*controls, *anomalies]))
    generator.extract_anomalies()
    if args.load_generator:
        generator.load_generator()
    else:
        generator.train_generator()
    generator.generate_synthetic_anomalies()
    generator.plan_hybrid_samples()
    generator.materialize_hybrid_samples()
    config.save_config_file()


if __name__ == "__main__":
    main()
