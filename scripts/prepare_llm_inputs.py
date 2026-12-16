"""Prepare inputs for hand-testing an image-capable LLM as a replacement for the generator.

For a few real anomalies of an MVTec AD 2 category (``--dataset mvtec_ad2``, training
partition of the repository's split) or of MVTec AD hazelnut (``--dataset mvtec_ad``, every
annotated test defect, as ``examples/mvtec_ad/hazelnut.py`` uses) this writes, per run folder:

- defect.png         the generator's input crop: the tight bounding box
                     of one connected component, pixels outside the component set to the
                     image minimum (exactly as ``crop_and_center_anomalies`` builds it,
                     but before ``resize_and_pad`` and z-score normalization), upscaled so
                     its longer side is ``--chat-size`` px for the chat (only ever enlarged)
- mask_original.png  the component's mask on the same box, upscaled the same way
- mask_target.png    a target mask from ``TransformGenerator`` with the category's
                     mask-transform settings, applied to the full-resolution mask, then
                     upscaled the same way
- *_fullres.png      the same three images at full resolution (no rescaling); scale the
                     LLM's answer back to this size
- prompt.txt         a prompt asking for a subtle variation that fills the target mask
- preview.png        defect | original mask overlay | target mask overlay

Defects are chosen largest first, preferring different defect types, at most one per photo.

Nothing in the library is changed. The script reuses the category configuration, the
dataset's split and loader, ``crop_and_center_anomalies`` (for the component list and
its size filter) and ``TransformGenerator``. The bounding boxes come from the same
``label``/``find_objects`` call that extraction uses, because no library function returns
the unscaled tight crop.

The pipeline applies the mask transforms to the 128 px crop. Zoom, stretch and rotation are
ratios and angles, so they are used unchanged at full resolution. The elastic transform's
sigma and magnitude are pixel values, so they are divided by extraction's ``scale_factor``
to give the same deformation relative to the defect (a no-op when the crop was not scaled).

Usage (from the repository root):
    MVTECAD2_ROOT=~/annosynth/data/mvtec_ad2 python scripts/prepare_llm_inputs.py \
        --output ~/annosynth/inputs/api-llm/can --category can --runs 5 --chat-size 512
    MVTEC_AD_ROOT=~/annosynth/data/mvtec_ad python scripts/prepare_llm_inputs.py \
        --dataset mvtec_ad --category hazelnut --output ~/annosynth/inputs/api-llm/hazelnut --runs 3
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label

from examples.mvtec_ad2.data.dataset import MVTecAD2Dataloader
from examples.mvtec_ad2.data.splits import (
    SplitConfiguration,
    create_grouped_manifest,
    manifest_samples,
)
from examples.mvtec_ad2.settings import category_root
from hybrid_sample_generator.extraction.extraction import crop_and_center_anomalies
from hybrid_sample_generator.imaging.masks.transform_generator import TransformGenerator
from hybrid_sample_generator.persistence.identifiers import stable_id, stable_seed

# Same split as examples/mvtec_ad2/run.py.
SPLIT = SplitConfiguration(test_fraction=0.0, validation_fraction=0.4, seed=42)

PROMPT = """You are given three images of an industrial part ({category}, {dataset}):

1. defect.png ({chat_width}x{chat_height} px): a crop of a real surface defect. Only the defect itself
   is kept; everything outside the defect is filled with a flat dark background.
2. mask_original.png: the binary mask of that defect (white = defect, black = background).
3. mask_target.png: a new binary mask with the same size ({chat_width}x{chat_height} px). It is a
   slightly zoomed, stretched and/or rotated version of the original mask.

Task: create a subtle variation of the defect in defect.png so that the new defect exactly
fills the white area of mask_target.png.

Requirements:
- Keep the same defect type, colour, texture, brightness and sharpness as the original.
  It should look like the same kind of defect on the same part, not a new kind of defect.
- Only a subtle variation: small natural changes in shape and texture details are fine,
  no large changes in appearance.
- The defect must cover the white area of mask_target.png and nothing outside it.
- Keep everything outside the white area of mask_target.png exactly as the flat dark
  background of defect.png.
- Output a single image with exactly the same size ({chat_width}x{chat_height} px), no text, borders
  or annotations.
"""


def to_uint8(array: np.ndarray) -> np.ndarray:
    """Channel-first float image in [0, 255] to an HxW(xC) uint8 array."""
    array = np.clip(np.rint(array), 0, 255).astype(np.uint8)
    return array[0] if array.shape[0] == 1 else np.moveaxis(array, 0, -1)


def mask_png(mask: np.ndarray) -> np.ndarray:
    return ((np.asarray(mask)[0] > 0) * 255).astype(np.uint8)


def overlay(rgb: np.ndarray, mask: np.ndarray, colour) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    selected = mask > 0
    out[selected] = 0.55 * out[selected] + 0.45 * np.asarray(colour, np.float32)
    return out.astype(np.uint8)


def as_rgb(image: np.ndarray) -> np.ndarray:
    return np.repeat(image[..., None], 3, axis=-1) if image.ndim == 2 else image[..., :3]


def preview(defect: np.ndarray, original: np.ndarray, target: np.ndarray) -> np.ndarray:
    rgb = as_rgb(defect)
    gap = np.full((rgb.shape[0], 8, 3), 255, np.uint8)
    return np.concatenate(
        [rgb, gap, overlay(rgb, original, (255, 0, 0)), gap, overlay(rgb, target, (0, 200, 255))],
        axis=1,
    )


def components(config, samples):
    """Yield every component extraction keeps, with its unscaled tight crop."""
    for input_sample in MVTecAD2Dataloader(samples).iter_input_samples():
        image, segmentation = input_sample.image, input_sample.segmentation
        result = crop_and_center_anomalies(image, segmentation, config.extraction)
        if not result or result[0] is None:
            continue
        scale_factors = {
            tuple(metadata["centroid_voxel"]): tuple(metadata["scale_factor"])
            for _, metadata in result[0]
        }
        kept = set(scale_factors)

        # Same component split as crop_and_center_anomalies (separate_components=True).
        binary_mask = np.any(segmentation > 0, axis=0).astype(np.uint8)
        labeled, _ = label(binary_mask)
        regions = [region for region in find_objects(labeled) if region is not None]
        component_index = 0
        for label_index, region in enumerate(regions, start=1):
            centroid = tuple(int(round((axis.start + axis.stop - 1) / 2)) for axis in region)
            if centroid not in kept:
                continue  # omitted by extraction's min_coverage_ratio filter
            region_mask = labeled[region] == label_index
            cropped = image[(slice(None), *region)]
            cropped = np.where(region_mask, cropped, np.min(image))
            cropped_mask = segmentation[(slice(None), *region)]
            cropped_mask = np.where(region_mask, cropped_mask, 0)
            yield {
                "sample_id": input_sample.source_name,
                "image_path": input_sample.source_image_path,
                "mask_path": input_sample.source_segmentation_path,
                "component_index": component_index,
                "bbox_yx": [[region[0].start, region[0].stop], [region[1].start, region[1].stop]],
                "label": (input_sample.metadata or {}).get("label"),
                "area_px": int(region_mask.sum()),
                "scale_factor": scale_factors[centroid],
                "image": cropped,
                "mask": cropped_mask,
            }
            component_index += 1


def photo_key(candidate) -> str:
    """Lighting variants (regular, overexposed, shift_1, ...) of one photo share a key."""
    stem = Path(candidate["sample_id"]).stem
    numbers = [part for part in stem.split("_") if part.isdigit()]
    return f"{candidate['label']}:{numbers[0] if numbers else stem}"


def choose(candidates, count):
    """Largest components first: one per defect type, then fill; at most one per photo."""
    ranked = sorted(candidates, key=lambda item: item["area_px"], reverse=True)
    chosen, photos, labels = [], set(), set()
    for distinct_labels in (True, False):
        for candidate in ranked:
            if len(chosen) == count:
                return chosen
            key = photo_key(candidate)
            if key in photos or (distinct_labels and candidate["label"] in labels):
                continue
            photos.add(key)
            labels.add(candidate["label"])
            chosen.append(candidate)
    return chosen


def scale_elastic(generator: TransformGenerator, scale_factor) -> None:
    """Express the 128 px elastic parameters in full-resolution pixels."""
    params = generator.transform_params.get("elastic")
    if not params:
        return
    for key in ("sigma", "magnitude"):
        if key not in params:
            continue
        value = params[key]
        if np.isscalar(value):
            params[key] = float(value) / float(min(scale_factor))
        else:
            params[key] = tuple(float(v) / float(s) for v, s in zip(value, scale_factor))


def load_category(dataset: str, category: str):
    """Return (configuration, annotated samples) exactly as the dataset's runner builds them."""
    if dataset == "mvtec_ad2":
        module = importlib.import_module(
            f"examples.mvtec_ad2.synthetic_data_generation.hybrid.categories.{category}"
        )
        config = module.create_configuration()
        manifest = create_grouped_manifest(category_root(category), SPLIT)  # in memory
        samples = [s for s in manifest_samples(manifest, "train") if s.mask_path is not None]
        return config, samples
    if dataset == "mvtec_ad":
        runner = importlib.import_module(f"examples.mvtec_ad.{category}")
        config = runner.create_configuration(Path("/tmp/llm_input_unused_study"), 1, 1)
        _, anomalies = runner.discover(runner.DATA_ROOT / category, 1)
        return config, anomalies
    raise ValueError(f"Unknown dataset {dataset!r}.")


def upscale(array: np.ndarray, size_wh, resample) -> np.ndarray:
    return np.asarray(Image.fromarray(array).resize(size_wh, resample))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=("mvtec_ad2", "mvtec_ad"), default="mvtec_ad2")
    parser.add_argument("--category", default="can")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--variant-index", type=int, default=0)
    parser.add_argument(
        "--chat-size", type=int, default=512,
        help="Longer side of the upscaled chat images in px (0 keeps full resolution).",
    )
    parser.add_argument(
        "--samples", nargs="*",
        help="use these defects instead of the largest ones, e.g. crack/014 or test_crack_014.png",
    )
    args = parser.parse_args()
    prepare(args.dataset, args.category, args.output, args.runs, args.variant_index, args.chat_size,
            args.samples)


def sample_id(name: str) -> str:
    """``crack/014`` -> ``test_crack_014.png`` (the runner's id); full ids pass unchanged."""
    if "/" not in name:
        return name
    label, stem = name.split("/", 1)
    return f"test_{label}_{Path(stem).stem}.png".lower()


def choose_named(candidates, names):
    """The largest kept component of each named photo, in the given order."""
    chosen = []
    for name in names:
        matches = [c for c in candidates if c["sample_id"] == sample_id(name)]
        if not matches:
            raise ValueError(f"No kept defect component for {name!r} ({sample_id(name)}).")
        chosen.append(max(matches, key=lambda item: item["area_px"]))
    return chosen


def prepare(dataset: str, category: str, output: Path, runs: int, variant_index: int = 0,
            chat_size: int = 512, samples: list[str] | None = None) -> list[Path]:
    """Write run folders (see the module docstring) below ``output``; return them.

    With ``samples`` one run per named defect is written (``runs`` is ignored), otherwise the
    ``runs`` largest defects are chosen.
    """
    args = argparse.Namespace(dataset=dataset, category=category, runs=runs,
                              variant_index=variant_index, chat_size=chat_size)
    config, all_samples = load_category(args.dataset, args.category)

    candidates = list(components(config, all_samples))
    chosen = choose_named(candidates, samples) if samples else choose(candidates, args.runs)
    output = Path(output).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    previews = []
    for run_number, item in enumerate(chosen, start=1):
        run_dir = output / f"run_{run_number:02d}"
        run_dir.mkdir(exist_ok=True)
        # The pipeline seeds per real anomaly id and variant. Its real ids come from the
        # study database; here the id is built from the sample id instead.
        real_id = stable_id("real", item["sample_id"], item["component_index"])
        seed = stable_seed(config.study.seed, real_id, args.variant_index)
        generator = TransformGenerator.from_config(
            config.augmentation.mask_transforms,
            anomaly_size=config.extraction.anomaly_size,
            background_threshold=config.generation.background_threshold,
            seed=seed,
        )
        scale_elastic(generator, item["scale_factor"])
        target = generator.create_target_mask(
            original_mask=item["mask"].astype(np.float32), conditional=True
        )

        defect_full = to_uint8(item["image"])
        original_full, target_full = mask_png(item["mask"]), mask_png(target)
        height, width = original_full.shape
        if args.chat_size > 0:
            factor = max(1.0, args.chat_size / max(height, width))
            chat_wh = (max(1, round(width * factor)), max(1, round(height * factor)))
            Image.fromarray(defect_full).save(run_dir / "defect_fullres.png")
            Image.fromarray(original_full).save(run_dir / "mask_original_fullres.png")
            Image.fromarray(target_full).save(run_dir / "mask_target_fullres.png")
            defect = upscale(defect_full, chat_wh, Image.BICUBIC)
            original_png = upscale(original_full, chat_wh, Image.NEAREST)
            target_png = upscale(target_full, chat_wh, Image.NEAREST)
        else:
            factor, chat_wh = 1.0, (width, height)
            defect, original_png, target_png = defect_full, original_full, target_full
        Image.fromarray(defect).save(run_dir / "defect.png")
        Image.fromarray(original_png).save(run_dir / "mask_original.png")
        Image.fromarray(target_png).save(run_dir / "mask_target.png")
        (run_dir / "prompt.txt").write_text(PROMPT.format(
            category=args.category,
            dataset={"mvtec_ad2": "MVTec AD 2", "mvtec_ad": "MVTec AD"}[args.dataset],
            chat_width=chat_wh[0], chat_height=chat_wh[1]
        ))
        panel = preview(defect, original_png, target_png)
        Image.fromarray(panel).save(run_dir / "preview.png")
        previews.append(panel)
        (run_dir / "source.json").write_text(json.dumps({
            key: item[key]
            for key in ("sample_id", "label", "image_path", "mask_path", "component_index",
                        "bbox_yx", "area_px", "scale_factor")
        } | {
            "seed": seed,
            "variant_index": args.variant_index,
            "crop_size_hw": [height, width],
            "chat_size_hw": [chat_wh[1], chat_wh[0]],
            "upscale_factor": round(factor, 4),
            "target_area_px": int((target_full > 0).sum()),
            "mask_transform_probs": {
                "global": generator.global_transform_probs,
                "local": generator.local_transform_probs,
            },
            "mask_transform_params_fullres": generator.transform_params,
        }, indent=2, default=str) + "\n")
        print(f"{run_dir.name}: {item['sample_id']} ({item['label']}) component {item['component_index']} "
              f"{width}x{height}px -> {chat_wh[0]}x{chat_wh[1]}px area={item['area_px']} "
              f"target_area={int((target_full > 0).sum())}")

    # Combined overview, each preview scaled to a common height.
    row_height = 256
    rows = []
    for panel in previews:
        scale = row_height / panel.shape[0]
        rows.append(np.asarray(Image.fromarray(panel).resize(
            (max(1, int(panel.shape[1] * scale)), row_height), Image.NEAREST)))
    width = max(row.shape[1] for row in rows)
    rows = [np.pad(row, ((0, 8), (0, width - row.shape[1]), (0, 0)), constant_values=255) for row in rows]
    Image.fromarray(np.concatenate(rows, axis=0)).save(output / "overview.png")
    return [output / f"run_{number:02d}" for number in range(1, len(chosen) + 1)]


if __name__ == "__main__":
    main()
