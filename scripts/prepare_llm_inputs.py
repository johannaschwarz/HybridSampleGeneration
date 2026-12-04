"""Prepare inputs for hand-testing an image-capable LLM as a replacement for the generator.

For a few real anomalies of an MVTec AD 2 category this writes, per run folder:

- defect.png         the generator's input crop at full resolution: the tight bounding box
                     of one connected component, pixels outside the component set to the
                     image minimum (exactly as ``crop_and_center_anomalies`` builds it,
                     but before ``resize_and_pad`` and z-score normalization)
- mask_original.png  the component's mask on the same box
- mask_target.png    a target mask from ``TransformGenerator`` with the category's
                     mask-transform settings, applied to the full-resolution mask
- prompt.txt         a prompt asking for a subtle variation that fills the target mask
- preview.png        defect | original mask overlay | target mask overlay

Nothing in the library is changed. The script reuses the category configuration, the
MVTec AD 2 split and loader, ``crop_and_center_anomalies`` (for the component list and
its size filter) and ``TransformGenerator``. The bounding boxes come from the same
``label``/``find_objects`` call that extraction uses, because no library function returns
the unscaled tight crop.

Usage (from the repository root):
    MVTECAD2_ROOT=~/annosynth/data/mvtec_ad2 python scripts/prepare_llm_inputs.py \
        --output ~/annosynth/LLM_input --category can --runs 5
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

PROMPT = """You are given three images of an industrial part ({category}, MVTec AD 2):

1. defect.png ({width}x{height} px): a crop of a real surface defect. Only the defect itself
   is kept; everything outside the defect is filled with a flat dark background.
2. mask_original.png: the binary mask of that defect (white = defect, black = background).
3. mask_target.png: a new binary mask with the same size ({width}x{height} px). It is a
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
- Output a single image with exactly the same size ({width}x{height} px), no text, borders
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
        kept = {tuple(metadata["centroid_voxel"]) for _, metadata in result[0]}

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
                "area_px": int(region_mask.sum()),
                "image": cropped,
                "mask": cropped_mask,
            }
            component_index += 1


def choose(candidates, count):
    """One component per image, spread over the range of defect sizes."""
    largest_per_image = {}
    for candidate in candidates:
        current = largest_per_image.get(candidate["sample_id"])
        if current is None or candidate["area_px"] > current["area_px"]:
            largest_per_image[candidate["sample_id"]] = candidate
    pool = sorted(largest_per_image.values(), key=lambda item: item["area_px"])
    if len(pool) <= count:
        return pool
    positions = np.linspace(0.1, 0.9, count) * (len(pool) - 1)
    return [pool[int(round(position))] for position in positions]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--category", default="can")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--variant-index", type=int, default=0)
    args = parser.parse_args()

    module = importlib.import_module(
        f"examples.mvtec_ad2.synthetic_data_generation.hybrid.categories.{args.category}"
    )
    config = module.create_configuration()
    root = category_root(args.category)
    manifest = create_grouped_manifest(root, SPLIT)  # in memory, nothing is written
    samples = [s for s in manifest_samples(manifest, "train") if s.mask_path is not None]

    chosen = choose(list(components(config, samples)), args.runs)
    output = args.output.expanduser()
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
        target = generator.create_target_mask(
            original_mask=item["mask"].astype(np.float32), conditional=True
        )

        defect = to_uint8(item["image"])
        original_png, target_png = mask_png(item["mask"]), mask_png(target)
        Image.fromarray(defect).save(run_dir / "defect.png")
        Image.fromarray(original_png).save(run_dir / "mask_original.png")
        Image.fromarray(target_png).save(run_dir / "mask_target.png")
        height, width = original_png.shape
        (run_dir / "prompt.txt").write_text(
            PROMPT.format(category=args.category, width=width, height=height)
        )
        panel = preview(defect, original_png, target_png)
        Image.fromarray(panel).save(run_dir / "preview.png")
        previews.append(panel)
        (run_dir / "source.json").write_text(json.dumps({
            key: item[key]
            for key in ("sample_id", "image_path", "mask_path", "component_index", "bbox_yx", "area_px")
        } | {
            "seed": seed,
            "variant_index": args.variant_index,
            "crop_size_hw": [height, width],
            "target_area_px": int((target_png > 0).sum()),
            "mask_transform_probs": config.augmentation.mask_transforms.mask_transform_probs,
            "mask_transform_params": config.augmentation.mask_transforms.mask_transform_params,
        }, indent=2, default=str) + "\n")
        print(f"{run_dir.name}: {item['sample_id']} component {item['component_index']} "
              f"{width}x{height}px area={item['area_px']} target_area={int((target_png > 0).sum())}")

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


if __name__ == "__main__":
    main()
