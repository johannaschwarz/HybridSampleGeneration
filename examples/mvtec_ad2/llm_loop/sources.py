"""Fixed source anomalies (slots) and healthy controls shared by every iteration."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from examples.mvtec_ad2.data.splits import manifest_samples


# Acquisition variant of the real defect photos used as sources.
SOURCE_VARIANT = "regular"


def source_photos(manifest):
    """Defect photos of the training partition (validation defects are never used)."""
    photos = [s for s in manifest_samples(manifest, "train") if s.label != "good"
              and Path(s.image_path).stem.endswith(f"_{SOURCE_VARIANT}")]
    if not photos:
        raise ValueError(f"No training defect photos with variant {SOURCE_VARIANT!r}.")
    return sorted(photos, key=lambda s: s.sample_id)


def control_photos(manifest, count: int):
    """The first `count` healthy training images (fixed list, like scripts/mvtec_ad2_hybrid_samples.py)."""
    goods = sorted(manifest_samples(manifest, "train", healthy_only=True), key=lambda s: s.sample_id)
    if len(goods) < count:
        raise ValueError(f"Only {len(goods)} healthy training images, {count} requested.")
    return goods[:count]


def _piece_area(repository, store, record) -> float:
    """Approximate original pixel area of one extracted piece (cutout area / resize factor)."""
    mask = store.load_array(record.segmentation_path) > 0
    area = float(np.count_nonzero(mask.reshape(-1, *mask.shape[-2:]).max(0)))
    scale = np.prod([float(v) for v in record.metadata.get("scale_factor", (1.0,))[-2:]])
    return area / max(scale, 1e-12)


def plan_slots(repository, store, slots: int) -> list[dict]:
    """Spread `slots` variations over the extracted pieces of the source photos.

    Every defect photo gets slots // defects slots, the remainder goes to the
    defects with the largest pieces. Within a defect, all slots go to its largest
    piece, so a defect with two slots gets two variations of it (IC-LPIPS needs that).
    """
    originals = {o.id: o for o in repository.list_original_samples(has_anomaly=True)}
    pieces = defaultdict(list)
    for record in repository.list_real_anomalies():
        pieces[record.original_sample_id].append((_piece_area(repository, store, record), record))
    defects = []
    for original_id, items in pieces.items():
        items.sort(key=lambda item: (-item[0], item[1].component_index))
        defects.append((originals[original_id], items))
    if not defects:
        raise ValueError("No real anomalies were extracted from the source photos.")
    defects.sort(key=lambda item: (-item[1][0][0], item[0].source_name))

    base, remainder = divmod(slots, len(defects))
    plan = []
    for rank, (original, items) in enumerate(defects):
        count = base + (1 if rank < remainder else 0)
        area, record = items[0]
        for variant_index in range(count):
            plan.append({
                "defect": original.source_name,
                "real_anomaly_id": record.id,
                "component_index": record.component_index,
                "variant_index": variant_index,
                "piece_area_px": round(area),
                "pieces_in_defect": len(items),
            })
    for index, slot in enumerate(plan):
        slot["slot"] = index
    return plan


def save_sources(path: Path, plan: list[dict], sources, controls, settings) -> None:
    path.write_text(json.dumps({
        "category": settings.category,
        "source_variant": SOURCE_VARIANT,
        "source_photos": [s.sample_id for s in sources],
        "controls": [s.sample_id for s in controls],
        "slots": plan,
    }, indent=2) + "\n")
