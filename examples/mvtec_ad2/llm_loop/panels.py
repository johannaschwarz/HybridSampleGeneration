"""Images of the placed anomalies: judge inputs and human/proposer panels."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


def to_uint8(array) -> np.ndarray:
    """Channel-first array in image intensity range -> HxWx3 uint8."""
    array = np.asarray(array, dtype=np.float32)
    array = array.reshape(-1, *array.shape[-2:])
    if array.max() <= 1.5:  # stored as [0, 1]
        array = array * 255
    array = np.clip(array, 0, 255).astype(np.uint8)
    if array.shape[0] == 1:
        array = np.repeat(array, 3, axis=0)
    return np.moveaxis(array[:3], 0, -1)


def mask_2d(array) -> np.ndarray:
    array = np.asarray(array)
    return array.reshape(-1, *array.shape[-2:]).max(0) > 0


def resize_long(image: Image.Image, size: int, resample=Image.BICUBIC) -> Image.Image:
    scale = size / max(image.size)
    return image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), resample)


def outline(image: np.ndarray, mask: np.ndarray, color=(255, 0, 0)) -> np.ndarray:
    edge = mask & ~ndimage.binary_erosion(mask, iterations=2)
    out = image.copy()
    out[edge] = color
    return out


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def defect_box(segmentation) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) of the defect in the full image; one defect per image, so all of its mask."""
    ys, xs = np.nonzero(mask_2d(segmentation))
    if not len(ys):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def placed_anomalies(repository, store) -> list[dict]:
    """First placement of every synthetic anomaly, with the arrays the judge and panels need."""
    seen, items = set(), []
    for entry in repository.hierarchy():
        synthetic = entry.synthetic_anomaly
        placement = entry.placement
        if synthetic.id in seen or placement.roi_image_path is None or placement.roi_segmentation_path is None:
            continue
        seen.add(synthetic.id)
        items.append({
            "synthetic_anomaly_id": synthetic.id,
            "real_anomaly_id": synthetic.real_anomaly_id,
            "variant_index": synthetic.variant_index,
            "placement_id": placement.id,
            "control": entry.original.source_name,
            "crop": to_uint8(store.load_array(placement.roi_image_path)),
            "mask": mask_2d(store.load_array(placement.roi_segmentation_path)),
            "real_crop": to_uint8(store.load_array(entry.real_anomaly.roi_image_path)),
            "real_mask": mask_2d(store.load_array(entry.real_anomaly.roi_segmentation_path)),
            "full_image": to_uint8(store.load_array(entry.hybrid.image_path)),
            "box": defect_box(store.load_array(entry.hybrid.segmentation_path)),
        })
    return items


def judge_images(item: dict, size: int = 384) -> tuple[Image.Image, Image.Image]:
    """Crop around the inserted defect, and the whole image (downscaled) with a red box around the defect."""
    crop = resize_long(Image.fromarray(item["crop"]), size)
    full = Image.fromarray(item["full_image"])
    scale = size / max(full.size)
    overview = resize_long(full, size)
    if item["box"] is not None:
        x0, y0, x1, y1 = (v * scale for v in item["box"])
        pad = 6
        ImageDraw.Draw(overview).rectangle((x0 - pad, y0 - pad, x1 + pad, y1 + pad), outline=(255, 0, 0), width=3)
    return crop, overview


def panel(item: dict, height: int = 256, caption: str | None = None) -> Image.Image:
    """real source | synthetic in healthy image | synthetic with target-mask outline."""
    tiles = [Image.fromarray(outline(item["real_crop"], item["real_mask"], (0, 200, 0))),
             Image.fromarray(item["crop"]),
             Image.fromarray(outline(item["crop"], item["mask"]))]
    tiles = [resize_long(t, height) if t.height >= t.width else t.resize((round(t.width * height / t.height), height)) for t in tiles]
    tiles = [t.resize((round(t.width * height / t.height), height)) for t in tiles]
    bar = 22 if caption else 0
    canvas = Image.new("RGB", (sum(t.width for t in tiles) + 8 * (len(tiles) - 1), height + bar), "white")
    x = 0
    for tile in tiles:
        canvas.paste(tile, (x, bar))
        x += tile.width + 8
    if caption:
        ImageDraw.Draw(canvas).text((4, 4), caption, fill="black")
    return canvas


def save_panels(items: list[dict], folder: Path, captions: dict | None = None) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for item in items:
        path = folder / f"{item['synthetic_anomaly_id']}.png"
        panel(item, caption=(captions or {}).get(item["synthetic_anomaly_id"])).save(path)
        paths[item["synthetic_anomaly_id"]] = path
    return paths
