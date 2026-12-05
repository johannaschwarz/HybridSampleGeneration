"""Generator backend that asks an OpenAI image model for defect variations.

``OpenAIImageGenerator`` implements ``GenerativeBackend`` so ``HybridDataGenerator`` can use it
in place of a trained VAE (pass it as ``generator_model``). Target masks, matching and fusion
stay unchanged: per variant the pipeline's own ``TransformGenerator`` (same seed as for the
VAE) draws the target mask from the 128 px extraction mask.

For each variant the backend

1. rebuilds the defect at full resolution from the study's original image (the tight bounding
   box of the component, outside it the image minimum, exactly as extraction crops it) and
   places it in the square full-resolution frame that the 128 px extraction crop covers;
2. scales the frame, the real mask and the target mask (upsampled from 128 px) to
   ``canvas_size`` and sends them with the prompt to ``images.edit``;
3. scales the answer back to 128 px (without mixing defect and background, like extraction)
   and z-scores it with the real anomaly's normalization, so fusion restores the intensities.

Every request and answer is kept in ``output_dir/<defect>/variant_XX`` and an existing answer is
reused, so rerunning matching or fusion never calls the API again. With ``call_api=False``
nothing is sent: the inputs are written and the real defect is returned as a placeholder.
The ``openai`` package is imported only when the API is called.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label, zoom

from hybrid_sample_generator.imaging.masks.interpolation import interpolate_masked_regions

DEFAULT_PARAMETERS = {"quality": "high", "n": 1, "output_format": "png"}
INPUT_NAMES = ("defect", "mask_original", "mask_target")


def read_api_key(key_file: str | Path | None = None, field: str = "OpenAIKey") -> str:
    """The key from a JSON key file, else OPENAI_API_KEY. Never logged or written."""
    path = Path(key_file).expanduser() if key_file else None
    if path is not None and path.is_file():
        key = json.loads(path.read_text()).get(field)
        if key:
            return key
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    raise RuntimeError(f"No OpenAI API key in {path} or OPENAI_API_KEY.")


def request_parameters(api: dict) -> dict:
    """images.edit arguments from an ``[api]`` settings table (without key and images)."""
    canvas = int(api["canvas_size"])
    if canvas % 16 or canvas * canvas < 655_360 or canvas > 3840:
        raise ValueError(f"canvas_size {canvas} must be a multiple of 16 between 816 and 3840.")
    parameters = {key: api.get(key, value) for key, value in DEFAULT_PARAMETERS.items()}
    return {"model": api["model"], "size": f"{canvas}x{canvas}", **parameters,
            **dict(api.get("extra", {}))}


def _resize(plane: np.ndarray, size: tuple[int, int], resample) -> np.ndarray:
    """Resize one float plane to (height, width)."""
    image = Image.fromarray(np.asarray(plane, np.float32), mode="F")
    return np.asarray(image.resize((size[1], size[0]), resample), np.float32)


def _fit(plane: np.ndarray, size_hw) -> np.ndarray:
    """Crop or edge-pad a plane to exactly size_hw (zoom may round one pixel off)."""
    plane = plane[: size_hw[0], : size_hw[1]]
    pad = [(0, t - n) for t, n in zip(size_hw, plane.shape)]
    return np.pad(plane, pad, mode="edge") if any(p[1] for p in pad) else plane


def _to_uint8_hwc(chw: np.ndarray) -> np.ndarray:
    array = np.clip(np.rint(chw), 0, 255).astype(np.uint8)
    return array[0] if array.shape[0] == 1 else np.moveaxis(array, 0, -1)


def _binary_png(mask: np.ndarray) -> np.ndarray:
    return (np.asarray(mask) > 0).astype(np.uint8) * 255


class OpenAIImageGenerator:
    """``GenerativeBackend`` that replaces the VAE with ``client.images.edit``."""

    def __init__(self, api: dict, prompt_template: str, output_dir: str | Path, *,
                 call_api: bool = False, prompt_fields: dict | None = None, client=None):
        self.api = dict(api)
        self.parameters = request_parameters(self.api)
        self.canvas = int(self.api["canvas_size"])
        self.use_edit_mask = bool(self.api.get("use_edit_mask", False))
        self.prompt_template = prompt_template
        self.prompt_fields = dict(prompt_fields or {})
        self.output_dir = Path(output_dir).expanduser()
        self.call_api = bool(call_api)
        self._client = client
        self._repository = None
        self._artifact_store = None
        self._variant_counter: dict[str, int] = {}
        # One entry per generated variant: real_anomaly_id, variant_index, folder, status.
        self.records: list[dict] = []

    # GenerativeBackend -------------------------------------------------------------------
    def to(self, device):
        return self

    def warmup(self, shape, device=None, dtype=None, config=None):
        return None

    def load_checkpoint(self, path: str, **kwargs) -> None:
        return None

    def bind(self, repository, artifact_store) -> "OpenAIImageGenerator":
        """Give access to the study's records (originals, normalization, scale factors)."""
        self._repository, self._artifact_store = repository, artifact_store
        return self

    def generate(self, sample, *, mode: str = "posterior", target_mask_generator=None, **kwargs):
        if self._repository is None:
            raise RuntimeError("Call bind(generator.repository, generator.artifact_store) first.")
        if target_mask_generator is None:
            raise ValueError("OpenAIImageGenerator needs the pipeline's target_mask_generator.")
        real = self._repository.get_real_anomaly(sample["real_anomaly_id"])
        original_mask = np.asarray(sample["ori_mask"])
        # Same call (and RNG state) as the cVAE, so the target masks match the VAE runs.
        target = np.asarray(target_mask_generator.create_target_mask(
            original_mask=original_mask, conditional=True), np.float32)

        variant = self._variant_counter.get(real.id, 0)
        self._variant_counter[real.id] = variant + 1
        original = self._repository.get_original_sample(real.original_sample_id)
        folder = self.output_dir / f"{Path(original.source_name).stem}_c{real.component_index}" / f"variant_{variant:02d}"
        frame = self._frame(real, original, np.asarray(sample["img"]).shape[1:])
        request = self._write_inputs(folder, frame, target, original, real)

        entry = {"real_anomaly_id": real.id, "variant_index": variant, "source": original.source_name,
                 "folder": str(folder)}
        self.records.append(entry)
        tag = f"[OpenAI] {original.source_name} variant {variant}"
        answer = self._cached_answer(folder)
        if answer is not None:
            entry["status"] = "cached"
            print(f"{tag}: reusing the saved answer in {folder / 'generated'} (no call)", flush=True)
        elif not self.call_api:
            entry["status"] = "dry_run"
            (folder / "DRY_RUN").write_text("Nothing was sent; the real defect is the placeholder.\n")
            print(f"{tag}: dry run, inputs in {folder} (no call; the real defect is the placeholder)", flush=True)
            return np.asarray(sample["img"], np.float32), target
        else:
            entry["status"] = "called"
            p = self.parameters
            print(f"{tag}: calling images.edit model={p['model']} size={p['size']} quality={p['quality']} "
                  f"images={', '.join(request['input_images'])}"
                  f"{' mask=' + request['edit_mask'] if request['edit_mask'] else ''} "
                  f"prompt={folder / request['prompt_file']}", flush=True)
            answer = self._call(folder, request)
            response = json.loads((folder / "generated" / "response.json").read_text())
            print(f"{tag}: answer after {response.get('seconds')} s, usage {response.get('usage')}, "
                  f"saved to {folder / 'generated'}", flush=True)
        image = self._to_pipeline(answer, frame, real.metadata, target, folder)
        return image, target

    # Inputs --------------------------------------------------------------------------------
    def _frame(self, real, original, size_hw) -> dict:
        """Full-resolution square frame that the 128 px extraction crop covers."""
        image = self._artifact_store.load_array(original.image_path).astype(np.float32)
        segmentation = self._artifact_store.load_array(original.segmentation_path)
        labeled, _ = label(np.any(segmentation > 0, axis=0))
        centroid = tuple(int(v) for v in real.metadata["centroid_voxel"])
        region = index = None
        for index, candidate in enumerate(find_objects(labeled), start=1):
            if candidate is not None and tuple(
                    int(round((axis.start + axis.stop - 1) / 2)) for axis in candidate) == centroid:
                region = candidate
                break
        if region is None:
            raise ValueError(f"No component with centroid {centroid} in {original.source_name}.")
        component = labeled[region] == index
        fill = float(np.min(image))
        crop = np.where(component, image[(slice(None), *region)], fill)

        # Extraction: zoom by scale_factor (output size rounded), then centre-pad to size_hw.
        scale = [float(s) for s in real.metadata["scale_factor"]]
        crop_hw = crop.shape[1:]
        scaled_hw = [int(round(n * s)) if s < 1.0 else n for n, s in zip(crop_hw, scale)]
        offset_128 = [(t - n) // 2 for t, n in zip(size_hw, scaled_hw)]
        frame_hw = [int(round(t / s)) for t, s in zip(size_hw, scale)]
        offset = [int(round(o / s)) for o, s in zip(offset_128, scale)]
        offset = [min(max(o, 0), f - n) for o, f, n in zip(offset, frame_hw, crop_hw)]
        box = tuple(slice(o, o + n) for o, n in zip(offset, crop_hw))

        defect = np.full((crop.shape[0], *frame_hw), fill, np.float32)
        defect[(slice(None), *box)] = crop
        mask = np.zeros(frame_hw, np.uint8)
        mask[box] = component
        return {"defect": defect, "mask_original": mask, "box": box, "fill": fill,
                "crop_hw": list(crop_hw), "frame_hw": frame_hw, "size_hw": list(size_hw),
                "crop": crop, "component": component}

    def _write_inputs(self, folder: Path, frame: dict, target, original, real) -> dict:
        api_dir = folder / "api_input"
        api_dir.mkdir(parents=True, exist_ok=True)
        canvas_hw = (self.canvas, self.canvas)
        target_plane = np.max(target, axis=0) if target.ndim == 3 else target
        target_frame = _resize(target_plane > 0, frame["frame_hw"], Image.BILINEAR) >= 0.5

        # The crop and masks as they are (full resolution), next to what the model gets.
        Image.fromarray(_to_uint8_hwc(frame["crop"])).save(folder / "defect_fullres.png")
        Image.fromarray(_binary_png(frame["component"])).save(folder / "mask_original_fullres.png")
        Image.fromarray(_binary_png(target_frame[frame["box"]])).save(folder / "mask_target_fullres.png")
        Image.fromarray(_binary_png(target_plane)).save(folder / "mask_target_128.png")

        defect = np.stack([_resize(c, canvas_hw, Image.BICUBIC) for c in frame["defect"]])
        images = {
            "defect": _to_uint8_hwc(defect),
            "mask_original": _binary_png(_resize(frame["mask_original"], canvas_hw, Image.NEAREST)),
            "mask_target": _binary_png(_resize(target_frame, canvas_hw, Image.NEAREST)),
        }
        files = []
        for name in INPUT_NAMES:
            Image.fromarray(images[name]).save(api_dir / f"{name}.png")
            files.append(f"api_input/{name}.png")
        edit_mask = None
        if self.use_edit_mask:
            rgba = np.zeros((*canvas_hw, 4), np.uint8)
            rgba[..., 3] = np.where((images["mask_original"] > 0) | (images["mask_target"] > 0), 0, 255)
            Image.fromarray(rgba, "RGBA").save(api_dir / "edit_mask.png")
            edit_mask = "api_input/edit_mask.png"

        fields = {"defect_type": (original.metadata or {}).get("label") or _label_from_name(original.source_name),
                  "width": self.canvas, "height": self.canvas, **self.prompt_fields}
        (folder / "prompt.txt").write_text(self.prompt_template.format(**fields))
        request = {
            "real_anomaly_id": real.id, "source": original.source_name,
            "component_index": real.component_index, "parameters": self.parameters,
            "input_images": files, "edit_mask": edit_mask, "prompt_file": "prompt.txt",
            "frame": {"frame_hw": frame["frame_hw"], "crop_box_yx": [[s.start, s.stop] for s in frame["box"]],
                      "crop_hw": frame["crop_hw"], "pipeline_hw": frame["size_hw"],
                      "scale_factor": real.metadata["scale_factor"], "background_value": frame["fill"]},
        }
        (folder / "request.json").write_text(json.dumps(request, indent=2) + "\n")
        return request

    # API -----------------------------------------------------------------------------------
    def _cached_answer(self, folder: Path):
        raw = sorted((folder / "generated").glob("sample_00_raw.*"))
        return np.asarray(Image.open(raw[0]).convert("RGB")) if raw else None

    def _call(self, folder: Path, request: dict) -> np.ndarray:
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(
                api_key=read_api_key(self.api.get("api_key_file"), self.api.get("api_key_field", "OpenAIKey")),
                timeout=float(self.api.get("timeout_s", 600)))
        handles = [open(folder / path, "rb") for path in request["input_images"]]
        mask = open(folder / request["edit_mask"], "rb") if request["edit_mask"] else None
        try:
            started = time.time()
            response = self._client.images.edit(
                image=handles, prompt=(folder / request["prompt_file"]).read_text(),
                **({"mask": mask} if mask else {}), **{**self.parameters, "n": 1})
        finally:
            for handle in handles + ([mask] if mask else []):
                handle.close()
        generated = folder / "generated"
        generated.mkdir(exist_ok=True)
        record = response.model_dump(exclude={"data": {"__all__": {"b64_json"}}})
        record.update(requested_at=datetime.now(timezone.utc).isoformat(),
                      seconds=round(time.time() - started, 1))
        (generated / "response.json").write_text(json.dumps(record, indent=2, default=str) + "\n")
        raw = generated / f"sample_00_raw.{self.parameters['output_format']}"
        raw.write_bytes(base64.b64decode(response.data[0].b64_json))
        return np.asarray(Image.open(raw).convert("RGB"))

    # Back into the pipeline ------------------------------------------------------------------
    def _to_pipeline(self, answer: np.ndarray, frame: dict, metadata: dict, target, folder: Path):
        channels = frame["defect"].shape[0]
        chw = np.moveaxis(answer.astype(np.float32), -1, 0)
        if channels == 1:
            chw = chw.mean(axis=0, keepdims=True)
        size_hw = frame["size_hw"]
        target_plane = (np.max(target, axis=0) if target.ndim == 3 else target) > 0
        target_canvas = _resize(target_plane, chw.shape[1:], Image.NEAREST) > 0.5

        # Back to full resolution, then downscale exactly like extraction (scipy zoom, order 1,
        # defect and background not mixed at the target-mask border).
        frame_hw = frame["frame_hw"]
        full = np.stack([_resize(c, frame_hw, Image.BICUBIC) for c in chw])
        target_full = _resize(target_canvas, frame_hw, Image.NEAREST) > 0.5
        factors = [t / f for t, f in zip(size_hw, frame_hw)]
        small = interpolate_masked_regions(
            full, target_full,
            warp=lambda plane: _fit(zoom(plane, factors, order=1), size_hw),
            nearest_warp=lambda plane: _fit(zoom(plane, factors, order=0), size_hw),
        )
        small = np.where(target_plane[None], small, frame["fill"]).astype(np.float32)

        # Full-resolution answer cut to the crop box, for looking at.
        Image.fromarray(_to_uint8_hwc(full[(slice(None), *frame["box"])])).save(
            folder / "generated" / "sample_00_fullres.png")
        Image.fromarray(_to_uint8_hwc(small)).save(folder / "generated" / "sample_00_128.png")

        if metadata.get("norm_type") == "zscore":
            small = (small - float(metadata["norm_mean"])) / float(metadata["norm_std"])
        elif metadata.get("norm_type") == "zscore_median":
            small = (small - float(metadata["norm_median"])) / float(metadata["norm_mad"])
        return small.astype(np.float32)


def _label_from_name(source_name: str) -> str:
    match = re.match(r"test_([a-z_]+?)_\d+", Path(source_name).stem)
    return match.group(1) if match else "unknown type"
