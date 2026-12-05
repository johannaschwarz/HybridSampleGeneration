"""Generate defect variations with an OpenAI image model instead of the cVAE.

The inputs are the same as in the manual LLM runs (``scripts/prepare_llm_inputs.py``): per
run the full-resolution defect crop (outside the defect filled with the image minimum), the
real defect mask, a target mask from ``TransformGenerator`` and a prompt. Run folders that
already exist in ``[inputs] prepared_dir`` are reused; otherwise they are prepared there first.

Per run, ``[output] dir``/run_XX/ receives:

- defect_fullres.png, mask_original_fullres.png, mask_target_fullres.png, source.json
                            copies of the used crop and masks
- prompt.txt                the prompt exactly as sent
- api_input/                defect.png, mask_original.png, mask_target.png (and edit_mask.png
                            with ``use_edit_mask``): the crop and masks scaled and padded
                            centred onto the square API canvas
- request.json              model, parameters and canvas placement (no key)
- generated/sample_XX_raw.png      the model's answer as returned (canvas size)
- generated/sample_XX.png          the answer cut back to the crop box and resized to the
                                   full-resolution crop size
- generated/sample_XX_masked.png   the same, everything outside the target mask set to the
                                   crop's background value (the cutout the pipeline would use)
- generated/response.json, preview.png

Without ``--call-api`` nothing is sent: inputs, prompt and request.json are written
(a dry run). The API key is read from ``[api] api_key_file`` at run time only.

Usage (from the repository root):
    PYTHONPATH=. .venv/bin/python scripts/generate_openai_defects.py                 # dry run
    PYTHONPATH=. .venv/bin/python scripts/generate_openai_defects.py --call-api      # calls the API
    ... --config scripts/openai_defects/config.toml --runs run_01 run_03
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import shutil
import sys
import time
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_llm_inputs import preview, prepare  # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parent / "openai_defects" / "config.toml"
DATASET_NAMES = {"mvtec_ad": "MVTec AD", "mvtec_ad2": "MVTec AD 2"}
INPUT_FILES = ("defect", "mask_original", "mask_target")
MIN_PIXELS, MAX_EDGE = 655_360, 3840


def load_config(path: Path) -> dict:
    path = path.expanduser().resolve()
    config = tomllib.loads(path.read_text())
    config["_dir"] = path.parent
    size = int(config["api"]["canvas_size"])
    if size % 16 or size * size < MIN_PIXELS or size > MAX_EDGE:
        raise ValueError(f"canvas_size {size} must be a multiple of 16 between 816 and {MAX_EDGE}.")
    return config


def resolve(config: dict, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else config["_dir"] / path


def read_api_key(config: dict) -> str:
    """The key from the JSON key file, else OPENAI_API_KEY. Never logged or written."""
    key_file = Path(config["api"].get("api_key_file", "")).expanduser()
    if key_file.is_file():
        key = json.loads(key_file.read_text()).get(config["api"].get("api_key_field", "OpenAIKey"))
        if key:
            return key
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    raise RuntimeError(f"No API key in {key_file} or OPENAI_API_KEY.")


def run_folders(config: dict) -> list[Path]:
    inputs = config["inputs"]
    prepared = Path(inputs["prepared_dir"]).expanduser()
    runs = sorted(p for p in prepared.glob("run_*") if p.is_dir()) if prepared.is_dir() else []
    if not runs:
        print(f"No prepared runs in {prepared}; preparing {inputs['runs']} with prepare_llm_inputs.")
        runs = prepare(inputs["dataset"], inputs["category"], prepared, int(inputs["runs"]),
                       int(inputs.get("variant_index", 0)), samples=inputs.get("samples") or None)
    return runs


def load_run(run_dir: Path) -> dict[str, np.ndarray]:
    """Full-resolution crop and masks of a prepared run (chat copies only if no fullres)."""
    images = {}
    for name in INPUT_FILES:
        path = run_dir / f"{name}_fullres.png"
        images[name] = np.asarray(Image.open(path if path.is_file() else run_dir / f"{name}.png"))
    images["defect"] = images["defect"][..., :3] if images["defect"].ndim == 3 else images["defect"]
    for name in INPUT_FILES[1:]:
        images[name] = ((images[name] > 0) * 255).astype(np.uint8)
    return images


def background_value(defect: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The flat fill outside the defect (extraction uses the image minimum)."""
    outside = defect[mask == 0]
    if outside.size == 0:
        return np.zeros(defect.shape[2:], np.uint8)
    return np.median(outside, axis=0).astype(np.uint8)


def placement(height: int, width: int, canvas: int) -> dict:
    """Scale the longer side to the canvas and centre the crop on it."""
    factor = canvas / max(height, width)
    h, w = max(1, round(height * factor)), max(1, round(width * factor))
    top, left = (canvas - h) // 2, (canvas - w) // 2
    return {"canvas": canvas, "factor": factor, "box_yx": [[top, top + h], [left, left + w]],
            "crop_size_hw": [height, width]}


def to_canvas(array: np.ndarray, place: dict, fill, resample) -> np.ndarray:
    (top, bottom), (left, right) = place["box_yx"]
    scaled = np.asarray(Image.fromarray(array).resize((right - left, bottom - top), resample))
    canvas = np.empty((place["canvas"], place["canvas"], *array.shape[2:]), np.uint8)
    canvas[...] = fill
    canvas[top:bottom, left:right] = scaled
    return canvas


def from_canvas(array: np.ndarray, place: dict) -> np.ndarray:
    """Cut the crop box out of an answer (any square size) and resize to the crop size."""
    scale = array.shape[0] / place["canvas"]
    (top, bottom), (left, right) = (np.asarray(place["box_yx"]) * scale).round().astype(int)
    height, width = place["crop_size_hw"]
    return np.asarray(Image.fromarray(array[top:bottom, left:right]).resize((width, height), Image.BICUBIC))


def edit_mask(original: np.ndarray, target: np.ndarray) -> np.ndarray:
    """RGBA mask for the API: transparent (editable) where the original or target defect is."""
    rgba = np.zeros((*original.shape, 4), np.uint8)
    rgba[..., 3] = np.where((original > 0) | (target > 0), 0, 255)
    return rgba


def render_prompt(config: dict, run_dir: Path, canvas: int) -> str:
    source = json.loads((run_dir / "source.json").read_text()) if (run_dir / "source.json").is_file() else {}
    template = resolve(config, config["prompt"]["template"]).read_text()
    return template.format(
        category=config["inputs"]["category"],
        dataset=DATASET_NAMES.get(config["inputs"]["dataset"], config["inputs"]["dataset"]),
        defect_type=source.get("label") or "unknown type",
        width=canvas, height=canvas,
    )


def request_parameters(config: dict) -> dict:
    api = config["api"]
    canvas = int(api["canvas_size"])
    return {"model": api["model"], "size": f"{canvas}x{canvas}", "quality": api.get("quality", "auto"),
            "n": int(api.get("n", 1)), "output_format": api.get("output_format", "png"),
            **dict(api.get("extra", {}))}


def prepare_request(config: dict, run_dir: Path, out_dir: Path) -> dict:
    """Write the copies, API inputs, prompt and request.json for one run; return the request."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("defect_fullres.png", "mask_original_fullres.png", "mask_target_fullres.png",
                 "source.json", "preview.png"):
        if (run_dir / name).is_file():
            shutil.copy2(run_dir / name, out_dir / ("input_preview.png" if name == "preview.png" else name))
    images = load_run(run_dir)
    if images["defect"].shape[:2] != images["mask_target"].shape:
        raise ValueError(f"{run_dir}: crop and target mask differ in size.")
    canvas = int(config["api"]["canvas_size"])
    place = placement(*images["mask_original"].shape, canvas)
    fill = background_value(images["defect"], images["mask_original"])

    api_dir = out_dir / "api_input"
    api_dir.mkdir(exist_ok=True)
    files = {}
    for name in INPUT_FILES:
        array = to_canvas(images[name], place, fill if name == "defect" else 0,
                          Image.BICUBIC if name == "defect" else Image.NEAREST)
        files[name] = api_dir / f"{name}.png"
        Image.fromarray(array).save(files[name])
    if config["api"].get("use_edit_mask", False):
        original = np.asarray(Image.open(files["mask_original"]))
        target = np.asarray(Image.open(files["mask_target"]))
        files["edit_mask"] = api_dir / "edit_mask.png"
        Image.fromarray(edit_mask(original, target), "RGBA").save(files["edit_mask"])

    prompt = render_prompt(config, run_dir, canvas)
    (out_dir / "prompt.txt").write_text(prompt)
    request = {
        "run": run_dir.name, "source_run": str(run_dir), "parameters": request_parameters(config),
        "input_images": [str(files[name].relative_to(out_dir)) for name in INPUT_FILES],
        "edit_mask": str(files["edit_mask"].relative_to(out_dir)) if "edit_mask" in files else None,
        "prompt_file": "prompt.txt", "placement": place, "background_value": fill.tolist(),
    }
    (out_dir / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    return request


def call_api(client, out_dir: Path, request: dict) -> list[np.ndarray]:
    opened = [open(out_dir / path, "rb") for path in request["input_images"]]
    mask = open(out_dir / request["edit_mask"], "rb") if request["edit_mask"] else None
    try:
        started = time.time()
        response = client.images.edit(
            image=opened, prompt=(out_dir / request["prompt_file"]).read_text(),
            **({"mask": mask} if mask else {}), **request["parameters"],
        )
    finally:
        for handle in opened + ([mask] if mask else []):
            handle.close()
    record = response.model_dump(exclude={"data": {"__all__": {"b64_json"}}})
    record.update(requested_at=datetime.now(timezone.utc).isoformat(), seconds=round(time.time() - started, 1))
    generated = out_dir / "generated"
    generated.mkdir(exist_ok=True)
    (generated / "response.json").write_text(json.dumps(record, indent=2, default=str) + "\n")
    answers = []
    for index, item in enumerate(response.data):
        path = generated / f"sample_{index:02d}_raw.{request['parameters']['output_format']}"
        path.write_bytes(base64.b64decode(item.b64_json))
        answers.append(np.asarray(Image.open(path).convert("RGB")))
    return answers


def save_answers(out_dir: Path, request: dict, answers: list[np.ndarray]) -> None:
    generated = out_dir / "generated"
    masks = {name: np.asarray(Image.open(out_dir / f"{name}_fullres.png"))
             for name in INPUT_FILES[1:] if (out_dir / f"{name}_fullres.png").is_file()}
    target = masks.get("mask_target")
    fill = np.asarray(request["background_value"], np.uint8)
    rows = []
    for index, answer in enumerate(answers):
        defect = from_canvas(answer, request["placement"])
        if fill.ndim == 0:  # grey crop: keep the answer grey as well
            defect = np.asarray(Image.fromarray(defect).convert("L"))
        Image.fromarray(defect).save(generated / f"sample_{index:02d}.png")
        if target is not None:
            masked = np.where((target > 0)[(...,) + (None,) * (defect.ndim - 2)], defect, fill).astype(np.uint8)
            Image.fromarray(masked).save(generated / f"sample_{index:02d}_masked.png")
            if "mask_original" in masks:
                rows.append(preview(defect, masks["mask_original"], target))
    if rows:
        width = max(row.shape[1] for row in rows)
        rows = [np.pad(r, ((0, 8), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
        Image.fromarray(np.concatenate(rows, axis=0)).save(out_dir / "preview.png")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--runs", nargs="*", help="only these run folders, e.g. run_01")
    parser.add_argument("--call-api", action="store_true",
                        help="send the requests (default: dry run, nothing is sent)")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    output = Path(config["output"]["dir"]).expanduser()
    runs = [r for r in run_folders(config) if not args.runs or r.name in args.runs]
    client = None
    if args.call_api:
        from openai import OpenAI
        client = OpenAI(api_key=read_api_key(config), timeout=float(config["api"].get("timeout_s", 600)))
    for run_dir in runs:
        out_dir = output / run_dir.name
        request = prepare_request(config, run_dir, out_dir)
        if client is None:
            print(f"{run_dir.name}: dry run, request written to {out_dir / 'request.json'}")
            continue
        answers = call_api(client, out_dir, request)
        save_answers(out_dir, request, answers)
        print(f"{run_dir.name}: {len(answers)} defect(s) in {out_dir / 'generated'}")


if __name__ == "__main__":
    main()
