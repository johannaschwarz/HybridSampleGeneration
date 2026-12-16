"""One hybrid per presentation defect with the OpenAI image model instead of the cVAE.

Mirrors ~/annosynth/agents-stuff/hazelnut-five-defects/vae_five.py: each defect gets its own small study with one healthy
control and the one real anomaly, the pipeline's default hazelnut configuration (extraction,
target masks, matching, classical fusion; harmonization and postprocessing off) and
``variants_per_defect`` variants. Only the generator differs: ``OpenAIImageGenerator``
replaces the trained cVAE (no training, no checkpoint).

Every call is printed while the pipeline runs (model, size, quality, input images, prompt,
duration, token usage). After fusion ``<study>/openai/`` holds, per variant, a copy of the
request folder (inputs as sent, prompt, request.json, raw answer, response.json), plus
``calls.json`` (all calls in one file) and ``overview_*.png`` (inputs, answer, final hybrid).

Without ``--call-api`` nothing is sent: the API inputs are written and the real defect stands in
for every variant, so the run checks matching and fusion end to end. Those placeholder studies
go to ``<study_dir>_dryrun``. Answers are cached in ``[pipeline] cache_dir`` and reused.

    PYTHONPATH=. .venv/bin/python scripts/openai_five_defects.py                  # dry run
    PYTHONPATH=. .venv/bin/python scripts/openai_five_defects.py --call-api crack_014
    ... --prompt prompt_template_variation.txt --call-api crack_014   # -> five_defects_openai_variation
"""
from __future__ import annotations

import argparse
import json
import shutil
import tomllib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from examples.mvtec_ad import hazelnut as hz
from examples.mvtec_ad2.data.dataset import MVTecAD2Dataloader, MVTecAD2Sample
from hybrid_sample_generator import HybridDataGenerator
from hybrid_sample_generator.generation.openai_image import OpenAIImageGenerator
from hybrid_sample_generator.persistence.identifiers import stable_id

DEFAULT_CONFIG = Path(__file__).resolve().parent / "openai_defects" / "config.toml"
DATASET_NAMES = {"mvtec_ad": "MVTec AD", "mvtec_ad2": "MVTec AD 2"}


PANEL = 256


def _panel(image, title: str) -> Image.Image:
    """A titled square panel; image is an HxW(x3) uint8 array, a path, or None."""
    if isinstance(image, (str, Path)):
        image = np.asarray(Image.open(image).convert("RGB")) if Path(image).is_file() else None
    canvas = Image.new("RGB", (PANEL, PANEL + 22), "white")
    if image is None:
        ImageDraw.Draw(canvas).text((10, PANEL // 2), "(none: dry run)", fill="black")
    else:
        picture = Image.fromarray(np.asarray(image)).convert("RGB")
        factor = PANEL / max(picture.size)
        picture = picture.resize((max(1, round(picture.width * factor)), max(1, round(picture.height * factor))),
                                 Image.NEAREST if factor > 1 else Image.LANCZOS)
        canvas.paste(picture, ((PANEL - picture.width) // 2, 22 + (PANEL - picture.height) // 2))
    ImageDraw.Draw(canvas).text((4, 4), title, fill="black")
    return canvas


def _hybrid_views(generator, synthetic_id: str):
    """Full hybrid and a zoom on the placed defect (outline of its mask), as uint8 HxWx3."""
    repository, store = generator.repository, generator.artifact_store
    for placement in repository.list_placements():
        if placement.synthetic_anomaly_id != synthetic_id:
            continue
        hybrid = next(h for h in repository.list_hybrid_samples() if h.id == placement.hybrid_sample_id)
        if not hybrid.image_path:
            return None, None
        image = np.clip(np.rint(store.load_array(hybrid.image_path)), 0, 255).astype(np.uint8)
        image = np.repeat(image, 3, 0) if image.shape[0] == 1 else image[:3]
        image = np.moveaxis(image, 0, -1)
        mask = np.any(store.load_array(hybrid.segmentation_path) > 0, axis=0)
        if not mask.any():
            return image, None
        ys, xs = np.where(mask)
        size = int(max(np.ptp(ys), np.ptp(xs)) * 1.6) + 32
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
        top = int(np.clip(cy - size // 2, 0, max(0, image.shape[0] - size)))
        left = int(np.clip(cx - size // 2, 0, max(0, image.shape[1] - size)))
        zoom = image[top:top + size, left:left + size].copy()
        sub = mask[top:top + size, left:left + size]
        edge = sub & ~(np.roll(sub, 1, 0) & np.roll(sub, -1, 0) & np.roll(sub, 1, 1) & np.roll(sub, -1, 1))
        outlined = zoom.copy()
        outlined[edge] = (0, 220, 255)
        return image, np.concatenate([zoom, outlined], axis=1)
    return None, None


def write_report(folder: Path, generator, backend) -> None:
    """Copy each call's folder into the study and write calls.json and overview images."""
    report = folder / "openai"
    report.mkdir(exist_ok=True)
    calls = []
    for number, entry in enumerate(backend.records):
        source = Path(entry["folder"])
        name = f"{Path(entry['source']).stem}_v{entry['variant_index']:02d}"
        shutil.copytree(source, report / name, dirs_exist_ok=True)
        request = json.loads((source / "request.json").read_text())
        response_file = source / "generated" / "response.json"
        response = json.loads(response_file.read_text()) if response_file.is_file() else None
        calls.append({**entry, "copy": str(report / name), "parameters": request["parameters"],
                      "input_images": request["input_images"], "edit_mask": request["edit_mask"],
                      "prompt": (source / "prompt.txt").read_text(), "frame": request["frame"],
                      "response": response})
        synthetic_id = stable_id("synthetic", entry["real_anomaly_id"], entry["variant_index"])
        hybrid, zoom = _hybrid_views(generator, synthetic_id)
        raw = sorted((source / "generated").glob("sample_00_raw.*"))
        panels = [
            _panel(source / "defect_fullres.png", "real defect (full res)"),
            _panel(source / "mask_original_fullres.png", "real mask"),
            _panel(source / "mask_target_fullres.png", "target mask"),
            _panel(source / "api_input" / "defect.png", "sent: defect.png"),
            _panel(raw[0] if raw else None, "answer (raw)"),
            _panel(source / "generated" / "sample_00_fullres.png", "answer, crop size"),
            _panel(source / "generated" / "sample_00_128.png", "answer, 128 px (fused)"),
            _panel(zoom, "hybrid: zoom | outline"),
            _panel(hybrid, "hybrid"),
        ]
        sheet = Image.new("RGB", (len(panels) * (PANEL + 6), PANEL + 22 + 24), "white")
        for index, panel in enumerate(panels):
            sheet.paste(panel, (index * (PANEL + 6), 0))
        usage = (response or {}).get("usage") or {}
        ImageDraw.Draw(sheet).text(
            (4, PANEL + 28),
            f"{entry['source']} variant {entry['variant_index']} | {entry['status']} | "
            f"{request['parameters']['model']} {request['parameters']['size']} quality={request['parameters']['quality']}"
            + (f" | {response.get('seconds')} s, tokens in/out {usage.get('input_tokens')}/{usage.get('output_tokens')}"
               if response else ""), fill="black")
        sheet.save(report / f"overview_{name}.png")
        print(f"[openai-five] overview: {report / f'overview_{name}.png'}", flush=True)
    (report / "calls.json").write_text(json.dumps(calls, indent=2, default=str) + "\n")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("defects", nargs="*", help="only these, e.g. crack_014")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--call-api", action="store_true", help="send requests (default: dry run)")
    parser.add_argument("--prompt", help="prompt template file (default: [prompt] template of the config); "
                        "relative paths are resolved against the config folder")
    args = parser.parse_args(argv)

    config_path = args.config.expanduser().resolve()
    settings = tomllib.loads(config_path.read_text())
    pipeline = settings["pipeline"]
    template_path = Path(args.prompt or settings["prompt"]["template"]).expanduser()
    if not template_path.is_absolute():
        template_path = config_path.parent / template_path
    template = template_path.read_text()
    # Each prompt template gets its own study and answer folders: prompt_template.txt keeps the
    # plain names, prompt_template_<x>.txt (or any other file <name>.txt) appends _<x> (_<name>).
    tag = template_path.stem.removeprefix("prompt_template")
    tag = tag if not tag or tag.startswith("_") else f"_{tag}"
    study_root = Path(pipeline["study_dir"] + tag).expanduser()
    cache_root = Path(pipeline["cache_dir"] + tag).expanduser()
    print(f"[openai-five] prompt {template_path} -> {study_root}", flush=True)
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
        write_report(folder, generator, backend)
        (folder / "generator.json").write_text(json.dumps({
            "generator": "OpenAIImageGenerator", "call_api": args.call_api,
            "parameters": backend.parameters, "cache_dir": str(cache_root / name),
            "config_file": str(config_path), "prompt_template": str(template_path), "note": "configuration.json names the cVAE; it was not used.",
        }, indent=2) + "\n")
        print(f"[openai-five] {name} done", flush=True)


if __name__ == "__main__":
    main()
