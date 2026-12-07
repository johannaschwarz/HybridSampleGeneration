"""Image judge and config proposer: OpenAI (real run) or a deterministic fake (dry run)."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path

import numpy as np

from examples.mvtec_ad2.llm_loop import prompts
from examples.mvtec_ad2.llm_loop.panels import judge_images, png_bytes


def read_api_key(settings) -> str:
    """The key from the JSON key file, else OPENAI_API_KEY. Never logged or written."""
    key_file = Path(settings.api_key_file).expanduser()
    if key_file.is_file():
        key = json.loads(key_file.read_text()).get(settings.api_key_field)
        if key:
            return key
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    raise RuntimeError(f"No OpenAI API key in {key_file} ({settings.api_key_field}) or OPENAI_API_KEY.")


def _image_part(png: bytes, detail: str) -> dict:
    return {"type": "input_image", "detail": detail,
            "image_url": "data:image/png;base64," + base64.b64encode(png).decode()}


def parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in the answer")
    return json.loads(text[start:end + 1])


class OpenAIModel:
    """Responses API call with JSON output; the only place that talks to OpenAI."""

    def __init__(self, settings):
        from openai import OpenAI
        self.settings = settings
        self.client = OpenAI(api_key=read_api_key(settings), timeout=settings.request_timeout, max_retries=3)
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

    def ask(self, instructions: str, text: str, images: list[bytes], effort: str | None = None) -> tuple[dict, str]:
        if "json" not in text.lower():
            # The json_object answer format is refused unless the input itself mentions JSON.
            raise ValueError("The input text must mention JSON for the json_object answer format.")
        content = [{"type": "input_text", "text": text},
                   *[_image_part(png, self.settings.image_detail) for png in images]]
        last_error = None
        for _ in range(2):
            response = self.client.responses.create(
                model=self.settings.model,
                reasoning={"effort": effort or self.settings.reasoning_effort},
                instructions=instructions,
                input=[{"role": "user", "content": content}],
                text={"format": {"type": "json_object"}},
            )
            self.usage["calls"] += 1
            if getattr(response, "usage", None) is not None:
                self.usage["input_tokens"] += int(getattr(response.usage, "input_tokens", 0) or 0)
                self.usage["output_tokens"] += int(getattr(response.usage, "output_tokens", 0) or 0)
            raw = response.output_text or ""
            try:
                return parse_json(raw), raw
            except (ValueError, json.JSONDecodeError) as error:
                last_error = error
                content = [*content, {"type": "input_text", "text": "Your last answer was not valid JSON. Answer with the JSON object only."}]
        raise RuntimeError(f"LLM answered no valid JSON twice: {last_error}")


def _clip_score(value) -> float | None:
    try:
        return float(np.clip(float(value), 0, 5))
    except (TypeError, ValueError):
        return None


class Judge:
    def __init__(self, model: OpenAIModel | None, category: str):
        self.model, self.category = model, category

    def score(self, item: dict) -> dict:
        crop, overview = judge_images(item)
        if self.model is None:
            return {**fake_judge(item), "fake": True}
        answer, raw = self.model.ask(prompts.judge_instructions(self.category), prompts.JUDGE_TEXT,
                                     [png_bytes(crop), png_bytes(overview)],
                                     effort=self.model.settings.judge_reasoning_effort)
        return {"realism": _clip_score(answer.get("realism")), "placement": _clip_score(answer.get("placement")),
                "critique": str(answer.get("critique", ""))[:400], "raw": raw}


def fake_judge(item: dict) -> dict:
    """Deterministic stand-in: realism from border seams, placement from the distance of the
    defect to the image centre (the part sits roughly in the middle of the photo)."""
    from scipy import ndimage
    gray = item["crop"].mean(-1)
    mask = item["mask"]
    if not mask.any() or item["box"] is None:
        return {"realism": 0.0, "placement": 0.0, "critique": "[fake judge] empty mask"}
    edge = mask ^ ndimage.binary_erosion(mask, iterations=1)
    seam = float(np.abs(ndimage.sobel(gray)).astype(float)[edge].mean()) if edge.any() else 0.0
    realism = float(np.clip(round(5 - seam / 60), 0, 5))
    height, width = item["full_image"].shape[:2]
    x0, y0, x1, y1 = item["box"]
    offset = np.hypot((x0 + x1) / 2 / width - 0.5, (y0 + y1) / 2 / height - 0.5) / np.hypot(0.5, 0.5)
    placement = float(np.clip(round(5 * (1 - offset)), 0, 5))
    return {"realism": realism, "placement": placement,
            "critique": f"[fake judge] border gradient {seam:.1f}, offset from centre {offset:.2f}"}


class Proposer:
    def __init__(self, model: OpenAIModel | None):
        self.model = model

    def propose(self, iteration: int, text: str, images: list[bytes], current: dict) -> tuple[dict, str]:
        if self.model is None:
            answer = fake_proposal(iteration, current)
            return answer, json.dumps(answer)
        return self.model.ask(prompts.PROPOSER_INSTRUCTIONS, text, images)


def fake_proposal(iteration: int, current: dict) -> dict:
    """Scripted changes per round. Round 1 also tries a locked field and round 4 a learning-rate range
    (fixed values only) to exercise the rejection path; round 2 changes the VAE training, so rounds 0
    and 2 train while rounds 1, 3 and 4 reuse a cached VAE."""
    from examples.mvtec_ad2.llm_loop.search_space import get_path
    vs = get_path(current, "generation.variation_strength") or 1.0
    alpha = get_path(current, "fusion.parameters.max_alpha") or 1.0
    script = {
        1: ({"generation.variation_strength": round(vs * 0.8, 3), "extraction.anomaly_size": [1, 64, 64]},
            "[fake] variations drift from the source texture; lower variation_strength (anomaly size change must be rejected)"),
        2: ({"fusion.parameters.max_alpha": round(max(0.2, alpha - 0.1), 3), "fusion.parameters.steepness_factor": 8.0,
             "vae.beta_kl_max": {"low": 0.02, "high": 0.2, "log": True}},
            "[fake] hard seams at the border; softer, slightly transparent blending; search a wider KL weight"),
        3: ({"matching.gradient_weight": 1.0, "matching.intensity_weight": 2.0},
            "[fake] placements land on mismatching brightness; weight intensity higher"),
        4: ({"augmentation.mask_transforms.mask_transform_params.rotate.max_rotation": 10.0,
             "vae.learning_rate": {"low": 1e-5, "high": 1e-3}},
            "[fake] variations too similar in shape; allow more rotation (learning-rate range must be rejected)"),
    }
    changes, reason = script.get(iteration, ({"generation.variation_strength": round(vs * 1.1, 3)}, "[fake] default step"))
    return {"changes": changes, "reason": reason}
