"""Prompt texts for the image judge and the config proposer."""
from __future__ import annotations

import json

CATEGORY_NOTES = {
    "vial": "glass vials photographed on a plain background (MVTec AD 2 category 'vial')",
}


def judge_instructions(category: str) -> str:
    note = CATEGORY_NOTES.get(category, f"objects of the MVTec AD 2 category '{category}'")
    return (
        "You are a strict visual quality inspector for synthetic industrial defects. "
        f"The images show {note}. A defect was synthetically inserted into an image of a defect-free part.\n"
        "You get two images: (1) a crop of the image around the inserted defect, (2) the target mask of that "
        "crop, white = where the defect is supposed to be, black = defect-free.\n"
        "Score two things from 0 to 5 (integers):\n"
        "- realism: would an inspector believe this is a real, photographed defect on this part? Consider "
        "lighting, texture, sharpness, colour, and blending with the surroundings (seams, halos, pasted look, "
        "blur or noise that does not match). 0 = obviously fake or not visible at all, 5 = indistinguishable from real.\n"
        "- mask_fit: does the visible defect fill the white mask area and stay inside it? 0 = nothing visible "
        "in the mask or the defect is clearly elsewhere, 5 = visible defect matches the mask closely.\n"
        "Answer with JSON only: {\"realism\": int, \"mask_fit\": int, \"critique\": \"at most 25 words naming the "
        "main problem or strength\"}"
    )


JUDGE_TEXT = ("Image 1: crop around the inserted defect. Image 2: target mask (white = defect). "
              "Answer with the JSON object described in the instructions.")

PROPOSER_INSTRUCTIONS = (
    "You tune the configuration of a hybrid anomaly generator. Per real defect it generates synthetic "
    "variations with a conditional VAE and blends them into images of defect-free parts. Goal: variations "
    "that look like real defects of this part (realistic texture and blending, visible exactly inside their target "
    "mask), stay close to the real defect statistics (few metric outliers) and still differ from each other "
    "(IC-LPIPS not near 0).\n"
    "Each round you see the current editable parameters with their allowed values, the history of earlier rounds "
    "(changes and scores), the scores of the current round, judge critiques, and panels of the worst anomalies. "
    "Each panel shows: real source defect (green outline) | synthetic defect in the defect-free image | the same "
    "with its target mask in red.\n"
    "The VAE is trained by an Optuna search: a fixed number of trials, each a full training, and the trial with the "
    "lowest validation loss is used. Parameters starting with \"vae.\" set up that search the way a person "
    "configuring the training would: a fixed number, or where allowed a search range {\"low\": a, \"high\": b} "
    "(optional \"log\": true) that Optuna samples from. Any vae.* change retrains the VAE, which takes much longer "
    "than a round without training; a training setup used before is reused. The score table shows the training "
    "result of each round and the values the used trial picked inside the ranges.\n"
    "Rules: change only listed parameters, stay inside their allowed values, never try to change the anomaly size "
    "(it is locked), change few parameters per round (1 to 4) so their effect stays attributable, and use the "
    "history: revert or reduce a change that made scores worse.\n"
    "Answer with JSON only: {\"changes\": {\"<dotted.path>\": value, ...}, \"reason\": \"one or two sentences: "
    "which problem you address and why these values\"}"
)


def _fmt(value, digits=3):
    return "n/a" if value is None else (f"{value:.{digits}f}" if isinstance(value, float) else str(value))


def proposer_text(iteration: int, total: int, editable: list[dict], history: list[dict], current: dict,
                  critiques: list[dict], worst: list[dict], rejected_feedback: str | None = None,
                  training: tuple[int, int] | None = None) -> str:
    lines = [f"Round {iteration} of {total - 1} finished; propose the configuration for round {iteration + 1}.", ""]
    if training:
        lines += [f"VAE training per setup: {training[0]} Optuna trials, each up to {training[1]} epochs (fixed).", ""]
    lines.append("## Scores per round (outlier rate and IC-LPIPS from the evaluation metrics; realism and mask_fit from "
                 "the image judge, 0-5; vae_* from the VAE training: validation loss, reconstruction and KL loss of the "
                 "used trial, epochs it ran, validation loss range over all trials, values the used trial picked)")
    lines.append("round | outlier_rate (lower better) | cutout_outlier_rate | ic_lpips (higher = more varied) | realism | "
                 "mask_fit | size_flag | vae_val_loss | vae_recon | vae_kl | vae_epochs | vae_val_loss_range | "
                 "vae_trial_picks | changes")
    for row in history:
        lines.append(" | ".join([str(row["iteration"]), _fmt(row.get("outlier_rate")), _fmt(row.get("cutout_outlier_rate")),
                                 _fmt(row.get("ic_lpips")), _fmt(row.get("judge_realism"), 2), _fmt(row.get("judge_mask_fit"), 2),
                                 "DRIFT" if row.get("size_drift") else "ok",
                                 _fmt(row.get("vae_val_loss"), 4), _fmt(row.get("vae_recon"), 4), _fmt(row.get("vae_kl"), 4),
                                 _fmt(row.get("vae_epochs")),
                                 f"{_fmt(row.get('vae_val_loss_min'), 4)}-{_fmt(row.get('vae_val_loss_max'), 4)}",
                                 row.get("vae_sampled") or "{}", json.dumps(row.get("changes") or {})]))
    lines += ["", "## Median absolute real-vs-synthetic difference per evaluation metric, current round (lower = closer to real)"]
    for metric, value in current["per_metric_median"].items():
        lines.append(f"- {metric}: {_fmt(value, 4)}")
    if current.get("size_drift"):
        lines += ["", f"WARNING: mask sizes drifted (median area ratio {current['median_area_ratio']:.2f} vs "
                      f"{current['median_area_ratio_reference']:.2f} in round 0). Undo shape-changing changes."]
    lines += ["", "## Judge critiques, current round (realism/mask_fit: critique)"]
    for item in critiques:
        lines.append(f"- {item['id']}: {_fmt(item.get('realism'), 0)}/{_fmt(item.get('mask_fit'), 0)}: {item.get('critique', '')}")
    lines += ["", "## Attached panels (in this order)"]
    for index, item in enumerate(worst, start=1):
        lines.append(f"{index}. {item['id']}: {item['why']}")
    lines += ["", "## Editable parameters (current value, allowed values, meaning)"]
    for parameter in editable:
        lines.append(f"- {parameter['path']} = {json.dumps(parameter['value'])}; allowed {parameter['allowed']}; {parameter['meaning']}")
    if rejected_feedback:
        lines += ["", "## Your previous answer was not usable", rejected_feedback]
    lines += ["", "Answer with the JSON object described in the instructions."]
    return "\n".join(lines)
