"""Train the VAE of an iteration, or reuse one trained with exactly the same settings.

Training data: every acquisition variant of the training-partition defects. Procedure:
an Optuna study with the configured number of trials, each a full training for a fixed
number of epochs (no early stopping); the trial with the lowest validation loss is used. Trained studies are kept in one
folder per training setup (a hash of everything the trained model depends on), so a
setup that was trained before, in this run or an earlier one, is not trained again.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import shutil
from pathlib import Path

import optuna

from examples.mvtec_ad2.data.dataset import MVTecAD2Dataloader
from examples.mvtec_ad2.data.splits import manifest_samples
from hybrid_sample_generator import HybridDataGenerator
from hybrid_sample_generator.configuration.root import Configuration
from hybrid_sample_generator.generation.service import _select_trial


def training_photos(manifest, controls: int):
    defects = sorted((s for s in manifest_samples(manifest, "train") if s.label != "good"), key=lambda s: s.sample_id)
    goods = sorted(manifest_samples(manifest, "train", healthy_only=True), key=lambda s: s.sample_id)[:controls]
    return defects, goods


def training_settings(config_dict: dict, defects, goods) -> dict:
    """Everything the trained model depends on."""
    offset = {k: v for k, v in config_dict["augmentation"].items() if k.startswith("random_offset")}
    return {
        "model": config_dict["model"],
        "training": config_dict["training"],
        "extraction": config_dict["extraction"],
        "augmentation_random_offset": offset,
        "seed": config_dict["study"]["seed"],
        "study_name": config_dict["study"]["name"],
        "photos": [s.sample_id for s in [*defects, *goods]],
    }


def settings_key(settings: dict) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:16]


def summarize(database: Path, study_name: str, selection) -> dict:
    """Numbers of the trial the iteration uses, and the spread over all trials."""
    study = optuna.load_study(study_name=study_name, storage=f"sqlite:///{database}")
    values = [t.value for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    best = _select_trial(study, selection)
    with open(best.user_attrs["history_path"], newline="") as file:
        history = list(csv.DictReader(file))
    best_epoch = best.user_attrs.get("best_epoch")
    row = next((r for r in history if int(r["epoch"]) == best_epoch), None) or \
        min(history, key=lambda r: float(r["validation_loss"]))
    return {
        "trials": len(values),
        "trial": best.number,
        "val_loss": float(best.value),
        "val_loss_min": float(min(values)),
        "val_loss_max": float(max(values)),
        "recon": float(row["validation_recon"]),
        "kl": float(row["validation_kl"]),
        "epochs_run": len(history),
        "best_epoch": int(row["epoch"]),
        "sampled": best.params,
    }


def trained_vae(config_dict: dict, manifest, cache_root: Path, controls: int, log) -> dict:
    """Database and summary of the VAE for config_dict; trains it only if no cached setup matches."""
    defects, goods = training_photos(manifest, controls)
    settings = training_settings(config_dict, defects, goods)
    key = settings_key(settings)
    folder = cache_root / key
    summary_path = folder / "summary.json"
    if summary_path.is_file():
        log(f"VAE {key}: reusing the model trained earlier with these exact settings")
        return {**json.loads(summary_path.read_text()), "cached": True}
    if folder.exists():
        # Left over from an interrupted training: train from scratch, never resume.
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    (folder / "settings.json").write_text(json.dumps(settings, indent=2, default=str) + "\n")
    config = Configuration.from_dict(copy.deepcopy(config_dict))
    config.study.folder = str(folder)
    log(f"VAE {key}: training {config.training.num_trials} trials x {config.training.epochs} epochs "
        f"on {len(defects)} defect photos")
    generator = HybridDataGenerator(config)
    generator.ingest_dataset(MVTecAD2Dataloader([*defects, *goods]))
    generator.extract_anomalies()
    generator.train_generator()
    database = folder / f"{config.study.name}.db"
    summary = {"key": key, "database": str(database),
               **summarize(database, config.study.name, config.training.trial_selection)}
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return {**summary, "cached": False}
