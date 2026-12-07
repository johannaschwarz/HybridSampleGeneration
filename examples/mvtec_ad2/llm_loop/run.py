"""LLM configuration loop for one MVTec AD 2 category.

Dry run (default, no network; a deterministic fake replaces judge and proposer):
    python -m examples.mvtec_ad2.llm_loop.run --category vial
Real run (OpenAI; reads the key from ~/annosynth/.config, field OpenAIKey):
    python -m examples.mvtec_ad2.llm_loop.run --category vial --real

Dataset and results folders come from MVTECAD2_ROOT and MVTECAD2_OUTPUT, else
~/annosynth/data/mvtec_ad2 and ~/annosynth/results/mvtec_ad2.

Every iteration uses a VAE trained with its own training setup (see training.py);
a setup trained before is reused from the VAE cache. Every synthetic anomaly is
placed into its own healthy image (one anomaly per image).
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# Folder defaults; must be set before examples.mvtec_ad2.settings is imported.
DEFAULT_FOLDERS = {"MVTECAD2_ROOT": "~/annosynth/data/mvtec_ad2", "MVTECAD2_OUTPUT": "~/annosynth/results/mvtec_ad2"}
for _name, _folder in DEFAULT_FOLDERS.items():
    os.environ.setdefault(_name, str(Path(_folder).expanduser()))

from examples.mvtec_ad2.data.splits import SplitConfiguration, load_or_create_manifest
from examples.mvtec_ad2.llm_loop import prompts, report
from examples.mvtec_ad2.llm_loop.llm import Judge, OpenAIModel, Proposer
from examples.mvtec_ad2.llm_loop.metrics import ROI_METRICS, ICLPIPS, iqr_limits, outlier_summary, run_evaluation
from examples.mvtec_ad2.llm_loop.panels import placed_anomalies, save_panels
from examples.mvtec_ad2.llm_loop.search_space import apply_changes, editable_view
from examples.mvtec_ad2.llm_loop.settings import LoopSettings
from examples.mvtec_ad2.llm_loop.sources import control_photos, plan_slots, save_sources, source_photos
from examples.mvtec_ad2.llm_loop.study import generate_slots, place_and_fuse, prepare_study
from examples.mvtec_ad2.llm_loop.training import trained_vae
from examples.mvtec_ad2.settings import DATASET_ROOT, OUTPUT_ROOT, category_root
from examples.mvtec_ad2.synthetic_data_generation.hybrid.pipeline import CATEGORIES, category_configuration
from hybrid_sample_generator.configuration.root import Configuration

# Same split as examples/mvtec_ad2/run.py.
SPLIT = SplitConfiguration(test_fraction=0.0, validation_fraction=0.4, seed=42)
# Anomalies shown in the final image strip.
STRIP_ANOMALIES = 4


class Log:
    """Timestamped lines to the terminal and to loop.log."""

    def __init__(self, path: Path):
        self.path = path

    def __call__(self, message: str = "") -> None:
        line = f"[loop {datetime.now().strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        with self.path.open("a") as file:
            file.write(line + "\n")


def _mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def _f(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


class Loop:
    def __init__(self, settings: LoopSettings):
        self.s = settings
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ("_dryrun" if settings.dry_run else "")
        self.root = Path(settings.output).expanduser() if settings.output else settings.default_output(run_id)
        self.root.mkdir(parents=True, exist_ok=False)
        self.log = Log(self.root / "loop.log")
        self.vae_cache = settings.resolved_vae_cache()
        self.manifest = load_or_create_manifest(settings.manifest_path(), category_root(settings.category), SPLIT, grouped=True)
        self.sources = source_photos(self.manifest)
        self.controls = control_photos(self.manifest, settings.controls)
        model = None if settings.dry_run else OpenAIModel(settings)
        self.model = model
        self.judge = Judge(model, settings.category)
        self.proposer = Proposer(model)
        self.ic_lpips = ICLPIPS()
        self.slots = None
        self.limits = None
        self.rows = []
        self.strip_ids = []

    def run(self) -> Path:
        s = self.s
        mode = "DRY RUN: fake judge and proposer, no OpenAI calls" if s.dry_run else \
            f"REAL RUN: OpenAI model {s.model!r}, reasoning effort {s.reasoning_effort!r}"
        self.log(mode)
        self.log(f"category {s.category}, {s.iterations} iterations x {s.slots} anomalies, {len(self.sources)} source "
                 f"photos, {len(self.controls)} controls (one anomaly per image)")
        self.log(f"VAE training: {s.train_trials} Optuna trials x {s.train_epochs} epochs per training setup, "
                 f"cache {self.vae_cache}")
        self.log(f"output {self.root}")
        _write_json(self.root / "settings.json", s.to_dict())
        config_dict = category_configuration(s.category).to_dict()
        # Same training budget for every setup; not editable by the LLM.
        config_dict["training"]["num_trials"] = s.train_trials
        config_dict["training"]["epochs"] = s.train_epochs
        config_dict["training"]["early_stopping_enabled"] = False
        # One synthetic anomaly per healthy image, every anomaly placed once.
        config_dict["matching"].update(hybrids_per_original=1, anomalies_per_hybrid=1,
                                       max_anomalies_per_hybrid_deviation=0, reuse_synthetic_across_hybrids=False)
        changes, reason = {}, "default configuration of the category"
        self.anomaly_size = copy.deepcopy(config_dict["extraction"]["anomaly_size"])
        for iteration in range(s.iterations):
            row = self.iteration(iteration, config_dict, changes, reason)
            self.rows.append(row)
            report.write_summary(self.rows, self.root / "summary.csv")
            if iteration < s.iterations - 1:
                config_dict, changes, reason = self.propose(iteration, config_dict)
        self.finish()
        return self.root

    def iteration(self, i: int, config_dict: dict, changes: dict, reason: str) -> dict:
        s, started = self.s, time.time()
        folder = self.root / f"iter_{i:02d}"
        folder.mkdir()
        self.log("")
        self.log(f"===== iteration {i}/{s.iterations - 1}  changes: {json.dumps(changes) if changes else 'none (defaults)'}")
        if config_dict["extraction"]["anomaly_size"] != self.anomaly_size:
            # apply_changes never lets this through; stop rather than compare different anomaly sizes.
            raise RuntimeError(f"Anomaly size changed to {config_dict['extraction']['anomaly_size']}, "
                               f"locked at {self.anomaly_size}.")
        config = Configuration.from_dict(copy.deepcopy(config_dict))
        config.study.folder = str(folder / "study")
        if self.limits is not None:
            # Outlier limits of iteration 0, frozen for all later iterations.
            config.evaluation.outlier_thresholds = copy.deepcopy(self.limits)
        _write_json(folder / "config.json", config_dict)
        _write_json(folder / "changes.json", {"changes": changes, "reason": reason})

        vae = trained_vae(config_dict, self.manifest, self.vae_cache, s.train_controls, self.log)
        _write_json(folder / "vae.json", vae)
        self.log(f"VAE {vae['key']}: val loss {_f(vae['val_loss'], 4)}, trial picks {json.dumps(vae['sampled'])}")
        generator = prepare_study(config, self.sources, self.controls, Path(vae["database"]))
        if self.slots is None:
            self.slots = plan_slots(generator.repository, generator.artifact_store, s.slots)
            save_sources(self.root / "sources.json", self.slots, self.sources, self.controls, s)
            self.log(f"sources.json: {len(self.slots)} slots over {len({x['defect'] for x in self.slots})} defects")
        generate_slots(generator, self.slots)
        place_and_fuse(generator)
        self.log(f"generated {len(self.slots)} variations, {len(generator.repository.list_placements())} placements")

        results, diffs = run_evaluation(config)
        diffs.to_csv(folder / "metric_diffs.csv", index=False)
        if self.limits is None:
            self.limits = {m: iqr_limits(diffs[diffs.metric == m].value) for m in diffs.metric.unique()}
            _write_json(self.root / "outlier_limits.json", self.limits)
        roi = outlier_summary(diffs, self.limits, ROI_METRICS)
        ic = self.ic_lpips(generator.repository, generator.artifact_store)

        items = placed_anomalies(generator.repository, generator.artifact_store)
        judged = {}
        for index, item in enumerate(items, start=1):
            judged[item["synthetic_anomaly_id"]] = self.judge.score(item)
            self.log(f"  judge {index}/{len(items)} {item['synthetic_anomaly_id']}: realism "
                     f"{judged[item['synthetic_anomaly_id']]['realism']} placement {judged[item['synthetic_anomaly_id']]['placement']}")
        with (folder / "judge.jsonl").open("w") as file:
            for sid, verdict in judged.items():
                file.write(json.dumps({"synthetic_anomaly_id": sid, **verdict}) + "\n")
        self.panel_paths = save_panels(items, folder / "panels")
        if not self.strip_ids:
            self.strip_ids = self._strip_ids(items)
        self.items, self.judged = items, judged

        metrics = {
            "roi": roi, "ic_lpips": ic, "placed": len(items),
            "placements": len(generator.repository.list_placements()),
            "judge_realism": _mean(v["realism"] for v in judged.values()),
            "judge_placement": _mean(v["placement"] for v in judged.values()),
            "eval_mean_real": {k: r["mean_real"] for k, r in results.items()},
            "eval_mean_synth": {k: r["mean_synth"] for k, r in results.items()},
        }
        _write_json(folder / "metrics.json", metrics)
        row = {
            "iteration": i, "outlier_rate": roi["outlier_rate"], "outlier_pairs": roi["outlier_pairs"], "roi_pairs": roi["pairs"],
            "ic_lpips": ic["ic_lpips"], "ic_lpips_groups": ic["groups"],
            "judge_realism": metrics["judge_realism"], "judge_placement": metrics["judge_placement"], "judged": len(judged),
            "vae_key": vae["key"], "vae_trained": not vae["cached"], "vae_val_loss": vae["val_loss"],
            "vae_sampled": json.dumps(vae["sampled"]),
            "changes": json.dumps(changes), "reason": reason, "fake_llm": s.dry_run,
            "runtime_s": round(time.time() - started, 1),
        }
        self.log(f"iteration {i}: outlier rate {_f(row['outlier_rate'])} ({roi['outlier_pairs']}/{roi['pairs']}), "
                 f"IC-LPIPS {_f(row['ic_lpips'], 4)} ({ic['groups']} groups), realism {_f(row['judge_realism'], 2)}, "
                 f"placement {_f(row['judge_placement'], 2)}, {row['runtime_s']} s")
        return row

    def _strip_ids(self, items) -> list[str]:
        placed = {item["synthetic_anomaly_id"]: item for item in items}
        chosen, defects = [], set()
        from hybrid_sample_generator.persistence.identifiers import stable_id
        for slot in self.slots:
            sid = stable_id("synthetic", slot["real_anomaly_id"], int(slot["variant_index"]))
            if sid in placed and slot["defect"] not in defects:
                chosen.append(sid)
                defects.add(slot["defect"])
            if len(chosen) == STRIP_ANOMALIES:
                break
        return chosen

    def _worst(self) -> list[dict]:
        """Panels for the proposer: the anomaly with the lowest realism and the one with the lowest placement."""
        ids = [item["synthetic_anomaly_id"] for item in self.items]
        reasons = {}
        for why, score in (("lowest judge realism", "realism"), ("lowest judge placement", "placement")):
            worst = min(ids, key=lambda x: self.judged[x][score] if self.judged[x][score] is not None else 9)
            reasons.setdefault(worst, []).append(why)
        return [{"id": sid, "why": ", ".join(why)} for sid, why in reasons.items()]

    def propose(self, i: int, config_dict: dict):
        folder = self.root / f"iter_{i:02d}"
        history = [{**row, "changes": json.loads(row["changes"])} for row in self.rows]
        critiques = [{"id": sid, **{k: v.get(k) for k in ("realism", "placement", "critique")}} for sid, v in self.judged.items()]
        worst = self._worst()
        images = [self.panel_paths[w["id"]].read_bytes() for w in worst]
        feedback, attempts = None, []
        for attempt in range(2):
            text = prompts.proposer_text(i, self.s.iterations, editable_view(config_dict), history,
                                         critiques, worst, feedback,
                                         training=(self.s.train_trials, self.s.train_epochs))
            (folder / f"proposer_prompt{'_retry' if attempt else ''}.md").write_text(
                prompts.PROPOSER_INSTRUCTIONS + "\n\n---\n\n" + text + "\n\n---\nImages: " +
                ", ".join(str(self.panel_paths[w["id"]].relative_to(self.root)) for w in worst) + "\n")
            try:
                answer, raw = self.proposer.propose(i + 1, text, images, config_dict)
            except RuntimeError as error:
                answer, raw = {}, str(error)
            new_dict, accepted, rejected = apply_changes(config_dict, answer.get("changes", {}))
            attempts.append({"raw": raw, "reason": answer.get("reason"), "accepted": accepted, "rejected": rejected})
            for path, why in rejected.items():
                self.log(f"  rejected {path}: {why}")
            if accepted:
                break
            feedback = "No change was accepted. Rejected: " + json.dumps(rejected) + ". Propose valid changes."
        _write_json(folder / "proposal.json", {"attempts": attempts, "accepted": accepted,
                                               "usage_so_far": getattr(self.model, "usage", None)})
        reason = attempts[-1]["reason"] or ""
        self.log(f"proposal for iteration {i + 1}: {json.dumps(accepted) if accepted else 'no accepted change, config unchanged'}")
        self.log(f"  reason: {reason}")
        return new_dict, accepted, reason

    def finish(self) -> None:
        frame = report.write_summary(self.rows, self.root / "summary.csv")
        report.plot_scores(frame, self.root / "scores_per_iteration.png")
        strip = []
        for i in range(len(self.rows)):
            judged = {}
            path = self.root / f"iter_{i:02d}" / "judge.jsonl"
            for line in path.read_text().splitlines():
                record = json.loads(line)
                judged[record["synthetic_anomaly_id"]] = record
            row = []
            for sid in self.strip_ids:
                panel = self.root / f"iter_{i:02d}" / "panels" / f"{sid}.png"
                verdict = judged.get(sid, {})
                caption = f"realism {verdict.get('realism')}, placement {verdict.get('placement')}"
                row.append((panel if panel.is_file() else None, caption))
            strip.append(row)
        if self.strip_ids:
            report.image_strip(strip, self.root / "image_strip.png")
        if self.model is not None:
            _write_json(self.root / "llm_usage.json", self.model.usage)
        self.log("")
        self.log(f"done: {self.root / 'summary.csv'}, scores_per_iteration.png, image_strip.png")


def parse_arguments(argv=None) -> LoopSettings:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    defaults = LoopSettings()
    for field in dataclasses.fields(LoopSettings):
        if field.name == "dry_run":
            continue
        default = getattr(defaults, field.name)
        kind = type(default) if default is not None else str
        kwargs = {"choices": CATEGORIES} if field.name == "category" else {}
        parser.add_argument("--" + field.name.replace("_", "-"), type=kind, default=default, **kwargs)
    parser.add_argument("--real", action="store_true", help="call OpenAI (default: dry run with a fake LLM)")
    args = vars(parser.parse_args(argv))
    real = args.pop("real")
    return LoopSettings(**args, dry_run=not real)


def main(argv=None):
    settings = parse_arguments(argv)
    missing = [f"{name}={folder}" for name, folder in (("MVTECAD2_ROOT", DATASET_ROOT), ("MVTECAD2_OUTPUT", OUTPUT_ROOT))
               if not Path(folder).is_dir()]
    if missing:
        sys.exit(f"Folder not found: {', '.join(missing)}. Set MVTECAD2_ROOT (dataset folder) and "
                 "MVTECAD2_OUTPUT (results folder) to existing folders.")
    loop = Loop(settings)
    try:
        root = loop.run()
    except BaseException:
        # Keep the error in loop.log too, not only in the terminal.
        loop.log(traceback.format_exc())
        raise
    print(root)


if __name__ == "__main__":
    sys.exit(main())
