"""Settings of one loop run (all overridable from the command line)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from examples.mvtec_ad2.settings import OUTPUT_ROOT, study_folder


@dataclass
class LoopSettings:
    category: str = "vial"
    # Number of configurations tried; iteration 0 uses the default configuration of the category.
    iterations: int = 5
    # Synthetic anomalies per iteration (one variation per slot, see sources.py);
    # each is placed into its own healthy image.
    slots: int = 15
    # Healthy train images the synthetic anomalies are placed into (one anomaly each).
    controls: int = 15
    # VAE training, the same for every iteration (and for a human-made configuration):
    # Optuna trials per training and the epochs of each trial (no early stopping).
    train_trials: int = 5
    train_epochs: int = 400
    # Healthy images ingested with the training defects (unused by the training itself).
    train_controls: int = 5
    # Trained VAEs, one folder per training setup (default: <MVTECAD2_OUTPUT>/<category>/llm_loop_vae_cache).
    vae_cache: str | None = None
    # Output root of the run (default: <MVTECAD2_OUTPUT>/<category>/llm_loop/<run id>).
    output: str | None = None
    # Without --real, a deterministic fake LLM replaces every OpenAI call.
    dry_run: bool = True
    model: str = "gpt-6-luna"
    # Reasoning effort of the proposer and of the image judge.
    reasoning_effort: str = "high"
    judge_reasoning_effort: str = "medium"
    # OpenAI image detail level ("high", "low" or "auto").
    image_detail: str = "low"
    api_key_file: str = "~/annosynth/.config"
    api_key_field: str = "OpenAIKey"
    request_timeout: float = 900.0

    def resolved_vae_cache(self) -> Path:
        return Path(self.vae_cache).expanduser() if self.vae_cache else Path(OUTPUT_ROOT) / self.category / "llm_loop_vae_cache"

    def manifest_path(self) -> Path:
        # Same split file as examples/mvtec_ad2/run.py.
        return Path(study_folder(self.category)) / "split_manifest.json"

    def default_output(self, run_id: str) -> Path:
        return Path(OUTPUT_ROOT) / self.category / "llm_loop" / run_id

    def to_dict(self) -> dict:
        return asdict(self)
