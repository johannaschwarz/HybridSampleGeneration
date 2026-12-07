# LLM configuration loop (prototype)

Runs the hybrid generator several times on one MVTec AD 2 category. After every
run an LLM judges the generated defects and proposes the next configuration as a
small diff. Iteration 0 always uses the unchanged HSG category configuration.

```
iteration i: config_i -> generate 15 variations of fixed real defects -> place + fuse
             -> HSG evaluation (outliers), IC-LPIPS, LLM image judge
             -> LLM proposes {"changes": {...}, "reason": ...} -> config_{i+1}
```

## Commands (server, `~/annosynth/hsg-main`, branch `llm-config-loop`)

The venv in `.venv` was created with (torch from the CUDA 13 index, then the repo):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "torch==2.14.1" torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/bin/python -e ".[examples]" lpips openai matplotlib
```

```bash
export MVTECAD2_ROOT=$HOME/annosynth/data/mvtec_ad2 MVTECAD2_OUTPUT=$HOME/annosynth/results/mvtec_ad2
# 1. Train the VAE once (default category config; needs the GPU). Writes to
#    $MVTECAD2_OUTPUT/vial/hybrid_generation, the folder examples/mvtec_ad2/run.py uses.
.venv/bin/python -m examples.mvtec_ad2.llm_loop.train_vae --category vial
# 2. Dry run: fake judge and proposer, no network.
.venv/bin/python -m examples.mvtec_ad2.llm_loop.run --category vial
# 3. Real run: OpenAI (model --model, default luna; --reasoning-effort, default high).
.venv/bin/python -m examples.mvtec_ad2.llm_loop.run --category vial --real
```

Useful options: `--iterations 5`, `--slots 15`, `--controls 15`,
`--source-variant regular|all`, `--double-slots same_piece|two_pieces`,
`--vae-study <folder>`, `--output <folder>`, `--worst-per-metric 3`,
`--strip-anomalies 4`, `--volume-tolerance 0.25`.
The key is read from `--api-key-file` (default `~/annosynth/.config`, JSON field
`OpenAIKey`), else `OPENAI_API_KEY`; it is never logged or written.

## What stays fixed

* Split: grouped 60/40 split, seed 42 (same file as `examples/mvtec_ad2/run.py`).
  Only training-partition defects are used; validation defects stay held out.
* Sources (`sources.json`): `--slots` variations per iteration spread over the
  `regular` photos of the training defects; defects with the largest pieces get
  the extra slots. `same_piece` gives a defect's extra slot to another variation of
  its largest piece, so IC-LPIPS has groups of variations to compare.
* Controls: the first `--controls` healthy training images.
* VAE: trained once, loaded frozen in every iteration (training.* and model.* locked).
* Seeds: study seed 42 and the per-variant seeds of HSG, identical every iteration.
* Locked parameters: everything not listed in `search_space.py`, in particular
  `extraction.*` (anomaly size), size-changing mask transforms (zoom, stretch,
  local_dilate, local_stretch), `generation.background_threshold`,
  `generation.variants_per_real_anomaly`, `evaluation.*`, `postprocessing.*`
  (report-only in this setup) and image harmonization.

## Scores per iteration

* **Outlier rate** (main HSG score): share of placed anomalies (ROI pairs) whose
  ROI GLCM difference (Contrast, Homogeneity, Energy, Correlation) to the real
  defect lies outside the IQR limits of iteration 0 in at least one metric. The
  limits are frozen in `outlier_limits.json` and written to
  `evaluation.outlier_thresholds` of later iterations. The cutout GLCM outlier
  rate and the median difference per metric are reported as secondary values.
* **IC-LPIPS**: mean pairwise LPIPS (AlexNet) between variations of the same real
  anomaly (cutouts); near 0 means copies.
* **Size guard**: median synthetic/real mask area ratio; an iteration whose ratio
  moved more than `--volume-tolerance` from iteration 0 is flagged (DRIFT) and the
  proposer is told to undo shape changes.
* **Judge** (same LLM): per placed anomaly a crop around it and its target mask,
  returning realism 0-5, mask fit 0-5 and a short critique.

The proposer sees the editable parameters with allowed values, the history of
all rounds, the current scores, all critiques and panels (real | synthetic |
synthetic + mask) of the worst `--worst-per-metric` anomalies per score. Its
changes are merged one by one; locked, unknown, out-of-range or HSG-invalid
changes are rejected (logged), and if none survives it is asked once more.

## Output (`$MVTECAD2_OUTPUT/<category>/llm_loop/<run id>/`)

* `loop.log`, `settings.json`, `sources.json`, `outlier_limits.json`
* `iter_XX/`: `config.json`, `changes.json`, `metrics.json`, `metric_diffs.csv`,
  `judge.jsonl`, `panels/`, `proposer_prompt.md`, `proposal.json` (raw answer,
  accepted and rejected changes), `study/` (the HSG study)
* `summary.csv` (one row per iteration, all scores and changes),
  `scores_per_iteration.png`, `image_strip.png`, `llm_usage.json` (real run)
