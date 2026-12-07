# LLM configuration loop

Runs the hybrid generator for a fixed number of iterations on one MVTec AD 2
category. Each iteration trains the VAE with the current training setup (or
reuses one trained with the same setup), generates variations of the same real
anomalies with the current configuration and scores them; an LLM then judges the images and
proposes the next configuration as a small change set. Iteration 0 uses the
category's default configuration.

```bash
pip install -e ".[examples]" lpips openai
# Dry run: a deterministic stand-in replaces the LLM, no network access.
python -m examples.mvtec_ad2.llm_loop.run --category vial
# Real run with an OpenAI model.
python -m examples.mvtec_ad2.llm_loop.run --category vial --real  # model gpt-6-luna, change with --model
```

The dataset and results folders come from `MVTECAD2_ROOT` and `MVTECAD2_OUTPUT`,
else `~/annosynth/data/mvtec_ad2` and `~/annosynth/results/mvtec_ad2`; trained
VAEs are cached in the results folder. The OpenAI key is read from
`--api-key-file` (JSON field `OpenAIKey`) or `OPENAI_API_KEY`. Other settings:
`--iterations`, `--slots` (variations per iteration), `--controls` (healthy
images), `--train-trials` and `--train-epochs` (VAE training budget, default 5
trials x 400 epochs, no early stopping), `--vae-cache`, `--output`,
`--reasoning-effort` (proposer), `--judge-reasoning-effort`, `--image-detail`;
see `--help`.

**Slots and placement.** The sources are the training-partition defect photos
(acquisition variant `regular`). The slots are spread over these defects; a
defect with two slots gets two variations of its largest piece. Every variation
is placed into its own healthy image (one anomaly per image).

**Scores per iteration.** Outlier rate (share of defects whose ROI GLCM
differences to their real source lie outside the limits of iteration 0),
IC-LPIPS between variations of the same real anomaly, and the LLM judge's
realism (crop around the defect) and placement (whole image with a box around
the defect: plausible place and orientation on the part), each 0-5. The
proposer sees one line per round with these scores, the VAE validation loss,
the values the used trial picked and the changes, plus the judge critiques and
two panels: the anomaly with the lowest realism and the one with the lowest
placement. The cutout metrics stay in each iteration's `metric_diffs.csv`.

**What the LLM may change.** Only the parameters in `search_space.py`, within
their ranges (generation, shape-only mask transforms, matching, fusion) and the
VAE training setup (`vae.*`: a fixed value or an Optuna search range per
parameter). The anomaly size, size-changing mask transforms, the training
budget and the evaluation settings are locked. Every proposal is validated before it is used.

**Output** (`<output>/<category>/llm_loop/<run id>/`): one folder per iteration
(configuration, changes, scores, judge answers, prompt, panels, generator study),
`summary.csv`, `scores_per_iteration.png` and `image_strip.png`.
