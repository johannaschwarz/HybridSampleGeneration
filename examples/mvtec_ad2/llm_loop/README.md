# LLM configuration loop

Runs the hybrid generator for a fixed number of iterations on one MVTec AD 2
category. Each iteration trains the VAE with the current training setup (or
reuses one trained with the same setup), generates variations of the same real
anomalies with the current configuration and scores them; an LLM then judges the images and
proposes the next configuration as a small change set. Iteration 0 uses the
category's default configuration.

```bash
pip install -e ".[examples]" lpips openai
# Dataset folder and results folder (trained VAEs are cached there too).
export MVTECAD2_ROOT=/path/to/mvtec_ad2 MVTECAD2_OUTPUT=/path/to/results
# Dry run: a deterministic stand-in replaces the LLM, no network access.
python -m examples.mvtec_ad2.llm_loop.run --category vial
# Real run with an OpenAI model.
python -m examples.mvtec_ad2.llm_loop.run --category vial --real  # model gpt-6-luna, change with --model
```

The OpenAI key is read from `--api-key-file` (JSON field `OpenAIKey`) or
`OPENAI_API_KEY`. Other settings: `--iterations`, `--slots` (variations per
iteration), `--controls` (healthy images), `--source-variant`, `--train-trials` and
`--train-epochs` (VAE training budget, default 5 trials x 400 epochs), `--vae-cache`,
`--output`, `--reasoning-effort` (proposer), `--judge-reasoning-effort`, `--image-detail`; see `--help`.

**Scores per iteration.** Outlier rate (ROI GLCM differences outside the
limits of iteration 0), IC-LPIPS between variations of the same real anomaly,
and the LLM judge's realism and mask fit (0-5). A size guard flags iterations
whose mask areas drift from iteration 0.

**What the LLM may change.** Only the parameters in `search_space.py`, within
their ranges (generation, shape-only mask transforms, matching, fusion) and the
VAE training setup (`vae.*`: a fixed value or an Optuna search range per
parameter). The anomaly size, size-changing mask transforms, the training
budget and the evaluation settings are locked. Every proposal is validated before it is used.

**Output** (`<output>/<category>/llm_loop/<run id>/`): one folder per iteration
(configuration, changes, scores, judge answers, prompt, panels, generator study),
`summary.csv`, `scores_per_iteration.png` and `image_strip.png`.
