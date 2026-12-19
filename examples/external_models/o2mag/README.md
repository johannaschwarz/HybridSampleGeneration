# O2MAG

[O2MAG](https://github.com/echrao/O2MAG) (One-to-More Anomaly Generation, Rao et
al., CVPR 2026) as the generator `O2MAG_2D`. It needs no training: for each
variant it moves the real defect into the target mask on a background with
Stable Diffusion 1.5 and attention control. It gets the same 128-pixel cutout of
the real anomaly as the VAE, and the pipeline stores its result like a VAE
variant.

O2MAG runs in its own Python 3.10 environment. The pipeline starts it once per
generation run and talks to it through `worker.py`.

## How it is used

For each variant, O2MAG gets the real defect (the reference) with its mask, the
background and the target mask, all scaled from 128 to 512 pixels:

1. **Prompt tuning.** O2MAG first tunes the text embedding of the defect prompt
   on the reference for `tuning_steps` steps (default 500). The result is saved
   in `<external models folder>/o2mag/embeddings/`, named after a hash of the
   reference pixels, the prompts and the tuning settings, so the other variants
   of the same defect and later runs reuse it. `tuning_steps = 0` skips the
   tuning and uses the plain prompt.
2. **Generation.** O2MAG inverts the reference and the background into noise and
   denoises the background again, while the pixels inside the target mask copy
   the reference's defect. Outside the mask, the background is kept. The
   result does not depend on a seed: variants differ only by their target masks.

The prompts are fixed in `generation/diffusion/o2mag/model.py`, in the order of
O2MAG's own scripts:

| Prompt     | Text                                                      |
|------------|-----------------------------------------------------------|
| reference  | `a photo of a defect on a <object_name>`                  |
| background | depends on `generation.background`: `a plain, uniform surface` for `mean_colour`, empty for others |
| output     | `a photo of a defect on a <object_name>` (tuned embedding) |
| negative   | `intact, smooth surface, pristine, flawless, clean, perfect condition` |

Inside the target mask, attention to the word `defect` is boosted (factor 100).

## Setup

```bash
examples/external_models/o2mag/setup.sh [external models folder]
```

The script installs into `<external models folder>/o2mag` (default:
`external_models/` in the repository, ignored by git):

- the O2MAG code from [echrao/O2MAG](https://github.com/echrao/O2MAG) at commit
  `ff4d678`, unchanged. O2MAG has no license, so it is cloned and not copied into
  this repository,
- a Python 3.10 environment from `requirements.lock` (torch 2.1.2 with CUDA 12.1,
  diffusers 0.29.2),
- Stable Diffusion 1.5 from
  [stable-diffusion-v1-5/stable-diffusion-v1-5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)
  (about 5.5 GB).

It needs `git`, `curl` and Python 3 with pip. If
[uv](https://docs.astral.sh/uv/) is not installed, the script installs it into
`o2mag/.tools/uv`; uv then downloads Python 3.10 for the environment. If you
install into another folder, set the same folder in
`generation.external_models_dir`.

## Run

```bash
# Settings and train split of the MVTec AD 2 example
python -m examples.external_models.o2mag.run --category wallplugs

# Quick test: first defect image, one variant
python -m examples.external_models.o2mag.run --category wallplugs --defects 1 --variants 1
```

It reads `MVTECAD2_ROOT` and writes to
`MVTECAD2_OUTPUT/<category>/o2mag_generation`. Options:

- `--object-name NAME`: the object in the prompt (default: from the category,
  for example `wall plug` for `wallplugs`)
- `--variants N`: variants per real anomaly (default: the category setting)
- `--defects N`: only the first N defect images, for a quick test
- `--external-models-dir PATH`: the folder O2MAG was installed into

O2MAG's own inputs and output are saved as PNG images in
`<study folder>/o2mag_outputs/<real anomaly>_<n>/`: `reference.png` (cutout
with the real anomaly outlined), `background.png`, `target_mask.png`,
`o2mag_output.png` and `info.json` (prompts, settings and whether the tuned
embedding came from the cache). Elsewhere, set
`config.model.parameters.output_dir` for the same.

O2MAG runs on the GPU that `CUDA_VISIBLE_DEVICES` selects. It needs about 24 GB
of GPU memory, which does not fit a 12 GB card.

## In your own configuration

```python
config.model.set_model("O2MAG_2D")
config.model.parameters.object_name = "wall plug"
config.generation.external_models_dir = "/path/to/external_models"
config.generation.background = "mean_colour"
generator.load_generator()  # instead of train_generator()
```
