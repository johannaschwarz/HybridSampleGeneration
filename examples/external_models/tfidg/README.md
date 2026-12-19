# TF-IDG

[TF-IDG](https://github.com/rubymiaomiao/TF-IDG) (Training-Free Industrial
Defect Generation, ICCV 2025) as the generator `TFIDG_2D`. It needs no training:
for each variant it paints the real defect onto a background. It gets the same
128-pixel cutout of the real anomaly as the VAE, and the pipeline stores its
result like a VAE variant.

TF-IDG runs in its own Python 3.8 environment. The pipeline starts it once per
generation run and talks to it through `worker.py`.

## Setup

```bash
examples/external_models/tfidg/setup.sh [external models folder]
```

The script installs into `<external models folder>/tfidg` (default:
`external_models/` in the repository, ignored by git):

- the TF-IDG code from [johannaschwarz/TF-IDG](https://github.com/johannaschwarz/TF-IDG)
  at commit `afab219`: the original `579994c` plus one change that makes the
  guidance scale, eta and Tn settable (`config.model.parameters`; defaults 4.5,
  0.02 and 30). TF-IDG has no license, so it is cloned and not copied into this
  repository,
- a Python 3.8 environment from `requirements.lock`,
- the AnyDoor checkpoint (16.8 GB) and DINOv2 ViT-g/14 (4.5 GB).

It needs `git`, `curl` and Python 3 with pip. If
[uv](https://docs.astral.sh/uv/) is not installed, the script installs it into
`tfidg/.tools/uv`; uv then downloads Python 3.8 for the environment. If you install into
another folder, set the same folder in `generation.external_models_dir`.

## Run

```bash
# MVTec AD 2: settings and train split of the MVTec AD 2 example
python -m examples.external_models.tfidg.run --dataset mvtec_ad2 --category vial

# The same data with the cVAE (trained with the category's training settings)
python -m examples.external_models.tfidg.run --dataset mvtec_ad2 --category vial \
    --model cVAE_ConvNeXt_2D

# MVTec AD: annotated test defects, hybrids in the first healthy train image
python -m examples.external_models.tfidg.run --dataset mvtec_ad --category hazelnut \
    --data-root /path/to/mvtec_ad
```

MVTec AD 2 reads `MVTECAD2_ROOT` and writes to
`MVTECAD2_OUTPUT/<category>/tfidg_generation` (or `cvae_generation`). MVTec AD
uses the MVTec AD 2 defaults with 128-pixel RGB cutouts. Options:

- `--model TFIDG_2D|cVAE_ConvNeXt_2D`: the generator (default `TFIDG_2D`)
- `--variants N`: variants per real anomaly (default: the category setting)
- `--defects N`: only the first N defect images, for a quick test
- `--external-models-dir PATH`: the folder TF-IDG was installed into
- MVTec AD only: `--data-root` (or `MVTEC_AD_ROOT`), `--output` (study folder,
  default `results/mvtec_ad/<category>/<model>_generation`) and `--controls N`
  (healthy train images that receive hybrids, default 1)

TF-IDG's own inputs and output are saved as PNG images in
`<study folder>/tfidg_outputs/<real anomaly>_<n>/`: `reference.png` (cutout
with the real anomaly outlined), `background.png`, `target_mask.png`,
`tfidg_output.png` and `info.json` (seed and settings). Elsewhere, set
`config.model.parameters.output_dir` for the same.

TF-IDG runs on the GPU that `CUDA_VISIBLE_DEVICES` selects. It loads the full
AnyDoor checkpoint onto the GPU, which does not fit a 12 GB card.

## In your own configuration

```python
config.model.set_model("TFIDG_2D")
config.generation.external_models_dir = "/path/to/external_models"
config.generation.background = "mean_colour"
generator.load_generator()  # instead of train_generator()
```
