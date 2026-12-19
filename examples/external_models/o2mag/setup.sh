#!/usr/bin/env bash
# Installs O2MAG for O2MAG_2D into <external models folder>/o2mag: the code at a
# pinned commit, its own Python 3.10 environment and Stable Diffusion 1.5
# (about 5.5 GB).
#
#   examples/external_models/o2mag/setup.sh [external models folder]
#
# The folder defaults to external_models/ in the repository and must match
# generation.external_models_dir. Needs git, curl and Python 3 with pip; uv
# is installed into the O2MAG folder if it is missing, and fetches Python 3.10.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "$here/../../.." && pwd)"
models_dir="${1:-$project_root/external_models}"
target="$models_dir/o2mag"
# The original code; the pipeline passes its prompts and settings as arguments.
repository=https://github.com/echrao/O2MAG
commit=ff4d67827d6a0baf019de0d549b63f5ebf20aa61

if [[ ! -d "$target/.git" ]]; then
    mkdir -p "$models_dir"
    git clone "$repository" "$target"
fi
git -C "$target" remote set-url origin "$repository"
git -C "$target" fetch --quiet origin
git -C "$target" checkout --detach "$commit"

uv_exe="$(command -v uv || true)"
if [[ -z "$uv_exe" ]]; then
    uv_exe="$target/.tools/uv/bin/uv"
    if [[ ! -x "$uv_exe" ]]; then
        python3 -m pip install --target "$target/.tools/uv" uv==0.13.6
    fi
fi
if [[ ! -x "$target/.venv/bin/python" ]]; then
    "$uv_exe" venv --python 3.10 "$target/.venv"
fi
"$uv_exe" pip install --python "$target/.venv/bin/python" -r "$here/requirements.lock"

download() {
    local url="$1" file="$2"
    [[ -f "$file" ]] && return
    mkdir -p "$(dirname -- "$file")"
    curl --fail --location --continue-at - --output "$file.part" "$url"
    mv "$file.part" "$file"
}
# cuDNN 8 opens libcuda.so, which some containers only provide as libcuda.so.1;
# the worker finds this link through LD_LIBRARY_PATH.
libcuda="$(ldconfig -p | awk '$1 == "libcuda.so.1" {print $NF; exit}')"
if [[ -n "$libcuda" ]] && ! ldconfig -p | awk '$1 == "libcuda.so" {found=1} END {exit !found}'; then
    mkdir -p "$target/.libs"
    ln -sfn "$libcuda" "$target/.libs/libcuda.so"
fi

# Stable Diffusion 1.5 in the diffusers folder layout, full-precision weights only.
# O2MAG's prompt tuning loads the whole pipeline, safety checker included.
stable_diffusion="https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/resolve/main"
for file in \
    model_index.json \
    feature_extractor/preprocessor_config.json \
    safety_checker/config.json \
    safety_checker/model.safetensors \
    scheduler/scheduler_config.json \
    text_encoder/config.json \
    text_encoder/model.safetensors \
    tokenizer/merges.txt \
    tokenizer/special_tokens_map.json \
    tokenizer/tokenizer_config.json \
    tokenizer/vocab.json \
    unet/config.json \
    unet/diffusion_pytorch_model.safetensors \
    vae/config.json \
    vae/diffusion_pytorch_model.safetensors; do
    download "$stable_diffusion/$file" "$target/checkpoint/stable-diffusion-v1-5/$file"
done

"$target/.venv/bin/python" -c 'import torch, diffusers; print("O2MAG runtime OK: torch", torch.__version__, "diffusers", diffusers.__version__, "CUDA", torch.cuda.is_available())'
echo "O2MAG installed in $target"
