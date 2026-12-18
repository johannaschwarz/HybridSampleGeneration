#!/usr/bin/env bash
# Installs TF-IDG for TFIDG_2D into <external models folder>/tfidg: the code at
# a pinned commit, its own Python 3.8 environment and the two
# checkpoints (about 21 GB).
#
#   examples/external_models/tfidg/setup.sh [external models folder]
#
# The folder defaults to external_models/ in the repository and must match
# generation.external_models_dir. Needs git, curl and Python 3 with pip; uv
# is installed into the TF-IDG folder if it is missing, and fetches Python 3.8.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "$here/../../.." && pwd)"
models_dir="${1:-$project_root/external_models}"
target="$models_dir/tfidg"
# Fork of https://github.com/rubymiaomiao/TF-IDG (579994c) whose only change makes
# the guidance scale, eta and Tn settable.
repository=https://github.com/johannaschwarz/TF-IDG
commit=afab2191a747752085d412149b6f7de92e47a6fa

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
    "$uv_exe" venv --python 3.8 "$target/.venv"
fi
# pyemd builds against NumPy, so the build tools come first.
"$uv_exe" pip install --python "$target/.venv/bin/python" \
    setuptools==66.0.0 wheel==0.45.1 cython==3.0.6 numpy==1.23.1
"$uv_exe" pip install --no-build-isolation --python "$target/.venv/bin/python" -r "$here/requirements.lock"

download() {
    local url="$1" file="$2"
    [[ -f "$file" ]] && return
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

mkdir -p "$target/checkpoint"
download "https://huggingface.co/spaces/xichenhku/AnyDoor/resolve/main/epoch%3D1-step%3D8687.ckpt" \
    "$target/checkpoint/epoch=1-step=8687.ckpt"
download "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitg14/dinov2_vitg14_pretrain.pth" \
    "$target/checkpoint/dinov2_vitg14_pretrain.pth"

"$target/.venv/bin/python" -c 'import torch, xformers; print("TF-IDG runtime OK: torch", torch.__version__, "CUDA", torch.cuda.is_available())'
echo "TF-IDG installed in $target"
