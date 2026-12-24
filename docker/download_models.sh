#!/usr/bin/env bash
# download_models.sh — Download all models required by the quickymesh Docker containers.
#
# All workflows (FLUX, ControlNet restyle, and Trellis) run inside the
# comfyui-trellis container, so all models go into TRELLIS_MODELS_DIR.
#
# Run this once before starting the containers for the first time.
# Models are large (~29 GB total by default) and are NOT included in the repo.
#
# Usage:
#   bash docker/download_models.sh              # download everything
#   bash docker/download_models.sh flux         # FLUX.2 klein 4B only (default local backend)
#   bash docker/download_models.sh flux-dev     # FLUX.1-dev FP8 only (optional, non-commercial)
#   bash docker/download_models.sh restyle      # ControlNet restyle models only
#   bash docker/download_models.sh trellis      # ComfyUI native Trellis2 + DINOv3 + BiRefNet (~8.5 GB)
#
# The optional FLUX.1-dev weights require a HuggingFace account and license
# acceptance at:
#   https://huggingface.co/black-forest-labs/FLUX.1-dev
# Log in first:  hf auth login
#
# Model destination controlled by docker/.env:
#   TRELLIS_MODELS_DIR — mounted into the comfyui-trellis container at /app/models
#   (defaults to docker/models/trellis if not set)
#
# Requirements: pip install huggingface_hub

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Load docker/.env if present so TRELLIS_MODELS_DIR can be overridden
[[ -f "$SCRIPT_DIR/.env" ]] && set -a && source "$SCRIPT_DIR/.env" && set +a

# Default to repo-relative path if env var not set
TRELLIS_MODELS_DIR="${TRELLIS_MODELS_DIR:-$SCRIPT_DIR/models/trellis}"

# ---- helpers ---------------------------------------------------------------

# huggingface_hub 1.0 replaced huggingface-cli with hf; older installs only have
# the former.
HF_CLI=hf

check_hf_cli() {
  if command -v hf &>/dev/null; then
    return
  fi
  if command -v huggingface-cli &>/dev/null; then
    HF_CLI=huggingface-cli
    return
  fi
  echo "Installing huggingface_hub ..."
  pip install -q "huggingface_hub>=1.0"
}

hf_download() {
  local repo="$1"
  local local_dir="$2"
  local filename="${3:-}"   # optional: single file within the repo

  echo "  Downloading $repo${filename:+ ($filename)} ..."
  if [[ -n "$filename" ]]; then
    "$HF_CLI" download "$repo" "$filename" --local-dir "$local_dir"
  else
    "$HF_CLI" download "$repo" --local-dir "$local_dir"
  fi
}

# ---- FLUX.2 [klein] 4B (~12.5 GB, Apache-2.0) -------------------------------
# Used by: comfyui-trellis container, flux2_klein_4b.json workflow

# Download one file of a repo to an exact path (repo sub-folders are dropped).
hf_fetch_file() {
  local repo="$1" file="$2" dest_dir="$3"
  local name="${file##*/}"
  if [[ -f "$dest_dir/$name" ]]; then
    echo "  $name already present, skipping."
    return
  fi
  local tmp="$TRELLIS_MODELS_DIR/.download"
  mkdir -p "$dest_dir" "$tmp"
  hf_download "$repo" "$tmp" "$file"
  mv "$tmp/$file" "$dest_dir/$name"
}

download_flux() {
  echo ""
  echo "==> FLUX.2 [klein] 4B (~12.5 GB) → $TRELLIS_MODELS_DIR"

  hf_fetch_file "black-forest-labs/FLUX.2-klein-4b-fp8" \
    "flux-2-klein-4b-fp8.safetensors" \
    "$TRELLIS_MODELS_DIR/diffusion_models"
  hf_fetch_file "Comfy-Org/flux2-klein-4B" \
    "split_files/text_encoders/qwen_3_4b.safetensors" \
    "$TRELLIS_MODELS_DIR/text_encoders"
  hf_fetch_file "Comfy-Org/flux2-klein-4B" \
    "split_files/vae/flux2-vae.safetensors" \
    "$TRELLIS_MODELS_DIR/vae"

  echo "  FLUX.2 klein done."
}

# ---- FLUX.1-dev FP8 (~17 GB, non-commercial, optional) ----------------------
# Used by: flux_dev_fp8.json workflow when LOCAL_CONCEPT_MODEL=flux1_dev

download_flux_dev() {
  echo ""
  echo "==> FLUX.1-dev FP8 (~17 GB) → $TRELLIS_MODELS_DIR/checkpoints"

  local ckpt_dir="$TRELLIS_MODELS_DIR/checkpoints"
  mkdir -p "$ckpt_dir"

  if [[ -f "$ckpt_dir/flux1-dev-fp8.safetensors" ]]; then
    echo "  flux1-dev-fp8.safetensors already present, skipping."
  else
    hf_download \
      "Comfy-Org/flux1-dev" \
      "$ckpt_dir" \
      "flux1-dev-fp8.safetensors"
  fi

  echo "  FLUX.1-dev done."
}

# ---- ControlNet restyle models (~8 GB) -------------------------------------
# Used by: comfyui-trellis container, controlnet_restyle.json workflow

download_restyle() {
  echo ""
  echo "==> ControlNet restyle models (~8 GB) → $TRELLIS_MODELS_DIR"

  local ckpt_dir="$TRELLIS_MODELS_DIR/checkpoints"
  local cn_dir="$TRELLIS_MODELS_DIR/controlnet"
  mkdir -p "$ckpt_dir" "$cn_dir"

  if [[ -f "$ckpt_dir/Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors" ]]; then
    echo "  Juggernaut-XL v9 already present, skipping."
  else
    hf_download \
      "RunDiffusion/Juggernaut-XL-v9" \
      "$ckpt_dir" \
      "Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors"
  fi

  if [[ -f "$cn_dir/controlnet-canny-sdxl-1.0.safetensors" ]]; then
    echo "  controlnet-canny-sdxl-1.0 already present, skipping."
  else
    hf_download \
      "xinsir/controlnet-canny-sdxl-1.0" \
      "$cn_dir" \
      "diffusion_pytorch_model.safetensors"
    mv "$cn_dir/diffusion_pytorch_model.safetensors" \
       "$cn_dir/controlnet-canny-sdxl-1.0.safetensors"
  fi

  echo "  Restyle done."
}

# ---- Trellis2 native ComfyUI models (~8.5 GB) -------------------------------
# Used by: comfyui-trellis container, trellis_generate.json + trellis_texture.json

download_trellis() {
  echo ""
  echo "==> ComfyUI native Trellis2 models (~8.5 GB) → $TRELLIS_MODELS_DIR"

  hf_fetch_file "Comfy-Org/TRELLIS.2" \
    "diffusion_models/trellis_2_int8_convrot.safetensors" \
    "$TRELLIS_MODELS_DIR/diffusion_models"
  hf_fetch_file "Comfy-Org/Pixal3D" \
    "vae/trellis_2_shape_vae_bf16.safetensors" \
    "$TRELLIS_MODELS_DIR/vae"
  hf_fetch_file "Comfy-Org/Pixal3D" \
    "vae/trellis_2_texture_vae_bf16.safetensors" \
    "$TRELLIS_MODELS_DIR/vae"
  hf_fetch_file "Comfy-Org/Pixal3D" \
    "clip_vision/dino_v3_L_naf_fp32.safetensors" \
    "$TRELLIS_MODELS_DIR/clip_vision"
  hf_fetch_file "Comfy-Org/BiRefNet" \
    "background_removal/birefnet.safetensors" \
    "$TRELLIS_MODELS_DIR/background_removal"

  echo "  Trellis2 done."
}

# ---- main ------------------------------------------------------------------

check_hf_cli

TARGET="${1:-all}"

case "$TARGET" in
  flux)    download_flux ;;
  flux-dev) download_flux_dev ;;
  restyle) download_restyle ;;
  trellis) download_trellis ;;
  all)     download_flux; download_restyle; download_trellis ;;
  *)
    echo "Unknown target: $TARGET"
    echo "Usage: bash docker/download_models.sh [flux|flux-dev|restyle|trellis|all]"
    exit 1
    ;;
esac

echo ""
echo "==> All done."
echo ""
echo "Next steps:"
echo "  1. Copy docker/.env.example to docker/.env and set TRELLIS_MODELS_DIR"
echo "     if you downloaded to a custom location."
echo "  2. cd docker && docker compose up comfyui-trellis"
