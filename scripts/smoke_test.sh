#!/bin/bash
# Build check without GPU: ComfyUI starts, all custom nodes load, models are in place.
set -euo pipefail

grep -q "/post_start.sh" /start.sh || { echo "base image /start.sh does not run /post_start.sh"; exit 1; }

cd "${COMFYUI_DIR:-/opt/ComfyUI}"
for f in inpaint/MAT_Places512_G_fp16.safetensors \
         upscale_models/4x-UltraSharp.pth \
         upscale_models/Real_HAT_GAN_sharper.pth \
         upscale_models/OmniSR_X2_DIV2K.safetensors \
         upscale_models/OmniSR_X3_DIV2K.safetensors \
         upscale_models/OmniSR_X4_DIV2K.safetensors; do
    test -s "models/$f" || { echo "missing model: $f"; exit 1; }
done

python main.py --cpu --enable-manager --quick-test-for-ci 2>&1 | tee /tmp/comfyui.log
if grep -q "IMPORT FAILED" /tmp/comfyui.log; then
    echo "a custom node failed to load"
    exit 1
fi
echo "Smoke test passed."
