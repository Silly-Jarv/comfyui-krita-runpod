# ComfyUI for Runpod, ready for the Krita AI Diffusion plugin.
# One Dockerfile for all CUDA variants; the base image comes from cuda-matrix.json.

ARG BASE_IMAGE=runpod/pytorch:3.0.0-cu1300-torch2150-ubuntu2404
FROM ${BASE_IMAGE}

# ComfyUI release tag (set by the workflow to the latest official release)
ARG COMFYUI_REF=master
# Where the pod fetches the current downloader and notebook at start
ARG WORKSPACE_REPO_RAW=""

ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    COMFYUI_DIR=/opt/ComfyUI \
    WORKSPACE_REPO_RAW=${WORKSPACE_REPO_RAW} \
    JUPYTER_PASSWORD=password

# Libraries needed by OpenCV-based nodes
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

COPY nodes.txt scripts/install_nodes.py /opt/scripts/

# ComfyUI, ComfyUI-Manager and the custom nodes.
# torch, torchvision, torchaudio, xformers and triton from the base image are never replaced.
RUN git clone --depth 1 --branch "${COMFYUI_REF}" https://github.com/Comfy-Org/ComfyUI.git "${COMFYUI_DIR}" \
 && python /opt/scripts/install_nodes.py "${COMFYUI_DIR}" /opt/scripts/nodes.txt

# Models the Krita plugin needs for every model family: inpaint and upscalers
RUN set -e; cd "${COMFYUI_DIR}/models"; mkdir -p inpaint upscale_models; \
    get() { curl -fL --retry 3 --retry-delay 5 -o "$1" "$2"; }; \
    get inpaint/MAT_Places512_G_fp16.safetensors        https://huggingface.co/Acly/MAT/resolve/main/MAT_Places512_G_fp16.safetensors; \
    get upscale_models/2x_DF2K_Redux_RealPLKSRLayerNorm_450k_fp16.safetensors https://huggingface.co/Acly/PLKSR/resolve/main/2x_DF2K_Redux_RealPLKSRLayerNorm_450k_fp16.safetensors; \
    get upscale_models/4x_DF2K_Redux_RealPLKSRLayerNorm_50k_fp16.safetensors  https://huggingface.co/Acly/PLKSR/resolve/main/4x_DF2K_Redux_RealPLKSRLayerNorm_50k_fp16.safetensors; \
    get upscale_models/HAT_SRx4_ImageNet-pretrain.pth                          https://huggingface.co/Acly/hat/resolve/main/HAT_SRx4_ImageNet-pretrain.pth; \
    get upscale_models/Real_HAT_GAN_sharper.pth                                https://huggingface.co/Acly/hat/resolve/main/Real_HAT_GAN_sharper.pth

# Fallback copies of the workspace files, used when GitHub is not reachable at pod start
COPY workspace/ /opt/workspace-defaults/
COPY scripts/post_start.sh /post_start.sh
COPY scripts/smoke_test.sh /opt/scripts/smoke_test.sh
RUN chmod +x /post_start.sh /opt/scripts/smoke_test.sh

EXPOSE 8188
WORKDIR /workspace

# Runpod's /start.sh starts SSH and JupyterLab, then runs /post_start.sh (ComfyUI)
CMD ["/start.sh"]
