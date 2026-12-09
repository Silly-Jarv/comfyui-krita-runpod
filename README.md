# ComfyUI for Runpod + Krita AI Diffusion

A Docker image for Runpod pods with ComfyUI, the custom nodes needed by the
[Krita AI Diffusion](https://github.com/Acly/krita-ai-diffusion) plugin, JupyterLab and a model downloader.
Made for Illustrious (SDXL) and Krea2 models.

## What's inside

- ComfyUI, latest official release
- Custom nodes: ComfyUI_IPAdapter_plus, comfyui_controlnet_aux, comfyui-inpaint-nodes,
  comfyui-tooling-nodes, ComfyUI-RMBG, Civicomfy, ComfyUI-Manager
- Models: MAT inpaint, 4x-UltraSharp, Real HAT GAN, OmniSR x2 / x3 / x4
- JupyterLab with the model downloader (`download_models.ipynb`)

Checkpoints, LoRAs, ControlNets, VAEs and text encoders are not in the image.
Download them after the pod has started.

## Image tags

| Tag | CUDA | PyTorch |
| --- | --- | --- |
| `ghcr.io/silly-jarv/comfyui-krita-runpod:cu128` | 12.8 | 2.13 |
| `ghcr.io/silly-jarv/comfyui-krita-runpod:cu130` | 13.0 | 2.15 |
| `ghcr.io/silly-jarv/comfyui-krita-runpod:cu132` | 13.2 | 2.15 |

The image is rebuilt every Monday. Each build also gets a dated tag such as `cu130-2026-12-14`,
kept for 4 weeks. If an update breaks something, use the dated tag of an earlier build.

When renting a pod, pick a machine whose CUDA version is at least the one of the tag.

## Runpod template

| Field | Value |
| --- | --- |
| Container image | `ghcr.io/silly-jarv/comfyui-krita-runpod:cu130` |
| Container disk | 100 GB |
| Volume disk | 0 GB |
| HTTP ports | `8188` (ComfyUI), `8888` (JupyterLab) |
| TCP ports | `22` (SSH) |

Environment variables:

| Variable | Purpose |
| --- | --- |
| `CIVITAI_TOKEN={{ RUNPOD_SECRET_civitai_token }}` | Civitai API key for downloads (downloader and Civicomfy) |
| `HF_TOKEN={{ RUNPOD_SECRET_huggingface_token }}` | optional, for gated Hugging Face models |
| `MODELS_URL={{ RUNPOD_SECRET_models_url }}` | optional, raw link to your own model list |
| `AUTO_DOWNLOAD=true` | optional, download the model list at pod start |
| `COMFYUI_ARGS` | optional, extra [ComfyUI arguments](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/cli_args.py) |
| `JUPYTER_PASSWORD` | optional, JupyterLab password (default: `password`) |

Create the secrets once under **Secrets** in the Runpod console.

Without a volume, everything you download is lost when the pod is stopped.

## Downloading models

1. Copy [`workspace/models.py`](workspace/models.py) to a place that serves it as plain text,
   for example a secret GitHub Gist, and add your models.
2. Store the raw link as Runpod secret `models_url` (for a Gist, use the link without the
   revision ID: `.../raw/models.py`).
3. At pod start the list is saved as `/workspace/models.py`.
4. In JupyterLab, run `download_models.ipynb`, or set `AUTO_DOWNLOAD=true`.

If the list cannot be used, the reason is written to `/workspace/MODELS_URL_ERROR.txt`.

Entries look like `("file.safetensors", "https://...")`. Put `#` in front of an entry to skip it.
Categories: `checkpoint`, `lora`, `vae`, `controlnet`, `diffusion_models`, `text_encoders`, `upscale`,
`inpaint`, `clip_vision`, `embeddings`, `ipadapter`.

## Connecting Krita

1. Start the pod and download at least one model set:
   - Illustrious: a checkpoint
   - Krea2: diffusion model, text encoder `qwen3vl_4b_fp8_scaled.safetensors` and
     VAE `qwen_image_vae.safetensors`
2. In Runpod, open **Connect** and copy the address of port 8188
   (`https://<pod-id>-8188.proxy.runpod.net`).
3. In Krita: **AI Image Generation → Settings → Connection → Custom Server**, paste the address, **Connect**.

## Security

ComfyUI has no password. Anyone with the pod's 8188 address can use it.
JupyterLab uses the default password `password` unless you set your own with `JUPYTER_PASSWORD`.
Don't share the addresses and stop the pod when you are done.
Give the Civitai API key only the permissions you need for downloads.

## Changing the image

| File | Effect |
| --- | --- |
| `nodes.txt` | custom nodes, one Git URL per line |
| `cuda-matrix.json` | CUDA variants and their base images |
| `workspace/` | downloader, notebook, list template; used at the next pod start, no rebuild |

Changes outside `workspace/` start a new build. A build can also be started by hand under
**Actions → Build image → Run workflow**.

After the very first build, make the image public once:
**Packages → comfyui-krita-runpod → Package settings → Change visibility → Public**.
