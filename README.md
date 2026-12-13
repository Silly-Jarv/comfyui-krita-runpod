# ComfyUI for Runpod + Krita AI Diffusion

A Docker image for Runpod pods with ComfyUI, the custom nodes needed by the
[Krita AI Diffusion](https://github.com/Acly/krita-ai-diffusion) plugin, JupyterLab and a model downloader.
Made for Illustrious (SDXL) and Krea2 models.

## What's inside

- ComfyUI, latest official release
- Custom nodes: ComfyUI_IPAdapter_plus, comfyui_controlnet_aux, comfyui-inpaint-nodes,
  comfyui-tooling-nodes, ComfyUI-RMBG, Civicomfy, ComfyUI-Manager
- Models: MAT inpaint; upscalers RealPLKSR x2 / x4, HAT x4, Real HAT GAN sharper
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

All models you want go into one list, `models.py`. A downloader fetches them into the right
ComfyUI folders, several at a time. Files that are already there are skipped.

### The model list

Each entry is a file name and a download link:

```python
MODELS = {
    "checkpoint": [
        ("my_model.safetensors", "https://civitai.com/api/download/models/123456"),
    ],
    "lora": [
        ("my_lora.safetensors", "https://huggingface.co/user/repo/resolve/main/my_lora.safetensors"),
        # ("not_now.safetensors", "https://..."),   <- skipped, starts with #
    ],
}
```

Categories: `checkpoint`, `lora`, `vae`, `controlnet`, `diffusion_models`, `text_encoders`,
`upscale`, `inpaint`, `clip_vision`, `embeddings`, `ipadapter`.
You don't need tokens in the links. The downloader uses your Civitai and Hugging Face secrets.

### Quick way: by hand, once

1. Open JupyterLab (port 8888).
2. Open `models.py`, add your models and save.
3. Open `download_models.ipynb` and run it.

The list is gone when the pod stops, so keep a copy on your computer.

### Automatic way: at every pod start

Keep your list online, and every new pod downloads it by itself.

1. Go to [gist.github.com](https://gist.github.com), create a **secret** Gist named `models.py`
   and paste your list (start from [`workspace/models.py`](workspace/models.py)).
2. Click **Raw** and copy the link. Remove the long revision ID from the middle, so the link
   ends in `/raw/models.py`. This way it always points to the newest version of your list.
3. In the Runpod console, go to **Secrets** and create a secret named `models_url` with this link.
4. In your template, add two environment variables:

   | Variable | Value |
   | --- | --- |
   | `MODELS_URL` | `{{ RUNPOD_SECRET_models_url }}` |
   | `AUTO_DOWNLOAD` | `true` |

5. Start a pod. Downloads begin in the background right after ComfyUI starts.

You can follow the download in three places:

- **Runpod console → your pod → Logs → Container Logs.** Lines starting with `[download]`:
  the list and tokens used, a status line every 5 seconds
  (`12/30 done, 3 running, 8.4/~21.0 GB, 130 MB/s, ETA ~1m10s`), one line per finished or
  failed file, and a summary at the end.
- **A JupyterLab terminal.** New terminals show the current state when they open.
  It is also in `/workspace/DOWNLOAD_STATUS.txt`.
- **`/workspace/download.log`**, the full log.

To change your models later, just edit the Gist. The next pod uses the new list.
Without `AUTO_DOWNLOAD`, the list is still loaded and you start the download yourself in JupyterLab.

A secret Gist is not listed publicly, but anyone with the link can read it. That's why the link is
stored as a Runpod secret.

### If something goes wrong

- `/workspace/MODELS_URL_ERROR.txt`: the list could not be loaded (wrong link, not a raw link,
  syntax error). The pod then uses the blank template.
- `/workspace/DOWNLOAD_STATUS.txt` and `/workspace/download.log`: progress and failed downloads
  with `AUTO_DOWNLOAD=true`.
- A Civitai download fails with 401 or 403: check the `civitai_token` secret.

## Connecting Krita

1. Start the pod and download at least one model set:
   - Illustrious: a checkpoint
   - Krea2: diffusion model, text encoder `qwen3vl_4b_fp8_scaled.safetensors` and
     VAE `qwen_image_vae.safetensors`
2. In Runpod, open **Connect** and copy the address of port 8188
   (`https://<pod-id>-8188.proxy.runpod.net`).
3. In Krita: **AI Image Generation → Settings → Connection → Custom Server**, paste the address, **Connect**.

To open ComfyUI in a browser, paste the address into the address bar.
Clicking the link in the Runpod console returns `403 Forbidden`: ComfyUI rejects requests
coming from another site.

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
