# Model list for download_models.py
#
# Keep your own copy somewhere else (e.g. a secret GitHub Gist) and set its raw link
# as MODELS_URL. The pod loads it at start and saves it as /workspace/models.py.
#
# Entry formats:
#   ("file_name.safetensors", "https://...")   recommended
#   "https://.../file_name.safetensors"         name taken from the URL
#   "https://civitai.com/api/download/models/123"  name taken from the server
#
# Disable an entry by putting # in front of it. Empty or missing categories are skipped.
# Tokens are not needed here: HF_TOKEN and CIVITAI_TOKEN come from the environment.

MODELS = {
    "checkpoint": [
        # ("my_model.safetensors", "https://huggingface.co/<user>/<repo>/resolve/main/my_model.safetensors"),
    ],
    "lora": [
        # ("my_lora.safetensors", "https://civitai.com/api/download/models/<version-id>"),
    ],
    "vae": [],
    "controlnet": [],
    "diffusion_models": [],
    "text_encoders": [],
    "upscale": [],
    "inpaint": [],
    "clip_vision": [],
    "embeddings": [],
    "ipadapter": [],
}
