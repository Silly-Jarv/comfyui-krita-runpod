"""
ComfyUI model downloader
========================
Downloads the models listed in models.py into the matching ComfyUI folders.

- Model list:  models.py next to this script (or the path in MODELS_FILE)
- ComfyUI:     found automatically (or the path in COMFYUI_PATH)
- Tokens:      HF_TOKEN and CIVITAI_TOKEN from the environment (Runpod secrets)

Usage in JupyterLab:   %run /workspace/download_models.py
Usage in a terminal:   python /workspace/download_models.py
"""

import os
import re
import sys
import time
import queue
import runpy
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from os.path import basename, dirname, exists, getsize, isdir, join, abspath
from urllib.parse import unquote, urlparse

import requests
from tqdm.auto import tqdm

# ==============================================================================
# Settings (can be overridden with environment variables)
# ==============================================================================

def _secret(name):
    """Token from the environment; Runpod leaves "{{ RUNPOD_SECRET_... }}" if the secret is missing."""
    value = os.environ.get(name, "").strip()
    return "" if value.startswith("{{") else value


HF_TOKEN = _secret("HF_TOKEN")
CIVITAI_TOKEN = _secret("CIVITAI_TOKEN")

OVERWRITE = os.environ.get("OVERWRITE", "false").lower() == "true"
RETRIES = int(os.environ.get("RETRIES", "3"))
WORKERS = int(os.environ.get("DOWNLOAD_WORKERS", "3"))
MIN_FREE_GB = float(os.environ.get("MIN_FREE_GB", "2"))  # always keep this much disk free

CHUNK = 1024 * 1024
TIMEOUT = (15, 120)  # connect, read (seconds)

# Category -> folder inside ComfyUI
FOLDERS = {
    "checkpoint":       "models/checkpoints",
    "lora":             "models/loras",
    "vae":              "models/vae",
    "controlnet":       "models/controlnet",
    "diffusion_models": "models/diffusion_models",
    "text_encoders":    "models/text_encoders",
    "upscale":          "models/upscale_models",
    "inpaint":          "models/inpaint",
    "clip_vision":      "models/clip_vision",
    "embeddings":       "models/embeddings",
    "ipadapter":        "models/ipadapter",
}

# Old category names that ComfyUI has renamed
ALIASES = {
    "unet": "diffusion_models",
    "clip": "text_encoders",
}

# HTTP status codes where retrying does not help
NO_RETRY = {400, 401, 403, 404, 410}

CIVITAI_HOSTS = ("civitai.com", "civitai.red")

results = {"ok": [], "skip": [], "fail": []}
_lock = threading.Lock()
_reserved = {}  # bytes currently being downloaded, per filesystem


# ==============================================================================
# Helpers
# ==============================================================================

def redact(text):
    """Remove tokens from any text before it is printed."""
    text = str(text)
    for tok in (HF_TOKEN, CIVITAI_TOKEN):
        if tok:
            text = text.replace(tok, "***")
    return re.sub(r"(token=)[^&\s'\"]+", r"\1***", text)


def log(msg):
    tqdm.write(redact(msg))


def host_is(url, domains):
    host = (urlparse(url).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in domains)


def build_headers(url):
    """Tokens go into the Authorization header, never into the URL.
    requests drops this header automatically on redirects to another host."""
    h = {"User-Agent": "comfyui-downloader"}
    if HF_TOKEN and host_is(url, ("huggingface.co",)):
        h["Authorization"] = f"Bearer {HF_TOKEN}"
    elif CIVITAI_TOKEN and host_is(url, CIVITAI_HOSTS):
        h["Authorization"] = f"Bearer {CIVITAI_TOKEN}"
    return h


def find_comfyui():
    """Return the ComfyUI folder, wherever the notebook or script runs from."""
    script_dir = dirname(abspath(sys.argv[0])) if sys.argv and sys.argv[0] else os.getcwd()
    candidates = [
        os.environ.get("COMFYUI_PATH", ""),
        "/workspace/ComfyUI",
        join(os.getcwd(), "ComfyUI"),
        join(script_dir, "ComfyUI"),
        os.getcwd(),
        os.path.expanduser("~/ComfyUI"),
    ]
    for c in candidates:
        if c and isdir(join(c, "models")) and exists(join(c, "main.py")):
            return abspath(c)
    return None


def load_models():
    """Load MODELS from models.py (path from MODELS_FILE, else next to this script)."""
    here = dirname(abspath(__file__)) if "__file__" in globals() else os.getcwd()
    path = os.environ.get("MODELS_FILE") or join(here, "models.py")
    if not exists(path) and exists("/workspace/models.py"):
        path = "/workspace/models.py"
    if not exists(path):
        sys.exit(f"Model list not found: {path}")
    try:
        data = runpy.run_path(path)
    except SyntaxError as e:
        sys.exit(f"Error in {path}, line {e.lineno}: {e.msg}")
    models = data.get("MODELS")
    if not isinstance(models, dict):
        sys.exit(f"{path} does not define MODELS = {{...}}")
    print(f"Model list: {path}")
    return models


def parse_item(item):
    """Accepts ("name", "url"), {"name": "url"}, {"name": .., "url": ..} or a plain URL.
    Returns (name or None, url). None = take the name from the server."""
    if isinstance(item, (tuple, list)) and len(item) == 2:
        return item[0], item[1]
    if isinstance(item, dict):
        if "url" in item:
            return item.get("name"), item["url"]
        if len(item) == 1:
            return next(iter(item.items()))
    if isinstance(item, str):
        if host_is(item, CIVITAI_HOSTS):
            return None, item  # Civitai URLs end in an ID, not a file name
        return unquote(item.split("?")[0].rstrip("/").split("/")[-1]), item
    raise ValueError(f"invalid entry: {item!r}")


def name_from_response(r):
    """File name from the Content-Disposition header, else from the final URL."""
    cd = r.headers.get("content-disposition", "")
    m = re.search(r"filename\*\s*=\s*[^']*''([^;]+)", cd, re.I)
    if m:
        name = unquote(m.group(1).strip().strip('"'))
    else:
        m = re.search(r'filename\s*=\s*"?([^";]+)"?', cd, re.I)
        name = m.group(1).strip() if m else unquote(urlparse(r.url).path.rstrip("/").split("/")[-1])
    return basename(name.replace("\\", "/")) or None


def looks_like_html(path, n=512):
    try:
        with open(path, "rb") as f:
            head = f.read(n).lstrip().lower()
        return head.startswith(b"<!doctype html") or head.startswith(b"<html")
    except OSError:
        return False


class Fatal(Exception):
    """Error where retrying makes no sense."""


def explain(status, url):
    if status in (401, 403):
        if host_is(url, CIVITAI_HOSTS):
            return f"HTTP {status}: access denied (CIVITAI_TOKEN missing or invalid?)"
        if host_is(url, ("huggingface.co",)):
            return f"HTTP {status}: access denied (HF_TOKEN missing, or licence not accepted on the model page?)"
        return f"HTTP {status}: access denied"
    if status in (404, 410):
        return f"HTTP {status}: file not found (wrong URL or removed?)"
    return f"HTTP {status}"


def reserve_space(folder, needed):
    """Check free disk space, counting downloads that are still running."""
    with _lock:
        dev = os.stat(folder).st_dev
        free = shutil.disk_usage(folder).free - _reserved.get(dev, 0)
        if needed + MIN_FREE_GB * 1e9 > free:
            raise Fatal(f"not enough disk space: needs {needed/1e9:.1f} GB, "
                        f"{max(free, 0)/1e9:.1f} GB free (keeps {MIN_FREE_GB:g} GB reserve)")
        _reserved[dev] = _reserved.get(dev, 0) + needed
        return dev


def release_space(dev, amount):
    with _lock:
        _reserved[dev] = _reserved.get(dev, 0) - amount


# ==============================================================================
# Download
# ==============================================================================

def download(url, folder, name, slot):
    """One attempt. Returns the final path, or None if skipped."""
    headers = build_headers(url)
    resume_from = 0
    if name:
        dest = join(folder, name)
        if exists(dest) and not OVERWRITE:
            return None
        if exists(dest + ".part"):
            resume_from = getsize(dest + ".part")
            headers["Range"] = f"bytes={resume_from}-"

    with requests.get(url, stream=True, allow_redirects=True,
                      headers=headers, timeout=TIMEOUT) as r:
        if r.status_code in NO_RETRY:
            raise Fatal(explain(r.status_code, url))
        if r.status_code == 416 and resume_from:  # .part is already complete or broken
            os.remove(dest + ".part")
            raise RuntimeError("partial file could not be resumed, starting over")
        r.raise_for_status()
        if "text/html" in r.headers.get("content-type", ""):
            raise Fatal("got a web page instead of a file (login needed or wrong URL?)")

        if not name:
            name = name_from_response(r)
            if not name:
                raise Fatal("server sent no file name; add one in models.py")
            dest = join(folder, name)
            if exists(dest) and not OVERWRITE:
                return None
        tmp = dest + ".part"

        if resume_from and r.status_code != 206:  # server ignored Range
            resume_from = 0
        elif resume_from:
            log(f"   ↻ {name}: resuming at {resume_from/1e6:.1f} MB")

        length = int(r.headers.get("content-length") or 0)
        total = length + resume_from if length else None
        dev = reserve_space(folder, length)
        try:
            with open(tmp, "ab" if resume_from else "wb") as f, tqdm(
                total=total, initial=resume_from, unit="B", unit_scale=True,
                unit_divisor=1024, desc=name[:40], position=slot, leave=False,
            ) as bar:
                for chunk in r.iter_content(chunk_size=CHUNK):
                    if chunk:
                        f.write(chunk)
                        bar.update(len(chunk))
        finally:
            release_space(dev, length)

    if total is not None and getsize(tmp) != total:
        raise RuntimeError(f"incomplete: {getsize(tmp)} of {total} bytes")
    if looks_like_html(tmp):
        os.remove(tmp)
        raise Fatal("downloaded a web page, not a model")
    os.replace(tmp, dest)
    return dest


def download_one(job, slots):
    category, folder, name, url = job
    slot = slots.get()
    label = name or url
    try:
        os.makedirs(folder, exist_ok=True)
        for attempt in range(1, RETRIES + 1):
            try:
                dest = download(url, folder, name, slot)
                if dest is None:
                    log(f"⏭  skip (exists): {label}")
                    results["skip"].append(label)
                else:
                    log(f"✅ {basename(dest)}  ({getsize(dest)/1e6:.1f} MB)  → {category}")
                    results["ok"].append(dest)
                return
            except Fatal as e:
                err = e
                break
            except Exception as e:
                err = e
                if attempt < RETRIES:
                    wait = 5 * attempt
                    log(f"   ⚠ {label}: attempt {attempt}/{RETRIES} failed: {e} (retry in {wait}s)")
                    time.sleep(wait)
        log(f"❌ {label}: {err}")
        results["fail"].append((label, redact(err)))
    finally:
        slots.put(slot)


# ==============================================================================
# Main
# ==============================================================================

def collect_jobs(models, comfy):
    jobs = []
    for category, items in models.items():
        if not items:
            continue
        target = ALIASES.get(category, category)
        if target not in FOLDERS:
            print(f"⚠️  unknown category '{category}' skipped. "
                  f"Known: {', '.join(sorted(FOLDERS))}")
            continue
        if target != category:
            print(f"ℹ️  category '{category}' is now '{target}'")
        folder = join(comfy, FOLDERS[target])
        entries = items.items() if isinstance(items, dict) else items
        for item in entries:
            try:
                name, url = parse_item(item)
            except ValueError as e:
                print(f"⚠️  {category}: {e}")
                continue
            if not url:
                print(f"⚠️  {category}: entry without URL skipped: {name}")
                continue
            jobs.append((target, folder, name, url))
    return jobs


def main():
    for key in results:
        results[key].clear()

    comfy = find_comfyui()
    if not comfy:
        sys.exit("ComfyUI folder not found. Set COMFYUI_PATH.")
    print(f"ComfyUI:    {comfy}")
    print(f"Tokens:     Hugging Face {'yes' if HF_TOKEN else 'no'}, "
          f"Civitai {'yes' if CIVITAI_TOKEN else 'no'}")

    jobs = collect_jobs(load_models(), comfy)
    print(f"Files:      {len(jobs)}, {WORKERS} at a time\n")

    slots = queue.Queue()
    for i in range(max(1, WORKERS)):
        slots.put(i)
    with ThreadPoolExecutor(max_workers=max(1, WORKERS)) as pool:
        list(pool.map(lambda j: download_one(j, slots), jobs))

    print("\n" + "=" * 50)
    print(f"✅ downloaded: {len(results['ok'])}   "
          f"⏭ skipped: {len(results['skip'])}   "
          f"❌ failed: {len(results['fail'])}")
    for name, err in results["fail"]:
        print(f"   - {name}: {err}")


if __name__ == "__main__":
    main()
