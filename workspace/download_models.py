"""
ComfyUI model downloader
========================
Downloads the models listed in models.py into the matching ComfyUI folders.

- Model list:  models.py next to this script (or the path in MODELS_FILE)
- ComfyUI:     found automatically (or the path in COMFYUI_PATH)
- Tokens:      HF_TOKEN and CIVITAI_TOKEN from the environment (Runpod secrets)

Usage in JupyterLab:   %run /workspace/download_models.py
Usage in a terminal:   python /workspace/download_models.py

Progress bars appear in a notebook or terminal. In the background (AUTO_DOWNLOAD)
the log gets plain lines, a status line every few seconds, and the current state
is kept in /workspace/DOWNLOAD_STATUS.txt.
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

STATUS_INTERVAL = float(os.environ.get("STATUS_INTERVAL", "5"))  # seconds between status lines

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

# Progress bars only where someone watches them live: a terminal or a notebook
BARS = sys.stdout.isatty() or "ipykernel" in sys.modules

STATUS_FILE = os.environ.get("DOWNLOAD_STATUS_FILE") or (
    "/workspace/DOWNLOAD_STATUS.txt" if isdir("/workspace") else "")


def _open_console():
    """Extra output channel, e.g. the pod's container log (set by post_start.sh)."""
    fd = os.environ.get("DOWNLOAD_CONSOLE_FD", "")
    if not fd.isdigit():
        return None
    try:
        return os.fdopen(int(fd), "w", buffering=1, encoding="utf-8", errors="replace")
    except OSError:
        return None


CONSOLE = _open_console()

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
    """Message for the log, and with the prefix [download] for the container log."""
    msg = redact(msg)
    tqdm.write(msg)
    if CONSOLE:
        try:
            for line in msg.strip("\n").splitlines():
                CONSOLE.write(f"[download] {line}\n")
        except (OSError, ValueError):
            pass


def fmt_size(n):
    return f"{n/1e9:.1f} GB" if n >= 1e9 else f"{n/1e6:.0f} MB"


def fmt_time(s):
    s = int(s)
    return f"{s//3600}h{s%3600//60:02d}m" if s >= 3600 else f"{s//60}m{s%60:02d}s" if s >= 60 else f"{s}s"


def free_space(path):
    try:
        return fmt_size(shutil.disk_usage(path).free)
    except OSError:
        return "?"


class Progress:
    """Shared state of all downloads, for the status line and DOWNLOAD_STATUS.txt."""

    def __init__(self, n_jobs):
        self.n_jobs = n_jobs
        self.running = {}          # slot -> [name, done bytes, total bytes or None]
        self.finished_bytes = 0    # bytes of files finished in this run
        self.finished_sizes = []   # sizes of finished files, to estimate unknown ones
        self.loaded = 0            # bytes downloaded in this run
        self.started = time.time()
        self._last = (self.started, 0)
        self.speed = 0.0

    def begin(self, slot, name, done, total):
        with _lock:
            self.running[slot] = [name, done, total]

    def add(self, slot, n):
        with _lock:
            self.running[slot][1] += n
            self.loaded += n

    def end(self, slot, size=None):
        with _lock:
            self.running.pop(slot, None)
            if size is not None:
                self.finished_bytes += size
                self.finished_sizes.append(size)

    def line(self):
        with _lock:
            now = time.time()
            t0, b0 = self._last
            if now > t0:
                current = (self.loaded - b0) / (now - t0)
                self.speed = current if not self.speed else 0.5 * self.speed + 0.5 * current
            self._last = (now, self.loaded)

            ok, skip, fail = len(results["ok"]), len(results["skip"]), len(results["fail"])
            running = list(self.running.values())
            done_files = ok + skip + fail
            waiting = max(self.n_jobs - done_files - len(running), 0)

            done = self.finished_bytes + sum(r[1] for r in running)
            known_left = sum(r[2] - r[1] for r in running if r[2])
            unknown = waiting + sum(1 for r in running if not r[2])
            sizes = self.finished_sizes + [r[2] for r in running if r[2]]
            guess = (sum(sizes) / len(sizes)) if sizes else 0
            left = known_left + unknown * guess
            approx = "~" if unknown else ""

        parts = [f"{done_files}/{self.n_jobs} done", f"{len(running)} running"]
        if fail:
            parts.append(f"{fail} failed")
        if skip:
            parts.append(f"{skip} skipped")
        if sizes or done:
            parts.append(f"{done/1e9:.1f}/{approx}{(done + left)/1e9:.1f} GB")
        parts.append(f"{self.speed/1e6:.0f} MB/s")
        if self.speed > 1e5 and (left or not unknown):
            parts.append(f"ETA {approx}{fmt_time(left / self.speed)}")
        files = [f"{n} {100*d/t:.0f}%" if t else f"{n} {fmt_size(d)}" for n, d, t in running]
        return ", ".join(parts), files


def write_status(text):
    """Keep DOWNLOAD_STATUS.txt up to date (replaced in one step)."""
    if not STATUS_FILE:
        return
    try:
        tmp = STATUS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text.rstrip("\n") + "\n")
        os.replace(tmp, STATUS_FILE)
    except OSError:
        pass


def status_loop(progress, stop):
    """Every STATUS_INTERVAL seconds: one status line, and the status file."""
    while not stop.wait(STATUS_INTERVAL):
        summary, files = progress.line()
        write_status("\n".join([f"Model download running: {summary}"]
                               + [f"  {f}" for f in files]
                               + [f"updated {time.strftime('%H:%M:%S')}, log: /workspace/download.log"]))
        if not BARS:
            log(summary + (" | " + ", ".join(files) if files else ""))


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
    log(f"Model list: {path}")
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

def download(url, folder, name, slot, progress):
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
        progress.begin(slot, name, resume_from, total)
        try:
            with open(tmp, "ab" if resume_from else "wb") as f, tqdm(
                total=total, initial=resume_from, unit="B", unit_scale=True,
                unit_divisor=1024, desc=name[:40], position=slot, leave=False,
                disable=not BARS,
            ) as bar:
                for chunk in r.iter_content(chunk_size=CHUNK):
                    if chunk:
                        f.write(chunk)
                        bar.update(len(chunk))
                        progress.add(slot, len(chunk))
        finally:
            release_space(dev, length)
            progress.end(slot)

    if total is not None and getsize(tmp) != total:
        raise RuntimeError(f"incomplete: {getsize(tmp)} of {total} bytes")
    if looks_like_html(tmp):
        os.remove(tmp)
        raise Fatal("downloaded a web page, not a model")
    os.replace(tmp, dest)
    return dest


def download_one(job, slots, progress):
    category, folder, name, url = job
    slot = slots.get()
    label = name or url
    try:
        os.makedirs(folder, exist_ok=True)
        for attempt in range(1, RETRIES + 1):
            try:
                dest = download(url, folder, name, slot, progress)
                if dest is None:
                    log(f"⏭  skip (exists): {label}")
                    results["skip"].append(label)
                else:
                    size = getsize(dest)
                    progress.end(slot, size)
                    log(f"✅ {basename(dest)}  ({size/1e6:.1f} MB)  → {category}")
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

def list_source():
    """Where the model list came from, as post_start.sh left it."""
    error_file = "/workspace/MODELS_URL_ERROR.txt"
    if exists(error_file):
        with open(error_file, encoding="utf-8", errors="replace") as f:
            return "local models.py, " + f.readline().strip()
    if _secret("MODELS_URL"):
        return "MODELS_URL ok"
    return "local models.py (no MODELS_URL)"


def collect_jobs(models, comfy):
    jobs = []
    for category, items in models.items():
        if not items:
            continue
        target = ALIASES.get(category, category)
        if target not in FOLDERS:
            log(f"⚠️  unknown category '{category}' skipped. "
                f"Known: {', '.join(sorted(FOLDERS))}")
            continue
        if target != category:
            log(f"ℹ️  category '{category}' is now '{target}'")
        folder = join(comfy, FOLDERS[target])
        entries = items.items() if isinstance(items, dict) else items
        for item in entries:
            try:
                name, url = parse_item(item)
            except ValueError as e:
                log(f"⚠️  {category}: {e}")
                continue
            if not url:
                log(f"⚠️  {category}: entry without URL skipped: {name}")
                continue
            jobs.append((target, folder, name, url))
    return jobs


def main():
    for key in results:
        results[key].clear()

    write_status("Model download starting")
    comfy = find_comfyui()
    if not comfy:
        write_status("Model download failed: ComfyUI folder not found")
        log("ComfyUI folder not found. Set COMFYUI_PATH.")
        sys.exit(1)
    log(f"ComfyUI:    {comfy}")
    log(f"List:       {list_source()}")
    log(f"Tokens:     Hugging Face {'yes' if HF_TOKEN else 'no'}, "
        f"Civitai {'yes' if CIVITAI_TOKEN else 'no'}")

    try:
        jobs = collect_jobs(load_models(), comfy)
    except SystemExit as e:
        write_status(f"Model download failed: {e}")
        log(str(e))
        raise
    log(f"Files:      {len(jobs)}, {WORKERS} at a time, {free_space(comfy)} free\n")

    progress = Progress(len(jobs))
    stop = threading.Event()
    reporter = threading.Thread(target=status_loop, args=(progress, stop), daemon=True)
    reporter.start()

    slots = queue.Queue()
    for i in range(max(1, WORKERS)):
        slots.put(i)
    try:
        with ThreadPoolExecutor(max_workers=max(1, WORKERS)) as pool:
            list(pool.map(lambda j: download_one(j, slots, progress), jobs))
    finally:
        stop.set()

    took = fmt_time(time.time() - progress.started)
    final = (f"finished: {len(results['ok'])} ok, {len(results['skip'])} skipped, "
             f"{len(results['fail'])} failed, took {took}, {free_space(comfy)} free")
    log("\n" + "=" * 50)
    log(final)
    for name, err in results["fail"]:
        log(f"   - {name}: {err}")
    write_status("\n".join([f"Model download {final}"]
                           + [f"  failed: {name}: {err}" for name, err in results["fail"]]
                           + ["log: /workspace/download.log"]))


if __name__ == "__main__":
    main()
