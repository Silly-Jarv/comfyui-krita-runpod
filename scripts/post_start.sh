#!/bin/bash
# Runs after Runpod's /start.sh has started SSH and JupyterLab.
# Prepares /workspace and starts ComfyUI in the background.
# This script must never fail: a non-zero exit would stop the pod start.

COMFYUI_DIR=${COMFYUI_DIR:-/opt/ComfyUI}
WS=/workspace
DEFAULTS=/opt/workspace-defaults
ERROR_FILE=$WS/MODELS_URL_ERROR.txt

log() { echo "[post_start] $*"; }

# Runpod leaves "{{ RUNPOD_SECRET_... }}" in place when a secret does not exist
clean_secret() { [[ $1 == "{{"* ]] && echo "" || echo "$1"; }
export CIVITAI_TOKEN=$(clean_secret "$CIVITAI_TOKEN")
export HF_TOKEN=$(clean_secret "$HF_TOKEN")
MODELS_URL=$(clean_secret "$MODELS_URL")
# Civicomfy reads the Civitai key from CIVITAI_API_KEY
export CIVITAI_API_KEY=${CIVITAI_API_KEY:-$CIVITAI_TOKEN}

# ComfyUI next to the workspace files, as /workspace/ComfyUI
setup_comfyui_link() {
    mkdir -p "$WS"
    [ -e "$WS/ComfyUI" ] || ln -s "$COMFYUI_DIR" "$WS/ComfyUI"
}

# Current downloader and notebook from the repository; image copy as fallback.
# Existing files are kept.
fetch_workspace_file() {
    local name=$1 check=$2 tmp
    [ -e "$WS/$name" ] && return
    tmp=$(mktemp)
    if [ -n "$WORKSPACE_REPO_RAW" ] \
        && curl -fsS --max-time 30 "$WORKSPACE_REPO_RAW/$name" -o "$tmp" \
        && python3 -c "$check" "$tmp" 2>/dev/null; then
        mv "$tmp" "$WS/$name"
        log "$name: current version from GitHub"
    else
        rm -f "$tmp"
        cp "$DEFAULTS/$name" "$WS/$name"
        log "$name: copy from the image"
    fi
}

# Checks that a file is a valid model list, without running it
CHECK_MODELS='
import ast, sys
path = sys.argv[1]
src = open(path, encoding="utf-8", errors="replace").read()
if src.lstrip().lower().startswith(("<!doctype", "<html")):
    sys.exit("got a web page instead of a Python file (link needs login, or not a raw link?)")
try:
    tree = ast.parse(src)
except SyntaxError as e:
    sys.exit(f"syntax error in line {e.lineno}: {e.msg}")
for node in tree.body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MODELS" for t in node.targets):
        if isinstance(node.value, ast.Dict):
            sys.exit(0)
        sys.exit("MODELS is not a dictionary: MODELS = {...}")
sys.exit("no MODELS = {...} found")
'

setup_models_list() {
    if [ -n "$MODELS_URL" ]; then
        local tmp reason
        tmp=$(mktemp)
        if ! reason=$(curl -fsS --max-time 30 "$MODELS_URL" -o "$tmp" 2>&1); then
            reason="download failed: ${reason#curl: }"
        elif ! reason=$(python3 -c "$CHECK_MODELS" "$tmp" 2>&1); then
            :
        else
            mv "$tmp" "$WS/models.py"
            rm -f "$ERROR_FILE"
            log "models.py: loaded from MODELS_URL"
            return
        fi
        rm -f "$tmp"
        echo "MODELS_URL was not used: $reason" | tee "$ERROR_FILE"
        echo "The previous models.py (or the blank template) is used instead." >> "$ERROR_FILE"
    fi
    if [ ! -e "$WS/models.py" ]; then
        cp "$DEFAULTS/models.py" "$WS/models.py"
        log "models.py: blank template"
    fi
}

start_comfyui() {
    log "starting ComfyUI on port 8188, log: $WS/comfyui.log"
    cd "$COMFYUI_DIR" || return
    nohup bash -c '
        while true; do
            python main.py --listen 0.0.0.0 --port 8188 --enable-manager $COMFYUI_ARGS
            echo "ComfyUI stopped (exit code $?), restarting in 5 seconds"
            sleep 5
        done' >> "$WS/comfyui.log" 2>&1 &
}

# Runs in the background, so ComfyUI is not held up.
# Plain log in download.log; progress lines also on fd 3 = this script's stdout,
# which Runpod shows under Logs -> Container Logs.
auto_download() {
    if [ "${AUTO_DOWNLOAD,,}" = "true" ]; then
        log "AUTO_DOWNLOAD: downloading models, progress below and in $WS/DOWNLOAD_STATUS.txt"
        echo "Model download starting" > "$WS/DOWNLOAD_STATUS.txt"
        DOWNLOAD_CONSOLE_FD=3 nohup python "$WS/download_models.py" 3>&1 > "$WS/download.log" 2>&1 &
    else
        log "AUTO_DOWNLOAD is not true: no automatic model download"
    fi
}

# New JupyterLab and SSH terminals show the download state when they open
setup_bashrc() {
    grep -q 'DOWNLOAD_STATUS.txt' ~/.bashrc 2>/dev/null && return
    cat >> ~/.bashrc <<'RC'
[ -f /workspace/DOWNLOAD_STATUS.txt ] && [ -t 1 ] && cat /workspace/DOWNLOAD_STATUS.txt
RC
}

main() {
    setup_comfyui_link
    start_comfyui
    fetch_workspace_file download_models.py 'import sys, py_compile; py_compile.compile(sys.argv[1], doraise=True)'
    fetch_workspace_file download_models.ipynb 'import sys, json; json.load(open(sys.argv[1]))'
    setup_models_list
    setup_bashrc
    auto_download
}

main || log "a setup step failed, see above"
exit 0
