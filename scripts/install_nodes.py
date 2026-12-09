"""
Installs ComfyUI's requirements, ComfyUI-Manager and the custom nodes from nodes.txt.

The PyTorch stack of the base image (torch, torchvision, torchaudio, xformers, triton)
is never replaced: these packages are removed from every requirements file and pinned
with a pip constraints file, so no dependency can upgrade them either.

Usage: python install_nodes.py <ComfyUI folder> <nodes.txt>
Exits with an error if anything fails, so a broken node stops the image build.
"""

import re
import subprocess
import sys
import tempfile
from importlib import metadata
from pathlib import Path

PROTECTED = {"torch", "torchvision", "torchaudio", "xformers", "triton"}


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def run(cmd, cwd=None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def write_constraints(folder):
    """Pin the installed versions of the protected packages."""
    lines = []
    for pkg in sorted(PROTECTED):
        try:
            lines.append(f"{pkg}=={metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            pass
    path = Path(folder) / "constraints.txt"
    path.write_text("\n".join(lines) + "\n")
    print("Pinned:", ", ".join(lines) or "nothing")
    return path


def filtered_requirements(req_file, folder):
    """Copy of a requirements file without the protected packages."""
    kept = []
    for line in Path(req_file).read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.split("#", 1)[0].strip()
        if not stripped:
            continue
        if stripped.startswith("-"):  # pip options such as --extra-index-url
            print(f"  skipped option: {stripped}")
            continue
        m = re.match(r"([A-Za-z0-9][A-Za-z0-9._-]*)", stripped)
        if m and normalize(m.group(1)) in PROTECTED:
            print(f"  skipped protected package: {stripped}")
            continue
        kept.append(stripped)
    out = Path(folder) / (Path(req_file).parent.name + "-requirements.txt")
    out.write_text("\n".join(kept) + "\n")
    return out if kept else None


def pip_install(req_file, constraints, folder):
    filtered = filtered_requirements(req_file, folder)
    if filtered:
        run([sys.executable, "-m", "pip", "install", "-r", filtered, "-c", constraints])


def read_nodes(nodes_file):
    urls = []
    for line in Path(nodes_file).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            urls.append(line)
    return urls


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    comfy = Path(sys.argv[1]).resolve()
    nodes_file = Path(sys.argv[2])
    custom_nodes = comfy / "custom_nodes"
    custom_nodes.mkdir(exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        constraints = write_constraints(tmp)

        print("\n=== ComfyUI requirements ===")
        pip_install(comfy / "requirements.txt", constraints, tmp)

        print("\n=== ComfyUI-Manager ===")
        manager_req = comfy / "manager_requirements.txt"
        if manager_req.exists():
            pip_install(manager_req, constraints, tmp)
        else:
            sys.exit("manager_requirements.txt not found in this ComfyUI version")

        for url in read_nodes(nodes_file):
            name = url.rstrip("/").split("/")[-1].removesuffix(".git")
            target = custom_nodes / name
            print(f"\n=== {name} ===")
            run(["git", "clone", "--depth", "1", url, target])
            req = target / "requirements.txt"
            if req.exists():
                pip_install(req, constraints, tmp)
            if (target / "install.py").exists():
                run([sys.executable, "install.py"], cwd=target)

        # install.py scripts may call pip themselves: make sure torch is still the original
        print("\n=== Check PyTorch stack ===")
        expected = constraints.read_text().split()
        for pin in expected:
            pkg, version = pin.split("==")
            now = metadata.version(pkg)
            if now != version:
                sys.exit(f"{pkg} was changed from {version} to {now}")
            print(f"  {pkg} {now} OK")

    print("\nAll nodes installed.")


if __name__ == "__main__":
    main()
