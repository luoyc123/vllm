#!/usr/bin/env python3
"""Assemble a runnable vLLM 0.33.0 GPU Suffix overlay from the 7 modified files.

Run inside the qwen3vl:vllm0.33.0 container:
    /opt/qwen3vl-venv/bin/python build_overlay.py /tmp/vllm_suffix_overlay
Then put /tmp/vllm_suffix_overlay on PYTHONPATH before running vLLM.
"""
import hashlib
from importlib.metadata import distribution
import json
from pathlib import Path
import shutil
import sys


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: {sys.argv[0]} <target_overlay_dir>")

    target = Path(sys.argv[1]).resolve()
    here = Path(__file__).resolve().parent
    manifest = json.loads((here / "manifest.json").read_text())

    dist = distribution("vllm")
    if dist.version != manifest["installed_version"]:
        raise RuntimeError(f"Expected vllm=={manifest['installed_version']}, found {dist.version}")

    original_pkg = Path(dist.locate_file("vllm")).resolve(strict=True)
    if target.exists():
        raise FileExistsError(f"Target already exists: {target}")

    tmp = target.with_name(target.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    overlay_pkg = tmp / "vllm"

    def link(src, dst):
        Path(dst).symlink_to(Path(src).resolve(strict=True))

    shutil.copytree(
        original_pkg,
        overlay_pkg,
        copy_function=link,
        ignore=shutil.ignore_patterns("__pycache__"),
    )

    changed_files = dict(manifest["files"])
    overlap_files = manifest.get("gpu_suffix_overlap_study", {}).get("files", {})
    for rel, info in overlap_files.items():
        changed_files[rel] = info

    for rel, info in changed_files.items():
        src_file = here / "vllm" / rel
        if not src_file.is_file():
            raise FileNotFoundError(f"Missing overlay file: {src_file}")
        expected_sha = info["overlay_sha256"]
        actual_sha = sha256(src_file)
        if actual_sha != expected_sha:
            raise RuntimeError(f"SHA-256 mismatch for {rel}: expected {expected_sha}, got {actual_sha}")

        dst_file = overlay_pkg / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        if dst_file.is_symlink() or dst_file.exists():
            dst_file.unlink()
        shutil.copy2(src_file, dst_file)

    shutil.copy2(here / "manifest.json", tmp / "manifest.json")
    tmp.rename(target)
    print(f"Built runnable vLLM overlay at {target} ({len(changed_files)} modified files)")


if __name__ == "__main__":
    main()
