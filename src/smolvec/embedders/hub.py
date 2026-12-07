"""Hugging Face model downloads: is a model cached, and how big is it (for the pre-flight)."""

from __future__ import annotations

_WEIGHTS = (".safetensors", ".bin", ".json", ".txt", ".model")


def is_cached(repo: str) -> bool:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return False
    try:
        snapshot_download(repo, local_files_only=True)
        return True
    except Exception:  # noqa: BLE001 - any failure means "not fully cached"
        return False


def download_size(repo: str) -> int | None:
    """Bytes a first download would fetch (safetensors preferred over .bin); None if unknown."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo, files_metadata=True)
    except Exception:  # noqa: BLE001 - offline, private repo, ...
        return None
    files = [(s.rfilename, s.size or 0) for s in info.siblings or []]
    has_st = any(name.endswith(".safetensors") for name, _ in files)
    total = 0
    for name, size in files:
        if "/" in name and not name.startswith("1_Pooling"):
            continue  # onnx/, openvino/ and other variants
        if has_st and name.endswith(".bin"):
            continue
        if name.endswith(_WEIGHTS):
            total += size
    return total
