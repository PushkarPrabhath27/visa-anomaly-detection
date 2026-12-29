"""Shared utility helpers for config, hashing, seeding, extraction, and archiving."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import random
import shutil
import tarfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

import numpy as np
from PIL import Image

HASH_CHUNK_BYTES = 1024 * 1024
ENV_PACKAGES: tuple[str, ...] = (
    "numpy",
    "PIL",
    "yaml",
    "scipy",
    "pandas",
    "imagehash",
    "matplotlib",
    "torch",
    "torchvision",
    "timm",
)
PACKAGE_DISPLAY_NAMES: dict[str, str] = {
    "PIL": "pillow",
    "yaml": "pyyaml",
}
DEFAULT_LICENSE_PREFIX = "LICENSE"
SMOKE_ZIP_MARKER = "smoke"


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and assert it is a mapping.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the YAML root is not a dictionary.
    """
    import yaml

    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {cfg_path}, got {type(data).__name__}")
    return data


def file_sha256(path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file's raw bytes.

    Args:
        path: Path to an existing file.

    Returns:
        Lowercase 64-character SHA-256 hex string.
    """
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"File not found for hashing: {target}")
    digest = hashlib.sha256()
    with target.open("rb") as fh:
        while True:
            chunk = fh.read(HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def config_sha256(path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a config file.

    Args:
        path: Path to ``config.yaml`` or ``config_locked.yaml``.

    Returns:
        Lowercase 64-character SHA-256 hex string.
    """
    return file_sha256(path)


def pixel_sha256(image_path: str | Path) -> str:
    """Compute SHA-256 of decoded RGB pixels plus shape to prevent collisions.

    Including the height, width, and channel count in the hash guarantees that
    two images with different shapes or modes cannot collide even if their raw
    byte buffers matched.

    Args:
        image_path: Path to an image file readable by Pillow.

    Returns:
        Lowercase 64-character SHA-256 hex string.
    """
    img_path = Path(image_path)
    with Image.open(img_path) as img:
        rgb = img.convert("RGB")
        arr = np.asarray(rgb, dtype=np.uint8)
    digest = hashlib.sha256()
    header = f"{arr.shape}:{arr.dtype}".encode("utf-8")
    digest.update(header)
    digest.update(b"\x00")
    digest.update(np.ascontiguousarray(arr).tobytes())
    return digest.hexdigest()


def set_all_seeds(seed: int) -> None:
    """Fix seeds for Python, NumPy, and (if installed) PyTorch and CUDA.

    Args:
        seed: Non-negative integer random seed.
    """
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def collect_env_versions() -> dict[str, str]:
    """Collect installed versions of core libraries without mutating state.

    Returns:
        Mapping from package display name to version string or ``"not_installed"``.
    """
    import platform

    versions: dict[str, str] = {"python": platform.python_version()}
    for module_name in ENV_PACKAGES:
        display_name = PACKAGE_DISPLAY_NAMES.get(module_name, module_name)
        try:
            mod = importlib.import_module(module_name)
            versions[display_name] = str(getattr(mod, "__version__", "unknown"))
        except ImportError:
            versions[display_name] = "not_installed"
    return versions


def collect_hardware_info() -> dict[str, Any]:
    """Collect lightweight hardware details (CPU count, RAM, CUDA GPU) safely."""
    import os

    info: dict[str, Any] = {
        "cpu_count": os.cpu_count(),
        "total_ram_gb": None,
        "cuda_available": False,
        "gpu_count": 0,
        "gpu_name": None,
        "gpu_vram_gb": None,
    }
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    kb = float(line.split()[1])
                    info["total_ram_gb"] = round(kb / (1024 ** 2), 2)
                    break
        except (OSError, ValueError, IndexError):
            pass
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["cuda_available"] = True
            info["gpu_count"] = int(torch.cuda.device_count())
            info["gpu_name"] = str(torch.cuda.get_device_name(0))
            info["gpu_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    except Exception:
        pass
    return info


def _looks_like_data_root(
    candidate: Path,
    split_csv_relpath: str,
    products: Sequence[str],
) -> bool:
    """Return True if ``candidate`` contains the split CSV or all product dirs."""
    if (candidate / split_csv_relpath).is_file():
        return True
    if products and all((candidate / prod).is_dir() for prod in products):
        return True
    return False


def discover_data_root(
    search_roots: Sequence[str | Path],
    split_csv_relpath: str,
    products: Sequence[str] = ("pcb1", "capsules"),
    max_depth: int = 4,
) -> Path | None:
    """Search candidate roots for the VisA dataset directory.

    Prefers any root containing ``split_csv_relpath``; falls back to a root
    containing all requested product directories if no CSV root is found.

    Args:
        search_roots: Directories to scan (e.g., input and working folders).
        split_csv_relpath: Relative path to ``split_csv/1cls.csv``.
        products: Product folder names to accept as a fallback match.
        max_depth: Maximum subdirectory depth to traverse per root.

    Returns:
        Path to the discovered data root, or ``None`` if not found.
    """
    checked: list[Path] = []
    fallback_match: Path | None = None
    for raw_root in search_roots:
        root = Path(raw_root)
        if not root.exists():
            continue
        checked.append(root)
        queue: list[tuple[Path, int]] = [(root, 0)]
        while queue:
            current, depth = queue.pop(0)
            if (current / split_csv_relpath).is_file():
                print(f"[discover_data_root] Found VisA data root (with split CSV): {current}")
                return current
            if fallback_match is None and products and all((current / prod).is_dir() for prod in products):
                fallback_match = current
            if depth >= max_depth:
                continue
            try:
                subdirs = sorted(p for p in current.iterdir() if p.is_dir())
            except PermissionError:
                continue
            for sub in subdirs:
                queue.append((sub, depth + 1))

    if fallback_match is not None:
        print(f"[discover_data_root] Found VisA data root (products only, CSV missing): {fallback_match}")
        return fallback_match

    print(
        f"[discover_data_root] No VisA data root found under "
        f"{[str(p) for p in checked]} for '{split_csv_relpath}'."
    )
    return None


def _is_safe_tar_member(member: tarfile.TarInfo) -> bool:
    """Reject absolute paths, parent traversal (``..``), and special links."""
    if member.issym() or member.islnk() or member.isdev():
        return False
    raw_name = member.name.replace("\\", "/")
    posix = PurePosixPath(raw_name)
    if posix.is_absolute():
        return False
    if ".." in posix.parts:
        return False
    return True


def _strip_single_top_dir(member_name: str, strip_prefix: str | None) -> PurePosixPath:
    """Optionally drop a single top-level wrapper directory from a tar member."""
    parts = PurePosixPath(member_name.replace("\\", "/")).parts
    if strip_prefix and parts and parts[0] == strip_prefix:
        return PurePosixPath(*parts[1:]) if len(parts) > 1 else PurePosixPath(".")
    return PurePosixPath(*parts)


def _should_extract_member(
    rel_path: PurePosixPath,
    products: set[str],
) -> bool:
    """Select only requested products, ``split_csv/``, ``image_anno.csv``, or ``LICENSE*``."""
    parts = rel_path.parts
    if not parts or parts == (".",):
        return False
    top = parts[0]
    if top in products:
        return True
    if top == "split_csv":
        return True
    if top == "image_anno.csv":
        return True
    if top.upper().startswith(DEFAULT_LICENSE_PREFIX):
        return True
    return False


def _detect_top_level_prefix(
    members: Sequence[tarfile.TarInfo],
    product_set: set[str],
) -> str | None:
    """Return a shared top-level directory name if all archive members live under one."""
    top_names: set[str] = set()
    for member in members:
        parts = PurePosixPath(member.name.replace("\\", "/")).parts
        if not parts or parts == (".",):
            continue
        top_names.add(parts[0])
        if len(top_names) > 1:
            return None
    if len(top_names) == 1:
        only = next(iter(top_names))
        known_top = product_set | {"split_csv", "image_anno.csv"}
        if only not in known_top and not only.upper().startswith(DEFAULT_LICENSE_PREFIX):
            return only
    return None


def safe_extract_visa_tar(
    tar_path: str | Path,
    dest_dir: str | Path,
    products: Sequence[str],
) -> list[str]:
    """Safely extract only selected VisA products and metadata from a tar archive.

    Guards against path traversal (ZipSlip), absolute paths, symlinks, hardlinks,
    and device files. Extracts only requested product folders, ``split_csv/``,
    ``image_anno.csv``, and ``LICENSE*`` files.

    Args:
        tar_path: Path to the VisA ``.tar`` archive.
        dest_dir: Destination directory where selected entries are extracted.
        products: Product folder names to extract (e.g., ``["pcb1", "capsules"]``).

    Returns:
        Sorted list of extracted relative file paths (POSIX format).

    Raises:
        FileNotFoundError: If ``tar_path`` does not exist.
        ValueError: If an archive member fails safety validation.
    """
    archive = Path(tar_path)
    if not archive.is_file():
        raise FileNotFoundError(f"Tar archive not found: {archive}")
    target_root = Path(dest_dir).resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    product_set = set(products)
    extracted: list[str] = []

    with tarfile.open(archive, mode="r:*") as tf:
        members = tf.getmembers()
        for member in members:
            if not _is_safe_tar_member(member):
                raise ValueError(f"Unsafe tar member rejected: {member.name!r}")

        strip_prefix = _detect_top_level_prefix(members, product_set)
        for member in members:
            rel_posix = _strip_single_top_dir(member.name, strip_prefix)
            if not _should_extract_member(rel_posix, product_set):
                continue
            out_path = (target_root / Path(*rel_posix.parts)).resolve()
            if target_root not in out_path.parents and out_path != target_root:
                raise ValueError(f"Path traversal detected for member: {member.name!r}")
            if member.isdir():
                out_path.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            src_fh = tf.extractfile(member)
            if src_fh is None:
                continue
            with src_fh, out_path.open("wb") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh)
            extracted.append(rel_posix.as_posix())

    return sorted(extracted)


def _existing_zip_is_real(zip_path: Path) -> bool:
    """Return True if ``zip_path`` exists and its manifest marks ``smoke_test: false``."""
    if not zip_path.is_file():
        return False
    try:
        with zipfile.ZipFile(zip_path, mode="r") as zf:
            if "manifest.json" not in zf.namelist():
                return False
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            return manifest.get("smoke_test") is False
    except (zipfile.BadZipFile, json.JSONDecodeError, KeyError):
        return False


def write_manifest_and_zip(
    output_dir: str | Path,
    zip_path: str | Path,
    config_hash: str,
    smoke_test: bool,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write ``manifest.json`` with per-file SHA-256 hashes and bundle outputs into a zip.

    Refuses to overwrite an existing real (non-smoke) zip with a smoke zip.

    Args:
        output_dir: Directory containing output files to hash and archive.
        zip_path: Destination ``.zip`` file path.
        config_hash: SHA-256 digest of the config file used for this run.
        smoke_test: Whether this run was executed with ``SMOKE_TEST = True``.
        extra_meta: Optional extra metadata dictionary to embed in ``manifest.json``.

    Returns:
        The written manifest dictionary.

    Raises:
        FileExistsError: If attempting to overwrite a real zip with a smoke zip.
    """
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    archive_path = Path(zip_path)

    if smoke_test and _existing_zip_is_real(archive_path):
        raise FileExistsError(
            f"Refusing to overwrite real output zip '{archive_path}' with a smoke-test zip."
        )
    if smoke_test and SMOKE_ZIP_MARKER not in archive_path.name.lower():
        raise ValueError(
            f"Smoke-test zip name must include '{SMOKE_ZIP_MARKER}': {archive_path.name}"
        )

    manifest_path = out_root / "manifest.json"
    files_meta: dict[str, dict[str, Any]] = {}
    for file_path in sorted(p for p in out_root.rglob("*") if p.is_file()):
        if file_path.resolve() == manifest_path.resolve():
            continue
        if file_path.resolve() == archive_path.resolve():
            continue
        rel = file_path.relative_to(out_root).as_posix()
        files_meta[rel] = {
            "size_bytes": file_path.stat().st_size,
            "sha256": file_sha256(file_path),
        }

    manifest: dict[str, Any] = {
        "smoke_test": bool(smoke_test),
        "config_hash": config_hash,
        "env_versions": collect_env_versions(),
        "file_count": len(files_meta),
        "files": files_meta,
    }
    if extra_meta:
        manifest["meta"] = extra_meta

    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(p for p in out_root.rglob("*") if p.is_file()):
            if file_path.resolve() == archive_path.resolve():
                continue
            rel = file_path.relative_to(out_root).as_posix()
            zf.write(file_path, arcname=rel)

    return manifest
