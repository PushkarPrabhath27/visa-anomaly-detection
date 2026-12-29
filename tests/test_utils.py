"""Unit tests for src/utils.py."""

from __future__ import annotations

import io
import json
import random
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.utils import (
    config_sha256,
    discover_data_root,
    file_sha256,
    load_config,
    pixel_sha256,
    safe_extract_visa_tar,
    set_all_seeds,
    write_manifest_and_zip,
)


def _add_tar_bytes(tf: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))


def test_load_config_and_hash(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("project:\n  name: demo\n  seeds: [0, 1]\n", encoding="utf-8")
    cfg = load_config(cfg_path)
    assert cfg["project"]["name"] == "demo"
    digest = config_sha256(cfg_path)
    assert len(digest) == 64
    assert digest == file_sha256(cfg_path)


def test_load_config_rejects_non_mapping(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(bad_cfg)


def test_set_all_seeds_deterministic() -> None:
    set_all_seeds(42)
    r1 = random.random()
    n1 = float(np.random.rand())

    set_all_seeds(42)
    r2 = random.random()
    n2 = float(np.random.rand())

    assert r1 == r2
    assert n1 == n2


def test_pixel_sha256_distinguishes_shapes(tmp_path: Path) -> None:
    p1 = tmp_path / "a.png"
    p2 = tmp_path / "b.png"
    p3 = tmp_path / "c.png"

    Image.new("RGB", (4, 6), (10, 20, 30)).save(p1)
    Image.new("RGB", (4, 6), (10, 20, 30)).save(p2)
    Image.new("RGB", (6, 4), (10, 20, 30)).save(p3)

    assert pixel_sha256(p1) == pixel_sha256(p2)
    assert pixel_sha256(p1) != pixel_sha256(p3)


def test_safe_extract_visa_tar_filters_products(tmp_path: Path) -> None:
    tar_path = tmp_path / "visa.tar"
    with tarfile.open(tar_path, "w") as tf:
        _add_tar_bytes(tf, "VisA/pcb1/Data/Images/Normal/001.png", b"pcb")
        _add_tar_bytes(tf, "VisA/capsules/Data/Images/Normal/001.png", b"cap")
        _add_tar_bytes(tf, "VisA/candle/Data/Images/Normal/001.png", b"skip")
        _add_tar_bytes(tf, "VisA/split_csv/1cls.csv", b"object,split,label,image\n")
        _add_tar_bytes(tf, "VisA/image_anno.csv", b"image,label\n")
        _add_tar_bytes(tf, "VisA/LICENSE-DATASET", b"CC BY 4.0")

    dest = tmp_path / "extracted"
    extracted = safe_extract_visa_tar(tar_path, dest, ["pcb1", "capsules"])
    assert "pcb1/Data/Images/Normal/001.png" in extracted
    assert "capsules/Data/Images/Normal/001.png" in extracted
    assert "split_csv/1cls.csv" in extracted
    assert "image_anno.csv" in extracted
    assert "LICENSE-DATASET" in extracted
    assert not any("candle" in p for p in extracted)
    assert (dest / "pcb1/Data/Images/Normal/001.png").is_file()


def test_safe_extract_visa_tar_rejects_traversal(tmp_path: Path) -> None:
    tar_path = tmp_path / "evil.tar"
    with tarfile.open(tar_path, "w") as tf:
        _add_tar_bytes(tf, "../escape.txt", b"boom")

    with pytest.raises(ValueError, match="Unsafe tar member"):
        safe_extract_visa_tar(tar_path, tmp_path / "out", ["pcb1"])


def test_safe_extract_visa_tar_rejects_symlink_and_hardlink(tmp_path: Path) -> None:
    sym_tar = tmp_path / "sym.tar"
    with tarfile.open(sym_tar, "w") as tf:
        info = tarfile.TarInfo("pcb1/link.png")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(ValueError, match="Unsafe tar member"):
        safe_extract_visa_tar(sym_tar, tmp_path / "out_sym", ["pcb1"])

    lnk_tar = tmp_path / "lnk.tar"
    with tarfile.open(lnk_tar, "w") as tf:
        info = tarfile.TarInfo("pcb1/hard.png")
        info.type = tarfile.LNKTYPE
        info.linkname = "pcb1/real.png"
        tf.addfile(info)
    with pytest.raises(ValueError, match="Unsafe tar member"):
        safe_extract_visa_tar(lnk_tar, tmp_path / "out_lnk", ["pcb1"])


def test_discover_data_root(tmp_path: Path) -> None:
    # Prefer a root that has split_csv/1cls.csv over one that has only product folders.
    products_only = tmp_path / "a_products_only"
    (products_only / "pcb1").mkdir(parents=True)
    (products_only / "capsules").mkdir(parents=True)

    data_root = tmp_path / "nested" / "visa"
    (data_root / "split_csv").mkdir(parents=True)
    (data_root / "split_csv" / "1cls.csv").write_text("object,split,label,image\n", encoding="utf-8")

    found = discover_data_root([tmp_path], "split_csv/1cls.csv")
    assert found == data_root


def test_write_manifest_and_zip_protects_real_zip(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "result.txt").write_text("hello", encoding="utf-8")

    real_zip = tmp_path / "phase_1_outputs.zip"
    manifest = write_manifest_and_zip(out_dir, real_zip, "abc123", smoke_test=False)
    assert manifest["smoke_test"] is False
    assert "result.txt" in manifest["files"]

    with zipfile.ZipFile(real_zip, "r") as zf:
        parsed = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert parsed["config_hash"] == "abc123"

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        write_manifest_and_zip(out_dir, real_zip, "abc123", smoke_test=True)

    smoke_zip = tmp_path / "phase_1_smoke_outputs.zip"
    smoke_manifest = write_manifest_and_zip(out_dir, smoke_zip, "abc123", smoke_test=True)
    assert smoke_manifest["smoke_test"] is True
