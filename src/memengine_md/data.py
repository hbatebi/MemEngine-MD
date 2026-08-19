from __future__ import annotations

import hashlib
import os
import shutil
import zipfile
from importlib import resources
from pathlib import Path

import yaml

DEFAULT_DATA_ROOT = Path(os.environ.get("MEMENGINE_DATA_ROOT", "~/.cache/memengine-md/datasets")).expanduser()


def _expected_sha256(dataset_name: str) -> str | None:
    registry_path = resources.files("memengine_md") / "resources" / "datasets" / "registry.yaml"
    with registry_path.open(encoding="utf-8") as handle:
        registry = yaml.safe_load(handle) or {}
    entry = (registry.get("datasets") or {}).get(dataset_name) or {}
    return entry.get("sha256")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_extract_zip(archive: Path, destination: Path) -> None:
    destination = destination.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            target = (destination / member.filename).resolve()
            if destination not in target.parents and target != destination:
                raise ValueError(f"Unsafe archive path: {member.filename}")
        zf.extractall(destination)


def install_local(archive: str, dataset_name: str, root: str | None = None) -> Path:
    src = Path(archive).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(src)
    expected = _expected_sha256(dataset_name)
    if expected:
        observed = _sha256(src)
        if observed.lower() != expected.lower():
            raise ValueError(
                f"SHA-256 mismatch for {src.name}: expected {expected}, observed {observed}"
            )
    data_root = Path(root).expanduser().resolve() if root else DEFAULT_DATA_ROOT.resolve()
    dest = data_root / dataset_name
    tmp = data_root / f".{dataset_name}.extracting"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    safe_extract_zip(src, tmp)
    entries = [p for p in tmp.iterdir() if p.name != "__MACOSX"]
    source = entries[0] if len(entries) == 1 and entries[0].is_dir() else tmp
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if source == tmp:
        tmp.rename(dest)
    else:
        shutil.move(str(source), str(dest))
        shutil.rmtree(tmp, ignore_errors=True)
    return dest
