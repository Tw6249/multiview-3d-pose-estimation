"""Asset manifest (configs/assets.json): every model, robot model, calibration and dataset g1_teleop reads, as a
repo-relative path plus sha256.

- Missing asset            -> AssetMissing (a FileNotFoundError; tests skip with the reason).
- Present but other bytes  -> AssetHashMismatch (a ValueError; tests FAIL: a different model is a different
                              experiment and must never be used silently).
Generated artefacts go under outputs/g1_teleop/ (ignored by git through outputs/).
"""
from __future__ import annotations

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from .config import CONFIG_DIR, REPO_ROOT

OUTPUT_ROOT = REPO_ROOT / "outputs" / "g1_teleop"


class AssetMissing(FileNotFoundError):
    pass


class AssetHashMismatch(ValueError):
    pass


_HASH_CACHE: dict[tuple[str, int, int], str] = {}


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """sha256 hex digest; cached per (path, size, mtime) inside the process (large logs are hashed once)."""
    p = Path(path)
    st = p.stat()
    key = (str(p.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _HASH_CACHE:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(chunk), b""):
                h.update(block)
        _HASH_CACHE[key] = h.hexdigest()
    return _HASH_CACHE[key]


@lru_cache(maxsize=1)
def load_manifest() -> dict:
    """configs/assets.json merged with every fragment configs/assets_<pkg>.json (one per work package, so packages
    never edit a shared file). A name declared twice is an error."""
    manifest = json.loads((CONFIG_DIR / "assets.json").read_text(encoding="utf-8"))
    merged = dict(manifest["assets"])
    for frag in sorted(CONFIG_DIR.glob("assets_*.json")):
        extra = json.loads(frag.read_text(encoding="utf-8")).get("assets", {})
        dup = sorted(set(extra) & set(merged))
        if dup:
            raise ValueError(f"{frag.name} redeclares assets {dup}")
        merged.update(extra)
    manifest["assets"] = merged
    return manifest


def asset_entry(name: str) -> dict:
    assets = load_manifest()["assets"]
    if name not in assets:
        raise KeyError(f"asset {name!r} is not declared in configs/assets.json")
    return assets[name]


def asset_path(name: str, *, verify: bool = True) -> Path:
    """Resolved path of a declared asset. For kind "dir" the sha256 applies to entry["check_file"] inside it."""
    entry = asset_entry(name)
    path = REPO_ROOT / entry["path"]
    if not path.exists():
        raise AssetMissing(f"asset {name!r} not found at {entry['path']} ({entry.get('provenance', 'no provenance')})")
    if verify and entry.get("sha256"):
        target = path / entry["check_file"] if entry.get("kind") == "dir" else path
        if not target.exists():
            raise AssetMissing(f"asset {name!r}: check file {target} not found")
        digest = sha256_file(target)
        if digest != entry["sha256"]:
            raise AssetHashMismatch(f"asset {name!r} sha256 {digest[:12]}... != manifest {entry['sha256'][:12]}...")
    return path


def output_dir(*parts: str) -> Path:
    """Directory under outputs/g1_teleop/ (created). Override the root with G1_TELEOP_OUTPUT_ROOT for experiments."""
    root = Path(os.environ.get("G1_TELEOP_OUTPUT_ROOT", OUTPUT_ROOT))
    d = root.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d
