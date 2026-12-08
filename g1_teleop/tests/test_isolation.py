"""Repository hygiene rules for g1_teleop (independence from the frozen g1_imitation package, no machine paths)."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
FORBIDDEN_PATH = re.compile(r"(/home/|[A-Za-z]:\\\\|[A-Za-z]:/Users|\\Users\\)")


def _py_files():
    return [p for p in PKG.rglob("*.py") if "__pycache__" not in p.parts]


def test_no_import_of_g1_imitation():
    offenders = []
    for path in _py_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            if any(n == "g1_imitation" or n.startswith("g1_imitation.") for n in names):
                offenders.append(f"{path.relative_to(PKG)}:{node.lineno}")
    assert not offenders, f"g1_teleop must not import g1_imitation (port with provenance instead): {offenders}"


def test_no_sys_path_hacks_into_the_old_package():
    me = Path(__file__).resolve()
    offenders = [str(p.relative_to(PKG)) for p in _py_files()
                 if p.resolve() != me and "g1_imitation" in (t := p.read_text(encoding="utf-8")) and "sys.path" in t]
    assert not offenders, offenders


def test_configs_are_json_without_machine_specific_paths():
    for path in (PKG / "configs").glob("*"):
        if path.is_dir():
            continue
        assert path.suffix == ".json", f"configs must be JSON: {path.name}"
        text = path.read_text(encoding="utf-8")
        json.loads(text)
        assert not FORBIDDEN_PATH.search(text), f"{path.name} contains a machine-specific path"


def test_asset_manifest_paths_are_repo_relative():
    from g1_teleop.assets import load_manifest
    load_manifest.cache_clear()
    manifest = load_manifest()          # merges assets_*.json fragments, rejects duplicate names
    for name, entry in manifest["assets"].items():
        p = entry["path"]
        assert not p.startswith("/") and ":" not in p, name
        assert p.startswith(("outputs/", "data/")), f"{name}: assets live in ignored directories"
        if entry.get("sha256"):
            assert re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]), name
