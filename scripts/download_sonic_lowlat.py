#!/usr/bin/env python3
"""Download and SHA256-verify GEAR-SONIC low_latency ONNX weights from Hugging Face.

Files are saved under outputs/local_cpu/robot-assets/controller-comparison/sonic_low_latency/
matching g1_teleop/configs/assets_sonic_lowlat.json.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEST_DIR = ROOT / "outputs" / "local_cpu" / "robot-assets" / "controller-comparison" / "sonic_low_latency"
BASE_URL = "https://huggingface.co/nvidia/GEAR-SONIC/resolve/main/low_latency"

FILES: tuple[tuple[str, str], ...] = (
    ("observation_config.yaml", "582b9a273a3d69fbf49ae59b39295a3be2b4a295e195ef4cf674b5e2571c90ab"),
    ("model_encoder.onnx", "60be43157f57d812f38bdbb740a5de5d5d070e8840d9edc16f02a91a6d06255b"),
    ("model_decoder.onnx", "c4ac2e74045e7cbfb568f15e6bf47ea7ce023df7a94322af50be223e0a628bab"),
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "g1-teleop-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        read = 0
        while True:
            buf = resp.read(1 << 20)
            if not buf:
                break
            out.write(buf)
            read += len(buf)
            if total > 0:
                pct = 100.0 * read / total
                print(f"\r  {dst.name}: {read / 1e6:.1f}/{total / 1e6:.1f} MB ({pct:.0f}%)", end="", flush=True)
    if total > 0:
        print()
    tmp.replace(dst)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", type=Path, default=DEST_DIR)
    ap.add_argument("--force", action="store_true", help="re-download even if existing file matches sha256")
    args = ap.parse_args(argv)

    args.dest.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES:
        dst = args.dest / name
        if dst.exists() and not args.force:
            got = _sha256(dst)
            if got == expected:
                print(f"[ok] {name}: already present ({got[:12]}...)")
                continue
            print(f"[warn] {name}: sha256 mismatch ({got[:12]} != {expected[:12]}), re-downloading")
        url = f"{BASE_URL}/{name}"
        print(f"[download] {url} -> {dst}")
        _download(url, dst)
        got = _sha256(dst)
        if got != expected:
            print(f"ERROR: {name} sha256 mismatch: got {got}, expected {expected}", file=sys.stderr)
            return 1
        print(f"[verified] {name}: {got[:12]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
