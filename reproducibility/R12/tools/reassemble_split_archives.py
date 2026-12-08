#!/usr/bin/env python3
"""Restore lossless R12 split archives from their checked-in per-archive manifests.

Run from a clone:
  python reproducibility/R12/tools/reassemble_split_archives.py
  python reproducibility/R12/tools/reassemble_split_archives.py --output restored NAME.zip
The script refuses to overwrite any nonmatching existing file.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[3]
MANIFESTS = ROOT / "reproducibility/R12/inventory/parts"

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def restore(meta, output):
    name = meta["name"]
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("Unsafe archive name")
    dest = output / name
    if dest.exists():
        if dest.is_file() and dest.stat().st_size == meta["bytes"] and digest(dest) == meta["sha256"]:
            print("ALREADY VERIFIED", name)
            return
        raise ValueError("Refusing to overwrite: " + str(dest))
    temp = None
    total = 0
    archive_hash = hashlib.sha256()
    try:
        with tempfile.NamedTemporaryFile(dir=output, prefix=name + ".", suffix=".tmp", delete=False) as f:
            temp = Path(f.name)
            for i, p in enumerate(meta["parts"]):
                expected = f"archives/parts/{name}/part-{i:03d}.bin"
                if p["path"] != expected:
                    raise ValueError("Invalid part order/path: " + p["path"])
                data = (ROOT / expected).read_bytes()
                git_hash = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
                if len(data) != p["bytes"] or git_hash != p["git_blob_sha"]:
                    raise ValueError("Part hash or size mismatch: " + expected)
                if "sha256" in p and hashlib.sha256(data).hexdigest() != p["sha256"]:
                    raise ValueError("Part SHA-256 mismatch: " + expected)
                f.write(data)
                total += len(data)
                archive_hash.update(data)
        if total != meta["bytes"] or archive_hash.hexdigest() != meta["sha256"]:
            raise ValueError("Original archive SHA-256 or size mismatch: " + name)
        if dest.exists():
            raise ValueError("Destination appeared during restoration: " + str(dest))
        os.replace(temp, dest)
        print("VERIFIED", name, total, meta["sha256"])
    finally:
        if temp is not None and temp.exists():
            temp.unlink()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="Archive basenames; default: all manifests")
    parser.add_argument("--output", type=Path, default=ROOT / "reassembled_R12")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifests = {p.name.removesuffix(".json"): p for p in sorted(MANIFESTS.glob("*.json"))}
    for name in (args.names or list(manifests)):
        if name not in manifests:
            raise SystemExit("No complete split manifest for " + name)
        restore(json.loads(manifests[name].read_text(encoding="utf-8")), args.output)

if __name__ == "__main__":
    main()
