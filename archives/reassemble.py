#!/usr/bin/env python3
"""Reassemble split original archives and verify every source SHA-256.
Run from anywhere: python archives/reassemble.py
No original controller or simulation data is regenerated.
"""
from pathlib import Path
import hashlib
import os
import sys

root = Path(__file__).resolve().parent
part_counts = {
    "TRVB_P0_Figure_Integrated_R3_EN.pdf": 1,
    "TRVB_P0_Figure_Integrated_R3_Bilingual_LaTeX.zip": 2,
    "TRVB_P0_Novelty_Audit.zip": 1,
    "TRVB_Boundary_ClosedLoop_Study.zip": 11,
    "TRVB_P0P1_Reproducible_Study.zip": 63,
}
def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

failed = []
for line in (root / "SHA256SUMS.txt").read_text().splitlines():
    if not line.strip():
        continue
    expected, name = line.split(maxsplit=1)
    name = name.strip().lstrip("*")
    out = root / name
    if out.is_file() and digest(out) == expected:
        print("OK", name)
        continue
    if out.exists():
        print("INVALID existing file; left untouched:", name)
        failed.append(name)
        continue
    n = part_counts.get(name, 0)
    parts = [root / "parts" / name / f"part-{i:03d}.bin" for i in range(n)]
    missing = [p for p in parts if not p.is_file()]
    if n <= 1 or missing:
        print("INCOMPLETE", name, f"({len(parts)-len(missing)}/{n} split parts)")
        failed.append(name)
        continue
    temp = out.with_name(out.name + ".reassembling")
    with temp.open("wb") as f:
        for part in parts:
            with part.open("rb") as r:
                for b in iter(lambda: r.read(1024 * 1024), b""):
                    f.write(b)
    if digest(temp) != expected:
        print("HASH MISMATCH", name)
        temp.unlink()
        failed.append(name)
        continue
    os.replace(temp, out)
    print("OK", name)
if failed:
    print(f"Full archive incomplete: {len(failed)} missing or invalid member(s).")
    sys.exit(1)
print("All original archive members verified.")
