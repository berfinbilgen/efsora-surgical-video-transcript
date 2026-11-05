#!/usr/bin/env python3
"""Copy all .jpg files from a source folder into ./internal_frame8.

Usage:
    python scripts/collect_frame8.py <source_folder>
"""

import shutil
import sys
from pathlib import Path

if len(sys.argv) != 2:
    sys.exit("Usage: python collect_frame8.py <source_folder>")

src = Path(sys.argv[1])
dst = Path("internal_frame8")
dst.mkdir(exist_ok=True)

count = 0
for f in src.rglob("*.jpg"):
    if any("internal_frame" in p for p in f.parts[:-1]):
        continue
    shutil.copy2(f, dst / f.name)
    count += 1

print(f"Copied {count} .jpg file(s) to {dst}")
