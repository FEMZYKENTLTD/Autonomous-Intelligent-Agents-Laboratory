#!/usr/bin/env python3
"""Build the release archive AIAL.zip.

    python scripts/package_zip.py            # writes AIAL.zip
    python scripts/package_zip.py --out X.zip

The archive contains the application, the tests, the scripts and the documentation, under a
top-level ``AIAL/`` folder so that it extracts into a directory. Build artefacts, caches, the
virtual environment and the archive itself are excluded.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "AIAL.zip"
FOLDER = "AIAL"

# Directories and patterns that never go into the archive.
EXCLUDE_DIRS = {
    ".git",
    ".github",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".coverage",
    "htmlcov",
    "node_modules",
    ".venv",
    "venv",
    "env",
    ".idea",
    ".vscode",
    "build",
    "dist",
    ".eggs",
}
EXCLUDE_SUFFIXES = (".pyc", ".pyo", ".egg-info", ".coverage", ".log")
EXCLUDE_FILES = {"AIAL.zip", ".DS_Store", "Thumbs.db", "secrets.toml"}

# Paths included explicitly, in this order, so the archive is stable.
INCLUDE = [
    "README.md",
    "LICENSE",
    "app.py",
    "pyproject.toml",
    "requirements.txt",
    "requirements-dev.txt",
    ".streamlit",
    "src",
    "tests",
    "scripts",
    "docs",
]


def is_excluded(path: Path, root: Path) -> bool:
    relative = path.relative_to(root)
    if str(relative) in EXCLUDE_FILES or relative.name in EXCLUDE_FILES:
        return True
    for part in relative.parts[:-1]:
        if part in EXCLUDE_DIRS:
            return True
    if path.name.endswith(EXCLUDE_SUFFIXES):
        return True
    return False


def collect(root: Path) -> list[Path]:
    found: list[Path] = []
    for entry in INCLUDE:
        path = root / entry
        if not path.exists():
            print(f"warning: {entry} is missing and will be skipped")
            continue
        if path.is_file():
            if not is_excluded(path, root):
                found.append(path)
        else:
            found.extend(sorted(p for p in path.rglob("*") if p.is_file() and not is_excluded(p, root)))
    # A file listed twice (not the case today) would be zipped twice; keep the order stable.
    unique: dict[Path, None] = dict.fromkeys(found)
    return list(unique)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="output ZIP path")
    args = parser.parse_args()
    out = Path(args.out)
    files = collect(ROOT)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            archive.write(path, Path(FOLDER) / path.relative_to(ROOT))
    total = sum(path.stat().st_size for path in files)
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KiB, {len(files)} files, "
          f"{total / 1024:.0f} KiB uncompressed)")
    with zipfile.ZipFile(out) as archive:
        names = archive.namelist()
        bad = archive.testzip()
    if bad:
        raise SystemExit(f"archive is corrupt: {bad}")
    print(f"archive checks out: {len(names)} entries")
    for name in names[:8]:
        print("  ", name)
    print("   …")


if __name__ == "__main__":
    main()
