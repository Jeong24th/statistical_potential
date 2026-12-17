"""Paths for the calculation steps invoked by replay_all.py."""
import hashlib
import json
import os
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[1]
CALCULATIONS = REFERENCE.parent
if "S21_WORK" not in os.environ:
    raise SystemExit("Run replay_all.py --work NEW_DIRECTORY.")
WORK = Path(os.environ["S21_WORK"]).resolve()
if WORK.is_relative_to(CALCULATIONS) or not WORK.is_dir():
    raise ValueError("Invalid scratch directory.")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_digest(path, expected):
    with path.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
