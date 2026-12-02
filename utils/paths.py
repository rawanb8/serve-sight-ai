"""Resolve application paths relative to the repository."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def inside(root: Path, value: str) -> Path:
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path must stay within {root.name}.")
    return path
