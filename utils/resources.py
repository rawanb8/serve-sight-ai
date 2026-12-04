"""Resolve authoritative project resources without copying large datasets."""
import os
from pathlib import Path

from utils.paths import ROOT


def resolve_data_root() -> tuple[Path | None, str]:
    configured = os.getenv("SERVESIGHT_DATA_ROOT", "").strip()
    candidates = []
    if configured:
        candidates.append(Path(configured).expanduser())
    candidates.extend([
        Path(r"G:\.shortcut-targets-by-id\1sQSQLROy_bqk-zonR8cynFMWiXwYwGEM\ServeSightAI"),
        Path(r"G:\My Drive\ServeSightAI"),
    ])
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve(), "Google Drive resource root"
    cache = ROOT / "presentation_cache"
    if cache.is_dir():
        return cache.resolve(), "local presentation cache"
    return None, "No Drive mount or presentation cache detected"


def cache_root() -> Path:
    return (ROOT / "presentation_cache").resolve()
