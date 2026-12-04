"""Resolve the authoritative ServeSight project directory."""
import json
import os
from pathlib import Path

from utils.paths import ROOT


LOCAL_RESOURCE_CONFIG = ROOT / "resource-config.json"
DEFAULT_DRIVE_ROOT = Path(
    r"G:\.shortcut-targets-by-id\1sQSQLROy_bqk-zonR8cynFMWiXwYwGEM\ServeSightAI"
)
READABILITY_PROBES = (
    Path("phase2/v2/manifests/approved_table_images.csv"),
    Path("phase4/outputs/20261204_011827_962523/final_system_metrics.json"),
)


def _readable(path: Path) -> bool:
    try:
        with path.open("rb") as stream:
            return bool(stream.read(1))
    except OSError:
        return False


def _configured_path() -> tuple[Path | None, str | None]:
    environment = os.getenv("SERVESIGHT_DATA_ROOT", "").strip()
    if environment:
        return Path(environment).expanduser(), "SERVESIGHT_DATA_ROOT"
    if LOCAL_RESOURCE_CONFIG.is_file():
        try:
            config = json.loads(LOCAL_RESOURCE_CONFIG.read_text(encoding="utf-8"))
            root = config["data_root"]
            if not isinstance(root, str) or not root.strip():
                raise ValueError("data_root must be a non-empty path.")
            return Path(root).expanduser(), "local resource-config.json"
        except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            return None, f"resource-config.json is invalid: {error}"
    return DEFAULT_DRIVE_ROOT, "default Google Drive shortcut"


def resolve_data_root() -> tuple[Path | None, str]:
    candidate, source = _configured_path()
    if candidate is None:
        return _cache_fallback(source or "No resource root configured")
    candidate = candidate.resolve()
    if not candidate.is_dir():
        return _cache_fallback(f"{source} is unavailable: {candidate}")
    missing = [str(relative) for relative in READABILITY_PROBES
               if not _readable(candidate / relative)]
    if missing:
        return _cache_fallback(
            f"{source} is present, but required files cannot be read: {', '.join(missing)}"
        )
    return candidate, source or "Configured project resource root"


def _cache_fallback(reason: str) -> tuple[Path | None, str]:
    cache = (ROOT / "presentation_cache").resolve()
    probes = (Path("phase4/outputs/20261204_011827_962523/final_system_metrics.json"),)
    if cache.is_dir() and all(_readable(cache / item) for item in probes):
        return cache, f"Selective local cache (Drive unavailable: {reason})"
    return None, reason


def data_root() -> Path:
    root, message = resolve_data_root()
    if root is None:
        raise FileNotFoundError(message)
    return root


def resource_path(relative_path: str | Path, *, must_exist: bool = True) -> Path:
    root = data_root()
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Resource path must stay inside the configured project root.")
    if must_exist and not path.is_file():
        raise FileNotFoundError(f"Project resource is missing: {relative_path}")
    return path


def cache_root() -> Path:
    return (ROOT / "presentation_cache").resolve()
