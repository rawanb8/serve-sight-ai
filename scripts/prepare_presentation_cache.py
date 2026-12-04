"""Preview and copy a selective presentation cache."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


FILES = [
    "phase4/outputs/20261204_011827_962523/final_inference_config.json",
    "phase4/outputs/20261204_011827_962523/final_system_metrics.json",
    "phase4/outputs/20261204_011827_962523/phase4_handoff.json",
    "phase4b/outputs/20261204_095212_032740/experiment_config.json",
    "phase4b/outputs/20261204_095212_032740/phase4b_summary.json",
    "phase4c/outputs/20261204_112431_834520/frozen_adaptive_policy.json",
    "phase4c/outputs/20261204_112431_834520/phase4c_summary.json",
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--cache", default="presentation_cache")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    source, cache = Path(args.source).resolve(), Path(args.cache).resolve()
    selected = [(relative, source / relative) for relative in FILES]
    existing = [(relative, path, path.stat().st_size) for relative, path in selected if path.is_file()]
    print(f"Selected artifacts: {len(existing)}")
    print(f"Total size: {sum(size for _, _, size in existing)} bytes")
    if not args.apply:
        print("Preview only. Re-run with --apply to copy.")
        return
    provenance = []
    for relative, path, size in existing:
        destination = cache / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        provenance.append({"relative_path": relative, "source": str(path), "sha256": sha256(destination), "bytes": size})
    (cache / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Cached {len(provenance)} artifacts to {cache}")


if __name__ == "__main__":
    main()
