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
    "phase4/outputs/20261204_011827_962523/final_evaluation/yolo_per_class.csv",
    "phase4/outputs/20261204_011827_962523/final_evaluation/yolo_confusion.png",
    "phase4/outputs/20261204_011827_962523/robustness/robustness_metrics.csv",
    "results/phase1_v2/metrics/dataset_summary.csv",
    "results/phase1_v2/metrics/class_counts.csv",
    "results/metrics/brightness_contrast_summary.csv",
    "phase2/v2/manifests/approved_table_images.csv",
    "phase2/configs/preprocessing_config.json",
    "phase2/v2/preprocessing/preprocessing_summary.csv",
    "phase3/outputs/20261204_corrected_phase3/yolo_validation_comparison.csv",
    "phase2/v2/features/feature_quality_report.csv",
    "phase2/v2/features/segmentation_comparison.csv",
    "datasets/prepared/table_detection_enhanced/data.yaml",
    "datasets/raw/table_detection/train/images/MBK_CH02_2_jpg.rf.8871cde25e4b3e316449e006099bdda0.jpg",
    "datasets/raw/table_detection/train/labels/MBK_CH02_2_jpg.rf.8871cde25e4b3e316449e006099bdda0.txt",
    "datasets/raw/table_detection/test/images/OTW_N2-D7_2_jpg.rf.6d4abe0d21523be33ecd0c34fcc06f6f.jpg",
    "datasets/raw/table_detection/test/labels/OTW_N2-D7_2_jpg.rf.6d4abe0d21523be33ecd0c34fcc06f6f.txt",
    "datasets/raw/table_detection/test/images/-6-_jpg.rf.b217f4872c40317992408c2687b49586.jpg",
    "datasets/raw/table_detection/test/labels/-6-_jpg.rf.b217f4872c40317992408c2687b49586.txt",
    "datasets/raw/table_detection/train/images/MP-SPB_N1-D8_1_jpg.rf.a3223722b477c6025c0bdef41661ce3f.jpg",
    "datasets/raw/table_detection/train/labels/MP-SPB_N1-D8_1_jpg.rf.a3223722b477c6025c0bdef41661ce3f.txt",
    "datasets/raw/table_detection/test/images/-7-_jpg.rf.c4380a25c50452ee9505c06b6ad9a8d8.jpg",
    "datasets/raw/table_detection/test/labels/-7-_jpg.rf.c4380a25c50452ee9505c06b6ad9a8d8.txt",
    "phase4b/outputs/20261204_095212_032740/experiment_config.json",
    "phase4b/outputs/20261204_095212_032740/phase4b_summary.json",
    "phase4b/outputs/20261204_095212_032740/frozen_restoration_policy.json",
    "phase4b/outputs/20261204_095212_032740/robustness/historical_paired_comparison.csv",
    "phase4c/outputs/20261204_112431_834520/frozen_adaptive_policy.json",
    "phase4c/outputs/20261204_112431_834520/phase4c_summary.json",
    "phase4c/outputs/20261204_112431_834520/robustness/gate_selection.csv",
    "phase4c/outputs/20261204_112431_834520/robustness/calibration_conditions.csv",
]
MODEL_FILES = {
    "phase3/outputs/20261203_120705_820525/yolo_baseline/train/weights/best.pt": "models/tablesense.pt",
    "phase4c/outputs/20261204_112431_834520/quality_router.joblib": "models/quality_router.joblib",
}
REQUIRED_FILES = {
    "phase2/v2/manifests/approved_table_images.csv",
    "phase4/outputs/20261204_011827_962523/final_system_metrics.json",
    "phase2/v2/preprocessing/preprocessing_summary.csv",
    "phase3/outputs/20261204_corrected_phase3/yolo_validation_comparison.csv",
    "phase3/outputs/20261203_120705_820525/yolo_baseline/train/weights/best.pt",
    "phase4c/outputs/20261204_112431_834520/quality_router.joblib",
    "datasets/raw/table_detection/train/images/MBK_CH02_2_jpg.rf.8871cde25e4b3e316449e006099bdda0.jpg",
    "datasets/raw/table_detection/train/labels/MBK_CH02_2_jpg.rf.8871cde25e4b3e316449e006099bdda0.txt",
    "datasets/raw/table_detection/test/images/OTW_N2-D7_2_jpg.rf.6d4abe0d21523be33ecd0c34fcc06f6f.jpg",
    "datasets/raw/table_detection/test/labels/OTW_N2-D7_2_jpg.rf.6d4abe0d21523be33ecd0c34fcc06f6f.txt",
    "datasets/raw/table_detection/test/images/-6-_jpg.rf.b217f4872c40317992408c2687b49586.jpg",
    "datasets/raw/table_detection/test/labels/-6-_jpg.rf.b217f4872c40317992408c2687b49586.txt",
    "datasets/raw/table_detection/train/images/MP-SPB_N1-D8_1_jpg.rf.a3223722b477c6025c0bdef41661ce3f.jpg",
    "datasets/raw/table_detection/train/labels/MP-SPB_N1-D8_1_jpg.rf.a3223722b477c6025c0bdef41661ce3f.txt",
    "datasets/raw/table_detection/test/images/-7-_jpg.rf.c4380a25c50452ee9505c06b6ad9a8d8.jpg",
    "datasets/raw/table_detection/test/labels/-7-_jpg.rf.c4380a25c50452ee9505c06b6ad9a8d8.txt",
}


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
    selected = [(relative, source / relative, cache / relative) for relative in FILES]
    selected.extend((relative, source / relative, Path(__file__).resolve().parents[1] / destination)
                    for relative, destination in MODEL_FILES.items())
    existing = [(relative, path, destination, path.stat().st_size)
                for relative, path, destination in selected if path.is_file()]
    missing = [relative for relative, path, _ in selected if not path.is_file()]
    print(f"Selected artifacts: {len(existing)}")
    print(f"Total size: {sum(size for _, _, _, size in existing)} bytes")
    if missing:
        print("Unavailable optional artifacts:")
        for relative in missing:
            print(f"  {relative}")
    required_missing = REQUIRED_FILES.intersection(missing)
    if required_missing:
        raise FileNotFoundError("Required cache artifacts are missing: " + ", ".join(sorted(required_missing)))
    for relative, path, destination, size in existing:
        print(f"{size:>10} bytes  {relative} -> {destination}")
    if not args.apply:
        print("Preview only. Re-run with --apply to copy.")
        return
    provenance = []
    for relative, path, destination, size in existing:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
        provenance.append({"source_relative_path": relative, "destination": str(destination),
                           "source": str(path), "sha256": sha256(destination), "bytes": size})
    (cache / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"Cached {len(provenance)} artifacts to {cache}")


if __name__ == "__main__":
    main()
