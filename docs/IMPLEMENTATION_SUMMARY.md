# Implementation summary

## Source files integrated by application section

| Section | Application source | Verified project resources |
|---|---|---|
| Restaurant Overview | `views/overview.py` | Phase 1 `dataset_summary.csv`, `class_counts.csv`; Phase 4 `final_system_metrics.json` |
| Dataset Explorer | `views/dataset_explorer.py`, `services/dataset_service.py` | Phase 2 `approved_table_images.csv`; source dataset images and YOLO labels under `datasets/raw/` |
| Image Processing Lab | `views/image_lab.py`, `core/preprocessing.py` | `notebooks/phase 2/02_ServeSightAI_Phase2.ipynb` (cells 11–12), `phase2/v2/preprocessing/preprocessing_summary.csv` |
| Adaptive Pipeline | `views/adaptive_pipeline.py`, `core/adaptive.py`, `services/session_service.py` | Phase 4c `quality_router.joblib`, `frozen_adaptive_policy.json`; Phase 4c notebook |
| Live Table Detection | `views/live_detection.py`, `core/detection.py`, `core/pipeline.py`, `services/session_service.py` | Phase 4 checkpoint `best.pt`, `final_inference_config.json`, approved manifest image and label |
| Experiment Studio | `views/experiments.py`, `data/experiments/manifest.json`, `services/research_service.py` | Phase 2 preprocessing summary; Phase 3 `yolo_validation_comparison.csv`; Phase 4 per-class/robustness CSVs; Phase 4b paired comparison; Phase 4c gate selection |
| Model Evaluation | `views/evaluation.py` | Phase 4 `final_system_metrics.json`, `yolo_per_class.csv`, `yolo_confusion.png` |
| Research & Conclusions | `views/research.py`, `services/research_service.py` | Manifest-mapped Phase 1–4c summaries; notebook provenance in `RESOURCE_AUDIT.md` |

`utils/resources.py` resolves the configurable, restart-persistent Drive root and checks actual file readability. `scripts/prepare_presentation_cache.py` copies only selected, source-hashed resources into the ignored local cache. The application navigation exposes only the eight research-integrated sections; legacy demo workflows are not registered.

## Data integrity and remaining limitations

- No simulated data is used in the eight primary sections.
- Only Approved, non-cross-split-duplicate images are offered; their displayed split is the manifest's `assigned_split`.
- The selective cache includes five image/label pairs, including four actual test examples, not the entire dataset. Offline pages restrict image choices to pairs actually present in the cache.
- The Phase 4 test results are historical and previously inspected, not pristine independent evidence.
- Phase 4c synthetic-corruption routing is exploratory, and its score is not calibrated.
- The verified CPU model loaded and produced fresh detections on four manifest-held-out test images; each output was compared with its matching archived Phase 4 prediction. Detailed evidence is in `docs/RESOURCE_AUDIT.md` and `docs/TEST_REPORT.md`.
- The Phase 4c artifact is a serialized dictionary wrapper, not a bare estimator. Its wrapped model, features, actions, and gate are checked against the frozen policy before the adaptive page runs.
