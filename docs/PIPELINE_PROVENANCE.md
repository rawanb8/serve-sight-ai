# Pipeline provenance

| Stage | Recorded source | Application implementation |
|---|---|---|
| Resource root | Verified Drive shortcut and ignored local `resource-config.json` | `utils/resources.py` (`SERVESIGHT_DATA_ROOT` override, readable-file probes, selective-cache fallback) |
| Approved data | Phase 2 approved manifest and raw YOLO labels/images | `services/dataset_service.py`; `views/dataset_explorer.py` |
| RGB decode | Phase 1/2 preprocessing notebooks | `services/dataset_service.py`, `core/preprocessing.py` |
| Notebook-derived image operators | `notebooks/phase 2/02_ServeSightAI_Phase2.ipynb`, cells 11–12; `phase2/configs/preprocessing_config.json`; Phase 2 preprocessing summary CSV | `core/preprocessing.py`, `views/image_lab.py` |
| Adaptive quality routing | Phase 4c notebook, local router checksum, and frozen policy | `core/adaptive.py`, `services/session_service.py`, `views/adaptive_pipeline.py` |
| Detector | Final Phase 4 checkpoint and inference config | `core/detection.py`, `core/pipeline.py`, `services/session_service.py`, `views/live_detection.py` |
| Model input policy | Phase 4 final inference configuration | Original RGB input; Ultralytics handles detector letterboxing at 640 |
| Class mapping | Phase 4 final configuration | 0 occupied, 1 unoccupied-clean, 2 unoccupied-dirty |
| Inference settings | Phase 4 final configuration | 640 px, confidence 0.2 default, IoU 0.7, max 100 |
| Experiments | Phase 2 preprocessing, Phase 3 validation, Phase 4/4b/4c CSVs | `data/experiments/manifest.json`, `views/experiments.py`, `services/research_service.py` |
| Evaluation | Phase 4 system metrics, per-class CSV, confusion image | `views/overview.py`, `views/evaluation.py`, `views/research.py` |

Numerical charts are read from project files; no prediction, confidence, metric, or experiment result is synthesized. The Phase 4 historical test split was previously inspected. Phase 4c routing is exploratory, and its score is not a calibrated probability.

Fresh Windows CPU inference was verified on four image UIDs present in the Phase 2 test manifest and absent from its train manifest. The model loaded from the SHA-verified checkpoint with the original-input Phase 4 options; each fresh output was compared with its mapped archived Phase 4 row. All details, class counts, boxes, confidences, router decisions, and comparison results are recorded in `docs/TEST_REPORT.md`.
