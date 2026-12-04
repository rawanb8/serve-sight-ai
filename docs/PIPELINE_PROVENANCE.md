# Pipeline provenance

| Stage | Recorded source | Application implementation |
|---|---|---|
| RGB decode | Phase 1/2 preprocessing notebooks | `utils/validation.py`, `core/preprocessing.py` |
| Identity preprocessing | Final Phase 4 inference configuration | `IdentityPreprocessor` |
| Detector | Final Phase 4 checkpoint | `YoloDetector` in `core/detection.py` |
| Class mapping | Final configuration | 0 occupied, 1 unoccupied-clean, 2 unoccupied-dirty |
| Inference settings | Final Phase 4 config | 640 px, confidence 0.2, IoU 0.7, max 100 |
| Adaptive policy | Phase 4c frozen policy | Displayed by `views/adaptive_pipeline.py`; live routing remains gated |
| Historical metrics | Phase 4 final system metrics | `views/evaluation.py` |

Numerical artifact values are read from project files. The application does not synthesize accuracy, confidence or model predictions.
