# Resource audit

## Authoritative root

The project resources are mounted through the ServeSightAI shared-drive shortcut:

`G:\.shortcut-targets-by-id\1sQSQLROy_bqk-zonR8cynFMWiXwYwGEM\ServeSightAI`

The repository does not commit raw datasets or backups.

## Verified final artifacts

- Final Phase 4 checkpoint: `phase3/outputs/20261203_120705_820525/yolo_baseline/train/weights/best.pt`
- Expected checkpoint SHA-256: `62d126fc40a9bdbd380a12e119c5d085dc9ff62942a2464ca902d30ade86f76c`
- Local checkpoint: `models/tablesense.pt`
- Final inference configuration: `phase4/outputs/20261204_011827_962523/final_inference_config.json`
- Final system metrics: `phase4/outputs/20261204_011827_962523/final_system_metrics.json`
- Phase 4b frozen restoration policy: `phase4b/outputs/20261204_095212_032740/frozen_restoration_policy.json`
- Phase 4c router: `phase4c/outputs/20261204_112431_834520/quality_router.joblib`
- Phase 4c adaptive policy: `phase4c/outputs/20261204_112431_834520/frozen_adaptive_policy.json`

## Notebook provenance

- Phase 1: `notebooks/01_ServeSightAI_Phase1.ipynb`
- Phase 2: `notebooks/phase 2/02_ServeSightAI_Phase2.ipynb` and the 02A–02D supporting notebooks
- Phase 3: `notebooks/phase 3/03_ServeSightAI_Phase3_complete.ipynb`
- Phase 4 variants: `notebooks/phase 4/04_ServeSightAI_Final_Evaluation.ipynb`, `04B_ServeSightAI_Targeted_Robustness.ipynb`, and `04C_ServeSightAI_Automated_Restoration_Router.ipynb`

## Final decisions

- Phase 4 pipeline: YOLO-only.
- Input policy: original RGB/NumPy decode without enhancement.
- Image size: 640.
- Confidence: 0.2.
- IoU: 0.7.
- Maximum detections: 100.
- Historical evaluation split: `historical_test`, 188 images and 1148 ROIs.
- The historical test was previously inspected; exact-hash and source-stem overlap checks found no rows, but this does not prove scene-level independence.

## Missing or limited resources

- Ultralytics is optional and not guaranteed in the base environment.
- Dataset images remain Drive-backed unless explicitly cached.
- Phase 4c router is present locally, but live routing is not claimed until a validated CPU-compatible loader and end-to-end test are complete.
- Independent external validation remains unavailable.
