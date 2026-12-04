# Resource audit

## Authoritative root and persistence

The verified Google Drive shortcut resolves to:

`G:\.shortcut-targets-by-id\1sQSQLROy_bqk-zonR8cynFMWiXwYwGEM\ServeSightAI`

The ignored local `resource-config.json` stores that path for restarts. `SERVESIGHT_DATA_ROOT` overrides it. `utils/resources.py` probes actual file reads before accepting a root. If Drive is unavailable, it may use only the selective `presentation_cache`; uncached files fail visibly.

## Verified dataset files

- `results/phase1_v2/metrics/dataset_summary.csv`: 5 datasets, 13,827 indexed images.
- `results/phase1_v2/metrics/class_counts.csv`: 95,411 recorded annotations across the reported class/split rows.
- `phase2/v2/manifests/approved_table_images.csv`: 1,679 approved, non-cross-split-duplicate `table_detection` records: 1,282 train, 209 validation, and 188 test, using leakage-resolved `assigned_split`.
- A curated image/annotation pair was read and decoded: `datasets/raw/table_detection/train/images/MBK_CH02_2_jpg.rf.8871cde25e4b3e316449e006099bdda0.jpg` and matching `labels/...txt`. It is 640×640 RGB with 9 YOLO label rows. Its manifest-assigned split is `valid`, although its raw source folder is `train`.
- Four inference examples were decoded from the approved test manifest with readable YOLO labels: `OTW_N2-D7_2_jpg.rf.6d4abe0d21523be33ecd0c34fcc06f6f.jpg` (dark), `-6-_jpg.rf.b217f4872c40317992408c2687b49586.jpg` (brightest available), `MP-SPB_N1-D8_1_jpg.rf.a3223722b477c6025c0bdef41661ce3f.jpg` (normal), and `-7-_jpg.rf.c4380a25c50452ee9505c06b6ad9a8d8.jpg` (lowest sharpness). Each is in `phase2/v2/manifests/test.txt` and absent from `train.txt`.

The current selective offline cache contains 36 selected artifacts totaling 8,163,804 bytes, including five curated image/label pairs, summary CSVs, the approved manifest, evaluation figures, model checkpoint, and router. It does not copy the full dataset.

## Verified model and evaluation artifacts

- Phase 4 checkpoint source: `phase3/outputs/20261203_120705_820525/yolo_baseline/train/weights/best.pt`
- Local checkpoint: `models/tablesense.pt`, 6,248,170 bytes
- Checkpoint SHA-256: `62d126fc40a9bdbd380a12e119c5d085dc9ff62942a2464ca902d30ade86f76c`
- Inference configuration: `phase4/outputs/20261204_011827_962523/final_inference_config.json`
- Original Phase 4 recorded runtime provenance: Ultralytics 8.4.226, PyTorch 2.14.1+cu130, scikit-learn 1.6.1, OpenCV 4.14.0.
- Verified Windows CPU runtime: PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, Ultralytics 8.4.227, scikit-learn 1.6.1, joblib 1.6.0, and imported OpenCV 5.1.0. CPU torchvision NMS passed; `pip check` reported no broken requirements.
- Phase 4 system metrics: `phase4/outputs/20261204_011827_962523/final_system_metrics.json`
- Historical test: 188 images and 1,148 ROIs; mAP50 0.52461, mAP50-95 0.25261, macro-F1 0.56987.
- A recorded Phase 4 prediction row (`image_id=1`) maps through `final_evaluation/dataset_audit.csv` to approved image `table_detection/test/images/-3-_jpg.rf.642909bae7bdf1a2719add40fb436fa9.jpg` (`assigned_split=test`). The image decoded as 640×640 with 6 ground-truth objects. `final_evaluation/yolo_operating_predictions.csv` records 5 predictions: occupied at 0.605788, 0.454034, 0.394981, and 0.388417; unoccupied-clean at 0.487909. These are historical Phase 4 outputs, not a new inference run from the Streamlit app.
- Phase 4c router source: `phase4c/outputs/20261204_112431_834520/quality_router.joblib`
- Local router: `models/quality_router.joblib`; SHA-256 `08bc5943d18195757dae1cf4529c5a0c827dc23f9db843686fd7c98f892b94c8`
- Frozen Phase 4c policy: `phase4c/outputs/20261204_112431_834520/frozen_adaptive_policy.json`

The historical test was previously inspected and is not pristine independent evidence. Exact-hash and source-stem overlap checks do not prove scene-level independence. Synthetic corruption results do not establish real-camera image-quality assessment.

## Integrated research outputs

All mapped CSVs were opened and their required column headers checked against `data/experiments/manifest.json`:

- Phase 1 inventory and brightness/contrast: `results/phase1_v2/metrics/dataset_summary.csv`, `results/metrics/brightness_contrast_summary.csv`
- Phase 2 feature, segmentation, and preprocessing summaries: `phase2/v2/features/feature_quality_report.csv`, `phase2/v2/features/segmentation_comparison.csv`, `phase2/v2/preprocessing/preprocessing_summary.csv`
- Phase 3 validation comparison: `phase3/outputs/20261204_corrected_phase3/yolo_validation_comparison.csv`
- Phase 4 per-class and synthetic-corruption metrics: `phase4/outputs/20261204_011827_962523/final_evaluation/yolo_per_class.csv`, `phase4/outputs/20261204_011827_962523/robustness/robustness_metrics.csv`
- Phase 4b paired restoration: `phase4b/outputs/20261204_095212_032740/robustness/historical_paired_comparison.csv`
- Phase 4c gate selection: `phase4c/outputs/20261204_112431_834520/robustness/gate_selection.csv`

## Notebook provenance

- Phase 1: `notebooks/01_ServeSightAI_Phase1.ipynb`
- Phase 2: `notebooks/phase 2/02_Image_preparation_and_feature_extraction.ipynb`, `02A_Dataset_Leakage_Resolution.ipynb`, `02C_segmentation_features_clean.ipynb`, `02D_Pipeline_Integration_Augmentation_QA.ipynb`, and `02_ServeSightAI_Phase2.ipynb`
- Phase 3: `notebooks/phase 3/03_ServeSightAI_Phase3_clean.ipynb`
- Phase 4: `notebooks/phase 4/04_ServeSightAI_Final_Evaluation_and_Robustness.ipynb`
- Phase 4b: `notebooks/phase 4/04B_ServeSightAI_Targeted_Image_Restoration.ipynb`
- Phase 4c: `notebooks/phase 4/04C_ServeSightAI_Automatic_Quality_Routing.ipynb`

## Fresh live-inference verification

The local checkpoint `models/tablesense.pt` loaded successfully after its SHA-256 matched the Phase 4 configuration. The actual Phase 4c serialized artifact is a dictionary containing `model`, `feature_columns`, `gate`, and `actions`; `services/session_service.py` now validates and unwraps that format against the frozen policy before preprocessing. Its scikit-learn runtime is aligned to the artifact's 1.6.1 version; router loading produced no version warnings.

Inference ran with the recorded original-image policy: confidence 0.20, image size 640, NMS IoU 0.70, and max 100 detections. All four selected image UIDs occur in the leakage-reviewed `test.txt`, not `train.txt`, and their source SHA-256 values match the Phase 4 dataset audit. The normal case is stored in the raw `train/images` folder, but is assigned to the held-out test manifest; the manifest split, not the source folder name, defines its use.

| Case and Phase 4 image ID | Source image UID | Measured brightness / Laplacian variance | Fresh detections and class counts | Phase 4c decision |
|---|---|---:|---|---|
| Dark, ID 124 | `table_detection/test/images/OTW_N2-D7_2_jpg.rf.6d4abe0d21523be33ecd0c34fcc06f6f.jpg` | 56.055 / 1287.189 | 10 unoccupied-clean; confidence range 0.214796–0.742536 | `none`, score 0.673, gate 0.50 |
| Brightest available, ID 2 | `table_detection/test/images/-6-_jpg.rf.b217f4872c40317992408c2687b49586.jpg` | 140.618 / 234.109 | 2 occupied + 7 unoccupied-clean; confidence range 0.225626–0.484182 | `none`, score 0.993, gate 0.50 |
| Normal, ID 580 | `table_detection/train/images/MP-SPB_N1-D8_1_jpg.rf.a3223722b477c6025c0bdef41661ce3f.jpg` | 113.293 / 2640.534 | 8 occupied; confidence range 0.354005–0.867919 | `none`, score 0.649, gate 0.50 |
| Challenging/lowest sharpness, ID 3 | `table_detection/test/images/-7-_jpg.rf.c4380a25c50452ee9505c06b6ad9a8d8.jpg` | 103.524 / 203.952 | 1 unoccupied-clean at 0.273158 | `none`, score 0.993, gate 0.50 |

Every listed detection includes a fresh original-image pixel box and confidence. Representative boxes: dark clean 0.742536 `[202,207,334,382]`; brightest occupied 0.484182 `[406,223,525,335]`; normal occupied 0.867919 `[286,235,407,373]`; challenging clean 0.273158 `[1,329,170,416]`. The full per-detection table is rendered by Live Table Detection after inference.

The four fresh outputs were matched one-to-one by class to the archived `yolo_operating_predictions.csv` rows referenced by `dataset_audit.csv`: 28/28 detections had IoU ≥0.50. Per-image best matched IoUs were 0.990190, 0.989367, 0.992454, and 0.984438; confidence MAE was 0, 0, 0, and 0.000001 respectively. Fresh results are model inference, not substituted historical outputs.

The brightest held-out sample available has mean intensity 140.618/255, so it is only the brightest relative to this test split, not a high-key image. The four real samples all routed to `none`; this confirms the route executes but does not demonstrate a non-identity restoration on these conditions. Phase 4c remains exploratory and its score uncalibrated.

The Streamlit Live Table Detection button also completed fresh inference in the running app, and the Adaptive Pipeline page executed the actual router and displayed its processing trace. The app's eight primary pages were verified against Drive; the cache-only page suite is recorded in `TEST_REPORT.md`. Google Drive originals were read only; no training was performed.
