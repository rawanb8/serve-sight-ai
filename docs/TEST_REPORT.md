# Test report

## Automated and page validation

Run the project suite with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Latest full result: **47 passed in 8.18s**. This includes all eight Streamlit page loads against the configured Drive root, resource and dataset parsing, preprocessing, and the Phase 4c artifact-format checks.

The eight-page app test was also run with `SERVESIGHT_DATA_ROOT` pointed at a deliberately unavailable path; it passed **2 tests in 10.15s**, resolving resources only from the selective offline cache. The cache currently contains 36 artifacts totaling 8,163,804 bytes, including five image/label pairs and both local model artifacts. The full dataset was not copied.

The running app at `http://localhost:8501` was navigated through all eight sidebar sections with no failed responses or application error alerts. Live Table Detection completed fresh baseline inference on the held-out dark test image (`image_id=124`): 10 unoccupied-clean predictions, 10 annotated ground-truth objects, and a visible processing trace. Its adaptive checkbox was then enabled for the same held-out image; the app routed it to `none` at score 0.673 and completed YOLO inference with 10 detections. The Adaptive Pipeline page also loaded the actual router, computed its 25 features, and displayed the frozen-gate decision on a real dataset image. Pylance found no unresolved project imports or error-severity diagnostics.

## Dependency and artifact compatibility

Validated `.venv` versions:

| Package | Version |
|---|---|
| PyTorch | `2.15.0+cpu` |
| Torchvision | `0.29.2+cpu` |
| Ultralytics | `8.4.227` |
| scikit-learn | `1.6.1` |
| joblib | `1.6.0` |
| Imported OpenCV | `5.1.0` |

`pip check` reported no broken requirements, and `torchvision.ops.nms` passed a CPU smoke test. The router's serialized estimator was created with scikit-learn 1.6.1; the environment was aligned to that version, and loading then produced zero version warnings. The current environment also contains `opencv-python-headless 4.14.0.94`; `cv2` resolves to 5.1.0 and actual preprocessing/inference passed.

Detector checkpoint: `models/tablesense.pt`, 6,248,170 bytes, SHA-256 `62d126fc40a9bdbd380a12e119c5d085dc9ff62942a2464ca902d30ade86f76c`.

Router: `models/quality_router.joblib`, SHA-256 `08bc5943d18195757dae1cf4529c5a0c827dc23f9db843686fd7c98f892b94c8`. The verified artifact is a dictionary wrapping `model`, `feature_columns`, `gate`, and `actions`; the application validates those fields against `frozen_adaptive_policy.json` before use.

Fresh inference settings matched the Phase 4 policy: original image input, confidence `0.20`, image size `640`, NMS IoU `0.70`, maximum `100`; class IDs are 0 occupied, 1 unoccupied-clean, 2 unoccupied-dirty.

## Fresh held-out inference and router decisions

All four inputs are listed in `phase2/v2/manifests/test.txt` and absent from `train.txt`. Their source SHA-256 values match the Phase 4 `dataset_audit.csv`. The normal sample is physically stored under the raw `train/images` directory but is assigned to the held-out test manifest; split membership is taken from the verified manifest, not the folder name.

Coordinates below are fresh original-image pixel boxes. Each item is `class confidence [x1,y1,x2,y2]`.

| Condition, archive ID, and image UID | Measured brightness / Laplacian variance | Fresh counts | Phase 4c decision |
|---|---:|---|---|
| Dark, 124 — `table_detection/test/images/OTW_N2-D7_2_jpg.rf.6d4abe0d21523be33ecd0c34fcc06f6f.jpg` | 56.055 / 1287.189 | 10 unoccupied-clean | `none`, 0.673 |
| Brightest available, 2 — `table_detection/test/images/-6-_jpg.rf.b217f4872c40317992408c2687b49586.jpg` | 140.618 / 234.109 | 2 occupied, 7 unoccupied-clean | `none`, 0.993 |
| Normal, 580 — `table_detection/train/images/MP-SPB_N1-D8_1_jpg.rf.a3223722b477c6025c0bdef41661ce3f.jpg` | 113.293 / 2640.534 | 8 occupied | `none`, 0.649 |
| Challenging/lowest sharpness, 3 — `table_detection/test/images/-7-_jpg.rf.c4380a25c50452ee9505c06b6ad9a8d8.jpg` | 103.524 / 203.952 | 1 unoccupied-clean | `none`, 0.993 |

Exact fresh detections:

- **Dark:** unoccupied-clean `0.742536 [202,207,334,382]`; `0.722541 [320,191,445,341]`; `0.674872 [192,101,288,229]`; `0.646390 [35,328,128,556]`; `0.594950 [321,342,487,514]`; `0.540852 [67,188,131,327]`; `0.443399 [288,100,390,200]`; `0.333354 [272,20,346,81]`; `0.277115 [488,172,580,342]`; `0.214796 [84,105,138,197]`.
- **Brightest available:** occupied `0.484182 [406,223,525,335]`; unoccupied-clean `0.470728 [564,78,627,145]`; unoccupied-clean `0.432076 [567,3,637,74]`; occupied `0.388805 [405,214,616,341]`; unoccupied-clean `0.381761 [555,152,614,211]`; unoccupied-clean `0.318019 [518,7,569,83]`; unoccupied-clean `0.274672 [511,88,563,146]`; unoccupied-clean `0.230706 [467,95,515,147]`; unoccupied-clean `0.225626 [607,145,640,220]`.
- **Normal:** occupied `0.867919 [286,235,407,373]`; `0.839392 [254,360,424,601]`; `0.804367 [297,145,393,250]`; `0.751020 [113,178,231,287]`; `0.548332 [0,558,112,640]`; `0.504381 [0,395,128,604]`; `0.415908 [100,100,144,159]`; `0.354005 [109,177,231,358]`.
- **Challenging:** unoccupied-clean `0.273158 [1,329,170,416]`.

The verified router computed its 25-feature vector on each real RGB image, returned a `640×640×3 uint8` output, and applied the frozen 0.50 gate. It selected `none` on all four examples; these runs verify routing, not that restoration improves real-camera performance. Scores are uncalibrated. The brightest test sample has mean intensity 140.618/255, so it is only relatively bright within this test split, not high-key.

## Comparison with archived Phase 4 results

Fresh outputs were compared to the archived `yolo_operating_predictions.csv` rows mapped by `dataset_audit.csv`; historical outputs were not used as inference substitutes. Under equivalent options, all **28/28** fresh detections matched an archived same-class box at IoU ≥ 0.50. Per-image best matched IoUs: `0.990190`, `0.989367`, `0.992454`, `0.984438`. Confidence MAE: `0`, `0`, `0`, `0.000001`.

The Phase 4 test split was previously inspected and remains historical rather than pristine independent evidence. Phase 4c validation used synthetic corruptions; its router remains exploratory. No model was retrained, and Google Drive was read only.
