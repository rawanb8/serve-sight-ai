# Research runtime and resource integration

## Configure project resources

The local ignored `resource-config.json` stores the verified Google Drive shortcut path and persists across app restarts. Set `SERVESIGHT_DATA_ROOT` to override it for one process. `utils/resources.py` verifies that the approved manifest and Phase 4 metrics can actually be read. Google Drive is read-only.

The app may run from the mounted Drive or a curated local cache. Preview the selected cache files before applying:

```powershell
.\.venv\Scripts\python.exe scripts\prepare_presentation_cache.py --source $env:SERVESIGHT_DATA_ROOT
.\.venv\Scripts\python.exe scripts\prepare_presentation_cache.py --source $env:SERVESIGHT_DATA_ROOT --apply
```

Only listed metrics, manifests, five curated image/annotation pairs (four are held-out test examples), checkpoint, and router are copied. The full dataset is never staged locally.

## Install the optional model runtime

The checkpoint is `phase3/outputs/20261203_120705_820525/yolo_baseline/train/weights/best.pt`, SHA-256 `62d126fc40a9bdbd380a12e119c5d085dc9ff62942a2464ca902d30ade86f76c`. The selective cache places its verified copy at `models/tablesense.pt`. Phase 4 recorded Ultralytics 8.4.226 and PyTorch 2.14.1+cu130. Fresh Windows CPU inference was verified with PyTorch 2.15.0+cpu, torchvision 0.29.2+cpu, Ultralytics 8.4.227, scikit-learn 1.6.1, and joblib 1.6.0; these validated versions are pinned in `requirements-model.txt`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-model.txt
```

The app validates the checkpoint SHA-256 before loading. Default inference settings from Phase 4 are original-image input, 640-pixel inference, confidence 0.2, NMS IoU 0.7, and at most 100 detections. Class IDs are 0 occupied, 1 unoccupied-clean, and 2 unoccupied-dirty. Live inference was run on four test-manifest images and compared with archived Phase 4 outputs; exact evidence is in `TEST_REPORT.md`. The Live Table Detection page reports the selected dataset image, configured checkpoint, output classes/confidences/boxes, and processing trace after inference runs.

Ultralytics requires `opencv-python`; the base requirement now uses that distribution rather than `opencv-python-headless`. The existing validated environment still has both distributions (`opencv-python` 5.1.0.95 and `opencv-python-headless` 4.14.0.94), but `cv2` resolves to 5.1.0 and router preprocessing and detector inference passed. For a clean install, do not add the headless distribution alongside Ultralytics' OpenCV dependency.

## Dataset and preprocessing

The Dataset Explorer and inference page load only `Approved` manifest rows that are not marked as cross-split duplicates. All split labels use the leakage-reviewed `assigned_split`, not the original directory split. Image bytes are decoded through `BytesIO` to support the mounted Windows Drive path.

Phase 2 RGB operators are ported to `core/preprocessing.py`: gamma and adaptive gamma, 1st–99th percentile Lab luminance stretch, CLAHE, Gaussian and median filters, and Canny edges. The final Phase 4 detector policy still uses identity preprocessing. The Phase 4c router is wired through the frozen policy and its SHA-verified `quality_router.joblib`; adaptive routing remains explicitly exploratory, and its score is not calibrated.

## Research CSVs and interpretation

`data/experiments/manifest.json` maps actual Phase 1/2/3/4/4b/4c CSVs to Experiment Studio and Research & Conclusions. Each mapping declares required columns; invalid paths, missing files, unreadable CSVs, and malformed mappings surface errors rather than sample results.

Phase 4 metrics use a historical test split that was previously inspected, so they are not pristine independent-test evidence. Phase 4b/4c synthetic-corruption results do not prove robustness to real camera conditions. A validated persistent-ID tracker for arbitrary uploaded video and independent annotated evaluation remain future work.
