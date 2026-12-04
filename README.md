# ServeSightAI · TableSense

TableSense is the existing Streamlit research application for restaurant-table imagery. Its eight primary pages use the verified ServeSightAI dataset, notebook-derived image processing, recorded evaluation artifacts, and the Phase 4 YOLO checkpoint. The overview and research pages do not seed or substitute simulated operational data.

## Run on Windows

The local, ignored `resource-config.json` persists the verified Google Drive root across Streamlit restarts. `SERVESIGHT_DATA_ROOT` overrides it for the current process.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

For actual YOLO inference and Phase 4c adaptive routing, install the optional model dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-model.txt
```

Inference requires the verified checkpoint and checks its SHA-256 before loading. Google Drive is read-only. The app can read the mounted Drive directly or use a selectively prepared, ignored local cache:

```powershell
$env:SERVESIGHT_DATA_ROOT = 'G:\.shortcut-targets-by-id\1sQSQLROy_bqk-zonR8cynFMWiXwYwGEM\ServeSightAI'
.\.venv\Scripts\python.exe scripts\prepare_presentation_cache.py --source $env:SERVESIGHT_DATA_ROOT
.\.venv\Scripts\python.exe scripts\prepare_presentation_cache.py --source $env:SERVESIGHT_DATA_ROOT --apply
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The cache script previews selected files before copying. It never copies complete datasets or modifies Drive files. The current presentation cache contains 36 selected artifacts (about 8.16 MB), including four approved test examples with their labels, research summaries, the checkpoint, and router. Missing resources are reported rather than replaced with fixture data.

The model runtime is pinned to the validated CPU versions in `requirements-model.txt`; scikit-learn matches the version used to serialize the Phase 4c router.

Run the test suite with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Application pages

1. **Restaurant Overview** — approved-dataset and recorded Phase 4 evaluation statistics.
2. **Dataset Explorer** — approved images, YOLO annotations, and leakage-reviewed assigned splits.
3. **Image Processing Lab** — notebook-derived preprocessing operators and image-quality measurements.
4. **Adaptive Pipeline** — frozen Phase 4c quality router and explicitly exploratory routing.
5. **Live Table Detection** — fresh inference on approved dataset samples, with checkpoint, classes, confidence, boxes, and processing trace.
6. **Experiment Studio** — Phase 2 preprocessing, Phase 4 detector, Phase 4b restoration, and Phase 4c gate CSVs.
7. **Model Evaluation** — recorded evaluation metrics and confusion matrix.
8. **Research & Conclusions** — mapped Phase 1–4c results and methodology limitations.

## Repository map

```text
app.py                  Streamlit entry point and primary navigation
config.json             App settings and model/resource paths
views/                  Eight research pages and legacy source modules
components/              Shared UI
core/                   Preprocessing, adaptive routing, detection and contracts
services/                Dataset, research, session and history loading
utils/resources.py       Configurable Drive root and readable-file checks
data/experiments/        Research artifact manifest
models/                  Ignored local checkpoint/router cache
presentation_cache/      Ignored selective offline presentation cache
tests/                   Focused service, preprocessing and app tests
docs/                    Resource provenance and verification records
```

## Research limitations

- Phase 4 metrics are from a previously inspected historical test split; they are not pristine independent-test evidence.
- Phase 4b/4c synthetic-corruption results do not establish real-camera image-quality assessment.
- Phase 4c router scores are not calibrated probabilities.
- A deployed tracker, independent annotated validation, and operational acceptance criteria remain out of scope.

See the [resource audit](docs/RESOURCE_AUDIT.md), [pipeline provenance](docs/PIPELINE_PROVENANCE.md), [integration guide](docs/integration_guide.md), [architecture](docs/architecture.md), and [verification notes](docs/verification.md).
