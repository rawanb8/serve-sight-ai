
# ServeSightAI · TableSense

TableSense is a Streamlit research application for restaurant-table detection and classification, developed as part of the ServeSightAI image processing project.

The application integrates notebook-derived image processing techniques, a trained YOLO model, adaptive image preprocessing, and recorded research evaluation results.

The system detects three table states:

- Occupied
- Unoccupied-clean
- Unoccupied-dirty

The application supports both approved dataset images and external images uploaded by the user. Research statistics are derived from recorded project artifacts rather than simulated operational data.

## System Architecture

The project integrates three main environments:

- **Google Colab:** Image processing experiments, model training, optimization, and evaluation.
- **Google Drive:** Storage of datasets, trained models, configurations, and research results.
- **VS Code and Streamlit:** Application development, visualization, and actual model inference.

The Google Drive API connects the local application to the shared research resources using read-only OAuth authentication.

```text
Google Colab
     |
     v
Google Drive
     |
     v
Google Drive API / OAuth
     |
     v
Verified Models + Local Resource Cache
     |
     v
TableSense Streamlit Application
```

Google Drive Desktop is not required when using the API-based preparation workflow.

## Installation Requirements

- Windows
- Python 3.12 (tested with Python 3.12.10)
- Git
- Internet connection for initial setup
- An authorized Google account
- Access to the shared ServeSightAI Google Drive folder
- Google OAuth desktop client credentials

Python 3.12 is recommended to maintain compatibility with the pinned model dependencies, particularly scikit-learn 1.6.1.

## Run on Windows

### 1. Clone the repository

```powershell
git clone https://github.com/rawanb8/serve-sight-ai.git
cd serve-sight-ai
```

### 2. Create a Python virtual environment

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
```

Verify the Python version:

```powershell
python --version
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements-model.txt
python -m pip install -r requirements.txt
```

Check dependency compatibility:

```powershell
python -m pip check
```

The model runtime uses pinned CPU dependencies. The scikit-learn version matches the version used to serialize the Phase 4c quality router.

### 4. Configure Google Drive API access

The application uses the following read-only Google Drive permission:

```text
https://www.googleapis.com/auth/drive.readonly
```

Before preparing the resources:

1. Obtain the Google OAuth desktop client credentials privately from the project team.
2. Place the credentials file in the repository root.
3. Rename the file to `credentials.json`.
4. Ensure that your Google account is an authorized OAuth test user.
5. Ensure that your account has access to the shared ServeSightAI Google Drive folder.

Neither credentials nor authentication tokens should be committed to GitHub.

### 5. Prepare application resources

Run:

```powershell
python prepare_api_cache.py
```

On the first run, Google OAuth authentication will be required when accessing remote resources. Sign in using an authorized Google account and approve the requested read-only access.

The preparation script handles:

- 1 trained YOLO checkpoint.
- 1 Phase 4c quality router.
- 34 selected research and dataset resources.

The two trained model artifacts are checked against their expected SHA-256 hashes.

Existing verified model files and available nonempty research cache files are reused to avoid unnecessary downloads.

The resulting local resources are stored in:

```text
models/
    tablesense.pt
    quality_router.joblib

presentation_cache/
    datasets/
    results/
    phase2/
    phase3/
    phase4/
    phase4b/
    phase4c/
```

The cache contains selected presentation resources, including five image-label pairs, rather than the complete dataset.

### 6. Launch TableSense

```powershell
$env:SERVESIGHT_DATA_ROOT = (Resolve-Path ".\presentation_cache").Path
python -m streamlit run app.py
```

Open:

http://localhost:8501

After the initial resource preparation, the application can use its local cache without repeatedly downloading the models or research artifacts.

## Application Pages

1. **Restaurant Overview** — Approved-dataset statistics and recorded Phase 4 evaluation results.

2. **Dataset Explorer** — Approved images, YOLO annotations, and leakage-reviewed assigned splits.

3. **Image Processing Lab** — Notebook-derived preprocessing operators and image-quality measurements.

4. **Adaptive Pipeline** — Frozen Phase 4c quality router and exploratory automatic preprocessing.

5. **Live Table Detection** — Actual YOLO inference on approved dataset images or external uploaded images, including bounding boxes, confidence scores, table counts, and processing stages.

6. **Experiment Studio** — Phase 2 preprocessing, Phase 4 detector, Phase 4b restoration, and Phase 4c gate comparisons.

7. **Model Evaluation** — Recorded evaluation metrics, class-level performance, and confusion matrix.

8. **Research & Conclusions** — Mapped Phase 1–4c results, methodology, and research limitations.

## Live Table Detection

The Live Table Detection page provides two image sources.

### Approved Dataset Images

Select an available approved image to compare:

- Original image.
- Ground-truth annotations.
- Actual model predictions.
- Predicted table classes.
- Confidence scores and bounding boxes.

### Upload Your Own Image

Users can drag and drop an external restaurant image or select a file from their computer.

Supported formats:

- JPG
- JPEG
- PNG

To perform detection:

1. Open Live Table Detection.
2. Select Upload your own image.
3. Upload a restaurant image.
4. Select the confidence threshold.
5. Optionally enable Phase 4c adaptive preprocessing.
6. Click Run actual inference.

The application displays the original image, predicted bounding boxes, table counts, class labels, confidence scores, and inference processing stages.

Uploaded images are processed locally and do not require verified dataset annotations. Ground-truth comparisons and automatic accuracy calculations are therefore unavailable for external images.

## Adaptive Image Processing

The application optionally supports the frozen Phase 4c quality routing pipeline.

The router extracts 25 image-quality features and uses the recorded 0.50 routing gate to select one of three preprocessing actions:

- No preprocessing.
- 3 × 3 median filtering.
- Gamma correction with gamma = 0.65.

The selected operation is applied before YOLO inference.

Adaptive preprocessing is an exploratory research feature. Its evaluation using synthetic corruptions does not establish reliable real-camera quality assessment.

## Testing and Verification

### Automated Testing

Run the test suite using:

```powershell
python -m pytest -q
```

Latest local verification:

```text
47 passed in 15.92s
```

### Manual Functional Testing

| Test | Result |
|---|---|
| Dataset image detection | Passed |
| External image upload and detection | Passed |
| External image with adaptive preprocessing | Passed |
| Bounding box and class label display | Passed |
| Table counts and confidence scores | Passed |
| Clearing previous predictions when changing images | Passed |

These tests verify the application functionality on the tested inputs. They do not establish generalization accuracy across all external restaurant images.

## Security and Resource Management

The Google Drive API uses read-only access.

The following files and directories are excluded from Git version control:

- `credentials.json`
- `token.json`
- `client_secret*.json`
- `.credentials/`
- Python virtual environments
- Downloaded model weights
- Downloaded quality router
- Local research resource caches

The original Google Drive resources are not modified by the preparation script.

The two model files are verified using SHA-256 integrity checks. Research cache files currently use local file-availability checks.

Do not share personal OAuth authentication tokens or commit private credentials to the public repository.

## Repository Map

```text
app.py                       Streamlit entry point
config.json                  Application settings
views/                       Research application pages
components/                  Shared interface components
core/                        Detection and preprocessing
services/                    Dataset and session services
utils/resources.py            Resource path management
utils/drive_api.py            Google Drive API integration
prepare_api_cache.py          Unified resource preparation
requirements.txt             Application and API dependencies
requirements-model.txt       Pinned model dependencies
data/experiments/             Research artifact manifest
models/                      Ignored local model cache
presentation_cache/          Ignored research resource cache
scripts/                     Resource preparation utilities
tests/                       Automated tests
docs/                        Research and verification records
```

## Alternative Resource Configuration

The application also retains its original configurable resource-loading mechanism.

The ignored `resource-config.json` file can persist a local resource directory across application restarts. The `SERVESIGHT_DATA_ROOT` environment variable overrides this configuration for the current process.

The original `scripts/prepare_presentation_cache.py` utility remains available for users who already have a locally accessible Google Drive directory.

The recommended setup is the Google Drive API workflow described above.

## Research Limitations

- Phase 4 metrics are from a previously inspected historical test split and are not pristine independent-test evidence.
- Phase 4b and Phase 4c synthetic-corruption results do not establish real-camera image-quality assessment.
- Phase 4c router scores are not calibrated probabilities.
- External image predictions may be affected by differences in lighting, camera angle, restaurant layout, and table appearance.
- The selective local cache does not contain the complete training and evaluation datasets.
- Independent annotated validation, a deployed tracker, and operational acceptance criteria remain outside the current research scope.
- Public deployment requires separate hosting and resource-access configuration.

## Project Documentation

- [Resource Audit](docs/RESOURCE_AUDIT.md)
- [Pipeline Provenance](docs/PIPELINE_PROVENANCE.md)
- [Integration Guide](docs/integration_guide.md)
- [System Architecture](docs/architecture.md)
- [Verification Notes](docs/verification.md)

## Project Status

- Image processing research: Completed.
- Model training and evaluation: Completed.
- Streamlit application: Implemented.
- Google Drive API integration: Implemented and locally tested.
- External image detection: Implemented and locally tested.
- Automated testing: 47 tests passed.
- Manual functional testing: 6 checks passed.
- Public deployment: Pending.


## Video Monitoring

TableSense supports periodic restaurant-table detection
from uploaded video footage.

### Features

- Upload MP4, AVI or MOV videos.
- Automatically extract screenshots at selected intervals.
- Default sampling interval: 120 seconds.
- Configurable sampling intervals for short demonstrations.
- Actual inference using the verified YOLO checkpoint.
- Optional Phase 4c adaptive image preprocessing.
- Timestamp-based screenshot navigation.
- Occupied, clean and dirty table counts.
- Detected occupancy trends.
- Cleaning-required indicators.
- Downloadable original and annotated screenshots.
- CSV summaries and detailed detection reports.
- Complete ZIP export of monitoring results.

### Video Processing Pipeline

Video upload → OpenCV frame extraction →
Optional adaptive preprocessing → YOLO inference →
Table classification → Monitoring dashboard

### Usage

1. Open Video Monitoring.
2. Upload restaurant video footage.
3. Select the screenshot extraction interval.
4. Configure the confidence threshold.
5. Optionally enable adaptive preprocessing.
6. Click Start Video Monitoring.
7. Inspect the extracted frames and predicted table states.
8. Download the analysis results.

The default interval is two minutes of video time.
The system processes the selected frames directly without
waiting two real minutes between screenshots.

### Current Limits

- Maximum video size: 80 MB.
- Maximum video duration: 15 minutes.
- Maximum sampled frames per analysis: 60.

### Limitations

Video monitoring performs periodic table detection rather
than persistent object tracking.

The same physical table is not assigned a persistent identity
across frames. Predictions are not verified ground truth.

Occupancy percentages are calculated using detected tables
rather than the independently verified restaurant capacity.

External video accuracy requires further annotated evaluation.
