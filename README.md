# serve-sight-ai

## TableSense

Intelligent Restaurant Monitoring · Image Processing Project, Phase 5

TableSense is a Streamlit application for inspecting restaurant images, reviewing sampled video frames and managing table-cleaning alerts. The project runs with bundled synthetic fixtures and supports uploads while the research phases are being finalized.
The final application also exposes the verified dataset, Phase 4 evaluation, Phase 4b restoration policy and Phase 4c adaptive-routing evidence.

## Run on Windows

Open PowerShell in the repository root. Python 3.11–3.13 is recommended. Substitute the full path to your Python executable if Windows resolves `python` to a Store alias.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address printed by Streamlit, usually `http://localhost:8501`.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Walk through the demo

| Page | What to try |
| --- | --- |
| Overview | Review the simulated occupancy, table grid, status distribution and recent events. |
| Image Analysis | Analyze the dining-room schematic. Compare the original, RGB preview and annotated detection image. Filter the detection table and export CSV or PNG. Upload a separate JPEG or PNG to inspect its decoded pixels. |
| Video Monitoring | Analyze the 20-second schematic at the default five-second interval. Use Previous, Next or the timestamp selector and open the transitions panel. Upload an MP4, AVI or MOV to sample real frames. |
| Activity & Alerts | Acknowledge and resolve a simulated cleaning alert. Filter status changes and export the activity or alert history. |
| Research & Evaluation | Select a research phase to see which artifacts can be mapped. The sections show pending states until actual results are supplied. |

Fixture scores and fixed table IDs are authored annotations. Each demo prediction CSV identifies its mode and includes a `simulated` column. In Demo mode, user-uploaded images and sampled video frames support decoding and preview. Their prediction exports contain a processing-status row with blank detection fields.

Model mode displays integration status until a trusted checkpoint, compatible settings and optional YOLO dependencies are supplied. See the [integration guide](docs/integration_guide.md) for the checkpoint configuration and the finalized research inputs.

## Repository map

```text
app.py                  Streamlit entry point, navigation and shell
.streamlit/config.toml  Theme, upload ceiling and server defaults
config.json             Modes, class labels, limits and artifact paths
views/                  Five application pages
components/             Shared controls, status displays, media and charts
core/                   Typed contracts, pipeline, video sampler and alerts
services/               Demo fixtures, history, CSV, research and session wiring
utils/                  Configuration, paths, media validation and formatting
assets/                 Scoped CSS and reserved image assets
data/demo/              Authored schematic fixtures and source generator
data/experiments/       Research CSV manifest and future artifact location
models/                 Reserved for trusted model artifacts
outputs/                Reserved for future exports and generated files
tests/                  Core and Streamlit workflow tests
docs/                   Architecture, integration, design and review notes
```

## Current limits

- Research preprocessing, evaluated model weights and real table association are pending. The current preprocessing preview performs RGB decoding and applies EXIF orientation to uploaded images.
- Video sampling uses frame indices and assumes constant frame timing. A valid FPS, frame count and resolution are required. OpenCV decoding and browser video playback depend on installed codec support. H.264 MP4 is the portable demo format.
- Limits default to 15 MB and 24 megapixels per image, and 80 MB, 15 minutes, 4K pixel count and 60 sampled frames per video. Update the Streamlit upload ceiling if increasing per-file limits.
- Analysis results, activity and alerts are held per browser session. Refreshing the session can clear the ledger. The app exports records through browser downloads.
- The three supported classes are occupied, unoccupied-clean and unoccupied-dirty. Servicing requests, empty plates and refills are future extensions.

See the [architecture](docs/architecture.md), [design system](docs/design_system.md) and [verification notes](docs/verification.md).

## Final research sections

The presentation navigation contains eight sections: Restaurant Overview, Dataset Explorer, Image Processing Lab, Adaptive Pipeline, Live Table Detection, Experiment Studio, Model Evaluation, and Research & Conclusions. Legacy workflows remain available for session compatibility.

Set `SERVESIGHT_DATA_ROOT` to `G:\My Drive\ServeSightAI` or the resolved `.shortcut-targets-by-id` Drive path. The app may also use the ignored `presentation_cache/` directory.

```powershell
$env:SERVESIGHT_DATA_ROOT = 'G:\.shortcut-targets-by-id\1sQSQLROy_bqk-zonR8cynFMWiXwYwGEM\ServeSightAI'
.\.venv\Scripts\python.exe scripts\prepare_presentation_cache.py --source $env:SERVESIGHT_DATA_ROOT --apply
.\.venv\Scripts\python.exe -m streamlit run app.py
```
