# TableSense architecture

```text
Streamlit navigation → view + per-session state
  JPEG/PNG → validate and decode RGB ──────────────┐
  MP4/AVI/MOV → validate → OpenCV samples → RGB ──┴─→ AnalysisPipeline
       Preprocessor → Detector → image/frame result → overlay + prediction CSV
                                           Video → optional tracker → History → CleaningAlerts
  Research manifest → per-artifact schema validation → phase tables and charts
```

## Boundaries and identities

- A **raw detection ID** identifies one box within an image or sampled frame. It can recur in another frame. Use session ID, frame index and detection ID together in video exports.
- A **persistent table ID** associates observations across frames. The demo video knows its IDs from the authored schematic. Workshop uploads and the optional YOLO adapter have no default real-world association.
- A **model class** joins the numeric ID to its canonical name. Application labels present class 0 as Occupied, class 1 as Available and class 2 as Cleaning required. Unknown is an application observation for missing evidence.
- An **operational alert** has an independent ID and event history. Acknowledgment and manual resolution record distinct events. A later valid clean observation resolves an active alert. A manual resolution suppresses a duplicate for the same dirty episode until a clean observation closes it. Unknown and occupied break unconfirmed streaks and preserve the open cleaning condition.
- Videos default to two consecutive valid dirty observations within the source session before opening an alert. An eligible still observation can open one immediately if a trusted workflow supplies a table ID. These thresholds are application defaults.

## Sampling and state

The sampler validates the first decoded frame. For each target time starting at zero it floors the target to an OpenCV frame index at the reported FPS. If the interval is shorter than one frame period, it samples each distinct frame once. The exported timestamp is the selected frame index divided by the reported FPS. Use constant-frame-rate input for meaningful timestamps. Corrupt seeks and frames produce actionable errors. The reader releases its capture before deleting the temporary upload. A generator holds one decoded full-resolution frame at a time. The retained timeline stores up to the configured number of JPEG previews and detection records.

The app keeps uploaded bytes, widget-independent analysis results, no-data outcomes and mode-specific ledgers in Streamlit session state. Source and settings fingerprints invalidate previous results. Video metadata and decoded images are cached by content and bounded; research caching uses artifact path, schema and file revision. Local model resources are loaded lazily per session and keyed by checkpoint path and revision. Classification in demo mode comes exclusively from bundled schematics selected through dedicated fixture controls.

## Exports and file ownership

- Prediction CSVs use session-specific filenames. Columns include mode, source filename, simulated flag, processing outcome, class, score and original-image pixel coordinates. Box right and bottom edges are exclusive. Frame index and seconds are present for video. Empty outcomes retain provenance and leave detection fields blank.
- Activity CSVs contain UTC timestamp, table ID, previous and current canonical class, source session and mode.
- Alert CSVs contain one row per event, including original source, event source, creation and event times, state and action.
- Research CSVs are owned by the team and read from the configured experiment directory. The application never edits them.
- Demo fixtures are stored under `data/demo`. Uploads, prediction records, activity and alert history remain in the session. Transient video files are written with the system temporary directory and removed after extraction. Configuration reserves distinct disk paths in `outputs/` for future persistence. The current implementation exports through browser downloads.

The exact column order lives in `services/csv_service.py`. Files use UTF-8 with BOM for common spreadsheet programs. Times are UTC, video times are relative to the clip, and filenames are protected from interpretation as spreadsheet formulas.
