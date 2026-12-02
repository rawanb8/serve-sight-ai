# Final research integration

## Collect the handoff artifacts

| Owner | Artifacts |
| --- | --- |
| Phases 1–3 | Dataset counts and split metadata, image-quality CSVs, enhancement runs with parameters and comparable controls, and the final experiment methodology. Include column names, types and measurement units. |
| Phase 4 | Trusted detector checkpoint, its exact class index order and labels, training and validation settings, confidence and suppression policy, precision, recall, mAP with IoU convention, confusion matrix and class-level results. Include exact evaluation split and tool versions. |
| Preprocessing | Final functions with pinned dependencies and exact parameters. Record orientation, RGB/BGR order, dtype and numeric range, resize or letterbox policy, padding and coordinate conventions, normalization and the training/inference relationship. |
| Validation | Representative images and clips, expected detections and tolerances, class order, annotation convention, known failure cases and expected results under finalized settings. |
| Tracking, if available | Validated camera-scoped identity association, missing-observation rules and test sequences for occlusion, missed detections and ID switches. |

## Configure the optional detector

Use a separate virtual environment for the model. Install the base requirements and optional YOLO dependencies. Ultralytics may install its own OpenCV distribution. Keep one OpenCV wheel in the model environment. If both variants are installed, remove both first and reinstall the distribution selected for that environment. Keep weights from trusted sources. Run this first against a representative validation image.

Place the checkpoint at the configured `model.weights` path. Create the JSON file at the configured `model.settings` path, with these fields:

```json
{
  "classes": {"0": "occupied", "1": "unoccupied-clean", "2": "unoccupied-dirty"},
  "preprocessing": "identity",
  "image_size": 640,
  "confidence": 0.35
}
```

The image size and confidence above illustrate the schema and are application defaults. Replace them with validated settings. The adapter expects checkpoint labels to match the mapping and allows identity preprocessing out of the box for checkpoints trained accordingly. The session only loads YOLO when an analysis runs in Model mode. Changing the checkpoint revision causes a fresh load.

## Add the finalized preprocessing

Implement `Preprocessor.prepare()` in `core/preprocessing.py` and wire it through `services/session_service.py`, then extend the compatible preprocessing names accepted by `model_spec()`. The prepared result provides an RGB preview, the model-ready image and a function mapping xyxy coordinates to the decoded image. The optional YOLO adapter currently converts RGB to BGR for NumPy input and lets Ultralytics handle its own letterboxing and normalization. A pipeline that supplies tensors requires an adapter with a matching coordinate contract and an explicit division of responsibilities. Compare final boxes to the validation fixtures on both image uploads and sampled video frames.

Real video currently uses `NoTracker`. Integrate a camera-scoped implementation of `TableTracker` before forwarding observations to the alert ledger. Emit Unknown when a known table cannot be observed. An eligible still workflow can forward observations once it has a validated persistent ID assignment. Review the cleaning confirmation policy on labeled clips.

## Map research CSV files

Place CSVs under the configured experiment directory and add entries to the manifest. Match the phase and section titles in `services/research_service.py`. Field and filename values below illustrate the schema with a team-defined CSV:

```json
[
  {
    "phase": 4,
    "section": "Precision, recall and mAP",
    "title": "Per-class checkpoint evaluation",
    "file": "team-evaluation.csv",
    "required_columns": ["class_name", "precision"],
    "x": "class_name",
    "y": "precision"
  }
]
```

Omit both axes to render the table alone. Use a numeric y field for the optional chart. Validate the manifest and replace the sample mapping only after the corresponding CSV is supplied. Confusion matrices can be mapped as CSV tables. The methodology stages in `views/research.py` can be updated once the final pipeline is agreed.
