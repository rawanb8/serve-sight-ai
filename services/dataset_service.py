"""Read approved dataset entries and YOLO labels from the shared project root."""
from math import isfinite
from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from utils.resources import cache_root


MANIFEST_RELATIVE = Path("phase2/v2/manifests/approved_table_images.csv")
REQUIRED_MANIFEST_COLUMNS = {
    "image_uid", "dataset", "relative_image_path", "relative_label_path",
    "status", "assigned_split", "is_cross_split_duplicate",
}
CLASS_NAMES = ("occupied", "unoccupied-clean", "unoccupied-dirty")


def load_approved_manifest(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, keep_default_na=False)
    missing = REQUIRED_MANIFEST_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(f"Approved-image manifest is missing columns: {', '.join(sorted(missing))}")
    duplicate = data["is_cross_split_duplicate"].astype(str).str.strip().str.lower().isin(
        {"true", "1", "yes"}
    )
    approved = data[
        data["status"].astype(str).str.strip().str.lower().eq("approved")
        & ~duplicate
        & data["assigned_split"].astype(str).str.lower().isin({"train", "valid", "test"})
    ].copy()
    if approved.empty:
        raise ValueError("The approved-image manifest contains no eligible records.")
    return approved.reset_index(drop=True)


def available_manifest_rows(data: pd.DataFrame, data_root: Path) -> pd.DataFrame:
    if data_root.resolve() != cache_root():
        return data
    available = []
    for index, row in data.iterrows():
        dataset_root = data_root / "datasets" / "raw" / str(row["dataset"])
        image = _safe_child(dataset_root, str(row["relative_image_path"]))
        label = _safe_child(dataset_root, str(row["relative_label_path"]))
        if image.is_file() and label.is_file():
            available.append(index)
    if not available:
        raise FileNotFoundError("The selective offline cache contains no approved image/label pairs.")
    return data.loc[available].reset_index(drop=True)


def _safe_child(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Manifest path escapes its dataset directory.")
    return path


def image_and_label_paths(data_root: Path, row) -> tuple[Path, Path]:
    dataset_root = (data_root / "datasets" / "raw" / str(row["dataset"])).resolve()
    image = _safe_child(dataset_root, str(row["relative_image_path"]))
    label = _safe_child(dataset_root, str(row["relative_label_path"]))
    if not image.is_file():
        raise FileNotFoundError(f"Approved dataset image is missing: {image}")
    if not label.is_file():
        raise FileNotFoundError(f"Ground-truth annotation is missing: {label}")
    return image, label


def load_rgb_image(path: Path) -> Image.Image:
    payload = path.read_bytes()
    with Image.open(BytesIO(payload)) as image:
        image.load()
        return image.convert("RGB")


def read_yolo_annotations(path: Path, image_size: tuple[int, int]) -> list[dict]:
    width, height = image_size
    annotations = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Invalid YOLO annotation at {path.name}:{line_number}.")
        try:
            class_id = int(fields[0])
            cx, cy, box_width, box_height = map(float, fields[1:])
        except ValueError as error:
            raise ValueError(f"Invalid YOLO annotation at {path.name}:{line_number}.") from error
        if class_id not in range(len(CLASS_NAMES)) or not all(
            isfinite(value) and 0 <= value <= 1
            for value in (cx, cy, box_width, box_height)
        ):
            raise ValueError(f"Out-of-range YOLO annotation at {path.name}:{line_number}.")
        x1 = max(0, round((cx - box_width / 2) * width))
        y1 = max(0, round((cy - box_height / 2) * height))
        x2 = min(width, round((cx + box_width / 2) * width))
        y2 = min(height, round((cy + box_height / 2) * height))
        if x1 >= x2 or y1 >= y2:
            raise ValueError(f"Zero-area YOLO annotation at {path.name}:{line_number}.")
        annotations.append({"class_id": class_id, "class_name": CLASS_NAMES[class_id],
                            "box": (x1, y1, x2, y2)})
    return annotations


def annotate_ground_truth(image: Image.Image, annotations: list[dict]) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    colors = ("#8A5B16", "#326449", "#9F4538")
    for item in annotations:
        box = item["box"]
        color = colors[item["class_id"]]
        draw.rectangle((box[0], box[1], box[2] - 1, box[3] - 1), outline=color, width=3)
        draw.text((box[0] + 3, max(0, box[1] - 16)), item["class_name"], fill=color)
    return canvas
