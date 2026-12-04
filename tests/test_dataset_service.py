import pandas as pd
import pytest
from PIL import Image

from services.dataset_service import (available_manifest_rows,
                                      image_and_label_paths,
                                      load_approved_manifest,
                                      read_yolo_annotations)


def test_approved_manifest_excludes_cross_split_duplicates(tmp_path):
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame([
        {"image_uid": "one", "dataset": "tables", "relative_image_path": "train/images/a.jpg",
         "relative_label_path": "train/labels/a.txt", "status": "Approved",
         "assigned_split": "train", "is_cross_split_duplicate": False},
        {"image_uid": "two", "dataset": "tables", "relative_image_path": "valid/images/b.jpg",
         "relative_label_path": "valid/labels/b.txt", "status": "Approved",
         "assigned_split": "valid", "is_cross_split_duplicate": True},
    ]).to_csv(manifest, index=False)
    result = load_approved_manifest(manifest)
    assert result["image_uid"].tolist() == ["one"]


def test_yolo_annotations_convert_normalized_xywh_to_pixel_xyxy(tmp_path):
    labels = tmp_path / "labels.txt"
    labels.write_text("2 0.5 0.5 0.4 0.2\n", encoding="utf-8")
    parsed = read_yolo_annotations(labels, (100, 50))
    assert parsed == [{"class_id": 2, "class_name": "unoccupied-dirty",
                       "box": (30, 20, 70, 30)}]


def test_annotation_parser_rejects_invalid_class_and_geometry(tmp_path):
    labels = tmp_path / "labels.txt"
    labels.write_text("3 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Out-of-range"):
        read_yolo_annotations(labels, (100, 100))


def test_image_and_label_paths_are_confined_to_dataset_root(tmp_path):
    row = pd.Series({"dataset": "tables", "relative_image_path": "..\\secret.jpg",
                     "relative_label_path": "train/labels/a.txt"})
    with pytest.raises(ValueError, match="escapes"):
        image_and_label_paths(tmp_path, row)


def test_offline_cache_only_lists_available_approved_pairs(tmp_path, monkeypatch):
    monkeypatch.setattr("services.dataset_service.cache_root", lambda: tmp_path.resolve())
    image = tmp_path / "datasets" / "raw" / "tables" / "train" / "images" / "a.jpg"
    label = tmp_path / "datasets" / "raw" / "tables" / "train" / "labels" / "a.txt"
    image.parent.mkdir(parents=True)
    label.parent.mkdir(parents=True)
    image.write_bytes(b"image")
    label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    rows = pd.DataFrame([
        {"image_uid": "available", "dataset": "tables",
         "relative_image_path": "train/images/a.jpg", "relative_label_path": "train/labels/a.txt"},
        {"image_uid": "missing", "dataset": "tables",
         "relative_image_path": "valid/images/b.jpg", "relative_label_path": "valid/labels/b.txt"},
    ])
    assert available_manifest_rows(rows, tmp_path)["image_uid"].tolist() == ["available"]
