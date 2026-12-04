import csv
import json
from dataclasses import replace
from io import StringIO

import pytest

from core.contracts import AnalysisSession, Mode, ResearchArtifact
from services.csv_service import PREDICTIONS, download_bytes, prediction_rows, read_csv
from services.research_service import read_artifact, read_manifest
from utils.configuration import load_settings


def test_stable_empty_export_and_formula_protection():
    session = AnalysisSession(Mode.DEMO, "=filename", "video")
    rows = prediction_rows(session, (), "Detection unavailable for uploads", 0, 0)
    reader = csv.DictReader(StringIO(download_bytes(PREDICTIONS, rows).decode("utf-8-sig")))
    assert tuple(reader.fieldnames) == PREDICTIONS
    row = next(reader)
    assert row["source"] == "'=filename"
    assert row["simulated"] == "False"
    assert row["canonical_class"] == ""


@pytest.mark.parametrize("contents,message", [
    ("", "empty"), ("score\n", "no data"), ("value\n4\n", "Missing CSV columns")])
def test_csv_validation(tmp_path, contents, message):
    sample = tmp_path / "data.csv"
    sample.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        read_csv(sample, ["score"])


def test_real_research_manifest_is_mapped():
    settings = load_settings()
    artifacts, errors = read_manifest(settings)
    assert not errors
    assert len(artifacts) >= 5
    metadata = ResearchArtifact(4, "Precision, recall and mAP", "Pending", "missing.csv", ("recall",))
    with pytest.raises(ValueError, match="pending"):
        read_artifact(settings, metadata)


def test_research_paths_are_confined():
    metadata = ResearchArtifact(1, "Dataset overview and distribution", "Invalid", "../private.csv", ("class",))
    with pytest.raises(ValueError, match="stay inside"):
        read_artifact(load_settings(), metadata)


def test_manifest_maps_a_valid_research_csv(tmp_path, monkeypatch):
    monkeypatch.setattr("services.research_service.ROOT", tmp_path)
    settings = replace(load_settings(), research={"directory": ".", "manifest": "manifest.json"})
    (tmp_path / "manifest.json").write_text(json.dumps([{
        "phase": 4, "section": "Precision, recall and mAP", "title": "Schema fixture",
        "file": "fixture.csv", "required_columns": ["label", "value"], "x": "label", "y": "value"
    }, {"phase": 9}]), encoding="utf-8")
    (tmp_path / "fixture.csv").write_text("label,value\ntest,1\n", encoding="utf-8")
    artifacts, errors = read_manifest(settings)
    assert len(artifacts) == len(errors) == 1
    monkeypatch.setattr("services.research_service.resource_path",
                        lambda relative, *, must_exist=True: tmp_path / relative)
    assert read_artifact(settings, artifacts[0])["value"].tolist() == [1]
