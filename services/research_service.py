import json

from core.contracts import ResearchArtifact
from services.csv_service import read_csv
from utils.paths import ROOT, inside
from utils.resources import resource_path


PHASES = {
    1: ("Dataset & image quality", ("Dataset overview and distribution", "Brightness and contrast",
                                    "Noise, blur and image quality")),
    2: ("Image preparation and features", ("Feature eligibility and variance",
                                          "Segmentation feature measurements",
                                          "Preprocessing comparison")),
    3: ("Experimental methodology", ("Experimental comparisons", "Finalized methodology")),
    4: ("Model evaluation", ("Model configurations", "Precision, recall and mAP",
                             "Confusion matrix and per-class results", "Performance comparisons")),
    5: ("Targeted restoration · Phase 4b", ("Paired restoration comparisons", "Robustness conditions")),
    6: ("Automatic quality routing · Phase 4c", ("Gate calibration", "Adaptive policy evidence")),
}


def read_manifest(settings):
    path = inside(ROOT, settings.research["manifest"])
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return [], [f"The research manifest is missing: {path}"]
    except (OSError, UnicodeError, ValueError):
        return [], ["The research manifest could not be read."]
    if not isinstance(entries, list):
        return [], ["The research manifest must contain a list of artifact mappings."]
    artifacts, errors = [], []
    for number, entry in enumerate(entries, 1):
        try:
            artifact = ResearchArtifact(**entry)
            if artifact.phase not in PHASES or artifact.section not in PHASES[artifact.phase][1]:
                raise ValueError
            columns = artifact.required_columns
            if not isinstance(columns, list) or not columns or any(
                not isinstance(column, str) or not column for column in columns
            ):
                raise ValueError
            axes = (artifact.x, artifact.y)
            if any(axis is not None for axis in axes) and not all(axis in columns for axis in axes):
                raise ValueError
            if not artifact.title or not artifact.file.lower().endswith(".csv"):
                raise ValueError
            artifacts.append(artifact)
        except (TypeError, KeyError, ValueError, AttributeError):
            errors.append(f"Check the mapping for research artifact {number}.")
    return artifacts, errors


def artifact_path(settings, artifact):
    return resource_path(artifact.file, must_exist=False)


def read_artifact(settings, artifact):
    return read_csv(artifact_path(settings, artifact), artifact.required_columns)
