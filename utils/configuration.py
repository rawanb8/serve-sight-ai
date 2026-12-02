import json
from dataclasses import dataclass

from utils.paths import ROOT, inside


@dataclass(frozen=True)
class Settings:
    name: str
    subtitle: str
    mode: str
    classes: dict
    statuses: dict
    limits: dict
    sampling: dict
    alerts: dict
    model: dict
    research: dict
    outputs: dict

    def status(self, name):
        return self.statuses[name]


def load_settings():
    try:
        settings = Settings(**json.loads((ROOT / "config.json").read_text(encoding="utf-8")))
        if settings.mode not in {"demo", "model"}:
            raise ValueError("Choose demo or model as the default mode.")
        if settings.classes != {"0": "occupied", "1": "unoccupied-clean", "2": "unoccupied-dirty"}:
            raise ValueError("Class mapping does not match the three supported classes.")
        for status in (*settings.classes.values(), "unknown"):
            style = settings.status(status)
            for token in ("color", "background"):
                if len(style[token]) != 7 or not style[token].startswith("#"):
                    raise ValueError("Status colors must be six-digit hex values.")
                int(style[token][1:], 16)
            if not isinstance(style["label"], str) or not style["label"].strip():
                raise ValueError("Status labels are required.")
        for key in ("image_mb", "image_pixels", "video_mb", "video_seconds", "video_pixels", "sample_count"):
            if type(settings.limits[key]) is not int or settings.limits[key] < 1:
                raise ValueError("Upload limits must be positive integers.")
        intervals = settings.sampling["intervals"]
        if not intervals or any(type(item) is not int or item < 1 for item in intervals):
            raise ValueError("Sampling intervals must be positive integers.")
        if settings.sampling["default"] not in intervals:
            raise ValueError("The default must be one of the configured intervals.")
        confirmations = settings.alerts["video_confirmations"]
        if type(confirmations) is not int or confirmations < 1:
            raise ValueError("Alert confirmations must be a positive integer.")
        for group, keys in ((settings.model, ("weights", "settings")),
                            (settings.research, ("directory", "manifest")),
                            (settings.outputs, ("image", "video", "activity", "alerts"))):
            for key in keys:
                inside(ROOT, group[key])
        return settings
    except (OSError, TypeError, KeyError, AttributeError, ValueError) as error:
        raise ValueError(f"Check config.json. {error}") from error
