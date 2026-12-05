
from pathlib import Path
from utils.drive_api import find_file_by_path, download_file

ROOT = Path(__file__).resolve().parent

CACHE = ROOT / "presentation_cache"

FILES = [
    "phase2/v2/manifests/approved_table_images.csv",
    "phase4/outputs/20261204_011827_962523/final_system_metrics.json"
]

for relative_path in FILES:

    print("\nRetrieving:", relative_path)

    file_id = find_file_by_path(relative_path)

    destination = CACHE / relative_path

    download_file(file_id, destination)

print("\nResearch resources retrieved successfully!")
