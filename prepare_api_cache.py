
from pathlib import Path

from utils.drive_api import (
    find_file_by_path,
    download_file
)

from scripts.prepare_presentation_cache import (
    FILES,
    REQUIRED_FILES
)

print("Preparing verified model files...")

download_file(
    "1Lkg8sx_NVaZFpG3ql5gX1GR-khHjYEFU",
    "models/tablesense.pt",
    expected_sha256="62d126fc40a9bdbd380a12e119c5d085dc9ff62942a2464ca902d30ade86f76c"
)

download_file(
    "1PyZqE00Rn-FvhP_bPrOgtdJ9UHuqq5uO",
    "models/quality_router.joblib",
    expected_sha256="08bc5943d18195757dae1cf4529c5a0c827dc23f9db843686fd7c98f892b94c8"
)

print("Both model files are ready.\n")

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "presentation_cache"

successful = []
failed = []

total = len(FILES)

print("Preparing Google Drive API cache...")
print(f"Selected resources: {total}")

for index, relative_path in enumerate(FILES, start=1):

    destination = CACHE / relative_path

    print(f"\n[{index}/{total}] {relative_path}")

    try:

        if destination.is_file() and destination.stat().st_size > 0:

            print("Using existing cached file.")
            successful.append(relative_path)
            continue

        file_id = find_file_by_path(relative_path)

        download_file(file_id, destination)

        successful.append(relative_path)

    except Exception as error:

        print("FAILED:", error)
        failed.append(relative_path)


print("\n" + "=" * 50)
print("CACHE DOWNLOAD SUMMARY")
print("=" * 50)

print("Total resources:", total)
print("Successful:", len(successful))
print("Failed:", len(failed))

if failed:

    print("\nUnavailable resources:")

    for path in failed:

        status = (
            "REQUIRED"
            if path in REQUIRED_FILES
            else "OPTIONAL"
        )

        print(f"- [{status}] {path}")

else:

    print("\nAll selected resources downloaded successfully!")

required_failed = set(failed) & REQUIRED_FILES

if required_failed:
    raise SystemExit("Required resources are missing.")
