
from pathlib import Path
from utils.drive_api import download_file

ROOT = Path(__file__).resolve().parent

ROUTER_ID = "1PyZqE00Rn-FvhP_bPrOgtdJ9UHuqq5uO"

ROUTER_SHA256 = (
    "08bc5943d18195757dae1cf4529c5a0c8"
    "27dc23f9db843686fd7c98f892b94c8"
)

router_path = download_file(
    file_id=ROUTER_ID,
    destination=ROOT / "models" / "quality_router.joblib",
    expected_sha256=ROUTER_SHA256
)

print("\nQuality router retrieved successfully!")
print("Router path:", router_path)
print("Router size:", router_path.stat().st_size, "bytes")
