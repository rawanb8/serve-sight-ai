
from pathlib import Path
from utils.drive_api import download_file

ROOT = Path(__file__).resolve().parent

MODEL_ID = "1Lkg8sx_NVaZFpG3ql5gX1GR-khHjYEFU"

MODEL_SHA256 = (
    "62d126fc40a9bdbd380a12e119c5d085"
    "dc9ff62942a2464ca902d30ade86f76c"
)

model_path = download_file(
    file_id=MODEL_ID,
    destination=ROOT / "models" / "tablesense.pt",
    expected_sha256=MODEL_SHA256
)

print("\nModel retrieved successfully!")
print("Model path:", model_path)
print("Model size:", model_path.stat().st_size, "bytes")
