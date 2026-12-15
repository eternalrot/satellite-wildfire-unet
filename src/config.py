"""Project-wide constants: study regions, bands, paths."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (KEY=value lines); real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
CHECKPOINT_DIR = ROOT / "checkpoints"

# Input channels, in the order they are stacked into a patch.
BANDS = ["B02", "B03", "B04", "B08", "B11", "B12"]
PATCH_SIZE = 256

# Study regions as (west, south, east, north) in EPSG:4326.
# Splits are made per region to avoid spatial leakage.
REGIONS = {
    "portugal_centro": {"bbox": (-8.60, 39.50, -7.60, 40.30), "split": "train"},
    # Aug 2025 fires (Arganil / Serra da Estrela area): hotspots cluster at 40.1-40.3 N, 8.2-7.6 W
    # and continue north/east, so this box is centred on them (the one above cut them off).
    "portugal_arganil": {"bbox": (-8.40, 39.95, -7.30, 40.65), "split": "train"},
    "greece_evia": {"bbox": (23.00, 38.30, 24.20, 39.10), "split": "val"},
    "california_north": {"bbox": (-122.60, 39.60, -121.40, 40.60), "split": "test"},
}
