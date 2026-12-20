from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PACKAGE_ROOT / "artifacts"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

