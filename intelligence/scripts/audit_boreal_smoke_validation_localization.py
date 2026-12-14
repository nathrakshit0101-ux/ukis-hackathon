
from pathlib import Path
import importlib.util

ROOT = Path(__file__).resolve().parents[2]

AUDIT_SCRIPT = (
    ROOT / "intelligence/scripts/audit_boreal_smoke_localization.py"
)

spec = importlib.util.spec_from_file_location(
    "smoke_localization_audit", AUDIT_SCRIPT
)

audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

DATASET = (
    ROOT / "intelligence/data/processed/drone_datasets/"
    "boreal_subset_a/yolo_dataset"
)

audit.IMAGE_DIR = DATASET / "images/validation"
audit.LABEL_DIR = DATASET / "labels/validation"

audit.CSV_OUTPUT = (
    ROOT / "intelligence/reports/"
    "boreal_smoke_validation_localization_audit.csv"
)

audit.JSON_OUTPUT = (
    ROOT / "intelligence/reports/"
    "boreal_smoke_validation_localization_audit.json"
)

audit.main()
