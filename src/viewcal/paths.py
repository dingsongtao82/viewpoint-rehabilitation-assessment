from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOWNLOADS = ROOT / "data" / "downloads"
SKELETONS = ROOT / "data" / "extracted" / "joint_sequences" / "mediapipe"
ANNOTATIONS = DOWNLOADS / "segmentation_csv" / "Segmentation.csv"
ERROR_TYPES = DOWNLOADS / "error_types" / "Error_types.csv"
JOINT_NAMES = DOWNLOADS / "joint_names" / "joint_names.txt"
RESULTS = ROOT / "results"
CACHE = RESULTS / "cache"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
CONFIG = ROOT / "configs" / "main.json"


def ensure_output_dirs():
    for path in (RESULTS, CACHE, TABLES, FIGURES):
        path.mkdir(parents=True, exist_ok=True)
