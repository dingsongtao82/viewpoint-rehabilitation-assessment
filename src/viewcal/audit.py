import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import ANNOTATIONS, ERROR_TYPES, JOINT_NAMES, RESULTS, SKELETONS
from .paths import ensure_output_dirs


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    ensure_output_dirs()
    data = pd.read_csv(ANNOTATIONS, sep=";")
    arrays = sorted(SKELETONS.rglob("*.npy"))
    issues = []
    for row in data.itertuples(index=False):
        for camera in (1, 2, 3):
            for dimension in ("2d", "3d"):
                name = f"{row.video_id}_cam{camera}_{dimension}.npy"
                path = SKELETONS / f"ex{row.exercise_id}" / name
                shape = np.load(path, mmap_mode="r", allow_pickle=False).shape
                if row.last_frame >= shape[0]:
                    issues.append({"file": name, "last_frame": row.last_frame,
                                   "frames": shape[0]})

    report = {
        "annotation_sha256": sha256(ANNOTATIONS),
        "error_types_sha256": sha256(ERROR_TYPES),
        "joint_names_sha256": sha256(JOINT_NAMES),
        "physical_repetitions": int(len(data)),
        "camera_observations": int(3 * len(data)),
        "participants": sorted(data["person"].unique().tolist()),
        "participant_count": int(data["person"].nunique()),
        "array_count": len(arrays),
        "correct": int((data["correctness_score"] == 1).sum()),
        "incorrect": int((data["correctness_score"] == 5).sum()),
        "additional_error_rows": int(data["additional_errors"].notna().sum()),
        "out_of_bounds_segments": issues,
        "paper_reported_repetitions": 1650,
        "public_annotation_difference": int(len(data) - 1650),
    }
    destination = RESULTS / "data_audit.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
