from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .extract import CAMERA_OFFSETS
from .features import (kinematic_features, kinematic_features_3d,
                       orientation_2d_cues, orientation_3d)
from .labels import add_ids, parse_labels
from .paths import ANNOTATIONS, CACHE, SKELETONS, ensure_output_dirs


def central_half(sequence):
    """Return the central 50% of frames, with at least one frame."""
    length = len(sequence)
    start = int(np.floor(length * 0.25))
    stop = int(np.ceil(length * 0.75))
    return sequence[start:max(stop, start + 1)]


def main():
    ensure_output_dirs()
    annotations = add_ids(pd.read_csv(ANNOTATIONS, sep=";"))
    records = []
    for row in annotations.itertuples(index=False):
        labels = sorted(parse_labels(row))
        start, stop = int(row.first_frame), int(row.last_frame) + 1
        for camera in (1, 2, 3):
            stem = f"{row.video_id}_cam{camera}"
            folder = SKELETONS / f"ex{row.exercise_id}"
            pose2d_full = np.load(
                folder / f"{stem}_2d.npy", allow_pickle=False)[start:stop]
            pose3d_full = np.load(
                folder / f"{stem}_3d.npy", allow_pickle=False)[start:stop]
            pose2d, pose3d = central_half(pose2d_full), central_half(pose3d_full)
            angle3d, spread3d = orientation_3d(pose3d)
            record = {
                "physical_id": row.physical_id, "person": row.person,
                "exercise_id": int(row.exercise_id), "camera": camera,
                "orientation": float(row.person_orientation),
                "true_view": CAMERA_OFFSETS[camera] - float(row.person_orientation),
                "correctness_score": int(row.correctness_score),
                "has_additional": int(pd.notna(row.additional_errors)),
                "intended_label": "" if pd.isna(row.error_description)
                else str(row.error_description),
                "additional_labels": "" if pd.isna(row.additional_errors)
                else str(row.additional_errors),
                "labels": "|".join(labels), "angle3d": angle3d,
                "angle3d_spread": spread3d, "frames": len(pose2d),
                "full_frames": len(pose2d_full),
            }
            record.update(orientation_2d_cues(pose2d))
            record.update(kinematic_features(pose2d))
            record.update(kinematic_features_3d(pose3d))
            records.append(record)
    output = pd.DataFrame(records)
    output.to_csv(CACHE / "features_central_window.csv", index=False)
    summary = {
        "window_definition": "central 50% of each annotated repetition",
        "rows": len(output), "columns": len(output.columns),
        "missing": int(output.isna().sum().sum()),
        "persons": int(output.person.nunique()),
        "minimum_frames": int(output.frames.min()),
        "median_frames": float(output.frames.median()),
    }
    (CACHE / "central_window_feature_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
