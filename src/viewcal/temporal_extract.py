from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .features import kinematic_series_2d, resample_time_series
from .labels import add_ids, parse_labels
from .paths import ANNOTATIONS, CACHE, SKELETONS, ensure_output_dirs

SEQUENCE_LENGTH = 64
CAMERA_OFFSETS = {1: 0.0, 2: 45.0, 3: 90.0}


def main():
    ensure_output_dirs()
    annotations = add_ids(pd.read_csv(ANNOTATIONS, sep=";"))
    feature_rows, records, signal_names = [], [], None
    for row in annotations.itertuples(index=False):
        labels = sorted(parse_labels(row))
        start, stop = int(row.first_frame), int(row.last_frame) + 1
        for camera in (1, 2, 3):
            stem = f"{row.video_id}_cam{camera}"
            path = SKELETONS / f"ex{row.exercise_id}" / f"{stem}_2d.npy"
            pose = np.load(path, allow_pickle=False)[start:stop]
            series, names = kinematic_series_2d(pose)
            if signal_names is None:
                signal_names = names
            elif names != signal_names:
                raise ValueError("Inconsistent temporal signal ordering")
            feature_rows.append(resample_time_series(
                series, SEQUENCE_LENGTH).astype(np.float32))
            records.append({
                "physical_id": row.physical_id,
                "person": row.person,
                "exercise_id": int(row.exercise_id),
                "camera": camera,
                "true_view": CAMERA_OFFSETS[camera] - float(row.person_orientation),
                "labels": "|".join(labels),
                "frames": len(pose),
            })

    sequences = np.stack(feature_rows)
    index = pd.DataFrame(records)
    expected = pd.read_csv(CACHE / "features.csv", keep_default_na=False)
    keys = ["physical_id", "person", "exercise_id", "camera"]
    if not index[keys].equals(expected[keys]):
        raise ValueError("Temporal index does not align with the primary feature cache")
    if not np.isfinite(sequences).all():
        raise ValueError("Temporal feature cache contains non-finite values")

    np.save(CACHE / "temporal_sequences.npy", sequences, allow_pickle=False)
    index.to_csv(CACHE / "temporal_index.csv", index=False)
    (CACHE / "temporal_signal_names.json").write_text(
        json.dumps(list(signal_names), indent=2), encoding="utf-8")
    summary = {
        "observations": len(index),
        "sequence_length": int(sequences.shape[1]),
        "signals": int(sequences.shape[2]),
        "dtype": str(sequences.dtype),
        "missing_or_nonfinite": int((~np.isfinite(sequences)).sum()),
        "participants": int(index.person.nunique()),
        "physical_repetitions": int(index.physical_id.nunique()),
        "signal_names": list(signal_names),
    }
    (CACHE / "temporal_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
