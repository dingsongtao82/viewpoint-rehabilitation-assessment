from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .features import circular_difference_deg
from .paths import CACHE, RESULTS, TABLES, ensure_output_dirs

ROTATION = "ERR_TORSO_ROTATION"


def has_rotation(series):
    return series.fillna("").str.split("|", regex=False).map(
        lambda labels: ROTATION in labels).astype(int)


def physical_level(frame):
    result = frame.copy()
    result["rotation_label"] = has_rotation(result.labels)
    result["signed_view_error"] = circular_difference_deg(
        result.angle3d.to_numpy(), result.true_view.to_numpy())
    result["absolute_view_error"] = np.abs(result.signed_view_error)
    return result.groupby(["physical_id", "person", "rotation_label"],
                          as_index=False).agg(
        absolute_view_error=("absolute_view_error", "median"),
        signed_view_error=("signed_view_error", "median"),
        angle_spread=("angle3d_spread", "median"),
        camera_views=("camera", "nunique"))


def grouped_summary(physical):
    return physical.groupby(["person", "rotation_label"], as_index=False).agg(
        physical_repetitions=("physical_id", "nunique"),
        median_absolute_view_error=("absolute_view_error", "median"),
        mean_absolute_view_error=("absolute_view_error", "mean"),
        median_signed_view_error=("signed_view_error", "median"),
        median_angle_spread=("angle_spread", "median"))


def participant_differences(summary):
    rows = []
    measures = ["median_absolute_view_error", "mean_absolute_view_error",
                "median_signed_view_error", "median_angle_spread"]
    for person, frame in summary.groupby("person"):
        indexed = frame.set_index("rotation_label")
        if 0 not in indexed.index or 1 not in indexed.index:
            continue
        row = {"person": person}
        for measure in measures:
            row[f"{measure}_difference_rotation_minus_other"] = (
                float(indexed.loc[1, measure] - indexed.loc[0, measure]))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ensure_output_dirs()
    data = pd.read_csv(CACHE / "features.csv", keep_default_na=False)
    exercise = data[data.exercise_id == 7].copy()
    physical = physical_level(exercise)
    summary = grouped_summary(physical)
    differences = participant_differences(summary)
    physical.to_csv(TABLES / "torso_rotation_coupling_physical.csv", index=False)
    summary.to_csv(TABLES / "torso_rotation_coupling_person.csv", index=False)
    differences.to_csv(TABLES / "torso_rotation_coupling_differences.csv", index=False)

    y = physical.rotation_label.to_numpy(dtype=int)
    ap_error = average_precision_score(y, physical.absolute_view_error)
    ap_spread = average_precision_score(y, physical.angle_spread)
    output = {
        "scope": "Exercise 7 physical repetitions; three synchronized views summarized per repetition",
        "rotation_repetitions": int(y.sum()),
        "other_repetitions": int((1 - y).sum()),
        "prevalence": float(y.mean()),
        "absolute_view_error_ap": float(ap_error),
        "angle_spread_ap": float(ap_spread),
        "participant_mean_median_absolute_error_difference": float(
            differences.median_absolute_view_error_difference_rotation_minus_other.mean()),
        "participant_mean_median_spread_difference": float(
            differences.median_angle_spread_difference_rotation_minus_other.mean()),
    }
    (RESULTS / "torso_rotation_coupling_summary.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
