from __future__ import annotations

import json

import pandas as pd
from sklearn.metrics import average_precision_score

from .experiment import has_label, predict_method
from .modeling import feature_columns, feature_columns_3d
from .paths import CACHE, CONFIG, ERROR_TYPES, TABLES, ensure_output_dirs

CONDITIONS = ("exclude_extreme_view", "visibility_filtered", "correct_vs_error")


def condition_mask(data, task, condition, visibility_threshold):
    exercise = data.exercise_id == task.exercise_id
    if condition == "exclude_extreme_view":
        return exercise & (data.true_view.abs() < 80.0)
    if condition == "visibility_filtered":
        return exercise & (data.kin_min_visibility_median >= visibility_threshold)
    if condition == "correct_vs_error":
        target = has_label(data.labels, task.error_code).astype(bool)
        correct = data.correctness_score == 1
        return exercise & (target | correct)
    raise ValueError(f"Unknown condition: {condition}")


def main():
    ensure_output_dirs()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    data = pd.read_csv(CACHE / "features.csv", keep_default_na=False)
    tasks = pd.read_csv(ERROR_TYPES, sep=";")
    rows = []
    for condition in CONDITIONS:
        for held_person in sorted(data.person.unique()):
            outer_train = data.person != held_person
            for task in tasks.itertuples(index=False):
                eligible = condition_mask(
                    data, task, condition, config["visibility_threshold"])
                train = data.loc[eligible & outer_train]
                test = data.loc[eligible & ~outer_train]
                y_train = has_label(train.labels, task.error_code)
                y_test = has_label(test.labels, task.error_code)
                columns_2d = feature_columns(data, task.error_code)
                columns_3d = feature_columns_3d(data, task.error_code)
                groups = train.person.to_numpy()
                methods = {
                    "Fixed-2D": (columns_2d, None, None),
                    "Fixed-3D": (columns_3d, None, None),
                    "Oracle-view": (columns_2d, train.true_view.to_numpy(),
                                    test.true_view.to_numpy()),
                    "Estimated-view-3D": (columns_2d, train.angle3d.to_numpy(),
                                          test.angle3d.to_numpy()),
                }
                for method, (columns, angle_train, angle_test) in methods.items():
                    probability, raw, _, _, threshold, c = predict_method(
                        train, test, columns, y_train, angle_train, angle_test,
                        groups, config["classifier_C"])
                    frame = test[["physical_id", "person", "exercise_id", "camera",
                                  "true_view", "angle3d"]].copy()
                    frame["condition"] = condition
                    frame["task"] = f"ex{task.exercise_id}:{task.error_code}"
                    frame["method"] = method
                    frame["y_true"] = y_test
                    frame["probability"] = probability
                    frame["raw_probability"] = raw
                    frame["threshold"] = threshold
                    frame["C"] = c
                    rows.append(frame)
    output = pd.concat(rows, ignore_index=True)
    output.to_csv(TABLES / "robustness_predictions.csv", index=False)
    metrics = output.groupby(["condition", "person", "method", "task"]).apply(
        lambda g: average_precision_score(g.y_true, g.probability),
        include_groups=False).rename("average_precision").reset_index()
    participant = metrics.groupby(["condition", "person", "method"],
                                  as_index=False).average_precision.mean()
    metrics.to_csv(TABLES / "robustness_metrics_person_task.csv", index=False)
    participant.to_csv(TABLES / "robustness_metrics_person.csv", index=False)
    summary = participant.groupby(["condition", "method"]).average_precision.agg(
        ["mean", "std"]).reset_index()
    print(summary.to_json(orient="records", indent=2))


if __name__ == "__main__":
    main()
