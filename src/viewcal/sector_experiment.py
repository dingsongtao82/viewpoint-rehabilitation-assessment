from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .experiment import has_label, predict_method
from .modeling import feature_columns, feature_columns_3d
from .paths import CACHE, CONFIG, ERROR_TYPES, TABLES, ensure_output_dirs

METHODS = ("Fixed-2D", "Fixed-3D", "Oracle-view", "Estimated-view-3D")


def assert_preserved_summary(path, regenerated, keys):
    if not path.exists():
        return
    previous = pd.read_csv(path)
    previous = previous.sort_values(keys).reset_index(drop=True)
    regenerated = regenerated.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        previous, regenerated, check_dtype=False,
        check_exact=False, rtol=1e-12, atol=1e-12)


def main():
    ensure_output_dirs()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    data = pd.read_csv(CACHE / "features.csv", keep_default_na=False)
    tasks = pd.read_csv(ERROR_TYPES, sep=";")
    rows, prediction_rows = [], []
    for held_person in sorted(data.person.unique()):
        for task in tasks.itertuples(index=False):
            exercise = data.exercise_id == task.exercise_id
            train_mask = exercise & (data.person != held_person) & (data.true_view.abs() <= 45)
            test_mask = exercise & (data.person == held_person) & (data.true_view.abs() >= 60)
            train, test = data.loc[train_mask], data.loc[test_mask]
            y_train = has_label(train.labels, task.error_code)
            y_test = has_label(test.labels, task.error_code)
            columns_2d = feature_columns(data, task.error_code)
            columns_3d = feature_columns_3d(data, task.error_code)
            groups = train.person.to_numpy()
            methods = {
                "Fixed-2D": (columns_2d, None, None),
                "Fixed-3D": (columns_3d, None, None),
                "Oracle-view": (columns_2d, train.true_view.to_numpy(), test.true_view.to_numpy()),
                "Estimated-view-3D": (columns_2d, train.angle3d.to_numpy(), test.angle3d.to_numpy()),
            }
            for method, (columns, angle_train, angle_test) in methods.items():
                probability, raw, _, _, threshold, c = predict_method(
                    train, test, columns, y_train, angle_train, angle_test,
                    groups, config["classifier_C"])
                task_name = f"ex{task.exercise_id}:{task.error_code}"
                score = average_precision_score(y_test, probability)
                rows.append({"person": held_person,
                             "task": task_name,
                             "method": method, "n": len(test),
                             "positive_n": int(y_test.sum()),
                             "average_precision": score,
                             "threshold": threshold, "C": c})
                detail = test[[
                    "physical_id", "person", "exercise_id", "camera",
                    "true_view", "angle3d", "angle3d_spread",
                    "has_additional",
                ]].copy()
                detail["outer_person"] = held_person
                detail["task"] = task_name
                detail["error_code"] = task.error_code
                detail["method"] = method
                detail["y_true"] = y_test
                detail["probability"] = probability
                detail["raw_probability"] = raw
                detail["threshold"] = threshold
                prediction_rows.append(detail)
    output = pd.DataFrame(rows)
    predictions = pd.concat(prediction_rows, ignore_index=True)
    key = ["physical_id", "camera", "task", "method"]
    if predictions.duplicated(key).any():
        raise ValueError("Duplicate sector prediction keys")
    numeric = predictions[
        ["probability", "raw_probability", "threshold"]].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise ValueError("Sector predictions contain non-finite values")
    participant = output.groupby(
        ["person", "method"], as_index=False).average_precision.mean()
    assert_preserved_summary(
        TABLES / "sector_metrics.csv", output,
        ["person", "task", "method"])
    assert_preserved_summary(
        TABLES / "sector_metrics_person.csv", participant,
        ["person", "method"])
    output.to_csv(TABLES / "sector_metrics.csv", index=False)
    predictions.to_csv(TABLES / "sector_predictions.csv", index=False)
    participant.to_csv(TABLES / "sector_metrics_person.csv", index=False)
    summary = participant.groupby("method").average_precision.agg(["mean", "std"]).reset_index()
    print(summary.to_json(orient="records", indent=2))


if __name__ == "__main__":
    main()
