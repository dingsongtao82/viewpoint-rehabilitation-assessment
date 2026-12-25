from __future__ import annotations

import json

import pandas as pd

from .experiment import predict_method
from .modeling import feature_columns, feature_columns_3d
from .paths import CACHE, CONFIG, ERROR_TYPES, TABLES, ensure_output_dirs


def intended_target(series, label):
    return (series.fillna("") == label).astype(int).to_numpy()


def main():
    """Retrain all models after excluding every multi-error repetition."""
    ensure_output_dirs()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    data = pd.read_csv(CACHE / "features.csv", keep_default_na=False)
    data = data[data.has_additional == 0].copy()
    tasks = pd.read_csv(ERROR_TYPES, sep=";")
    rows = []
    for held_person in sorted(data.person.unique()):
        outer_train = data.person != held_person
        for task in tasks.itertuples(index=False):
            subset = data.exercise_id == task.exercise_id
            train = data.loc[subset & outer_train]
            test = data.loc[subset & ~outer_train]
            y_train = intended_target(train.intended_label, task.error_code)
            y_test = intended_target(test.intended_label, task.error_code)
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
                frame = test[["physical_id", "person", "exercise_id", "camera",
                              "true_view", "angle3d"]].copy()
                frame["task"] = f"ex{task.exercise_id}:{task.error_code}"
                frame["method"] = method
                frame["y_true"] = y_test
                frame["probability"] = probability
                frame["raw_probability"] = raw
                frame["threshold"] = threshold
                frame["C"] = c
                rows.append(frame)
    output = pd.concat(rows, ignore_index=True)
    output.to_csv(TABLES / "sensitivity_intended_only_predictions.csv", index=False)
    print(json.dumps({"rows": len(output), "physical_repetitions": int(
        output.physical_id.nunique()), "methods": sorted(output.method.unique())}, indent=2))


if __name__ == "__main__":
    main()
