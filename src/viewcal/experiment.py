from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .modeling import (angle_design, apply_calibration, classifier_design,
                       cross_fitted_probabilities, feature_columns,
                       feature_columns_3d, fit_angle_model, fit_classifier,
                       fit_platt_calibrator, select_balanced_threshold, select_c)
from .paths import CACHE, CONFIG, ERROR_TYPES, TABLES, ensure_output_dirs


def has_label(series, label):
    return series.fillna("").str.split("|", regex=False).map(lambda values: label in values).astype(int).to_numpy()


def predict_method(train, test, columns, y_train, angle_train, angle_test,
                   groups, candidates):
    x_train = train[columns].to_numpy()
    x_test = test[columns].to_numpy()
    c = select_c(x_train, y_train, groups, candidates, angle_train)
    design_train = classifier_design(x_train, angle_train)
    design_test = classifier_design(x_test, angle_test)
    oof_raw = cross_fitted_probabilities(design_train, y_train, groups, c)
    calibrator = fit_platt_calibrator(oof_raw, y_train)
    model = fit_classifier(design_train, y_train, c)
    test_raw = model.predict_proba(design_test)[:, 1]
    oof_calibrated = apply_calibration(calibrator, oof_raw)
    threshold = select_balanced_threshold(y_train, oof_calibrated)
    return (apply_calibration(calibrator, test_raw), test_raw,
            oof_calibrated, calibrator, threshold, c)


def fit_gate(train_x, correct):
    if len(np.unique(correct)) < 2:
        return None
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=1.0, max_iter=2000, solver="liblinear", random_state=20261225
    )).fit(train_x, correct)


def gate_score(model, test_x):
    if model is None:
        return np.ones(len(test_x), dtype=float)
    return model.predict_proba(test_x)[:, 1]


def cross_fitted_gate_scores(train_x, correct, groups):
    scores = np.full(len(correct), np.nan, dtype=float)
    for held in np.unique(groups):
        fit, valid = groups != held, groups == held
        scores[valid] = gate_score(fit_gate(train_x[fit], correct[fit]), train_x[valid])
    if not np.isfinite(scores).all():
        raise ValueError("Incomplete cross-fitted gate scores")
    return scores


def frozen_coverage_threshold(scores, target_coverage):
    if target_coverage >= 1.0:
        return -np.inf
    return float(np.quantile(scores, 1.0 - target_coverage, method="lower"))


def nested_angle_predictions(data, outer_train, columns, alphas):
    """OOF angles for outer training people and final-model angles for outer test."""
    result = np.full(len(data), np.nan, dtype=float)
    people = data.loc[outer_train, "person"].to_numpy()
    for held_inner in np.unique(people):
        inner_train = outer_train & (data.person != held_inner)
        inner_valid = outer_train & (data.person == held_inner)
        model, _ = fit_angle_model(
            data.loc[inner_train, columns].to_numpy(),
            data.loc[inner_train, "true_view"].to_numpy(),
            data.loc[inner_train, "person"].to_numpy(), alphas)
        result[inner_valid] = np.clip(
            model.predict(data.loc[inner_valid, columns].to_numpy()), -90, 90)
    final_model, alpha = fit_angle_model(
        data.loc[outer_train, columns].to_numpy(),
        data.loc[outer_train, "true_view"].to_numpy(),
        data.loc[outer_train, "person"].to_numpy(), alphas)
    result[~outer_train] = np.clip(
        final_model.predict(data.loc[~outer_train, columns].to_numpy()), -90, 90)
    if not np.isfinite(result).all():
        raise ValueError("Incomplete nested 2D angle predictions")
    return result, alpha


def main():
    ensure_output_dirs()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    data = pd.read_csv(CACHE / "features.csv", keep_default_na=False)
    tasks = pd.read_csv(ERROR_TYPES, sep=";")
    orientation_columns = [c for c in data.columns if c.startswith("orient2d_")]
    all_predictions, tuning = [], []

    for held_person in sorted(data.person.unique()):
        outer_train = data.person != held_person
        estimated_2d, alpha = nested_angle_predictions(
            data, outer_train, orientation_columns, config["angle_model_alphas"]
        )
        for task in tasks.itertuples(index=False):
            subset = data.exercise_id == task.exercise_id
            train_mask = subset & outer_train
            test_mask = subset & ~outer_train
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
                probability, raw_probability, oof_raw, calibrator, threshold, c = predict_method(
                    train, test, columns, y_train, angle_train, angle_test,
                    groups, config["classifier_C"])
                frame = test[["physical_id", "person", "exercise_id", "camera",
                              "true_view", "angle3d", "angle3d_spread",
                              "has_additional"]].copy()
                frame["task"] = f"ex{task.exercise_id}:{task.error_code}"
                frame["error_code"] = task.error_code
                frame["method"] = method
                frame["y_true"] = y_test
                frame["probability"] = probability
                frame["raw_probability"] = raw_probability
                frame["threshold"] = threshold
                frame["angle2d"] = estimated_2d[test_mask]
                for gate in ("confidence", "quality", "view", "combined"):
                    frame[f"gate_{gate}"] = np.nan
                    for coverage in config["coverages"]:
                        frame[f"gate_tau_{gate}_{int(coverage * 100)}"] = np.nan
                if method == "Estimated-view-3D":
                    train_margin = np.abs(oof_raw - threshold)
                    test_margin = np.abs(probability - threshold)
                    correct_oof = ((oof_raw >= threshold).astype(int) == y_train).astype(int)
                    train_quality = np.column_stack([
                        train.angle3d_spread.to_numpy(),
                        train.kin_min_visibility_median.to_numpy(),
                    ])
                    test_quality = np.column_stack([
                        test.angle3d_spread.to_numpy(),
                        test.kin_min_visibility_median.to_numpy(),
                    ])
                    train_view = np.column_stack([
                        angle_design(angle_train), train.angle3d_spread.to_numpy()
                    ])
                    test_view = np.column_stack([
                        angle_design(angle_test), test.angle3d_spread.to_numpy()
                    ])
                    train_combined = np.column_stack([
                        train_margin, train_quality, train_view
                    ])
                    test_combined = np.column_stack([
                        test_margin, test_quality, test_view
                    ])
                    gate_data = {
                        "confidence": (train_margin, test_margin),
                        "quality": (cross_fitted_gate_scores(
                            train_quality, correct_oof, groups), gate_score(
                            fit_gate(train_quality, correct_oof), test_quality)),
                        "view": (cross_fitted_gate_scores(
                            train_view, correct_oof, groups), gate_score(
                            fit_gate(train_view, correct_oof), test_view)),
                        "combined": (cross_fitted_gate_scores(
                            train_combined, correct_oof, groups), gate_score(
                            fit_gate(train_combined, correct_oof), test_combined)),
                    }
                    for gate, (train_scores, test_scores) in gate_data.items():
                        frame[f"gate_{gate}"] = test_scores
                        for coverage in config["coverages"]:
                            frame[f"gate_tau_{gate}_{int(coverage * 100)}"] = (
                                frozen_coverage_threshold(train_scores, coverage))
                all_predictions.append(frame)
                tuning.append({"held_person": held_person, "task": frame.task.iloc[0],
                               "method": method, "C": c, "angle_alpha": alpha,
                               "feature_count": len(columns),
                               "design_feature_count": len(columns) if angle_train is None
                               else 3 * len(columns) + 2})

    predictions = pd.concat(all_predictions, ignore_index=True)
    predictions.to_csv(TABLES / "outer_predictions.csv", index=False)
    pd.DataFrame(tuning).to_csv(TABLES / "tuning.csv", index=False)
    print(json.dumps({"prediction_rows": len(predictions),
                      "tasks": int(predictions.task.nunique()),
                      "methods": sorted(predictions.method.unique()),
                      "held_persons": int(predictions.person.nunique())}, indent=2))


if __name__ == "__main__":
    main()
