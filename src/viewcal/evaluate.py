from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, f1_score, log_loss,
                             roc_auc_score)

from .features import circular_difference_deg
from .paths import CACHE, RESULTS, TABLES, ensure_output_dirs


def expected_calibration_error(y, probability, bins=10):
    order = np.argsort(probability)
    chunks = np.array_split(order, bins)
    total = len(y)
    return float(sum(len(chunk) / total * abs(y[chunk].mean() - probability[chunk].mean())
                     for chunk in chunks if len(chunk)))


def calibration_parameters(y, probability):
    logits = np.log(np.clip(probability, 1e-6, 1 - 1e-6) /
                    np.clip(1 - probability, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    model.fit(logits, y)
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def score_group(group):
    y = group.y_true.to_numpy(dtype=int)
    p = group.probability.to_numpy(dtype=float)
    threshold = group.threshold.to_numpy(dtype=float)
    prediction = (p >= threshold).astype(int)
    sensitivity = prediction[y == 1].mean() if np.any(y == 1) else np.nan
    specificity = (1 - prediction[y == 0]).mean() if np.any(y == 0) else np.nan
    intercept, slope = calibration_parameters(y, p)
    result = {
        "n": len(y), "positive_n": int(y.sum()),
        "prevalence": float(y.mean()),
        "average_precision": average_precision_score(y, p) if y.sum() else np.nan,
        "balanced_accuracy": balanced_accuracy_score(y, prediction) if len(np.unique(y)) == 2 else np.nan,
        "sensitivity": sensitivity, "specificity": specificity,
        "f1": f1_score(y, prediction, zero_division=0),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "ece": expected_calibration_error(y, p),
        "raw_ece": expected_calibration_error(y, group.raw_probability.to_numpy(dtype=float)),
        "calibration_intercept": intercept, "calibration_slope": slope,
        "auroc": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
    }
    return pd.Series(result)


def orientation_summary(predictions):
    view = predictions[["physical_id", "person", "exercise_id", "camera", "true_view",
                        "angle3d", "angle2d"]].drop_duplicates()
    rows = []
    for estimator, column in (("Estimated-view-3D", "angle3d"),
                              ("Estimated-view-2D", "angle2d")):
        for person, group in view.groupby("person"):
            error = np.abs(circular_difference_deg(
                group[column].to_numpy(), group.true_view.to_numpy()))
            rows.append({"estimator": estimator, "person": person, "n": len(error),
                         "mae": error.mean(), "median_ae": np.median(error),
                         "p90_ae": np.quantile(error, 0.9),
                         "within_10": np.mean(error <= 10),
                         "within_15": np.mean(error <= 15)})
    return pd.DataFrame(rows), view


def main():
    ensure_output_dirs()
    predictions = pd.read_csv(TABLES / "outer_predictions.csv")
    detail = predictions.groupby(["person", "task", "method"], sort=False).apply(
        score_group, include_groups=False).reset_index()
    participant = detail.groupby(["person", "method"], as_index=False).agg(
        macro_ap=("average_precision", "mean"),
        macro_balanced_accuracy=("balanced_accuracy", "mean"),
        macro_sensitivity=("sensitivity", "mean"),
        macro_specificity=("specificity", "mean"),
        macro_f1=("f1", "mean"), macro_auroc=("auroc", "mean"),
        mean_brier=("brier", "mean"), mean_log_loss=("log_loss", "mean"),
        mean_ece=("ece", "mean"), mean_raw_ece=("raw_ece", "mean"),
        mean_calibration_intercept=("calibration_intercept", "mean"),
        mean_calibration_slope=("calibration_slope", "mean"))
    detail.to_csv(TABLES / "metrics_person_task.csv", index=False)
    participant.to_csv(TABLES / "metrics_person.csv", index=False)

    angle_person, view = orientation_summary(predictions)
    angle_person.to_csv(TABLES / "orientation_metrics_person.csv", index=False)
    view.to_csv(TABLES / "orientation_predictions.csv", index=False)

    wide = participant.pivot(index="person", columns="method", values="macro_ap")
    gain = wide["Estimated-view-3D"] - wide["Fixed-2D"]
    angle3d = angle_person[angle_person.estimator == "Estimated-view-3D"]
    overall_view = view.drop_duplicates()
    error3d = np.abs(circular_difference_deg(
        overall_view.angle3d.to_numpy(), overall_view.true_view.to_numpy()))
    participant_mean_median_ae = float(angle3d.median_ae.mean())
    participant_mean_within_15 = float(angle3d.within_15.mean())
    go_no_go = {
        "angle_participant_mean_median_ae": participant_mean_median_ae,
        "angle_participant_mean_within_15": participant_mean_within_15,
        "angle_pooled_median_ae_descriptive": float(np.median(error3d)),
        "angle_pooled_within_15_descriptive": float(np.mean(error3d <= 15)),
        "macro_ap_gain_mean": float(gain.mean()),
        "macro_ap_gain_positive_participants": int((gain > 0).sum()),
        "criterion_1_angle": bool(
            participant_mean_median_ae <= 10 and participant_mean_within_15 >= 0.8),
        "criterion_2_detection": bool(gain.mean() >= 0.03 and (gain > 0).sum() >= 4),
        "criterion_3_selective": None,
    }
    (RESULTS / "go_no_go.json").write_text(json.dumps(go_no_go, indent=2), encoding="utf-8")
    print(json.dumps(go_no_go, indent=2))


if __name__ == "__main__":
    main()
