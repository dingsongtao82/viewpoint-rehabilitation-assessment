from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .paths import CACHE, ERROR_TYPES, RESULTS, TABLES, ensure_output_dirs

METHOD_ORDER = ["Fixed-2D", "Fixed-3D", "Estimated-view-3D", "Oracle-view"]
TEMPORAL_METHOD_ORDER = [
    "Temporal-Fixed-2D", "Temporal-Estimated-view-3D",
]
RELIABILITY_METHOD_ORDER = [
    "Paired-view-TCN", "Residual-view-TCN", "Reliability-gated-TCN",
]


def mean_sd(series):
    return f"{series.mean():.3f} ({series.std(ddof=1):.3f})"


def dataset_table(features):
    physical = features.drop_duplicates("physical_id")
    rows = []
    names = {1: "Arm abduction", 6: "Squat", 7: "Shoulder extension"}
    for exercise_id, frame in physical.groupby("exercise_id"):
        rows.append({
            "exercise": names[int(exercise_id)],
            "participants": frame.person.nunique(),
            "physical_repetitions": len(frame),
            "correct_repetitions": int((frame.correctness_score == 1).sum()),
            "incorrect_repetitions": int((frame.correctness_score != 1).sum()),
            "camera_observations": 3 * len(frame),
        })
    rows.append({
        "exercise": "Total", "participants": physical.person.nunique(),
        "physical_repetitions": len(physical),
        "correct_repetitions": int((physical.correctness_score == 1).sum()),
        "incorrect_repetitions": int((physical.correctness_score != 1).sum()),
        "camera_observations": 3 * len(physical),
    })
    return pd.DataFrame(rows)


def main_metrics_table(metrics):
    columns = {
        "macro_ap": "Macro AP", "macro_balanced_accuracy": "Balanced accuracy",
        "macro_sensitivity": "Sensitivity", "macro_specificity": "Specificity",
        "macro_f1": "F1", "macro_auroc": "AUROC", "mean_brier": "Brier",
        "mean_log_loss": "Log loss", "mean_raw_ece": "Raw ECE",
        "mean_ece": "Calibrated ECE", "mean_calibration_intercept": "Calibration intercept",
        "mean_calibration_slope": "Calibration slope",
    }
    rows = []
    for method in METHOD_ORDER:
        frame = metrics[metrics.method == method]
        row = {"method": method}
        for source, label in columns.items():
            row[label] = mean_sd(frame[source])
        rows.append(row)
    return pd.DataFrame(rows)


def temporal_metrics_table(metrics):
    columns = {
        "macro_ap": "Macro AP",
        "macro_balanced_accuracy": "Balanced accuracy",
        "macro_sensitivity": "Sensitivity",
        "macro_specificity": "Specificity",
        "macro_auroc": "AUROC",
        "mean_brier": "Brier",
        "mean_ece": "Calibrated ECE",
    }
    rows = []
    for method in TEMPORAL_METHOD_ORDER:
        frame = metrics[metrics.method == method]
        if len(frame) != 5:
            raise ValueError(
                f"Expected five participant rows for {method}, got {len(frame)}")
        row = {"method": method}
        for source, label in columns.items():
            row[label] = mean_sd(frame[source])
        rows.append(row)
    return pd.DataFrame(rows)


def reliability_metrics_table(metrics):
    columns = {
        "macro_ap": "macro_ap",
        "macro_balanced_accuracy": "balanced_accuracy",
        "macro_sensitivity": "sensitivity",
        "macro_specificity": "specificity",
        "macro_auroc": "auroc",
        "mean_brier": "brier",
        "mean_ece": "calibrated_ece",
    }
    rows = []
    for method in RELIABILITY_METHOD_ORDER:
        frame = metrics[metrics.method == method]
        if len(frame) != 5:
            raise ValueError(
                f"Expected five participant rows for {method}, got {len(frame)}")
        row = {"method": method}
        for source, label in columns.items():
            row[f"{label}_mean"] = frame[source].mean()
            row[f"{label}_sd"] = frame[source].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def task_table(task_gain, error_types):
    names = error_types.copy()
    names["task"] = "ex" + names.exercise_id.astype(str) + ":" + names.error_code
    names = names[["task", "exercise_name", "error_code", "error_description"]]
    output = names.merge(task_gain, on="task", how="left")
    return output[["exercise_name", "error_code", "error_description", "mean", "sd",
                   "minimum", "maximum", "positive_participants", "p_value",
                   "p_bh_fdr", "significant_bh_05"]]


def paired_row(name, frame, value, ci_low=np.nan, ci_high=np.nan):
    wide = frame.pivot(index="person", columns="method", values=value)
    gain = wide["Estimated-view-3D"] - wide["Fixed-2D"]
    return {
        "analysis": name,
        "fixed_2d_macro_ap": wide["Fixed-2D"].mean(),
        "estimated_view_3d_macro_ap": wide["Estimated-view-3D"].mean(),
        "gain": gain.mean(), "ci95_low": ci_low, "ci95_high": ci_high,
        "positive_participants": int((gain > 0).sum()),
    }


def secondary_table():
    rows = []
    robust_ci = pd.read_csv(TABLES / "robustness_gain_summary.csv").set_index("condition")
    robust = pd.read_csv(TABLES / "robustness_metrics_person.csv")
    for condition, frame in robust.groupby("condition"):
        ci = robust_ci.loc[condition]
        rows.append(paired_row(condition, frame, "average_precision",
                               ci.ci95_low, ci.ci95_high))
    central = pd.read_csv(TABLES / "central_window_metrics_person.csv")
    ci = robust_ci.loc["central_50_percent_window"]
    rows.append(paired_row("central_50_percent_window", central,
                           "average_precision", ci.ci95_low, ci.ci95_high))
    sensitivity = pd.read_csv(TABLES / "sensitivity_intended_only.csv")
    stats = json.loads((RESULTS / "statistical_summary.json").read_text(encoding="utf-8"))
    rows.append(paired_row("intended_labels_only", sensitivity, "macro_ap",
                           *stats["intended_only_retrained_gain_ci95"]))
    task = pd.read_csv(TABLES / "metrics_person_task.csv")
    task = task[task.task != "ex7:ERR_TORSO_ROTATION"]
    no_rotation = task.groupby(["person", "method"], as_index=False).average_precision.mean()
    ci = robust_ci.loc["exclude_torso_rotation_task"]
    rows.append(paired_row("exclude_torso_rotation_task", no_rotation,
                           "average_precision", ci.ci95_low, ci.ci95_high))
    sector = pd.read_csv(TABLES / "sector_metrics_person.csv")
    rows.append(paired_row("post_hoc_unseen_sector", sector, "average_precision"))
    return pd.DataFrame(rows)


def main():
    ensure_output_dirs()
    features = pd.read_csv(CACHE / "features.csv", keep_default_na=False)
    metrics = pd.read_csv(TABLES / "metrics_person.csv")
    task_gain = pd.read_csv(TABLES / "task_gain_summary.csv")
    error_types = pd.read_csv(ERROR_TYPES, sep=";")
    dataset_table(features).to_csv(TABLES / "table1_dataset.csv", index=False)
    main_metrics_table(metrics).to_csv(TABLES / "table2_main_metrics.csv", index=False)
    task_table(task_gain, error_types).to_csv(
        TABLES / "table3_task_heterogeneity.csv", index=False)
    secondary_table().to_csv(TABLES / "table4_secondary_analyses.csv", index=False)
    temporal_path = TABLES / "temporal_metrics_person.csv"
    if temporal_path.exists():
        temporal_metrics_table(pd.read_csv(temporal_path)).to_csv(
            TABLES / "table5_temporal_metrics.csv", index=False)
    reliability_path = TABLES / "reliability_metrics_person.csv"
    if reliability_path.exists():
        reliability_metrics_table(pd.read_csv(reliability_path)).to_csv(
            TABLES / "table6_reliability_metrics.csv", index=False)
    print("Generated available publication tables 1-6")


if __name__ == "__main__":
    main()
