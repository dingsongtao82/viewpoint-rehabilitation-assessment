from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .evaluate import score_group
from .paths import CONFIG, RESULTS, TABLES, ensure_output_dirs
from .statistics import (bh_adjust, exact_two_sided_sign_p,
                         hierarchical_gain_bootstrap)

TEMPORAL_REFERENCE = "Temporal-Fixed-2D"
TEMPORAL_CANDIDATE = "Temporal-Estimated-view-3D"
COMPARISONS = (
    (TEMPORAL_REFERENCE, TEMPORAL_CANDIDATE),
    ("Fixed-2D", TEMPORAL_REFERENCE),
    ("Estimated-view-3D", TEMPORAL_CANDIDATE),
)


def participant_metrics(detail: pd.DataFrame) -> pd.DataFrame:
    return detail.groupby(["person", "method"], as_index=False).agg(
        macro_ap=("average_precision", "mean"),
        macro_balanced_accuracy=("balanced_accuracy", "mean"),
        macro_sensitivity=("sensitivity", "mean"),
        macro_specificity=("specificity", "mean"),
        macro_f1=("f1", "mean"),
        macro_auroc=("auroc", "mean"),
        mean_brier=("brier", "mean"),
        mean_log_loss=("log_loss", "mean"),
        mean_ece=("ece", "mean"),
        mean_raw_ece=("raw_ece", "mean"),
        mean_calibration_intercept=("calibration_intercept", "mean"),
        mean_calibration_slope=("calibration_slope", "mean"),
    )


def paired_comparison(predictions, metrics, rng, replicates,
                      reference, candidate):
    wide = metrics.pivot(index="person", columns="method", values="macro_ap")
    gain = wide[candidate] - wide[reference]
    ci = hierarchical_gain_bootstrap(
        predictions, rng, replicates, reference, candidate)
    return {
        "reference": reference,
        "candidate": candidate,
        "reference_macro_ap_mean": float(wide[reference].mean()),
        "candidate_macro_ap_mean": float(wide[candidate].mean()),
        "macro_ap_gain_mean": float(gain.mean()),
        "macro_ap_gain_ci95_hierarchical_bootstrap": [
            float(ci[0]), float(ci[1])],
        "positive_participants": int((gain > 0).sum()),
        "exact_two_sided_sign_p": float(
            exact_two_sided_sign_p(gain.to_numpy())),
    }


def task_gain_summary(detail: pd.DataFrame) -> pd.DataFrame:
    temporal = detail[detail.method.isin(
        [TEMPORAL_REFERENCE, TEMPORAL_CANDIDATE])]
    wide = temporal.pivot_table(
        index=["person", "task"], columns="method",
        values="average_precision")
    wide["gain"] = wide[TEMPORAL_CANDIDATE] - wide[TEMPORAL_REFERENCE]
    summary = wide.groupby("task").gain.agg(
        mean="mean", sd="std", minimum="min", maximum="max",
        positive_participants=lambda values: int((values > 0).sum()),
    ).reset_index()
    p_values = wide.groupby("task").gain.apply(
        lambda values: exact_two_sided_sign_p(values.to_numpy())
    ).reset_index(name="p_value")
    summary = summary.merge(p_values, on="task", how="left")
    summary["p_bh_fdr"] = bh_adjust(summary.p_value.to_numpy())
    summary["significant_bh_05"] = summary.p_bh_fdr < 0.05
    return summary


def validate_predictions(predictions: pd.DataFrame) -> None:
    expected_methods = set(method for pair in COMPARISONS for method in pair)
    observed_methods = set(predictions.method.unique())
    missing = expected_methods - observed_methods
    if missing:
        raise ValueError(f"Missing methods for temporal evaluation: {sorted(missing)}")
    compared = predictions[predictions.method.isin(expected_methods)]
    key = ["person", "task"]
    reference_pairs = None
    reference_counts = None
    for method in sorted(expected_methods):
        frame = compared[compared.method == method]
        pairs = set(map(tuple, frame[key].drop_duplicates().to_numpy()))
        counts = frame.groupby(key).size().sort_index()
        if reference_pairs is None:
            reference_pairs = pairs
            reference_counts = counts
        elif pairs != reference_pairs:
            raise ValueError(
                f"Participant-task coverage differs for method {method}")
        elif not counts.equals(reference_counts):
            raise ValueError(
                f"Observation counts differ for method {method}")
    duplicate_key = ["physical_id", "camera", "task", "method"]
    if compared.duplicated(duplicate_key).any():
        raise ValueError("Duplicate prediction keys in temporal evaluation")
    numeric = compared[
        ["probability", "raw_probability", "threshold"]].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise ValueError("Temporal evaluation contains non-finite predictions")


def main():
    ensure_output_dirs()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    temporal = pd.read_csv(TABLES / "temporal_predictions.csv")
    primary = pd.read_csv(TABLES / "outer_predictions.csv")
    combined = pd.concat([primary, temporal], ignore_index=True, sort=False)
    validate_predictions(combined)
    compared_methods = set(method for pair in COMPARISONS for method in pair)
    evaluation = combined[combined.method.isin(compared_methods)].copy()
    detail = evaluation.groupby(
        ["person", "task", "method"], sort=False).apply(
            score_group, include_groups=False).reset_index()
    participant = participant_metrics(detail)
    detail.to_csv(TABLES / "temporal_metrics_person_task.csv", index=False)
    participant.to_csv(TABLES / "temporal_metrics_person.csv", index=False)

    replicates = int(config["bootstrap_replicates"])
    rng = np.random.default_rng(int(config["seed"]))
    comparisons = []
    for reference, candidate in COMPARISONS:
        pair_predictions = evaluation[evaluation.method.isin(
            [reference, candidate])]
        pair_metrics = participant[participant.method.isin(
            [reference, candidate])]
        comparisons.append(paired_comparison(
            pair_predictions, pair_metrics, rng, replicates,
            reference, candidate))
    comparison_table = pd.DataFrame(comparisons)
    comparison_table.to_csv(
        TABLES / "temporal_comparison_summary.csv", index=False)

    task_summary = task_gain_summary(detail)
    task_summary.to_csv(
        TABLES / "temporal_task_gain_summary.csv", index=False)
    audit = pd.read_csv(TABLES / "temporal_training_audit.csv")
    summary = {
        "methods_evaluated": sorted(compared_methods),
        "participants": int(evaluation.person.nunique()),
        "tasks": int(evaluation.task.nunique()),
        "temporal_prediction_rows": int(len(temporal)),
        "training_models": int(len(audit)),
        "comparisons": comparisons,
        "temporal_task_comparisons_bh_significant": int(
            task_summary.significant_bh_05.sum()),
        "bootstrap_replicates": replicates,
        "bootstrap_seed": int(config["seed"]),
    }
    (RESULTS / "temporal_statistical_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
