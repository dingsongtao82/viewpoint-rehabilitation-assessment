from __future__ import annotations

import argparse
from itertools import combinations
import json

import numpy as np
import pandas as pd

from .evaluate import score_group
from .paths import CONFIG, RESULTS, TABLES, ensure_output_dirs
from .statistics import (bh_adjust, exact_two_sided_sign_p,
                         hierarchical_gain_bootstrap)

MAIN_COMPARISONS = (
    ("Temporal-Fixed-2D", "Reliability-gated-TCN"),
    ("Temporal-Fixed-2D", "Paired-view-TCN"),
    ("Paired-view-TCN", "Residual-view-TCN"),
    ("Paired-view-TCN", "Reliability-gated-TCN"),
)
SECTOR_COMPARISONS = (
    ("Fixed-2D", "Reliability-gated-TCN"),
    ("Estimated-view-3D", "Reliability-gated-TCN"),
    ("Paired-view-TCN", "Residual-view-TCN"),
    ("Paired-view-TCN", "Reliability-gated-TCN"),
)


def participant_metrics(detail):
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
    )


def paired_summary(predictions, metrics, rng, replicates,
                   reference, candidate):
    wide = metrics.pivot(index="person", columns="method", values="macro_ap")
    gain = wide[candidate] - wide[reference]
    pair = predictions[predictions.method.isin([reference, candidate])]
    ci = hierarchical_gain_bootstrap(
        pair, rng, replicates, reference, candidate)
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


def task_gain_summary(detail, reference, candidate):
    pair = detail[detail.method.isin([reference, candidate])]
    wide = pair.pivot_table(
        index=["person", "task"], columns="method",
        values="average_precision")
    wide["gain"] = wide[candidate] - wide[reference]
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


def validate_predictions(predictions, methods, expected_people=None,
                         expected_tasks=None):
    observed = set(predictions.method.unique())
    missing = set(methods) - observed
    if missing:
        raise ValueError(f"Missing reliability methods: {sorted(missing)}")
    frame = predictions[predictions.method.isin(methods)]
    if expected_people is not None and frame.person.nunique() != expected_people:
        raise ValueError(
            f"Expected {expected_people} participants, got "
            f"{frame.person.nunique()}")
    if expected_tasks is not None and frame.task.nunique() != expected_tasks:
        raise ValueError(
            f"Expected {expected_tasks} tasks, got {frame.task.nunique()}")
    key = ["physical_id", "camera", "task", "method"]
    if frame.duplicated(key).any():
        raise ValueError("Duplicate reliability evaluation keys")
    numeric = frame[
        ["probability", "raw_probability", "threshold"]].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise ValueError("Reliability evaluation contains non-finite predictions")
    coverage = {}
    labels = {}
    observation_key = ["physical_id", "camera", "task"]
    for method, group in frame.groupby("method"):
        ordered = group.sort_values(observation_key).reset_index(drop=True)
        coverage[method] = list(map(
            tuple, ordered[observation_key].to_numpy()))
        labels[method] = ordered.y_true.to_numpy(dtype=int)
    reference_method = methods[0]
    reference_coverage = coverage[reference_method]
    reference_labels = labels[reference_method]
    for method in methods[1:]:
        if coverage[method] != reference_coverage:
            raise ValueError(
                f"Observation coverage differs for {method} and "
                f"{reference_method}")
        if not np.array_equal(labels[method], reference_labels):
            raise ValueError(
                f"Observation labels differ for {method} and "
                f"{reference_method}")


def validate_training_audit(audit, expected_outer_people=5,
                            expected_exercises=3):
    required = {
        "outer_person", "exercise_id", "stage", "excluded_people",
        "trained_people", "predicted_people", "seed", "parameters",
        "train_observations", "predicted_observations",
        "initial_total_loss", "final_total_loss", "final_fixed_bce",
        "final_residual_bce", "final_consistency", "final_residual_l1",
    }
    missing = required - set(audit.columns)
    if missing:
        raise ValueError(f"Training audit lacks columns: {sorted(missing)}")
    numeric_columns = [
        "seed", "parameters", "train_observations", "predicted_observations",
        "initial_total_loss", "final_total_loss", "final_fixed_bce",
        "final_residual_bce", "final_consistency", "final_residual_l1",
    ]
    if not np.isfinite(audit[numeric_columns].to_numpy(float)).all():
        raise ValueError("Training audit contains non-finite values")
    if audit.seed.duplicated().any():
        raise ValueError("Training audit contains duplicate seeds")
    groups = audit.groupby(["outer_person", "exercise_id"], sort=False)
    if len(groups) != expected_outer_people * expected_exercises:
        raise ValueError("Unexpected outer-participant/exercise audit coverage")
    for (outer_person, exercise_id), group in groups:
        counts = group.stage.value_counts().to_dict()
        if counts != {"pair_held_oof": 6, "inner_oof": 4,
                      "outer_final": 1}:
            raise ValueError(
                f"Unexpected model stages for {outer_person}, {exercise_id}: "
                f"{counts}")
        inner = group[group.stage == "inner_oof"]
        train_people = set()
        for row in inner.itertuples(index=False):
            excluded = set(str(row.excluded_people).split("|"))
            trained = set(str(row.trained_people).split("|"))
            predicted = set(str(row.predicted_people).split("|"))
            if excluded != predicted or excluded & trained:
                raise ValueError("Invalid single-held audit dependency")
            train_people.update(excluded | trained)
        pair = group[group.stage == "pair_held_oof"]
        observed_pairs = set()
        for row in pair.itertuples(index=False):
            excluded = frozenset(str(row.excluded_people).split("|"))
            trained = set(str(row.trained_people).split("|"))
            predicted = set(str(row.predicted_people).split("|"))
            if len(excluded) != 2 or set(excluded) != predicted:
                raise ValueError("Invalid pair-held predicted participants")
            if set(excluded) & trained or set(excluded) | trained != train_people:
                raise ValueError("Invalid pair-held audit dependency")
            observed_pairs.add(excluded)
        expected_pairs = {
            frozenset(pair) for pair in combinations(sorted(train_people), 2)}
        if observed_pairs != expected_pairs:
            raise ValueError("Incomplete pair-held audit combinations")
        final = group[group.stage == "outer_final"].iloc[0]
        if (set(str(final.trained_people).split("|")) != train_people or
                str(final.excluded_people) != str(outer_person) or
                str(final.predicted_people) != str(outer_person)):
            raise ValueError("Invalid outer-final audit dependency")


def gate_diagnostics(predictions):
    gated = predictions[
        predictions.method == "Reliability-gated-TCN"].copy()
    return {
        "mean_gate_weight": float(gated.gate_weight.mean()),
        "gate_weight_quantiles": {
            str(value): float(gated.gate_weight.quantile(value))
            for value in (0.0, 0.1, 0.5, 0.9, 1.0)
        },
        "mean_support_distance": float(gated.support_distance.mean()),
        "support_distance_quantiles": {
            str(value): float(gated.support_distance.quantile(value))
            for value in (0.0, 0.5, 0.9, 1.0)
        },
        "mean_gate_by_person": {
            str(person): float(value)
            for person, value in gated.groupby("person").gate_weight.mean().items()
        },
        "mean_gate_by_task": {
            str(task): float(value)
            for task, value in gated.groupby("task").gate_weight.mean().items()
        },
    }


def evaluate_main():
    ensure_output_dirs()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    audit = pd.read_csv(TABLES / "reliability_training_audit.csv")
    validate_training_audit(audit)
    reliability = pd.read_csv(TABLES / "reliability_predictions.csv")
    temporal = pd.read_csv(TABLES / "temporal_predictions.csv")
    temporal = temporal[temporal.method == "Temporal-Fixed-2D"]
    combined = pd.concat([temporal, reliability], ignore_index=True, sort=False)
    methods = tuple(dict.fromkeys(
        method for pair in MAIN_COMPARISONS for method in pair))
    validate_predictions(
        combined, methods, expected_people=5, expected_tasks=15)
    evaluation = combined[combined.method.isin(methods)].copy()
    detail = evaluation.groupby(
        ["person", "task", "method"], sort=False).apply(
            score_group, include_groups=False).reset_index()
    participant = participant_metrics(detail)
    detail.to_csv(
        TABLES / "reliability_metrics_person_task.csv", index=False)
    participant.to_csv(
        TABLES / "reliability_metrics_person.csv", index=False)

    replicates = int(config["bootstrap_replicates"])
    rng = np.random.default_rng(int(config["seed"]))
    comparisons = [
        paired_summary(
            evaluation, participant, rng, replicates, reference, candidate)
        for reference, candidate in MAIN_COMPARISONS
    ]
    pd.DataFrame(comparisons).to_csv(
        TABLES / "reliability_comparison_summary.csv", index=False)
    task_summary = task_gain_summary(
        detail, "Temporal-Fixed-2D", "Reliability-gated-TCN")
    task_summary.to_csv(
        TABLES / "reliability_task_gain_summary.csv", index=False)
    summary = {
        "analysis": "post_plan_frozen_reliability_extension",
        "participants": int(evaluation.person.nunique()),
        "tasks": int(evaluation.task.nunique()),
        "methods": list(methods),
        "expert_models": int(len(audit)),
        "comparisons": comparisons,
        "task_comparisons_bh_significant": int(
            task_summary.significant_bh_05.sum()),
        "gate_diagnostics": gate_diagnostics(reliability),
        "bootstrap_replicates": replicates,
        "bootstrap_seed": int(config["seed"]),
    }
    (RESULTS / "reliability_statistical_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def evaluate_sector():
    ensure_output_dirs()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    audit = pd.read_csv(TABLES / "reliability_sector_training_audit.csv")
    validate_training_audit(audit)
    reliability = pd.read_csv(
        TABLES / "reliability_sector_predictions.csv")
    static = pd.read_csv(TABLES / "sector_predictions.csv")
    static = static[static.method.isin(["Fixed-2D", "Estimated-view-3D"])]
    combined = pd.concat([static, reliability], ignore_index=True, sort=False)
    methods = tuple(dict.fromkeys(
        method for pair in SECTOR_COMPARISONS for method in pair))
    validate_predictions(
        combined, methods, expected_people=5, expected_tasks=15)
    evaluation = combined[combined.method.isin(methods)].copy()
    detail = evaluation.groupby(
        ["person", "task", "method"], sort=False).apply(
            score_group, include_groups=False).reset_index()
    participant = participant_metrics(detail)
    detail.to_csv(
        TABLES / "reliability_sector_metrics_person_task.csv", index=False)
    participant.to_csv(
        TABLES / "reliability_sector_metrics_person.csv", index=False)

    replicates = int(config["bootstrap_replicates"])
    rng = np.random.default_rng(int(config["seed"]))
    comparisons = [
        paired_summary(
            evaluation, participant, rng, replicates, reference, candidate)
        for reference, candidate in SECTOR_COMPARISONS
    ]
    pd.DataFrame(comparisons).to_csv(
        TABLES / "reliability_sector_comparison_summary.csv", index=False)
    task_summary = task_gain_summary(
        detail, "Fixed-2D", "Reliability-gated-TCN")
    task_summary.to_csv(
        TABLES / "reliability_sector_task_gain_summary.csv", index=False)
    summary = {
        "analysis": "frozen_unseen_sector_stress_test",
        "participants": int(evaluation.person.nunique()),
        "tasks": int(evaluation.task.nunique()),
        "methods": list(methods),
        "expert_models": int(len(audit)),
        "comparisons": comparisons,
        "task_comparisons_bh_significant": int(
            task_summary.significant_bh_05.sum()),
        "gate_diagnostics": gate_diagnostics(reliability),
        "bootstrap_replicates": replicates,
        "bootstrap_seed": int(config["seed"]),
    }
    (RESULTS / "reliability_sector_statistical_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate reliability-gated residual TCN results.")
    parser.add_argument(
        "--sector", action="store_true",
        help="Evaluate the unseen-sector stress-test outputs.")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.sector:
        evaluate_sector()
    else:
        evaluate_main()
