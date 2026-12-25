from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .paths import RESULTS, TABLES, ensure_output_dirs

SEED = 20261225
BOOTSTRAPS = 2000


def weighted_ap_draws(y, probability, weights):
    """Average precision for many bootstrap-weight rows, including score ties."""
    probability = np.asarray(probability, dtype=float)
    order = np.argsort(-probability, kind="mergesort")
    sorted_probability = probability[order]
    y = np.asarray(y, dtype=int)[order]
    weights = np.asarray(weights, dtype=float)[:, order]
    cumulative_weight = np.cumsum(weights, axis=1)
    cumulative_positive = np.cumsum(weights * y, axis=1)
    group_ends = np.r_[np.flatnonzero(
        sorted_probability[:-1] != sorted_probability[1:]), len(y) - 1]
    group_starts = np.r_[0, group_ends[:-1] + 1]
    precision = np.divide(cumulative_positive[:, group_ends],
                          cumulative_weight[:, group_ends],
                          out=np.zeros((len(weights), len(group_ends))),
                          where=cumulative_weight[:, group_ends] > 0)
    positive_by_group = np.column_stack([
        np.sum(weights[:, start:end + 1] * y[start:end + 1], axis=1)
        for start, end in zip(group_starts, group_ends)
    ])
    positive_weight = cumulative_positive[:, -1]
    numerator = np.sum(precision * positive_by_group, axis=1)
    return np.divide(numerator, positive_weight,
                     out=np.full(len(weights), np.nan),
                     where=positive_weight > 0)


def participant_bootstrap_gains(
        frame, rng, draws, reference="Fixed-2D",
        candidate="Estimated-view-3D"):
    """Second-stage physical-repetition bootstrap gains for one participant."""
    physical_ids = frame.physical_id.unique()
    physical_index = {value: index for index, value in enumerate(physical_ids)}
    counts = rng.multinomial(
        len(physical_ids), np.full(len(physical_ids), 1.0 / len(physical_ids)),
        size=draws)
    method_scores = {}
    for method in (reference, candidate):
        task_scores = []
        subset = frame[frame.method == method]
        for _, task in subset.groupby("task", sort=False):
            row_index = task.physical_id.map(physical_index).to_numpy(dtype=int)
            task_scores.append(weighted_ap_draws(
                task.y_true.to_numpy(dtype=int),
                task.probability.to_numpy(dtype=float), counts[:, row_index]))
        method_scores[method] = np.nanmean(np.column_stack(task_scores), axis=1)
    return method_scores[candidate] - method_scores[reference]


def hierarchical_gain_bootstrap(
        predictions, rng, replicates=BOOTSTRAPS, reference="Fixed-2D",
        candidate="Estimated-view-3D"):
    people = sorted(predictions.person.unique())
    slots = len(people)
    gain_cube = np.stack([
        participant_bootstrap_gains(
            predictions[predictions.person == person], rng,
            replicates * slots, reference, candidate).reshape(
                replicates, slots)
        for person in people
    ], axis=2)
    participant_draws = rng.integers(
        0, len(people), size=(replicates, slots))
    selected = np.take_along_axis(
        gain_cube, participant_draws[:, :, None], axis=2).squeeze(axis=2)
    draws = np.nanmean(selected, axis=1)
    return np.quantile(draws, [0.025, 0.975])


def bh_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 1.0
    for rank_index in range(len(p_values) - 1, -1, -1):
        original_index = order[rank_index]
        rank = rank_index + 1
        running = min(running, p_values[original_index] * len(p_values) / rank)
        adjusted[original_index] = running
    return np.clip(adjusted, 0.0, 1.0)


def method_metrics(predictions):
    rows = []
    for (person, method), frame in predictions.groupby(["person", "method"]):
        scores = []
        for _, task in frame.groupby("task"):
            if task.y_true.sum() > 0:
                scores.append(average_precision_score(task.y_true, task.probability))
        rows.append({"person": person, "method": method,
                     "macro_ap": float(np.mean(scores))})
    return pd.DataFrame(rows)


def exact_two_sided_sign_p(values):
    nonzero = np.asarray(values)[np.asarray(values) != 0]
    n = len(nonzero)
    if n == 0:
        return 1.0
    same_direction = max((nonzero > 0).sum(), (nonzero < 0).sum())
    tail = sum(math.comb(n, k) for k in range(same_direction, n + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def main():
    ensure_output_dirs()
    rng = np.random.default_rng(SEED)
    participant = pd.read_csv(TABLES / "metrics_person.csv")
    wide = participant.pivot(index="person", columns="method", values="macro_ap")
    gain = wide["Estimated-view-3D"] - wide["Fixed-2D"]
    predictions = pd.read_csv(TABLES / "outer_predictions.csv")
    ci = hierarchical_gain_bootstrap(predictions, rng)
    intended_predictions = pd.read_csv(
        TABLES / "sensitivity_intended_only_predictions.csv")
    sensitivity = method_metrics(intended_predictions)
    sensitivity.to_csv(TABLES / "sensitivity_intended_only.csv", index=False)
    sensitivity_wide = sensitivity.pivot(
        index="person", columns="method", values="macro_ap")
    sensitivity_gain = (sensitivity_wide["Estimated-view-3D"] -
                        sensitivity_wide["Fixed-2D"])
    sensitivity_ci = hierarchical_gain_bootstrap(intended_predictions, rng)

    task = pd.read_csv(TABLES / "metrics_person_task.csv")
    task_wide = task.pivot_table(index=["person", "task"], columns="method",
                                 values="average_precision")
    task_wide["gain"] = task_wide["Estimated-view-3D"] - task_wide["Fixed-2D"]
    task_summary = task_wide.groupby("task").gain.agg(
        mean="mean", sd="std", minimum="min", maximum="max",
        positive_participants=lambda x: int((x > 0).sum())).reset_index()
    task_p = task_wide.groupby("task").gain.apply(
        lambda x: exact_two_sided_sign_p(x.to_numpy())).reset_index(name="p_value")
    task_summary = task_summary.merge(task_p, on="task", how="left")
    task_summary["p_bh_fdr"] = bh_adjust(task_summary.p_value.to_numpy())
    task_summary["significant_bh_05"] = task_summary.p_bh_fdr < 0.05
    task_summary.to_csv(TABLES / "task_gain_summary.csv", index=False)

    robustness_predictions = pd.read_csv(TABLES / "robustness_predictions.csv")
    robustness_frames = {
        condition: frame.copy()
        for condition, frame in robustness_predictions.groupby("condition")
    }
    robustness_frames["exclude_torso_rotation_task"] = predictions[
        predictions.error_code != "ERR_TORSO_ROTATION"].copy()
    central_path = TABLES / "central_window_predictions.csv"
    if central_path.exists():
        robustness_frames["central_50_percent_window"] = pd.read_csv(central_path)
    robustness_rows = []
    for condition, frame in robustness_frames.items():
        metrics = method_metrics(frame)
        metric_wide = metrics.pivot(index="person", columns="method",
                                    values="macro_ap")
        condition_gain = (metric_wide["Estimated-view-3D"] -
                          metric_wide["Fixed-2D"])
        condition_ci = hierarchical_gain_bootstrap(frame, rng)
        robustness_rows.append({
            "condition": condition,
            "macro_ap_gain_mean": float(condition_gain.mean()),
            "ci95_low": float(condition_ci[0]),
            "ci95_high": float(condition_ci[1]),
            "positive_participants": int((condition_gain > 0).sum()),
            "exact_two_sided_sign_p": float(
                exact_two_sided_sign_p(condition_gain.to_numpy())),
        })
    robustness_summary = pd.DataFrame(robustness_rows)
    robustness_summary.to_csv(TABLES / "robustness_gain_summary.csv", index=False)

    summary = {
        "macro_ap_gain_mean": float(gain.mean()),
        "macro_ap_gain_ci95_hierarchical_bootstrap": [float(ci[0]), float(ci[1])],
        "positive_participants": int((gain > 0).sum()),
        "exact_two_sided_sign_p": float(exact_two_sided_sign_p(gain.to_numpy())),
        "intended_only_retrained_gain_mean": float(sensitivity_gain.mean()),
        "intended_only_retrained_gain_ci95": [float(sensitivity_ci[0]),
                                                float(sensitivity_ci[1])],
        "task_comparisons_bh_significant": int(
            task_summary.significant_bh_05.sum()),
        "bootstrap_replicates": BOOTSTRAPS,
        "bootstrap_seed": SEED,
    }
    (RESULTS / "statistical_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
