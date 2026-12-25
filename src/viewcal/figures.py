from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score

from .paths import FIGURES, TABLES, ensure_output_dirs

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
METHOD_COLORS = {"Fixed-2D": MUTED, "Fixed-3D": ORANGE,
                 "Estimated-view-3D": BLUE, "Oracle-view": AQUA}
GATE_STYLES = {"confidence": (BLUE, "-", "o"), "quality": (ORANGE, "--", "s"),
               "view": (AQUA, "-.", "^"), "combined": (YELLOW, ":", "D")}
FIGURE_SEED = 20261225


def clustered_median_interval(frame, replicates=2000):
    """Bootstrap physical repetitions and return median and percentile interval."""
    values = frame.groupby("physical_id").angle3d.median().to_numpy(dtype=float)
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(FIGURE_SEED)
    draws = np.empty(replicates, dtype=float)
    for index in range(replicates):
        draws[index] = np.median(rng.choice(values, size=len(values), replace=True))
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(np.median(values)), float(low), float(high)


def style_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#c2c2c2")
    axis.grid(True, color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)


def save(figure, name):
    figure.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    figure.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def orientation_figure(predictions):
    people = sorted(predictions.person.unique())
    aliases = {person: f"P{i + 1}" for i, person in enumerate(people)}
    rows = []
    for (person, true_view), frame in predictions.groupby(["person", "true_view"]):
        median, low, high = clustered_median_interval(frame)
        rows.append({"person": person, "true_view": true_view,
                     "median_estimate": median, "ci95_low": low,
                     "ci95_high": high})
    summary = pd.DataFrame(rows)
    summary.to_csv(TABLES / "figure1_orientation.csv", index=False)
    fig, axes = plt.subplots(1, 5, figsize=(12, 2.7), sharex=True, sharey=True)
    for axis, person in zip(axes, people):
        frame = summary[summary.person == person]
        axis.fill_between(frame.true_view, frame.ci95_low, frame.ci95_high,
                          color=BLUE, alpha=.12)
        axis.plot(frame.true_view, frame.median_estimate, color=BLUE, linewidth=2)
        axis.plot([-90, 90], [-90, 90], color=MUTED, linestyle="--", linewidth=1.2)
        axis.set_title(aliases[person], fontsize=9)
        style_axis(axis)
    axes[0].set_ylabel("Estimated torso view (°)")
    fig.supxlabel("Nominal camera-relative view (°)", y=.02)
    fig.tight_layout(rect=(0, .05, 1, 1))
    save(fig, "fig1_orientation")


def heatmap_figure(predictions):
    frame = predictions[predictions.method == "Estimated-view-3D"].copy()
    rows = []
    for (task, angle), group in frame.groupby(["task", "true_view"]):
        score = average_precision_score(group.y_true, group.probability) if group.y_true.sum() else np.nan
        rows.append({"task": task, "true_view": angle, "average_precision": score})
    data = pd.DataFrame(rows)
    data.to_csv(TABLES / "figure2_view_error_heatmap.csv", index=False)
    pivot = data.pivot(index="task", columns="true_view", values="average_precision").sort_index()
    fig, axis = plt.subplots(figsize=(12, 5.8))
    image = axis.imshow(pivot, aspect="auto", vmin=0, vmax=1, cmap="Blues")
    axis.set_xticks(range(len(pivot.columns)), [f"{x:g}" for x in pivot.columns], rotation=45)
    labels = [f"{x.split(':', 1)[0].upper()} · {x.split(':', 1)[1]}" for x in pivot.index]
    axis.set_yticks(range(len(pivot.index)), labels, fontsize=8)
    axis.set_xlabel("Nominal camera-relative view (°)")
    axis.set_ylabel("Error type")
    for row in range(len(pivot.index)):
        for column in range(len(pivot.columns)):
            value = pivot.iloc[row, column]
            if np.isfinite(value):
                text_color = "white" if value >= 0.58 else INK
                axis.text(column, row, f"{value:.2f}", ha="center", va="center",
                          fontsize=6.5, color=text_color)
    colorbar = fig.colorbar(image, ax=axis, pad=.01)
    colorbar.set_label("Average precision")
    fig.tight_layout()
    save(fig, "fig2_view_error_heatmap")


def risk_coverage_figure():
    data = pd.read_csv(TABLES / "risk_coverage.csv")
    summary = data.groupby(["gate", "target_coverage"], as_index=False).agg(
        risk=("risk", "mean"), actual_coverage=("actual_coverage", "mean"))
    summary.to_csv(TABLES / "figure3_risk_coverage.csv", index=False)
    fig, axis = plt.subplots(figsize=(5.8, 4.2))
    for gate, frame in summary.groupby("gate"):
        color, line, marker = GATE_STYLES[gate]
        frame = frame.sort_values("actual_coverage")
        axis.plot(frame.actual_coverage, frame.risk, color=color, linestyle=line,
                  marker=marker, linewidth=2, markersize=5, label=gate.title())
        left = frame.iloc[0]
        offsets = {"confidence": 0.0000, "view": -0.0005,
                   "quality": 0.0008, "combined": 0.0018}
        axis.text(left.actual_coverage + .008, left.risk + offsets[gate], gate.title(),
                  ha="left", va="center", fontsize=8, color=INK)
    axis.set_xlabel("Coverage")
    axis.set_ylabel("Selective risk (1 − balanced accuracy)")
    axis.set_title("Mean across 5 held-out participants × 15 tasks", fontsize=9)
    axis.set_xlim(.55, 1.02)
    axis.legend(frameon=False, ncol=2, loc="upper left")
    style_axis(axis)
    fig.tight_layout()
    save(fig, "fig3_risk_coverage")


def calibration_figure(predictions):
    methods = ["Fixed-2D", "Fixed-3D", "Estimated-view-3D", "Oracle-view"]
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharex=True, sharey=True)
    for axis, exercise in zip(axes, [1, 6, 7]):
        subset = predictions[predictions.exercise_id == exercise]
        for method in methods:
            frame = subset[subset.method == method]
            observed, predicted = calibration_curve(
                frame.y_true, frame.probability, n_bins=10, strategy="quantile")
            rows.extend({"exercise": exercise, "method": method,
                         "predicted": x, "observed": y}
                        for x, y in zip(predicted, observed))
            axis.plot(predicted, observed, color=METHOD_COLORS[method],
                      linewidth=2, marker="o", markersize=3, label=method)
        axis.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1)
        axis.set_title({1: "Arm abduction", 6: "Squat", 7: "Shoulder extension"}[exercise])
        axis.text(.02, .98, "Pooled participants and error types",
                  transform=axis.transAxes, va="top", fontsize=6.5, color=MUTED)
        style_axis(axis)
    axes[0].set_ylabel("Observed error frequency")
    axes[1].set_xlabel("Predicted probability")
    axes[-1].legend(frameon=False, fontsize=7)
    pd.DataFrame(rows).to_csv(TABLES / "figure4_calibration.csv", index=False)
    fig.tight_layout()
    save(fig, "fig4_calibration")


def participant_figure():
    data = pd.read_csv(TABLES / "metrics_person.csv")
    pivot = data.pivot(index="person", columns="method", values="macro_ap")
    plot_data = pivot.reset_index()
    plot_data.to_csv(TABLES / "figure5_participant_results.csv", index=False)
    fig, axis = plt.subplots(figsize=(6.2, 3.8))
    y = np.arange(len(pivot))
    for index, (person, row) in enumerate(pivot.iterrows()):
        axis.plot([row["Fixed-2D"], row["Estimated-view-3D"]], [index, index],
                  color="#c2c2c2", linewidth=2, zorder=1)
    axis.scatter(pivot["Fixed-2D"], y, color=MUTED, s=45, label="Fixed-2D", zorder=2)
    axis.scatter(pivot["Estimated-view-3D"], y, color=BLUE, s=45,
                 label="Estimated-view-3D", zorder=3)
    aliases = {person: f"P{i + 1}" for i, person in enumerate(sorted(pivot.index))}
    axis.set_yticks(y, [aliases[person] for person in pivot.index])
    axis.set_xlabel("Macro average precision")
    axis.set_ylabel("Held-out participant")
    axis.legend(frameon=False)
    style_axis(axis)
    fig.tight_layout()
    save(fig, "fig5_participant_results")


def main():
    ensure_output_dirs()
    predictions = pd.read_csv(TABLES / "outer_predictions.csv")
    orientation = pd.read_csv(TABLES / "orientation_predictions.csv")
    orientation_figure(orientation)
    heatmap_figure(predictions)
    risk_coverage_figure()
    calibration_figure(predictions)
    participant_figure()
    print(f"Generated figures in {FIGURES}")


if __name__ == "__main__":
    main()
