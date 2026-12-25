from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .paths import TABLES, ensure_output_dirs


def task_ap(frame):
    if frame.y_true.sum() == 0:
        return np.nan
    return float(average_precision_score(frame.y_true, frame.probability))


def summarize(predictions, dimensions, filename):
    detail = predictions.groupby(dimensions + ["person", "method", "task"]).apply(
        task_ap, include_groups=False).rename("average_precision").reset_index()
    summary = detail.groupby(dimensions + ["method"], as_index=False).agg(
        macro_ap=("average_precision", "mean"),
        participant_task_cells=("average_precision", "count"))
    detail.to_csv(TABLES / f"{filename}_detail.csv", index=False)
    summary.to_csv(TABLES / f"{filename}.csv", index=False)


def main():
    ensure_output_dirs()
    predictions = pd.read_csv(TABLES / "outer_predictions.csv")
    summarize(predictions, ["exercise_id"], "metrics_exercise")
    summarize(predictions, ["camera"], "metrics_camera")
    summarize(predictions, ["true_view"], "metrics_view_angle")
    summarize(predictions, ["exercise_id", "camera"],
              "metrics_exercise_camera")
    print("Generated exercise, camera, and view-angle stratified metrics")


if __name__ == "__main__":
    main()
