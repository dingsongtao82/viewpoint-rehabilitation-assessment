from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from .experiment import has_label
from .modeling import (apply_calibration, fit_platt_calibrator,
                       select_balanced_threshold)
from .paths import (CACHE, CONFIG, ERROR_TYPES, RESULTS, TABLES,
                    ensure_output_dirs)
from .temporal_model import (parameter_count, predict_tcn,
                             standardization_parameters,
                             standardize_sequences, train_tcn)

METHODS = {
    "Temporal-Fixed-2D": False,
    "Temporal-Estimated-view-3D": True,
}


def task_targets(frame: pd.DataFrame, tasks: pd.DataFrame) -> np.ndarray:
    return np.column_stack([
        has_label(frame.labels, task.error_code)
        for task in tasks.itertuples(index=False)
    ]).astype(np.float32)


def training_seed(base: int, outer_index: int, exercise_index: int,
                  method_index: int, inner_index: int) -> int:
    return int(base + 10000 * outer_index + 1000 * exercise_index +
               100 * method_index + inner_index)


def fit_predict(sequences, targets, angles, train_mask, predict_mask,
                config, seed):
    mean, scale = standardization_parameters(sequences[train_mask])
    train_x = standardize_sequences(sequences[train_mask], mean, scale)
    predict_x = standardize_sequences(sequences[predict_mask], mean, scale)
    train_angles = None if angles is None else angles[train_mask]
    predict_angles = None if angles is None else angles[predict_mask]
    model, losses = train_tcn(
        train_x, targets[train_mask], config, seed, train_angles)
    probability = predict_tcn(model, predict_x, predict_angles)
    return probability, {
        "seed": seed,
        "epochs": int(config["temporal_epochs"]),
        "initial_loss": float(losses[0]),
        "final_loss": float(losses[-1]),
        "parameters": parameter_count(model),
        "train_observations": int(train_mask.sum()),
        "predicted_observations": int(predict_mask.sum()),
    }


def load_temporal_data():
    sequences = np.load(
        CACHE / "temporal_sequences.npy", mmap_mode="r", allow_pickle=False)
    index = pd.read_csv(CACHE / "temporal_index.csv", keep_default_na=False)
    features = pd.read_csv(CACHE / "features.csv", keep_default_na=False)
    keys = ["physical_id", "person", "exercise_id", "camera"]
    if not index[keys].equals(features[keys]):
        raise ValueError("Temporal cache and primary feature cache are misaligned")
    metadata = [
        "angle3d", "angle3d_spread", "has_additional",
        "intended_label", "additional_labels",
    ]
    for column in metadata:
        if column in features:
            index[column] = features[column].to_numpy()
    if len(index) != len(sequences):
        raise ValueError("Temporal sequence count does not match its index")
    return sequences, index


def calibrated_task_predictions(y_train, oof_raw, test_raw):
    calibrated, thresholds = [], []
    for column in range(y_train.shape[1]):
        calibrator = fit_platt_calibrator(oof_raw[:, column], y_train[:, column])
        oof_probability = apply_calibration(calibrator, oof_raw[:, column])
        calibrated.append(apply_calibration(calibrator, test_raw[:, column]))
        thresholds.append(select_balanced_threshold(
            y_train[:, column], oof_probability))
    return np.column_stack(calibrated), np.asarray(thresholds)


def main(smoke=False):
    ensure_output_dirs()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if smoke:
        config = dict(config)
        config["temporal_epochs"] = 2
    sequences, index = load_temporal_data()
    task_table = pd.read_csv(ERROR_TYPES, sep=";")
    all_people = sorted(index.person.unique())
    outer_people = all_people[:1] if smoke else all_people
    exercises = sorted(task_table.exercise_id.unique())
    if smoke:
        exercises = exercises[:1]
    prediction_rows, audit_rows = [], []

    for outer_index, held_person in enumerate(outer_people):
        for exercise_index, exercise_id in enumerate(exercises):
            exercise_mask = (index.exercise_id == exercise_id).to_numpy()
            exercise_rows = np.flatnonzero(exercise_mask)
            frame = index.iloc[exercise_rows].reset_index(drop=True)
            x = np.asarray(sequences[exercise_rows], dtype=np.float32)
            tasks = task_table[task_table.exercise_id == exercise_id].reset_index(drop=True)
            y = task_targets(frame, tasks)
            outer_train = (frame.person != held_person).to_numpy()
            outer_test = ~outer_train
            train_people = sorted(frame.loc[outer_train, "person"].unique())

            for method_index, (method, conditioned) in enumerate(METHODS.items()):
                angles = frame.angle3d.to_numpy(dtype=np.float32) if conditioned else None
                oof_raw = np.full((outer_train.sum(), len(tasks)), np.nan, dtype=float)
                train_positions = np.flatnonzero(outer_train)
                for inner_index, inner_person in enumerate(train_people):
                    inner_train = outer_train & (frame.person != inner_person).to_numpy()
                    inner_valid = outer_train & (frame.person == inner_person).to_numpy()
                    seed = training_seed(
                        int(config["seed"]), outer_index, exercise_index,
                        method_index, inner_index)
                    started = time.perf_counter()
                    raw, audit = fit_predict(
                        x, y, angles, inner_train, inner_valid, config, seed)
                    valid_global = np.flatnonzero(inner_valid)
                    valid_local = np.searchsorted(train_positions, valid_global)
                    oof_raw[valid_local] = raw
                    audit_rows.append({
                        "outer_person": held_person,
                        "exercise_id": exercise_id,
                        "method": method,
                        "stage": "inner_oof",
                        "inner_person": inner_person,
                        "elapsed_seconds": time.perf_counter() - started,
                        **audit,
                    })
                if not np.isfinite(oof_raw).all():
                    raise ValueError(
                        "Incomplete participant-held-out temporal OOF predictions")

                final_seed = training_seed(
                    int(config["seed"]), outer_index, exercise_index,
                    method_index, len(train_people))
                started = time.perf_counter()
                test_raw, audit = fit_predict(
                    x, y, angles, outer_train, outer_test, config, final_seed)
                audit_rows.append({
                    "outer_person": held_person,
                    "exercise_id": exercise_id,
                    "method": method,
                    "stage": "outer_final",
                    "inner_person": "",
                    "elapsed_seconds": time.perf_counter() - started,
                    **audit,
                })
                probability, thresholds = calibrated_task_predictions(
                    y[outer_train], oof_raw, test_raw)
                test = frame.loc[outer_test].reset_index(drop=True)
                metadata = [
                    "physical_id", "person", "exercise_id", "camera",
                    "true_view", "angle3d", "angle3d_spread",
                    "has_additional", "intended_label", "additional_labels",
                ]
                metadata = [column for column in metadata if column in test]
                for task_column, task in enumerate(
                        tasks.itertuples(index=False)):
                    output = test[metadata].copy()
                    output["outer_person"] = held_person
                    output["task"] = (
                        f"ex{task.exercise_id}:{task.error_code}")
                    output["error_code"] = task.error_code
                    output["method"] = method
                    output["y_true"] = y[outer_test, task_column].astype(int)
                    output["probability"] = probability[:, task_column]
                    output["raw_probability"] = test_raw[:, task_column]
                    output["threshold"] = thresholds[task_column]
                    output["prediction"] = (
                        probability[:, task_column] >=
                        thresholds[task_column]).astype(int)
                    prediction_rows.append(output)

    predictions = pd.concat(prediction_rows, ignore_index=True)
    audit = pd.DataFrame(audit_rows)
    expected_rows = 0
    for person in outer_people:
        for exercise_id in exercises:
            observations = int((
                (index.person == person) &
                (index.exercise_id == exercise_id)).sum())
            task_count = int((
                task_table.exercise_id == exercise_id).sum())
            expected_rows += observations * task_count * len(METHODS)
    if len(predictions) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} temporal prediction rows, got "
            f"{len(predictions)}")
    prediction_key = ["physical_id", "camera", "task", "method"]
    if predictions.duplicated(prediction_key).any():
        raise ValueError("Duplicate temporal prediction keys")
    numeric = predictions[
        ["probability", "raw_probability", "threshold"]].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise ValueError("Temporal predictions contain non-finite values")
    prefix = "temporal_smoke" if smoke else "temporal"
    predictions.to_csv(TABLES / f"{prefix}_predictions.csv", index=False)
    audit.to_csv(TABLES / f"{prefix}_training_audit.csv", index=False)
    summary = {
        "prediction_rows": int(len(predictions)),
        "observations": int(predictions[
            ["physical_id", "camera"]].drop_duplicates().shape[0]),
        "tasks": int(predictions.task.nunique()),
        "methods": sorted(predictions.method.unique().tolist()),
        "participants": int(predictions.person.nunique()),
        "inner_oof_models": int((audit.stage == "inner_oof").sum()),
        "outer_final_models": int((audit.stage == "outer_final").sum()),
        "total_models": int(len(audit)),
        "elapsed_seconds": float(audit.elapsed_seconds.sum()),
        "epochs_per_model": int(config["temporal_epochs"]),
        "sequence_length": int(sequences.shape[1]),
        "signals": int(sequences.shape[2]),
    }
    expected_models = (
        len(outer_people) * len(exercises) * len(METHODS) * len(all_people))
    if summary["total_models"] != expected_models:
        raise ValueError(
            f"Expected {expected_models} temporal models, got "
            f"{summary['total_models']}")
    summary["smoke_test"] = bool(smoke)
    (RESULTS / f"{prefix}_experiment_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run nested participant-held-out temporal baselines.")
    parser.add_argument(
        "--smoke", action="store_true",
        help="Run one outer fold and one exercise for two epochs.")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    main(smoke=arguments.smoke)
