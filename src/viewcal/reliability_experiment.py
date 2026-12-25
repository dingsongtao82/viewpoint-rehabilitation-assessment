from __future__ import annotations

import argparse
from itertools import combinations
import json
import time

import numpy as np
import pandas as pd

from .modeling import (apply_calibration, fit_platt_calibrator,
                       select_balanced_threshold)
from .paths import CONFIG, ERROR_TYPES, RESULTS, TABLES, ensure_output_dirs
from .reliability_model import (fit_reliability_gate, gate_design, gate_target,
                                nearest_angle_distance, parameter_count,
                                predict_reliability_gate,
                                predict_residual_tcn, support_weight,
                                train_residual_tcn)
from .temporal_experiment import (load_temporal_data, task_targets,
                                  training_seed)
from .temporal_model import (standardization_parameters,
                             standardize_sequences)

METHODS = (
    "Paired-view-TCN",
    "Residual-view-TCN",
    "Reliability-gated-TCN",
)


def group_codes(frame):
    codes, _ = pd.factorize(frame.physical_id, sort=True)
    return codes.astype(np.int64)


def base_gate_features(frame, sequences, distance):
    radians = np.radians(frame.angle3d.to_numpy(dtype=float))
    visibility = np.median(sequences[:, :, -1], axis=1)
    return np.column_stack([
        np.sin(radians), np.cos(radians),
        frame.angle3d_spread.to_numpy(dtype=float),
        visibility, np.asarray(distance, dtype=float),
    ])


def fit_predict_experts(x, y, angles, frame, train_mask, predict_mask,
                        config, seed):
    mean, scale = standardization_parameters(x[train_mask])
    train_x = standardize_sequences(x[train_mask], mean, scale)
    predict_x = standardize_sequences(x[predict_mask], mean, scale)
    train_groups = group_codes(frame.loc[train_mask])
    model, history = train_residual_tcn(
        train_x, y[train_mask], angles[train_mask], train_groups,
        config, seed)
    fixed, residual, _, correction = predict_residual_tcn(
        model, predict_x, angles[predict_mask])
    distance = nearest_angle_distance(
        angles[predict_mask], angles[train_mask])
    audit = {
        "seed": seed,
        "epochs": int(config["temporal_epochs"]),
        "parameters": parameter_count(model),
        "train_observations": int(train_mask.sum()),
        "predicted_observations": int(predict_mask.sum()),
        "initial_total_loss": float(history[0, 0]),
        "final_total_loss": float(history[-1, 0]),
        "final_fixed_bce": float(history[-1, 1]),
        "final_residual_bce": float(history[-1, 2]),
        "final_consistency": float(history[-1, 3]),
        "final_residual_l1": float(history[-1, 4]),
        "mean_abs_predicted_correction": float(np.mean(np.abs(correction))),
    }
    return fixed, residual, distance, audit


def pair_held_out_plan(people):
    people = tuple(sorted(people))
    return [
        {
            "excluded": tuple(pair),
            "trained": tuple(person for person in people if person not in pair),
        }
        for pair in combinations(people, 2)
    ]


def gate_training_source_plan(people, gate_held):
    people = tuple(sorted(people))
    if gate_held not in people:
        raise ValueError(f"Unknown gate-held participant: {gate_held}")
    return [
        {
            "predicted": predicted,
            "excluded": tuple(sorted((gate_held, predicted))),
            "trained": tuple(
                person for person in people
                if person not in (gate_held, predicted)),
        }
        for predicted in people if predicted != gate_held
    ]


def cross_fitted_gate_weights(frame, sequences, y, fixed, residual, base,
                              distance, pair_predictions, scale_degrees):
    people = frame.person.to_numpy()
    unique_people = sorted(np.unique(people))
    weights = np.full_like(fixed, np.nan, dtype=float)
    for held in unique_people:
        train, valid = people != held, people == held
        nested_fixed = np.full_like(fixed, np.nan, dtype=float)
        nested_residual = np.full_like(residual, np.nan, dtype=float)
        nested_distance = np.full_like(distance, np.nan, dtype=float)
        for source_plan in gate_training_source_plan(unique_people, held):
            predicted_person = source_plan["predicted"]
            pair = source_plan["excluded"]
            if held in source_plan["trained"] or predicted_person in source_plan["trained"]:
                raise ValueError("Gate dependency plan contains a held participant")
            if pair not in pair_predictions:
                raise ValueError(f"Missing pair-held expert predictions for {pair}")
            source = pair_predictions[pair]
            rows = people == predicted_person
            nested_fixed[rows] = source["fixed"][rows]
            nested_residual[rows] = source["residual"][rows]
            nested_distance[rows] = source["distance"][rows]
        if not (np.isfinite(nested_fixed[train]).all() and
                np.isfinite(nested_residual[train]).all() and
                np.isfinite(nested_distance[train]).all()):
            raise ValueError(
                f"Incomplete pair-held gate-training predictions for {held}")
        nested_base = base_gate_features(frame, sequences, nested_distance)
        for column in range(y.shape[1]):
            train_design = gate_design(
                nested_base[train], nested_fixed[train, column],
                nested_residual[train, column])
            train_target = gate_target(
                y[train, column], nested_fixed[train, column],
                nested_residual[train, column])
            valid_design = gate_design(
                base[valid], fixed[valid, column], residual[valid, column])
            gate = fit_reliability_gate(train_design, train_target)
            learned = predict_reliability_gate(gate, valid_design)
            weights[valid, column] = learned * support_weight(
                distance[valid], scale_degrees)
    if not np.isfinite(weights).all():
        raise ValueError("Incomplete strictly participant-cross-fitted gate weights")
    return weights


def final_gate_weights(y, fixed, residual, base, test_fixed,
                       test_residual, test_base, test_distance,
                       scale_degrees):
    weights = []
    for column in range(y.shape[1]):
        train_design = gate_design(
            base, fixed[:, column], residual[:, column])
        test_design = gate_design(
            test_base, test_fixed[:, column], test_residual[:, column])
        target = gate_target(
            y[:, column], fixed[:, column], residual[:, column])
        gate = fit_reliability_gate(train_design, target)
        learned = predict_reliability_gate(gate, test_design)
        weights.append(learned * support_weight(
            test_distance, scale_degrees))
    return np.column_stack(weights)


def calibrate_tasks(y_train, oof_raw, test_raw):
    calibrated, thresholds = [], []
    for column in range(y_train.shape[1]):
        calibrator = fit_platt_calibrator(
            oof_raw[:, column], y_train[:, column])
        oof_probability = apply_calibration(
            calibrator, oof_raw[:, column])
        calibrated.append(apply_calibration(
            calibrator, test_raw[:, column]))
        thresholds.append(select_balanced_threshold(
            y_train[:, column], oof_probability))
    return np.column_stack(calibrated), np.asarray(thresholds)


def mixed_probability(fixed, residual, weight):
    return ((1.0 - weight) * np.asarray(fixed, dtype=float) +
            weight * np.asarray(residual, dtype=float))


def run_experiment(smoke=False, sector=False):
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
    expected_model_count = 0
    scale = float(config["gated_support_scale_degrees"])

    for outer_index, held_person in enumerate(outer_people):
        for exercise_index, exercise_id in enumerate(exercises):
            rows = np.flatnonzero(
                (index.exercise_id == exercise_id).to_numpy())
            frame = index.iloc[rows].reset_index(drop=True)
            x = np.asarray(sequences[rows], dtype=np.float32)
            angles = frame.angle3d.to_numpy(dtype=np.float32)
            tasks = task_table[
                task_table.exercise_id == exercise_id].reset_index(drop=True)
            y = task_targets(frame, tasks)
            participant_train = (frame.person != held_person).to_numpy()
            participant_test = ~participant_train
            if sector:
                outer_train = participant_train & (
                    np.abs(frame.true_view.to_numpy(float)) <= 45.0)
                outer_test = participant_test & (
                    np.abs(frame.true_view.to_numpy(float)) >= 60.0)
            else:
                outer_train, outer_test = participant_train, participant_test
            train_people = sorted(
                frame.loc[outer_train, "person"].unique())
            pair_plans = pair_held_out_plan(train_people)
            expected_model_count += len(train_people) + len(pair_plans) + 1
            train_positions = np.flatnonzero(outer_train)
            oof_fixed = np.full(
                (outer_train.sum(), len(tasks)), np.nan, dtype=float)
            oof_residual = np.full_like(oof_fixed, np.nan)
            oof_distance = np.full(outer_train.sum(), np.nan, dtype=float)

            for inner_index, inner_person in enumerate(train_people):
                inner_train = outer_train & (
                    frame.person != inner_person).to_numpy()
                inner_valid = outer_train & (
                    frame.person == inner_person).to_numpy()
                seed = training_seed(
                    int(config["seed"]), outer_index,
                    exercise_index, 3, inner_index)
                started = time.perf_counter()
                fixed, residual, distance, audit = fit_predict_experts(
                    x, y, angles, frame, inner_train, inner_valid,
                    config, seed)
                valid_global = np.flatnonzero(inner_valid)
                valid_local = np.searchsorted(
                    train_positions, valid_global)
                oof_fixed[valid_local] = fixed
                oof_residual[valid_local] = residual
                oof_distance[valid_local] = distance
                audit_rows.append({
                    "outer_person": held_person,
                    "exercise_id": exercise_id,
                    "stage": "inner_oof",
                    "inner_person": inner_person,
                    "excluded_people": str(inner_person),
                    "trained_people": "|".join(
                        str(person) for person in train_people
                        if person != inner_person),
                    "predicted_people": str(inner_person),
                    "sector_test": bool(sector),
                    "elapsed_seconds": time.perf_counter() - started,
                    **audit,
                })

            if not (np.isfinite(oof_fixed).all() and
                    np.isfinite(oof_residual).all() and
                    np.isfinite(oof_distance).all()):
                raise ValueError("Incomplete expert OOF predictions")
            training_frame = frame.loc[outer_train].reset_index(drop=True)
            training_x = x[outer_train]
            y_train = y[outer_train]
            pair_predictions = {}
            for pair_index, plan in enumerate(pair_plans):
                excluded = plan["excluded"]
                pair_train = outer_train & (
                    ~frame.person.isin(excluded).to_numpy())
                pair_valid = outer_train & frame.person.isin(excluded).to_numpy()
                seed = training_seed(
                    int(config["seed"]), outer_index, exercise_index, 3,
                    len(train_people) + pair_index)
                started = time.perf_counter()
                fixed, residual, distance, audit = fit_predict_experts(
                    x, y, angles, frame, pair_train, pair_valid,
                    config, seed)
                valid_global = np.flatnonzero(pair_valid)
                valid_local = np.searchsorted(train_positions, valid_global)
                pair_fixed = np.full_like(oof_fixed, np.nan)
                pair_residual = np.full_like(oof_residual, np.nan)
                pair_distance = np.full_like(oof_distance, np.nan)
                pair_fixed[valid_local] = fixed
                pair_residual[valid_local] = residual
                pair_distance[valid_local] = distance
                pair_predictions[excluded] = {
                    "fixed": pair_fixed,
                    "residual": pair_residual,
                    "distance": pair_distance,
                }
                audit_rows.append({
                    "outer_person": held_person,
                    "exercise_id": exercise_id,
                    "stage": "pair_held_oof",
                    "inner_person": "",
                    "excluded_people": "|".join(map(str, excluded)),
                    "trained_people": "|".join(map(str, plan["trained"])),
                    "predicted_people": "|".join(map(str, excluded)),
                    "sector_test": bool(sector),
                    "elapsed_seconds": time.perf_counter() - started,
                    **audit,
                })

            training_base = base_gate_features(
                training_frame, training_x, oof_distance)
            gate_oof = cross_fitted_gate_weights(
                training_frame, training_x, y_train, oof_fixed, oof_residual,
                training_base, oof_distance, pair_predictions, scale)
            gated_oof = mixed_probability(
                oof_fixed, oof_residual, gate_oof)

            final_seed = training_seed(
                int(config["seed"]), outer_index,
                exercise_index, 3,
                len(train_people) + len(pair_predictions))
            started = time.perf_counter()
            test_fixed, test_residual, test_distance, audit = (
                fit_predict_experts(
                    x, y, angles, frame, outer_train, outer_test,
                    config, final_seed))
            audit_rows.append({
                "outer_person": held_person,
                "exercise_id": exercise_id,
                "stage": "outer_final",
                "inner_person": "",
                "excluded_people": str(held_person),
                "trained_people": "|".join(map(str, train_people)),
                "predicted_people": str(held_person),
                "sector_test": bool(sector),
                "elapsed_seconds": time.perf_counter() - started,
                **audit,
            })
            test_frame = frame.loc[outer_test].reset_index(drop=True)
            test_x = x[outer_test]
            test_base = base_gate_features(
                test_frame, test_x, test_distance)
            test_gate = final_gate_weights(
                y_train, oof_fixed, oof_residual, training_base,
                test_fixed, test_residual, test_base, test_distance,
                scale)
            test_gated = mixed_probability(
                test_fixed, test_residual, test_gate)
            raw_methods = {
                "Paired-view-TCN": (oof_fixed, test_fixed),
                "Residual-view-TCN": (oof_residual, test_residual),
                "Reliability-gated-TCN": (gated_oof, test_gated),
            }
            metadata = [
                "physical_id", "person", "exercise_id", "camera",
                "true_view", "angle3d", "angle3d_spread",
                "has_additional", "intended_label", "additional_labels",
            ]
            metadata = [column for column in metadata if column in test_frame]
            for method, (oof_raw, test_raw) in raw_methods.items():
                probability, thresholds = calibrate_tasks(
                    y_train, oof_raw, test_raw)
                for column, task in enumerate(tasks.itertuples(index=False)):
                    output = test_frame[metadata].copy()
                    output["outer_person"] = held_person
                    output["task"] = f"ex{task.exercise_id}:{task.error_code}"
                    output["error_code"] = task.error_code
                    output["method"] = method
                    output["y_true"] = y[outer_test, column].astype(int)
                    output["probability"] = probability[:, column]
                    output["raw_probability"] = test_raw[:, column]
                    output["threshold"] = thresholds[column]
                    output["prediction"] = (
                        probability[:, column] >= thresholds[column]).astype(int)
                    output["fixed_raw_probability"] = test_fixed[:, column]
                    output["residual_raw_probability"] = test_residual[:, column]
                    output["gate_weight"] = test_gate[:, column]
                    output["support_distance"] = test_distance
                    prediction_rows.append(output)

    predictions = pd.concat(prediction_rows, ignore_index=True)
    audit = pd.DataFrame(audit_rows)
    if smoke:
        prefix = "reliability_smoke"
    elif sector:
        prefix = "reliability_sector"
    else:
        prefix = "reliability"
    key = ["physical_id", "camera", "task", "method"]
    if predictions.duplicated(key).any():
        raise ValueError("Duplicate reliability prediction keys")
    numeric_columns = [
        "probability", "raw_probability", "threshold",
        "fixed_raw_probability", "residual_raw_probability",
        "gate_weight", "support_distance",
    ]
    numeric = predictions[numeric_columns].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Reliability predictions contain non-finite values")
    if not predictions.gate_weight.between(0.0, 1.0).all():
        raise ValueError("Gate weights fall outside [0, 1]")
    if len(audit) != expected_model_count:
        raise ValueError(
            f"Expected {expected_model_count} expert models, got {len(audit)}")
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
        "pair_held_oof_models": int((
            audit.stage == "pair_held_oof").sum()),
        "outer_final_models": int((audit.stage == "outer_final").sum()),
        "total_models": int(len(audit)),
        "elapsed_seconds": float(audit.elapsed_seconds.sum()),
        "epochs_per_model": int(config["temporal_epochs"]),
        "mean_gate_weight": float(predictions[
            predictions.method == "Reliability-gated-TCN"].gate_weight.mean()),
        "mean_support_distance": float(predictions[
            predictions.method == "Reliability-gated-TCN"].support_distance.mean()),
        "smoke_test": bool(smoke),
        "unseen_sector_test": bool(sector),
    }
    (RESULTS / f"{prefix}_experiment_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run reliability-gated residual viewpoint TCN experiments.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--smoke", action="store_true",
        help="Run one outer participant, one exercise, and two epochs.")
    mode.add_argument(
        "--sector", action="store_true",
        help="Train at |view| <=45 degrees and test at |view| >=60 degrees.")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run_experiment(smoke=arguments.smoke, sector=arguments.sector)
