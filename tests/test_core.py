import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score

from viewcal.central_window_extract import central_half
from viewcal.features import (angle, axial_line_angle, circular_difference_deg,
                              kinematic_series_2d, orientation_3d,
                              resample_time_series, summarize)
from viewcal.labels import parse_labels
from viewcal.experiment import has_label
from viewcal.modeling import angle_design, classifier_design, select_balanced_threshold
from viewcal.publication_tables import reliability_metrics_table
from viewcal.selective import normalized_partial_aurc
from viewcal.statistics import (participant_bootstrap_gains,
                                weighted_ap_draws)
from viewcal.temporal_experiment import (calibrated_task_predictions,
                                         training_seed)
from viewcal.temporal_model import (standardization_parameters,
                                    standardize_sequences)
from viewcal.reliability_model import (fit_reliability_gate, gate_target,
                                       nearest_angle_distance,
                                       predict_reliability_gate,
                                       support_weight)
from viewcal.reliability_experiment import (gate_training_source_plan,
                                            pair_held_out_plan)
from viewcal.reliability_evaluate import (parse_args as parse_reliability_args,
                                          validate_predictions,
                                          validate_training_audit)
from viewcal.sector_experiment import assert_preserved_summary


def synthetic_training_audit():
    people = ["p1", "p2", "p3", "p4"]
    common = {
        "parameters": 10, "train_observations": 20,
        "predicted_observations": 10, "initial_total_loss": 2.0,
        "final_total_loss": 1.0, "final_fixed_bce": 0.5,
        "final_residual_bce": 0.4, "final_consistency": 0.01,
        "final_residual_l1": 0.1,
    }
    rows = []
    seed = 1
    for held in people:
        rows.append({
            "outer_person": "test", "exercise_id": 1,
            "stage": "inner_oof", "excluded_people": held,
            "trained_people": "|".join(p for p in people if p != held),
            "predicted_people": held, "seed": seed, **common,
        })
        seed += 1
    for plan in pair_held_out_plan(people):
        excluded = "|".join(plan["excluded"])
        rows.append({
            "outer_person": "test", "exercise_id": 1,
            "stage": "pair_held_oof", "excluded_people": excluded,
            "trained_people": "|".join(plan["trained"]),
            "predicted_people": excluded, "seed": seed, **common,
        })
        seed += 1
    rows.append({
        "outer_person": "test", "exercise_id": 1,
        "stage": "outer_final", "excluded_people": "test",
        "trained_people": "|".join(people), "predicted_people": "test",
        "seed": seed, **common,
    })
    return pd.DataFrame(rows)


class CoreTests(unittest.TestCase):
    def test_right_angle(self):
        a = np.array([[1.0, 0.0]])
        b = np.array([[0.0, 0.0]])
        c = np.array([[0.0, 1.0]])
        self.assertAlmostEqual(float(angle(a, b, c)[0]), 90.0, places=6)

    def test_summary_range(self):
        result = summarize(np.arange(10.0), "x")
        self.assertGreater(result["x_range"], 0)
        self.assertEqual(result["x_median"], 4.5)

    def test_multilabel_parser(self):
        row = pd.Series({"error_description": "A", "additional_errors": "B,C"})
        self.assertEqual(parse_labels(row), {"A", "B", "C"})
        encoded = pd.Series(["A|B", "C", ""])
        self.assertTrue(np.array_equal(has_label(encoded, "B"), [1, 0, 0]))

    def test_central_half_boundaries(self):
        even = np.arange(8)
        odd = np.arange(7)
        single = np.arange(1)
        self.assertTrue(np.array_equal(central_half(even), [2, 3, 4, 5]))
        self.assertTrue(np.array_equal(central_half(odd), [1, 2, 3, 4, 5]))
        self.assertTrue(np.array_equal(central_half(single), [0]))

    def test_angle_design_is_finite(self):
        result = angle_design(np.array([-90.0, 0.0, 90.0]))
        self.assertEqual(result.shape, (3, 2))
        self.assertTrue(np.isfinite(result).all())

    def test_classifier_interactions(self):
        x = np.ones((4, 3))
        result = classifier_design(x, np.zeros(4))
        self.assertEqual(result.shape, (4, 11))

    def test_balanced_threshold_handles_imbalance(self):
        y = np.array([0, 0, 0, 1, 1])
        probability = np.array([0.05, 0.10, 0.20, 0.25, 0.30])
        threshold = select_balanced_threshold(y, probability)
        prediction = (probability >= threshold).astype(int)
        self.assertTrue(np.array_equal(prediction, y))

    def test_vectorized_weighted_ap_matches_sklearn(self):
        y = np.array([1, 0, 1, 0, 1])
        probability = np.array([0.8, 0.8, 0.4, 0.2, 0.2])
        weights = np.array([[1, 2, 0, 1, 3], [2, 0, 1, 2, 1]], dtype=float)
        result = weighted_ap_draws(y, probability, weights)
        expected = np.array([
            average_precision_score(y, probability, sample_weight=row)
            for row in weights
        ])
        self.assertTrue(np.allclose(result, expected))

    def test_normalized_partial_aurc_uses_observed_span(self):
        area, minimum, maximum = normalized_partial_aurc(
            np.array([1.0, 0.8, 0.6]), np.array([0.4, 0.3, 0.2]))
        self.assertAlmostEqual(area, 0.3, places=6)
        self.assertAlmostEqual(minimum, 0.6, places=6)
        self.assertAlmostEqual(maximum, 1.0, places=6)

    def test_axial_angle_has_no_wrap_discontinuity(self):
        vectors = np.array([[-1.0, 0.01], [-1.0, -0.01]])
        angles = axial_line_angle(vectors)
        self.assertLess(np.ptp(angles), 2.0)

    def test_signed_orientation_preserves_negative_profile_boundary(self):
        pose = np.zeros((5, 33, 4), dtype=float)
        theta = np.radians(-91.0)
        lateral = np.array([-np.cos(theta), 0.0, -np.sin(theta)])
        pose[:, 12, :3] = lateral
        pose[:, 24, :3] = lateral
        estimate, spread = orientation_3d(pose)
        self.assertAlmostEqual(estimate, -91.0, places=6)
        self.assertAlmostEqual(spread, 0.0, places=6)

    def test_circular_difference_at_180_boundary(self):
        difference = circular_difference_deg(np.array([-179.0, 179.0]), 179.0)
        self.assertTrue(np.array_equal(difference, [2.0, 0.0]))

    def test_kinematic_series_2d_shape_and_names(self):
        pose = np.zeros((3, 33, 4), dtype=float)
        pose[:, :, 3] = 1.0
        pose[:, 11, :2] = [-0.5, 0.0]
        pose[:, 12, :2] = [0.5, 0.0]
        pose[:, 23, :2] = [-0.4, 1.0]
        pose[:, 24, :2] = [0.4, 1.0]
        values, names = kinematic_series_2d(pose)
        self.assertEqual(values.shape, (3, 20))
        self.assertEqual(len(names), 20)
        self.assertIn("right_elbow", names)
        self.assertIn("min_visibility", names)
        self.assertTrue(np.isfinite(values).all())

    def test_resample_time_series_preserves_endpoints(self):
        values = np.column_stack([np.arange(4.0), np.arange(4.0) ** 2])
        result = resample_time_series(values, length=7)
        self.assertEqual(result.shape, (7, 2))
        self.assertTrue(np.allclose(result[0], values[0]))
        self.assertTrue(np.allclose(result[-1], values[-1]))

    def test_resample_time_series_repairs_missing_and_single_frame(self):
        values = np.array([[1.0, np.nan], [np.nan, np.nan], [3.0, np.nan]])
        result = resample_time_series(values, length=5)
        self.assertTrue(np.isfinite(result).all())
        self.assertAlmostEqual(result[2, 0], 2.0)
        repeated = resample_time_series(np.array([[2.0, 4.0]]), length=4)
        self.assertTrue(np.array_equal(repeated, np.tile([2.0, 4.0], (4, 1))))

    def test_resample_time_series_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            resample_time_series(np.array([]), length=64)
        with self.assertRaises(ValueError):
            resample_time_series(np.ones((2, 3)), length=1)

    def test_temporal_standardization_uses_supplied_training_rows(self):
        train = np.array([
            [[0.0, 2.0], [2.0, 4.0]],
            [[4.0, 6.0], [6.0, 8.0]],
        ], dtype=np.float32)
        held_out = np.full((1, 2, 2), 1000.0, dtype=np.float32)
        mean, scale = standardization_parameters(train)
        transformed_train = standardize_sequences(train, mean, scale)
        transformed_test = standardize_sequences(held_out, mean, scale)
        self.assertTrue(np.allclose(transformed_train.mean(axis=(0, 1)), 0.0))
        self.assertTrue((transformed_test > 100.0).all())

    def test_temporal_training_seed_is_deterministic_and_fold_specific(self):
        first = training_seed(20261225, 1, 2, 1, 3)
        repeated = training_seed(20261225, 1, 2, 1, 3)
        other_fold = training_seed(20261225, 1, 2, 1, 4)
        self.assertEqual(first, repeated)
        self.assertNotEqual(first, other_fold)

    def test_temporal_calibration_returns_frozen_task_thresholds(self):
        y = np.array([
            [0, 1], [0, 0], [1, 1], [1, 0],
            [0, 1], [1, 0], [0, 0], [1, 1],
        ], dtype=np.float32)
        oof = np.array([
            [0.1, 0.8], [0.2, 0.3], [0.8, 0.7], [0.7, 0.2],
            [0.3, 0.9], [0.9, 0.1], [0.4, 0.4], [0.6, 0.6],
        ])
        test = np.array([[0.25, 0.75], [0.75, 0.25]])
        probability, thresholds = calibrated_task_predictions(y, oof, test)
        self.assertEqual(probability.shape, (2, 2))
        self.assertEqual(thresholds.shape, (2,))
        self.assertTrue(np.isfinite(probability).all())
        self.assertTrue(np.all((thresholds >= 0.0) & (thresholds <= 1.0)))

    def test_bootstrap_accepts_temporal_method_names(self):
        records = []
        labels = [0, 1, 0, 1]
        probabilities = {
            "Temporal-Fixed-2D": [0.2, 0.7, 0.3, 0.8],
            "Temporal-Estimated-view-3D": [0.1, 0.9, 0.2, 0.95],
        }
        for method, scores in probabilities.items():
            for index, (label, score) in enumerate(zip(labels, scores)):
                records.append({
                    "physical_id": f"r{index}", "task": "ex1:error",
                    "method": method, "y_true": label,
                    "probability": score,
                })
        frame = pd.DataFrame(records)
        gains = participant_bootstrap_gains(
            frame, np.random.default_rng(7), 10,
            "Temporal-Fixed-2D", "Temporal-Estimated-view-3D")
        self.assertEqual(gains.shape, (10,))
        self.assertTrue(np.isfinite(gains).all())

    def test_nearest_angle_distance_is_circular(self):
        distance = nearest_angle_distance(
            np.array([-179.0, 20.0]), np.array([179.0, 0.0]))
        self.assertTrue(np.allclose(distance, [2.0, 20.0]))

    def test_support_weight_matches_frozen_formula(self):
        result = support_weight(np.array([0.0, 15.0, 30.0]), 15.0)
        self.assertTrue(np.allclose(result, [1.0, np.exp(-1.0), np.exp(-4.0)]))
        self.assertTrue(np.all(np.diff(result) < 0))

    def test_gate_target_selects_lower_log_loss_expert(self):
        target = gate_target(
            np.array([1, 0]), np.array([0.6, 0.4]),
            np.array([0.9, 0.8]))
        self.assertTrue(np.array_equal(target, [1, 0]))

    def test_single_class_gate_returns_constant_probability(self):
        design = np.arange(12, dtype=float).reshape(4, 3)
        gate = fit_reliability_gate(design, np.ones(4, dtype=int))
        probability = predict_reliability_gate(gate, design[:2])
        self.assertTrue(np.array_equal(probability, [1.0, 1.0]))

    def test_pair_held_plan_covers_each_pair_once(self):
        people = ["p4", "p2", "p1", "p3"]
        plans = pair_held_out_plan(people)
        excluded = [plan["excluded"] for plan in plans]
        self.assertEqual(len(plans), 6)
        self.assertEqual(len(set(excluded)), 6)
        self.assertEqual(set(excluded), {
            ("p1", "p2"), ("p1", "p3"), ("p1", "p4"),
            ("p2", "p3"), ("p2", "p4"), ("p3", "p4"),
        })
        for plan in plans:
            self.assertTrue(set(plan["excluded"]).isdisjoint(plan["trained"]))
            self.assertEqual(
                set(plan["excluded"]) | set(plan["trained"]), set(people))

    def test_gate_dependency_graph_excludes_validation_participant(self):
        people = ["p1", "p2", "p3", "p4"]
        for gate_held in people:
            plans = gate_training_source_plan(people, gate_held)
            self.assertEqual(
                {plan["predicted"] for plan in plans},
                set(people) - {gate_held})
            for plan in plans:
                self.assertIn(gate_held, plan["excluded"])
                self.assertIn(plan["predicted"], plan["excluded"])
                self.assertNotIn(gate_held, plan["trained"])
                self.assertNotIn(plan["predicted"], plan["trained"])
                self.assertEqual(
                    set(plan["excluded"]) | set(plan["trained"]), set(people))
    def test_reliability_validation_rejects_missing_observation(self):
        rows = []
        for method in ("reference", "candidate"):
            for camera in (1, 2):
                rows.append({
                    "physical_id": "r1", "camera": camera,
                    "task": "ex1:error", "method": method,
                    "y_true": 1, "probability": 0.8,
                    "raw_probability": 0.7, "threshold": 0.5,
                })
        frame = pd.DataFrame(rows)
        frame = frame[~((frame.method == "candidate") & (frame.camera == 2))]
        with self.assertRaisesRegex(ValueError, "Observation coverage differs"):
            validate_predictions(frame, ("reference", "candidate"))

    def test_reliability_validation_rejects_label_mismatch(self):
        rows = []
        for method, label in (("reference", 1), ("candidate", 0)):
            rows.append({
                "physical_id": "r1", "camera": 1,
                "task": "ex1:error", "method": method,
                "y_true": label, "probability": 0.8,
                "raw_probability": 0.7, "threshold": 0.5,
            })
        frame = pd.DataFrame(rows)
        with self.assertRaisesRegex(ValueError, "Observation labels differ"):
            validate_predictions(frame, ("reference", "candidate"))

    def test_reliability_validation_rejects_wrong_participant_count(self):
        frame = pd.DataFrame([{
            "physical_id": "r1", "person": "p1", "camera": 1,
            "task": "ex1:error", "method": "reference", "y_true": 1,
            "probability": 0.8, "raw_probability": 0.7,
            "threshold": 0.5,
        }])
        with self.assertRaisesRegex(ValueError, "Expected 5 participants"):
            validate_predictions(
                frame, ("reference",), expected_people=5)

    def test_reliability_validation_rejects_wrong_task_count(self):
        frame = pd.DataFrame([{
            "physical_id": "r1", "person": "p1", "camera": 1,
            "task": "ex1:error", "method": "reference", "y_true": 1,
            "probability": 0.8, "raw_probability": 0.7,
            "threshold": 0.5,
        }])
        with self.assertRaisesRegex(ValueError, "Expected 15 tasks"):
            validate_predictions(frame, ("reference",), expected_tasks=15)
    def test_sector_summary_guard_accepts_reordered_equal_rows(self):
        original = pd.DataFrame({
            "person": ["p1", "p2"],
            "method": ["fixed", "fixed"],
            "average_precision": [0.2, 0.3],
        })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.csv"
            original.to_csv(path, index=False)
            assert_preserved_summary(
                path, original.iloc[::-1].reset_index(drop=True),
                ["person", "method"])

    def test_sector_summary_guard_rejects_changed_value(self):
        original = pd.DataFrame({
            "person": ["p1", "p2"],
            "method": ["fixed", "fixed"],
            "average_precision": [0.2, 0.3],
        })
        changed = original.copy()
        changed.loc[0, "average_precision"] = 0.25
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.csv"
            original.to_csv(path, index=False)
            with self.assertRaises(AssertionError):
                assert_preserved_summary(
                    path, changed, ["person", "method"])
    def test_reliability_publication_table_is_reproducible(self):
        methods = [
            "Paired-view-TCN", "Residual-view-TCN",
            "Reliability-gated-TCN",
        ]
        rows = []
        for method_index, method in enumerate(methods):
            for person_index in range(5):
                value = float(method_index + person_index)
                rows.append({
                    "person": f"p{person_index}", "method": method,
                    "macro_ap": value,
                    "macro_balanced_accuracy": value + 0.1,
                    "macro_sensitivity": value + 0.2,
                    "macro_specificity": value + 0.3,
                    "macro_auroc": value + 0.4,
                    "mean_brier": value + 0.5,
                    "mean_ece": value + 0.6,
                })
        result = reliability_metrics_table(pd.DataFrame(rows))
        self.assertEqual(result.method.tolist(), methods)
        self.assertTrue(np.allclose(result.macro_ap_mean, [2.0, 3.0, 4.0]))
        self.assertTrue(np.allclose(
            result.macro_ap_sd, np.repeat(np.std(np.arange(5), ddof=1), 3)))

    def test_reliability_publication_table_requires_five_people(self):
        frame = pd.DataFrame({
            "method": ["Paired-view-TCN"], "macro_ap": [0.5],
        })
        with self.assertRaisesRegex(ValueError, "Expected five participant rows"):
            reliability_metrics_table(frame)

    def test_reliability_cli_defaults_to_main_analysis(self):
        from unittest.mock import patch
        with patch("sys.argv", ["reliability_evaluate"]):
            arguments = parse_reliability_args()
        self.assertFalse(arguments.sector)

    def test_reliability_cli_selects_sector_analysis(self):
        from unittest.mock import patch
        with patch("sys.argv", ["reliability_evaluate", "--sector"]):
            arguments = parse_reliability_args()
        self.assertTrue(arguments.sector)

    def test_training_audit_accepts_complete_nested_dependency(self):
        audit = synthetic_training_audit()
        validate_training_audit(
            audit, expected_outer_people=1, expected_exercises=1)

    def test_training_audit_rejects_pair_dependency_contamination(self):
        audit = synthetic_training_audit()
        row = audit.index[audit.stage == "pair_held_oof"][0]
        audit.loc[row, "trained_people"] += "|p1"
        with self.assertRaisesRegex(ValueError, "pair-held audit dependency"):
            validate_training_audit(
                audit, expected_outer_people=1, expected_exercises=1)


if __name__ == "__main__":
    unittest.main()
