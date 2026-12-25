import unittest

import numpy as np

from viewcal.temporal_model import (build_tcn, parameter_count, predict_tcn,
                                    train_tcn)
from viewcal.reliability_model import (build_residual_tcn,
                                       grouped_batches,
                                       predict_residual_tcn,
                                       train_residual_tcn,
                                       view_consistency_loss)

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed in this interpreter")
class TemporalTorchTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "temporal_channels": 4,
            "temporal_kernel_size": 3,
            "temporal_dilations": [1, 2],
            "temporal_dropout": 0.0,
            "temporal_learning_rate": 0.001,
            "temporal_weight_decay": 0.0,
            "temporal_batch_size": 4,
            "temporal_epochs": 2,
            "gated_consistency_weight": 0.1,
            "gated_residual_l1_weight": 0.01,
        }
        rng = np.random.default_rng(42)
        self.x = rng.normal(size=(8, 16, 3)).astype(np.float32)
        self.y = np.column_stack([
            np.arange(8) % 2,
            (np.arange(8) // 2) % 2,
        ]).astype(np.float32)
        self.angles = np.linspace(-90, 90, 8, dtype=np.float32)

    def test_fixed_and_conditioned_output_shapes(self):
        fixed = build_tcn(3, 2, 4, 3, [1, 2], 0.0, False)
        conditioned = build_tcn(3, 2, 4, 3, [1, 2], 0.0, True)
        values = torch.from_numpy(self.x[:3])
        angles = torch.from_numpy(self.angles[:3])
        self.assertEqual(tuple(fixed(values).shape), (3, 2))
        self.assertEqual(tuple(conditioned(values, angles).shape), (3, 2))
        self.assertGreater(parameter_count(conditioned), parameter_count(fixed))

    def test_conditioned_model_requires_angles(self):
        model = build_tcn(3, 2, 4, 3, [1, 2], 0.0, True)
        with self.assertRaises(ValueError):
            model(torch.from_numpy(self.x[:2]))

    def test_training_is_reproducible_for_same_seed(self):
        first, first_loss = train_tcn(
            self.x, self.y, self.config, 123, self.angles)
        second, second_loss = train_tcn(
            self.x, self.y, self.config, 123, self.angles)
        first_probability = predict_tcn(first, self.x, self.angles)
        second_probability = predict_tcn(second, self.x, self.angles)
        self.assertTrue(np.array_equal(first_loss, second_loss))
        self.assertTrue(np.array_equal(first_probability, second_probability))

    def test_residual_tcn_output_shapes(self):
        model = build_residual_tcn(3, 2, 4, 3, [1, 2], 0.0)
        fixed, residual, embedding, correction = model(
            torch.from_numpy(self.x[:3]),
            torch.from_numpy(self.angles[:3]))
        self.assertEqual(tuple(fixed.shape), (3, 2))
        self.assertEqual(tuple(residual.shape), (3, 2))
        self.assertEqual(tuple(embedding.shape), (3, 4))
        self.assertEqual(tuple(correction.shape), (3, 2))
        self.assertTrue(torch.allclose(residual, fixed + correction))

    def test_view_consistency_is_zero_for_identical_embeddings(self):
        embedding = torch.tensor([
            [1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        groups = torch.tensor([0, 0, 1, 1])
        loss = view_consistency_loss(embedding, groups, torch)
        self.assertAlmostEqual(float(loss), 0.0, places=7)

    def test_grouped_batches_keep_views_together(self):
        groups = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
        generator = torch.Generator().manual_seed(11)
        seen = {}
        for batch_index, batch in enumerate(
                grouped_batches(groups, 6, generator, torch)):
            for group in torch.unique(groups[batch]).tolist():
                self.assertNotIn(group, seen)
                seen[group] = batch_index
                expected = torch.nonzero(
                    groups == group, as_tuple=False).reshape(-1)
                actual = batch[groups[batch] == group]
                self.assertTrue(torch.equal(actual.sort().values,
                                            expected.sort().values))
        self.assertEqual(set(seen), {0, 1, 2, 3})

    def test_residual_training_is_reproducible(self):
        groups = np.repeat(np.arange(4), 2).astype(np.int64)
        first, first_history = train_residual_tcn(
            self.x, self.y, self.angles, groups, self.config, 321)
        second, second_history = train_residual_tcn(
            self.x, self.y, self.angles, groups, self.config, 321)
        first_fixed, first_residual, _, _ = predict_residual_tcn(
            first, self.x, self.angles)
        second_fixed, second_residual, _, _ = predict_residual_tcn(
            second, self.x, self.angles)
        self.assertTrue(np.array_equal(first_history, second_history))
        self.assertTrue(np.array_equal(first_fixed, second_fixed))
        self.assertTrue(np.array_equal(first_residual, second_residual))


if __name__ == "__main__":
    unittest.main()
