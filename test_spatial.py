"""Regression tests for geographic independence and reproducible inference."""
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from predict import load_model, predict
from spatial_cv import BANDS, regions, split
from terrain import tiles
from train import batch, evaluate, train


class SpatialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.parts = tiles()

    def test_each_band_is_tested_once_and_neighbors_never_train(self):
        tested = []
        for index in range(BANDS):
            roles = split(index)
            tested.extend(roles["test"])
            self.assertEqual(sorted(sum(roles.values(), [])), list(range(BANDS)))
            for training in roles["train"]:
                self.assertGreater(abs(training - index), 1)
        self.assertEqual(sorted(tested), list(range(BANDS)))

    def test_band_assembly_reproduces_original_splits(self):
        blocks = regions(self.parts)
        self.assertEqual(len(blocks), BANDS)
        for index, role in enumerate(["validation", "calibration", "test"], start=3):
            torch.testing.assert_close(blocks[index], self.parts[role])
        original = self.parts["train"].reshape(10, 6, 1, 32, 32)
        for i in range(3):
            expected = original[:, 2*i:2*i+2].reshape(-1, 1, 32, 32)
            torch.testing.assert_close(blocks[i], expected)

    def test_checkpoint_reproduces_published_scores(self):
        metrics = json.loads(Path(__file__).with_name("metrics.json").read_text())
        model = load_model()
        for geometry in ("holes", "strips"):
            sample = batch(self.parts["test"], 97, geometry == "strips")
            _, results = evaluate(model, sample)
            for method in ("harmonic", "network"):
                self.assertAlmostEqual(results[method]["mae"],
                                       metrics[geometry][method]["mae"], delta=0.01)

    def test_reject_unsupported_input(self):
        for value in (np.ones((32, 32), dtype=complex), np.full((32, 32), 1e100),
                      np.full((32, 32), "bad"), np.full((32, 32), -np.inf)):
            with self.assertRaises(ValueError):
                predict(value)

    def test_observed_only_tile_is_unchanged(self):
        data = self.parts["test"][0, 0].numpy()
        np.testing.assert_array_equal(predict(data), data)

    def test_training_smoke(self):
        torch.manual_seed(42)
        model, history, epoch = train({k: v[:4] for k, v in self.parts.items()}, 1)
        self.assertEqual(epoch, 1)
        self.assertTrue(np.isfinite(history).all())
        self.assertFalse(model.training)

    def test_published_table_matches_all_tile_pairs(self):
        import csv
        from spatial_cv import summary

        results = Path(__file__).with_name("results")
        rows = []
        with (results / "tiles.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                for field in ("row", "column", "band", "selected_epoch"):
                    row[field] = int(row[field])
                for field in ("network_m", "harmonic_m"):
                    row[field] = float(row[field])
                    self.assertTrue(np.isfinite(row[field]) and row[field] >= 0)
                self.assertEqual(row["column"] // 2, row["band"])
                self.assertIn(row["selected_epoch"], range(1, 46))
                rows.append(row)
        keys = [(r["row"], r["column"], r["geometry"]) for r in rows]
        expected = [(i, j, kind) for i in range(10) for j in range(12)
                    for kind in ("holes", "strips")]
        self.assertCountEqual(keys, expected)
        self.assertEqual(summary(rows), (results / "README.md").read_text())
