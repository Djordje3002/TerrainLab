import unittest
import numpy as np
import torch
from terrain import tiles, prepare, corrupt, objective, Repair, SPLITS
from predict import predict


class TerrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.y = tiles()['test'][:3]
        cls.m = corrupt(cls.y, 8)

    def test_disjoint_columns(self):
        cols = [i for start, stop in SPLITS.values() for i in range(start, stop)]
        self.assertEqual(sorted(cols), list(range(12)))

    def test_no_target_leakage(self):
        altered = self.y.masked_fill(self.m, float('nan'))
        for a, b in zip(prepare(self.y, self.m), prepare(altered, self.m)):
            torch.testing.assert_close(a, b)

    def test_data_consistency(self):
        observed = self.y.masked_fill(self.m, float('nan'))[0, 0].numpy()
        out = predict(observed)
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_array_equal(out[~np.isnan(observed)], observed[~np.isnan(observed)])

    def test_constant_boundary(self):
        _, base, _ = prepare(torch.ones_like(self.y)*42, self.m)
        self.assertTrue((base == 42).all())

    def test_bad_tiles(self):
        for arr in [np.full((32, 32), np.nan), np.ones((31, 32)), np.full((32, 32), np.inf)]:
            with self.assertRaises(ValueError):
                predict(arr)

    def test_gradient(self):
        net = Repair()
        x, field, _ = prepare(self.y, self.m)
        objective(net(x, field), self.y, self.m).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_reproducible_masks(self):
        self.assertTrue(torch.equal(self.m, corrupt(self.y, 8)))

    def test_slope_loss_includes_both_sides_of_gap(self):
        from terrain import SCALE
        # A single interior missing cell touches two edges along each axis.
        y = torch.zeros(1, 1, 3, 3)
        pred = y.clone()
        pred[..., 1, 1] = SCALE
        # An error on the left neighbor affects just one of those two edges.
        pred[..., 1, 0] = SCALE
        mask = torch.zeros_like(y, dtype=torch.bool)
        mask[..., 1, 1] = True
        self.assertAlmostEqual(objective(pred, y, mask).item(), 1 + .2 * (1 + .5))
