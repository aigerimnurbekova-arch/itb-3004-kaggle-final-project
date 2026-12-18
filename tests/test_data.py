"""Run with: python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import models as m  # noqa: E402
from data import FEATURES, GROUP_ONLY, folds, load, split, thin_positives  # noqa: E402


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load()
        cls.dev, cls.test = split(cls.df)

    def test_target_and_sex_are_not_features(self):
        self.assertNotIn("y", FEATURES)
        self.assertFalse(set(GROUP_ONLY) & set(FEATURES))

    def test_split_is_disjoint_and_stratified(self):
        self.assertFalse(set(self.dev.index) & set(self.test.index))
        self.assertEqual(len(self.dev) + len(self.test), len(self.df))
        self.assertAlmostEqual(self.dev["y"].mean(), self.test["y"].mean(), places=3)

    def test_folds_cover_development_once(self):
        seen = []
        for _, train, valid in folds(self.dev):
            self.assertFalse(set(train.index) & set(valid.index))
            self.assertFalse(set(valid.index) & set(self.test.index))
            seen += list(valid.index)
        self.assertEqual(sorted(seen), sorted(self.dev.index))

    def test_thinning_hits_the_target_share(self):
        thin = thin_positives(self.dev, 0.05, seed=0)
        self.assertAlmostEqual(thin["y"].mean(), 0.05, places=3)

    def test_calibration_of_a_perfect_model(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(0.01, 0.6, 200_000)
        y = (rng.uniform(size=p.size) < p).astype(int)
        a, b = m.calibration(y, p)
        self.assertAlmostEqual(a, 0, delta=0.02)
        self.assertAlmostEqual(b, 1, delta=0.02)
        self.assertLess(m.calibration(y, np.clip(2 * p, 0, 0.99))[0], -0.3)


if __name__ == "__main__":
    unittest.main()
