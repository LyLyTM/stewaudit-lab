import unittest
from fractions import Fraction as F

from stewaudit_lab.core import (
    abstract_checks, base_rate_census, channel_selection_census,
    drift_census, identity_chance, identity_only_accuracy,
    inflation_census, normalisation_census, normalisation_noisy_census,
    overlap_probability, rest_task_baseline_ceiling, retention_census,
    split_census, three_level_census,
)


class TestSplitLeakage(unittest.TestCase):
    def test_overlap_small(self):
        self.assertEqual(overlap_probability(4, 4, 8), F(12, 13))

    def test_overlap_grows_with_windows(self):
        a = overlap_probability(48, 10, 240)
        b = overlap_probability(48, 100, 2400)
        self.assertGreater(a, F(99, 100))
        self.assertGreater(b, a)

    def test_split_census(self):
        total, clean, full, hist = split_census()
        self.assertEqual(total, 12870)
        self.assertEqual(clean, 6)
        self.assertEqual(full, 9744)
        self.assertEqual(sum(hist.values()), total)
        self.assertNotIn(1, hist)


class TestIdentityOnly(unittest.TestCase):
    def test_balanced_overall_still_leaks(self):
        rows, balanced = base_rate_census()
        self.assertEqual(len(rows), 81)
        self.assertEqual(len(balanced), 19)
        self.assertEqual(max(r[1] for r in balanced), F(3, 4))
        self.assertEqual(max(r[2] for r in balanced), F(3, 4))
        self.assertEqual(sum(r[1] for r in balanced) / len(balanced), F(25, 38))

    def test_uniform_rates_no_leak(self):
        raw, bal = identity_only_accuracy((F(1, 2),) * 4)
        self.assertEqual(raw, F(1, 2))
        self.assertEqual(bal, F(1, 2))


class TestThreeLevel(unittest.TestCase):
    def test_rest_task_ceiling(self):
        self.assertEqual(
            rest_task_baseline_ceiling((F(1, 2), F(1, 4), F(1, 4))), F(3, 4))

    def test_census(self):
        rows = three_level_census()
        self.assertEqual(len(rows), 66)
        self.assertEqual(sum(1 for r in rows if r[1] >= F(4, 5)), 51)


class TestRetention(unittest.TestCase):
    def test_additive_retention_sums_to_one(self):
        for _, _, ra, rc in retention_census():
            self.assertEqual(ra + rc, 1)

    def test_abstract_retention_implies_overlap(self):
        chk = abstract_checks()
        lo = chk["artefact_retention"][0] + chk["cortical_retention"][0]
        self.assertEqual(lo, F(143, 100))
        self.assertGreater(lo, 1)


class TestNormalisation(unittest.TestCase):
    def test_clean_cliff(self):
        rows = dict(normalisation_census())
        self.assertEqual(rows[F(1, 2)], 1)
        self.assertEqual(rows[F(1)], F(1, 2))

    def test_noisy_drop_and_calibration_flat(self):
        rows = normalisation_noisy_census()
        by_pi = {pi: (bt, bc) for pi, bt, bc in rows}
        self.assertEqual(by_pi[F(1, 2)], (F(9, 10), F(9, 10)))
        self.assertEqual(by_pi[F(1, 10)][0], F(4, 5))
        self.assertEqual(by_pi[F(9, 10)][0], F(4, 5))
        self.assertTrue(all(bc == F(9, 10) for _, _, bc in rows))


class TestInflationDriftChannels(unittest.TestCase):
    def test_inflation(self):
        rows = inflation_census()
        full = [r for r in rows if r[0] == F(39, 50) and r[1] == 1][0]
        self.assertEqual(full[2], F(99, 100))
        self.assertEqual(full[3], F(21, 100))

    def test_drift_tradeoff(self):
        rows = drift_census()
        self.assertEqual(rows[0][1:], (F(1), F(1, 2)))
        self.assertEqual(rows[-1][1:], (F(3, 4), F(1)))

    def test_channel_selection(self):
        rows, exp_ov, p_same, p_disj = channel_selection_census()
        self.assertEqual(exp_ov, F(2, 3))
        self.assertEqual(p_same, F(1, 15))
        self.assertEqual(p_disj, F(2, 5))
        self.assertLess(rows[-1][1], F(1, 10 ** 50))


class TestAbstract(unittest.TestCase):
    def test_checks(self):
        chk = abstract_checks()
        self.assertEqual(identity_chance(48), F(1, 48))
        self.assertEqual(chk["identity_lift"], F(1152, 25))
        self.assertEqual(chk["random_split_implied"], (F(81, 100), F(19, 20)))
        self.assertEqual(chk["calibration_windows"], 15)


if __name__ == "__main__":
    unittest.main()
