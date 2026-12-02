"""Regression tests for the all-phase-offset checkpoint exposure replay."""
import unittest

from replay_tables import load_runs, table5


class Table5PhaseOffsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = load_runs()
        cls.result = table5(cls.runs)

    def test_every_offset_is_counted(self):
        for row in self.result.itertuples(index=False):
            self.assertEqual(row.run_offset_pairs, 9 * row.save_interval)

    def test_paper_values_at_100_steps(self):
        row = self.result.loc[self.result.save_interval == 100].iloc[0]
        self.assertAlmostEqual(row.run_offset_pairs_with_collapsed_checkpoint_percent, 25.6666667, places=5)
        self.assertAlmostEqual(row.saved_checkpoints_collapsed_percent, 0.688928, places=5)
        self.assertEqual(int(row.run_offset_pairs), 900)

    def test_1000_step_schedule_count(self):
        row = self.result.loc[self.result.save_interval == 1000].iloc[0]
        self.assertEqual(int(row.run_offset_pairs), 9000)
        self.assertAlmostEqual(row.run_offset_pairs_with_collapsed_checkpoint_percent, 2.8666667, places=5)


if __name__ == "__main__":
    unittest.main()
