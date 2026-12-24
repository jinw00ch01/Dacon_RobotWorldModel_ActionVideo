"""The board reading and the component budget must reproduce what docs/STATUS.md already recorded."""
import unittest

from tools.targets import BASELINE, FIRST_PLACE, FLOOR, HOLDOUT, WEIGHTS, budget, combined, read_board, total


class TargetsTest(unittest.TestCase):
    def test_combined_score_matches_the_recorded_submissions(self):
        recorded = {(0.3021, 0.3341): 0.3245, (0.2816, 0.2604): 0.2668, (0.2273, 0.2258): 0.2262,
                    (0.2474, 0.2303): 0.2354, (0.2263, 0.2141): 0.2178, (0.2463, 0.2341): 0.2378}
        for scores, c in recorded.items():
            self.assertAlmostEqual(combined(*scores), c, delta=1e-4)

    def test_thresholds_match_the_preregistered_ones(self):
        all_clips = read_board(0.2263, 0.2141, 216)  # STATUS 11 and 23
        self.assertEqual((all_clips["win_at"], all_clips["loss_at"]), (0.2001, 0.2355))
        some_clips = read_board(0.2263, 0.2141, 33)  # STATUS 9
        self.assertEqual((some_clips["win_at"], some_clips["loss_at"]), (0.2109, 0.2247))

    def test_verdicts(self):
        self.assertEqual(read_board(0.2463, 0.2341, 216)["verdict"], "loss")  # submission 7
        self.assertEqual(read_board(0.2263, 0.2141, 52, base=(0.2273, 0.2258), band=0.007)["verdict"], "win")  # submission 5
        self.assertEqual(read_board(0.2100, 0.2100, 216)["verdict"], "tie")
        self.assertEqual(read_board(0.1500, 0.2141, 216)["verdict"], "tie")  # Public alone is not a win

    def test_targets_met_and_first_place_is_strict(self):
        self.assertEqual(read_board(0.1500, 0.16, 216)["public_targets_met"], [0.2, 0.175, 0.15])
        self.assertNotIn(FIRST_PLACE, read_board(FIRST_PLACE, 0.09, 216)["public_targets_met"])
        self.assertIn(FIRST_PLACE, read_board(0.0891, 0.09, 216)["public_targets_met"])

    def test_budget_terms_add_up_and_stay_above_the_floor(self):
        now = budget(BASELINE[0])
        for name in WEIGHTS:
            self.assertAlmostEqual(now[name], HOLDOUT[name])
        for target in (0.2, 0.15, FIRST_PLACE):
            row = budget(target)
            self.assertAlmostEqual(total(row), row["holdout"])
            self.assertTrue(all(row[name] > FLOOR[name] for name in WEIGHTS))


if __name__ == "__main__":
    unittest.main()
