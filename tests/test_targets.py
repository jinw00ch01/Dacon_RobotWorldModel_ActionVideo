"""The board reading and the component budget must reproduce what docs/STATUS.md already recorded."""
import unittest

from tools.targets import (BASELINE, FIRST_PLACE, FLOOR, HOLDOUT, REGISTERED, SUB5_NEWER, SUBMISSION_5, WEIGHTS, budget,
                           combined, read_board, read_registered, total)


class TargetsTest(unittest.TestCase):
    def test_combined_score_matches_the_recorded_submissions(self):
        recorded = {(0.3021, 0.3341): 0.3245, (0.2816, 0.2604): 0.2668, (0.2273, 0.2258): 0.2262,
                    (0.2474, 0.2303): 0.2354, (0.2263, 0.2141): 0.2178, (0.2463, 0.2341): 0.2378, SUB5_NEWER: 0.2028,
                    (0.19501, 0.19170): 0.1927, BASELINE: 0.1713}
        for scores, c in recorded.items():
            self.assertAlmostEqual(combined(*scores), c, delta=1e-4)

    def test_thresholds_match_the_preregistered_ones(self):
        all_clips = read_board(0.2263, 0.2141, 216, SUBMISSION_5)  # STATUS 11 and 23
        self.assertEqual((all_clips["win_at"], all_clips["loss_at"]), (0.2001, 0.2355))
        some_clips = read_board(0.2263, 0.2141, 33, SUBMISSION_5)  # STATUS 9
        self.assertEqual((some_clips["win_at"], some_clips["loss_at"]), (0.2109, 0.2247))
        converted = read_board(*SUB5_NEWER, 62, SUBMISSION_5)  # STATUS 31, and how it was read
        self.assertEqual((converted["win_at"], converted["loss_at"], converted["verdict"]), (0.2083, 0.2272, "win"))
        redrawn = read_board(0.19501, 0.19170, 212, SUB5_NEWER, band=0.0231)  # STATUS 48 (R0n), read in 49
        self.assertEqual((redrawn["win_at"], redrawn["loss_at"], redrawn["verdict"]), (0.1797, 0.2259, "tie"))
        r1 = read_board(*BASELINE, 216, SUB5_NEWER, band=0.0231)  # STATUS 48 (R1), read in 52
        self.assertEqual((r1["win_at"], r1["loss_at"], r1["verdict"]), (0.1797, 0.2259, "win"))
        r3 = read_board(0.15, 0.16, 216)  # STATUS 51: the same model trained longer is read against R1
        self.assertEqual((r3["win_at"], r3["loss_at"]), (0.1536, 0.189))

    def test_candidates_registered_against_submission_5_keep_their_limits(self):
        """STATUS 25 (v5), 26 (n1) and 39 (n12): seeing the score of another candidate does not move them."""
        limits = {"v5_24k": (0.1976, 0.2355), "v5_32k": (0.2001, 0.2355), "n1": (0.1947, 0.2409), "n12": (0.1947, 0.2409)}
        self.assertEqual(set(limits), set(REGISTERED))
        for name, (win, loss) in limits.items():
            row = read_registered(name, 0.19, 0.20)
            self.assertEqual((row["win_at"], row["loss_at"]), (win, loss), name)
        row = read_registered("n1", 0.19, 0.196)  # better than submission 5, but not than R1
        self.assertEqual((row["verdict"], row["new_baseline"], row["clearly_better"]), ("win", False, False))
        row = read_registered("n1", 0.15, 0.16)
        self.assertEqual((row["verdict"], row["new_baseline"], row["clearly_better"]), ("win", True, False))
        self.assertTrue(read_registered("n1", 0.13, 0.14)["clearly_better"])
        self.assertEqual(read_registered("n1", 0.20, 0.21)["verdict"], "tie")
        self.assertFalse(read_registered("n1", 0.10, 0.2141)["new_baseline"])  # Private has to improve too

    def test_verdicts(self):
        self.assertEqual(read_board(0.2463, 0.2341, 216, SUBMISSION_5)["verdict"], "loss")  # submission 7
        self.assertEqual(read_board(0.2263, 0.2141, 52, base=(0.2273, 0.2258), band=0.007)["verdict"], "win")  # submission 5
        self.assertEqual(read_board(0.2100, 0.2100, 216, SUBMISSION_5)["verdict"], "tie")
        self.assertEqual(read_board(0.1500, 0.2141, 216, SUBMISSION_5)["verdict"], "tie")  # Public alone is not a win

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
