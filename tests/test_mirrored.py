import unittest

import numpy as np
import torch

from wmgen import mirrored
from wmgen.mirrored import MIRRORED, looks_mirrored, score, turn_round
from wmscore import data as wdata


def window(lift, elbow, flex, seed=0):
    """16 commands that go from the first to the second value of each joint, with a little noise."""
    t = np.linspace(0, 1, 16)
    x = np.random.default_rng(seed).normal(0, 0.3, (16, 6))
    for j, (a, b) in ((1, lift), (2, elbow), (3, flex)):
        x[:, j] += a + (b - a) * t
    return x.astype(np.float32)


class TurnRoundTest(unittest.TestCase):
    def test_changes_lift_and_elbow_only_and_undoes_itself(self):
        x = window((120, 80), (100, 60), (60, 70))
        before = x.copy()
        y = turn_round(x)
        np.testing.assert_array_equal(x, before)
        np.testing.assert_array_equal(y[:, [0, 3, 4, 5]], x[:, [0, 3, 4, 5]])
        np.testing.assert_allclose(y[:, 1:3], 180 - x[:, 1:3])
        np.testing.assert_allclose(turn_round(y), x, atol=1e-4)

    def test_batches_and_torch(self):
        x = np.stack([window((120, 80), (100, 60), (60, 70), s) for s in range(3)])
        t = torch.from_numpy(x)
        np.testing.assert_array_equal(turn_round(t).numpy(), turn_round(x))
        np.testing.assert_array_equal(t.numpy(), x)
        np.testing.assert_allclose(score(x), [score(w) for w in x])


class RuleTest(unittest.TestCase):
    def test_score_changes_sign_when_turned_round(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            x = rng.uniform(-60, 200, (16, 6))
            self.assertAlmostEqual(float(score(turn_round(x))), -float(score(x)), places=6)

    def test_resting_pose_of_either_kind(self):
        ordinary = window((189, 188), (166, 165), (77, 76))
        self.assertFalse(looks_mirrored(ordinary))
        self.assertTrue(looks_mirrored(turn_round(ordinary)))

    def test_threshold(self):
        x = turn_round(window((189, 188), (166, 165), (77, 76)))
        self.assertFalse(looks_mirrored(x, threshold=float(score(x)) + 1))
        self.assertTrue(looks_mirrored(x, threshold=float(score(x)) - 1))

    def test_wrong_shape(self):
        for shape in ((6,), (15, 6), (2, 16, 6), (16, 18)):
            with self.assertRaises(ValueError):
                looks_mirrored(np.zeros(shape))

    def test_constants_follow_the_stated_rule(self):
        rule = mirrored.load_rule()
        ok = [r["threshold"] for r in rule["uploader_left_out"] if r["ordinary_wrongly_flagged"] <= mirrored.MAX_WRONG]
        self.assertEqual(rule["threshold"], min(ok))
        self.assertEqual(len(rule["coef"]), mirrored.features(np.zeros((16, 6))).shape[-1])
        self.assertEqual(set(rule["mirrored_datasets"]), MIRRORED)


class DatasetsTest(unittest.TestCase):
    def test_listed_datasets_are_training_datasets(self):
        split = wdata.load_split("holdout_v1")
        self.assertEqual(len(MIRRORED), 9)
        self.assertLessEqual(MIRRORED, set(split["train_datasets"]))
        self.assertFalse(MIRRORED & set(split["val_datasets"]))

    @unittest.skipUnless((wdata.TRAIN_ROOT / "sihyun77").is_dir(), "needs open/data/train")
    def test_real_windows(self):
        def flagged(key):
            hits = []
            for f in sorted((wdata.TRAIN_ROOT / key).glob("data/chunk-000/*.parquet"))[:6]:
                a = wdata.read_actions(f)
                hits += [looks_mirrored(a[s:s + 16]) for s in range(0, len(a) - 15, 8)]
            return np.mean(hits)

        self.assertGreater(flagged("sihyun77/mond_1"), 0.8)
        self.assertGreater(flagged("sihyun77/suho_3_17_3"), 0.8)
        for key in ("00ri/so100_battery", "lirislab/put_banana_bowl", "frk2/so100large"):
            self.assertLess(flagged(key), 0.05)


if __name__ == "__main__":
    unittest.main()
