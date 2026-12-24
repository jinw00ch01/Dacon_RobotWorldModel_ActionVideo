import json
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def read(*parts):
    return json.loads(REPO.joinpath("configs", *parts).read_text(encoding="utf-8"))


class WristZeroTest(unittest.TestCase):
    """configs/wrist_zero.json: true = sign * reading + zero for training robots whose wrist reads differently."""

    def setUp(self):
        self.robots = read("wrist_zero.json")["robots"]

    def true(self, name, reading):
        entry = self.robots.get(name, {"sign": 1, "zero": 0})
        return entry["sign"] * reading + entry["zero"]

    def test_training_robots_only(self):
        split = read("splits", "holdout_v1.json")
        self.assertLessEqual(set(self.robots), set(split["train_datasets"]))
        self.assertFalse(set(self.robots) & set(split["val_datasets"]))

    def test_entries(self):
        for name, entry in self.robots.items():
            with self.subTest(name):
                self.assertEqual(set(entry), {"sign", "zero"})
                self.assertIn(entry["sign"], (1, -1))
                self.assertIsInstance(entry["zero"], int)
                self.assertLessEqual(abs(entry["zero"]), 180)
                self.assertNotEqual((entry["sign"], entry["zero"]), (1, 0), "a robot that reads right needs no entry")

    def test_same_posture_same_angle(self):
        """One arm at one desk, four datasets, two postures that look the same in all of them (median readings)."""
        at_the_grip = {"sihyun_3_17_5": -90, "sihyun_3_17_2": -90, "suho_3_17_1": -88, "suho_3_17_3": -1}
        over_the_box = {"sihyun_3_17_5": -59, "sihyun_3_17_2": -116, "suho_3_17_1": -131, "suho_3_17_3": -36}
        for readings, spread in ((at_the_grip, 5), (over_the_box, 20)):
            angles = [self.true(f"sihyun77/{name}", r) for name, r in readings.items()]
            self.assertGreater(max(readings.values()) - min(readings.values()), 80)
            self.assertLess(max(angles) - min(angles), spread)


if __name__ == "__main__":
    unittest.main()
