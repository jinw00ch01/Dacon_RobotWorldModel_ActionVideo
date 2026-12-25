"""Training robots whose wrist roll is rewritten (the table itself: tests/test_wrist_zero.py)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from wmgen import wrist


class WristTest(unittest.TestCase):
    def test_straightened(self):
        x = np.random.default_rng(0).normal(0, 60, (3, 16, 6))
        y = wrist.straightened(x, -1, -90)
        np.testing.assert_allclose(y[..., 4], -90 - x[..., 4])
        keep = [0, 1, 2, 3, 5]
        np.testing.assert_array_equal(y[..., keep], x[..., keep])
        np.testing.assert_allclose(wrist.straightened(y, -1, -90), x)

    def test_in_a_mirror(self):
        """The gripper's path of the mirrored commands is the mirror image of its path."""
        from wmgen.c3.pose import gripper_pose

        x = np.random.default_rng(0).normal(0, 40, (5, 6))
        place, axes = (v.numpy() for v in gripper_pose(torch.tensor(x)))
        there, seen = (v.numpy() for v in gripper_pose(torch.tensor(wrist.in_a_mirror(x))))
        mirror = np.diag([1, -1, 1])  # the second coordinate points to the robot's left
        np.testing.assert_allclose(there, place @ mirror, atol=1e-9)
        for axis in (0, 2):  # to the moving finger, along the fingers
            np.testing.assert_allclose(seen[..., axis], axes[..., axis] @ mirror, atol=1e-9)
        self.assertNotIn(wrist.FLIPPED[0], wrist.load_table())

    def test_table_as_written(self):
        self.assertEqual(wrist.load_table()["sihyun77/sihyun_3_17_2"], (-1, -180.0))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "table.json"
            path.write_text(json.dumps({"robots": {"a/b": {"sign": 0, "zero": 5}}}), encoding="utf-8")
            wrist.load_table.cache_clear()
            with mock.patch.object(wrist, "TABLE_PATH", path), self.assertRaisesRegex(ValueError, "sign"):
                wrist.load_table()
            wrist.load_table.cache_clear()


if __name__ == "__main__":
    unittest.main()
