import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from wmgen import train_cosmos_ac as tr


def shard(path: Path, n: int, value: float) -> None:
    torch.save({"latents": torch.full((n, 16, 5, 2, 2), value, dtype=torch.bfloat16), "actions": torch.rand(n, 16, 6),
                "episode": torch.arange(n), "start": torch.arange(n)}, path)


class LatentClipsExcludeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(self.tmp.name)
        self.roots = [root / "a", root / "b"]
        for r in self.roots:
            r.mkdir()
        shard(self.roots[0] / "u__keep.pt", 3, 1.0)
        shard(self.roots[0] / "u__wrist.pt", 5, 2.0)
        shard(self.roots[1] / "u__wrist.pt", 7, 2.0)
        self.patch = mock.patch.object(tr, "load_action_stats", lambda: (np.zeros(6, np.float32), np.ones(6, np.float32)))
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_excluded_dataset_is_never_drawn(self):
        data = tr.LatentClips(self.roots, 0, motion_weight=1.0, exclude=["u/wrist"])
        self.assertEqual((data.total, data.n_datasets), (3, 1))
        lat, act = data.batch(16)
        self.assertEqual(tuple(act.shape), (16, 16, 6))
        self.assertTrue(bool((lat == 1.0).all()))

    def test_no_exclusion_keeps_everything(self):
        data = tr.LatentClips(self.roots, 0)
        self.assertEqual((data.total, data.n_datasets), (15, 2))

    def test_unknown_name_is_an_error(self):
        with self.assertRaises(ValueError):
            tr.LatentClips(self.roots, 0, exclude=["u/typo"])


if __name__ == "__main__":
    unittest.main()
