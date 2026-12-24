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


class LatentClipsTest(unittest.TestCase):
    def test_a_dataset_split_over_two_caches_counts_once(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            roots = [Path(tmp) / "a", Path(tmp) / "b"]
            for r in roots:
                r.mkdir()
            shard(roots[0] / "u__one.pt", 4, 1.0)
            shard(roots[0] / "u__two.pt", 5, 2.0)
            shard(roots[1] / "u__two.pt", 11, 3.0)
            with mock.patch.object(tr, "load_action_stats", lambda: (np.zeros(6, np.float32), np.ones(6, np.float32))):
                data = tr.LatentClips(roots, 0, motion_weight=1.0)
                lat, act = data.batch(16)
            self.assertEqual((data.total, data.n_datasets), (20, 2))
            np.testing.assert_allclose(data.p, np.array([2, 4 * 5 / 16, 4 * 11 / 16]) / 6)  # sqrt(4) : sqrt(16)
            self.assertEqual(tuple(act.shape), (16, 16, 6))
            self.assertTrue(set(lat.unique().tolist()) <= {1.0, 2.0, 3.0})


if __name__ == "__main__":
    unittest.main()
