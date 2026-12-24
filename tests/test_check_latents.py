import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from tools.verify import check_latents as cl


class CheckLatentsTest(unittest.TestCase):
    """A checker that finds nothing is only worth something if it finds planted faults."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.actions = np.random.default_rng(0).normal(0, 50, (60, 6)).astype(np.float32)
        pd.DataFrame({"action": list(self.actions)}).to_parquet(self.dir / "ep.parquet")
        self.eps = pd.DataFrame({"key": ["user/set"], "episode_index": [0], "rows": [60], "parquet": ["ep.parquet"]})
        patch = mock.patch.object(cl, "TRAIN", str(self.dir))
        patch.start()
        self.addCleanup(patch.stop)

    def shard(self, starts=(0, 8, 43), name="user__set.pt", folder="a", **edit):
        s = {"latents": torch.randn(len(starts), 4, 5, 6, 8), "episode": torch.zeros(len(starts), dtype=torch.long),
             "start": torch.tensor(starts), "actions": torch.from_numpy(np.stack([self.actions[i:i + 16] for i in starts]))}
        for k, f in edit.items():
            f(s[k])
        p = self.dir / folder / name
        p.parent.mkdir(exist_ok=True)
        torch.save(s, p)
        return str(p)

    def problems(self, *paths, train=("user/set",), holdout=("other/set",)):
        n, bad = cl.check("user__set.pt", list(paths), self.eps, set(train), set(holdout), 3, 3)
        return bad

    def test_good_shard_passes(self):
        self.assertEqual(self.problems(self.shard()), [])

    def test_holdout_dataset_is_reported(self):
        self.assertIn("not a training dataset", self.problems(self.shard(), train=("x/y",), holdout=("user/set",))[0])

    def test_repeated_window_within_and_across_folders(self):
        self.assertIn("1 repeated", self.problems(self.shard(starts=(0, 8, 8)))[0])
        self.assertIn("2 repeated", self.problems(self.shard(starts=(0, 8)), self.shard(starts=(0, 8, 20), folder="b"))[0])

    def test_window_past_the_episode_end(self):
        self.assertIn("outside their episode", self.problems(self.shard(starts=(0, 8, 44)))[0])

    def test_wrong_actions(self):
        def shift(a):
            a[1] = torch.from_numpy(self.actions[9:25])  # one frame late
        self.assertIn("differ from the parquet", self.problems(self.shard(actions=shift))[0])

    def test_broken_latents(self):
        def nan(x):
            x[2, 0, 0, 0, 0] = float("nan")

        def empty(x):
            x[1] = 0
        for f in (nan, empty):
            self.assertIn("non-finite or empty latents", self.problems(self.shard(latents=f))[0])


if __name__ == "__main__":
    unittest.main()
