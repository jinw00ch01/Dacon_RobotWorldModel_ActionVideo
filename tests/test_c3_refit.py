"""The order of clips with which a trained model goes on with all robots, also those that were kept for the tests."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from wmgen.c3 import clips

SPLIT = {"train_datasets": ["a/one", "a/two", "b/three"], "val_datasets": ["c/four", "d/five"]}
LENGTH = {"a/one": 40, "a/two": 60, "b/three": 200, "c/four": 50, "d/five": 120}


class EveryRobotTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root, rng = Path(self.tmp.name), np.random.default_rng(0)
        for name, frames in LENGTH.items():
            (self.root / name / "meta").mkdir(parents=True)
            (self.root / name / "data").mkdir()
            info = {"features": {"cam": {"dtype": "video"}}, "data_path": "data/episode_{episode_index:06d}.parquet",
                    "video_path": "videos/{video_key}/episode_{episode_index:06d}.mp4"}
            (self.root / name / "meta" / "info.json").write_text(json.dumps(info))
            (self.root / name / "meta" / "episodes.jsonl").write_text("\n".join(json.dumps({"episode_index": i, "length": frames}) for i in range(4)))
            for i in range(4):
                actions = np.cumsum(rng.normal(size=(frames, 6)), axis=0).astype(np.float32)
                pd.DataFrame({"action": list(actions)}).to_parquet(self.root / name / "data" / f"episode_{i:06d}.parquet")
        for m in (mock.patch.object(clips.wdata, "load_split", lambda name: SPLIT),
                  mock.patch.object(clips.wdata, "load_action_stats", lambda: (np.zeros(6, np.float32), np.ones(6, np.float32)))):
            m.start()
            self.addCleanup(m.stop)
        self.old = clips.build_plan(self.root, 4000, seed=3)

    def test_every_robot_has_come_as_often_in_the_end(self):
        unseen = {"b/three/data/episode_000002.parquet", "d/five/data/episode_000000.parquet"}
        seen, total = 1000, 800
        plan = clips.with_every_robot(self.old, seen, total, self.root, unseen)
        names = plan["names"].tolist()
        self.assertEqual(names, ["a/one", "a/two", "b/three", "c/four", "d/five"])
        self.assertEqual({len(plan[k]) for k in ("episode", "start", "dataset")}, {total})

        # every clip lies in an episode of its robot, and none in an episode that is to stay unseen
        video, parquet = plan["video"][plan["episode"]], plan["parquet"][plan["episode"]]
        for d, v, p, s in zip(plan["dataset"], video, parquet, plan["start"]):
            self.assertTrue(v.startswith(names[d] + "/") and p.startswith(names[d] + "/"))
            self.assertEqual(v[-10:-4], p[-14:-8])
            self.assertLessEqual(s + clips.CLIP, LENGTH[names[d]])
        self.assertFalse(unseen & set(parquet.tolist()))

        # shares: by the square root of the windows, the tests' robots without what stays unseen
        root = {n: ((4 - (n == "d/five")) * (LENGTH[n] - clips.CLIP + 1)) ** 0.5 for n in names}
        share = (root["c/four"] + root["d/five"]) / sum(root.values())
        fresh = plan["dataset"] >= 3
        self.assertEqual(int(fresh.sum()), round(share * (seen + total)))
        self.assertGreater(share * (seen + total) / total, share)  # they catch up
        self.assertLess(abs(fresh[: total // 2].mean() - fresh.mean()), 0.06)  # and come all along the way

        # the others are the next ones of the old order, but for the episode that stays unseen
        left = [i for i in range(seen, 4000) if self.old["parquet"][self.old["episode"][i]] not in unseen][: total - int(fresh.sum())]
        for key in ("episode", "start", "dataset"):
            self.assertEqual(plan[key][~fresh].tolist(), self.old[key][left].tolist())
        again = clips.with_every_robot(self.old, seen, total, self.root, unseen)
        self.assertTrue(all(np.array_equal(plan[k], again[k]) for k in plan))
        with self.assertRaisesRegex(SystemExit, "too few"):
            clips.with_every_robot(self.old, 3900, 200, self.root, unseen)

    def test_from_the_command_line(self):
        np.savez_compressed(self.root / "old.npz", **self.old)
        pd.DataFrame({"parquet": ["a/one/data/episode_000001.parquet"]}).to_csv(self.root / "unseen.csv", index=False)
        twin = "c/four/data/episode_000003.parquet"  # the same recording once more, from another camera
        shutil.copyfile(self.root / "a/one/data/episode_000001.parquet", self.root / twin)
        argv = ["clips", "--out", str(self.root / "new" / "plan.npz"), "--train-root", str(self.root), "--after", str(self.root / "old.npz"),
                "--seen", "1000", "--total", "800", "--leave-out", str(self.root / "unseen.csv")]
        with mock.patch("sys.argv", argv), mock.patch("builtins.print") as said:
            clips.main()
        plan, note = dict(np.load(self.root / "new" / "plan.npz")), json.loads(said.call_args[0][0])
        want = clips.with_every_robot(self.old, 1000, 800, self.root, {"a/one/data/episode_000001.parquet", twin})
        self.assertTrue(all(np.array_equal(plan[k], want[k]) for k in want))
        self.assertEqual((note["datasets"], sorted(note["clips_of_test_robots"]), note["episodes_left_out"]), (5, ["c/four", "d/five"], 2))
        self.assertNotIn(twin, set(plan["parquet"][plan["episode"]].tolist()))
        self.assertEqual(sum(note["clips_of_test_robots"].values()), int((want["dataset"] >= 3).sum()))
        self.assertFalse(clips.frozen_clips(plan).any())


if __name__ == "__main__":
    unittest.main()
