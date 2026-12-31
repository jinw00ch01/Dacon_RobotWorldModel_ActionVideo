import csv, json, os, unittest

SPLITS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", "splits")


class HoldoutV1Test(unittest.TestCase):
    def setUp(self):
        self.m = json.load(open(os.path.join(SPLITS, "holdout_v1.json"), encoding="utf-8"))

    def test_uploader_disjoint(self):
        val_users = {d.split("/")[0] for d in self.m["val_datasets"]}
        train_users = {d.split("/")[0] for d in self.m["train_datasets"]}
        self.assertEqual(val_users, set(self.m["val_users"]))
        self.assertFalse(val_users & train_users)
        self.assertEqual(len(self.m["val_datasets"]) + len(self.m["train_datasets"]), 128)

    def test_windows_in_val(self):
        rows = list(csv.DictReader(open(os.path.join(SPLITS, "holdout_v1_val_windows.csv"), encoding="utf-8")))
        self.assertEqual(len(rows), self.m["counts"]["val_windows"])
        val = set(self.m["val_datasets"])
        for r in rows:
            self.assertIn(f"{r['user']}/{r['dataset']}", val)
            self.assertEqual(int(r["num_frames"]), 16)

    def test_choice_windows_are_not_the_gate(self):
        """The list for choosing between trainings: eight from every holdout dataset, no episode that the gate looks at."""
        gate, choice = (list(csv.DictReader(open(os.path.join(SPLITS, f"holdout_v1_{n}_windows.csv"), encoding="utf-8"))) for n in ("val", "choice"))
        episode = lambda r: (r["user"], r["dataset"], r["episode_index"])
        self.assertFalse({episode(r) for r in gate} & {episode(r) for r in choice})
        self.assertEqual(len({episode(r) for r in choice}), 96)
        datasets = [f"{r['user']}/{r['dataset']}" for r in choice]
        self.assertEqual({d: datasets.count(d) for d in datasets}, {d: 8 for d in self.m["val_datasets"]})

    def test_windows_for_the_choice_of_the_arm_are_new(self):
        """No episode of the gate, and nothing that overlaps with a window of the earlier test of two arms (docs/STATUS.md 56)."""
        gate, arm, which = (list(csv.DictReader(open(os.path.join(SPLITS, f"holdout_v1_{n}_windows.csv"), encoding="utf-8"))) for n in ("val", "arm", "which"))
        episode = lambda r: (r["user"], r["dataset"], r["episode_index"])
        self.assertFalse({episode(r) for r in gate} & {episode(r) for r in which})
        seen = {}
        for r in arm:
            seen.setdefault(episode(r), []).append(int(r["start_frame"]))
        self.assertFalse([r for r in which for s in seen.get(episode(r), []) if abs(s - int(r["start_frame"])) < 16])
        datasets = [f"{r['user']}/{r['dataset']}" for r in which]
        self.assertEqual({d: datasets.count(d) for d in datasets}, {d: 40 if d.startswith("bensprenger/") else 4 for d in self.m["val_datasets"]})

    def test_windows_of_learned_robots(self):
        """From training robots only, each from an episode of its own (docs/STATUS.md 60)."""
        rows = list(csv.DictReader(open(os.path.join(SPLITS, "learned_v1_windows.csv"), encoding="utf-8")))
        robots = [f"{r['user']}/{r['dataset']}" for r in rows]
        self.assertEqual((len(rows), len(set(robots)), max(robots.count(d) for d in robots)), (50, 22, 3))
        self.assertFalse(set(robots) - set(self.m["train_datasets"]))
        self.assertEqual(len({r["parquet"] for r in rows}), 50)
        for r in rows:
            self.assertTrue(r["parquet"].endswith(f"episode_{int(r['episode_index']):06d}.parquet") and r["video"].endswith(f"episode_{int(r['episode_index']):06d}.mp4"))


if __name__ == "__main__":
    unittest.main()
