import os
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from tools.verify.score_arms import finished, merge, refuse_eval, true_features
from wmgen.video_io import write_mp4


class ScoreArmsTest(unittest.TestCase):
    def test_eval_and_submission_folders_are_refused(self):
        for p in ("C:/x/open/data/eval/videos", "C:/Dacon/WM_Shared/submissions/sub5/videos"):
            with self.assertRaises(SystemExit):
                refuse_eval(p)
        refuse_eval("C:/Dacon/WM_Shared/holdout_v1_sub64/pred/16k_g3/videos")

    def test_a_part_older_than_its_videos_is_redone(self):
        with tempfile.TemporaryDirectory() as d:
            part, video, note = (os.path.join(d, f) for f in ("part.csv", "a.mp4", "note.txt"))
            self.assertFalse(finished([part], d))
            for path, age in ((part, 100), (video, 200), (note, 0)):
                open(path, "w").close()
                os.utime(path, (1e9 - age, 1e9 - age))
            self.assertTrue(finished([part], d))  # only videos count, not other files in the folder
            self.assertFalse(finished([part, os.path.join(d, "other.csv")], d))
            os.utime(video, (1e9, 1e9))  # the video was generated again after it had been scored
            self.assertFalse(finished([part], d))

    def test_the_features_of_a_true_video_are_computed_once(self):
        class Scorer:
            asked = 0

            def feats(self, frames):
                self.asked += 1
                x = torch.tensor([float(np.mean(f)) for f in frames])
                return x[:, None], x[:2]

        with tempfile.TemporaryDirectory() as d:
            paths, scorer = [os.path.join(d, f"{c}.mp4") for c in "abc"], Scorer()
            for path, grey in zip(paths, (40, 40, 200)):
                write_mp4(np.full((16, 48, 64, 3), grey, np.uint8), Path(path))
            first, same, other = (true_features(scorer, p, d) for p in paths)
            self.assertEqual(scorer.asked, 2)  # b holds the same video as a under another name
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(first, same)))
            self.assertEqual([tuple(x.shape) for x in first], [(16, 1), (2,)])
            self.assertGreater(float((other[0] - first[0]).min()), 100)
            self.assertFalse([f for f in os.listdir(d) if ".tmp" in f])

    def test_parts_merge_only_when_all_are_there(self):
        with tempfile.TemporaryDirectory() as d:
            parts, final = [os.path.join(d, f"p.{s}of2") for s in (0, 1)], os.path.join(d, "all")
            for part, ids in zip(parts, (["a", "c"], ["b"])):
                self.assertFalse(merge(parts, final))
                pd.DataFrame({"sample_id": ids, "dino": [0.1] * len(ids)}).to_csv(part + ".csv", index=False)
                np.savez(part + ".pred.npz", **{i: np.zeros((16, 6)) for i in ids})
            self.assertTrue(merge(parts, final))
            self.assertEqual(list(pd.read_csv(final + ".csv").sample_id), ["a", "b", "c"])
            with np.load(final + ".pred.npz") as z:
                self.assertEqual(sorted(z.files), ["a", "b", "c"])

            # another process that finished at the same moment is reading the result: Windows lets nobody replace it until then
            reader = open(final + ".csv")
            threading.Timer(0.4, reader.close).start()
            self.assertTrue(merge(parts, final))
            self.assertTrue(reader.closed or os.name != "nt")


if __name__ == "__main__":
    unittest.main()
