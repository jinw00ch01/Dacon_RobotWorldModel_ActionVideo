"""The lines of docs/STATUS.md 66 that a candidate with another second drawing has to pass on the 192 holdout windows."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tools.analysis import finish_check as fc

WINDOWS = 192
SUB = np.arange(WINDOWS) % 3 == 0
EPISODE = pd.Series([f"robot {i // 2}" for i in range(WINDOWS)], [f"hold_{i:06d}" for i in range(WINDOWS)])


def tables(**change) -> dict[str, pd.DataFrame]:
    """Scores of all windows. change: what is added to a column, one number or one for each window."""
    base = pd.DataFrame({"dino": 0.10, "r3d": 0.04, "action": 0.25}, index=EPISODE.index)
    t = base.assign(**{k: base[k] + v for k, v in change.items()})
    return {m: t.assign(T=0.3 * t["dino"] + 0.3 * t["r3d"] + 0.4 * t["action"]) for m in fc.JUDGES}


def asked(new, share=0.69, moved=0.36) -> dict:
    return fc.check(tables(), new, ({"share": 0.69, "moved": 0.36}, {"share": share, "moved": moved}), EPISODE, SUB)


class FinishCheckTest(unittest.TestCase):
    def failed(self, out: dict) -> list[str]:
        return [k for k, v in out.items() if v is False and k != "PASS"]

    def test_better_pictures_pass(self):
        noise = np.random.default_rng(0).normal(0, 0.02, WINDOWS)
        out = asked(tables(dino=-0.02 + noise))
        self.assertTrue(out["PASS"], out)
        self.assertEqual((out["windows"], out["episodes"]), (WINDOWS, WINDOWS // 2))

    def test_every_line_can_fail(self):
        far = np.where(SUB, -0.06, 0.001)
        for new, more, line in (
            (tables(dino=-0.009), {}, "T lower by more than 0.003"),
            (tables(dino=-0.02 + 0.3 * np.where(np.arange(WINDOWS) % 4 < 2, 1, -1)), {}, "and by more than 2 s.e. of episodes"),
            (tables(dino=far), {}, "lower on the 128 windows outside sub64"),
            (tables(dino=-0.04, action=0.006), {}, "no IDM's action error 0.005 worse"),
            (tables(dino=-0.02), {"share": 0.65}, "share of the commands >= 0.95x"),
            (tables(dino=-0.02), {"moved": 0.34}, "movement >= 0.95x"),
            (tables(dino=-0.03 + 0.4 * (np.arange(WINDOWS) < 5)), {}, "at most 4 more windows 0.1 worse than better"),
        ):
            out = asked(new, **more)
            self.assertIn(line, self.failed(out))
            self.assertFalse(out["PASS"])

    def test_the_videos_of_either_anchor(self):
        want = np.arange(12.0).reshape(1, 2, 6)
        with tempfile.TemporaryDirectory() as d:
            gate, reads = Path(d) / "r1f", Path(d) / "reads"
            reads.mkdir()
            for name, kept, share in (("anchor_t20", "r1f_192_v2.npy", 0.5), ("anchor_t20_detail4", "r1f_detail4_192_v2.npy", 0.75)):
                (gate / "full" / name / "videos").mkdir(parents=True)
                np.save(reads / kept, want * share)
                self.assertAlmostEqual(fc.moves(gate, ["hold_000000"], want, reads)["share"], share)
                (gate / "full" / name).rename(gate / name)
            with self.assertRaises(SystemExit):
                fc.anchored(gate)


if __name__ == "__main__":
    unittest.main()
