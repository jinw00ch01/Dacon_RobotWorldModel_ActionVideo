import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from tools.verify import verify_newer as vn
from wmgen import newer_gate


class JudgeTest(unittest.TestCase):
    """The rule was written twice, in wmgen.newer_gate and in verify_newer; both must read the same scores the same way."""

    ids = [f"hold_{i:06d}" for i in range(64)]
    user = np.repeat(list("abcdefgh"), 8)

    def both(self, rng, gain, spread, found, wrong, written=-4):
        """written: how much more the joints read from R's videos scatter, which moves the score against the written commands."""
        zero, one = np.zeros(6), np.ones(6)
        true = {i: rng.normal(90, 20, (16, 6)).astype(np.float32) for i in self.ids}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(newer_gate, "commands", lambda root: true), \
                mock.patch.object(newer_gate, "load_action_stats", lambda: (zero, one)):
            ours = {}
            for name, better in (("w", 0), ("r", 1)):
                for idm in vn.vs.IDMS:
                    x = 0.4 + rng.normal(0, spread, (64, 3)) - better * np.array(gain)
                    read = {i: rng.normal(90, 20 + better * written, (16, 6)) for i in self.ids}
                    d = pd.DataFrame(x, columns=["dino", "r3d", "action"]).assign(sample_id=self.ids, user=self.user)
                    d.to_csv(Path(tmp) / f"{name}_{idm}.csv", index=False)
                    np.savez(Path(tmp) / f"{name}_{idm}.idm_pred.npz", **read)
                    d = d.set_index("sample_id")
                    d["visual"] = 0.3 * d.dino + 0.3 * d.r3d
                    d["action_written"] = [np.abs(read[i] - vn.as_newer(true[i].astype(float))).mean() for i in self.ids]
                    ours[name, idm] = d.assign(T=d.visual + 0.4 * d.action, T_written=d.visual + 0.4 * d.action_written)
            lead = newer_gate.judge(Path(tmp), found, wrong)
        r, w = ({m: ours[x, m] for m in vn.vs.IDMS} for x in "rw")
        return vn.judge(r, w, self.user, found, wrong), lead

    def test_two_implementations_agree(self):
        rng, seen = np.random.default_rng(0), []
        with mock.patch("wmgen.c2_gate.BOOTSTRAP", 2000):
            for i in range(40):
                gain = rng.choice([-0.02, 0.01, 0.06], 3)
                ours, lead = self.both(rng, gain, rng.choice([0.02, 0.09]), int(rng.choice([59, 60, 64])), int(rng.choice([0, 0, 1])),
                                       rng.choice([-4, 4]))
                if min(abs(e[1]) for e in ours["T_interval"].values()) < 0.002:
                    continue  # the two draw their bootstrap samples differently
                self.assertEqual(list(ours["held"].values()), list(lead["held"].values()))
                self.assertEqual(ours["PASS"], lead["PASS"])
                for m in vn.vs.IDMS:
                    for c in vn.NUMBERS:
                        self.assertAlmostEqual(ours["difference"][m][c], lead["difference"][m]["picture" if c == "visual" else c], 4)
                seen.append(list(ours["held"].values()))
        self.assertGreater(len(seen), 25)
        for k, values in enumerate(zip(*seen)):  # the random cases must show every limit held and broken
            self.assertEqual(len(set(values)), 2, k)

    def test_passes_and_fails(self):
        rng = np.random.default_rng(1)
        ours, lead = self.both(rng, (0.05, 0.05, 0.05), 0.01, 64, 0)
        self.assertTrue(ours["PASS"] and lead["PASS"])
        ours, lead = self.both(rng, (0.05, 0.05, 0.05), 0.01, 59, 0)
        self.assertFalse(ours["PASS"] or lead["PASS"])


class FilesTest(unittest.TestCase):
    def test_only_the_rewritten_clips_may_differ(self):
        with tempfile.TemporaryDirectory() as tmp:
            new, old = Path(tmp) / "new", Path(tmp) / "old"
            for folder in (new, old):
                folder.mkdir()
                for i in "abcd":
                    (folder / f"{i}.mp4").write_bytes(i.encode())
            check = lambda: vn.other_files(str(new), str(old), "abcd", {"b", "c"}, {"c"})
            self.assertEqual(len(check()[0]), 1)  # b is rewritten and moves, but its file is still the old one
            (new / "b.mp4").write_bytes(b"other motion")
            self.assertEqual(check(), ([], {"b"}))
            (new / "d.mp4").write_bytes(b"re-encoded")
            self.assertEqual((len(check()[0]), check()[1]), (1, {"b", "d"}))


if __name__ == "__main__":
    unittest.main()
