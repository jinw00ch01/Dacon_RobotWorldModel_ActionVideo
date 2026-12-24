import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from wmgen import v5_gate, v5_run


def scores(n: int, **shift: float) -> pd.DataFrame:
    """n windows with plausible terms; shift adds a constant to a term."""
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"sample_id": [f"hold_{i:06d}" for i in range(n)], "dino": 0.22 + 0.02 * rng.standard_normal(n),
                      "r3d": 0.05 + 0.005 * rng.standard_normal(n), "action": 0.45 + 0.05 * rng.standard_normal(n),
                      "user": [f"u{i % 6}" for i in range(n)]})
    for k, v in shift.items():
        d[k] += v
    return d


class V5GateTest(unittest.TestCase):
    """The gate decides without a person whether the eval videos are generated, so a broken model must not get through."""

    def judge(self, clean=None, offset=None, raw=None, edit=None) -> dict:
        """clean, offset: term shifts of v5 against 16k on the 192 clean and the 64 offset windows (offset=False: not
        scored); raw: what leaving out the anchor adds to clean (default: a little worse)."""
        clean = clean or {}
        raw = {k: clean.get(k, 0) + (raw or {"dino": 0.01}).get(k, 0) for k in ("dino", "r3d", "action")}
        with tempfile.TemporaryDirectory() as tmp:
            d, ref = Path(tmp) / "v5", Path(tmp) / "ref"
            d.mkdir(), ref.mkdir()
            for idm in v5_gate.IDMS:
                scores(192).to_csv(ref / f"full_{idm}.csv", index=False)
                scores(64).to_csv(ref / f"shift_16k_{idm}.csv", index=False)
                scores(192, **clean).to_csv(d / f"full_v5_{idm}.csv", index=False)
                scores(192, **raw).to_csv(d / f"full_v5raw_{idm}.csv", index=False)
                if offset is not False:
                    for sfx in ("", "raw"):
                        scores(64, **(offset or {})).to_csv(d / f"shift_v5{sfx}_{idm}.csv", index=False)
            if edit:
                edit(d)
            with mock.patch.object(v5_gate, "baseline_full", lambda idm: v5_gate.per_window(ref / f"full_{idm}.csv")), \
                    mock.patch.object(v5_gate, "D1", ref):
                return v5_gate.gate(d)

    def test_equal_model_passes_with_the_anchor(self):
        v = self.judge()
        self.assertTrue(v["PASS"])
        self.assertEqual(v["anchor_choice"]["anchor"], "t20")

    def test_worse_action_on_clean_windows_fails(self):
        self.assertTrue(self.judge(clean={"action": 0.010})["PASS"])  # dT +0.004
        v = self.judge(clean={"action": 0.015})  # dT +0.006
        self.assertFalse(v["G1"]["pass"])
        self.assertFalse(v["PASS"])

    def test_worse_picture_fails_even_if_the_action_term_improves(self):
        self.assertFalse(self.judge(clean={"dino": 0.03, "action": -0.10})["PASS"])

    def test_a_few_ruined_windows_fail(self):
        def ruin(d):
            for idm in v5_gate.IDMS:
                t = pd.read_csv(d / f"full_v5_{idm}.csv")
                t.loc[:4, "dino"] += 0.2
                t["dino"] -= 5 * 0.2 / len(t)  # the mean stays the same
                t.to_csv(d / f"full_v5_{idm}.csv", index=False)
        v = self.judge(edit=ruin)
        self.assertEqual(v["G1"]["idm_v2"]["dino_blowups"], 5)
        self.assertFalse(v["PASS"])

    def test_worse_or_missing_offset_set_fails(self):
        v = self.judge(offset={"action": 0.02})
        self.assertTrue(v["G1"]["pass"])
        self.assertFalse(v["PASS"])
        self.assertFalse(self.judge(offset=False)["PASS"])

    def test_missing_windows_or_nan_fail(self):
        def drop(d):
            for idm in v5_gate.IDMS:
                scores(191).to_csv(d / f"full_v5_{idm}.csv", index=False)

        def nan(d):
            t = scores(192)
            t.loc[0, "action"] = np.nan
            t.to_csv(d / "full_v5_idm_v2.csv", index=False)
        self.assertFalse(self.judge(edit=drop)["PASS"])
        self.assertFalse(self.judge(edit=nan)["G1"]["idm_v2"]["dT"] <= v5_gate.G1_MAX_DT)
        self.assertFalse(self.judge(edit=nan)["PASS"])

    def test_anchor_is_dropped_only_for_a_clear_gain(self):
        self.assertEqual(self.judge(raw={"dino": -0.005})["anchor_choice"]["anchor"], "t20")  # -0.0015
        self.assertEqual(self.judge(raw={"dino": -0.02})["anchor_choice"]["anchor"], "none")  # -0.006


class V5RunFolderTest(unittest.TestCase):
    """Finished steps are skipped by file name, so a second model must never find the first one's videos."""

    a, b = {"soup": "a.pt", "gen_flags": "--guidance 3"}, {"soup": "b.pt", "gen_flags": "--guidance 3"}

    def test_same_run_resumes_and_another_model_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "v5_gates"
            v5_run.claim(out, self.a)
            v5_run.claim(out, self.a)
            with self.assertRaises(SystemExit):
                v5_run.claim(out, self.b)
            with self.assertRaises(SystemExit):
                v5_run.claim(out, self.b, write=False)
            self.assertIn("a.pt", (out / "run_args.json").read_text())

    def test_check_only_leaves_no_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            v5_run.claim(Path(tmp) / "sub8", self.a, write=False)
            self.assertFalse((Path(tmp) / "sub8").exists())

    def test_unlabelled_videos_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "notes.txt").write_text("x")
            v5_run.claim(Path(tmp), self.a, write=False)
            (Path(tmp) / "raw" / "videos").mkdir(parents=True)
            (Path(tmp) / "raw" / "videos" / "sample_000.mp4").write_bytes(b"")
            with self.assertRaises(SystemExit):
                v5_run.claim(Path(tmp), self.a)


if __name__ == "__main__":
    unittest.main()
