import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from tests.test_verify_rough import IDS, WHO, commanded, reads, table
from tools.verify import verify_r3 as r3
from tools.verify import verify_rough as vr
from tools.verify import verify_stage as vs
from tools.verify import verify_steer as st
from wmgen.c3 import study

SOME = IDS[:64]


@mock.patch.object(vr, "DRAWS", 200)
@mock.patch.object(vr, "commanded", commanded)
class SteerTest(unittest.TestCase):
    def test_the_rule_is_that_of_the_study(self):
        """It was written twice, in wmgen.c3.study and here from the text; both must read the same scores the same way."""
        rng, seen = np.random.default_rng(0), []
        for _ in range(80):
            base, noise = {m: table(rng).loc[SOME] for m in vs.IDMS}, rng.choice([0.01, 0.1])
            found = {m: t.copy() for m, t in base.items()}
            for t in found.values():
                t["action"] = t.action - rng.uniform(-0.02, 0.06) + noise * rng.normal(size=64)
                t["T"] = t.visual + 0.4 * t.action
            size, factor = pd.Series(rng.uniform(0.2, 0.4, 64), SOME), rng.choice([0.85, 0.95, 1.1])
            d = vr.compare(found, base, reads(size * factor), reads(size), SOME, WHO)
            lead = lambda t, moved: pd.DataFrame({"user": WHO.user.loc[SOME], "dino": t["idm_v2"].dino, "r3d": t["idm_v2"].r3d, "moved": moved,
                                                  **{f"{k}_{m[4:]}": x[c] for m, x in t.items() for k, c in (("action", "action"), ("T", "T"))}})
            theirs = study.against(lead(found, size * factor), lead(base, size), ("v1", "v2"))
            self.assertEqual(st.good(d), theirs["goes_on"], (d["T"], theirs))
            seen.append(st.good(d))
        self.assertGreater(min(sum(seen), len(seen) - sum(seen)), 10)

    def check(self, gains, *options, other=False):
        """gains: {strength: how much lower the action error is}. other: the file of the reader is not the one that was measured"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write = lambda p, x: (p.parent.mkdir(parents=True, exist_ok=True), p.write_text(json.dumps(x)))
            (root / "v2.pt").write_text("weights")
            write(root / "c3_gates_r1n.json", {"guidance": {"guidance": 2}})
            write(root / "c3_r3_reader.json", {"verdict": {"reader": "v2"}, "v2": {"sha256": "x" if other else vr.sha256(root / "v2.pt")}})
            plain = {"adapter": "a.pt", "steps": 30, "guidance": 2.0, "seed": 0, "size": [256, 320], "shift": 5.0, "adapter_clips": 64000, "abs_mode": "auto", "rough_only": False}
            write(root / "c3_gates" / "r1n_guidance" / "g2" / "raw" / "gen_stats.json", {**plain, "sec_per_sample": 18})
            base = {m: table(np.random.default_rng(1)).loc[SOME] for m in vs.IDMS}
            for m, t in base.items():
                t.rename_axis("sample_id").to_csv(root / f"c3_gates_r1n_sweep_g2_{m}_cpu.csv")
            asked = []
            better = lambda t, gain: t.assign(action=t.action - gain, T=t["T"] - 0.4 * gain)
            with mock.patch.multiple(vs, SH=tmp, SCORES=tmp, trained_with=lambda _: {}, check_settings=lambda folder, model, want, *_: asked.append((folder, model, want)) or [],
                                     score=lambda name, holdout, arms: {(a, m): better(t, gains[a[1:]]) for a in arms for m, t in base.items()}), \
                    mock.patch.multiple(vr, clips=lambda _: SOME, windows=lambda: WHO, readings=lambda name: reads(pd.Series(0.3, SOME))), \
                    mock.patch.object(r3, "READERS", {"v2": str(root / "v2.pt")}), contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch.object(sys, "argv", ["x", "--gate", str(root / "c3_gates" / "r1n"), *options, "--made", *(f"{w}=steer/w{w}" for w in gains)]):
                code = st.main()
            for (folder, model, want), w in zip(asked, gains):
                self.assertEqual((folder, model), (f"steer/w{w}", "a.pt"))
                self.assertEqual(want, {**{k: v for k, v in plain.items() if k != "adapter"}, **vs.pushed(root / "v2.pt", w)})
            return code, vs.read_json(root / "c3_gates_r1n_steer.json")

    def test_which_strength(self):
        for gains, chosen in (({"1": 0.02, "3": 0.03}, "3"), ({"1": 0.03, "3": 0.02}, "1"), ({"1": 0.012, "3": 0.013}, "3"), ({"1": 0.012, "3": 0.0}, None), ({"1": -0.1, "3": -0.2}, None)):
            code, report = self.check(gains)
            self.assertEqual((code, report["problems"], report["weight"]), (0, [], chosen), gains)

    def test_what_is_wrong_is_found(self):
        self.assertEqual(self.check({"1": 0.02, "3": 0.03}, other=True)[0], 1)
        for some in ({"1": 0.02, "2": 0.03}, {"3": 0.03}):
            with self.assertRaises(SystemExit):
                self.check(some)

    def test_another_model_with_the_strength_that_was_chosen(self):
        for gain, chosen in ((0.03, "3"), (0.0, None)):
            self.assertEqual(self.check({"3": gain}, "--weights", "3")[1]["weight"], chosen)


if __name__ == "__main__":
    unittest.main()
