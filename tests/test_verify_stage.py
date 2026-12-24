import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from tests.test_v5_gate import scores
from tools.verify import verify_stage as vs
from wmgen import v5_gate


class JudgeTest(unittest.TestCase):
    """The rule was written twice, in wmgen.v5_gate and in verify_stage; both must read the same scores the same way."""

    def both(self, rng):
        near = lambda s: {"dino": rng.normal(0, s), "r3d": rng.normal(0, s / 2), "action": rng.normal(0, s)}
        with tempfile.TemporaryDirectory() as tmp:
            d, ref = Path(tmp) / "v5", Path(tmp) / "ref"
            d.mkdir(), ref.mkdir()
            clean, offset = near(0.012), near(0.012)
            raw = {k: v + rng.normal(-0.004, 0.01) for k, v in clean.items()}
            for m in vs.IDMS:
                scores(192).to_csv(ref / f"full_{m}.csv", index=False)
                scores(64).to_csv(ref / f"shift_16k_{m}.csv", index=False)
                for name, shift, n in (("full_v5", clean, 192), ("full_v5raw", raw, 192), ("shift_v5", offset, 64), ("shift_v5raw", offset, 64)):
                    scores(n, **shift).to_csv(d / f"{name}_{m}.csv", index=False)
            get = lambda folder, name: {m: vs.table(folder / f"{name}_{m}.csv") for m in vs.IDMS}
            arms = lambda a, b: {("t20", m): x for m, x in get(d, a).items()} | {("raw", m): x for m, x in get(d, b).items()}
            ours = vs.judge(arms("full_v5", "full_v5raw"), arms("shift_v5", "shift_v5raw"), get(ref, "full"), get(ref, "shift_16k"))
            with mock.patch.object(v5_gate, "baseline_full", lambda m: v5_gate.per_window(ref / f"full_{m}.csv")), \
                    mock.patch.object(v5_gate, "D1", ref), mock.patch("wmgen.c2_gate.BOOTSTRAP", 10):
                lead = v5_gate.gate(d)
            sfx = "raw" if ours["anchor"] == "none" else ""
            dT = lambda name, base: vs.table(d / f"{name}{sfx}_idm_v2.csv")["T"] - vs.table(ref / f"{base}_idm_v2.csv")["T"]
            extra = (dT("shift_v5", "shift_16k") - dT("full_v5", "full")).mean()  # only the shifted windows are in both
            self.assertAlmostEqual(ours["extra_loss_under_offset"]["idm_v2"], extra)
        return ours, lead

    def test_two_implementations_agree(self):
        rng, seen = np.random.default_rng(0), set()
        for _ in range(25):
            ours, lead = self.both(rng)
            a = (ours["anchor"], ours["G1"], ours["G2"], ours["PASS"])
            self.assertEqual(a, (lead["anchor_choice"]["anchor"], lead["G1"]["pass"], lead["G2"]["pass"], lead["PASS"]))
            seen.add(a)
        self.assertGreaterEqual(len(seen), 4)  # the random cases must cover passes, failures and both anchor choices


class SoupTest(unittest.TestCase):
    def test_wrong_average_is_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [os.path.join(tmp, f"{i}.pt") for i in range(3)]
            w = [{"lora": {"a": torch.randn(4, 3)}, "embedder": {"b": torch.randn(5)}} for _ in paths]
            for p, s in zip(paths, w):
                torch.save(s, p)
            mean = lambda n: {k: {x: sum(s[k][x] for s in w[:n]) / n for x in w[0][k]} for k in w[0]}
            torch.save(mean(3), os.path.join(tmp, "good.pt"))
            torch.save(mean(2), os.path.join(tmp, "bad.pt"))
            self.assertEqual(vs.check_soup(os.path.join(tmp, "good.pt"), paths), [])
            self.assertEqual(len(vs.check_soup(os.path.join(tmp, "bad.pt"), paths)), 1)


if __name__ == "__main__":
    unittest.main()
