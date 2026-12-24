import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import torch

from wmgen.c3 import stage


class StageTest(unittest.TestCase):
    def test_guidance_rule(self):
        self.assertEqual(stage.choose({0: 0.260, 1: 0.252, 2: 0.2445, 3: 0.2430}), 2)  # within 0.002 of the best: smaller one
        self.assertEqual(stage.choose({0: 0.260, 1: 0.252, 2: 0.2451, 3: 0.2430}), 3)
        self.assertEqual(stage.choose({0: 0.240, 1: 0.252, 2: 0.2451, 3: 0.2430}), 0)

    def test_sweep_then_gate_with_the_chosen_guidance(self):
        """The commands of a whole run, with the GPU steps replaced by empty files."""
        calls = []
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "sub64" / "images").mkdir(parents=True)
            for i in range(3):
                (d / "sub64" / "images" / f"{i}.png").touch()
            adapter = d / "adapter.pt"
            torch.save({"args": {"action_input": "joints"}}, adapter)

            def run(module, *args):
                calls.append((module, args))
                opts = dict(zip(args[::2], args[1::2]))
                if module in (stage.GENERATOR, "wmgen.apply_anchor"):
                    out = Path(opts["--out"])
                    out.mkdir(parents=True)
                    for i in range(3):
                        (out / f"{i}.mp4").touch()
                elif module == "wmscore.score":
                    dst = Path(opts["--out"])
                    dst.write_text("{}")
                    g = int(dst.name[1])
                    pd.DataFrame({"sample_id": ["a", "b"], "dino": 0.2 - 0.01 * g, "r3d": 0.05, "action": 0.4, "user": "u"}).to_csv(
                        dst.with_suffix(".csv"), index=False)

            argv = ["stage", "--adapter", str(adapter), "--out", str(d / "gates" / "n1"), "--submission", str(d / "sub")]
            with mock.patch.object(stage, "run", run), mock.patch.object(stage, "SUB64", d / "sub64"), \
                    mock.patch.object(stage, "per_window", lambda p: pd.read_csv(p).assign(T=lambda x: 0.3 * x.dino + 0.3 * x.r3d + 0.4 * x.action)), \
                    mock.patch("sys.argv", argv):
                stage.main()
                first = len(calls)
                stage.main()  # resumed: only the gate is called again
            choice = json.loads((d / "gates" / "n1_guidance" / "choice.json").read_text())
            self.assertFalse((d / "gates" / "n1").exists())  # the gate job claims its own folder
        self.assertEqual(choice["guidance"], 3)
        self.assertEqual([m for m, _ in calls[:first]], [stage.GENERATOR, "wmgen.apply_anchor", "wmscore.score"] * 4 + ["wmgen.v5_run"])
        self.assertEqual(len(calls), first + 1)
        flags = calls[-1][1][calls[-1][1].index("--gen-flags") + 1]
        self.assertEqual(flags, "--guidance 3 --steps 30 --seed 0 --abs-mode auto")


if __name__ == "__main__":
    unittest.main()
