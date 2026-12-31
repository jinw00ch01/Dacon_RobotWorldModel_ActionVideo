import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from wmgen.c3 import probe, stage


class StageTest(unittest.TestCase):
    def test_guidance_rule(self):
        moved = {0: 0.20, 1: 0.30, 2: 0.36, 3: 0.43}
        self.assertEqual(stage.choose({0: 0.260, 1: 0.252, 2: 0.2465, 3: 0.2430}, moved, 0.40), 3)  # 2 is within 0.004 but moves less
        self.assertEqual(stage.choose({0: 0.260, 1: 0.252, 2: 0.2465, 3: 0.2430}, moved, 0.38), 2)  # 3 moves too much
        self.assertEqual(stage.choose({0: 0.260, 1: 0.252, 2: 0.2430, 3: 0.2471}, moved, 0.43), 2)  # 3 is not within 0.004
        self.assertEqual(stage.choose({0: 0.240, 1: 0.252, 2: 0.2451, 3: 0.2445}, moved, 0.40), 0)

    def test_movement(self):
        with tempfile.TemporaryDirectory() as d:
            still, moves = np.full((16, 6), 0.7), np.zeros((16, 6))
            moves[8:, 0] = -3
            np.savez(Path(d) / "x.npz", b=still, a=moves)
            got = stage.movement(Path(d) / "x.npz")
        self.assertEqual((list(got.index), got["b"], got["a"]), (["a", "b"], 0, 0.25))

    def test_sweep_then_gate_with_the_chosen_guidance(self):
        """The commands of a whole run, with the GPU steps replaced by empty files. The videos get better and move more with
        every step of the guidance: 3 wins, so 4 is made as well, and it wins or not by the movement of the true videos."""
        for true, best, more in ((0.45, 4, []), (0.32, 3, ["--rough-only"])):
            choice, first, calls = self.whole_run(true, *more)
            self.assertEqual((choice["guidance"], choice["true"], len(choice["T"])), (best, true, 5))
            made = [stage.GENERATOR, "wmgen.apply_anchor", "wmscore.score"]
            self.assertEqual([m for m, _ in calls[:first]], ["wmscore.score", *made * 5, "wmgen.v5_run"])
            self.assertEqual(len(calls), first + 1)  # resumed: only the gate is called again
            flags = calls[-1][1][calls[-1][1].index("--gen-flags") + 1]
            self.assertEqual(flags, " ".join([f"--guidance {best} --steps 30 --seed 0 --abs-mode auto", *more]))
            self.assertTrue(all(("--rough-only" in a) == bool(more) for m, a in calls if m == stage.GENERATOR))

    def test_a_guidance_that_was_chosen_before_needs_no_sweep(self):
        calls = []
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            torch.save({"args": {}}, d / "a.pt")
            argv = ["stage", "--adapter", str(d / "a.pt"), "--out", str(d / "r1s"), "--submission", str(d / "sub"), "--guidance", "0"]
            with mock.patch.object(stage, "run", lambda *cmd: calls.append(cmd)):
                with mock.patch("sys.argv", argv):
                    stage.main()
                for alone in (["--reader", str(d / "a.pt")], ["--reader-weight", "1"], ["--again-adapter", str(d / "a.pt")], ["--again-guidance", "1"],
                              ["--again-temperature", "0.8"], ["--again", "0.85", "--again-against", str(d / "a.pt")]):
                    with mock.patch("sys.argv", [*argv, *alone]), self.assertRaises(SystemExit):
                        stage.main()
            self.assertFalse((d / "r1s_guidance").exists())
            with mock.patch.object(stage, "run", lambda *cmd: calls.append(cmd)), mock.patch("sys.argv", [*argv, "--judge", "j1", "--ask-model", "--again", "0.85"]):
                stage.main()
            with mock.patch.object(stage, "run", lambda *cmd: calls.append(cmd)), mock.patch("sys.argv", [*argv, "--again", "0.85", "--again-adapter", str(d / "a.pt")]):
                stage.main()
            with mock.patch.object(stage, "run", lambda *cmd: calls.append(cmd)), \
                    mock.patch("sys.argv", [*argv, "--again", "0.85", "--again-guidance", "0.5", "--again-against", str(d / "a.pt")]):
                stage.main()
            with mock.patch.object(stage, "run", lambda *cmd: calls.append(cmd)), \
                    mock.patch("sys.argv", [*argv, "--temperature", "0.9", "--again", "0.85", "--again-temperature", "0.8"]):
                stage.main()
            finisher = (d / "a.pt").as_posix()
        (module, *cmd), (_, *twice), (_, *other), (_, *guided), (_, *cooler) = calls
        self.assertEqual(cooler[cooler.index("--gen-flags") + 1], "--guidance 0 --steps 30 --seed 0 --abs-mode auto --temperature 0.9 --again 0.85 --again-temperature 0.8")
        self.assertEqual((module, cmd[cmd.index("--gen-flags") + 1]), ("wmgen.v5_run", "--guidance 0 --steps 30 --seed 0 --abs-mode auto"))
        self.assertEqual(twice[twice.index("--gen-flags") + 1], "--guidance 0 --steps 30 --seed 0 --abs-mode auto --judge j1 --ask-model --again 0.85")
        self.assertEqual(other[other.index("--gen-flags") + 1], f"--guidance 0 --steps 30 --seed 0 --abs-mode auto --again 0.85 --again-adapter {finisher}")
        self.assertEqual(guided[guided.index("--gen-flags") + 1], f"--guidance 0 --steps 30 --seed 0 --abs-mode auto --again 0.85 --again-guidance 0.5 --again-against {finisher}")

    def whole_run(self, true: float, *more: str) -> tuple[dict, int, list]:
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
                    self.assertIn("--save-pred", args)
                    g = 0 if dst.name.startswith("true") else int(dst.name[1])
                    moves = np.zeros((16, 6))
                    moves[1:] = (0.1 * g if g else true) * 16 / 15
                    np.savez(dst.with_suffix(".idm_pred.npz"), a=moves, b=moves)
                    dst.write_text("{}")
                    pd.DataFrame({"sample_id": ["a", "b"], "dino": 0.2 - 0.01 * g, "r3d": 0.05, "action": 0.4, "user": "u"}).to_csv(
                        dst.with_suffix(".csv"), index=False)

            argv = ["stage", "--adapter", str(adapter), "--out", str(d / "gates" / "n1"), "--submission", str(d / "sub"), *more]
            with mock.patch.object(stage, "run", run), mock.patch.object(stage, "SUB64", d / "sub64"), \
                    mock.patch.object(stage, "per_window", lambda p: pd.read_csv(p).assign(T=lambda x: 0.3 * x.dino + 0.3 * x.r3d + 0.4 * x.action)), \
                    mock.patch("sys.argv", argv):
                stage.main()
                first = len(calls)
                stage.main()
            choice = json.loads((d / "gates" / "n1_guidance" / "choice.json").read_text())
            self.assertFalse((d / "gates" / "n1").exists())  # the gate job claims its own folder
        choice["true"] = round(choice["true"], 6)
        return choice, first, calls

    def test_early_look(self):
        """Two guidance values, with and without the anchor, both IDMs; a second start only reads what is there."""
        calls = []
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "sub64" / "images").mkdir(parents=True)
            for i in range(3):
                (d / "sub64" / "images" / f"{i}.png").touch()

            def run(module, *args):
                calls.append(module)
                opts = dict(zip(args[::2], args[1::2]))
                out = Path(opts["--out"])
                if module == "wmscore.score":
                    out.write_text("{}")
                    raw = "raw" in opts["--pred"].replace("\\", "/").split("/")[-2]
                    pd.DataFrame({"sample_id": ["a", "b"], "dino": [0.2, 0.3], "r3d": 0.05, "action": 0.4 + 0.1 * raw}).to_csv(
                        out.with_suffix(".csv"), index=False)
                    return
                if module == stage.GENERATOR:
                    self.assertEqual((opts["--steps"], opts["--abs-mode"], opts["--adapter"]), ("30", "auto", "a.pt"))
                out.mkdir(parents=True)
                for i in range(3):
                    (out / f"{i}.mp4").touch()

            argv = ["probe", "--adapter", "a.pt", "--out", str(d / "look")]
            with mock.patch.object(probe, "run", run), mock.patch.object(probe, "SUB64", d / "sub64"), mock.patch("sys.argv", argv):
                probe.main()
                first = len(calls)
                probe.main()
            table = pd.read_csv(d / "look" / "summary.csv", index_col=0)
        self.assertEqual(calls, ([stage.GENERATOR, "wmgen.apply_anchor"] + ["wmscore.score"] * 4) * 2)
        self.assertEqual(len(calls), first)
        self.assertEqual(list(table.index), [f"g{g} {a} {i}" for g in (0, 2) for a in ("raw", "t20") for i in ("idm_v2", "idm_v1")])
        self.assertAlmostEqual(table.loc["g2 t20 idm_v2", "T"], 0.3 * 0.25 + 0.3 * 0.05 + 0.4 * 0.4, places=4)
        self.assertAlmostEqual(table.loc["g2 raw idm_v1", "T"] - table.loc["g2 t20 idm_v1", "T"], 0.04, places=4)


if __name__ == "__main__":
    unittest.main()
