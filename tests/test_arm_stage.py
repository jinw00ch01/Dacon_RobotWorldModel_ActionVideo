"""The two tests of rough videos (wmgen.arm.stage) with the GPU steps replaced by small files."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from wmgen.arm import stage

IDS = [f"w{i:02d}" for i in range(24)]
SHOWN = IDS[:8]  # the windows of `look`


class ArmStageTest(unittest.TestCase):
    def run_stage(self, what: str, gain: float, spread: float = 0.01, movement: float = 1.0, levels: tuple = (0, 0, 0),
                  more: tuple = ()) -> tuple[dict, list[str]]:
        """gain: how much lower the action error of the rough videos is in the windows that decide, in the others it is higher.
        levels: the same for the three noise levels of `repaint`, on top of it."""
        calls, rng = [], np.random.default_rng(0)
        decides = IDS[8:] if what == "gate" else SHOWN
        again = {f"level{s}": g for s, g in zip(stage.LEVELS, levels)}
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for name, ids in (("full", IDS), ("sub64", SHOWN)):
                (d / name / "images").mkdir(parents=True)
                for i in ids:
                    (d / name / "images" / f"{i}.png").touch()
                pd.DataFrame({"sample_id": ids}).to_csv(d / name / "windows.csv", index=False)
            for folder, ids in (("kept", IDS), ("routed", IDS[3:5])):
                (d / folder).mkdir()
                for i in ids:
                    (d / folder / f"{i}.mp4").write_text(folder)
            finder = d / "finder.pt"
            finder.touch()

            def table(ids, better):
                return pd.DataFrame({"sample_id": ids, "user": "u", "dino": 0.2, "r3d": 0.05,
                                     "action": [0.5 - (better if i in decides else -0.2 * bool(better)) + spread * rng.normal() * bool(better) for i in ids]})

            def run(module, *args):
                calls.append(module)
                opts = dict(zip(args[::2], args[1::2]))
                if module in (stage.GENERATOR, "wmgen.v5_run"):
                    levels_made.append("--repaint 0.75" in " ".join(args))
                if module in (stage.GENERATOR, "wmgen.apply_anchor"):
                    out = Path(opts["--out"])
                    out.mkdir(parents=True)
                    ids = [p.stem for p in (Path(opts["--eval-root"]) / "images").glob("*.png")]
                    for i in ids:
                        (out / f"{i}.mp4").touch()
                    (out.parent / "gen_stats.json").write_text(json.dumps({"not_trusted": [IDS[1], IDS[9]]}))
                elif module == "wmscore.score":
                    dst, ref = Path(opts["--out"]), "reference" in Path(opts["--out"]).name
                    ids = IDS if Path(opts["--holdout"]).name == "full" else SHOWN
                    moves = np.zeros((16, 6))
                    moves[1:] = 0.3 if ref else 0.3 * movement
                    np.savez(dst.with_suffix(".idm_pred.npz"), **{i: moves for i in ids})
                    table(ids, 0 if ref else gain + again.get(dst.parent.name, 0)).to_csv(dst.with_suffix(".csv"), index=False)

            def known(idm):
                x = table(IDS, 0).set_index("sample_id")
                return x.assign(visual=0.3 * x.dino + 0.3 * x.r3d, T=0.3 * x.dino + 0.3 * x.r3d + 0.4 * x.action)

            argv = ["stage", what, "--finder", str(finder), "--out", str(d / "out"), *(["--submission", str(d / "sub")] if what == "gate" else []), *more]
            levels_made = []
            changes = {"run": run, "FULL": d / "full", "SUB64": d / "sub64", "KEPT": d / "kept", "ROUTED": d / "routed", "baseline_full": known,
                       "FALLBACKS": {"full": d / "arm" / "reference" / "videos"}}
            with mock.patch.multiple(stage, **changes), mock.patch("wmgen.v5_run.run", run), mock.patch.object(sys, "argv", argv):
                if what == "repaint":  # works on what `look` has made
                    with mock.patch.object(sys, "argv", ["stage", "look", *argv[2:]]):
                        stage.main()
                    calls.clear()
                stage.main()
                first = list(calls)
                stage.main()
            self.assertEqual([p.read_text() for p in sorted((d / "arm" / "reference" / "videos").glob("*.mp4"))][2:6], ["kept", "routed", "routed", "kept"])
            result = json.loads((d / "out" / f"{what}.json").read_text())
        self.assertEqual(calls[len(first) :], ["wmgen.v5_run"] if what == "gate" and result["PASS"] else [])  # a second start only reads what is there
        if what != "repaint":
            self.assertEqual(result["windows"], len(decides))
            self.assertEqual(set(levels_made), {bool(more)})
        return result, first

    def test_look(self):
        r, calls = self.run_stage("look", 0.10)
        self.assertEqual((r["as_input"], r["as_candidate"], r["without_camera"]), (True, True, ["w01"]))
        self.assertAlmostEqual(r["T"]["mean"], -0.04, delta=0.006)
        self.assertEqual(calls, ["wmscore.score"] * 2 + [stage.GENERATOR, "wmgen.apply_anchor"] + ["wmscore.score"] * 4)
        r, _ = self.run_stage("look", 0.02)
        self.assertEqual((r["as_input"], r["as_candidate"]), (False, False))  # less than 0.015

    def test_repaint(self):
        r, calls = self.run_stage("repaint", 0.10, levels=(-0.05, 0.05, 0.02))
        self.assertEqual((r["level"], len(calls)), (0.75, 3 * 4))
        self.assertAlmostEqual(r["levels"]["0.75"]["T"]["mean"], -0.02, delta=0.006)
        for change in ({"levels": (0, 0.005, 0.005)}, {"levels": (0, 0.05, 0), "movement": 0.8}):  # little, less movement
            self.assertIsNone(self.run_stage("repaint", 0.10, spread=0.001, **change)[0]["level"], change)

    def test_gate(self):
        r, calls = self.run_stage("gate", 0.10)
        self.assertEqual((r["PASS"], r["without_camera"], calls[-1]), (True, ["w09"], "wmgen.v5_run"))
        self.assertTrue(self.run_stage("gate", 0.10, more=("--level", "0.75"))[0]["PASS"])
        for change in ({"gain": 0.02}, {"gain": 0.10, "spread": 1.0}, {"gain": 0.10, "movement": 0.8}):  # little, not sure, less movement
            r, calls = self.run_stage("gate", **change)
            self.assertEqual((r["PASS"], calls[-1]), (False, "wmscore.score"), change)


if __name__ == "__main__":
    unittest.main()
