"""The tests of rough videos (wmgen.arm.stage) with the GPU steps replaced by small files."""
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
USER = {i: f"u{k % 4}" for k, i in enumerate(IDS)}


class ArmStageTest(unittest.TestCase):
    def run_stage(self, what: str, gain: float, spread: float = 0.01, movement: float = 1.0, levels: tuple = (0, 0, 0, 0, 0, 0),
                  more: tuple = (), carried_by: tuple = (), before: float | None = None, second: list[str] | None = None) -> tuple[dict, list[str]]:
        """gain: how much lower the action error of the rough videos is in the windows that decide, in the others it is higher.
        levels: the same for the two models and three noise levels of `repaint`, on top of it. carried_by: uploaders u0 to u3 who alone
        have the gain, so much larger that the mean is the same. before: the gain of an earlier gate, whose videos have to be beaten.
        second: windows in which a new judge has chosen another arm; the others are as in the earlier gate."""
        calls, rng = [], np.random.default_rng(0)
        decides = IDS[8:] if what == "gate" else SHOWN
        again = {f"{painter}_{s}": g for (painter, s), g in zip(((p, s) for p in stage.PAINTERS for s in stage.LEVELS), levels)}
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            asked = np.zeros((16, 6), np.float32)
            asked[1:, 0] = 0.5
            for name, ids in (("full", IDS), ("sub64", SHOWN)):
                for sub in ("images", "actions"):
                    (d / name / sub).mkdir(parents=True)
                for i in ids:
                    (d / name / "images" / f"{i}.png").touch()
                    np.save(d / name / "actions" / f"{i}.npy", asked + 3)
                pd.DataFrame({"sample_id": ids, "user": [USER[i] for i in ids]}).to_csv(d / name / "windows.csv", index=False)
            for folder, ids in (("kept", IDS), ("routed", IDS[3:5])):
                (d / folder).mkdir()
                for i in ids:
                    (d / folder / f"{i}.mp4").write_text(folder)
            finder = d / "finder.pt"
            finder.touch()

            def table(ids, better):
                share = {i: 1.0 if not carried_by else 4 / len(carried_by) * (USER[i] in carried_by) for i in ids}
                return pd.DataFrame({"sample_id": ids, "user": [USER[i] for i in ids], "dino": 0.2, "r3d": 0.05,
                                     "action": [0.5 - (better * share[i] if i in decides else -0.2 * bool(better)) + spread * rng.normal() * bool(better)
                                                for i in ids]})

            def run(module, *args):
                calls.append(module)
                opts = dict(zip(args[::2], args[1::2]))
                if module in (stage.GENERATOR, "wmgen.v5_run"):
                    levels_made.append("--repaint 0.75 --painter n1" in " ".join(args))
                if module in (stage.GENERATOR, "wmgen.apply_anchor"):
                    out = Path(opts["--out"])
                    out.mkdir(parents=True)
                    ids = [p.stem for p in (Path(opts["--eval-root"]) / "images").glob("*.png")]
                    for i in ids:
                        (out / f"{i}.mp4").write_text(module)
                    if module == stage.GENERATOR:
                        finished = [i for i in (IDS[1], IDS[9]) if i in ids]
                        for i in finished:
                            (out / f"{i}.mp4").write_text("final")
                        chosen = {} if second is None else {"second": [i for i in second if i in ids]}
                        (out.parent / "gen_stats.json").write_text(json.dumps({"not_trusted": finished, "finished": finished, **chosen}))
                elif module == "wmscore.score":
                    dst, ref = Path(opts["--out"]), "reference" in Path(opts["--out"]).name
                    ids = IDS if Path(opts["--holdout"]).name == "full" else SHOWN
                    moves = np.zeros((16, 6))  # the first joint does what it is told, as far as `movement` says, and the second trembles
                    moves[1:, 0], moves[1::2, 1] = 0.4 if ref else 0.4 * movement, 0.3 if ref else 0.1
                    np.savez(dst.with_suffix(".idm_pred.npz"), **{i: moves for i in ids})
                    scores = table(ids, 0 if ref else gain + again.get(dst.parent.name, 0))
                    if second is not None and not ref:
                        old = pd.read_csv(d / "earlier" / dst.with_suffix(".csv").name)
                        scores = scores.where(scores["sample_id"].isin(second), old)
                    scores.to_csv(dst.with_suffix(".csv"), index=False)

            def earlier(folder):  # the files of a gate that has been there before, for all windows
                for part in ("full_v5", "full_v5raw"):
                    for idm in stage.IDMS:
                        moves = np.zeros((16, 6))
                        moves[1:, 0] = 0.4
                        (folder / "full" / "raw").mkdir(parents=True, exist_ok=True)
                        np.savez(folder / f"{part}_{idm}.idm_pred.npz", **{i: moves for i in IDS})
                        action = [0.5 - before + spread * rng.normal() for _ in IDS]
                        table(IDS, 0).assign(action=action).to_csv(folder / f"{part}_{idm}.csv", index=False)
                (folder / "full" / "raw" / "gen_stats.json").write_text("{}")
                return ["--against", *[str(folder)] * (2 if what == "draw" else 1)]

            def known(idm):
                x = table(IDS, 0).set_index("sample_id")
                return x.assign(visual=0.3 * x.dino + 0.3 * x.r3d, T=0.3 * x.dino + 0.3 * x.r3d + 0.4 * x.action)

            argv = ["stage", what, "--finder", str(finder), "--out", str(d / "out"), *(["--submission", str(d / "sub")] if what == "gate" else []), *more,
                    *(earlier(d / "earlier") if before is not None else [])]
            levels_made = []
            changes = {"load_action_stats": lambda: (np.zeros(6), np.ones(6)), "run": run, "FULL": d / "full", "SUB64": d / "sub64", "KEPT": d / "kept", "ROUTED": d / "routed", "baseline_full": known,
                       "FALLBACKS": {"full": d / "arm" / "reference" / "videos"}}
            with mock.patch.multiple(stage, **changes), mock.patch("wmgen.v5_run.run", run), mock.patch.object(sys, "argv", argv):
                if what == "repaint":  # works on what `look` has made
                    with mock.patch.object(sys, "argv", ["stage", "look", *argv[2:6]]):
                        stage.main()
                    calls.clear()
                stage.main()
                first = list(calls)
                stage.main()
            if what != "draw":
                self.assertEqual([p.read_text() for p in sorted((d / "arm" / "reference" / "videos").glob("*.mp4"))][2:6], ["kept", "routed", "routed", "kept"])
            for folder in d.glob("out/**/anchor_t20/videos"):  # the final video of a clip without a camera gets no second anchor
                self.assertEqual([p.read_text() for p in sorted(folder.glob("*.mp4"))][:3], ["wmgen.apply_anchor", "final", "wmgen.apply_anchor"])
            result = json.loads((d / "out" / f"{what}.json").read_text())
        self.assertEqual(calls[len(first) :], ["wmgen.v5_run"] if what == "gate" and result["PASS"] else [])  # a second start only reads what is there
        if what in ("look", "gate"):
            self.assertEqual(result["windows"], len(decides))
            self.assertEqual(set(levels_made), {"--level" in more})
        return result, first

    def test_look(self):
        r, calls = self.run_stage("look", 0.10)
        self.assertEqual((r["as_input"], r["as_candidate"], r["without_camera"]), (True, True, ["w01"]))
        self.assertAlmostEqual(r["share"], 0.8)
        self.assertAlmostEqual(r["followed"], 1)  # the arm goes as far along the commands, and that it trembles less does not count
        self.assertAlmostEqual(r["movement"], (15 * 0.4 + 8 * 0.1) / (15 * 0.4 + 8 * 0.3))
        self.assertAlmostEqual(r["T"]["mean"], -0.04, delta=0.006)
        self.assertEqual(calls, ["wmscore.score"] * 2 + [stage.GENERATOR, "wmgen.apply_anchor"] + ["wmscore.score"] * 4)
        r, _ = self.run_stage("look", 0.02)
        self.assertEqual((r["as_input"], r["as_candidate"]), (False, False))  # less than 0.015

    def test_repaint(self):
        r, calls = self.run_stage("repaint", 0.10, levels=(-0.05, 0.03, 0.02, 0, 0.05, 0))
        self.assertEqual((r["chosen"], r["as_candidate"], len(calls)), ("n1 0.75", True, 6 * 4))
        self.assertAlmostEqual(r["ways"]["n1 0.75"]["T"]["mean"], -0.02, delta=0.006)
        self.assertAlmostEqual(r["reference"]["T"]["mean"], -0.06, delta=0.006)
        for change in ({"levels": (0, 0.005, 0.005, 0, 0, 0)}, {"levels": (0, 0.05, 0, 0, 0, 0), "movement": 0.8}):  # little, less movement
            r, _ = self.run_stage("repaint", 0.10, spread=0.001, **change)
            self.assertEqual((r["best"][:4], r["chosen"], r["as_candidate"]), ("sub5", None, False), change)
        self.assertEqual(self.run_stage("repaint", -0.03, levels=(0, 0.04, 0, 0, 0, 0))[0]["as_candidate"], False)  # better than bad rough videos
        r, calls = self.run_stage("repaint", 0.10, levels=(0, 0.05, 0, 0, 0.09, 0), more=("--painters", "sub5"))
        self.assertEqual((r["chosen"], len(calls)), ("sub5 0.75", 3 * 4))

    def test_gate(self):
        r, calls = self.run_stage("gate", 0.10)
        self.assertEqual((r["PASS"], r["without_camera"], calls[-1]), (True, ["w09"], "wmgen.v5_run"))
        self.assertTrue(self.run_stage("gate", 0.10, more=("--level", "0.75", "--painter", "n1"))[0]["PASS"])
        for change in ({"gain": 0.02}, {"gain": 0.10, "spread": 1.0}, {"gain": 0.10, "movement": 0.8}):  # little, not sure, less movement
            r, calls = self.run_stage("gate", **change)
            self.assertEqual((r["PASS"], calls[-1]), (False, "wmscore.score"), change)

    def test_draw(self):
        """The network's videos as they are and drawn again, against the videos of an earlier gate."""
        r, calls = self.run_stage("draw", 0.10, levels=(0, 0, 0, 0, 0.06, 0), more=("--drawer", "p1"), before=0.10)
        self.assertEqual((r["chosen"], sorted(r["ways"])[0], len(calls)), ("n1 0.75", "alone", 7 * 4))
        self.assertAlmostEqual(r["ways"]["n1 0.75"]["T"]["mean"], -0.024, delta=0.006)
        self.assertAlmostEqual(r["ways"]["alone"]["T"]["mean"], 0, delta=0.006)
        self.assertEqual(r["others"], {})  # the same gate twice
        r, calls = self.run_stage("draw", 0.15, more=("--drawer", "p1", "--painters", "n1"), before=0.10, levels=(0, 0, 0, -0.05, -0.05, -0.05))
        self.assertEqual((r["chosen"], len(calls)), ("alone", 4 * 4))
        r, _ = self.run_stage("draw", 0.105, spread=0.001, more=("--drawer", "p1", "--painters", "n1"), before=0.10)
        self.assertEqual(r["chosen"], None)

    def test_gate_against_an_earlier_one(self):
        r, calls = self.run_stage("gate", 0.15, more=("--drawer", "p1"), before=0.10)
        self.assertEqual((r["PASS"], r["flags"][-2:], calls[-1]), (True, ["--drawer", "p1"], "wmgen.v5_run"))
        self.assertAlmostEqual(r["against"]["T"]["mean"], -0.02, delta=0.006)
        self.assertAlmostEqual(r["T"]["mean"], -0.06, delta=0.006)
        r, calls = self.run_stage("gate", 0.10, more=("--drawer", "p1"), before=0.10)  # good, but not better
        self.assertEqual((r["PASS"], calls[-1]), (False, "wmscore.score"))

    def test_gate_of_a_new_judge(self):
        """Only the windows with another arm than before count against the earlier gate, and there have to be some of them."""
        more = ("--judge", "j1", "--like", "r0_n1", "--level", "0.75", "--painter", "n1")
        r, calls = self.run_stage("gate", 0.20, more=more, before=0.10, second=[*IDS[2:4], *IDS[10:15]])
        self.assertEqual((r["PASS"], r["flags"][2:6], calls[-1]), (True, list(more[:4]), "wmgen.v5_run"))
        self.assertEqual((r["other_arm"]["windows"], r["other_arm"]["sure"]), (IDS[10:15], True))
        self.assertAlmostEqual(np.mean(list(r["other_arm"]["T"].values())), -0.04, delta=0.01)
        self.assertGreater(r["against"]["T"]["mean"] + stage.SURE * r["against"]["T"]["se"], -0.02)
        for change in ({"second": IDS[10:13]}, {"second": IDS[10:15], "gain": 0.09}, {"second": IDS[10:14], "spread": 0.4}):  # few, worse, not sure
            r, calls = self.run_stage("gate", **{"gain": 0.20, "more": more, "before": 0.10, **change})
            self.assertEqual((r["PASS"], r["other_arm"]["sure"], calls[-1]), (False, False, "wmscore.score"), change)

    def test_a_drawer_changes_all_windows(self):
        """With a new network that draws, all windows have to be better than those of the earlier gate, also if the judge is new as well."""
        more = ("--drawer", "p1", "--judge", "j1")
        r, calls = self.run_stage("gate", 0.20, more=more, before=0.10, second=IDS[10:15])  # the other eleven are as before
        self.assertEqual((r["PASS"], "other_arm" in r, calls[-1]), (r["against"]["T"]["mean"] + stage.SURE * r["against"]["T"]["se"] < 0, False, "wmgen.v5_run" if r["PASS"] else "wmscore.score"))
        r, calls = self.run_stage("gate", 0.20, more=more, before=0.10, second=IDS[10:12])  # so few that the mean of all is not sure
        self.assertEqual((r["PASS"], "other_arm" in r, calls[-1]), (False, False, "wmscore.score"))
        self.assertTrue(self.run_stage("gate", 0.20, more=more, before=0.10, second=IDS)[0]["PASS"])

    def test_few_windows(self):
        x = pd.Series([-0.03, -0.01, -0.02, -0.04])  # 3.9 standard errors
        self.assertTrue(stage.surely_lower_few(x))
        self.assertFalse(stage.surely_lower_few(x[:3]))
        self.assertFalse(stage.surely_lower_few(x + 0.005))  # 3.1, and four windows need 3.2

    def test_a_gain_from_one_uploader_does_not_pass(self):
        r, _ = self.run_stage("gate", 0.10, carried_by=("u0",))
        self.assertEqual((r["PASS"], r["uploaders"], stage.surely_lower(r["T"])), (False, 4, True))
        self.assertLess(r["T"]["ci95"][1], 0)
        self.assertGreaterEqual(r["T"]["uploaders_ci95"][1], -1e-3)
        self.assertTrue(self.run_stage("gate", 0.10, carried_by=("u0", "u1", "u2"))[0]["PASS"])


if __name__ == "__main__":
    unittest.main()
