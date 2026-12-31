import contextlib
import hashlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
from PIL import Image

from tools.verify import verify_rough as vr
from tools.verify import verify_stage as vs
from tools.verify import verify_which as wh
from wmgen.c3 import hold, which, which_check

ROBOT = "bensprenger/right_arm_p_brick_in_box_with_y_noise_v0"


class RulesTest(unittest.TestCase):
    def test_the_registered_numbers(self):
        """They are written in wmgen.c3 and here, both from the text."""
        self.assertEqual(wh.ASKED, {"levels": list(which.LEVELS), "seeds": which.SEEDS, "lines": [which.FIRST, which.SECOND],
                                    "hold": {"wider": hold.WIDER, "share": hold.SHARE, "near": hold.NEAR, "same": hold.SAME}})
        self.assertEqual(wh.RULE, {"near": which_check.NEAR, "right": which_check.MIN_RIGHT, "times": which_check.TIMES, "sure": which_check.SURE})
        self.assertEqual(hashlib.sha256(Path(wh.WINDOWS).read_bytes().replace(b"\r\n", b"\n")).hexdigest(), wh.LISTED)
        self.assertTrue(vs.same_file(wh.WINDOWS, str(which_check.WINDOWS)))
        w = wh.windows()
        self.assertEqual((len(w), w.index[0], w.index[-1]), (192, "which_000000", "which_000191"))
        for mean in (-250, -200, -199, -50, -49, 10):
            self.assertEqual(wh.says([mean - 30, mean + 30]), which.says([mean - 30, mean + 30]))

    def test_the_same_verdict_as_the_check(self):
        rng, seen = np.random.default_rng(0), []
        for _ in range(200):
            n, names = 24, [f"which_{i:06d}" for i in range(24)]
            asked = pd.DataFrame({"robot": rng.choice(["bensprenger/a", "bensprenger/b", "frk2/c"], n), "episode": rng.integers(0, 6, n),
                                  "first": rng.choice([10.0, 200.0, np.nan], n, p=[0.2, 0.7, 0.1]), "second": rng.choice([10.0, 200.0], n, p=[0.8, 0.2]),
                                  "moves": rng.choice(["first", "second", "both"], n, p=[0.3, 0.5, 0.2])}, index=names)
            changed = asked.index[asked.moves != "first"]
            gain = {m: pd.Series(rng.normal(rng.choice([-0.02, 0]), 0.03, len(changed)), changed) for m in vs.IDMS}
            theirs = which_check.read(asked.assign(evidence=[[0.0] * 8] * n, first=asked["first"].fillna(np.inf)), gain)
            ours = wh.judge(asked, gain, asked.robot + " " + asked.episode.astype(str), [])
            self.assertEqual((ours["arm"]["moves_and_right"], ours["arm"]["PASS"]), (theirs["moves, and which one was right"], theirs["finds the arm"]))
            self.assertEqual((ours["T"]["PASS"], ours["accepted"]), (theirs["better"], theirs["accepted"]))
            self.assertEqual(ours["T"], ours["T_without_split"])
            for k in ("windows", "episodes", "mean", "se", "upper", *vs.IDMS):
                self.assertAlmostEqual(ours["T"][k], theirs["on - off, T"][k])
            seen.append((ours["arm"]["PASS"], ours["T"]["PASS"]))
        self.assertEqual(len(set(seen)), 4)

    def test_what_a_split_window_counts(self):
        names = [f"which_{i:06d}" for i in range(6)]
        episode = pd.Series([f"r {i}" for i in range(6)], names)
        gain = {"idm_v2": pd.Series([-0.03, -0.01, -0.02, -0.02, 0.005, -0.02], names), "idm_v1": pd.Series([-0.03, -0.03, -0.02, 0.0, 0.005, -0.02], names)}
        plain, some = wh.better(gain, episode), wh.better(gain, episode, names[:2])
        self.assertTrue(plain["PASS"])
        self.assertAlmostEqual(some["mean"], (0 + 0 - 0.02 - 0.01 + 0.005 - 0.02) / 6)
        self.assertAlmostEqual(some["idm_v2"], (0 + 0 - 0.02 - 0.02 + 0.005 - 0.02) / 6)
        self.assertEqual(wh.better(gain, episode, [names[4]]), plain)  # what a split window loses counts
        self.assertFalse(wh.better(gain, episode, [names[0], *names[2:4]])["PASS"])  # three gains are too few
        self.assertFalse(wh.better({m: g[:1] for m, g in gain.items()}, episode)["PASS"])
        asked = pd.DataFrame({"first": 200.0, "second": 10.0, "moves": "second"}, index=names)
        self.assertEqual([wh.judge(asked, gain, episode, s)["accepted"] for s in ([], [names[0], *names[2:4]])], [True, False])

    def test_which_arm_was_right(self):
        rows = [(200, 10, "second")] * 5 + [(10, 200, "second")] * 2 + [(10, 10, "second"), (np.nan, 300, "second"), (200, 10, "both"), (10, 200, "first")]
        asked = pd.DataFrame(rows, columns=["first", "second", "moves"])
        found = wh.finds(asked)
        self.assertEqual((found["PASS"], found["moves_and_right"]["second"]), (True, {"the first": 2, "the second": 5, "neither or both": 2}))
        self.assertFalse(wh.finds(asked[1:])["PASS"])  # four are too few
        self.assertFalse(wh.finds(pd.concat([asked, asked[5:6]]))["PASS"])  # and five are not twice three

    def test_when_the_model_has_to_be_asked(self):
        one = lambda better, *used: {"better": better, "arms": [{"used": u} for u in used]}
        self.assertEqual(wh.asks(one([0.1, -0.1, 0.0], 9, 5)).tolist(), [True, False, False])
        self.assertEqual(wh.asks(one([0.1, 0.2], 9, 4)).tolist(), [False, False])


class FlowTest(unittest.TestCase):
    """Six windows: the second arm moves alone in 0 to 2, both in 3, the first one in 4; in 5 nobody was asked. Our search says so too, but in
    window 2 rounding decides."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rng, self.made, names = np.random.default_rng(0), self.root / "new192", [f"which_{i:06d}" for i in range(6)]
        user, dataset = ROBOT.split("/")
        self.w = pd.DataFrame({"user": user, "dataset": dataset, "episode_index": range(6), "start_frame": 0, "video": "v", "parquet": "p"}, index=names)
        self.pictures = {i: rng.integers(0, 255, (480, 640, 3), np.uint8) for i in names}
        self.actions = {i: rng.normal(0, 5, (16, 6)).astype(np.float32) for i in names}
        known, aside = vr.fits()[ROBOT], lambda c, d: {"camera": [*c["camera"][:4], c["camera"][4] + d, *c["camera"][5:]], "zero": c["zero"], "used": 9}
        self.arms = [aside(known, 0.3), aside(known, 0.001)]
        evidence = [[40.0] * 8, [-45.0] * 8, [0.0] * 8, [-100.0] * 8, [-300.0] * 4 + [-150.0] * 4]
        self.found = {i: {**self.arms[0], "scores": [0.0, 1.0], "second": self.arms[1], "evidence": e, "moves": which.says(e)} for i, e in zip(names, evidence)}
        self.found[names[5]] = {**self.arms[0], "scores": [1.0, 0.0], "second": None}
        self.better = {i: np.full(11, 1.0) for i in names[:5]} | {names[5]: np.full(11, -1.0)}
        self.better[names[2]][7] = -0.01
        self.gain = pd.Series([-0.05, -0.04, -0.045, -0.05], names[:4])

    def write(self):
        clips, changed = self.made / "clips", [i for i in self.w.index if self.found[i].get("moves", "first") != "first"]
        for part in ("images", "actions", "gt_videos"):
            (clips / part).mkdir(parents=True)
        for i in self.w.index:
            Image.fromarray(self.pictures[i]).save(clips / "images" / f"{i}.png")
            np.save(clips / "actions" / f"{i}.npy", self.actions[i])
            (clips / "gt_videos" / f"{i}.mp4").write_text(i)
        self.w.rename_axis("sample_id").to_csv(clips / "windows.csv")
        for part, end in (("images", "png"), ("actions", "npy"), ("gt_videos", "mp4")):
            (self.made / "changed" / part).mkdir(parents=True)
            for i in changed:
                shutil.copy(clips / part / f"{i}.{end}", self.made / "changed" / part)
        dump = lambda path, x: (path.parent.mkdir(parents=True, exist_ok=True), path.write_text(json.dumps(x)))
        dump(self.made / "asked" / "cameras.json", self.found)
        for way in ("on", "off"):
            cameras = {i: self.found[i] if way == "on" else {**self.found[i], "moves": "first"} for i in changed}
            dump(self.made / way / "known.json", cameras)
            dump(self.made / way / "raw" / "cameras.json", cameras)
        place = {i: which_check.where(c, clips / "actions" / f"{i}.npy", vr.fits()[ROBOT]) for i, c in self.found.items() if "moves" in c}
        asked = pd.DataFrame({i: {"robot": ROBOT, "episode": self.w.episode_index[i], "first": a, "second": b, "evidence": self.found[i]["evidence"], "moves": self.found[i]["moves"]}
                              for i, (a, b) in place.items()}).T
        dump(self.made / "check.json", {"guidance": 1, "flags": "", **which_check.read(asked, {m: self.gain for m in vs.IDMS})})
        dump(self.root / "sweep" / "choice.json", {"guidance": 1})
        (self.root / "run").mkdir()
        (self.root / "run" / "finder.pt").write_text("finder")

    def run_it(self, change=None, seen=None):
        """-> exit code, report, the settings that were asked for. change: of the lead's files after they were written; seen: of what we find"""
        self.write()
        if change:
            change()
        wants, order = [], iter(self.w.index)
        same = lambda t: pd.DataFrame({"T": t})
        answer = lambda *_: (i := next(order)) and (*({**a, "camera": torch.tensor(a["camera"]), "zero": torch.tensor(a["zero"]), "used": torch.ones(a["used"])} for a in self.arms), (seen or self.better)[i])
        scores = {(way, m): same(self.gain * (way == "on") + 0.3) for way in ("on", "off") for m in vs.IDMS}
        with mock.patch.multiple(wh, windows=lambda: self.w.assign(robot=ROBOT), SWEEP=str(self.root / "sweep"), MODEL=str(self.root / "run" / "a.pt"), SEEN=str(self.root / "seen.json"),
                                 REPORT=str(self.root / "which.json"), recorded=lambda w: (self.pictures[w.name], self.actions[w.name])), \
             mock.patch.multiple(vr, careful=lambda *_: None, two_answers=answer, check_finder=lambda p: [], check_judge=lambda p: [], sha256=lambda p: "x",
                                 the_finder=lambda: str(self.root / "run" / "finder.pt")), \
             mock.patch.multiple(vs, SCORES=str(self.root), wait=lambda find: find() or self.fail("nothing to wait for"), give_back=lambda: None, trained_with=lambda p: {},
                                 check_settings=lambda folder, model, want, *_: wants.append((folder, want)) or [], score=lambda *_: scores), \
             mock.patch.object(wh.time, "sleep"), mock.patch.object(sys, "argv", ["x", "--made", str(self.made)]), contextlib.redirect_stdout(io.StringIO()):
            code = wh.main()
        return code, json.loads((self.root / "which.json").read_text()), wants

    def test_what_is_right_passes(self):
        code, report, wants = self.run_it()
        self.assertEqual((code, report["problems"], report["state"]), (0, [], "done"))
        names = list(self.w.index)
        self.assertEqual(report["ours"], {"asked": 5, "split": [names[2]], "rounding_decides": [names[2]], "another_answer": []})
        v = report["verdict"]
        self.assertEqual((v["arm"]["moves_and_right"]["second"]["the second"], v["arm"]["PASS"], v["T"]["PASS"], v["accepted"]), (3, False, True, False))
        self.assertAlmostEqual(v["T_without_split"]["mean"], (-0.05 - 0.04 - 0.05) / 4)
        self.assertEqual(report["for_information"]["half of the noise samples says something else"], [names[4]])
        (asked, want), (on, _), (off, last) = wants
        self.assertEqual((asked, want["guidance"], want["moves"], len(want["second"])), (str(self.made), 0, {"first": names[4:5], "second": names[:3], "both": names[3:4]}, 5))
        self.assertEqual((Path(on).name, Path(off).name, last["guidance"], "reader" in last), ("on", "off", 1, False))

    def test_what_is_wrong(self):
        names = list(self.w.index)

        def edit(files, change):
            def act():
                for path in files.split():
                    x = json.loads((self.made / path).read_text())
                    change(x)
                    (self.made / path).write_text(json.dumps(x))
            return act

        cases = {"another picture": lambda: Image.fromarray(self.pictures[names[0]]).save(self.made / "clips" / "images" / f"{names[5]}.png"),
                 "does not hold the files": lambda: (self.made / "changed" / "images" / f"{names[0]}.png").unlink(),
                 "against the rule": edit("asked/cameras.json", lambda x: x[names[4]].update(scores=[1.0, 0.5])),
                 "than the evidence says": edit("asked/cameras.json", lambda x: x[names[4]].update(evidence=[0.0] * 8)),
                 "were not made with the cameras": edit("off/known.json off/raw/cameras.json", lambda x: x[names[0]].update(moves="second")),
                 "held places": edit("on/raw/cameras.json", lambda x: x[names[0]].update(held=3)),
                 "chosen was": edit("check.json", lambda x: x.update(guidance=2)),
                 "our own steering test": edit("check.json", lambda x: x.update(flags="--reader C:/r.pt --reader-weight 1")),
                 "the first condition": edit("check.json", lambda x: x["moves, and which one was right"]["second"].update({"the first": 1})),
                 "the second condition: mean": edit("check.json", lambda x: x["on - off, T"].update(mean=-0.02)),
                 "the verdict: better": edit("check.json", lambda x: x.update(better=False))}
        for words, change in cases.items():
            with self.subTest(words):
                shutil.rmtree(self.root)
                self.root.mkdir()
                code, report, _ = self.run_it(change)
                self.assertEqual(code, 1)
                self.assertEqual([words in p for p in report["problems"]], [True], report["problems"])

    def test_another_answer(self):
        """A window that we would not ask about is split, and if there are many of them something is wrong."""
        names, no = list(self.w.index), np.full(11, -1.0)
        code, report, _ = self.run_it(seen={**self.better, names[0]: no})
        self.assertEqual((code, report["ours"]["split"], report["ours"]["another_answer"]), (0, [names[0], names[2]], names[:1]))
        shutil.rmtree(self.root)
        self.root.mkdir()
        code, report, _ = self.run_it(seen={**self.better, names[0]: no, names[5]: -no})
        self.assertEqual((code, report["ours"]["split"], len(report["problems"])), (1, [names[0], names[2]], 1))
        self.assertIn("2 of 6 pictures have another answer", report["problems"][0])


if __name__ == "__main__":
    unittest.main()
