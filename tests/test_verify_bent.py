import contextlib
import copy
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

from tools.verify import verify_bent as vb
from tools.verify import verify_rough as vr
from tools.verify import verify_stage as vs
from tools.verify import verify_which as wh
from wmgen.arm import solid, which
from wmgen.c3 import hold, which_check

ROBOT = "bensprenger/right_arm_p_brick_in_box_with_y_noise_v0"
YES, NO, CLOSE = [[0.4, 0.05], [0.72, 0.05]], [[0.6, 0.05], [0.5, 0.05]], [[0.4, 0.05], [0.61, 0.05]]
BOTH = [[0.58, 0.05], [0.8, 0.05]]  # one robot twice, in the two halves of a stereo picture


class RulesTest(unittest.TestCase):
    def test_the_registered_numbers(self):
        """They are written in wmgen and here, both from the text."""
        self.assertEqual(vb.RULE, {"near": which_check.NEAR, "right": which_check.BENT_RIGHT, "times": which_check.BENT_TIMES, "sure": which_check.SURE,
                                   "alike": which.ALIKE, "clearly": which.CLEARLY, "as_big": which.AS_BIG, "close": which_check.CLOSE})
        self.assertEqual(vb.rule({})["hold"], {"wider": hold.WIDER, "share": hold.SHARE, "near": hold.NEAR, "same": hold.SAME})
        self.assertEqual(wh.hashlib.sha256(Path(vb.WINDOWS).read_bytes().replace(b"\r\n", b"\n")).hexdigest(), vb.LISTED)
        w = wh.windows(vb.WINDOWS)
        self.assertEqual((len(w), w.index[-1], int((w.robot == ROBOT).sum())), (168, "which_000167", 72))
        self.assertFalse(set(zip(w.robot, w.episode_index)) & set(zip(*(wh.windows(Path(vb.WINDOWS).with_name("holdout_v1_val_windows.csv"))[k] for k in ("robot", "episode_index")))))

    def test_the_same_choice_as_the_generator(self):
        """And the same windows in which the choice is close."""
        rng, seen, said = np.random.default_rng(0), set(), {}
        for n in range(300):
            fits = [(float(a), float(b)) for a, b in zip(rng.uniform(0.3, 0.8, 2), rng.choice([0.01, 0.02, 0.05], 2))]
            self.assertEqual(vb.second(fits), which.second_moves(fits))
            seen.add((vb.second(fits), vb.ahead(fits) > 0))
            said[f"which_{n:06d}"] = {"robot": ROBOT, "episode": n, "first": 200.0, "second": 10.0, "fit first": fits[0][0], "fit second": fits[1][0],
                                      "moves": "second" if vb.second(fits) else "first", "sure": vb.second(fits, vb.RULE["close"])}
        self.assertEqual(len(seen), 3)
        said = pd.DataFrame.from_dict(said, orient="index")
        changed = said[said.moves == "second"]
        theirs = which_check.read(said, {"v": pd.Series(-0.1, changed.index)}, which_check.BENT_RIGHT, which_check.BENT_TIMES)["close to the line"]
        self.assertEqual(theirs, sorted(changed.index[~changed.sure]))
        self.assertTrue(4 < len(theirs) < len(changed) - 4)
        self.assertEqual([vb.second(YES, 0.02), vb.second(CLOSE), vb.second(CLOSE, 0.02), vb.second(BOTH)], [True, True, False, False])
        self.assertEqual([vb.second([[x, 0.05], [0.9, 0.05]], 0.02) for x in (0.47, 0.49, 0.51)], [True, False, False])

    def test_the_same_verdict_as_the_check(self):
        """For the answers of the generator alone. Ours have to pass the first condition too."""
        rng, seen = np.random.default_rng(0), []
        for _ in range(200):
            n = 40
            asked = pd.DataFrame({"robot": rng.choice(["bensprenger/a", "bensprenger/b", "frk2/c"], n), "episode": rng.integers(0, 9, n), "first": rng.choice([10.0, 200.0], n, p=[0.1, 0.9]),
                                  "second": rng.choice([10.0, 200.0], n, p=[0.8, 0.2]), "ahead": rng.choice([-0.1, 0.01, 0.1], n, p=[0.5, 0.1, 0.4])}, index=[f"which_{i:06d}" for i in range(n)])
            asked["moves"] = np.where(asked.ahead > 0, "second", "first")
            changed, episode = asked.index[asked.moves == "second"], asked.robot + " " + asked.episode.astype(str)
            gain = {m: pd.Series(rng.normal(rng.choice([-0.03, 0]), 0.04, len(changed)), changed) for m in vs.IDMS}
            theirs = which_check.read(asked.assign(**{"fit first": 0.4, "fit second": 0.6 + asked.ahead}), gain, which_check.BENT_RIGHT, which_check.BENT_TIMES)
            ours = vb.judge({"generator, usual": asked}, gain, episode, sorted(theirs["close to the line"]))
            self.assertEqual((ours["arm, generator, usual"]["moves_and_right"], ours["arm, generator, usual"]["PASS"]), (theirs["moves, and which one was right"], theirs["finds the arm"]))
            self.assertAlmostEqual(ours["T_without_unsure"]["upper"], theirs["upper without their gains"])
            self.assertEqual(ours["T"]["PASS"] and ours["T_without_unsure"]["upper"] < 0, theirs["better"])
            strict = all(ours["T_without_unsure"][m] < 0 for m in vs.IDMS)  # we ask for the means of the two IDMs there too
            self.assertEqual(ours["accepted"], theirs["accepted"] and strict)
            seen.append((theirs["finds the arm"], theirs["better"]))
            self.assertFalse(vb.judge({"generator, usual": asked, "ours, usual": asked[:0]}, gain, episode, [])["accepted"])
        self.assertEqual(len(set(seen)), 4)

    def test_the_same_places_as_the_check(self):
        """The robot's own camera was found with the usual joints, the two arms with those that are asked for."""
        known, a = vr.fits()[ROBOT], np.random.default_rng(0).normal([0, 120, 120, 50, 0, 10], 5, (16, 6)).astype(np.float32)
        other = lambda c: which_check.measured(c) + torch.tensor([10.0, 0, 0, 0, 0, 0])  # counts the first joint from another zero
        arms = [known, {**known, "zero": [known["zero"][0] - 10, *known["zero"][1:]]}]
        with tempfile.TemporaryDirectory() as tmp:
            np.save(path := Path(tmp) / "a.npy", a)
            for by, near in ((None, 0), (other, 1)):
                ours, theirs = wh.places(a, arms, known, by), which_check.where({**arms[0], "second": arms[1]}, path, known, *([by] if by else []))
                np.testing.assert_allclose(ours, theirs, atol=0.06)
                self.assertEqual([x < 0.1 for x in ours], [near == 0, near == 1])

    def test_what_moves_follows_from_the_rule(self):
        far = {"camera": [0.0] * 7, "zero": [0.0] * 6, "used": 9}
        one = lambda fits, moves, used=9: {**far, "used": used, "fits": fits, "second": far if fits else None, "moves": moves}
        good = {"a": one(YES, "second"), "b": one(NO, "first"), "c": one([], "first", 3), "d": one([[0.4, 0.05], [0.6, 0.05]], "second"), "e": one([[0.4, 0.05], [0.6, 0.05]], "first"),
                "f": one([[0.4, 0.05], [0.9, 0.01]], "first")}  # d and e: rounded to the line itself; f: what is left of the first arm
        self.assertEqual(vb.check_found(good, "usual"), [])
        for bad in (one(YES, "first"), one(NO, "second"), one(BOTH, "second"), one([], "second"), one(YES, "second", 4), {**one(YES, "second"), "second": None}, {**one([], "first"), "second": far}, one(good["f"]["fits"], "second")):
            self.assertIn("in 1 windows, e.g. ['x']", vb.check_found({**good, "x": bad}, "usual")[0])

    def test_our_own_look(self):
        """Only where enough points agree with both arms, and more than once where the choice is close."""
        q, small = torch.zeros(6, dtype=torch.float64), np.zeros((240, 320, 3), np.uint8)
        for used, says, times in ((5, YES, 1), (5, CLOSE, vb.SEEDS), (4, YES, 0)):
            pictures, seeds = [], []
            found = [{"camera": torch.full((7,), float(k), dtype=torch.float64), "zero": torch.ones(6, dtype=torch.float64), "used": torch.arange(9) < u} for k, u in ((1, 9), (2, used))]
            looker = mock.Mock(answer=lambda picture, _: pictures.append(picture) or found[len(pictures) - 1])

            def align(model, two, q0, cameras, seed, **how):
                self.assertEqual((len(two), q0.tolist(), cameras[:, 0].tolist(), how), (2, [[1.0] * 6] * 2, [1.0, 2.0], solid.QUICK))
                seeds.append(seed)

            with mock.patch("wmgen.arm.look.wiped", lambda picture, q, r: small if r is found[0] else self.fail("not the first arm")), \
                    mock.patch.multiple(solid, align=align, agreement=lambda *_: [tuple(x) for x in says]):
                one = vb.answers(looker, None, np.ones((480, 640, 3), np.uint8), q)
            self.assertEqual((one["fits"], seeds, [r["used"] for r in one["arms"]]), ([says] * times, list(range(times)), [9, used]))
            self.assertEqual((pictures[0].shape, pictures[1] is small), ((480, 640, 3), True))

    def test_a_look_that_goes_on(self):
        """What was found is not looked for again. The model is brought there as often as the rule asks for now."""
        q, arm = torch.zeros(6, dtype=torch.float64), {"camera": [1.0] * 7, "zero": [0.0] * 6, "used": 9}
        for fits, more in (([YES], 0), ([CLOSE], vb.SEEDS - 1), ([CLOSE] * vb.SEEDS, 0), ([BOTH], 0), ([[[0.52, 0.05], [0.9, 0.05]]], vb.SEEDS - 1), ([], 1)):
            seeds = []
            with mock.patch.multiple(solid, align=lambda *_, seed, **how: seeds.append(seed), agreement=lambda *_: [tuple(x) for x in YES]):
                one = vb.answers(None, None, None, q, {"arms": [arm, arm], "fits": fits})
            self.assertEqual((one["fits"], seeds, one["arms"]), (fits + [YES] * more, list(range(len(fits), len(fits) + more)), [arm, arm]))
            self.assertFalse(vb.missing(**one))


class FlowTest(unittest.TestCase):
    """Fourteen windows of ten episodes: in the first ten the second arm moves, rightly; in two the first one does, rightly too; in the last two there
    is nothing to ask. Our own search says so too, and in one of the ten the choice is close."""

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        rng, self.made, self.names = np.random.default_rng(0), self.root / "r1n", [f"which_{i:06d}" for i in range(14)]
        user, dataset = ROBOT.split("/")
        self.w = pd.DataFrame({"user": user, "dataset": dataset, "episode_index": [i % 10 for i in range(14)], "start_frame": 0, "video": "v", "parquet": "p"}, index=self.names)
        self.pictures = {i: rng.integers(0, 255, (48, 64, 3), np.uint8) for i in self.names}
        self.actions = {i: rng.normal(0, 5, (16, 6)).astype(np.float32) for i in self.names}
        known, aside = vr.fits()[ROBOT], lambda c, d: {"camera": [*c["camera"][:4], c["camera"][4] + d, *c["camera"][5:]], "zero": c["zero"], "used": 9}
        away, there = aside(known, 0.3), aside(known, 0.001)
        self.found, self.seen = {}, {}
        for k, i in enumerate(self.names):
            arms, fits = ([away, there], YES) if k < 10 else ([there, away], NO)
            asked = k < 12
            self.found[i] = {**arms[0], "fits": fits if asked else [], "second": arms[1] if asked else None, "moves": "second" if k < 10 else "first"}
            self.seen[i] = {"arms": [arms[0], arms[1] if asked else {**arms[1], "used": 4}], "fits": [fits] if asked else []}
        self.seen[self.names[2]]["fits"] = [CLOSE] * vb.SEEDS
        self.gain = pd.Series(-0.05 + rng.normal(0, 0.01, 10), self.names[:10])

    def write(self):
        clips, changed = self.made / "clips", self.names[:10]
        ends = {"images": "png", "actions": "npy", "gt_videos": "mp4"}
        for part in ends:
            (clips / part).mkdir(parents=True)
            (self.made / "changed" / part).mkdir(parents=True)
        for i in self.names:
            Image.fromarray(self.pictures[i]).save(clips / "images" / f"{i}.png")
            np.save(clips / "actions" / f"{i}.npy", self.actions[i])
            (clips / "gt_videos" / f"{i}.mp4").write_text(i)
            for part, end in ends.items() if i in changed else ():
                shutil.copy(clips / part / f"{i}.{end}", self.made / "changed" / part)
        self.w.rename_axis("sample_id").to_csv(clips / "windows.csv")
        dump = lambda path, x: (path.parent.mkdir(parents=True, exist_ok=True), path.write_text(json.dumps(x)))
        dump(self.made / "asked" / "cameras.json", self.found)
        dump(self.made / "asked_joints.json", self.found)
        for way in ("on", "off"):
            cameras = {i: self.found[i] if way == "on" else {**self.found[i], "moves": "first"} for i in changed}
            dump(self.made / way / "known.json", cameras)
            dump(self.made / way / "raw" / "cameras.json", cameras)
        asked = which_check.table(self.found, clips, True)
        least = which_check.BENT_RIGHT, which_check.BENT_TIMES
        dump(self.made / "check.json", {"guidance": 2, "flags": "", **which_check.read(asked, {m: self.gain for m in vs.IDMS}, *least), "with the joints of the network": which_check.counted(asked, *least)})
        (self.root / "run").mkdir()
        (self.root / "run" / "finder.pt").write_text("finder")

    def run_it(self, change=None, seen=None, rounded=None):
        """-> exit code, report, the settings that were asked for. change: of the lead's files after they were written; seen: what we find, by window,
        and by (window, kind of joints) where that matters; rounded: and with a network that rounds, where we look again"""
        self.write()
        if change:
            change()
        wants, order, seen = [], iter([(i, kind) for i in self.names for kind in vb.KINDS]), seen or self.seen
        scores = {(way, m): pd.DataFrame({"T": self.gain * (way == "on") + 0.3}) for way in ("on", "off") for m in vs.IDMS}
        mine = lambda i, kind: seen.get((i, kind), seen[i])
        ours = lambda looker, *_: copy.deepcopy(rounded if looker.rounds else mine(*next(order)))
        with mock.patch.multiple(vb, tools=lambda: (mock.Mock(rounds=False), None), ways=lambda: dict.fromkeys(vb.KINDS), answers=ours, SEEN=str(self.root / "seen.json"), REPORT=str(self.root / "bent.json"), FILES={vb.SOLID: "x"}), \
             mock.patch.multiple(wh, windows=lambda _: self.w.assign(robot=ROBOT), MODEL=str(self.root / "run" / "a.pt"), recorded=lambda w: (self.pictures[w.name], self.actions[w.name])), \
             mock.patch.multiple(vr, check_finder=lambda p: [], sha256=lambda p: "x", the_finder=lambda: str(self.root / "run" / "finder.pt")), \
             mock.patch.multiple(vs, SCORES=str(self.root), wait=lambda find: find() or self.fail("nothing to wait for"), give_back=lambda: None, trained_with=lambda p: {},
                                 check_settings=lambda folder, model, want, *_: wants.append((Path(folder).name, want)) or [], score=lambda *_: scores), \
             mock.patch.object(vb.time, "sleep"), mock.patch.object(sys, "argv", ["x", "--made", str(self.made)]), contextlib.redirect_stdout(io.StringIO()):
            code = vb.main()
        return code, json.loads((self.root / "bent.json").read_text()), wants

    def again(self, **how):
        shutil.rmtree(self.root)
        self.root.mkdir()
        return self.run_it(**how)

    def test_what_is_right_passes(self):
        code, report, wants = self.run_it()
        self.assertEqual((code, report["problems"], report["state"], report["unsure"]), (0, [], "done", [self.names[2]]))
        v = report["verdict"]
        self.assertEqual({k: x["PASS"] for k, x in v.items() if k != "accepted"}, dict.fromkeys(["arm, generator, usual", "arm, ours, usual", "arm, generator, network", "arm, ours, network", "T", "T_without_unsure"], True))
        self.assertTrue(v["accepted"])
        self.assertEqual((v["arm, ours, usual"]["moves_and_right"]["second"]["the second"], v["T"]["windows"], v["T"]["episodes"]), (10, 10, 10))
        self.assertAlmostEqual(v["T_without_unsure"]["mean"], self.gain.drop(self.names[2]).sum() / 10)
        ours = report["ours"]["usual"]
        self.assertEqual((ours["asked"], ours["the generator asked"], ours["rounding"], ours["other"]), (12, 12, [], []))
        self.assertEqual({k: round(x, 6) for k, x in ours["how far the lines are passed, from the generator's"].items()}, {"median": 0.0, "largest": 0.09, "above CLOSE": 1})
        (asked, want), (on, _), (off, last) = wants
        self.assertEqual((asked, on, off, want["guidance"], last["guidance"], "which_arm" in last), ("r1n", "on", "off", 0, 2, False))
        self.assertEqual((want["which_arm"]["second"], want["which_arm"]["two"]), (self.names[:10], self.names[:12]))

    def test_what_is_wrong(self):
        names = self.names

        def edit(files, change):
            def act():
                for path in files.split():
                    x = json.loads((self.made / path).read_text())
                    change(x)
                    (self.made / path).write_text(json.dumps(x))
            return act

        cases = {"another picture": lambda: Image.fromarray(self.pictures[names[0]]).save(self.made / "clips" / "images" / f"{names[13]}.png"),
                 "does not hold the files": lambda: (self.made / "changed" / "images" / f"{names[0]}.png").unlink(),
                 "network joints: what moves": edit("asked_joints.json", lambda x: x[names[11]].update(fits=YES)),
                 "were not made with the cameras": edit("off/known.json off/raw/cameras.json", lambda x: x[names[0]].update(moves="second")),
                 "held places": edit("on/raw/cameras.json", lambda x: x[names[0]].update(held=3)),
                 "made with guidance 1": edit("check.json", lambda x: x.update(guidance=1)),
                 "flags '--jump 1'": edit("check.json", lambda x: x.update(flags="--jump 1")),
                 "the first condition, usual": edit("check.json", lambda x: x["moves, and which one was right"]["second"].update({"the first": 1})),
                 "the first condition, network": edit("check.json", lambda x: x["with the joints of the network"].update({"finds the arm": False})),
                 "the second condition: mean": edit("check.json", lambda x: x["on - off, T"].update(mean=-0.02))}
        for words, change in cases.items():
            with self.subTest(words):
                code, report, _ = self.again(change=change)
                self.assertEqual((code, [words in p for p in report["problems"]]), (1, [True]), report["problems"])

    def test_our_own_answers_count(self):
        """Three of the ten second arms are not taken by us: seven are too few. Their gains count as none, and if there are many of them something is wrong."""
        names, no = self.names, {**self.seen[self.names[0]], "fits": [NO]}
        some = {**self.seen, **{i: no for i in names[3:6]}}
        code, report, _ = self.again(seen=some, rounded=no)
        v, unsure = report["verdict"], names[2:6]
        self.assertEqual((code, v["accepted"], v["arm, generator, usual"]["PASS"], v["arm, ours, usual"]["PASS"], v["T"]["PASS"]), (1, False, True, False, True))
        self.assertEqual((report["unsure"], report["ours"]["usual"]["other"]), (unsure, names[3:6]))
        self.assertAlmostEqual(v["T_without_unsure"]["mean"], self.gain.drop(unsure).sum() / 10)
        self.assertEqual(["the lead accepts the rule, we do not" in p for p in report["problems"]], [False, False, True])
        self.assertTrue(all("3 of 14 pictures have another answer here" in p for p in report["problems"][:2]))
        close = {**self.seen[names[2]]}
        self.assertEqual(self.again(seen={**self.seen, (names[4], "network"): close})[1]["unsure"], [names[2]])  # the videos were made with the usual joints
        self.assertEqual(self.again(seen={**self.seen, (names[4], "usual"): close})[1]["unsure"], [names[2], names[4]])
        report = self.again(seen=some, rounded=self.seen[names[0]])[1]  # what the GPU rounds explains them, but they stay unsure
        self.assertEqual((report["ours"]["usual"]["rounding"], report["ours"]["usual"]["other"], report["unsure"], len(report["problems"])), (names[3:6], [], unsure, 1))

    def test_a_test_in_which_nothing_changes(self):
        """The finder is right everywhere: there are no videos, and the rule is not taken."""
        for i in self.names[:10]:
            self.found[i] = {**self.found[self.names[10]]}
            self.seen[i] = self.seen[self.names[10]]
        self.gain = self.gain[:0]

        def none():
            [shutil.rmtree(self.made / way) for way in ("on", "off")]
            for part in ("images", "actions", "gt_videos"):
                [f.unlink() for f in (self.made / "changed" / part).iterdir()]

        code, report, wants = self.run_it(none)
        self.assertEqual((code, report["problems"], report["verdict"]["accepted"], len(wants)), (0, [], False, 1))


if __name__ == "__main__":
    unittest.main()
