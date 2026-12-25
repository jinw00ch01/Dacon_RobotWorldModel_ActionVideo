import argparse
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

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from tests.test_arm import REST, camera_above, painted
from tools.verify import verify_rough as vr
from tools.verify import verify_stage as vs
from wmgen.arm import finder, gen, learn, paint, rough, stage
from wmgen.c3.pose import measured
from wmgen.conventions import to_older
from wmgen.mirrored import turn_round
from wmgen.video_io import write_mp4

IDS = [f"hold_{i:06d}" for i in range(192)]
WHO = pd.DataFrame({"robot": [f"r{i % 12}" for i in range(192)], "user": [f"u{i % 6}" for i in range(192)]}, index=IDS)


def table(rng, better=0.0, noise=0.05):
    d = pd.DataFrame({"dino": 0.2 + noise * rng.normal(size=192), "r3d": 0.06 + noise / 4 * rng.normal(size=192),
                      "action": 0.5 - better + noise * rng.normal(size=192)}, index=IDS)
    d["visual"] = 0.3 * d.dino + 0.3 * d.r3d
    return d.assign(T=d.visual + 0.4 * d.action)


def commanded(ids):
    """All commands go up by the same amount every frame, and all joints together."""
    return np.repeat(np.repeat(np.linspace(0, 2, 16)[None, :, None], 6, 2), len(ids), 0)


def reads(sizes):
    """{clip: readings} with this movement; they follow the commands exactly."""
    return {i: m * commanded([i])[0] / commanded([i]).mean() + 1 for i, m in sizes.items()}


def summed(read):
    """What wmgen.arm.stage keeps of these readings (`motion`)."""
    x, told = np.stack([v - v[:1] for v in read.values()]), commanded(list(read))
    return pd.DataFrame({"along": (x * told).sum((1, 2)), "asked": (told**2).sum((1, 2)), "moved": np.abs(x).mean((1, 2))}, list(read))


@mock.patch.object(vr, "DRAWS", 200)
@mock.patch.object(vr, "commanded", commanded)
class RulesTest(unittest.TestCase):
    """The rules were written twice, in wmgen.arm.stage and in verify_rough; both must read the same scores the same way."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        windows = Path(folder.name) / stage.FULL.name
        windows.mkdir()
        WHO.reset_index(names="sample_id").to_csv(windows / "windows.csv", index=False)
        patch = mock.patch.object(stage, "FULL", windows)  # where it reads the uploaders
        self.addCleanup(patch.stop)
        patch.start()

    def test_look_and_gate(self):
        rng, seen = np.random.default_rng(0), {"look": set(), "gate": set()}
        for i in range(60):
            base = {m: table(rng) for m in vs.IDMS}
            gain, noise = rng.uniform(0, 0.12), rng.choice([0.02, 0.3])
            found = {m: base[m] + 0 for m in vs.IDMS}
            for m in vs.IDMS:
                found[m]["action"] -= gain + noise * rng.normal(size=192)
                found[m]["dino"] += rng.normal(0, 0.01)
                found[m]["visual"] = 0.3 * found[m].dino + 0.3 * found[m].r3d
                found[m]["T"] = found[m].visual + 0.4 * found[m].action
            found["idm_v1"]["visual"] = found["idm_v2"]["visual"]
            usual = pd.Series(rng.uniform(0.2, 0.4, 192), IDS)
            moved = reads(usual * rng.uniform(0.8, 1.2))
            moved, usual = {i: x + rng.normal(0, 0.1, x.shape) for i, x in moved.items()}, reads(usual)
            for what, ids in (("look", IDS[:64]), ("gate", IDS[64:])):
                ours, theirs = vr.compare(found, base, moved, usual, ids, WHO), stage.differences(found, base, summed(moved), summed(usual), ids)
                for k in ("T", "visual", "action_idm_v1", "action_idm_v2"):
                    self.assertAlmostEqual(ours[k]["mean"], theirs[k]["mean"])
                    self.assertAlmostEqual(ours[k]["windows"]["se"], theirs[k]["se"])
                    for unit, name in (("windows", "ci95"), ("uploaders", "uploaders_ci95")):
                        width = np.ptp(theirs[k][name])
                        np.testing.assert_allclose(ours[k][unit]["range"], theirs[k][name], atol=0.35 * width)  # few draws here
                for k in ("movement", "followed"):
                    self.assertAlmostEqual(ours[k], theirs[k])
                self.assertGreater(abs(ours["movement"] - ours["followed"]), 1e-3)
                with mock.patch.multiple(stage, claim=mock.DEFAULT, measure=lambda *a: dict(theirs), windows_of=lambda root: IDS):
                    lead = getattr(stage, what)(argparse.Namespace(out=Path("x"), finder="f", submission=Path("y"), level=0.0))
                if what == "look":
                    mine = vr.judge_look(ours)
                    self.assertEqual(mine, {k: lead[k] for k in mine})
                    seen["look"].add(tuple(mine.values()))
                else:
                    self.assertEqual(vr.judge_unseen(ours), lead["PASS"])
                    seen["gate"].add(lead["PASS"])
        self.assertEqual((len(seen["look"]) >= 2, seen["gate"]), (True, {True, False}))

    def test_who_draws_again(self):
        rng, seen = np.random.default_rng(1), set()
        usual = reads(pd.Series(np.full(192, 0.3), IDS))
        for _ in range(60):
            plain, base = {m: table(rng) for m in vs.IDMS}, {m: table(rng, -rng.choice([0.0, 0.1])) for m in vs.IDMS}
            shift, moved = (dict(zip(vr.WAYS, rng.uniform(*x, 6))) for x in ((-0.012, 0.02), (0.25, 0.32)))
            read = {w: reads(pd.Series(np.full(192, moved[w]), IDS)) for w in vr.WAYS}
            tables = {w: {m: plain[m].assign(T=plain[m]["T"] + shift[w]) for m in vs.IDMS} for w in vr.WAYS}
            at = lambda path: next((w for w in vr.WAYS if w.replace(" ", "_") in str(path)), None)
            with mock.patch.multiple(stage, gen_anchor=lambda *a: (None, None), score=mock.DEFAULT, windows_of=lambda root: IDS[:64], baseline_full=base.get,
                                     tables=lambda p: tables[at(p)] if at(p) else plain, motion=lambda p: summed(read[at(p)] if at(p) else usual)), \
                    contextlib.redirect_stdout(io.StringIO()):
                lead = stage.repaint(argparse.Namespace(out=Path("x"), finder="f", painters=list(stage.PAINTERS)))
            self.assertEqual(set(lead["ways"]), set(vr.WAYS))
            ours = {w: vr.compare(tables[w], plain, read[w], usual, IDS[:64], WHO)["T"]["mean"] for w in vr.WAYS}
            best = min(ours, key=ours.get)
            mine = vr.judge_ways(ours, vr.compare(tables[best], base, read[best], usual, IDS[:64], WHO))
            self.assertEqual(mine, {k: lead[k] for k in mine})
            seen.add((mine["chosen"], mine["as_candidate"]))
        self.assertEqual({w for w, _ in seen}, {None, *vr.WAYS})
        self.assertEqual({good for w, good in seen if w}, {True, False})

    def test_when_the_gate_may_run(self):
        yes, no = {"as_input": True, "as_candidate": True}, {"as_input": True, "as_candidate": False}
        for case in ((None, yes, {"chosen": None, **no}), ("n1 0.6", no, {"chosen": "n1 0.6", **yes})):
            self.assertEqual(vr.may_run(*case), [], case)
        for case in ((None, yes, None),  # nobody has drawn the videos again
                     (None, no, {"chosen": None, **no}), ("n1 0.6", yes, {"chosen": None, **no}), (None, yes, {"chosen": "n1 0.6", **yes}),
                     ("n1 0.9", yes, {"chosen": "n1 0.6", **yes}), ("sub5 0.6", yes, {"chosen": "n1 0.6", **yes}), ("n1 0.6", yes, {"chosen": "n1 0.6", **no})):
            self.assertEqual(len(vr.may_run(*case)), 1, case)

    def test_the_second_candidate(self):
        """The rough videos drawn again by N1 from noise level 0.9 (STATUS 48 (어)), which `repaint` had not chosen."""
        yes, none = {"as_input": True, "as_candidate": True}, {"chosen": None, "as_candidate": False}
        verdict = lambda g1, g2: {"G1": {"pass": g1}, "G2": {"pass": g2}, "PASS": False}
        self.assertEqual(vr.may_run(vr.FURTHER, yes, none, verdict(True, True)), [])
        self.assertEqual([len(vr.may_run(vr.FURTHER, yes, none, verdict(*x))) for x in ((True, False), (False, True), (False, False))], [1, 1, 2])
        self.assertEqual([len(vr.may_run(way, yes, none, verdict(True, True))) for way in ("n1 0.75", "sub5 0.9")], [1, 1])  # not these
        self.assertGreater(len(vr.may_run(vr.FURTHER, yes, none, None)), 0)  # the rough videos as they are have no verdict yet
        two = lambda mean, se: vr.judge_two({"T": {"mean": mean, "windows": {"se": se}}})
        self.assertEqual([two(-0.02, 0.001), two(0.0, 0.0), two(0.009, 0.005), two(0.011, 0.005)], ["drawn again"] * 3 + ["as they are"])

    def test_a_network_that_draws(self):
        """Its four ways on the 64 windows, and its gate on the others, both against the candidate before it (STATUS 48 (커))."""
        rng, chosen, passed = np.random.default_rng(6), set(), set()
        names = {"p1": "alone", **{f"p1 n1 {s}": f"n1 {s}" for s in vr.RULE["levels"]}}
        usual, first = (reads(pd.Series(np.full(192, m), IDS)) for m in (0.3, 0.32))
        for k in range(60):
            base, before = {m: table(rng) for m in vs.IDMS}, {m: table(rng, 0.2, 0.02) for m in vs.IDMS}
            shift, moved = (dict(zip(names, rng.uniform(*x, 4))) for x in ((-0.015, 0.02), (0.27, 0.35)))
            tables = {w: {m: before[m].assign(T=before[m]["T"] + shift[w] + 0.02 * rng.normal(size=192)) for m in vs.IDMS} for w in names}
            read = {w: reads(pd.Series(np.full(192, moved[w]), IDS)) for w in names}
            at = lambda path: next(w for w, name in names.items() if name.replace(" ", "_") in Path(path).parts[-2:])
            of_gate = lambda folder: (before, summed(first)) if folder.name == "r0_n1" else (tables["p1"], summed(read["p1"]))
            with mock.patch.multiple(stage, claim=mock.DEFAULT, gen_anchor=lambda *a: (None, None), score=mock.DEFAULT, windows_of=lambda root: IDS[:64] if root == stage.SUB64 else IDS,
                                     tables=lambda p: tables[at(p)], motion=lambda p: summed(read[at(str(p).split("_idm")[0])]), of_gate=of_gate,
                                     measure=lambda finder, windows, out, ids, flags: stage.differences(tables["p1"], base, summed(read["p1"]), summed(usual), ids)), \
                    contextlib.redirect_stdout(io.StringIO()):
                drawn = stage.draw(argparse.Namespace(out=Path("x"), finder="f", drawer="p1", painters=["n1"], against=[Path("r0_n1")]))
                lead = stage.gate(argparse.Namespace(out=Path("p1"), finder="f", submission=Path("y"), level=0.0, drawer="p1", against=Path("r0_n1")))
            ours = {w: vr.compare(tables[w], before, read[w], first, IDS[:64], WHO) for w in names}
            for w, name in names.items():
                self.assertAlmostEqual(ours[w]["T"]["mean"], drawn["ways"][name]["T"]["mean"])
                self.assertAlmostEqual(ours[w]["followed"], drawn["ways"][name]["followed"])
            mine = vr.judge_drawn(ours)
            self.assertEqual({k: names.get(v) for k, v in mine.items()}, {k: drawn[k] for k in mine})
            self.assertEqual([vr.may_run_drawn(w, drawn) == [] for w in names], [w == mine["chosen"] for w in names])
            d = vr.compare(tables["p1"], before, read["p1"], first, IDS[64:], WHO)
            self.assertEqual(vr.judge_unseen(vr.compare(tables["p1"], base, read["p1"], usual, IDS[64:], WHO)) and vr.surely_lower(d["T"], by=vr.RULE["sure"]), lead["PASS"])
            chosen.add(mine["chosen"])
            passed.add((lead["PASS"], vr.surely_lower(d["T"])))
        self.assertEqual(chosen, {None, *names})
        self.assertEqual(passed, {(True, True), (False, True), (False, False)})  # some are lower by more than two, but not by 2.5 standard errors
        self.assertIn("before", vr.may_run_drawn("p1", None)[0])

    def test_who_draws(self):
        self.assertEqual([vr.parts(way) for way in (None, "n1 0.9", "p1", "p1 n1 0.75")],
                         [(None, None, 0), (None, "n1", 0.9), ("p1", None, 0), ("p1", "n1", 0.75)])

    def test_what_the_video_model_gets(self):
        def judge(mean=-0.03, se=0.01, followed=1.0, holdout=0.72, known=1.0):
            log = [{"step": 0}, {"step": 1, "check": {"holdout": {"rough features": 1.0, "drawn features": 0.1}, "known": {"rough features": 1.0, "drawn features": 0.9}}},
                   {"step": 2, "check": {g: {"rough features": 2.0, "drawn features": 2 - 2 * 0.4 * x} for g, x in (("holdout", holdout), ("known", known))}}, {"step": 3}]
            return vr.judge_input({"T": {"mean": mean, "windows": {"se": se}}, "followed": followed}, log)["R1_gets_them"]

        self.assertTrue(judge())
        self.assertEqual([judge(**x) for x in ({"mean": -0.014, "se": 0.001}, {"se": 0.016}, {"followed": 0.99}, {"holdout": 0.68})], [False] * 4)

    def test_motion_without_a_command_is_not_a_share_of_it(self):
        rng, ids = np.random.default_rng(5), IDS[:8]
        half = {i: 0.5 * commanded([i])[0] for i in ids}
        shaking = {i: x + rng.normal(0, 0.3, x.shape) for i, x in half.items()}
        a, b = vr.motion(half, ids), vr.motion(shaking, ids)
        self.assertAlmostEqual(a["share"], 0.5)
        self.assertAlmostEqual(a["rest"], 0)
        self.assertAlmostEqual(b["share"], 0.5, delta=0.1)
        self.assertGreater(b["movement"], 1.05 * a["movement"])  # which counts the shaking

    @mock.patch.object(vr, "DRAWS", 20000)
    def test_a_gain_from_one_uploader_does_not_pass(self):
        rng = np.random.default_rng(4)
        base = {m: table(rng) for m in vs.IDMS}
        usual = reads(pd.Series(np.full(192, 0.3), IDS))
        for gains, passes in (({"u0": 0.6}, False), ({f"u{k}": 0.1 for k in range(6)}, True)):
            found = {m: base[m].assign(T=base[m]["T"] - WHO.user.map(gains).fillna(0) * 0.5) for m in vs.IDMS}
            d = vr.compare(found, base, usual, usual, IDS[64:], WHO)
            self.assertTrue(vr.surely_lower(d["T"]) and d["T"]["windows"]["range"][1] < 0 and d["T"]["mean"] < -0.045)
            self.assertEqual(vr.judge_unseen(d), passes)

    def test_registered_limits(self):
        self.assertEqual((vr.RULE["gain"], vr.RULE["followed"], vr.RULE["levels"], vr.RULE["better"], vr.RULE["sure"]),
                         (stage.MIN_GAIN, stage.MIN_FOLLOWED, stage.LEVELS, stage.MIN_BETTER, stage.SURE))
        self.assertEqual(set(vr.DRAWERS), set(gen.DRAWERS))
        for drawer, path in vr.DRAWERS.items():
            self.assertTrue(vs.same_file(path, str(gen.DRAWERS[drawer])))
        for painter, (model, flags, source, _) in vr.PAINTERS.items():
            _, adapter, folder, _, others = stage.PAINTERS[painter]
            self.assertTrue(vs.same_file(model, str(adapter)))
            self.assertEqual((["--" + source], flags), ([folder], others))
        self.assertEqual(set(vr.PAINTERS), set(stage.PAINTERS))

    def test_registered_training(self):
        """The settings that the code keeps beside the weights of a network that draws are the registered ones, under the same names."""
        plan = stage.FULL / "windows.csv"  # any file will do
        for learned in vr.DRAWN.values():
            args = argparse.Namespace(plan=plan, **{k: v for k, v in learned.items() if k in paint.RECIPE})
            self.assertEqual(paint.recipe(args), {**learned, "plan": vr.sha256(plan)})

    def test_which_finder(self):
        near, others, large, right = dict.fromkeys(vr.TWO_ARMS, 39.0), {"a": 10.0, "b": 20.0}, *vr.TWO_ARMS
        first = {"median": {large: 300.0, right: 18.0, **others}, "far": {large: 0.68, right: 0.34}, "told": [0.9, 0.1]}

        def judge(told=(0.8, 0.7), far=(0.33, 0.16), **median):
            return vr.judge_finder(first, {"median": {**near, **others, **median}, "far": dict(zip(vr.TWO_ARMS, far)), "told": list(told)})["taken"]

        self.assertTrue(judge())
        self.assertTrue(judge(a=12.0))  # a fifth worse for one robot of two is 9.5% in the geometric mean
        self.assertFalse(judge(a=12.0, b=21.0))
        self.assertFalse(judge(**{right: 40.0}))
        self.assertFalse(judge(far=(0.34, 0.16)))
        self.assertFalse(judge(far=(0.1, 0.2)))
        self.assertFalse(judge(told=(0.9, 0.1)))
        with tempfile.TemporaryDirectory() as d, mock.patch.object(vs, "SCORES", d), mock.patch.object(vr, "SECOND", str(Path(d) / "finder.pt")):
            self.assertEqual(vr.the_finder(), vr.FINDER)
            Path(vr.SECOND).write_text("x")
            with self.assertRaises(FileNotFoundError):  # nobody has measured it yet
                vr.the_finder()
            for taken, used in ((True, vr.SECOND), (False, vr.FINDER)):
                (Path(d) / "rough_finder.json").write_text(json.dumps({"verdict": {"taken": taken}}))
                self.assertEqual(vr.the_finder(), used)

    def test_which_of_two_arms(self):
        robots = [vr.TWO_ARMS[1]] + [f"u/{k}" for k in range(11)]

        def judge(far=20, right=10, wrong=0, lost=0, trusted=True, **changed):
            """100 frames of each robot. Of the first robot so many far answers, of which the second look puts so many right; of the next
            ones so many that it puts wrong, and of the last ones without a trusted answer so many that get a far one."""
            t = pd.DataFrame({"robot": np.repeat(robots, 100), "px1": 10.0, "points1": 9, "score1": 0.5, "px2": 300.0, "points2": 2, "score2": 9.0})
            t.loc[: far - 1, "px1"] = 400.0
            t.loc[: right - 1, ["px2", "points2", "score2"]] = [15.0, 5, 1.51]
            t.loc[100 : 99 + wrong, ["points2", "score2"]] = [5, 1.51]
            t.loc[1190 : 1189 + lost, ["px1", "points1", "points2"]] = [400.0, 4, 5]
            for k, v in changed.items():
                t.loc[: right - 1, k] = v
            return vr.judge_match(t, trusted)

        out = judge()
        self.assertEqual((out["right_arm"], out["far_to_near"], out["to_far"], out["second_used"], out["frames"]), ([20, 10], 10, 0, 10, 1200))
        self.assertTrue(out["taken"])
        self.assertEqual(judge(right=9)["conditions"], [False, True, True])
        self.assertEqual(judge(wrong=2)["conditions"], [True, True, True])
        self.assertEqual(judge(wrong=3)["conditions"], [True, False, True])
        self.assertEqual(judge(wrong=2, lost=1)["conditions"], [True, False, True])  # nobody would have used what it replaces
        self.assertEqual(judge(far=60, right=30, wrong=5)["conditions"], [True, True, True])  # 0.45 points of eleven robots together
        self.assertEqual(judge(far=60, right=30, wrong=6)["conditions"], [True, True, False])
        self.assertEqual(judge(far=0, right=0)["conditions"], [True, False, True])  # it has to put something right
        self.assertEqual(judge(score2=1.5)["second_used"], 0)
        self.assertEqual(judge(points2=4)["second_used"], 0)
        self.assertEqual(judge(px1=np.nan)["frames"], 1190)  # no point of the arm is in the picture
        self.assertEqual(judge(points1=4)["right_arm"], [10, 10])
        self.assertEqual(judge(points1=4, trusted=False)["right_arm"], [20, 10])

    def test_windows_with_another_arm(self):
        """The limits are the registered ones: 3.2 standard errors for 4 windows, 2.6 for 6 and 2.4 for 8."""
        gains = lambda mean, n, spread=0.02: pd.Series(mean + spread * np.tile([-1.0, 1.0], 4)[:n], IDS[:n])
        for n, times in ((4, 3.2), (6, 2.6), (8, 2.4)):
            out = vr.judge_changed(gains(-0.1, n))
            self.assertEqual((round(out["times"], 1), out["windows"], out["surely_lower"]), (times, IDS[:n], True))
            limit = out["times"] * out["se"]
            self.assertEqual([vr.judge_changed(gains(m, n))["surely_lower"] for m in (-1.01 * limit, -0.99 * limit, 0.1)], [True, False, False])
        self.assertEqual([vr.judge_changed(gains(-0.3, n))["surely_lower"] for n in (0, 1, 3)], [False] * 3)

    def test_rows_of_clips_with_the_same_video(self):
        with tempfile.TemporaryDirectory() as d:
            t = pd.DataFrame({"sample_id": ["a", "a", "b", "b"], "feature_component": ["x", "y"] * 2, "feature_json": ["[1]", "[2]", "[3]", "[4]"]})
            t.to_csv(Path(d) / "old.csv", index=False)
            t.assign(feature_json=["[1]", "[9]", "[3]", "[8]"]).iloc[::-1].to_csv(Path(d) / "new.csv", index=False)
            self.assertEqual([vr.rows_apart(Path(d) / "new.csv", Path(d) / "old.csv", x) for x in ([], ["a"], ["a", "b"])], [["a", "b"], ["b"], []])

    def test_the_judge_has_the_registered_training(self):
        self.assertEqual((vr.RULE["far"], vr.RULE["surer"], vr.RULE["sure_points"]), (100, 1.0, 5))
        with tempfile.TemporaryDirectory() as d, mock.patch.object(vs, "FULL", d):
            table = Path(vs.REPO) / "configs" / "arm_fits.json"
            for name, text in (("windows.csv", b"a\n1\n"), ("copy.csv", b"a\r\n1\r\n"), ("other.csv", b"a\n2\n")):
                (Path(d) / name).write_bytes(text)

            def problems(step=6000, windows="copy.csv", **changed):
                torch.save({"step": step, "args": {**vr.JUDGED, "fits": str(table), "windows": str(Path(d) / windows), **changed}}, Path(d) / "judge.pt")
                return vr.check_judge(Path(d) / "judge.pt")

            self.assertEqual(problems(), [])
            self.assertEqual(len(problems(windows="other.csv")), 1)
            self.assertEqual(len(problems(step=5000)), 1)
            self.assertEqual(len(problems(lr="0.0001", seed="1")), 2)

    @mock.patch.object(vr, "DRAWS", 20000)
    def test_windows_of_one_robot_are_not_independent(self):
        rng = np.random.default_rng(2)
        by_robot = pd.Series(np.tile(rng.normal(size=12), 16) + 1e-3 * rng.normal(size=192), IDS)
        s = vr.spread(by_robot, WHO)
        self.assertAlmostEqual(s["robots"]["se"], float(by_robot.groupby(WHO.robot).mean().std(ddof=1) / 12**0.5))
        self.assertAlmostEqual(s["windows"]["se"], float(by_robot.std(ddof=1) / 192**0.5))
        self.assertGreater(s["robots"]["se"], 3 * s["windows"]["se"])
        low, high = s["robots"]["range"]
        self.assertAlmostEqual((high - low) / 3.92 / s["robots"]["se"], 1, delta=0.15)


@mock.patch.object(vr, "DRAWS", 200)
@mock.patch.object(vr, "commanded", commanded)
class FlowTest(unittest.TestCase):
    """`look`, `repaint`, `draw` and `gate` from the lead's files to our report, with the scores and the checks of the videos replaced."""

    def run_check(self, what, gain=0.1, lead=None, verdict=None, same=("hold_000005",), first=True, way=None, chosen="way", plain=None, worse=0.0, still=(), beaten=0.02,
                  other_arm=None, judged=None):
        """other_arm: {window in which the judge has taken another arm: T of R0n's video minus that of the new one}. judged: our report on it. worse: by how much a gate's videos have a higher T than the rough ones as they are. beaten: by how much R0n's videos have a higher T
        than those of a network that draws. In `draw` the rough ones as they are have one that is higher by 0.03, and each of the ways to
        draw again one that is higher by 0.001 than the way before."""
        drawer, painter, level = vr.parts(way)
        judge, other_arm = vr.judge_in(way), pd.Series(other_arm or {}, dtype=float)
        rng, d = np.random.default_rng(3), tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        d = Path(d.name)
        base = {m: table(rng) for m in vs.IDMS}
        rough = {m: base[m].assign(action=base[m].action - gain, T=base[m]["T"] - 0.4 * gain) for m in vs.IDMS}
        some = {vs.FULL: IDS, vs.EVAL: IDS[:6]}
        asked, self.liked = [], []

        def score(prefix, holdout, arms, like=None):
            """The rough videos as they are (in the gate of videos drawn from them) have a T that is lower by `worse`."""
            asked.append((prefix, *arms))
            self.liked.append({a: x[0] for a, x in (like or {}).items()})
            more = {"rough_gate_full": 0.03 if what == "draw" else -worse if way else 0, "rough_gate_n1_0.9_full": beaten if drawer or what == "draw" else 0}.get(prefix, 0)
            step = lambda a: 0.001 * drawn.index(a.replace("_", " ")) if prefix == "rough_draw" else 0
            arm = other_arm.reindex(IDS).fillna(0) if prefix == "rough_gate_n1_0.9_full" else 0
            return {(a, m): rough[m].assign(T=rough[m]["T"] + more + arm + step(a)).loc[some.get(holdout, IDS[:64])] for a in arms for m in vs.IDMS}

        usual, drawn = reads(pd.Series(np.full(192, 0.3), IDS)), ["alone", "n1 0.9", "n1 0.75", "n1 0.6"]
        ids = IDS[64:] if what == "gate" else IDS[:64]
        ours = vr.compare(rough, base, usual, usual, ids, WHO)
        differences = lambda d: {**{k: {"mean": v, "se": 0.0} for k, v in vr.numbers(d).items()}, "movement": 1.0, "followed": 1.0}
        if what == "repaint":  # all six ways give the same videos as the rough ones, except the best
            better = {w: {m: rough[m].assign(T=rough[m]["T"] - 0.01 * (w == "n1 0.75")) for m in vs.IDMS} for w in vr.WAYS}
            against = vr.compare(better["n1 0.75"], base, usual, usual, ids, WHO)
            told = {"ways": {w: differences(vr.compare(better[w], rough, usual, usual, ids, WHO)) for w in vr.WAYS}, "best": "n1 0.75",
                    "chosen": "n1 0.75", "as_candidate": True, "reference": differences(against)}
            score = lambda prefix, holdout, arms: {(a, m): better.get(a.replace("_", " "), rough)[m].loc[IDS[:64]] for a in arms for m in vs.IDMS}
        elif what == "draw":
            ways = lambda first: {w: {**{key: {"mean": first + 0.001 * k if key == "T" else 0.0} for key in vr.numbers(ours)}, "movement": 1.0, "followed": 1.0}
                                  for k, w in enumerate(drawn)}
            told = {"against": vr.R0N, "ways": ways(-beaten), "best": "alone", "chosen": "alone", "others": {str(d / "plain"): ways(-0.03)}}
        else:
            told = {"anchor": "t20", **differences(ours), **({"PASS": vr.judge_unseen(ours)} if what == "gate" else vr.judge_look(ours))}
            if drawer:
                against = vr.compare(rough, {m: rough[m].assign(T=rough[m]["T"] + beaten) for m in vs.IDMS}, usual, usual, ids, WHO)
                told.update(against={"gate": vr.R0N, **differences(against)}, PASS=told["PASS"] and vr.surely_lower(against["T"], by=2.5))
            if judge:
                against = vr.compare(rough, {m: rough[m].assign(T=rough[m]["T"] + other_arm.reindex(IDS).fillna(0)) for m in vs.IDMS}, usual, usual, ids, WHO)
                few = vr.judge_changed(-other_arm)
                told.update(against={"gate": vr.R0N, **differences(against)}, PASS=told["PASS"] and few["surely_lower"],
                            other_arm={"windows": list(other_arm.index), "T": (-other_arm).to_dict(), "sure": few["surely_lower"]})
        told.update(lead or {})
        out = d / {"repaint": "look2", "draw": "paint/look"}.get(what, what)
        for folder in {d / "look", d / "look2", out / "full" / "raw", d / "sub" / "raw" / "videos", d / "sub" / "anchor_t20" / "videos", d / "kept"}:
            folder.mkdir(parents=True, exist_ok=True)
        (d / "look" / "look.json").write_text(json.dumps({"as_input": True, "as_candidate": first}))
        chosen = way if chosen == "way" else chosen
        (d / "look2" / "repaint.json").write_text(json.dumps({"chosen": chosen, "as_candidate": chosen is not None}))
        (d / "paint" / "look").mkdir(parents=True, exist_ok=True)
        (d / "paint" / "look" / "draw.json").write_text(json.dumps({"chosen": chosen and chosen.replace("p1", "").strip() or "alone"}))
        log = {"check": {g: {"rough features": 1.0, "drawn features": 0.8} for g in ("holdout", "known")}}
        (d / "paint" / "log.jsonl").write_text(json.dumps(log))
        if plain:
            (d / "plain").mkdir()
            (d / "plain" / "verdict.json").write_text(json.dumps(plain))
        (out / f"{'look' if what == 'look2' else what}.json").write_text(json.dumps(told))
        cameras = {i: {"camera": [0.0] * 7, "zero": [0.0] * 6, "used": 9} for i in IDS[:64]}
        (out / "full" / "raw" / "cameras.json").write_text(json.dumps(cameras))
        (out / "run_args.json").write_text(json.dumps({"generator": "wmgen.arm.gen", "true_angles": True,
                                                     "gen_flags": "--abs-mode keep" + (" --judge j1 --like r0_n1" if judge else "") + (" --drawer p1" if drawer else "") + (f" --repaint {level} --painter {painter}" if painter else "")}))
        good = {"anchor_choice": {"anchor": "t20"}, "G1": {"pass": True}, "G2": {"pass": True}, "PASS": True, **(verdict or {})}
        if told.get("PASS"):  # otherwise wmgen.v5_run does not follow
            (out / "verdict.json").write_text(json.dumps(good))
        (d / "sub" / "submission_x.csv").write_text("x")
        (d / "sub" / "raw" / "gen_stats.json").write_text(json.dumps({"not_trusted": ["hold_000005"]}))
        for i in IDS[:6]:
            (d / "kept" / f"{i}.mp4").write_text("kept")
            (d / "sub" / "anchor_t20" / "videos" / f"{i}.mp4").write_text("kept" if i in same else "new")
        if judge:  # the videos of the candidate before, and our report on the judge
            (d / "judge.pt").write_text("weights")
            (d / "rough_match.json").write_text(json.dumps({"state": "done", "verdict": {"taken": True}, "sha256": vr.sha256(d / "judge.pt"), **(judged or {})}))
            rows = pd.DataFrame({"sample_id": IDS[:6], "feature_component": "x", "feature_json": "[1]"})
            for folder, name, names in ((d / "r0n" / "full", "old", IDS), (out / "full", "new", IDS), (d / "r0n_sub", "old", IDS[:6]), (d / "sub", "new", IDS[:6])):
                (folder / "anchor_t20" / "videos").mkdir(parents=True, exist_ok=True)
                for i in names:
                    changed = i in other_arm.index or folder == d / "sub" and i == IDS[1]
                    text = "kept" if i in same and folder.parent == d else f"{i} {name if changed else ''}"
                    (folder / "anchor_t20" / "videos" / f"{i}.mp4").write_text(text)
                if folder.parent == d:
                    rows.assign(feature_json=["[1]", f"[{name == 'new':d}]", *["[1]"] * 4]).to_csv(folder / "submission_x.csv", index=False)
        errors = pd.DataFrame([(i, "r", k, 1.0, 1.0) for i in IDS[:3] for k in ("trusted", "simulated")], columns=["clip", "robot", "kind", "place", "motion"])
        bases = {"full": base, **{p: {m: base[m].loc[IDS[:64]] for m in vs.IDMS} for p in ("shift", "rel")}}
        argv = ["verify_rough.py", what, *(["--gate", str(out), "--submission", str(d / "sub")] if what == "gate" else []),
                *(["--judge", judge] if judge else []), *(["--drawer", drawer] if drawer else []), *(["--painter", painter, "--level", str(level)] if painter else []), "--sure-points", "6"]
        with mock.patch.multiple(vs, SCORES=str(d), score=score, baselines=lambda: bases, check_eval=lambda sub, anchor, how: (how(sub), {"static": list(still)})), \
                mock.patch.multiple(vr, LOOK=str(d / "look"), AGAIN=str(d / "look2"), GATE=str(d / "plain"), SECOND=str(d / "no.pt"), check_reference=lambda: [], windows=lambda: WHO,
                                    DRAWERS={"p1": str(d / "paint" / "paint.pt")}, check_drawer=lambda drawer: ([], {}), check_set=lambda *a, **k: [], check_finder=lambda p: [],
                                    clips=lambda root: some.get(root, IDS[:64]), reference=lambda: (base, usual), readings=lambda *names: usual,
                                    camera_errors=lambda *a: errors), \
                mock.patch.multiple(vr, JUDGES={"j1": str(d / "judge.pt")}, R0N=str(d / "r0n") if judge else vr.R0N, R0N_SETS={vs.EVAL: str(d / "r0n_sub")}), \
                mock.patch.dict(vr.FALLBACK, {vs.EVAL: str(d / "kept")}), mock.patch.dict(vr.RULE), mock.patch("time.sleep"), \
                mock.patch.object(sys, "argv", argv), \
                contextlib.redirect_stdout(io.StringIO()):
            code = vr.main()
        report = json.loads((d / f"rough_{what}{'_' + way.replace(' ', '_') if way else ''}.json").read_text())
        self.asked = asked
        self.assertEqual((code, report["rule"]["sure_points"], report["way"]), (int(bool(report["problems"])), 6, way))
        return report

    def test_look(self):
        for what in ("look", "look2"):
            r = self.run_check(what)
            self.assertEqual((r["problems"], r["state"], r["verdict"]), ([], "done", {"anchor": "t20", "as_input": True, "as_candidate": True}))
        self.assertEqual(len(self.run_check("look", lead={"as_input": False, "T": {"mean": -0.01, "se": 0.0}})["problems"]), 2)

    def test_repaint(self):
        r = self.run_check("repaint")
        self.assertEqual((r["problems"], r["verdict"]), ([], {"best": "n1 0.75", "chosen": "n1 0.75", "as_candidate": True}))
        self.assertEqual(len(self.run_check("repaint", lead={"best": "n1 0.6", "chosen": None})["problems"]), 2)
        self.assertIn("sub5 0.9", self.run_check("repaint", lead={"ways": {}})["problems"][0])

    def test_gate(self):
        for way in (None, "n1 0.6"):
            r = self.run_check("gate", way=way)
            self.assertEqual((r["problems"], r["verdict"]["PASS"], r["gate"]["PASS"], r["eval"]["without_camera"]), ([], True, True, ["hold_000005"]))
            self.assertEqual(("minus_rough_as_they_are" in r, r["verdict"].get("if_both_pass")), (way is not None, "drawn again" if way else None))
        r = self.run_check("gate", gain=0.01)
        self.assertEqual((r["problems"], r["verdict"]["PASS"], "gate" in r), ([], False, False))

    def test_gate_of_the_second_candidate(self):
        """Its files have names of their own, and it is compared with the rough videos as they are."""
        passed = {"G1": {"pass": True}, "G2": {"pass": True}, "PASS": True}
        for worse, rather in ((0.0, "drawn again"), (0.02, "as they are")):
            r = self.run_check("gate", way="n1 0.9", chosen=None, plain=passed, worse=worse)
            self.assertEqual((r["problems"], r["what"], r["verdict"]["PASS"], r["verdict"]["if_both_pass"]), ([], "gate_n1_0.9", True, rather))
            self.assertAlmostEqual(r["minus_rough_as_they_are"]["T"]["mean"], worse, places=4)
        self.assertEqual(self.asked, [("rough_gate_n1_0.9_full", "t20", "raw"), ("rough_gate_full", "t20", "raw"),
                                      *((f"rough_gate_n1_0.9_{part}", "t20") for part in ("newer", "shift", "rel"))])
        self.assertIn("not passed G2", self.run_check("gate", way="n1 0.9", chosen=None, plain={**passed, "G2": {"pass": False}})["problems"][0])
        self.assertIn("`repaint` has chosen None", self.run_check("gate", way="n1 0.9", chosen=None)["problems"][0])

    def test_draw(self):
        r = self.run_check("draw")
        self.assertEqual((r["problems"], *(r["verdict"][k] for k in ("best", "chosen")), r["verdict"]["R1"]["R1_gets_them"]), ([], "p1", "p1", True))
        self.assertEqual(self.asked, [("rough_draw", "alone", "n1_0.9", "n1_0.75", "n1_0.6"), ("rough_gate_n1_0.9_full", "t20", "raw"), ("rough_gate_full", "t20", "raw")])
        self.assertAlmostEqual(r["minus_r0_n1"]["p1 n1 0.6"]["T"]["mean"], -0.017, places=4)
        self.assertEqual([len(self.run_check("draw", lead=x)["problems"]) for x in ({"chosen": None}, {"against": "elsewhere"}, {"best": "n1 0.9", "chosen": "n1 0.9"})], [1, 1, 2])
        self.assertIsNone(self.run_check("draw", beaten=0.004, lead={"chosen": None})["verdict"]["chosen"])

    def test_gate_of_a_network_that_draws(self):
        """It is compared with R0n, and has to be surely better."""
        for way, name in (("p1", "gate_p1"), ("p1 n1 0.75", "gate_p1_n1_0.75")):
            r = self.run_check("gate", way=way)
            self.assertEqual((r["problems"], r["what"], r["verdict"]["PASS"], r["gate"]["PASS"], "if_both_pass" in r["verdict"]), ([], name, True, True, False))
            self.assertAlmostEqual(r["minus_r0_n1"]["T"]["mean"], -0.02, places=4)
            self.assertEqual(self.asked[:2], [(f"rough_{name}_full", "t20", "raw"), ("rough_gate_n1_0.9_full", "t20", "raw")])
        r = self.run_check("gate", way="p1", beaten=-0.001)  # as good as submission 5's way needs, but not better than R0n
        self.assertEqual((r["problems"], r["verdict"]["PASS"], "gate" in r), ([], False, False))
        self.assertIn("`draw` has chosen p1 n1 0.6", self.run_check("gate", way="p1", chosen="p1 n1 0.6")["problems"][0])
        self.assertIn("compared the videos with elsewhere", self.run_check("gate", way="p1", lead={"against": {"gate": "elsewhere"}})["problems"][-1])

    def test_gate_of_cameras_that_a_judge_has_chosen(self):
        """The few windows with another arm have to be surely better than R0n's; the others are its very videos and keep their scores."""
        way, name = "j1 n1 0.9", "rough_gate_j1_n1_0.9"
        good = dict(zip(IDS[100:106], (0.10, 0.12, 0.08, 0.11, 0.09, 0.10)))
        r = self.run_check("gate", way=way, other_arm=good)
        self.assertEqual((r["problems"], r["what"], r["verdict"]["PASS"], r["gate"]["PASS"]), ([], "gate_j1_n1_0.9", True, True))
        self.assertEqual((r["other_arm"]["windows"], round(r["other_arm"]["mean"], 4)), (IDS[100:106], -0.1))
        self.assertAlmostEqual(r["minus_r0_n1"]["T"]["mean"], -0.6 / 128, places=4)
        self.assertEqual((r["eval"]["changed_from_r0_n1"], round(r["eval"]["width"], 4), r["eval"]["rows_of_other_clips"]), (1, 0.0012, []))
        self.assertEqual(self.asked, [(name + "_full", "t20", "raw"), ("rough_gate_n1_0.9_full", "t20", "raw"), *((f"{name}_{part}", "t20") for part in ("newer", "shift", "rel"))])
        self.assertEqual(self.liked[0], dict.fromkeys(("t20", "raw"), "rough_gate_n1_0.9_full"))
        self.assertEqual(self.liked[2], {"t20": "rough_gate_n1_0.9_newer"})
        for few in (dict(list(good.items())[:3]), {**good, IDS[106]: -0.5}, {}):  # three windows; one that is much worse; none
            r = self.run_check("gate", way=way, other_arm=few)
            self.assertEqual((r["problems"], r["verdict"]["PASS"], "gate" in r), ([], False, False))
        told = {"windows": list(good)[:5], "T": {}, "sure": True}
        self.assertIn("the gate has 5", self.run_check("gate", way=way, other_arm=good, lead={"other_arm": told})["problems"][0])
        for judged, problem in (({"verdict": {"taken": False}}, "not met its conditions"), ({"state": "waiting"}, "not met its conditions"), ({"sha256": "x"}, "not the one that was measured")):
            self.assertIn(problem, self.run_check("gate", way=way, other_arm=good, judged=judged)["problems"][0])

    def test_what_the_gate_got_wrong(self):
        self.assertIn("PASS is True", self.run_check("gate", gain=0.01, lead={"PASS": True}, verdict={"PASS": False})["problems"][0])
        self.assertIn("G2", self.run_check("gate", verdict={"G2": {"pass": False}, "PASS": False})["problems"][0])
        self.assertIn("have the very video", self.run_check("gate", same=())["problems"][0])
        for still, problems in (((), 1), (("hold_000001",), 0)):  # nobody told this arm to move
            r = self.run_check("gate", same=("hold_000001", "hold_000005"), still=still)
            self.assertEqual((len(r["problems"]), r["eval"]["changed"]), (problems, 4))
        self.assertIn("did not allow it", self.run_check("gate", first=False)["problems"][0])


class VideosTest(unittest.TestCase):
    """What a set of rough videos says about itself, and whether the videos are what their cameras give."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.d = Path(folder.name)
        rng, ids = np.random.default_rng(0), ["hold_000001", "hold_000002"]
        for f in ("root/images", "root/actions", "set/raw/videos", "set/anchor_t20/videos", "fallback"):
            (self.d / f).mkdir(parents=True)
        camera = {"camera": [-0.1, 2.6, 0.0, 0.0, -0.1, 0.12, 0.9], "zero": [0.0, 1.0, -1.0, 2.0, 0.0, 0.0], "cost": 1.0}
        self.cameras = {ids[0]: {**camera, "used": 9}, ids[1]: {**camera, "used": 4}}
        for i in ids:
            picture = np.asarray(Image.fromarray(rng.integers(0, 255, (6, 8, 3), np.uint8)).resize((320, 240), Image.BICUBIC))
            Image.fromarray(picture).save(self.d / "root" / "images" / f"{i}.png")
            a = np.linspace([0, 60, 60, 40, 0, 10], [25, 80, 50, 50, 20, 30], 16)
            np.save(self.d / "root" / "actions" / f"{i}.npy", a)
            write_mp4(np.repeat(picture[None], 16, 0), self.d / "fallback" / f"{i}.mp4")
            self.draw(i, picture, a)
        for videos in vr.arms_of(str(self.d / "set")).values():
            (Path(videos) / f"{ids[1]}.mp4").write_bytes((self.d / "fallback" / f"{ids[1]}.mp4").read_bytes())
        self.stats = {"adapter": str(self.d / "finder.pt"), "cameras": None, "fallback": str(self.d / "fallback"), "n": 2, "newer": [], "turned": [],
                      "not_trusted": [ids[1]], "finished": [ids[1]], "sure_points": 5}

    def draw(self, i, picture, a, turn=0.0):
        camera, zero = (torch.tensor(self.cameras[i][k], dtype=torch.float64) for k in ("camera", "zero"))
        zero = zero + torch.tensor([turn, 0, 0, 0, 0, 0])
        video, _ = rough.rough_video(picture, measured(torch.from_numpy(a))[:16] + zero, camera, picture.shape[:2], source=1)
        write_mp4(video.numpy(), self.d / "set" / "raw" / "videos" / f"{i}.mp4")

    def problems(self, way=None, folder="set", cameras_from=None, **changed):
        (self.d / folder / "raw" / "gen_stats.json").write_text(json.dumps({**self.stats, **changed}))
        (self.d / folder / "raw" / "cameras.json").write_text(json.dumps(self.cameras))
        root = str(self.d / "root")
        with mock.patch.dict(vr.FALLBACK, {root: str(self.d / "fallback")}), mock.patch.object(vs, "trained_with", lambda path: self.TRAINED):
            return vr.check_set(str(self.d / folder), str(self.d / "finder.pt"), root, way, cameras_from=cameras_from)

    def test_what_is_right_passes(self):
        self.assertEqual(self.problems(), [])

    def test_other_settings(self):
        for change in ({"sure_points": 4}, {"not_trusted": []}, {"finished": []}, {"newer": ["hold_000001"]}, {"adapter": "other.pt"}, {"fallback": "elsewhere"}, {"cameras": "older.json"}):
            self.assertEqual(len(self.problems(**change)), 1, change)

    def test_a_camera_below_the_desk(self):
        """The first test on the 64 windows had some, later sets must not."""
        i, a = "hold_000001", np.load(self.d / "root" / "actions" / "hold_000001.npy")
        self.assertAlmostEqual(vr.height([-0.1, np.pi, 0, 0, 0, 0, 0.9]), 0.9)  # straight above, looking down
        self.cameras[i] = {**self.cameras[i], "camera": [-0.1, 0.5, 0.0, 0.0, -0.1, 0.0, 0.9]}
        self.draw(i, np.asarray(Image.open(self.d / "root" / "images" / f"{i}.png")), a)
        self.assertIn("1 cameras look through the desk", self.problems()[0])
        with mock.patch.object(vr, "LOOK", str(self.d)):
            (self.d / "set").rename(self.d / "full")
            self.assertEqual(self.problems(folder="full"), [])

    def test_other_videos(self):
        i, a = "hold_000001", np.load(self.d / "root" / "actions" / "hold_000001.npy")
        picture = np.asarray(Image.open(self.d / "root" / "images" / f"{i}.png"))
        self.draw(i, picture, a, turn=2.0)  # two degrees of the shoulder
        self.assertIn("rough videos are not what", self.problems()[0])
        self.draw(i, picture, a)
        for videos in vr.arms_of(str(self.d / "set")).values():
            file = Path(videos) / "hold_000002.mp4"
            right = file.read_bytes()
            file.write_bytes((self.d / "fallback" / f"{i}.mp4").read_bytes())
            self.assertIn("do not have the fallback's video", self.problems()[0])
            file.write_bytes(right)
        self.assertEqual(self.problems(), [])


    TRAINED = {"action_input": "pose", "pose_dropout": 0.1, "fix_mirrored": True, "fix_wrist": True}

    def test_shifted_commands(self):
        """In the set with shifted commands the generator takes some for commands written in another way. Its videos have to follow that."""
        i, root = "hold_000001", self.d / "root"
        a = np.load(root / "actions" / f"{i}.npy")
        with mock.patch.object(vs, "D1", str(root)):
            self.assertEqual(len(self.problems(newer=[i])), 1)
            self.draw(i, np.asarray(Image.open(root / "images" / f"{i}.png")), to_older(a))
            self.assertEqual(self.problems(newer=[i]), [])
            self.assertEqual(len(self.problems()), 1)

    def test_drawn_again(self):
        """A model's videos made from the rough ones, with a record of their own."""
        raw = self.d / "set" / "raw"
        (raw / "videos").rename(raw / "rough")
        (raw / "rough" / "hold_000002.mp4").unlink()  # it has no camera, so there is no rough video
        for folder in (raw / "videos", raw / "repainted" / "videos"):
            folder.mkdir(parents=True)
            (folder / "hold_000001.mp4").write_text("drawn again")
            (folder / "hold_000002.mp4").write_bytes((self.d / "fallback" / "hold_000002.mp4").read_bytes())
        for painter, notes in (("sub5", {}), ("n1", {"turned": [], "pose_hidden": [], "mirrored_at": 3.0})):
            model, flags, source, want = vr.PAINTERS[painter]
            top = {"way": f"{painter} 0.75", "repaint": 0.75, "model": model, "flags": flags}
            record = {**want(0.75), "adapter": model, "abs_mode": "auto", "n": 1, "newer": [], "routed": {}, source: str(raw / "rough"), **notes}
            write = lambda **kw: (raw / "repainted" / "gen_stats.json").write_text(json.dumps({**record, **kw}))
            write()
            self.assertEqual(self.problems(**top), [])
            self.assertEqual(self.problems(**top, cameras="other/cameras.json", cameras_from=str(Path("other") / "cameras.json")), [])
            self.assertEqual([len(self.problems(**top, **x)) for x in ({"cameras": "other/cameras.json"}, {"cameras_from": "other/cameras.json"})], [1, 1])
            for change in ({"seed": 1}, {"abs_mode": "keep"}, {"newer": ["hold_000001"]}, {source: "elsewhere"}, {"adapter": "other.pt"}, {"guidance": 2.0}):
                write(**change)
                self.assertEqual(len(self.problems(**top)), 1, (painter, change))
            write()
            self.assertEqual(len(self.problems(**{**top, "way": f"{painter} 0.6"})), 2)  # in both records
        (raw / "videos" / "hold_000001.mp4").write_text("something else")
        self.assertIn("not those that the model has drawn", self.problems(**top)[0])


    def test_another_arm(self):
        """Where the arm stays the same the clip has the very videos of the candidate before, and only the other clip is drawn again."""
        same, other = "hold_000001", "hold_000002"
        raw, before = self.d / "set" / "raw", self.d / "before" / "raw"
        self.cameras[other]["used"] = 9
        self.draw(other, np.asarray(Image.open(self.d / "root" / "images" / f"{other}.png")), np.load(self.d / "root" / "actions" / f"{other}.npy"))
        for i in (same, other):
            self.cameras[i]["second"] = i == other
        (raw / "videos").rename(raw / "rough")
        for folder in (raw / "videos", raw / "repainted" / "videos", self.d / "set" / "anchor_t20" / "videos"):
            folder.mkdir(parents=True, exist_ok=True)
            for i in (same, other):
                (folder / f"{i}.mp4").write_text(i)
        shutil.copytree(self.d / "set", self.d / "before")
        (before / "rough" / f"{other}.mp4").write_text("of the first arm")
        judge = self.d / "judge.pt"
        judge.write_text("weights")
        model, flags, source, want = vr.PAINTERS["n1"]
        record = {**want(0.9), "adapter": model, "abs_mode": "auto", "n": 1, "newer": [], "routed": {}, source: str(raw / "rough"), "turned": [], "pose_hidden": [], "mirrored_at": 3.0}
        (raw / "repainted" / "gen_stats.json").write_text(json.dumps(record))
        top = {"way": "j1 n1 0.9", "repaint": 0.9, "model": model, "flags": flags, "judge": str(judge), "judge_sha256": vr.sha256(judge), "second": [other],
               "kept": [same], "like": str(before), "not_trusted": [], "finished": []}
        root, looked = str(self.d / "root"), []
        with mock.patch.dict(vr.R0N_SETS, {root: str(self.d / "before")}), mock.patch.dict(vr.JUDGES, {"j1": str(judge)}), \
                mock.patch.object(vr, "check_choice", lambda *a: looked.append(a[1]) or []):
            self.assertEqual((self.problems(**top), looked), ([], [root]))
            for change in ({"judge_sha256": "x"}, {"second": []}, {"kept": []}, {"kept": [same, other]}, {"like": "elsewhere"}, {"judge": "other.pt"}):
                self.assertEqual(len(self.problems(**{**top, **change})), 1, change)
            (before / "videos" / f"{same}.mp4").write_text("another one")
            self.assertIn("but another one that counts", self.problems(**top)[0])
            (before / "videos" / f"{same}.mp4").write_text(same)
            (before / "rough" / f"{other}.mp4").write_bytes((raw / "rough" / f"{other}.mp4").read_bytes())  # then nothing was left for the model to draw
            (raw / "repainted" / "gen_stats.json").unlink()
            self.assertEqual(self.problems(**{**top, "kept": [same, other]}), [])

    def test_the_choice_between_two_arms(self):
        """Our own look at the pictures: which answer the rule takes, and whether it is the camera that the generator has kept."""
        ids, root = [f"c{k:02}" for k in range(20)], str(self.d / "root")
        for i in ids:
            Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(self.d / "root" / "images" / f"{i}.png")
        camera, zero = (torch.tensor(self.cameras["hold_000001"][k], dtype=torch.float64) for k in ("camera", "zero"))
        moved = camera + torch.tensor([0.0, 0, 0, 0, 0.1, 0, 0])
        answers = lambda points=9: ({"camera": camera, "zero": zero, "used": torch.ones(9)}, {"camera": moved, "zero": zero, "used": torch.ones(points)})
        read = {i: (np.zeros((16, 6)), None) for i in ids}
        kept = lambda second, **kw: {"camera": (moved if second else camera).tolist(), "zero": zero.tolist(), "used": 9, "second": second, **kw}

        def problems(cameras, scores=(0.0, 0.5), points=9):
            looked = []
            two = lambda looker, picture, q: looked.append(1) or (*answers(points), list(scores))
            with mock.patch.multiple(vr, careful=lambda *a: None, two_answers=two), contextlib.redirect_stdout(io.StringIO()):
                return len(vr.check_choice("set", root, "j1", "finder.pt", read, cameras)), len(looked)

        self.assertEqual(problems({i: kept(False) for i in ids}), (0, 3))  # every 8th
        self.assertEqual(problems({i: kept(True) for i in ids}, scores=(0.0, 1.5)), (0, 20))  # all with another arm
        self.assertEqual(problems({i: kept(True) for i in ids}), (1, 20))  # the second answer is not much better
        self.assertEqual(problems({i: kept(True) for i in ids}, scores=(0.0, 1.5), points=4), (1, 20))
        self.assertEqual(problems({i: {**kept(True), "camera": camera.tolist()} for i in ids}, scores=(0.0, 1.5)), (1, 20))
        self.assertEqual(problems({i: {**kept(True), "camera": camera.tolist() if i in ids[:2] else moved.tolist()} for i in ids}, scores=(0.0, 1.5)), (0, 20))
        self.assertEqual(problems({i: {**kept(False, used=3), "camera": moved.tolist()} for i in ids}), (0, 3))  # nobody uses that camera

    def test_drawn_by_a_network(self):
        """Its videos are what its weights make of the rough ones, and a model may draw them again."""
        raw, i, small = self.d / "set" / "raw", "hold_000001", (16, 32, 64, 64, 64)
        picture, a = np.asarray(Image.open(self.d / "root" / "images" / f"{i}.png")), np.load(self.d / "root" / "actions" / f"{i}.npy")
        camera, zero = (torch.tensor(self.cameras[i][k], dtype=torch.float64) for k in ("camera", "zero"))
        (raw / "videos").rename(raw / "rough")
        (raw / "videos").mkdir()
        (raw / "rough" / "hold_000002.mp4").replace(raw / "videos" / "hold_000002.mp4")
        for n in (0, 1):
            torch.manual_seed(n)
            net = paint.Painter(small)
            with torch.no_grad():
                for p in net.end.parameters():
                    p.add_(torch.randn_like(p))
            torch.save({"net": {k: v.half() for k, v in net.state_dict().items()}, "widths": small, "step": 1, "steps": 1}, self.d / f"paint{n}.pt")
        path = str(self.d / "paint0.pt")
        used = lambda path: {"drawer": path, "drawer_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
        with mock.patch.object(paint, "SIZE", (64, 80)), mock.patch.dict(vr.DRAWERS, {"p1": path}):
            write_mp4(paint.draw(paint.load(Path(path), "cpu"), picture, torch.from_numpy(a), camera, zero), raw / "videos" / f"{i}.mp4")
            self.assertEqual(self.problems("p1", **used(path)), [])
            for change, problems in (({"drawer": "other.pt"}, 1), ({"drawer_sha256": "of weights that are there no more"}, 1), ({"repaint": 0.9}, 1), ({"drawer": None, "drawer_sha256": None}, 2)):
                self.assertEqual(len(self.problems("p1", **{**used(path), **change})), problems, change)
            self.assertEqual(len(self.problems(**used(path))), 3)  # these are not the rough videos themselves
            with mock.patch.dict(vr.DRAWERS, {"p1": str(self.d / "paint1.pt")}):
                self.assertIn("1 videos are not what the network draws", self.problems("p1", **used(vr.DRAWERS["p1"]))[0])

            (raw / "better").mkdir()
            (raw / "videos" / f"{i}.mp4").replace(raw / "better" / f"{i}.mp4")
            (raw / "repainted" / "videos").mkdir(parents=True)
            for folder in (raw / "videos", raw / "repainted" / "videos"):
                (folder / f"{i}.mp4").write_text("drawn again")
                (folder / "hold_000002.mp4").write_bytes((self.d / "fallback" / "hold_000002.mp4").read_bytes())
            model, flags, source, want = vr.PAINTERS["n1"]
            for start, problems in (("better", 0), ("rough", 1)):
                record = {**want(0.75), "adapter": model, "abs_mode": "auto", "n": 1, "newer": [], "routed": {}, source: str(raw / start), "turned": [], "pose_hidden": [], "mirrored_at": 3.0}
                (raw / "repainted" / "gen_stats.json").write_text(json.dumps(record))
                self.assertEqual(len(self.problems("p1 n1 0.75", **used(path), repaint=0.75, model=model, flags=flags)), problems, start)


class DrawerTest(unittest.TestCase):
    """What a network that draws has learned from."""

    def test_clips_and_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, robots = Path(tmp), np.array(["a/x", "b/y", "u1/held_out"])
            (d / "configs").mkdir()
            order = {"names": robots, "dataset": np.array([0, 1, 0, 1, 0, 1, 2] * 3), "episode": np.array([0, 1, 2, 3, 2, 1, 4] * 3),
                     "video": np.array([f"r/videos/episode_{n:06d}.mp4" for n in (5, 0, 6, 1, 0)])}
            np.savez(d / "plan.npz", **order)
            np.savez(d / "configs" / "arm_cameras.npz", names=robots[::-1], dataset=[2, 2, 1, 1, 0], episode=[5, 6, 0, 1, 0], share=[0.9, 0.6, 0.59, 0.7, 0.0])
            (d / "configs" / "frozen_videos.json").write_text(json.dumps({"videos": ["r/videos/episode_000006.mp4"]}))
            learned = {"clips": 3, "batch": 3, "errors": {"moved": 15.0}}
            recipe = {**learned, "plan": hashlib.sha256((d / "plan.npz").read_bytes()).hexdigest()}
            state = lambda step=1, **other: torch.save({"step": step, "recipe": {**recipe, **other}}, d / "p.pt")
            with mock.patch.multiple(vr, PLAN=str(d / "plan.npz"), DRAWERS={"p": str(d / "p.pt")}, DRAWN={"p": learned}, windows=lambda: WHO), \
                    mock.patch.object(vs, "REPO", str(d)):
                state()  # the camera of episode 0 of b/y agrees with too few points, episode 6 of a/x stands still
                self.assertEqual(vr.learned_from(vr.PLAN, 3), [(0, "a/x", 5), (3, "b/y", 1), (7, "a/x", 5)])
                self.assertEqual(vr.check_drawer("p"), ([], {"clips": 3, "last_place": 7, "robots": 2, "episodes": 2}))
                for change in ({"batch": 1}, {"clips": 6}, {"errors": {"moved": 10.0}}, {"plan": "another"}, {"new": 1}, {"step": 0}):
                    state(**change)
                    self.assertEqual(len(vr.check_drawer("p")[0]), 1, change)
                state()
                for way, weights in (("alone", vr.sha256(d / "p.pt")), ("n1_0.9", "of others")):
                    (d / "look" / way / "raw").mkdir(parents=True)
                    (d / "look" / way / "raw" / "gen_stats.json").write_text(json.dumps({"drawer_sha256": weights}))
                    problems, _ = vr.check_drawer("p")
                self.assertEqual(problems, ["1 of the 2 ways to choose from were drawn with other weights of p"])
                np.savez(d / "configs" / "arm_cameras.npz", names=robots, dataset=[0, 2], episode=[5, 0], share=[0.9, 0.9])
                state()
                self.assertIn("['u1/held_out']", vr.check_drawer("p")[0][-1])  # u1 is an uploader of the holdout


class CommandsTest(unittest.TestCase):
    def test_to_the_last_digit_as_the_generator_reads_them(self):
        a = np.random.default_rng(0).uniform(-120, 120, (16, 6)).astype(np.float32)
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "actions").mkdir()
            np.save(Path(root) / "actions" / "x.npy", a)
            with mock.patch.object(vs, "written_newer", return_value=True):
                np.testing.assert_array_equal(vr.commands(root, "x")[0], to_older(a))
                np.testing.assert_array_equal(vr.commands(root, "x", None)[0], a)
            for way, want in (("newer", to_older(a)), ("turned", turn_round(a))):
                np.testing.assert_array_equal(vr.commands(root, "x", way)[0], want)


class InputTest(unittest.TestCase):
    """A model that takes rough videos as an input: verify_stage asks verify_rough what its generator had to do."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.ids = IDS[:40]
        (self.d / "root" / "actions").mkdir(parents=True)
        (self.d / "raw").mkdir()
        for i in self.ids:
            np.save(self.d / "root" / "actions" / f"{i}.npy", np.tile([0.0, 100, 90, 60, 0, 10], (16, 1)).astype(np.float32))
        self.cameras = {i: {"camera": [-0.105, 1.74, 0.95, -0.6, -0.05, 0.02, 0.8], "zero": [0.0] * 6, "used": 9} for i in self.ids}
        self.cameras[self.ids[3]]["used"] = 4
        self.before = json.loads(json.dumps(self.cameras))

    def problems(self, val=None, clips=16, **changed):
        val = {"act_0.3": 0.3, "act_1.0": 0.2, "act_skill": 0.5, "act_motion_0.3": 9.0, "rough_0.3": 0.31, "rough_1.0": 0.18, "bare_0.3": 0.1, **(val or {})}
        rows = [{"step": 1, "clip": 8, "val": {**val, "act_0.3": 0.1}}, {"step": 2, "clip": 16, "loss": 0.1}, {"step": 2, "clip": 16, "val": val}]
        (self.d / "log.jsonl").write_text("\n".join(map(json.dumps, rows)))
        notes = {"abs_mode": "auto", "n": 40, "adapter": str(self.d / "a.pt"), "adapter_clips": clips, "without_camera": [self.ids[3]], "rough_only": True}
        (self.d / "raw" / "gen_stats.json").write_text(json.dumps({**notes, **changed}))
        (self.d / "raw" / "cameras.json").write_text(json.dumps(self.cameras))
        (self.d / "before.json").write_text(json.dumps(self.before))
        root = str(self.d / "root")
        with mock.patch.object(vs, "expected_notes", lambda *a: {}), mock.patch.dict(vr.FOUND, {root: str(self.d / "before.json")}):
            return vs.check_settings(str(self.d), str(self.d / "a.pt"), {"abs_mode": "auto"}, root, {"rough": True})

    def test_the_numbers_are_left_out_if_the_last_validation_says_so(self):
        self.assertEqual(self.problems(), [])
        self.assertIn("rough_only is False, expected True", self.problems(rough_only=False)[0])
        self.assertEqual(self.problems({"rough_1.0": 0.2}, rough_only=False), [])
        self.assertIn("expected None", self.problems(clips=24)[0])

    def test_cameras(self):
        self.assertIn("without_camera", self.problems(without_camera=[])[0])
        self.assertIn("judge", self.problems(judge=str(vr.JUDGE))[0])  # nobody has registered that another network may have a say
        for i in self.ids[4:6]:  # two of 40 may differ from run to run
            self.cameras[i]["camera"][4] += 0.05
        self.assertEqual(self.problems(), [])
        self.before[self.ids[6]]["used"] = 3
        self.assertIn("1 pictures have a camera in one run alone and 2 another one", self.problems()[0])
        self.before = {}  # nobody has looked at these pictures before
        self.assertEqual(self.problems(), [])
        self.cameras[self.ids[0]]["camera"] = [-0.1, 0.5, 0.0, 0.0, -0.1, 0.0, 0.9]
        self.assertIn("1 cameras look through the desk", self.problems()[0])


class FinderTest(unittest.TestCase):
    def test_errors_in_pixels(self):
        """A network without training on painted frames: our errors are those of wmgen.arm.learn, and the episode of a window that has
        to stay unseen is left out."""
        with tempfile.TemporaryDirectory() as tmp:
            d, camera, rng = Path(tmp), camera_above(), np.random.default_rng(0)
            q = REST[None] + torch.from_numpy(rng.normal(size=(8, 6)) * 8)
            jpg = [cv2.imencode(".jpg", cv2.resize(painted(camera, x, 240, 320), (320, 240))[:, :, ::-1])[1] for x in q]
            (d / "holdout").mkdir()
            np.savez(d / "holdout" / "c__z.npz", jpg=np.concatenate(jpg), size=[len(j) for j in jpg], q=q.float().numpy(), episode=[0] * 5 + [1] * 3, mask=np.zeros((8, 9600), np.uint8))
            table = {"c/z": {"split": "holdout", "episodes": [0, 1], "camera": camera.tolist(), "zero": [0.0] * 6}}
            torch.manual_seed(0)
            net = finder.Finder("resnet18", pretrained=False).eval()
            torch.save({"net": net.state_dict(), "backbone": "resnet18", "step": 3}, d / "finder.pt")
            pd.DataFrame({"sample_id": ["hold_000001", "hold_000002"], "user": "c", "dataset": "z", "episode_index": [0, 1]}).to_csv(d / "windows.csv", index=False)
            with mock.patch.multiple(vr, ARM=str(d), fits=lambda: table, clips=lambda root: ["hold_000001"]), mock.patch.object(vs, "FULL", str(d)):
                ours = vr.seen_points(d / "finder.pt")
            theirs = np.nanmedian(learn.errors(net, learn.Frames([d / "holdout"], table, ["c/z"]), torch.device("cpu"))[:5], 1)
            self.assertEqual(ours["step"], 3)
            self.assertAlmostEqual(ours["median"]["c/z"], float(np.median(theirs)), delta=0.06)
            self.assertAlmostEqual(ours["far"]["c/z"], float((theirs > 100).mean()), delta=0.001)


if __name__ == "__main__":
    unittest.main()
