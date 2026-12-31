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
from wmgen.arm import finder, gen, learn, look, match_check, paint, rough, shown, stage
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

    def test_the_earlier_candidates(self):
        """A candidate is laid beside those whose gate has judged, and not beside itself."""
        with tempfile.TemporaryDirectory() as tmp:
            rivals = {k: (str(Path(tmp) / k), f"gates_{k.lower()}") for k in ("R0n", "R1", "R1n", "R1s")}
            for k in ("R0n", "R1", "R1n"):
                Path(rivals[k][0]).mkdir()
                (Path(rivals[k][0]) / "verdict.json").write_text("{}")
            with mock.patch.multiple(vr, RIVALS=rivals, windows=lambda: WHO, readings=lambda *_: "read", clips=lambda f: IDS[:64] if f == vs.SUB64 else IDS,
                                     reference=lambda: ("ours", "read"), rival=lambda folder, name: (name, "read"),
                                     compare=lambda found, base, read, usual, ids, who: (base, len(ids))):
                self.assertEqual(vr.beside({}, "gates_r1n_full_t20"), {"submission 5": {"192": ("ours", 192), "128": ("ours", 128)}, **{
                    k: {"192": (f"gates_{k.lower()}", 192), "128": (f"gates_{k.lower()}", 128)} for k in ("R0n", "R1")}})
                self.assertEqual(list(vr.beside({}, "gates_r3_full_t20")), ["submission 5", "R0n", "R1", "R1n"])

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

    def test_what_a_window_does_and_whose_it_is(self):
        """Windows that are worse by more than 0.1 less those that are better by as much; and errors by episodes, where these are told."""
        ids, usual = IDS[:8], reads(pd.Series(np.full(192, 0.3), IDS))
        base = {m: pd.DataFrame({"dino": 0.2, "r3d": 0.1, "action": 0.5, "visual": 0.09, "T": 0.29}, index=ids) for m in vs.IDMS}
        change = lambda *by: {m: base[m].assign(T=0.29 + np.array(by) + s) for m, s in zip(vs.IDMS, (0.3, -0.3))}  # both judges together count
        mixed = change(0.11, 0.11, 0.09, -0.11, -0.09, 0, 0, 0)
        self.assertEqual(vr.compare(mixed, base, usual, usual, ids, WHO)["ruined"], 1)
        self.assertEqual(vr.compare(change(-0.11, *[0] * 7), base, usual, usual, ids, WHO)["ruined"], -1)
        twice = WHO.assign(episode=[f"e{i // 2}" for i in range(192)])
        d = vr.compare(change(0.1, 0.1, -0.1, -0.1, 0.1, 0.1, -0.1, -0.1), base, usual, usual, ids, twice)["T"]
        self.assertAlmostEqual(d["episodes"]["se"] / d["windows"]["se"], 2**0.5, delta=0.25)  # two windows of one episode go together
        self.assertNotIn("episodes", vr.compare(mixed, base, usual, usual, ids, WHO)["T"])
        shares = lambda **told: [x["share"] for x in vr.compare(mixed, base, usual, usual, ids, WHO, **told)["motion"]]
        np.testing.assert_allclose(shares(told=2 * commanded(ids)), np.array(shares()) / 2)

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

    def test_two_arms_that_move(self):
        """wmgen.arm.match_check reads the same scores in the same way."""
        w, rng, seen = pd.read_csv(vr.TRIED), np.random.default_rng(5), set()
        w.index = [f"arm_{i:06d}" for i in range(len(w))]
        w = w.assign(robot=w.user + "/" + w.dataset, episode=w.episode_index)
        self.assertEqual((len(w), vr.KNOWN, vr.RULE["others"]), (288, match_check.KNOWN, match_check.MORE))
        self.assertTrue(vs.same_file(vr.TRIED, str(match_check.WINDOWS)))
        for beside, others in ((-0.03, 0.0), (-0.001, 0.0), (-0.03, 0.05), (0.01, 0.05)):
            on = w.robot.str.startswith("bensprenger/") & (rng.random(288) < 0.5) | (rng.random(288) < 0.1)
            better = np.where(w.robot[on].str.startswith("bensprenger/"), beside, others) + 0.02 * rng.normal(size=int(on.sum()))
            gain = {m: pd.Series(better + 0.01 * rng.normal(size=len(better)), w.index[on]) for m in vs.IDMS}
            ours, theirs = vr.judge_both(gain, w), match_check.read(w, gain)
            for a, b in ((ours, theirs), (ours["without_what_was_known"], theirs["without what was known"])):
                self.assertAlmostEqual(a["others"]["mean"], b["T, others"])
                for k, v in b["T, robots with another arm"].items():
                    self.assertAlmostEqual(a["beside_another_arm"][k], v)
            self.assertEqual((ours["two_arms_move_in"], ours["conditions"], ours["accepted"]), (int(on.sum()), list(theirs["checks"].values()), theirs["accepted"]))
            seen.add(tuple(ours["conditions"]))
        self.assertEqual(len(seen), 4)

    def test_two_arms_move_only_where_that_was_measured(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(vs, "SCORES", d), mock.patch.object(vr, "JUDGE", str(Path(d) / "judge.pt")):
            Path(vr.JUDGE).write_text("weights")
            self.assertEqual(len(vr.may_move_both()), 1)
            for change, problems in (({}, 0), ({"verdict": {"accepted": False}}, 1), ({"state": "waiting"}, 1), ({"sha256": "x"}, 1)):
                report = {"state": "done", "sha256": vr.sha256(vr.JUDGE), "verdict": {"accepted": True}, **change}
                (Path(d) / "rough_both.json").write_text(json.dumps(report))
                self.assertEqual(len(vr.may_move_both()), problems, change)

    def test_rows_of_clips_with_the_same_video(self):
        with tempfile.TemporaryDirectory() as d:
            t = pd.DataFrame({"sample_id": ["a", "a", "b", "b"], "feature_component": ["x", "y"] * 2, "feature_json": ["[1]", "[2]", "[3]", "[4]"]})
            t.to_csv(Path(d) / "old.csv", index=False)
            t.assign(feature_json=["[1]", "[9]", "[3]", "[8]"]).iloc[::-1].to_csv(Path(d) / "new.csv", index=False)
            self.assertEqual([vr.rows_apart(Path(d) / "new.csv", Path(d) / "old.csv", x) for x in ([], ["a"], ["a", "b"])], [["a", "b"], ["b"], []])

    def test_the_judge_has_the_registered_training(self):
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
                  two_arms=None, judged=None):
        """two_arms: {window in which two arms move: T of R0n's video minus that of the new one}. judged: our report on the test of that. worse: by how much a gate's videos have a higher T than the rough ones as they are. beaten: by how much R0n's videos have a higher T
        than those of a network that draws. In `draw` the rough ones as they are have one that is higher by 0.03, and each of the ways to
        draw again one that is higher by 0.001 than the way before."""
        drawer, painter, level = vr.parts(way)
        judge, two_arms = vr.judge_in(way), pd.Series(two_arms or {}, dtype=float)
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
            arm = two_arms.reindex(IDS).fillna(0) if prefix == "rough_gate_n1_0.9_full" else 0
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
                against = vr.compare(rough, {m: rough[m].assign(T=rough[m]["T"] + two_arms.reindex(IDS).fillna(0)) for m in vs.IDMS}, usual, usual, ids, WHO)
                worse = float(-two_arms.sum()) > 0
                told.update(against={"gate": vr.R0N, **differences(against)}, PASS=told["PASS"] and not worse,
                            two_arms={"windows": list(two_arms.index), "T": (-two_arms).to_dict(), "worse": worse})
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
            (d / "rough_both.json").write_text(json.dumps({"state": "done", "verdict": {"accepted": True}, "sha256": vr.sha256(d / "judge.pt"), **(judged or {})}))
            rows = pd.DataFrame({"sample_id": IDS[:6], "feature_component": "x", "feature_json": "[1]"})
            for folder, name, names in ((d / "r0n" / "full", "old", IDS), (out / "full", "new", IDS), (d / "r0n_sub", "old", IDS[:6]), (d / "sub", "new", IDS[:6])):
                (folder / "anchor_t20" / "videos").mkdir(parents=True, exist_ok=True)
                for i in names:
                    changed = i in two_arms.index or folder == d / "sub" and i == IDS[1]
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
                mock.patch.multiple(vr, JUDGE=str(d / "judge.pt"), JUDGES={"j1": str(d / "judge.pt")}, R0N=str(d / "r0n") if judge else vr.R0N, R0N_SETS={vs.EVAL: str(d / "r0n_sub")}), \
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

    def test_gate_with_two_arms(self):
        """The few windows in which two arms move must not be worse than R0n's in sum; the others are its very videos and keep their scores."""
        way, name = "j1 n1 0.9", "rough_gate_j1_n1_0.9"
        good = dict(zip(IDS[100:106], (0.10, 0.12, 0.08, 0.11, 0.09, 0.10)))
        r = self.run_check("gate", way=way, two_arms=good)
        self.assertEqual((r["problems"], r["what"], r["verdict"]["PASS"], r["gate"]["PASS"]), ([], "gate_j1_n1_0.9", True, True))
        self.assertEqual((r["two_arms"]["windows"], round(r["two_arms"]["sum"], 4)), (IDS[100:106], -0.6))
        self.assertAlmostEqual(r["minus_r0_n1"]["T"]["mean"], -0.6 / 128, places=4)
        self.assertEqual((r["eval"]["changed_from_r0_n1"], round(r["eval"]["width"], 4), r["eval"]["rows_of_other_clips"]), (1, 0.0012, []))
        self.assertEqual(self.asked, [(name + "_full", "t20", "raw"), ("rough_gate_n1_0.9_full", "t20", "raw"), *((f"{name}_{part}", "t20") for part in ("newer", "shift", "rel"))])
        self.assertEqual(self.liked[0], dict.fromkeys(("t20", "raw"), "rough_gate_n1_0.9_full"))
        self.assertEqual(self.liked[2], {"t20": "rough_gate_n1_0.9_newer"})
        for few, passes in (({IDS[100]: 0.01}, True), ({**good, IDS[106]: -0.5}, True), ({**good, IDS[106]: -0.7}, False), ({}, True)):
            r = self.run_check("gate", way=way, two_arms=few)
            self.assertEqual((r["problems"], r["verdict"]["PASS"], "gate" in r), ([], passes, passes))
        told = {"windows": list(good)[:5], "T": {}, "worse": False}
        self.assertIn("5 windows of the gate, worse: False; ours 6", self.run_check("gate", way=way, two_arms=good, lead={"two_arms": told})["problems"][0])
        for judged in ({"verdict": {"accepted": False}}, {"state": "waiting"}, {"sha256": "x"}):
            self.assertIn("what was measured says no", self.run_check("gate", way=way, two_arms=good, judged=judged)["problems"][0])

    def both(self, lead=None, **wrong):
        """The check of the rule for two arms, with the videos and the scores replaced. lead: what the lead's check.json has instead.
        wrong: {file in the lead's folder: what is in it}"""
        with tempfile.TemporaryDirectory() as tmp:
            d, w, asked = Path(tmp), pd.read_csv(vr.TRIED), []
            w.insert(0, "sample_id", [f"arm_{i:06d}" for i in range(288)])
            some = w.sample_id[(w.user == "bensprenger") & (w.index % 4 == 0)]
            found = {i: {"camera": [0.1], "second": {"camera": [0.2]} if i in set(some) else None} for i in w.sample_id}
            for part, end in (("images", "png"), ("actions", "npy"), ("gt_videos", "mp4")):
                for folder, names in (("clips", w.sample_id), ("changed", some)):
                    (d / folder / part).mkdir(parents=True)
                    for i in names:
                        (d / folder / part / f"{i}.{end}").write_text(i)
            gain = {m: pd.Series(np.linspace(-0.05, 0.01, len(some)), some) for m in vs.IDMS}
            told = match_check.read(w.set_index("sample_id"), gain)
            files = {"clips/windows.csv": w.to_csv(index=False), "both/cameras.json": json.dumps(found), "check.json": json.dumps({**told, **(lead or {})}),
                     "first/known.json": json.dumps({i: {**found[i], "second": None} for i in some}), "judge.pt": "weights"}
            for name, text in {**files, **wrong}.items():
                (d / name).parent.mkdir(parents=True, exist_ok=True)
                (d / name).write_text(text)
            table = lambda x: pd.DataFrame({"T": x})
            score = lambda prefix, holdout, arms: asked.append((prefix, holdout, arms)) or {
                **{("first", m): table(0 * gain[m]) for m in vs.IDMS}, **{("both", m): table(gain[m]) for m in vs.IDMS}}
            sets = lambda *a, **k: asked.append((a, k)) or []
            with mock.patch.multiple(vs, SCORES=str(d), score=score), \
                    mock.patch.multiple(vr, BOTH=str(d), JUDGE=str(d / "judge.pt"), check_set=sets, check_judge=lambda p: [], the_finder=lambda: "finder.pt"), \
                    mock.patch("time.sleep"), mock.patch.object(sys, "argv", ["verify_rough.py", "both"]), contextlib.redirect_stdout(io.StringIO()):
                code = vr.main()
            report = json.loads((d / "rough_both.json").read_text())
            self.assertEqual((code, report["state"], report["sha256"]), (int(bool(report["problems"])), "done", vr.sha256(d / "judge.pt")))
            return report, [(tuple(str(x).replace(str(d), "") for x in a), k) if isinstance(a, tuple) else a for a, *_, k in asked]

    def test_the_rule_for_two_arms(self):
        r, asked = self.both()
        self.assertEqual((r["problems"], r["verdict"]["accepted"], r["verdict"]["two_arms_move_in"], len(asked)), ([], True, 48, 3))
        files = {i: 1 for i in range(288)}
        self.assertIn("not those of the registered list", self.both(**{"clips/windows.csv": pd.DataFrame(files, index=[0]).to_csv(index=False)})[0]["problems"][0])
        self.assertIn("not moved with the cameras", self.both(**{"first/known.json": "{}"})[0]["problems"][0])
        self.assertIn("does not hold the files", self.both(**{"changed/actions/arm_000288.npy": "one more"})[0]["problems"][0])
        for lead, n in (({"accepted": False}, 1), ({"two arms move in": 47}, 1), ({"T, others": 0.5}, 1), ({"T, robots with another arm": {"windows": 191, "upper": 0.0}}, 2),
                        ({"without what was known": {"T, robots with another arm": {"idm_v1": 1.0}, "T, others": 1.0}}, 2)):
            self.assertEqual(len(self.both(lead=lead)[0]["problems"]), n, lead)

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
        q = measured(torch.from_numpy(a))[:16] + torch.tensor([turn, 0, 0, 0, 0, 0])
        video, _ = rough.laid([rough.rough_video(picture, q + zero, camera, picture.shape[:2], source=1) for camera, zero in look.arms(self.cameras[i])])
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


    def test_two_arms_in_one_video(self):
        rng = np.random.default_rng(1)
        one, other = ([torch.from_numpy(rng.integers(0, n, size, np.uint8)) for n, size in ((255, (2, 6, 8, 3)), (4, (2, 6, 8)))] for _ in range(2))
        self.assertEqual([bool((vr.together(*v) == rough.laid(v)[0].numpy()).all()) for v in ([one], [one, other])], [True, True])

    def test_two_arms_move(self):
        """Where one arm moves the clip has the very videos of the candidate before, and only the other clip is drawn again."""
        same, other = "hold_000001", "hold_000002"
        raw, before = self.d / "set" / "raw", self.d / "before" / "raw"
        self.cameras[same]["second"] = None
        self.cameras[other].update(used=9, second={**self.cameras[same], "camera": [-0.1, 2.6, 0.0, 0.0, 0.1, 0.1, 0.9]})
        self.draw(other, np.asarray(Image.open(self.d / "root" / "images" / f"{other}.png")), np.load(self.d / "root" / "actions" / f"{other}.npy"))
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
                mock.patch.object(vr, "two_arms", lambda *a: looked.append(a[1:]) or ([], [other])):
            self.assertEqual((self.problems(**top), looked), ([], [(root, str(judge), "raw")]))
            for change in ({"judge_sha256": "x"}, {"second": []}, {"kept": []}, {"kept": [same, other]}, {"like": "elsewhere"}, {"judge": "other.pt"}):
                self.assertEqual(len(self.problems(**{**top, **change})), 1, change)
            two, self.cameras[other]["second"] = self.cameras[other]["second"], None
            self.assertIn("1 rough videos are not what", self.problems(**top)[0])  # they show an arm that moves for no reason
            self.cameras[other]["second"] = {**two, "camera": [-0.1, 0.5, 0.0, 0.0, -0.1, 0.0, 0.9]}
            self.assertIn("1 cameras look through the desk", self.problems(**top)[0])
            self.cameras[other]["second"] = two
            (before / "videos" / f"{same}.mp4").write_text("another one")
            self.assertIn("but another one that counts", self.problems(**top)[0])
            (before / "videos" / f"{same}.mp4").write_text(same)
            (before / "rough" / f"{other}.mp4").write_bytes((raw / "rough" / f"{other}.mp4").read_bytes())  # then nothing was left for the model to draw
            (raw / "repainted" / "gen_stats.json").unlink()
            self.assertEqual(self.problems(**{**top, "kept": [same, other]}), [])

    def test_every_clip_has_a_rough_video(self):
        """In the test of the rule for two arms, whose windows have no other videos: also a clip whose camera nobody trusts."""
        i = "hold_000002"
        self.draw(i, np.asarray(Image.open(self.d / "root" / "images" / f"{i}.png")), np.load(self.d / "root" / "actions" / f"{i}.npy"))
        (self.d / "set" / "raw").rename(self.d / "set" / "first")
        shutil.rmtree(self.d / "set" / "anchor_t20")
        cameras = str(self.d / "known.json")

        def problems(**changed):
            for name, x in (("gen_stats.json", {**self.stats, "fallback": None, "finished": [], "cameras": cameras, **changed}), ("cameras.json", self.cameras)):
                (self.d / "set" / "first" / name).write_text(json.dumps(x))
            return vr.check_set(str(self.d / "set"), str(self.d / "finder.pt"), str(self.d / "root"), cameras_from=cameras, raw="first")

        self.assertEqual(problems(), [])
        self.assertEqual([len(problems(**x)) for x in ({"finished": [i]}, {"fallback": "elsewhere"}, {"cameras": None}, {"judge_sha256": "x"})], [1] * 4)
        self.cameras[i]["zero"] = [0.0, 6.0, -1.0, 2.0, 0.0, 0.0]
        self.assertIn("1 rough videos are not what", problems()[0])

    def test_where_two_arms_move(self):
        """Our own look at the pictures against what the generator has written down."""
        ids, root, made = [f"c{k:02}" for k in range(20)], self.d / "root", self.d / "set" / "raw"
        for i in ids:
            Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(root / "images" / f"{i}.png")
            np.save(root / "actions" / f"{i}.npy", np.zeros((16, 6), np.float32))
        (made / "gen_stats.json").write_text(json.dumps({"newer": [], "turned": []}))
        camera, zero = (torch.tensor(self.cameras["hold_000001"][k], dtype=torch.float64) for k in ("camera", "zero"))
        moved = camera + torch.tensor([0.0, 0, 0, 0, 0.1, 0, 0])
        kept = lambda camera, **kw: {"camera": camera.tolist(), "zero": zero.tolist(), "used": 9, **kw}
        one = lambda scores=(0.0, -0.5), **kw: kept(camera, scores=list(scores), second=None, **kw)
        two = lambda other=moved, points=9, scores=(0.0, 0.5): kept(camera, scores=list(scores), second=kept(other, used=points))

        def problems(cameras, better=0.5, points=9, times=1, notes=None, rounded=None):
            """better: by how much our judge prefers the second answer, or what it says when it is asked several times; rounded: this and the
            points of a network that rounds, if it says something else
            -> number of problems, of clips in which two arms move, and of pictures that we have looked at"""
            looked, answer = [], lambda camera, points=9: {"camera": camera, "zero": zero, "used": torch.ones(points)}
            ours = lambda better, points: (answer(camera), answer(moved, points), np.atleast_1d(better))
            (made / "cameras.json").write_text(json.dumps(cameras))
            with mock.patch.multiple(vr, careful=lambda *a: None, two_answers=lambda *a: looked.append(1) or ours(better, points),
                                     rounded_answers=lambda *a: ours(*(rounded or (better, points))), the_finder=lambda: "finder.pt", LOOKED={}), \
                    contextlib.redirect_stdout(io.StringIO()):
                for _ in range(times):
                    bad, second = vr.two_arms(str(self.d / "set"), str(root), "judge.pt", notes=notes)
            return len(bad), len(second), len(looked)

        self.assertEqual(problems({i: one() for i in ids}, better=-0.5), (0, 0, 3))  # every 8th
        self.assertEqual(problems({i: two() for i in ids}), (0, 20, 20))  # all with two arms
        self.assertEqual(problems({i: two() for i in ids}, times=3), (0, 20, 20))  # and only once
        self.assertEqual(problems({i: two() for i in ids}, better=-0.1), (1, 20, 20))  # the first answer is better
        self.assertEqual(problems({i: two() for i in ids}, better=[-0.1, -0.2, 0.1], notes=(seen := {})), (0, 20, 20))  # nobody knows: rounding decides
        self.assertEqual(seen, {"two_arms": 20, "looked_at": 20, "another_answer": [], "rounding_decides": ids})
        self.assertEqual(problems({i: two() for i in ids}, points=4), (1, 20, 20))
        self.assertEqual(problems({i: two() for i in ids}, points=4, rounded=(0.5, 9), notes=seen), (0, 20, 20))  # the GPU rounds, and so do we then
        self.assertEqual((seen["another_answer"], seen["rounding_decides"]), ([], ids))
        self.assertEqual(problems({i: two() for i in ids}, better=[-0.1, -0.2, 0.1], points=4), (1, 20, 20))
        self.assertEqual(problems({i: two(other=camera) for i in ids}), (1, 20, 20))  # another second arm
        self.assertEqual(problems({i: two(other=camera if i in ids[:2] else moved) for i in ids}), (0, 20, 20))
        self.assertEqual(problems({i: one((0.0, 0.5)) for i in ids}, points=4), (0, 0, 20))  # too few points must be the reason
        self.assertEqual(problems({i: one((0.0, 0.5)) for i in ids}), (1, 0, 20))
        self.assertEqual(problems({i: one((0.0, 0.5), used=4) for i in ids}, better=-0.5), (0, 0, 3))  # nobody uses this camera
        self.assertEqual(problems({i: two(points=4) if i == ids[0] else two() for i in ids}), (1, 20, 20))  # against the rule by its own record
        self.assertEqual(problems({i: two(scores=(0.5, 0.0)) if i == ids[0] else two() for i in ids}), (1, 20, 20))
        self.assertEqual(problems({i: kept(camera) for i in ids}), (1, 0, 0))  # made without the judge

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

    def problems(self, val=None, clips=16, want=None, trained=None, **changed):
        val = {"act_0.3": 0.3, "act_1.0": 0.2, "act_skill": 0.5, "act_motion_0.3": 9.0, "rough_0.3": 0.31, "rough_1.0": 0.18, "bare_0.3": 0.1, **(val or {})}
        rows = [{"step": 1, "clip": 8, "val": {**val, "act_0.3": 0.1}}, {"step": 2, "clip": 16, "loss": 0.1}, {"step": 2, "clip": 16, "val": val}]
        (self.d / "log.jsonl").write_text("\n".join(map(json.dumps, rows)))
        notes = {"abs_mode": "auto", "n": 40, "adapter": str(self.d / "a.pt"), "adapter_clips": clips, "without_camera": [self.ids[3]], "rough_only": True}
        (self.d / "raw" / "gen_stats.json").write_text(json.dumps({**notes, **changed}))
        (self.d / "raw" / "cameras.json").write_text(json.dumps(self.cameras))
        (self.d / "before.json").write_text(json.dumps(self.before))
        root = str(self.d / "root")
        with mock.patch.object(vs, "expected_notes", lambda *a: {}), mock.patch.dict(vr.FOUND, {root: str(self.d / "before.json")}):
            return vs.check_settings(str(self.d), str(self.d / "a.pt"), {"abs_mode": "auto", **(want or {})}, root, {"rough": True, **(trained or {})})

    def test_the_numbers_are_left_out_if_the_last_validation_says_so(self):
        self.assertEqual(self.problems(), [])
        self.assertIn("rough_only is False, expected True", self.problems(rough_only=False)[0])
        self.assertEqual(self.problems({"rough_1.0": 0.2}, rough_only=False), [])
        self.assertIn("expected None", self.problems(clips=24)[0])

    def test_cameras(self):
        self.assertIn("without_camera", self.problems(without_camera=[])[0])
        self.assertEqual(self.problems(n=36, without_camera=[]), [])  # a run that was taken up again after this clip says nothing about it
        self.assertIn("without_camera", self.problems(n=37, without_camera=[])[0])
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

    def test_ways_of_drawing_that_nobody_has_registered(self):
        for way in vs.UNUSED:
            self.assertRegex(" ".join(self.problems(**{way: 1.0})), f"^[^ ]*: {way} is 1.0, expected None$")
            self.assertEqual(self.problems(want={way: 1.0}, **{way: 1.0}), [])

    def test_a_model_of_the_arm(self):
        """STATUS 62 and 63: it is brought onto every arm with a camera. The weights have learned with it, or the text says so."""
        for i in self.ids:
            if i != self.ids[3]:  # its camera is not trusted
                self.cameras[i]["shapes"] = {"model": "abc", "0": {}}
        self.assertEqual(self.problems(trained={"solid": "abc"}, solid_sha256="abc"), [])
        self.assertEqual(self.problems(want={"solid": "x.npz", "solid_sha256": "abc"}, solid="x.npz", solid_sha256="abc"), [])
        for change, n in (({"trained": {"solid": "abc"}}, 1), ({"trained": {"solid": "abd"}, "solid_sha256": "abc"}, 2), ({"solid_sha256": "abc"}, 2),
                          ({"want": {"solid": "x.npz", "solid_sha256": "abc"}, "solid": "y.npz", "solid_sha256": "abc"}, 1), ({"trained": {"solid": "abc"}, "solid_sha256": "abc", "joints_sha256": "d"}, 1)):
            self.assertEqual(len(self.problems(**change)), n, change)
        del self.cameras[self.ids[5]]["shapes"]
        self.assertIn("1 pictures were looked at with other joints than None or another model of the arm than abc", self.problems(trained={"solid": "abc"}, solid_sha256="abc")[0])

    def test_joints_that_a_network_gives(self):
        """Its finder starts from other joints than before, so the zero points that it finds differ by as much, and the arm lies where it lay."""
        torch.manual_seed(0)
        net = shown.Shown()
        with torch.no_grad():
            net.net[-1].bias[:] = torch.tensor([4.0, 8, -7, 3, 0, 0]).repeat(17)
        torch.save(net.state_dict(), self.d / "joints.pt")
        told = torch.from_numpy(vr.commands(self.d / "root", self.ids[0])[0])
        with torch.no_grad():
            apart = (net.eval()(told) - measured(told))[0]
        self.assertGreater(float(apart.abs().max()), 6)
        name = vr.sha256(self.d / "joints.pt")
        about = {"trained": {"joints": name}, "joints_sha256": name}
        self.assertIn("40 pictures were looked at with other joints", self.problems(**about)[0])
        for i in self.ids:
            self.cameras[i]["joints"] = name
        self.assertRegex(self.problems(**about)[0], "39 another one than before")
        for i in self.ids:
            self.cameras[i]["zero"] = (-apart).tolist()
        self.assertEqual(self.problems(**about), [])
        self.assertEqual(len(self.problems()), 2)  # without the network the same cameras do not fit
        for n, i in enumerate(self.ids[4:9]):  # some may lie elsewhere: 4 of 40, with the usual joints 2
            self.cameras[i]["zero"] = [0.0] * 6
            self.assertEqual(len(self.problems(**about)), n // 4)
        torch.save({k: v + 1 for k, v in net.state_dict().items()}, self.d / "joints.pt")
        self.assertIn(f"is not {name}", self.problems(**about)[0])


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
