import argparse
import contextlib
import io
import json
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
from wmgen.arm import finder, learn, rough, stage
from wmgen.c3.pose import measured
from wmgen.conventions import to_older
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
        self.assertEqual((vr.RULE["gain"], vr.RULE["followed"], vr.RULE["levels"], vr.RULE["better"]),
                         (stage.MIN_GAIN, stage.MIN_FOLLOWED, stage.LEVELS, stage.MIN_BETTER))
        for painter, (model, flags, source, _) in vr.PAINTERS.items():
            _, adapter, folder, _, others = stage.PAINTERS[painter]
            self.assertTrue(vs.same_file(model, str(adapter)))
            self.assertEqual((["--" + source], flags), ([folder], others))
        self.assertEqual(set(vr.PAINTERS), set(stage.PAINTERS))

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
    """`look`, `repaint` and `gate` from the lead's files to our report, with the scores and the checks of the videos replaced."""

    def run_check(self, what, gain=0.1, lead=None, verdict=None, same=("hold_000005",), first=True, way=None, chosen="way", plain=None, worse=0.0, still=()):
        rng, d = np.random.default_rng(3), tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        d = Path(d.name)
        base = {m: table(rng) for m in vs.IDMS}
        rough = {m: base[m].assign(action=base[m].action - gain, T=base[m]["T"] - 0.4 * gain) for m in vs.IDMS}
        some = {vs.FULL: IDS, vs.EVAL: IDS[:6]}
        asked = []

        def score(prefix, holdout, arms):
            """The rough videos as they are (in the gate of videos drawn from them) have a T that is lower by `worse`."""
            asked.append((prefix, *arms))
            t = {m: rough[m].assign(T=rough[m]["T"] - worse) if way and prefix == "rough_gate_full" else rough[m] for m in vs.IDMS}
            return {(a, m): t[m].loc[some.get(holdout, IDS[:64])] for a in arms for m in vs.IDMS}

        usual = reads(pd.Series(np.full(192, 0.3), IDS))
        ids = IDS[64:] if what == "gate" else IDS[:64]
        ours = vr.compare(rough, base, usual, usual, ids, WHO)
        differences = lambda d: {**{k: {"mean": v, "se": 0.0} for k, v in vr.numbers(d).items()}, "movement": 1.0, "followed": 1.0}
        if what == "repaint":  # all six ways give the same videos as the rough ones, except the best
            better = {w: {m: rough[m].assign(T=rough[m]["T"] - 0.01 * (w == "n1 0.75")) for m in vs.IDMS} for w in vr.WAYS}
            against = vr.compare(better["n1 0.75"], base, usual, usual, ids, WHO)
            told = {"ways": {w: differences(vr.compare(better[w], rough, usual, usual, ids, WHO)) for w in vr.WAYS}, "best": "n1 0.75",
                    "chosen": "n1 0.75", "as_candidate": True, "reference": differences(against)}
            score = lambda prefix, holdout, arms: {(a, m): better.get(a.replace("_", " "), rough)[m].loc[IDS[:64]] for a in arms for m in vs.IDMS}
        else:
            told = {"anchor": "t20", **differences(ours), **({"PASS": vr.judge_unseen(ours)} if what == "gate" else vr.judge_look(ours))}
        told.update(lead or {})
        out = d / {"repaint": "look2"}.get(what, what)
        for folder in {d / "look", d / "look2", out / "full" / "raw", d / "sub" / "raw" / "videos", d / "sub" / "anchor_t20" / "videos", d / "kept"}:
            folder.mkdir(parents=True, exist_ok=True)
        (d / "look" / "look.json").write_text(json.dumps({"as_input": True, "as_candidate": first}))
        chosen = way if chosen == "way" else chosen
        (d / "look2" / "repaint.json").write_text(json.dumps({"chosen": chosen, "as_candidate": chosen is not None}))
        if plain:
            (d / "plain").mkdir()
            (d / "plain" / "verdict.json").write_text(json.dumps(plain))
        (out / f"{'look' if what == 'look2' else what}.json").write_text(json.dumps(told))
        cameras = {i: {"camera": [0.0] * 7, "zero": [0.0] * 6, "used": 9} for i in IDS[:64]}
        (out / "full" / "raw" / "cameras.json").write_text(json.dumps(cameras))
        (out / "run_args.json").write_text(json.dumps({"generator": "wmgen.arm.gen", "true_angles": True,
                                                     "gen_flags": "--abs-mode keep" + (" --repaint {1} --painter {0}".format(*way.split()) if way else "")}))
        good = {"anchor_choice": {"anchor": "t20"}, "G1": {"pass": True}, "G2": {"pass": True}, "PASS": True, **(verdict or {})}
        if told.get("PASS"):  # otherwise wmgen.v5_run does not follow
            (out / "verdict.json").write_text(json.dumps(good))
        (d / "sub" / "submission_x.csv").write_text("x")
        (d / "sub" / "raw" / "gen_stats.json").write_text(json.dumps({"not_trusted": ["hold_000005"]}))
        for i in IDS[:6]:
            (d / "kept" / f"{i}.mp4").write_text("kept")
            (d / "sub" / "anchor_t20" / "videos" / f"{i}.mp4").write_text("kept" if i in same else "new")
        errors = pd.DataFrame([(i, "r", k, 1.0, 1.0) for i in IDS[:3] for k in ("trusted", "simulated")], columns=["clip", "robot", "kind", "place", "motion"])
        bases = {"full": base, **{p: {m: base[m].loc[IDS[:64]] for m in vs.IDMS} for p in ("shift", "rel")}}
        argv = ["verify_rough.py", what, *(["--gate", str(out), "--submission", str(d / "sub")] if what == "gate" else []),
                *(["--painter", *way.replace(" ", " --level ").split()] if way else []), "--sure-points", "6"]
        with mock.patch.multiple(vs, SCORES=str(d), score=score, baselines=lambda: bases, check_eval=lambda sub, anchor, how: (how(sub), {"static": list(still)})), \
                mock.patch.multiple(vr, LOOK=str(d / "look"), AGAIN=str(d / "look2"), GATE=str(d / "plain"), SECOND=str(d / "no.pt"), check_set=lambda *a, **k: [], check_finder=lambda p: [], check_reference=lambda: [], windows=lambda: WHO,
                                    clips=lambda root: some.get(root, IDS[:64]), reference=lambda: (base, usual), readings=lambda *names: usual,
                                    camera_errors=lambda *a: errors), \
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

    def problems(self, way=None, folder="set", **changed):
        (self.d / folder / "raw" / "gen_stats.json").write_text(json.dumps({**self.stats, **changed}))
        (self.d / folder / "raw" / "cameras.json").write_text(json.dumps(self.cameras))
        root = str(self.d / "root")
        with mock.patch.dict(vr.FALLBACK, {root: str(self.d / "fallback")}), mock.patch.object(vs, "trained_with", lambda path: self.TRAINED):
            return vr.check_set(str(self.d / folder), str(self.d / "finder.pt"), root, way)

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
            self.assertEqual(self.problems(**top, cameras=str(Path(vr.AGAIN) / "full" / "raw" / "cameras.json")), [])
            for change in ({"seed": 1}, {"abs_mode": "keep"}, {"newer": ["hold_000001"]}, {source: "elsewhere"}, {"adapter": "other.pt"}, {"guidance": 2.0}):
                write(**change)
                self.assertEqual(len(self.problems(**top)), 1, (painter, change))
            write()
            self.assertEqual(len(self.problems(**{**top, "way": f"{painter} 0.6"})), 2)  # in both records
        (raw / "videos" / "hold_000001.mp4").write_text("something else")
        self.assertIn("not those that the model has drawn", self.problems(**top)[0])


class CommandsTest(unittest.TestCase):
    def test_to_the_last_digit_as_the_generator_reads_them(self):
        a = np.random.default_rng(0).uniform(-120, 120, (16, 6)).astype(np.float32)
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "actions").mkdir()
            np.save(Path(root) / "actions" / "x.npy", a)
            with mock.patch.object(vs, "written_newer", return_value=True):
                np.testing.assert_array_equal(vr.commands(root, "x")[0], to_older(a))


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
