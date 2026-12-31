"""The check of R1a (STATUS 61): windows that are new to R1, an order that keeps out what still has to judge, the settings of R1, and 100 windows that
R1a may not draw worse than R1n."""
import contextlib
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from tests.test_verify_rough import commanded
from tools.verify import verify_r1a as va
from tools.verify import verify_rough as vr
from tools.verify import verify_stage as vs
from wmgen.c3 import train
from wmgen.c3.vary import Change
from wmgen.video_io import read_mp4, write_mp4

KNOWN, HELD = ["a/one", "b/two"], ["c/three", "d/four"]
COMMAND = """--size 256 320 --batch 4 --accum 2 --seed 0 --lr 1e-4 --small-lr 5e-5 --action-lr 3e-4 --ema 0.999 --warmup 50
--action-input pose:bridge_orig_lerobot:scaled:-90 --view ego_view --fix-mirrored --fix-wrist --skip-frozen --rough --rough-dropout 0.1 --rough-only 0.5
--rough-lr 1e-4 --rough-start 0.1 --samples 16000 --final-clips 16000"""  # as R1 was made (STATUS 48), but for these clips


def path(robot, i):
    return f"{robot}/data/chunk-000/episode_{i:06d}.parquet"


def video(robot, i):
    return f"{robot}/videos/chunk-000/cam/episode_{i:06d}.mp4"


def order(clips):
    """[(robot, episode, start), ...] as wmgen.c3.clips writes it"""
    eps = sorted({c[:2] for c in clips})
    names = sorted({r for r, _ in eps})
    return {"parquet": np.array([path(*e) for e in eps]), "names": np.array(names), "episode": np.array([eps.index(c[:2]) for c in clips]),
            "start": np.array([c[2] for c in clips]), "dataset": np.array([names.index(c[0]) for c in clips])}


class Recordings(unittest.TestCase):
    """Four recordings of 60 frames by each of four robots. The last one of b/two holds the same commands as the first one of c/three."""

    def setUp(self):
        rng = np.random.default_rng(0)
        self.moves = {(r, i): np.cumsum(rng.normal(size=(60, 6)), 0) for r in KNOWN + HELD for i in range(4)}
        self.moves["b/two", 3] = self.moves["c/three", 0] + 0.001
        keys = list(self.moves)
        self.episodes = pd.DataFrame({"rows": 60, "robot": [r for r, _ in keys], "video": [video(*k) for k in keys]}, index=[path(*k) for k in keys])
        m = mock.patch.object(va, "commands", lambda p: self.moves[p.split("/data/")[0], int(p[-14:-8])])
        m.start()
        self.addCleanup(m.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)


class OrderTest(Recordings):
    OLD = [("a/one", 0, 0), ("b/two", 0, 7), ("a/one", 1, 3), ("b/two", 1, 1), ("a/one", 2, 5), ("b/two", 2, 9), ("a/one", 3, 0)]
    CLIPS = [("a/one", 1, 3), ("c/three", 1, 4), ("b/two", 1, 1), ("d/four", 2, 0), ("b/two", 2, 9), ("d/four", 0, 43)]  # a/one 2 stays unseen

    def test_the_windows(self):
        plan = order([("a/one", 0, 0), ("a/one", 1, 3), ("b/two", 0, 7), ("a/one", 2, 0)])
        row = lambda robot, i, start, **more: {"user": robot[0], "dataset": robot[2:], "episode_index": i, "start_frame": start, "parquet": path(robot, i), "video": video(robot, i),
                                              "max_motion_z": float(np.abs(self.moves[robot, i][start : start + 16] - self.moves[robot, i][start]).mean(1).max()), **more}
        say = lambda rows, seen=3, **more: va.check_windows(pd.DataFrame(rows), plan, seen, self.episodes, set(KNOWN), {video("b/two", 2)}, np.ones(6), **more)
        good = [row("a/one", 2, 4), row("b/two", 1, 0)]
        self.assertEqual(say(good), [])
        for rows, what in (([row("a/one", 1, 0)], "R1 has learned from"), ([row("c/three", 1, 0)], "not of a robot"), ([row("b/two", 2, 0)], "stands still"),
                           ([row("a/one", 3, 2)], "lie in its episode"), ([row("a/one", 3, 48)], "lie in its episode"), ([row("a/one", 3, 0, max_motion_z=9.0)], "another amount"),
                           ([row("a/one", 3, 0, parquet=path("a/one", 9))], "no such episode"), (good + good[:1], "from one episode")):
            bad = say(rows)
            self.assertTrue(len(bad) == 1 and what in bad[0], (what, bad))
        self.assertIn("R1 has learned from", say(good, seen=4)[0])
        self.assertIn("our motion judges", say(good, judged={"b__two__000001"})[0])
        self.assertIn("a copy", va.check_windows(pd.DataFrame([row("c/three", 0, 0)]), order([("b/two", 3, 0)]), 1, self.episodes, {"c/three"}, set(), np.ones(6))[0])

    def check(self, clips, old=OLD, total=6, fresh=3, out=(("a/one", 2), ("c/three", 0)), **wrong):
        return va.check_order({**order(clips), **wrong}, order(old), 2, total, fresh, {path(*e) for e in out}, self.episodes, set(HELD))

    def test_the_order(self):
        bad, counts = self.check(self.CLIPS)
        self.assertEqual((bad, counts["of new robots"], counts["new robots"], counts["clips of a robot that R1 knows, median"]), ([], 3, {"c/three": 1, "d/four": 2}, 1.5))
        change = lambda k, c: self.CLIPS[:k] + [c] + self.CLIPS[k + 1 :]
        for new, what in ((self.CLIPS[:5], "registered 6"), (change(1, ("c/three", 0, 4)), "have to stay unseen"), (change(5, ("d/four", 0, 44)), "lie in their episodes"),
                          (change(0, ("a/one", 0, 0)), "already learned"), (change(0, ("a/one", 1, 4)), "not the next ones"), (change(4, ("a/one", 2, 5)), "have to stay unseen"),
                          (change(4, ("a/one", 3, 0)), "not the next ones"), (change(4, ("c/three", 2, 0)), "registered 3"), (change(1, ("d/four", 1, 0)), "registered 3")):
            self.assertTrue(any(what in b for b in self.check(new)[0]), what)

    def test_a_copy_that_has_to_stay_unseen(self):
        """R1 had learned b/two 3 later on. Here it is left out with c/three 0, and the clips behind it move up."""
        old = self.OLD[:4] + [("b/two", 3, 9)] + self.OLD[4:]
        twice = self.CLIPS[:4] + [("b/two", 3, 9)] + self.CLIPS[5:]
        copies = {q for same in va.copies({path("c/three", 0)}, self.episodes).values() for q in same}
        self.assertEqual(copies, {path("b/two", 3)})
        out = (("a/one", 2), ("c/three", 0), ("b/two", 3))
        self.assertEqual(self.check(self.CLIPS, old, out=out)[0], [])
        self.assertTrue(any("have to stay unseen" in b for b in self.check(twice, old, out=out)[0]))

    def test_an_order_that_does_not_fit_its_lists(self):
        self.assertIn("not of the robot", self.check(self.CLIPS, dataset=order(self.CLIPS)["dataset"][::-1])[0][0])
        self.assertIn("no such episodes", self.check(self.CLIPS, parquet=np.array(["x/y/data/chunk-000/episode_000000.parquet"] * 6))[0][0])

    def start(self, config=None, log=(), clips=CLIPS, finder="the finder", first=2, unseen=3):
        """`start` on a training of six clips behind two, with the lists of the recordings above"""
        run, old, splits = (self.d / n for n in ("r1a", "r1", "splits"))
        for folder in (run, old, splits):
            folder.mkdir(exist_ok=True)
        np.savez(run / "plan.npz", **order(clips))
        np.savez(old / "plan.npz", **order(self.OLD[:4] + [("b/two", 3, 9)] + self.OLD[4:]))
        (run / "finder.pt").write_text(finder)
        (old / "finder.pt").write_text("the finder")
        (old / "adapter_0000002.pt").write_text("the weights")
        for name, e in (("holdout", ("c/three", 0)), ("learned", ("a/one", 2))):
            pd.DataFrame({"parquet": [path(*e)]}).to_csv(splits / va.JUDGES[name], index=False)
        (splits / "holdout_v1.json").write_text(json.dumps({"val_datasets": HELD}))
        registered = {**va.REGISTERED, "samples": 6}
        (old / "config.json").write_text(json.dumps({**registered, "samples": 8, "autograd": False, "workers": 2, "out": "x"}))
        (run / "config.json").write_text(json.dumps({**registered, "autograd": False, "workers": 4, "out": "y", "init_adapter": str(old / "adapter_0000002.pt"), **(config or {})}))
        (run / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [{"from_clip": 0}, {"step": 1, "clip": 2, "lr_scale": 0.014}, *log]) + '{"step": 2, "cl')
        with mock.patch.multiple(va, R1=str(old), BEGIN=2, TOTAL=6, NEW=3, UNSEEN=unseen, REGISTERED=registered, SPLITS=str(splits), index=lambda: self.episodes), \
                mock.patch.multiple(vs, SCORES=str(self.d), trained_with=lambda _: {"seen": first}), \
                mock.patch.object(sys, "argv", ["verify_r1a.py", "start", "--run", str(run)]), contextlib.redirect_stdout(io.StringIO()):
            code = va.main()
        return code, json.loads((self.d / "c3_r1a_start.json").read_text())

    def test_a_right_start(self):
        code, report = self.start(log=[{"from_clip": 4}, {"step": 3, "clip": 6, "lr_scale": 0.006}])
        self.assertEqual((code, report["problems"], report["began_at"], report["learned"], report["order"]["clips"]), (0, [], [0, 4], 6, 6))

    def test_a_wrong_start(self):
        other = self.CLIPS[:4] + [("b/two", 3, 9)] + self.CLIPS[5:]
        for change, n in (({"config": {"lr": 8e-5}}, 1), ({"config": {"vary": 0.5}}, 1), ({"config": {"autograd": True}}, 1), ({"config": {"first_sample": 2}}, 1),
                          ({"config": {"init_adapter": "other.pt"}}, 1), ({"config": {"init_adapter": None}}, 1), ({"first": 6}, 1), ({"finder": "another"}, 1),
                          ({"log": [{"step": 3, "clip": 4, "lr_scale": 0.06}]}, 1), ({"log": [{"from_clip": 4}, {"from_clip": 0}]}, 1), ({"unseen": 4}, 1), ({"clips": other}, 2)):
            code, report = self.start(**change)
            self.assertEqual((code, len(report["problems"])), (1, n), (change, report["problems"]))


class SettingsTest(unittest.TestCase):
    def test_the_registered_settings(self):
        args = vars(train.parser().parse_args([*COMMAND.split(), "--out", "x"]))
        self.assertEqual({k: args[k] for k in va.REGISTERED}, va.REGISTERED)
        self.assertLessEqual(set(train.RECIPE), set(va.REGISTERED))  # everything that shapes a training
        self.assertFalse(set(va.FREE) & {*va.REGISTERED, *train.RECIPE})

    def test_the_learning_rate(self):
        self.assertEqual([round(va.rate(*x), 4) for x in ((1, 8), (25, 200), (50, 400), (1000, 8000), (2000, 16000))], [0.02, 0.4944, 0.9775, 0.55, 0.1])

    def test_the_options_for_the_gate(self):
        for again in ((), ("--again", "0.85")):
            with mock.patch.object(vs, "main", lambda: sys.argv), mock.patch.object(sys, "argv", ["verify_r1a.py", "gate", *again]):
                argv = va.main()
            at = argv.index
            self.assertEqual(vs.settings(argv[at("--trained") + 1 :]), {**va.REGISTERED, "step": 2000, "seen": 16000})
            self.assertEqual(vs.settings(argv[at("--expect") + 1 : at("--trained")]), {"guidance": 2, "size": [256, 320], "shift": 5.0, "rough_only": False, "adapter_clips": 16000})
            self.assertEqual(argv[at("--net-blowups") : at("--expect")], ["--net-blowups", "--beat", "R1n", "--beat-ruined", *again])
            self.assertEqual([Path(argv[at(o) + 1]).name for o in ("--gate", "--submission", "--adapter")], ["r1a", "c3_r1a", "adapter_0016000.pt"])
        self.assertIn("R1n", vr.RIVALS)


NAMES = [f"seen_{i:06d}" for i in range(50)]


class LookTest(unittest.TestCase):
    """50 windows of 25 robots, once as they are and once changed, whose commands all go up in the same way."""

    CHANGES = [Change(hue=90.0, turn=3.0, zoom=1.1), Change(hue=-120.0, gains=(0.9, 1.0, 1.1), zoom=1.2)]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        std = np.array(vs.read_json(vs.REPO, "open", "data", "train", "so100_action_statistics.json")["std"])
        for folder in ("set50", "set50c"):
            (self.d / folder / "actions").mkdir(parents=True)
            pd.DataFrame({"sample_id": NAMES, "user": [f"u{i // 10}" for i in range(50)], "dataset": [f"d{i // 2}" for i in range(50)],
                          "parquet": [path("a/one", i) for i in range(50)]}).to_csv(self.d / folder / "windows.csv", index=False)
            for i in NAMES:
                np.save(self.d / folder / "actions" / f"{i}.npy", commanded([i])[0] * std + 7)

    def scores(self, T):
        return pd.DataFrame({"dino": T, "r3d": T, "action": T, "visual": 0.6 * T, "T": T}, index=NAMES)

    def check(self, learned=0.0, changed=0.0, follows=1.0, listed=None, what="look", trained=None, lead=None, gt=None):
        """learned, changed: T of R1a less that of R1n, for each window. follows: the share of the commands in R1a's videos over that in R1n's.
        lead: T in the model thread's table of R1n's plain windows"""
        self.asked, self.compared = [], []
        size = {"set50_r1n": 0.2, "set50c_r1n": 0.23, "set50c_r1n_changed": 0.22, "set50_r1a": 0.2 + learned, "set50c_r1a": 0.23 + changed}
        rng = np.random.default_rng(1)

        def score(tag, targets, arms):
            name = tag.removeprefix("c3_seen_")
            self.asked.append((name, Path(targets).name, Path(arms["t20"]).relative_to(self.d).as_posix()))
            swing = rng.normal(size=50)  # the two judges do not agree about a window
            return {("t20", m): self.scores(size[name] + s * 0.05 * (swing - swing.mean())) for m, s in zip(vs.IDMS, (1, -1))}

        def settings(folder, model, want, root, trained):
            self.compared.append((Path(folder).name, Path(model).parent.name, want["adapter_clips"], want["guidance"], want["size"], want["rough_only"], Path(root).name))
            return []

        readings = lambda name: {i: 3 + (0.3 * follows if "r1a" in name else 0.3) * commanded([i])[0] for i in NAMES}
        known = lambda model: {"seen": 64000} if "r1n" in str(model) or "0064000" in str(model) else {**va.REGISTERED, "seen": 16000, "step": 2000, **(trained or {})}
        if lead is not None:
            folder = self.d / "set50_adapter_0064000_g2"
            folder.mkdir(exist_ok=True)
            for m in vs.IDMS:
                self.scores(np.full(50, lead)).rename_axis("sample_id").reset_index().to_csv(folder / f"scores_{m}.csv", index=False)
        with mock.patch.multiple(va, SEEN=str(self.d), CHANGES=listed or vr.sha256(self.d / "set50c" / "windows.csv")[:12]), mock.patch.object(vr, "DRAWS", 100), \
                mock.patch.multiple(vs, SCORES=str(self.d), score=score, check_settings=settings, trained_with=known), mock.patch.object(vr, "readings", readings), \
                mock.patch.object(sys, "argv", ["verify_r1a.py", what, "--keep", str(self.d / "keep")]), contextlib.redirect_stdout(io.StringIO()):
            code = va.main()
        return code, json.loads((self.d / f"c3_r1a_{what}.json").read_text())

    def test_the_same_videos_pass(self):
        code, report = self.check()
        self.assertEqual((code, report["problems"], report["verdict"]), (0, [], dict.fromkeys(("T of all", "T of the changed ones", "followed", "ruined", "PASS"), True)))
        self.assertEqual((report["all"]["n"], report["learned"]["n"], report["changed"]["n"], report["all"]["ruined"]), (100, 50, 50, 0))
        self.assertAlmostEqual(report["all"]["followed"], 1.0)
        self.assertIn("episodes", report["all"]["T"])  # the standard error that the text asks for
        self.assertEqual(self.asked, [("set50_r1a", "set50", "set50_adapter_0016000_g2/anchor_t20/videos"), ("set50c_r1a", "set50c", "set50c_adapter_0016000_g2/anchor_t20/videos"),
                                      ("set50_r1n", "set50", "set50_adapter_0064000_g2/anchor_t20/videos"), ("set50c_r1n", "set50c", "set50c_adapter_0064000_g2/anchor_t20/videos")])
        self.assertEqual(self.compared, [(f"{s}_adapter_{c:07d}_g2", run, c, 2, [256, 320], False, s) for run, c in (("r1a", 16000), ("r1", 64000)) for s in ("set50", "set50c")])

    def test_each_line_of_the_condition(self):
        """(가) 100 windows and (나) the 50 changed ones: T less than 0.005 worse; (다) at least 0.95 times the share of the commands; (라) at most two more
        windows that are worse by 0.1 than better by 0.1"""
        some = lambda worse, better=0: np.concatenate([np.full(worse, 0.11), np.full(better, -0.11), np.zeros(50 - worse - better)]) - 0.005
        fails = lambda **how: [k for k, v in self.check(**how)[1]["verdict"].items() if not v and k != "PASS"]
        self.assertEqual(fails(learned=0.0049, changed=0.0049, follows=0.951), [])
        self.assertEqual(fails(learned=0.0091, changed=0.0011), ["T of all"])
        self.assertEqual(fails(learned=-0.02, changed=0.0051), ["T of the changed ones"])
        self.assertEqual(fails(learned=0.0051, changed=0.0051), ["T of all", "T of the changed ones"])
        self.assertEqual(fails(follows=0.949), ["followed"])
        self.assertEqual(fails(learned=some(2), changed=-0.005), [])
        self.assertEqual(fails(learned=some(3), changed=-0.005), ["ruined"])
        self.assertEqual(fails(learned=some(3, 1), changed=-0.005), [])  # one was saved
        self.assertEqual(fails(learned=some(2), changed=some(1)), ["ruined"])
        self.assertFalse(self.check(follows=0.9)[1]["verdict"]["PASS"])

    def test_what_is_wrong_is_found(self):
        for change, what in (({"listed": "1d28"}, "not the registered ones"), ({"trained": {"lr": 1e-5}}, "R1a was trained with lr"), ({"trained": {"seen": 8000}}, "trained with seen"),
                             ({"lead": 0.19}, "from ours")):
            code, report = self.check(**change)
            self.assertTrue(code == 1 and all(what in p for p in report["problems"]) and report["problems"], (change, report["problems"]))
            for p in self.d.glob("*_g2/scores_*"):
                p.unlink()
        self.assertEqual(self.check(lead=0.2001)[1]["problems"], [])

    def test_whether_the_changed_windows_are_strange(self):
        """What a model would draw of them, if only their looks differed: its videos of the plain windows with the same changes. Here its T is
        0.23 on them and would be 0.22."""
        rng, folder = np.random.default_rng(0), self.d / "set50_adapter_0064000_g2" / "anchor_t20" / "videos"
        t = pd.read_csv(self.d / "set50c" / "windows.csv")[:2]
        for k in Change.__dataclass_fields__:
            t[k] = [json.dumps(v) if isinstance(v := getattr(c, k), tuple) else v for c in self.CHANGES]
        smooth = lambda: np.repeat(np.repeat(rng.integers(40, 200, (3, 6, 8, 3)), 8, 1), 8, 2).astype(np.uint8)
        for i, c in zip(NAMES, self.CHANGES):
            true, made = smooth(), smooth()
            write_mp4(true, self.d / "set50" / "gt_videos" / f"{i}.mp4")
            write_mp4(c.frames(read_mp4(self.d / "set50" / "gt_videos" / f"{i}.mp4")), self.d / "set50c" / "gt_videos" / f"{i}.mp4")
            write_mp4(made, folder / f"{i}.mp4")
        t.to_csv(self.d / "set50c" / "windows.csv", index=False)
        code, report = self.check(what="strange")
        self.assertEqual((code, report["problems"], report["verdict"]["windows"], report["verdict"]["strange"]), (0, [], 50, True))
        self.assertAlmostEqual(report["verdict"]["worse by"], 0.01)
        self.assertEqual([round(x, 6) for x in report["T"].values()], [0.2, 0.23, 0.22])
        self.assertEqual(self.asked[-1], ("set50c_r1n_changed", "set50c", "keep/videos"))
        for i, c in zip(NAMES, self.CHANGES):
            here, want = read_mp4(self.d / "keep" / "videos" / f"{i}.mp4"), c.frames(read_mp4(folder / f"{i}.mp4"))
            self.assertLess(np.abs(here.astype(int) - want).mean(), 0.5)

        write_mp4(smooth(), self.d / "set50c" / "gt_videos" / f"{NAMES[1]}.mp4")  # the list says something else about it
        code, report = self.check(what="strange")
        self.assertEqual((code, len(report["problems"])), (1, 1))
        self.assertRegex(report["problems"][0], re.escape("true videos of 1 changed windows"))


if __name__ == "__main__":
    unittest.main()
