"""Asking the video model which of two arms the commands move (CPU, no data)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from tests.test_arm import REST, camera_above, commands, painted
from wmgen.arm import look
from wmgen.c3 import guide, stage, which, which_check


def two_arms() -> list[dict[str, torch.Tensor]]:
    picture = painted(camera_above(), REST)
    return [guide.scene(picture, commands(), camera_above(turn), torch.zeros(6, dtype=torch.float64), (64, 96)) for turn in (40, 70)]


def encode(videos: torch.Tensor) -> torch.Tensor:
    x = videos.permute(0, 4, 1, 2, 3).float() / 255
    return torch.nn.functional.interpolate(x, (5, 4, 6), mode="trilinear").repeat(1, 16, 1, 1, 1)


class Knows:
    """A model that takes the commands for those of one of the arms, and knows nothing without them."""

    def __init__(self, scene: dict[str, torch.Tensor]):
        self.video, self.batches = encode(which.rough.render(scene, scene["q"], scene["camera"])[0][None])[:, :, 1:], []

    def velocity(self, xt, sigma, feats):
        self.batches.append((len(xt), float(sigma[0]), (feats.abs().sum((1, 2)) > 0).tolist()))
        known = (xt[:, :, 1:] - self.video) / sigma.view(-1, 1, 1, 1, 1)
        return known * (feats.abs().sum((1, 2)) > 0).view(-1, 1, 1, 1, 1)


class EvidenceTest(unittest.TestCase):
    def test_the_arm_that_the_model_expects_to_move(self):
        arms, feats = two_arms(), torch.ones(16, 6)
        ask = lambda model, arms: which.evidence(model, encode, arms, feats, "cpu")
        model = Knows(arms[1])
        found = ask(model, arms)
        self.assertEqual((len(found), min(found) > 0), (which.SEEDS, True))
        self.assertEqual(model.batches, [(4, float(torch.tensor(s)), [True, True, False, False]) for s in which.LEVELS] * which.SEEDS)
        for a, b in zip(ask(model, arms[::-1]), found):  # the given image is another arm's
            self.assertAlmostEqual(a, -b, delta=0.2 * b)
        self.assertLess(max(ask(Knows(arms[0]), arms)), 0)
        self.assertEqual(ask(Knows(arms[0]), [arms[0], arms[0]]), [0] * which.SEEDS)

    def test_the_arm_with_clear_evidence_moves_alone(self):
        first, second = two_arms()
        scene, asked = {**first, "more": [second]}, []
        middle = (which.FIRST + which.SECOND) / 2
        for mean, name, arm, more in ((which.SECOND + 1, "second", second, 0), (which.FIRST - 1, "first", first, 0), (middle, "both", first, 1)):
            found = {"used": 9}
            got = which.settled(scene, found, lambda arms: asked.append(arms) or [mean - 500.04, mean + 500.04])
            self.assertEqual((found["moves"], found["evidence"], len(got["more"])), (name, [round(mean - 500, 1), round(mean + 500, 1)], more))
            torch.testing.assert_close(got["camera"], arm["camera"])
            self.assertTrue(asked[-1][0] is scene and asked[-1][1] is second)
        alone = {**first, "more": []}
        self.assertIs(which.settled(alone, None, lambda arms: self.fail("there is nothing to ask")), alone)

    def test_the_answer_is_kept_with_the_cameras(self):
        """What was found can be used again without asking (--cameras), and then the same arm moves."""
        one = {"camera": camera_above(40).tolist(), "zero": [0.0] * 6, "used": 9}
        other = {**one, "camera": camera_above(70).tolist()}
        for moves, want in ((None, [40, 70]), ("first", [40]), ("second", [70]), ("both", [40, 70])):
            r = {**one, "second": other, **({"moves": moves} if moves else {})}
            got = [arm[0] for arm in look.arms(r)]
            self.assertEqual(len(got), len(want))
            for camera, turn in zip(got, want):
                torch.testing.assert_close(camera, camera_above(turn))
        self.assertEqual(len(look.arms({**one, "second": None})), 1)


class StageTest(unittest.TestCase):
    def test_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter, calls = Path(tmp) / "a.pt", []
            adapter.touch()
            argv = ["stage", "--adapter", str(adapter), "--out", str(Path(tmp) / "gate"), "--submission", str(Path(tmp) / "s"), "--guidance", "0", "--ask-model"]
            with mock.patch.object(stage, "run", lambda *a: calls.append(a)), mock.patch.object(stage, "needs_true_angles", lambda a: False):
                with mock.patch.object(sys, "argv", argv), self.assertRaisesRegex(SystemExit, "--judge"):
                    stage.main()
                with mock.patch.object(sys, "argv", [*argv, "--judge", "j1"]):
                    stage.main()
                argv[-1:] = ["--which-arm", str(adapter)]
                with mock.patch.object(sys, "argv", argv):
                    stage.main()
                with mock.patch.object(sys, "argv", [*argv, "--judge", "j1"]), self.assertRaisesRegex(SystemExit, "same question"):
                    stage.main()
            flags = "--guidance 0 --steps 30 --seed 0 --abs-mode auto"
            self.assertEqual([c[c.index("--gen-flags") + 1] for c in calls], [f"{flags} --judge j1 --ask-model", f"{flags} --which-arm {adapter.as_posix()}"])


class CheckTest(unittest.TestCase):
    def test_the_registered_conditions(self):
        """The first arm lies on the commanded one, or the second does, or neither."""
        places = {"good": (300, 10), "bad": (10, 300), "lost": (300, 300)}

        def result(gain=-0.02, others=0, **clips):
            kinds = [k.split("_") for k, n in clips.items() for _ in range(n)]
            asked = pd.DataFrame([{"robot": "bensprenger/a" if i >= others else "u/d", "episode": i // 2, "first": places[kind][0], "second": places[kind][1],
                                   "moves": moves, "evidence": [0.0] * 4 + [(-1000.0 if i == 0 else 0.0)] * 4} for i, (kind, moves) in enumerate(kinds)])
            changed = asked.index[asked["moves"] != "first"]
            by = {"idm_v1": pd.Series(gain + 0.01 * (changed % 3 - 1), changed), "idm_v2": pd.Series(2 * gain, changed)}
            return which_check.read(asked, by)

        r = result(good_second=6, bad_second=3, lost_second=1, good_both=2, bad_first=20)
        self.assertEqual(r["moves, and which one was right"], {"first": {"the first": 20, "the second": 0, "neither or both": 0}, "both": {"the first": 0, "the second": 2, "neither or both": 0},
                                                               "second": {"the first": 3, "the second": 6, "neither or both": 1}})
        self.assertEqual((r["asked"], r["on - off, T"]["windows"], r["on - off, T"]["episodes"], r["answers that change with the noise"]), (32, 12, 6, [0]))
        self.assertAlmostEqual(r["on - off, T"]["mean"], -0.03, delta=0.001)
        self.assertEqual((r["finds the arm"], r["better"], r["accepted"], r["changed beside no other arm"]), (True, True, True, 0))
        self.assertEqual([result(good_second=n, bad_second=m)["finds the arm"] for n, m in ((6, 4), (4, 0), (8, 4))], [False, False, True])
        self.assertFalse(result(gain=0.0, good_second=6)["accepted"])
        self.assertEqual(result(others=2, good_second=6)["changed beside no other arm"], 2)
        self.assertFalse(result(bad_first=6)["accepted"])  # nothing changes

    def test_where_the_arms_lie(self):
        with tempfile.TemporaryDirectory() as tmp:
            np.save(Path(tmp) / "a.npy", commands().numpy().astype(np.float32))
            record = lambda turn: {"camera": camera_above(turn).tolist(), "zero": [0.0] * 6}
            a, b = which_check.where({**record(200), "second": record(40)}, Path(tmp) / "a.npy", record(40))
            # found with joints that are counted from another zero, which the answer has made up for
            shifted = {**record(40), "zero": [-10.0] + [0.0] * 5}
            other = lambda c: which_check.measured(c) + torch.tensor([10.0, 0, 0, 0, 0, 0])
            c, d = (which_check.where({**shifted, "second": shifted}, Path(tmp) / "a.npy", record(40), *j)[1] for j in ((), (other,)))
        self.assertGreater(a, which_check.NEAR)
        self.assertLess(b, 1)
        self.assertGreater(c, 5)
        self.assertLess(d, 1)

    def test_whole_run(self):
        """Eight clips: the judge prefers the second arm in all but the last. The model takes it in the first five, in the sixth both move."""
        ids = [f"which_{i:06d}" for i in range(8)]
        with tempfile.TemporaryDirectory() as tmp:
            out, calls = Path(tmp) / "check", []
            (Path(tmp) / "fits.json").write_text(json.dumps({"bensprenger/d": {"camera": camera_above(40).tolist(), "zero": [0.0] * 6}}))

            def run(program, *a):
                o = dict(zip(a[::2], a[1::2]))
                calls.append(program)
                if program == "wmscore.build_holdout":
                    to = Path(o["--out"])
                    for sub, end in (("images", "png"), ("actions", "npy"), ("gt_videos", "mp4")):
                        (to / sub).mkdir(parents=True)
                        for n in ids:
                            (to / sub / f"{n}.{end}").touch() if end != "npy" else np.save(to / sub / f"{n}.npy", commands().numpy().astype(np.float32))
                    return pd.DataFrame({"sample_id": ids, "user": "bensprenger", "dataset": "d", "episode_index": range(8)}).to_csv(to / "windows.csv", index=False)
                self.assertEqual((a[-1], "--ask-model" in a, a[a.index("--judge") + 1]), ("--only-look", True, "j1"))
                to = Path(a[a.index("--out") + 1]).parent
                to.mkdir(parents=True)
                record = lambda turn: {"camera": camera_above(turn).tolist(), "zero": [0.0] * 6, "used": 9}
                says = lambda i: {"evidence": [5.0] * 8, "moves": "second", "held": 40} if i < 5 else {"evidence": [-100.0] * 8, "moves": "both"} if i == 5 else {"evidence": [-300.0] * 8, "moves": "first"}
                found = {n: {**record(200), "scores": [0, 1], "second": record(40), **says(i)} for i, n in enumerate(ids[:7])}
                (to / "cameras.json").write_text(json.dumps({**found, ids[7]: {**record(40), "scores": [1, 0], "second": None}}))
                (to / "gen_stats.json").write_text("{}")

            def gen_anchor(generator, adapter, root, to, flags):
                moves = [r["moves"] for r in json.loads(Path(flags[flags.index("--cameras") + 1]).read_text()).values()]
                calls.append((generator, len(pd.read_csv(root / "windows.csv")), to.name, *moves))
                self.assertEqual((flags[flags.index("--guidance") + 1], flags[-2:]), ("2", ["--reader-weight", "1"]))
                return to / "raw" / "videos", to / "videos"

            def score(videos, root, dst):
                table, on = pd.read_csv(root / "windows.csv")[["sample_id", "user", "dataset"]], "on" in videos.parts
                for m in ("idm_v1", "idm_v2"):
                    table.assign(dino=0.1, r3d=0.05, action=0.5 - 0.1 * on - 0.01 * table.index * on).to_csv(dst.with_name(f"scores_{m}.csv"), index=False)

            argv = ["which_check", "--adapter", "a.pt", "--guidance", "2", "--out", str(out), "--flags=--reader r.pt --reader-weight 1"]
            with mock.patch.object(which_check, "run", run), mock.patch.object(which_check, "gen_anchor", gen_anchor), mock.patch.object(which_check, "score", score), \
                    mock.patch.object(which_check.fit, "TABLE", Path(tmp) / "fits.json"), mock.patch.object(sys, "argv", argv):
                for _ in range(2):  # the second start only reads what was found
                    which_check.main()
            videos = [("wmgen.c3.gen", 6, "off", *["first"] * 6), ("wmgen.c3.gen", 6, "on", *["second"] * 5, "both")]
            self.assertEqual(calls, ["wmscore.build_holdout", "wmgen.c3.gen", *videos, *videos])
            r, table = json.loads((out / "check.json").read_text()), pd.read_csv(out / "asked.csv", index_col=0)
            self.assertEqual((r["windows"], r["asked"], r["accepted"], r["moves, and which one was right"]["second"]["the second"]), (8, 7, True, 5))
            self.assertAlmostEqual(r["on - off, T"]["mean"], -0.4 * 0.125)
            self.assertEqual((list(table["moves"]), list(table["held"])), (["second"] * 5 + ["both", "first"], [40] * 5 + [0, 0]))

    def test_with_the_solid_model(self):
        """Fourteen clips: in all but the last two the solid model agrees better with the second arm, and once that is wrong. The last one has no second arm."""
        ids = [f"which_{i:06d}" for i in range(14)]
        with tempfile.TemporaryDirectory() as tmp:
            out, flags = Path(tmp) / "check", []
            (Path(tmp) / "fits.json").write_text(json.dumps({"bensprenger/d": {"camera": camera_above(40).tolist(), "zero": [0.0] * 6}}))
            (out / "clips" / "actions").mkdir(parents=True)
            for n in ids:
                np.save(out / "clips" / "actions" / f"{n}.npy", commands().numpy().astype(np.float32))
            pd.DataFrame({"sample_id": ids, "user": "bensprenger", "dataset": "d", "episode_index": range(14)}).to_csv(out / "clips" / "windows.csv", index=False)

            def run(program, *a):
                record = lambda turn: {"camera": camera_above(turn).tolist(), "zero": [0.0] * 6, "used": 9}
                if program == "wmgen.arm.look":  # with the other joints one arm more is not told apart
                    self.assertEqual(a[-4:], ("--which-arm", "arm.npz", "--joints", "joints.pt"))
                    found = json.loads((out / "asked" / "cameras.json").read_text())
                    found[ids[3]]["moves"] = "first"
                    for r in (r for one in found.values() for r in (one, one["second"]) if r):  # these joints count from another zero
                        r["zero"][0] -= 10.0
                    return Path(a[a.index("--out") + 1]).write_text(json.dumps(found))
                flags.append(a[a.index("--abs-mode") + 2 :])
                fits = lambda second: {"fits": [[0.4, 0.1], [0.75, 0.08]] if second else [[0.7, 0.1], [0.75, 0.1]], "moves": "second" if second else "first"}
                found = {n: {**record(40 if i in (11, 12) else 200), "second": record(200 if i in (11, 12) else 40), **fits(i < 12)} for i, n in enumerate(ids[:13])}
                to = Path(a[a.index("--out") + 1]).parent
                to.mkdir(parents=True)
                (to / "cameras.json").write_text(json.dumps({**found, ids[13]: {**record(40), "fits": [], "second": None, "moves": "first"}}))
                (to / "gen_stats.json").write_text("{}")

            def score(videos, root, dst):
                table, on = pd.read_csv(root / "windows.csv")[["sample_id", "user", "dataset"]], "on" in videos.parts
                for m in ("idm_v1", "idm_v2"):
                    table.assign(dino=0.1, r3d=0.05, action=0.5 - 0.1 * on - 0.01 * table.index * on).to_csv(dst.with_name(f"scores_{m}.csv"), index=False)

            def only(clips, names, to):
                to.mkdir(exist_ok=True)
                table = pd.read_csv(clips / "windows.csv")
                table[table["sample_id"].isin(names)].to_csv(to / "windows.csv", index=False)
                return to

            argv = ["which_check", "--adapter", "a.pt", "--guidance", "2", "--out", str(out), "--which-arm", "arm.npz", "--joints", "joints.pt"]
            others = lambda path: lambda c: which_check.measured(c) + torch.tensor([10.0, 0, 0, 0, 0, 0])
            with mock.patch.object(which_check.shown, "load", others), mock.patch.object(which_check, "run", run), mock.patch.object(which_check, "gen_anchor", lambda g, a, root, to, f: (to, to / "videos")), \
                    mock.patch.object(which_check, "score", score), mock.patch.object(which_check, "only", only), \
                    mock.patch.object(which_check.fit, "TABLE", Path(tmp) / "fits.json"), mock.patch.object(sys, "argv", argv):
                which_check.main()
            self.assertEqual(flags, [("--which-arm", "arm.npz", "--only-look")])
            r, table = json.loads((out / "check.json").read_text()), pd.read_csv(out / "asked.csv", index_col=0)
            self.assertEqual((r["windows"], r["asked"], len(table), r["on - off, T"]["windows"], "answers that change with the noise" in r), (14, 13, 13, 12, False))
            self.assertEqual(r["moves, and which one was right"]["second"], {"the first": 1, "the second": 11, "neither or both": 0})
            self.assertEqual((r["finds the arm"], r["accepted"]), (True, True))  # eleven right ones and one wrong one
            self.assertAlmostEqual(table["area second / first"].iloc[0], 0.8)
            other, places = r["with the joints of the network"], pd.read_csv(out / "asked_joints.csv", index_col=0)[["first", "second"]]
            pd.testing.assert_frame_equal(places, table[["first", "second"]], atol=0.2)
            self.assertEqual((other["finds the arm"], other["moves, and which one was right"]["second"]["the second"], other["another arm moves than with the usual joints"]), (True, 10, [ids[3]]))
            read = lambda t, gain: which_check.read(t, {"v": pd.Series(gain, t.index[t["moves"] == "second"])}, which_check.BENT_RIGHT, which_check.BENT_TIMES)
            self.assertEqual([read(table[k:], -0.1)["finds the arm"] for k in (2, 3)], [True, False])  # nine right ones and one wrong one, eight and one
            for first, second in ((0.49, 0.75), (0.4, 0.615)):  # near one of the two lines ten answers might have been others: their gains do not count, and two are too few
                near = lambda n: table.assign(**{"fit first": [first] * n + [0.4] * (13 - n), "fit second": [second] * n + [0.75] * (13 - n)})
                r = read(near(10), [-0.1, -0.09] * 6)
                self.assertEqual((len(r["close to the line"]), r["on - off, T"]["upper"] < 0, r["better"], r["accepted"]), (10, True, False, False))
                self.assertEqual(read(near(2), [-0.1, -0.09] * 6)["accepted"], True)


if __name__ == "__main__":
    unittest.main()
