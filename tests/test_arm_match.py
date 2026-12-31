"""The network that says whether an arm in a picture is bent like the joint readings (CPU, no data)."""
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
import torchvision

from tests.test_arm import REST, camera_above, commands, painted
from wmgen.arm import body, finder, gen, learn, look, match, match_check, rough, stage
from wmgen.c3 import guide
from wmgen.video_io import write_mp4

OTHER = REST + torch.tensor([0, 45.0, 40.0, -50.0, 0, 0])


def matrices(camera: torch.Tensor):
    return camera[None, 0].float(), body.rotation(camera[None, 1:4]).float(), camera[None, 4:7].float()


class AnswerTest(unittest.TestCase):
    def test_an_arm_lies_over_itself_and_not_quite_over_another_one(self):
        cam, q = matrices(camera_above()), torch.stack([REST, OTHER]).float()
        cam = tuple(t.expand(2, *t.shape[1:]) for t in cam)
        points = body.marks(q[:1].expand(2, -1))
        places, _ = match.seen(cam, points)
        found, joints, cost = match.laid_over(q, places, torch.einsum("nij,nkj->nki", cam[1], points) + cam[2][:, None], cam[0])
        self.assertLess(float(cost[0]), 0.1)
        self.assertGreater(float(cost[1]), 10)  # as near as another pose can come
        self.assertLess(float((match.seen(found, body.marks(joints))[0][0] - places[0]).abs().max()) * 640, 1)
        self.assertLess(float((joints - q).abs().max()), 15)
        self.assertGreater(float(-(found[1][1, :, 2] * found[2][1]).sum()), 0)  # no camera under the desk

    def test_the_arm_is_drawn_where_the_picture_shows_it(self):
        camera = camera_above()
        picture = finder.prepared(painted(camera, REST))[None]
        x = match.views(picture, torch.zeros(1, dtype=torch.long), matrices(camera), REST[None].float())
        self.assertEqual(tuple(x.shape), (1, match.CHANNELS, match.SIDE, match.SIDE))
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        rgb = x[0, :3] * std + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        coloured = (rgb.amax(0) - rgb.amin(0)) > 0.5  # the parts have strong colours, the table has none
        drawn = x[0, 4 : 4 + match.SHAPES].sum(0) > 0.5
        self.assertGreater(float((coloured & drawn).sum() / (coloured | drawn).sum()), 0.9)
        cam, q = match.mirrored(matrices(camera), REST[None].float())
        self.assertLess(float((match.views(picture.flip(3), torch.zeros(1, dtype=torch.long), cam, q).flip(3) - x).abs().mean()), 0.02)

    def test_a_changed_camera_sees_the_changed_picture(self):
        ch = learn.Changes(torch.device("cpu"), 0)
        camera, c = camera_above().float()[None].expand(16, -1), ch.camera(16)
        want = ch.places(body.marks(REST.float()[None].expand(16, -1)), camera, c)
        q = torch.where(c["mirror"][:, None], body.mirrored(REST.float()), REST.float())
        got, depth = match.seen(match.changed_camera(camera, c), body.marks(q))
        self.assertLess(float((got - want)[depth > 0.06].abs().max()), 1e-3)

    def test_the_episodes_of_the_gates_are_left_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "w.csv").write_text("sample_id,user,dataset,episode_index\nhold_000000,a,x,1\nhold_000001,a,x,2\nhold_000003,a,x,3\n")
            table = match.without({"a/x": {"episodes": [1, 2, 3]}, "b/y": {"episodes": [2]}}, Path(tmp) / "w.csv")
        self.assertEqual({k: v["episodes"] for k, v in table.items()}, {"a/x": [1, 3], "b/y": [2]})


class SecondLookTest(unittest.TestCase):
    def test_the_arm_is_wiped_out(self):
        camera, picture = camera_above(), painted(camera_above(), REST)
        out = look.wiped(picture, REST, {"camera": camera, "zero": torch.zeros(6, dtype=torch.float64)})
        colourful = lambda im: (im.max(-1).astype(int) - im.min(-1) > 120).mean()  # the arm has strong colours, the table has none
        small = cv2.resize(picture, (320, 240), interpolation=cv2.INTER_AREA)
        self.assertGreater(colourful(small), 0.05)
        self.assertLess(colourful(out), 0.001)
        self.assertGreater((out == small).all(-1).mean(), 0.6)

    def test_both_arms_move_if_the_judge_prefers_the_second(self):
        seer = look.Looker.__new__(look.Looker)
        zero = torch.zeros(6, dtype=torch.float64)
        answer = lambda azimuth, used: {"camera": camera_above(azimuth), "zero": zero, "cost": torch.tensor(1.0), "used": torch.arange(9) < used}
        picture = painted(camera_above(), REST)
        for scores, used, both in (((0.0, 0.5), (9, 5), True), ((0.0, 2.0), (9, 4), False), ((0.0, 2.0), (4, 9), False), ((2.0, 2.0), (9, 9), False)):
            answers, shown = [answer(azimuth, n) for azimuth, n in zip((40, 80), used)], []
            seer.answer = lambda im, q: shown.append(im) or answers[len(shown) - 1]
            seer.judge = lambda im, q, given: list(scores)
            r, (first, second) = look.record(seer(picture, REST)), map(look.record, answers)
            self.assertEqual(r, {**first, "scores": list(scores), "second": second if both else None})
            self.assertEqual([camera.tolist() for camera, _ in look.arms(json.loads(json.dumps(r)))], [first["camera"], second["camera"]][: 1 + both])
            self.assertTrue(shown[0] is picture and shown[1].shape == (240, 320, 3))
        seer.judge = None
        for fits, used, moves in (((0.4, 0.7), (9, 5), "second"), ((0.6, 0.7), (9, 9), "first"), ((0.1, 0.9), (9, 4), "first"), ((0.1, 0.9), (4, 9), "first")):
            answers, shown = [answer(azimuth, n) for azimuth, n in zip((40, 80), used)], []
            seer.answer = lambda im, q: shown.append(im) or answers[len(shown) - 1]
            seer.bent = lambda im, q, given: [(x, 0.05) for x in fits]
            r, (first, second), two = look.record(seer(picture, REST)), map(look.record, answers), min(used) >= look.SURE_POINTS
            self.assertEqual(r, {**first, "fits": [[x, 0.05] for x in fits] if two else [], "second": second if two else None, "moves": moves})
            self.assertEqual([camera.tolist() for camera, _ in look.arms(json.loads(json.dumps(r)))], [(second if moves == "second" else first)["camera"]])
        seer.bent = None
        seer.answer = lambda im, q: answer(40, 9)
        r = look.record(seer(picture, REST))
        self.assertEqual((sorted(r), len(look.arms(r))), (["camera", "cost", "used", "zero"], 1))


class TwoArmsTest(unittest.TestCase):
    def test_videos_laid_over_each_other(self):
        """An arm hides what is behind it, and where one has left a place the other may stand there."""
        kept, moved, painted_, filled = rough.KEPT, rough.MOVED, rough.PAINTED, rough.FILLED
        a = torch.tensor([kept, moved, painted_, filled, moved, kept, kept, filled])
        b = torch.tensor([moved, kept, filled, kept, painted_, filled, kept, filled])
        videos = [(torch.full((8, 3), k, dtype=torch.uint8), m) for k, m in ((1, a), (2, b))]
        video, marks = rough.laid(videos)
        self.assertEqual(video[:, 0].tolist(), [2, 1, 1, 1, 2, 2, 1, 2])
        self.assertEqual(marks.tolist(), [moved, moved, painted_, filled, painted_, filled, kept, filled])
        self.assertTrue(rough.laid(videos[:1])[0] is videos[0][0])

    def test_a_model_that_takes_rough_videos_sees_both(self):
        size, act, picture = (64, 96), commands(), painted(camera_above(), REST)
        one = lambda azimuth, used=9: {"camera": camera_above(azimuth).tolist(), "zero": [0.0] * 6, "used": used}
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "cameras.json"
            file.write_text(json.dumps({"both": {**one(40), "second": one(100)}, "first": {**one(40), "second": None}, "second": one(100), "none": one(40, 4)}))
            seer = guide.Cameras(None, file, "cpu")
            scenes = guide.together([seer.scene(n, picture, act.numpy(), size) for n in ("both", "first", "second", "none")])
        given = []

        def encode(videos):
            given.append(videos)
            return torch.zeros(len(videos), 48, 5, 4, 6)

        x, near = guide.numbers(scenes, encode, "cpu"), []
        self.assertEqual((float(x[3].abs().max()), len(given[0])), (0, 3))
        self.assertTrue(torch.equal(guide.numbers(scenes, encode, "cpu", near=near), x))  # near: where the arms move, and beside it
        there = guide.moved_places(given[0])[:, 0].bool()
        self.assertEqual((len(near), tuple(near[0].shape), float(near[0][3].max())), (1, (4, 4, 4, 6), 0))
        for i in range(3):
            row, col = (d * 1.0 for d in torch.meshgrid(torch.arange(4), torch.arange(6), indexing="ij"))
            for t in range(4):
                close = [bool(((row[there[i, t]] - r).abs().maximum((col[there[i, t]] - c).abs()) <= 1).any()) for r in range(4) for c in range(6)]
                self.assertEqual(near[0][i, t].flatten().bool().tolist(), close)
        self.assertTrue(0 < float(near[0][1].mean()) < 1)
        made = [rough.render(s, s["q"], s["camera"]) for s in ({k: v[i] for k, v in scenes.items()} for i in (1, 2))]
        torch.testing.assert_close(given[0][0], rough.laid(made)[0])
        differs = (given[0][0] != given[0][1]).any(-1)[1:]
        self.assertTrue(bool(differs.any()) and bool((given[0][0] == given[0][2]).all(-1)[1:][differs].all()))  # there the second arm moves
        parts = lambda i: x[i, :, guide.LATENTS : -1].unflatten(-1, (-1, rough.HINTS))[..., : rough.HINTS - 3]
        torch.testing.assert_close(parts(0), torch.maximum(parts(1), parts(2)))


class CheckTest(unittest.TestCase):
    """wmgen.arm.match_check: do rough videos get better if both arms move where nobody knows which one is commanded?"""

    def windows(self) -> pd.DataFrame:
        """40 windows from ten episodes of a robot beside another arm and 20 of another robot."""
        rows = [{"user": "bensprenger", "dataset": "x", "episode_index": i // 4} for i in range(40)] + [{"user": "b", "dataset": "y", "episode_index": i} for i in range(20)]
        return pd.DataFrame(rows, index=pd.Index([f"arm_{i:06d}" for i in range(60)], name="sample_id"))

    def result(self, gain: float, spread: float = 0.0, others: float = 0.0) -> dict:
        windows, rng = self.windows(), np.random.default_rng(0)
        d = pd.Series({n: gain + spread * rng.normal() for n in windows.index[:40:2]} | {n: others for n in windows.index[40:42]})
        return match_check.read(windows, {"idm_v1": d - 0.01, "idm_v2": d + 0.01})

    def test_conditions(self):
        r = self.result(-0.02)
        self.assertTrue(r["accepted"])
        self.assertEqual((r["windows"], r["two arms move in"], r["robots"]["b/y"]), (60, 22, {"windows": 20, "two arms move in": 2, "T": 0.0}))
        two = r["T, robots with another arm"]
        for name, value in (("mean", -0.01), ("se", 0), ("episodes", 10), ("idm_v1", -0.015), ("idm_v2", -0.005)):
            self.assertAlmostEqual(two[name], value)
        for case, *names in (((0.02,), "better"), ((-0.02, 0.2), "better"), ((-0.02, 0, 0.029),), ((-0.02, 0, 0.04), "others")):
            self.assertEqual([k for k, ok in self.result(*case)["checks"].items() if not ok], names, case)

    def test_what_was_known_before(self):
        """The rows are the windows of the four episodes and the ten others that docs/STATUS.md names; the conditions do not leave them out."""
        table = pd.read_csv(match_check.WINDOWS)
        known, four = table.iloc[list(match_check.KNOWN)], {("right_arm_p_brick_in_box_with_y_noise_v0", 14), ("right_arm_p_brick_in_box_with_y_noise_v0", 40),
                                                            ("left_arm_yellow_brick_in_box_v0", 13), ("chess_game_001_blue_stereo", 260)}
        tried, every = ([pair in four for pair in zip(t["dataset"], t["episode_index"])] for t in (known, table))
        self.assertEqual((sum(tried), sum(every), len(known), int((known["user"] == "bensprenger").sum())), (13, 13, 23, 18))
        r = self.result(-0.02)
        for part, n in ((r, 40), (r["without what was known"], 40 - sum(i < 40 for i in match_check.KNOWN))):
            self.assertEqual(part["T, robots with another arm"]["windows"], n)
        self.assertEqual(r["without what was known"]["T, others"], 0)

    def test_windows_of_one_episode_are_alike(self):
        x = pd.Series([1.0, 1.0, -1.0, -1.0])
        self.assertEqual(match_check.mean_and_error(x, pd.Series(list("aabb"))), (0.0, 1.0, 2))
        mean, se, n = match_check.mean_and_error(x, pd.Series(list("abcd")))
        self.assertAlmostEqual(se, float(x.std(ddof=1) / 2))

    def test_only_what_changes_is_made_and_scored_twice(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, calls, table = Path(tmp) / "check", [], self.windows()

            def run(program, *a):
                o = dict(zip(a[::2], a[1::2]))
                to = Path(o["--out"])
                if program == "wmscore.build_holdout":
                    for sub, end in (("images", "png"), ("actions", "npy"), ("gt_videos", "mp4")):
                        (to / sub).mkdir(parents=True)
                        for n in table.index:
                            (to / sub / f"{n}.{end}").touch()
                    table.to_csv(to / "windows.csv")
                    return calls.append(program)
                ids = pd.read_csv(Path(o["--eval-root"] if program == gen.__name__ else o["--holdout"]) / "windows.csv")["sample_id"].tolist()
                if program == gen.__name__:
                    known = json.loads(Path(o["--cameras"]).read_text()) if "--cameras" in o else {n: {"used": 9, "second": {"used": 7} if n in table.index[:40:2] else None} for n in ids}
                    to.mkdir(parents=True)
                    for name, x in (("cameras", known), ("gen_stats", {})):
                        (to.parent / f"{name}.json").write_text(json.dumps(x))
                    return calls.append((program, len(ids), o.get("--judge"), sum(bool(r["second"]) for r in known.values()), o["--device"], o.get("--workers")))
                better = 0.05 if Path(o["--pred"]).parent.name == "both" else 0
                pd.DataFrame({"sample_id": ids, "user": "u", "dataset": "d", "dino": 0.1, "r3d": 0.05, "action": 0.5 - better}).to_csv(to.with_suffix(".csv"), index=False)
                calls.append((program, len(ids), Path(o["--pred"]).parent.name))

            argv = ["match_check", "--finder", "finder.pt", "--judge", "j1", "--out", str(out), "--device", "cpu"]
            with mock.patch.object(match_check, "run", run), mock.patch.object(stage, "run", run), mock.patch.object(sys, "argv", argv):
                for _ in range(2):  # the second start only reads what is there
                    match_check.main()
            self.assertEqual(calls, ["wmscore.build_holdout", (gen.__name__, 60, "j1", 20, "cpu", "1"), (gen.__name__, 20, None, 0, "cpu", "1"),
                                     *[("wmscore.score", 20, "first")] * 2, *[("wmscore.score", 20, "both")] * 2])
            r = json.loads((out / "check.json").read_text())
            self.assertTrue(r["accepted"])
            self.assertAlmostEqual(r["T, robots with another arm"]["mean"], -0.4 * 0.05 / 2)
            self.assertEqual(sorted(p.stem for p in (out / "changed" / "gt_videos").iterdir()), list(table.index[:40:2]))

            # a model with rough videos as an input: only these clips, and it uses the rule only if its own videos are not worse
            for worse, uses, alone in ((0.0, True, []), (0.1, False, ["--rough-only"])):
                flags = []

                def gen_anchor(generator, adapter, root, to, more):
                    flags.append((generator, root.name, more[more.index("--guidance"):]))
                    return to / "raw" / "videos", to / "videos"

                def score(videos, root, dst):
                    ids, both = pd.read_csv(root / "windows.csv")["sample_id"], "both" in videos.parts
                    for m in match_check.IDMS:
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        pd.DataFrame({"sample_id": ids, "user": "u", "dataset": "d", "dino": 0.1, "r3d": 0.05, "action": 0.4 + both * worse}).to_csv(dst.with_name(f"scores_{m}.csv"), index=False)

                with mock.patch.object(match_check, "gen_anchor", gen_anchor), mock.patch.object(match_check, "score", score), \
                        mock.patch.object(sys, "argv", [*argv, "--model", f"runs/r{worse}/adapter_0064000.pt", *alone]):
                    match_check.main()
                self.assertEqual(flags, [("wmgen.c3.gen", "changed", ["--guidance", "0", *alone, *judge]) for judge in ([], ["--judge", "j1"])])
                r = json.loads((out / f"r{worse}_adapter_0064000" / "check.json").read_text())
                self.assertEqual((r["windows"], r["uses it"], r["rough_only"]), (20, uses, bool(alone)))
                self.assertAlmostEqual(r["both - first"]["mean"], 0.4 * worse)


class GeneratorTest(unittest.TestCase):
    def test_clips_with_the_same_arm_keep_the_videos_of_an_earlier_run(self):
        """Three clips: of `other` two arms move by what the judge says, and `none` has no camera."""
        clips = ["none", "other", "same"]

        class Seer:
            def __init__(self, path, device, views=None, judge=None):
                self.judge = judge

            def __call__(self, picture, q):
                clip = clips[int(picture[0, 0, 0]) // 50]
                r = {"camera": camera_above(40), "zero": torch.zeros(6), "cost": torch.tensor(1.0), "used": torch.ones(9) * (clip != "none")}
                second = {**r, "camera": camera_above(70)} if clip == "other" else None
                return r if self.judge is None else {**r, "scores": [0.0, 1.0 if second else -1.0], "second": second}

        with tempfile.TemporaryDirectory() as tmp:
            data, drawn = Path(tmp), []
            for sub in ("clips/images", "clips/actions", "kept"):
                (data / sub).mkdir(parents=True)
            for k, name in enumerate(clips):
                picture = cv2.resize(painted(camera_above(), REST), (320, 240))
                picture[0, 0] = 50 * k
                cv2.imwrite(str(data / "clips" / "images" / f"{name}.png"), picture[:, :, ::-1])
                np.save(data / "clips" / "actions" / f"{name}.npy", commands().numpy().astype(np.float32))
                write_mp4(np.full((16, 240, 320, 3), 7, np.uint8), data / "kept" / f"{name}.mp4")
            for name in ("finder.pt", "judge.pt"):
                (data / name).write_text(name)

            def run(program, *a):
                videos, rough = Path(a[a.index("--out") + 1]), Path(a[a.index("--rough") + 1])
                drawn.append([n for n in clips if not (videos / f"{n}.mp4").exists()])
                for n in drawn[-1]:
                    (videos / f"{n}.mp4").write_text(f"{rough.parents[2].name} {n}")

            def make(gate, *more):
                argv = ["gen", "--adapter", str(data / "finder.pt"), "--eval-root", str(data / "clips"), "--out", str(data / gate / "full" / "raw" / "videos"),
                        "--fallback", str(data / "kept"), "--workers", "1", "--device", "cpu", "--repaint", "0.9", "--painter", "n1", *more]
                with mock.patch.object(look, "Looker", Seer), mock.patch.object(gen, "run", run), mock.patch.object(sys, "argv", argv), \
                        mock.patch.object(gen, "JUDGES", {"j1": data / "judge.pt"}), mock.patch.object(gen, "EARLIER", {"r0_n1": (data / "first", data / "none")}):
                    gen.main()
                raw = data / gate / "full" / "raw"
                return json.loads((raw / "gen_stats.json").read_text()), {n: (raw / "videos" / f"{n}.mp4").read_bytes() for n in clips}

            stats, first = make("first")
            self.assertEqual((stats["finished"], drawn, "second" in stats), (["none"], [["other", "same"]], False))
            stats, then = make("second", "--judge", "j1", "--like", "r0_n1")
            self.assertEqual((stats["second"], stats["kept"], stats["finished"]), (["other"], ["same"], ["none"]))
            self.assertEqual(drawn[1:], [["other"]])
            self.assertEqual((then["same"], then["other"]), (b"first same", b"second other"))
            self.assertEqual(then["none"], first["none"])
            with mock.patch.object(gen.look, "SURE_POINTS", 4), self.assertRaises(SystemExit):  # made in another way
                make("third", "--judge", "j1", "--like", "r0_n1")
            with self.assertRaises(SystemExit):
                make("fourth", "--judge", "j1", "--cameras", str(data / "first" / "full" / "raw" / "cameras.json"))


class TrainingTest(unittest.TestCase):
    def test_training_and_use(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "frames").mkdir()
            table, rng = {}, np.random.default_rng(0)
            for name, split in (("a__x", "train"), ("b__y", "train"), ("c__z", "holdout")):
                camera = camera_above(rng.uniform(0, 90))
                q = REST[None] + torch.from_numpy(rng.normal(size=(6, 6)) * 25)
                jpg = [cv2.imencode(".jpg", cv2.resize(painted(camera, x, 240, 320), (320, 240))[:, :, ::-1])[1] for x in q]
                np.savez(data / "frames" / f"{name}.npz", jpg=np.concatenate(jpg), size=[len(j) for j in jpg], q=q.float().numpy(), episode=[0, 0, 0, 1, 1, 1], mask=np.zeros((6, 9600), np.uint8))
                table[name.replace("__", "/")] = {"split": split, "episodes": [0, 1], "camera": camera.tolist(), "zero": [0.0] * 6}
            (data / "fits.json").write_text(json.dumps(table))
            (data / "windows.csv").write_text("sample_id,user,dataset,episode_index\nhold_000001,c,z,0\n")
            make = torchvision.models.resnet18
            argv = ["match", "--frames", str(data / "frames"), "--fits", str(data / "fits.json"), "--windows", str(data / "windows.csv"), "--out", str(data / "judge.pt"),
                    "--steps", "2", "--batch", "3", "--device", "cpu"]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(torchvision.models, "resnet18", lambda weights=None: make(weights=None)):
                match.main()
            judge = match.Judge(data / "judge.pt", "cpu")
            zero = torch.zeros(6, dtype=torch.float64)
            answers = [{"camera": camera_above(), "zero": zero}, {"camera": camera_above(80), "zero": zero}]
            scores = judge(painted(camera_above(), REST), REST, answers)
            self.assertEqual(len(scores), 2)
            self.assertTrue(np.isfinite(scores).all())
            state = torch.load(data / "judge.pt", weights_only=False)
            self.assertEqual((state["step"], state["steps"]), (2, 2))
            torch.save({**state, "step": 1}, data / "judge.pt")
            with self.assertRaises(SystemExit):
                match.Judge(data / "judge.pt", "cpu")


if __name__ == "__main__":
    unittest.main()
