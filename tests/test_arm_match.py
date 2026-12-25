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
from wmgen.arm import body, finder, gen, learn, look, match, match_check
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

    def test_the_judge_chooses(self):
        seer = look.Looker.__new__(look.Looker)
        zero = torch.zeros(6, dtype=torch.float64)
        answer = lambda azimuth, used: {"camera": camera_above(azimuth), "zero": zero, "cost": torch.tensor(1.0), "used": torch.arange(9) < used}
        picture = painted(camera_above(), REST)
        for scores, used, second in (((0.0, 2.0), 9, True), ((0.0, 0.5), 9, False), ((0.0, 2.0), 4, False), ((3.0, 2.0), 9, False)):
            answers, shown = [answer(40, 9), answer(80, used)], []
            seer.answer = lambda im, q: shown.append(im) or answers[len(shown) - 1]
            seer.judge = lambda im, q, given: list(scores)
            r = look.record(seer(picture, REST))
            self.assertEqual((r["second"], r["scores"]), (second, list(scores)))
            self.assertEqual(r["camera"], look.record(answers[second])["camera"])
            self.assertTrue(shown[0] is picture and shown[1].shape == (240, 320, 3))
        seer.judge = None
        seer.answer = lambda im, q: answer(40, 9)
        self.assertEqual(sorted(look.record(seer(picture, REST))), ["camera", "cost", "used", "zero"])


class ConditionsTest(unittest.TestCase):
    def table(self, fixed: int, broken: int, elsewhere: int = 0) -> dict:
        """100 frames of the robot beside another arm, 20 of them far; `fixed` of these become right, `broken` others wrong."""
        rows = [{"robot": "a/right_arm_x", "off first": 300.0 if i < 20 else 8.0, "off second": 300.0 if i >= 20 else 9.0,
                 "used first": 5, "second": i < fixed or 20 <= i < 20 + broken} for i in range(100)]
        rows += [{"robot": "b/y", "off first": 8.0, "off second": 200.0, "used first": 9, "second": i < elsewhere} for i in range(500)]
        rows += [{"robot": "b/y", "off first": 300.0, "off second": 300.0, "used first": 4, "second": False}]  # far, but not trusted
        rows += [{"robot": "b/y", "off first": float("nan"), "off second": 5.0, "used first": 9, "second": True}]
        return match_check.read(pd.DataFrame(rows))

    def test_conditions(self):
        good = self.table(12, 2)
        self.assertTrue(good["accepted"])
        self.assertEqual((good["frames"], good["trusted"], good["fixed"], good["broken"], good["second used"]), (601, [600, 600], 12, 2, 14))
        self.assertEqual(good["far, two arms"], [0.2, 0.1])
        self.assertEqual(good["robots"]["b/y"], {"frames": 501, "far now": 0.0, "far then": 0.0, "second used": 0})
        for case, *names in (((0, 0), "two arms", "right ones"), ((9, 0), "two arms"), ((16, 5), "right ones"), ((20, 0, 2),), ((20, 0, 3), "others")):
            checks = self.table(*case)["checks"]
            self.assertEqual([k for k, ok in checks.items() if not ok], names, case)

    def test_how_far_an_answer_is(self):
        camera, zero = camera_above(), torch.zeros(6, dtype=torch.float64)
        self.assertLess(match_check.off({"camera": camera, "zero": zero}, REST, REST, camera), 1e-6)
        shifted = camera + torch.tensor([0, 0, 0, 0, 0.1, 0, 0])  # 10 cm to the side at about 0.8 m
        self.assertTrue(50 < match_check.off({"camera": shifted, "zero": zero}, REST, REST, camera) < 100)
        away = camera + torch.tensor([0, 0, 0, 0, 5.0, 0, 0])
        self.assertTrue(np.isnan(match_check.off({"camera": camera, "zero": zero}, REST, REST, away)))


class GeneratorTest(unittest.TestCase):
    def test_clips_with_the_same_arm_keep_the_videos_of_an_earlier_run(self):
        """Four clips: of `other` the judge takes another arm, `lost` has a camera only with it, and `none` has none at all."""
        clips = ["lost", "none", "other", "same"]

        class Seer:
            def __init__(self, path, device, views=None, judge=None):
                self.judge = judge

            def __call__(self, picture, q):
                clip = clips[int(picture[0, 0, 0]) // 50]
                second = self.judge is not None and clip in ("lost", "other")
                r = {"camera": camera_above(70 if second else 40), "zero": torch.zeros(6), "cost": torch.tensor(1.0),
                     "used": torch.ones(9) * (clip in ("same", "other") or second)}
                return r if self.judge is None else {**r, "scores": [0.0, 3.0 * second], "second": second}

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
            self.assertEqual((stats["finished"], drawn, "second" in stats), (["lost", "none"], [["other", "same"]], False))
            stats, then = make("second", "--judge", "j1", "--like", "r0_n1")
            self.assertEqual((stats["second"], stats["kept"], stats["finished"]), (["lost", "other"], ["same"], ["none"]))
            self.assertEqual(drawn[1:], [["lost", "other"]])
            self.assertEqual((then["same"], then["lost"], then["other"]), (b"first same", b"second lost", b"second other"))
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
            net = finder.Finder("resnet18", pretrained=False)
            torch.save({"backbone": "resnet18", "net": net.state_dict()}, data / "finder.pt")
            argv = ["match_check", "--finder", str(data / "finder.pt"), "--judge", str(data / "judge.pt"), "--frames", str(data / "frames"), "--fits", str(data / "fits.json"),
                    "--windows", str(data / "windows.csv"), "--out", str(data / "check"), "--workers", "1", "--device", "cpu", "--most", "2"]
            with mock.patch.object(sys, "argv", argv):
                match_check.main()
            table = pd.read_csv(data / "check" / "frames.csv")
            self.assertEqual((len(table), set(table["robot"]), table["episode"].isna().any()), (2, {"c/z"}, False))
            self.assertEqual(json.loads((data / "check" / "check.json").read_text(encoding="utf-8"))["frames"], 2)
            torch.save({**state, "step": 1}, data / "judge.pt")
            with self.assertRaises(SystemExit):
                match.Judge(data / "judge.pt", "cpu")


if __name__ == "__main__":
    unittest.main()
