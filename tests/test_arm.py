"""Arm geometry, cameras, rough videos and the network that finds the arm (CPU, no data)."""
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pandas as pd
import timm
import torch

from wmgen.arm import body, cameras, finder, fit, frames, gen, label, learn, look, rough
from wmgen.c3.pose import measured
from wmgen.video_io import write_mp4

REPO = Path(__file__).resolve().parents[1]
REST = torch.tensor([10.0, 100.0, 95.0, 60.0, -10.0, 20.0], dtype=torch.float64)


def camera_above(azimuth: float = 40, height: float = 45, distance: float = 0.8) -> torch.Tensor:
    """A camera that looks at a place 15 cm before the robot."""
    a, e = np.radians(azimuth), np.radians(height)
    away = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    x = np.array([-np.sin(a), np.cos(a), 0.0])
    r = np.stack([x, np.cross(-away, x), -away])
    move = np.array([0, 0, distance]) - r @ np.array([0.15, 0, 0.05])
    return torch.from_numpy(np.concatenate([[np.log(0.9)], cv2.Rodrigues(r)[0][:, 0], move]))


def commands(turn: float = 40.0) -> torch.Tensor:
    """16 commands: the arm turns by `turn` degrees and bends a little."""
    t = torch.linspace(0, 1, 16, dtype=torch.float64)[:, None]
    return REST + t * torch.tensor([turn, -10.0, -10.0, 0.0, 20.0, 10.0])


def painted(camera: torch.Tensor, q: torch.Tensor, h: int = 480, w: int = 640) -> np.ndarray:
    """A picture of the capsules, each part in its own colour, on a chequered table."""
    v, u = np.mgrid[:h, :w]
    im = np.where(((u // 40 + v // 40) % 2 == 0)[..., None], (200, 190, 170), (120, 130, 150)).astype(np.uint8)
    a, b = (body.to_camera(camera, x)[None] for x in body.capsules(q))
    part, miss, _, _ = rough.surface(rough.View(camera, h, w).rays(), a, b, body.RADIUS.double())
    colours = np.array([(250, 40, 40), (40, 200, 40), (40, 60, 250), (240, 220, 30), (230, 40, 230), (30, 230, 230)], np.uint8)
    on = (miss < 0).reshape(h, w).numpy()
    im[on] = colours[body.PART[part].reshape(h, w).numpy()[on]]
    return im


class BodyTest(unittest.TestCase):
    def test_parts_carry_their_points(self):
        """Every named point keeps its place in the part that it belongs to, whatever the joints do."""
        q = torch.stack([REST, REST + torch.tensor([30.0, -20, 15, -25, 40, 0]), REST * 0.5])
        turn, origin = body.parts(q)
        p = body.points(q)
        for name, part in (("lift", 0), ("corner", 1), ("elbow", 1), ("wrist", 2), ("body", 3), ("tip", 4), ("hinge", 4), ("moving", 5)):
            local = torch.einsum("tji,tj->ti", turn[:, part], p[name] - origin[:, part])
            self.assertLess(float((local - local[:1]).abs().max()), 1e-9, name)
            self.assertLess(float((torch.linalg.det(turn[:, part]) - 1).abs().max()), 1e-9, name)

    def test_a_mirror_turns_y_round(self):
        x, y = body.marks(REST), body.marks(body.mirrored(REST))
        self.assertLess(float((x[:7] * torch.tensor([1.0, -1, 1]) - y[:7]).abs().max()), 1e-9)

    def test_projection(self):
        u, depth = body.project(camera_above(), torch.tensor([[0.15, 0, 0.05], [0.15, 0, 0.15]], dtype=torch.float64))
        self.assertLess(float(u[0].abs().max()), 1e-9)
        self.assertAlmostEqual(float(depth[0]), 0.8, places=9)
        self.assertLess(float(u[1, 1]), 0)  # higher in the room is higher in the picture


class RoughVideoTest(unittest.TestCase):
    def test_the_arm_moves_with_the_commands(self):
        camera, q = camera_above(), measured(commands())
        first, last = painted(camera, q[0]), painted(camera, q[-1])
        video, marks = rough.rough_video(first, q, camera, (240, 320))
        self.assertEqual((tuple(video.shape), tuple(marks.shape)), ((17, 240, 320, 3), (17, 240, 320)))
        small = cv2.resize(first, (320, 240), interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(video[0].numpy(), small)
        true = cv2.resize(last, (320, 240), interpolation=cv2.INTER_AREA).astype(float)
        changed = np.abs(true - small).max(-1) > 40
        self.assertGreater(changed.sum(), 3000)
        error, still = (np.abs(x.astype(float) - true).mean(-1)[changed].mean() for x in (video[-1].numpy(), small))
        self.assertLess(error, 0.3 * still)
        kinds = [int((marks[-1] == k).sum()) for k in (rough.KEPT, rough.MOVED, rough.PAINTED, rough.FILLED)]
        self.assertTrue(all(k > 20 for k in kinds), kinds)

    def test_hints_show_the_parts(self):
        camera, q = camera_above(), measured(commands())
        picture = painted(camera, q[0])
        video, marks = rough.rough_video(picture, q, camera, (256, 320))
        hints = rough.hints(q, camera, marks)
        self.assertEqual(tuple(hints.shape), (17, 32, 40, rough.HINTS))
        self.assertTrue(bool(((hints >= 0) & (hints <= 1)).all()))
        self.assertEqual(float(hints[0, ..., body.PARTS :].sum()), 0)  # nothing has moved in the first frame
        u, _ = body.project(camera, body.marks(q)[-1])
        tip = u[body.MARKS.index("tip")] * 0.97 + u[body.MARKS.index("body")] * 0.03
        col, row = int((tip[0] + 0.5) * 40), int((tip[1] / 0.75 + 0.5) * 32)
        self.assertGreater(float(hints[-1, row, col, 3:6].sum()), 0.3)  # the gripper

    def test_without_an_arm_in_the_picture(self):
        camera = camera_above()
        camera[4] += 5  # far to the side
        video, marks = rough.rough_video(np.full((480, 640, 3), 90, np.uint8), measured(commands()), camera, (64, 96))
        self.assertTrue(bool((video == 90).all()) and int(marks.max()) == 0)


class CameraTest(unittest.TestCase):
    def test_solving_a_camera_from_its_points(self):
        """Also with a wrong second peak for every point, one point found on another arm and errors of the zero points."""
        camera, zero = camera_above(), torch.tensor([0, 3.0, -2.0, 4.0, 0, 0], dtype=torch.float64)
        q = REST
        u, _ = body.project(camera, body.marks(q + zero))
        rng = torch.Generator().manual_seed(0)
        wrong = u + 0.3 * torch.randn(u.shape, generator=rng, dtype=torch.float64)
        places = torch.stack([u + 0.002 * torch.randn(u.shape, generator=rng, dtype=torch.float64), wrong], 1)
        mass = torch.tensor([0.6, 0.4], dtype=torch.float64).expand(9, 2).clone()
        mass[7] = torch.tensor([0.0, 1.0])
        found = finder.solve(q, places, torch.full((9, 2), 0.005, dtype=torch.float64), mass)
        others = measured(commands())
        a, b = (body.project(c, body.marks(others + z))[0] for c, z in ((camera, zero), (found["camera"], found["zero"])))
        self.assertLess(float((a - b).norm(dim=-1).median()) * 640, 8)
        self.assertGreaterEqual(int(found["used"].sum()), 7)
        self.assertFalse(bool(found["used"][7]))
        # several views of the same picture weigh as much as one
        many = finder.solve(q, places.expand(3, -1, -1, -1), torch.full((3, 9, 2), 0.005, dtype=torch.float64), mass.expand(3, -1, -1))
        self.assertAlmostEqual(float(many["cost"]), float(found["cost"]), places=3)

    def test_no_camera_looks_through_the_desk(self):
        """The arm bends in a plane, so a camera behind it and below the desk sees nearly the same picture."""
        q = torch.tensor([0, 40, 70, 30, 0, 10], dtype=torch.float64)
        camera, middle, flip = camera_above(35, 45, 1.0), body.marks(q).mean(0), torch.diag(torch.tensor([1.0, 1.0, -1.0], dtype=torch.float64))
        turn = flip @ body.rotation(camera[1:4]) @ torch.diag(torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64))  # the arm's plane has y = 0
        below = torch.cat([camera[:1], finder.rotation_vector(turn), body.to_camera(camera, middle) - turn @ middle])
        height = lambda c: float(-(body.rotation(c[1:4]).T @ c[4:7])[2])
        self.assertLess(height(below), -0.3)
        u, _ = body.project(camera, body.marks(q))
        self.assertLess(float((body.project(below, body.marks(q))[0] - u).norm(dim=-1).median()) * 640, 15)
        seen = u[:, None], torch.full((9, 1), 0.01, dtype=torch.float64), torch.ones(9, 1, dtype=torch.float64)
        start = torch.nn.functional.pad(below, (0, 4))[None]
        free = finder.solve(q, *seen, replace(finder.Prior(), height=-9.0), start=start)
        self.assertLess(height(free["camera"]), -0.2)
        self.assertGreaterEqual(int(free["used"].sum()), 8)
        self.assertGreater(height(finder.solve(q, *seen, start=start)["camera"]), 0)
        self.assertAlmostEqual(height(finder.solve(q, *seen)["camera"]), height(camera), delta=0.1)

    def test_cameras_of_a_dataset_that_was_filmed_from_two_sides(self):
        a, b, rng = camera_above(), camera_above(200, 60, 1.0), np.random.default_rng(0)
        q, episode, u = [], [], []
        for e in range(5):
            x = REST + torch.from_numpy(rng.normal(size=(4, 6)) * [25, 10, 10, 10, 20, 5])
            q.append(x.numpy())
            episode += [e] * 4
            u.append(body.project(b if e == 3 else a, body.marks(x))[0].numpy())
        u = np.concatenate(u)
        places = np.stack([u + rng.normal(size=u.shape) * 0.003, rng.normal(size=u.shape) * 0.3], 2)
        mass = np.broadcast_to([0.7, 0.3], (20, 9, 2)).copy()
        mass[-4:] = 0.01  # nothing found in the last episode
        places[-4:] = rng.normal(size=(4, 9, 2, 2)) * 0.4
        r = label.cameras_of(np.concatenate(q), np.array(episode), places, np.full((20, 9, 2), 0.004), mass)
        self.assertEqual((r["share"] >= cameras.MIN_SHARE).tolist(), [True] * 4 + [False])
        for e in range(4):
            seen, _ = body.project(torch.from_numpy(r["camera"][e]).double(), body.marks(torch.from_numpy(q[e]) + torch.from_numpy(r["zero"][e]).double()))
            self.assertLess(float((seen - torch.from_numpy(u[4 * e : 4 * e + 4])).norm(dim=-1).median()) * 640, 5)

    def test_the_table_holds_only_numbers_about_training_videos(self):
        """configs/arm_cameras.npz is the one binary table that .claude/skills/pr-merge/scripts/check_pr.sh lets into the repository."""
        self.assertLess(cameras.TABLE.stat().st_size, 1_000_000)
        with np.load(cameras.TABLE) as z:  # refuses pickled objects
            t = {k: z[k] for k in z.files}
        n = len(t["episode"])
        self.assertEqual({k: x.shape for k, x in t.items()},
                         {"names": (len(t["names"]),), "dataset": (n,), "episode": (n,), "camera": (n, 7), "zero": (n, 6), "share": (n,)})
        self.assertLessEqual({str(x) for x in t["names"]}, set(json.loads((REPO / "configs" / "arm_fits.json").read_text(encoding="utf-8"))))

    def test_disturbed_cameras_repeat_and_most_stay_near(self):
        camera, zero = camera_above(), torch.zeros(6, dtype=torch.float64)
        errors = []
        for k in range(40):
            c, z = cameras.disturbed(REST, camera, zero, np.random.default_rng([0, k]))
            again, _ = cameras.disturbed(REST, camera, zero, np.random.default_rng([0, k]))
            self.assertTrue(torch.equal(c, again))
            a, b = body.project(camera, body.marks(REST))[0], body.project(c, body.marks(REST + z))[0]
            errors.append(float((a - b).norm(dim=-1).mean()) * 640)
        self.assertGreater(np.median(errors), 5)
        self.assertLess(np.median(errors), 30)
        self.assertGreater(np.quantile(errors, 0.95), 80)  # some belong to something else than the arm
        c = cameras.wrong(REST, camera, np.random.default_rng(1))
        self.assertGreater(body.to_camera(c, body.marks(REST))[:, 2].min(), 0.05)  # still in front of the camera


class FitTest(unittest.TestCase):
    """Cameras from the motion alone, on a stand-in for the training data."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.camera, rng = camera_above(), np.random.default_rng(0)
        self.wrong = camera_above(100, 60, 1.0)
        self.empty = painted(self.camera, REST + torch.tensor([179.0, 0, 0, 0, 0, 0]), 240, 320)
        ds = self.root / "train" / "u" / "d"
        for sub in ("meta", "data", "videos"):
            (ds / sub).mkdir(parents=True)
        info = {"features": {"observation.images.top": {"dtype": "video"}}, "data_path": "data/{episode_index}.parquet", "video_path": "videos/{episode_index}.mp4"}
        (ds / "meta" / "info.json").write_text(json.dumps(info))
        (ds / "meta" / "episodes.jsonl").write_text("\n".join(json.dumps({"episode_index": e, "length": 24}) for e in range(7)))
        for e in range(7):
            to = REST + torch.from_numpy(rng.normal(size=(4, 6))) * torch.tensor([35.0, 12, 12, 12, 0, 5])
            q = to.repeat_interleave(6, 0)  # stands still in four places
            seen = [painted(self.wrong if e == 6 else self.camera, x, 240, 320) for x in to]
            write_mp4(np.stack([seen[i // 6] for i in range(24)]), ds / "videos" / f"{e}.mp4")
            pd.DataFrame({"observation.state": list(q.numpy().astype(np.float32)), "action": list(q.numpy().astype(np.float32))}).to_parquet(ds / "data" / f"{e}.parquet")
        self.split = {"train_datasets": ["u/d"], "val_datasets": []}

    def tearDown(self):
        self.folder.cleanup()

    def run_main(self, module, *argv) -> None:
        with mock.patch.object(sys, "argv", [module.__name__, *map(str, argv)]), mock.patch.object(module.wdata, "load_split", lambda name: self.split):
            module.main()

    def test_frames_cameras_and_table(self):
        root, near = self.root, self.camera + torch.tensor([0.05, 0.15, -0.1, 0.1, 0.02, -0.02, 0.05])
        self.run_main(frames, "--train-root", root / "train", "--out", root / "frames", "--per-episode", 4)
        with np.load(root / "frames" / "u__d.npz") as z:
            self.assertEqual((z["mask"].shape, z["episode"].tolist()), ((28, 9600), [e for e in range(7) for _ in range(4)]))
            self.assertEqual(sorted({int(f) // 6 for f in z["frame"][:4]}), [0, 1, 2, 3])
        starts = near.float()[None].repeat(3, 1) + torch.tensor([[0.0], [0.03], [-0.03]])
        found = {}

        def begin(changed, places):  # the search starts near the camera instead of from all sides
            c = starts.clone()
            c[:, 4:7] += body.rotation(c[:, 1:4]) @ found["middle"]
            return c

        pairs = fit.pairs

        def noted(*args):
            p = pairs(*args)
            at = body.points(torch.from_numpy(np.concatenate([p["qa"], p["qb"]])))
            found["middle"] = (at["tip"].mean(0) + at["wrist"].mean(0)) / 2
            return p

        with mock.patch.object(fit, "starts", begin), mock.patch.object(fit, "pairs", noted):
            self.run_main(fit, "cameras", "--train-root", root / "train", "--out", root / "fits", "--threads", 2)
        with mock.patch.object(fit, "REJECTED", root / "none.txt"):
            (root / "none.txt").write_text("")
            self.run_main(fit, "table", "--fits", root / "fits", "--frames", root / "frames", "--out", root / "table.json")
            row = json.loads((root / "table.json").read_text())["u/d"]
            self.assertEqual((row["split"], row["episodes"]), ("train", [0, 1, 2, 3, 4, 5]))  # the last was filmed from another side
            true, _ = body.project(self.camera, body.marks(REST))
            seen, _ = body.project(torch.tensor(row["camera"], dtype=torch.float64), body.marks(REST + torch.tensor(row["zero"], dtype=torch.float64)))
            self.assertLess(float((true - seen).norm(dim=-1).median()) * 640, 25)
            (root / "none.txt").write_text("u/d  looks wrong\n")
            self.run_main(fit, "table", "--fits", root / "fits", "--frames", root / "frames", "--out", root / "table.json")
            self.assertEqual(json.loads((root / "table.json").read_text())["u/d"]["episodes"], [])
        self.run_main(fit, "sheet", "--fits", root / "fits", "--frames", root / "frames", "--out", root / "sheet.jpg", "u/d")
        self.assertEqual(cv2.imread(str(root / "sheet.jpg")).shape, (192, 1536, 3))


class FinderTest(unittest.TestCase):
    def test_targets_and_peaks(self):
        u = torch.tensor([[-0.4, 0.3], [0.7, -0.6], [3.0, 0.0], *[[0.0, 0.0]] * 6])[None]
        t = finder.targets(u)
        self.assertLess(float((t.sum(-1) - 1).abs().max()), 1e-5)
        self.assertEqual(float(t[0, 2, -1]), 1)  # not on the canvas
        places, errors, mass = finder.modes(t[0].clamp_min(1e-12).log(), 1)
        self.assertLess(float((places[:2, 0] - u[0, :2]).abs().max()), 1e-3)
        self.assertAlmostEqual(float(errors[0, 0]), finder.CELL / finder.W, delta=1e-3)

    def test_without_the_roll_nothing_tells_it(self):
        q = torch.stack([REST, look.turned(REST, 70)])
        a, b = finder.state(q, torch.tensor([False, False]))
        self.assertLess(float((a - b).abs().max()), 1e-6)
        a, b = finder.state(q)
        self.assertGreater(float((a - b).abs().max()), 0.1)
        self.assertEqual(len(a), finder.STATE)

    def test_a_wrong_zero_point_of_the_wrist_roll_is_found(self):
        """A stand-in for the network finds the points of the picture within some pixels, whatever roll it is told."""
        camera, true, rng = camera_above(), look.turned(REST, 35), np.random.default_rng(0)
        u = body.project(camera, body.marks(true))[0].numpy()
        places = torch.from_numpy(np.stack([u + rng.normal(size=(6, 9, 2)) * 0.004, u + rng.normal(size=(6, 9, 2)) * 0.3], 2))
        seer, asked = look.Looker.__new__(look.Looker), []

        def peaks(picture, q, sure=True):
            asked.append((float(q[4]), sure))
            return places, torch.full((6, 9, 2), 0.004).double(), torch.tensor([0.7, 0.3]).double().expand(6, 9, 2).clone()

        seer.peaks = peaks
        for wrong in (0, 90, -100, 170):
            asked.clear()
            r = seer(None, look.turned(true, wrong))
            self.assertLess(abs((float(r["zero"][4]) + wrong + 180) % 360 - 180), 8, wrong)
            self.assertEqual([sure for _, sure in asked], [False, True])
            seen, _ = body.project(r["camera"], body.marks(look.turned(true, wrong) + r["zero"]))
            self.assertLess(float((seen - torch.from_numpy(u)).norm(dim=-1).median()) * 640, 4)

    def test_labels_follow_the_changed_pictures(self):
        """A dot at the true place of a point is still under the point after a change of the camera."""
        q, camera = REST.float()[None].expand(8, -1), camera_above().float()[None].expand(8, -1)
        ch = learn.Changes(torch.device("cpu"), 0)
        c, points = ch.camera(8), body.marks(q)
        u, _ = body.project(camera[0], points[0])
        k = body.MARKS.index("tip")
        dot = torch.zeros(8, 1, 240, 320)
        v, h = torch.meshgrid(torch.arange(240) + 0.5, torch.arange(320) + 0.5, indexing="ij")
        dot[:, 0] = (-((h - 160 - 320 * u[k, 0]) ** 2 + (v - 120 - 320 * u[k, 1]) ** 2) / 18).exp()
        seen, inside = ch.look(dot, camera[:, 0].exp(), c, "zeros")
        places = ch.places(points, camera, c)[:, k] * 320 + torch.tensor([160.0, 128.0])
        checked = 0
        for i in range(8):
            x, y = places[i].tolist()
            if 5 < x < 315 and 5 < y < 251 and seen[i].max() > 0.5:
                row, col = divmod(int(seen[i, 0].argmax()), 320)
                self.assertLess(abs(col + 0.5 - x) + abs(row + 0.5 - y), 3)
                checked += 1
        self.assertGreater(checked, 3)

    def test_two_arms_in_a_picture(self):
        """Either arm is laid over the other's picture, the places and the map belong to the arm that is told."""
        n, near, far = 64, torch.zeros(240, 320), torch.zeros(240, 320)
        camera, ch = camera_above().float()[None].expand(n, -1), learn.Changes(torch.device("cpu"), 3)
        q = {k: (REST.float() + torch.tensor([side * 40.0, 0, 0, 0, 0, 0]))[None].expand(n, -1) for k, side in (("a", 1), ("b", -1))}
        batch = {}
        for k, grey in (("a", 60), ("b", 200)):  # two poses of an arm, one drawn dark and one bright on a grey desk
            arm = learn.arm_pixels(torch.zeros(1, 240, 320), q[k][:1], camera[:1])[0, 0]
            x = torch.where(arm[..., None] > 0.5, torch.tensor(grey), torch.tensor(128)).expand(240, 320, 3).to(torch.uint8)
            batch[k] = {"x": x[None].expand(n, -1, -1, -1), "mask": torch.zeros(n, 240, 320), "q": q[k], "true": q[k], "camera": camera}
        plain = [mock.patch.object(ch, name, lambda x: x) for name in ("colours", "pieces")]
        with plain[0], plain[1]:
            x, u, told, arm, how = learn.changed(ch, batch["a"], batch["b"], 1.0)
        counts = [int((how == k).sum()) for k in range(3)]
        self.assertGreater(min(counts[1:]), 10, counts)
        self.assertLess(float((told.abs() - q["a"].abs()).abs().max()), 1e-4)
        for i in range(n):
            on = arm[i, 0] > 0.99
            if on.sum() > 50:
                self.assertAlmostEqual(float(x[i, 0][on].mean()), 60 / 255, delta=0.02)  # the map shows the dark arm, whoever lies above
        with plain[0], plain[1]:
            self.assertEqual(int((learn.changed(ch, batch["a"], batch["a"], 1.0)[4] > 0).sum()), 0)  # the same pose: nobody could tell them apart

    def test_training_and_use(self):
        """A few steps on painted frames: the files of a training, and a camera from the saved network."""
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "frames").mkdir()
            table, rng = {}, np.random.default_rng(0)
            for name, split in (("a__x", "train"), ("b__y", "train"), ("c__z", "holdout")):
                camera = camera_above(rng.uniform(0, 90))
                q = REST[None] + torch.from_numpy(rng.normal(size=(6, 6)) * 8)
                jpg = [cv2.imencode(".jpg", cv2.resize(painted(camera, x, 240, 320), (320, 240))[:, :, ::-1])[1] for x in q]
                np.savez(data / "frames" / f"{name}.npz", jpg=np.concatenate(jpg), size=[len(j) for j in jpg], q=q.float().numpy(), episode=[0, 0, 0, 1, 1, 1], mask=np.zeros((6, 9600), np.uint8))
                table[name.replace("__", "/")] = {"split": split, "episodes": [0, 1], "camera": camera.tolist(), "zero": [0.0] * 6}
            table["b/y"]["episodes"] = [1]
            (data / "fits.json").write_text(json.dumps(table))
            argv = ["learn", "--frames", str(data / "frames"), "--fits", str(data / "fits.json"), "--out", str(data / "finder.pt"), "--steps", "2",
                    "--batch", "2", "--backbone", "resnet18", "--device", "cpu"]
            make = timm.create_model
            with mock.patch.object(sys, "argv", argv), mock.patch.object(timm, "create_model", lambda n, pretrained, **k: make(n, pretrained=False, **k)):
                learn.main()
                state = torch.load(data / "finder.pt", weights_only=False)
                self.assertEqual((state["datasets"], state["log"][-1]["step"]), (["a/x", "b/y"], 2))
                sys.argv += ["--start", str(data / "finder.pt")]
                learn.main()
                state = torch.load(data / "finder.pt", weights_only=False)
                self.assertEqual([one["step"] for one in state["log"]], [0, 2])
                self.assertEqual(sorted(state["log"][0]["the told arm of two"]), ["above", "below"])
                seer = look.Looker(data / "finder.pt", "cpu", views=2)
            r = seer(painted(camera_above(), REST), REST)
            self.assertEqual((tuple(r["camera"].shape), tuple(r["used"].shape)), ((7,), (9,)))
            self.assertTrue(bool(torch.isfinite(r["camera"]).all()))
            for argv in (["peaks", "--finder", str(data / "finder.pt"), "--frames", str(data / "frames"), "--out", str(data / "peaks"), "--device", "cpu"],
                         ["solve", "--frames", str(data / "frames"), "--peaks", str(data / "peaks"), "--out", str(data / "cameras"), "--part", "2/3"],
                         ["table", "--fits", str(data / "fits.json"), "--cameras", str(data / "cameras"), "--out", str(data / "table.npz")]):
                with mock.patch.object(sys, "argv", ["label", *argv]), mock.patch.object(timm, "create_model", make):
                    label.main()
            with np.load(data / "table.npz") as t:
                self.assertEqual((t["names"].tolist(), t["dataset"].tolist(), t["episode"].tolist()), (["a/x", "b/y", "c/z"], [0, 0, 1, 2, 2], [0, 1, 1, 0, 1]))
            known = cameras.load_table(data / "table.npz")  # nothing was found by the hardly trained network: the camera of the dataset
            self.assertLess(float((known["c/z", 1]["camera"] - torch.tensor(table["c/z"]["camera"])).abs().max()), 1e-6)

            root, camera = data / "clips", torch.tensor(table["c/z"]["camera"], dtype=torch.float64)
            for sub in ("images", "actions"):
                (root / sub).mkdir(parents=True)
            cv2.imwrite(str(root / "images" / "one.png"), painted(camera, measured(commands())[0])[:, :, ::-1])
            np.save(root / "actions" / "one.npy", commands().numpy().astype(np.float32))
            (root / "windows.csv").write_text("sample_id,user,dataset\none,c,z\n")
            argv = ["look", "--finder", str(data / "finder.pt"), "--root", str(root), "--out", str(data / "cameras.json"), "--sheet", str(data / "sheet.jpg"),
                    "--windows", str(root / "windows.csv"), "--fits", str(data / "fits.json"), "--device", "cpu"]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(timm, "create_model", make):
                look.main()
            found = json.loads((data / "cameras.json").read_text())["one"]
            self.assertEqual(sorted(found), ["camera", "cost", "motion", "place", "used", "zero"])
            other = data / "other"
            other.mkdir()
            write_mp4(np.full((16, 240, 320, 3), 7, np.uint8), other / "one.mp4")
            for used, plain in ((9, False), (2, True)):  # a camera that is trusted, and one that is not
                (data / "cameras.json").write_text(json.dumps({"one": {**found, "used": used}}))
                argv = ["gen", "--adapter", str(data / "finder.pt"), "--eval-root", str(root), "--out", str(data / "made" / "videos"), "--fallback",
                        str(other), "--cameras", str(data / "cameras.json"), "--abs-mode", "keep", "--workers", "1", "--device", "cpu"]
                with mock.patch.object(sys, "argv", argv):
                    gen.main()
                last = frames.decoded(data / "made" / "videos" / "one.mp4", [0, 15])[15]
                self.assertEqual((last.shape, bool(last.std() < 1)), ((240, 320, 3), plain))
                stats = json.loads((data / "made" / "gen_stats.json").read_text())
                self.assertEqual((stats["not_trusted"], stats["finished"], stats["n"]), (["one"] if plain else [],) * 2 + (1,))
                for painter, program, folder, level in (("sub5", "wmgen.gen_cosmos_ac", "--repaint", "--jump"), ("n1", "wmgen.c3.gen", "--rough", "--rough-level")):
                    again, calls = data / f"{painter}{used}", []
                    argv[argv.index("--out") + 1] = str(again / "videos")

                    def run(*a):  # the rough video is only the start of the model's own, which nobody makes here
                        calls.append(a)
                        drawn = Path(a[a.index("--out") + 1])
                        self.assertEqual((drawn / "one.mp4").exists(), plain)
                        (drawn.parent / "gen_stats.json").write_text("{}")  # as the model's program does
                        self.assertEqual(json.loads((again / "gen_stats.json").read_text())["finished"], ["one"] if plain else [])

                    with mock.patch.object(sys, "argv", [*argv, "--repaint", "0.75", "--painter", painter]), mock.patch.object(gen, "run", run):
                        gen.main()
                    self.assertEqual([(again / d / "one.mp4").exists() for d in ("videos", "rough")], [plain, not plain])
                    self.assertEqual((calls[0][0], calls[0][calls[0].index(folder) + 1], calls[0][calls[0].index(level) + 1]),
                                     (program, str(again / "rough"), "0.75"))

    def test_errors_of_a_found_camera(self):
        q, camera = measured(commands()), camera_above()
        known = {"camera": camera.tolist(), "zero": [0.0] * 6}
        self.assertEqual(look.errors(q, {"camera": camera, "zero": torch.zeros(6).double()}, known), {"place": 0.0, "motion": 0.0})
        moved = camera + torch.tensor([0, 0, 0, 0, 0.02, 0, 0])  # 2 cm to the side at about 0.8 m
        e = look.errors(q, {"camera": moved, "zero": torch.zeros(6).double()}, known)
        self.assertTrue(10 < e["place"] < 20 and e["motion"] < 3, e)

    def test_the_video_model_starts_without_timm(self):
        """Its training imports this package for rough videos, but its Colab notebook does not install timm."""
        code = "import sys; sys.modules['timm'] = None; import wmgen.c3.carry_on, wmgen.c3.encode, wmgen.c3.n1, wmgen.c3.train"
        out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # the flag exists on Windows only
        self.assertEqual(out.returncode, 0, out.stderr[-500:])

    def test_views_are_carried_back(self):
        """Peaks found in a turned, zoomed or mirrored picture land at the same place of the given picture."""
        seer = look.Looker.__new__(look.Looker)
        seer.device, seer.views = torch.device("cpu"), look.VIEWS
        v, h = np.mgrid[:240, :320] + 0.5
        im = np.repeat((255 * np.exp(-((h - 200.5) ** 2 + (v - 90.5) ** 2) / 72)).astype(np.uint8)[..., None], 3, -1)

        def net(x, st):  # finds the bright spot for every point
            g = torch.zeros(len(x), finder.CH, finder.CW)
            g[:, finder.CH // 4 : 3 * finder.CH // 4, finder.CW // 4 : 3 * finder.CW // 4] = torch.nn.functional.avg_pool2d(x.mean(1), finder.CELL)
            p = torch.cat([g.flatten(1) ** 2, torch.full((len(x), 1), 1e-6)], 1)
            return (p / p.sum(1, keepdim=True)).clamp_min(1e-12).log()[:, None].expand(-1, 9, -1), None

        seer.net = net
        places, _, _ = seer.peaks(im, REST)
        want = torch.tensor([(200.5 - 160) / 320, (90.5 - 120) / 320], dtype=torch.float64)
        self.assertLess(float((places[:, :, 0] - want).abs().max()) * 320, 0.1)


if __name__ == "__main__":
    unittest.main()
