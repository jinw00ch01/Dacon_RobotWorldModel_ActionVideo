"""The solid model of the arm: geometry, bringing it onto a picture, and rough videos drawn with it (CPU, no data)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from tests.test_arm import camera_above, commands, painted
from wmgen.arm import body, rough, solid, solid_fit, which
from wmgen.c3 import guide
from wmgen.c3.pose import measured
from wmgen.c3.vary import Change

SIZE = (240, 320)
solid_align = solid.align


def model() -> solid.Solid:
    """The capsules themselves, sharp and all of plastic."""
    grids = solid.capsules(0.006)
    for g in grids:
        g[:, 0] = g[:, 0].clamp(-1, 1) * 8
        g[:, 1] = 9.0
    grids[-1][:, 0] = -9.0  # the painted pictures have no base
    return solid.Solid(grids)


def small(picture: np.ndarray) -> np.ndarray:
    return cv2.resize(picture, SIZE[::-1], interpolation=cv2.INTER_AREA)


def arm(camera: torch.Tensor, q: torch.Tensor) -> np.ndarray:
    """The pixels of the painted arm."""
    a, b = (body.to_camera(camera, x)[None] for x in body.capsules(q))
    return (rough.surface(rough.View(camera, *SIZE).rays(), a, b, body.RADIUS)[1] < 0).reshape(SIZE).numpy()


class SolidTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.camera, self.act = camera_above().float(), commands()
        self.q = measured(self.act).float()
        self.truth = [painted(self.camera.double(), q.double()) for q in self.q]

    def test_rays_and_places(self):
        cells, focal = torch.arange(24 * 32), torch.tensor(0.9)
        for lens in (0.0, 0.25, -0.15):
            r = solid.rays_of(cells, 24, 32, focal, torch.tensor(lens))
            at, z = solid.places(r * 0.7, focal, torch.tensor(lens))
            want = torch.stack([(cells % 32 + 0.5) / 32 - 0.5, ((cells // 32 + 0.5) / 24 - 0.5) * body.ASPECT], -1)
            self.assertLess(float((at - want).abs().max()), 1e-3, lens)
            self.assertLess(float((z - 0.7).abs().max()), 1e-6)
        plain = solid.rays_of(cells, 24, 32, self.camera[0].exp(), torch.tensor(0.0))
        torch.testing.assert_close(plain, rough.View(self.camera, 24, 32).rays())

    def test_the_first_guess_has_the_capsules_shape(self):
        q = self.q[:1]
        turn, origin = solid.poses(q, body.rotation(self.camera[1:4])[None], self.camera[None, 4:7])
        r = rough.View(self.camera, 60, 80).rays()
        met, clear = model().march(r, turn.expand(len(r), -1, -1, -1), origin.expand(len(r), -1, -1), 48)
        much, depth = torch.zeros(len(r), solid.PARTS), torch.zeros(len(r), solid.PARTS)
        for p, at, weight, _, _, z in met:
            much[at, p], depth[at, p] = weight.sum(1), z.gather(1, weight.argmax(1, keepdim=True))[:, 0]
        torch.testing.assert_close(much.sum(1) + clear, torch.ones(len(r)))
        a, b = (body.to_camera(self.camera, x)[None] for x in body.capsules(q[0]))
        shape, miss, z, _ = rough.surface(r, a, b, body.RADIUS)
        deep = miss < -0.012
        self.assertGreater(float((1 - clear)[deep].min()), 0.9)
        self.assertLess(float((1 - clear)[miss > 0.012].max()), 0.1)
        seen = much.argmax(1)
        self.assertGreater(float((seen[deep] == body.PART[shape[deep]]).float().mean()), 0.93)
        self.assertLess(float((depth.gather(1, seen[:, None])[:, 0] - z)[deep].abs().median()), 0.008)

    def test_brought_onto_a_picture(self):
        """A camera that is 15 pixels off comes nearer; joints and picture stay what they are."""
        off = self.camera + torch.tensor([0.0, 0.01, -0.02, 0.01, 0.012, 0.008, 0.02])
        marks = body.marks(self.q[0])
        far = lambda c, q: float(((body.project(c, body.marks(q))[0] - body.project(self.camera, marks)[0]).norm(dim=-1) * 640).mean())
        found = solid.fitted(model(), [self.truth[0]], self.q[:1], off[None], steps=60, rays=1024)[0]
        q = solid.corrected(self.q[0], found["zero"], found["gain"])
        self.assertGreater(far(off, self.q[0]), 8)
        self.assertLess(far(found["camera"], q), 0.5 * far(off, self.q[0]))
        self.assertLess(float(found["error"][1]), 0.8 * float(found["error"][0]))
        mask, truth = found["mask"].numpy(), arm(self.camera, self.q[0])
        self.assertGreater(float((mask & truth).sum() / (mask | truth).sum()), 0.85)

    def test_which_of_two_arms_is_bent_like_the_readings(self):
        """One picture with an arm on the left and one on the right. Only the one that is bent like the readings agrees with the model."""
        q, other = self.q[0].double(), self.q[0].double() + torch.tensor([-50.0, -40, 60, 70, 0, 0])
        beside = lambda x: self.camera.double() + torch.tensor([0, 0, 0, 0, x, 0, 0.1])
        cameras = [beside(-0.22), beside(0.22)]
        strong = lambda im: (im.max(-1).astype(int) - im.min(-1) > 120)[..., None]  # the arms have strong colours, the table has none
        both = lambda a, b: np.where(strong(b), b, a)
        answers, judge = [{"camera": c, "zero": torch.zeros(6, dtype=torch.float64)} for c in cameras], which.Fit(model())
        fits = judge(both(painted(cameras[0], other), painted(cameras[1], q)), q, answers)
        self.assertGreater(fits[1][0], 0.7)
        self.assertLess(fits[0][0], which.ALIKE)
        self.assertGreater(fits[1][0] - fits[0][0], which.CLEARLY)
        self.assertEqual((which.second_moves(fits), which.second_moves(fits[::-1])), (True, False))
        self.assertFalse(which.second_moves(judge(both(painted(cameras[0], q), painted(cameras[1], q)), q, answers)))  # bent alike
        self.assertFalse(which.second_moves([(0.3, 0.1), (0.9, 0.02)]))  # only a piece of an arm
        self.assertFalse(which.second_moves([(0.6, 0.1), (0.9, 0.1)]))  # both are bent like that
        found = {"camera": self.camera[None] + torch.tensor([0, 0, 0, 0, 9.0, 0, 0]), "zero": torch.zeros(1, 6), "gain": torch.ones(1), "lens": torch.zeros(1),
                 "paint": torch.zeros(1, solid.PAINTS, 3)}
        self.assertEqual(solid.agreement(model(), [self.truth[0]], q[None], found), [(0.0, 0.0)])  # beside the picture

    def test_a_clip_has_its_own_random_numbers(self):
        """What it gets does not depend on what was drawn before it, or beside it in another thread."""
        answers = []
        for seed, before in ((3, 0), (3, 1), (4, 0)):
            torch.manual_seed(before)
            answers.append(solid.align(model(), [self.truth[0]], self.q[:1], self.camera[None], steps=3, rays=64, seed=seed)["paint"])
        self.assertTrue(torch.equal(answers[0], answers[1]))
        self.assertFalse(torch.equal(answers[0], answers[2]))

    def test_an_arm_that_is_not_in_the_picture(self):
        away = self.camera + torch.tensor([0, 0, 0, 0, 3.0, 0, 0])
        found = solid.fitted(model(), [self.truth[0]], self.q[:1], away[None], steps=3, rays=64)[0]
        torch.testing.assert_close(found["camera"], away, atol=1e-5, rtol=0)
        self.assertFalse(bool(found["mask"].any()))
        scene = guide.scene(self.truth[0], self.act, away, torch.zeros(6), SIZE, found)
        video, marks = solid.render(model(), scene, scene["q"], scene["camera"])
        self.assertTrue(bool((video == video[:1]).all()))
        self.assertFalse(bool(marks.any()))

    def shaped(self) -> dict[str, torch.Tensor]:
        """What the model would find in the first picture, exactly."""
        colours = torch.tensor([(250, 40, 40), (40, 200, 40), (40, 60, 250), (240, 220, 30), (230, 40, 230), (30, 230, 230)]) / 255.0
        paint = torch.cat([colours, torch.full((2, 3), 0.2)])
        here = {"camera": self.camera, "zero": torch.zeros(6), "gain": torch.tensor(1.0), "lens": torch.tensor(0.0), "paint": paint}
        mask = solid.masks(model(), [self.truth[0]], self.q[:1], {k: v[None] for k, v in here.items()})[0]
        return {**here, "mask": torch.from_numpy(mask)}

    def test_the_arm_moves_as_in_the_truth(self):
        scene = guide.scene(self.truth[0], self.act, self.camera, torch.zeros(6), SIZE, self.shaped())
        video, marks = solid.render(model(), scene, scene["q"], scene["camera"])
        self.assertEqual((video.dtype, tuple(video.shape), tuple(marks.shape)), (torch.uint8, (17, *SIZE, 3), (17, *SIZE)))
        torch.testing.assert_close(video[0], torch.from_numpy(small(self.truth[0])))
        for t in (4, 10, 16):
            on, before = arm(self.camera, self.q[t]), arm(self.camera, self.q[0])
            wrong = np.abs(video[t].numpy() - small(self.truth[t]).astype(np.float32)).max(-1) > 60
            self.assertLess(float(wrong[on].mean()), 0.12, t)  # mostly its outline
            self.assertLess(float(wrong[~on & ~before].mean()), 0.005, t)  # what the arm had hidden is not known
        self.assertTrue(bool((marks[1:] == rough.MOVED).any() and (marks[1:] == rough.FILLED).any()))

    def test_an_arm_at_rest_keeps_the_picture(self):
        still = self.act[:1].expand(16, -1)
        self.truth[0] = painted(self.camera.double(), measured(still)[0])
        self.q = measured(still).float()
        scene = guide.scene(self.truth[0], still, self.camera, torch.zeros(6), SIZE, self.shaped())
        video, marks = solid.render(model(), scene, scene["q"], scene["camera"])
        self.assertTrue(bool((video == video[:1]).all()))
        self.assertEqual(set(marks[1:].unique().tolist()), {rough.KEPT, rough.MOVED})

    def test_in_a_changed_clip(self):
        """The rough video from a picture in other colours and from another view is the picture's own rough video, changed alike."""
        def draw(picture, shape):
            scene = guide.scene(picture, self.act, shape["camera"], torch.zeros(6), SIZE, shape)
            return solid.render(model(), scene, scene["q"], scene["camera"])[0].numpy()[[0, 4, 10, 16]].astype(np.int16)

        shape, change = self.shaped(), Change(hue=100.0, saturation=0.9, gains=(1.1, 0.95, 1.0), gamma=1.1, turn=5.0, zoom=1.25)
        plain = draw(self.truth[0], shape)
        want, made = change.frames(plain.astype(np.uint8)).astype(np.int16), draw(change.frames(self.truth[0][None])[0], change.shape(shape))
        moves = np.abs(want - want[:1]).max(-1) > 40
        self.assertGreater(moves[1:].mean(), 0.05)
        self.assertLess(float((np.abs(made - want).max(-1) > 60)[moves].mean()), 0.2)  # outlines, which the change of the finished video blurs
        self.assertLess(float((np.abs(made - want).max(-1) > 60)[~moves].mean()), 0.01)
        self.assertGreater(float((np.abs(plain - want).max(-1) > 60)[moves].mean()), 0.5)
        # a lens that bends keeps bending the same places
        focal, lens, x = self.camera[0].exp(), torch.tensor(0.2), torch.tensor([[0.1, -0.2, 0.9], [-0.3, 0.1, 0.7]])
        turn, new = body.rotation(torch.deg2rad(torch.tensor([0.0, 0.0, change.turn]))), change.shape({**shape, "lens": lens})
        after = solid.places(x @ turn.T, new["camera"][0].exp(), new["lens"])[0]
        torch.testing.assert_close(after, change.zoom * solid.places(x, focal, lens)[0] @ turn[:2, :2].T, atol=1e-4, rtol=0)

    def test_as_the_input_of_the_video_model(self):
        size = (64, 96)
        one = guide.scene(self.truth[0], self.act, self.camera, torch.zeros(6), size, self.shaped())
        scenes = guide.together([one, guide.nothing(size, solid=True)])

        def encode(videos):
            return F.avg_pool2d(videos.float().mean(-1), 16)[:, ::4][:, None].expand(-1, 48, -1, -1, -1)

        x = guide.numbers(scenes, encode, "cpu", solid=model())
        self.assertEqual((x.shape[0], x.shape[2]), (2, guide.NUMBERS))
        self.assertEqual(float(x[1].abs().max()), 0)
        self.assertGreater(float(x[0].abs().max()), 0)

    def test_what_the_generator_keeps_of_it(self):
        """The place that the model was brought to stands in the clip's record; a later run reads it there and gets the same scene.
        Another model is brought there anew."""
        size, picture = (64, 96), self.truth[0]
        record = {"camera": self.camera.tolist(), "zero": [0.0] * 6, "used": 9}
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "cameras.json"
            file.write_text(json.dumps({"a": record, "none": {**record, "used": 2}}))
            seer = guide.Cameras(None, file, "cpu", solid=model())
            with mock.patch.object(solid, "align", side_effect=lambda *a: solid_align(*a, steps=8, rays=256)):
                first = seer.scene("a", picture, self.act.numpy(), size)
            file.write_text(json.dumps(seer.found))
            other = model()
            other.sha256 = "of another file"
            with mock.patch.object(solid, "align", side_effect=AssertionError("looked for again")):
                later = guide.Cameras(None, file, "cpu", solid=model()).scene("a", picture, self.act.numpy(), size)
                with self.assertRaisesRegex(AssertionError, "looked for again"):
                    guide.Cameras(None, file, "cpu", solid=other).scene("a", picture, self.act.numpy(), size)
        self.assertGreater(seer.solid.seconds["found"], 0)
        for k in set(first) - {"more"}:
            self.assertTrue(torch.equal(first[k], later[k]), k)
        self.assertFalse(torch.equal(first["camera"], self.camera))
        both = guide.together([first, seer.scene("none", picture, self.act.numpy(), size)])
        self.assertEqual(both["known"].tolist(), [True, False])


class FitTest(unittest.TestCase):
    def shots(self) -> dict:
        """Two episodes with six frames of painted capsules on a table; the known cameras are a little wrong."""
        frames, q, cameras, backs = [], [], [], []
        for e, azimuth in enumerate((40, 75)):
            camera = camera_above(azimuth)
            for t in (0, 3, 6, 9, 12, 15):
                q.append(measured(commands(60 - 100 * e))[t])
                frames.append(solid_fit.pack(small(painted(camera, q[-1]))))
            away = camera.clone()
            away[5] += 5  # nothing but the table
            backs.append(solid_fit.pack(small(painted(away, q[-1]))))
            cameras.append(camera + torch.tensor([0.0, 0.004, -0.004, 0.004, 0.002, 0, 0]))
        (fb, fa), (bb, ba) = solid_fit.flat(frames), solid_fit.flat(backs)
        return {"robot": np.array([3, 3]), "of": np.repeat([0, 1], 6), "q": torch.stack(q).numpy(), "camera": torch.stack(cameras).numpy(),
                "frame_bytes": fb, "frame_at": fa, "back_bytes": bb, "back_at": ba}

    def test_fit_and_file(self):
        said = []
        made, log = solid_fit.fit(self.shots(), 40, 1024, voxels=(0.008,), say=lambda x, **k: said.append(json.loads(x)))
        mean = lambda k, part: float(np.mean([x[k] for x in part]))
        self.assertLess(mean("error", log[-8:]), 0.55 * mean("nothing", log))
        self.assertLess(mean("arm", log[-8:]), 0.8 * mean("arm", log[:3]))
        self.assertEqual([x["step"] for x in said], [0, 39])
        self.assertEqual((made.voxel, tuple(made.solid.grids[0].shape[2:])), (0.008, tuple(solid.corners(0, 0.008).shape[:3])))
        with tempfile.TemporaryDirectory() as tmp:
            sha = solid_fit.save(made, Path(tmp) / "solid.npz")
            again = solid.load(Path(tmp) / "solid.npz", "cpu")
        self.assertEqual((len(sha), again.sha256), (64, sha))
        for a, b in zip(made.solid.grids, again.grids):
            torch.testing.assert_close(solid_fit.evened(a.detach()), b, atol=0.02, rtol=0.002)

    def test_robots_for_the_tests_are_not_learned(self):
        plan = {"names": np.array(["u/known", "u/kept"])}
        with mock.patch.object(solid_fit.wdata, "load_split", lambda name: {"val_datasets": ["u/kept"]}):
            with self.assertRaisesRegex(SystemExit, "1 robots that are kept for the tests, u/kept"):
                solid_fit.collect(plan, Path("data"), Path("shots.npz"), 1, 1, 1)

    def test_noise_from_cube_to_cube_goes(self):
        """The step at a surface stays, and what is seen inside does not take on the colour of the empty cubes beside it."""
        rng, grid = torch.Generator().manual_seed(0), torch.zeros(1, 3, 20, 20, 20)
        grid[:, 0], grid[:, 0, :, :, 10:] = -8, 4
        grid[:, 2] = torch.where(grid[:, 0] > 0, 0.5, -1.0)
        loud = grid + 0.5 * torch.randn(grid.shape, generator=rng)
        even, inside = solid_fit.evened(loud), (..., slice(2, -2), slice(2, -2), slice(12, -2))
        self.assertLess(float((even - grid)[:, 0][inside].std()), 0.15)
        self.assertLess(float((even - grid)[:, 2][inside].std()), 0.08)
        self.assertGreater(float((even[..., 11] - even[..., 8])[:, 0].min()), 6)
        self.assertGreater(float(even[:, 2, :, :, 10].mean()), 0.4)
        flat = torch.full((1, 3, 6, 6, 6), 0.7)
        torch.testing.assert_close(solid_fit.evened(flat), flat)

    def test_the_picture_behind_the_arm(self):
        """What was free in at least two frames is known; the rest comes from around it."""
        frames, hidden = np.full((5, *SIZE, 3), 90, np.uint8), np.zeros((5, *SIZE), bool)
        for t in range(5):
            hidden[t, 60:100, 40 * t : 40 * t + 60] = True
        hidden[:, 150:170, 100:130] = True
        frames[hidden] = 250
        back = solid_fit.without_arm(frames, hidden)
        self.assertLess(int(np.abs(back.astype(int) - 90).max()), 3)


if __name__ == "__main__":
    unittest.main()
