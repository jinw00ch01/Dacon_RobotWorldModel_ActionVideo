"""Training clips in other colours and from another camera, and noise levels up to a given one (CPU, no data)."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
from PIL import Image

from tests.test_arm import camera_above, commands, painted
from tools.data_index import make_changed_windows
from wmgen.arm import body, rough
from wmgen.c3 import weights as wt
from wmgen.c3.vary import Change, Vary
from wmgen.video_io import read_mp4, write_mp4


def outline(camera: torch.Tensor, q: torch.Tensor, h: int, w: int) -> np.ndarray:
    a, b = (body.to_camera(camera, x)[None] for x in body.capsules(q))
    return (rough.surface(rough.View(camera, h, w).rays(), a, b, body.RADIUS.double())[1] < 0).reshape(h, w).numpy()


class VaryTest(unittest.TestCase):
    def test_the_camera_sees_what_the_picture_shows(self):
        """The arm of a turned and enlarged picture lies where the changed camera has it, also in a picture that is not 4 to 3."""
        camera, q = camera_above(), commands()[7]
        for (h, w), change in (((480, 640), Change(turn=7.0, zoom=1.3)), ((720, 1280), Change(turn=-5.0, zoom=1.2)), ((480, 640), Change())):
            shown = np.repeat(outline(camera, q, h, w)[..., None], 3, -1).astype(np.uint8) * 255
            made, want = change.frames(shown[None])[0, ..., 0] > 127, outline(change.camera(camera), q, h, w)
            self.assertGreater((made & want).sum() / (made | want).sum(), 0.985)
            if change.zoom != 1:  # and it is another place than before
                self.assertLess((made & (shown[..., 0] > 0)).sum() / (made | (shown[..., 0] > 0)).sum(), 0.9)

    def test_no_empty_corners(self):
        for i in range(200):
            change = Change.draw(np.random.default_rng(i))
            back = np.linalg.inv(change._view(480, 640))
            corners = back @ np.array([[0, 639, 0, 639], [0, 0, 479, 479], [1, 1, 1, 1.0]])
            self.assertTrue((corners[0] > -1).all() and (corners[0] < 640).all() and (corners[1] > -1).all() and (corners[1] < 480).all(), change)

    def test_colours(self):
        picture = painted(camera_above(), commands()[0])[None]
        self.assertTrue(np.array_equal(Change().frames(picture), picture))
        grey = np.full((1, 8, 8, 3), 120, np.uint8)
        self.assertLessEqual(int(np.abs(Change(hue=77.0, saturation=1.5).frames(grey).astype(int) - 120).max()), 1)
        red = np.zeros((1, 8, 8, 3), np.uint8)
        red[..., 0], red[..., 1:] = 180, 60
        turned = Change(hue=120.0).frames(red)[0, 0, 0].astype(int)
        self.assertEqual(int(turned.argmax()), 1)  # green
        self.assertLess(abs(int(turned @ [213, 715, 72]) - int(red[0, 0, 0].astype(int) @ [213, 715, 72])), 6000)  # as bright as before
        self.assertGreater(int(Change(gains=(1.2, 1.2, 1.2)).frames(grey)[0, 0, 0, 0]), 140)

    def test_every_clip_has_its_own_change(self):
        vary, again = Vary(0.5, 0), Vary(0.5, 0)
        drawn = [vary(i) for i in range(400)]
        self.assertEqual(drawn, [again(i) for i in range(400)])
        self.assertTrue(170 < sum(c is not None for c in drawn) < 230)
        self.assertEqual(len({c.zoom for c in drawn if c is not None}), sum(c is not None for c in drawn))
        self.assertNotEqual(drawn, [Vary(0.5, 1)(i) for i in range(400)])


class ChangedWindowsTest(unittest.TestCase):
    def test_picture_and_video_change_alike_and_the_commands_stay(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new, rng = Path(tmp) / "old", Path(tmp) / "new", np.random.default_rng(0)
            (old / "actions").mkdir(parents=True), (old / "images").mkdir()
            for name in ("seen_0", "seen_1"):
                video = np.repeat(np.repeat(rng.integers(0, 255, (16, 6, 8, 3), np.uint8), 16, 1), 16, 2)
                write_mp4(video, old / "gt_videos" / f"{name}.mp4")
                Image.fromarray(video[0]).save(old / "images" / f"{name}.png")
                np.save(old / "actions" / f"{name}.npy", rng.normal(size=(16, 6)))
            pd.DataFrame({"sample_id": ["seen_0", "seen_1"], "start_frame": [3, 9]}).to_csv(old / "windows.csv", index=False)
            with mock.patch("sys.argv", ["x", "--set", str(old), "--out", str(new)]), mock.patch("builtins.print"):
                make_changed_windows.main()
            table = pd.read_csv(new / "windows.csv")
            self.assertEqual(table["start_frame"].tolist(), [3, 9])
            self.assertTrue(table["hue"].between(45, 315).all() and table["hue"].nunique() == 2 and (table["zoom"] >= 1).all())
            for place, name in enumerate(table["sample_id"]):
                video, picture = read_mp4(new / "gt_videos" / f"{name}.mp4"), np.asarray(Image.open(new / "images" / f"{name}.png")).astype(int)
                self.assertEqual(video.shape, (16, 96, 128, 3))
                self.assertLess(np.abs(video[0] - picture).mean(), 3)
                self.assertGreater(np.abs(np.asarray(Image.open(old / "images" / f"{name}.png")) - picture).mean(), 20)
                np.testing.assert_array_equal(np.load(new / "actions" / f"{name}.npy"), np.load(old / "actions" / f"{name}.npy"))
                self.assertEqual(round(make_changed_windows.change_of(place).hue, 4), table["hue"][place])


class NoiseLevelTest(unittest.TestCase):
    def test_only_the_levels_up_to_a_given_one(self):
        """They come as often as before among themselves, and those of the sampler are its own."""
        draw = lambda below, **kw: wt.sample_sigma(200_000, "cpu", 5.0, generator=torch.Generator().manual_seed(0), below=below, **kw)
        kept, part = draw(1.0), draw(0.85)
        kept = kept[kept <= 0.85]
        self.assertLessEqual(part.max().item(), 0.85 + 1e-6)
        for q in (0.1, 0.5, 0.9):
            self.assertAlmostEqual(part.quantile(q).item(), kept.quantile(q).item(), delta=0.005)
        grid = wt.make_scheduler(30, 5.0).sigmas[:-1].float()
        self.assertEqual(sorted(set(draw(0.85, grid_prob=1.0, grid=grid).tolist())), sorted(grid[grid <= 0.85].tolist()))


if __name__ == "__main__":
    unittest.main()
