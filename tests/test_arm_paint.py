"""The network that draws the arm of rough videos (wmgen.arm.paint) on painted pictures (CPU, no data, no downloads)."""
import hashlib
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
import torch.nn.functional as F
import torchvision

from tests.test_arm import camera_above, commands, painted
from wmgen.arm import body, cameras, gen, paint, rough
from wmgen.c3 import guide
from wmgen.c3.pose import FINGERS, measured
from wmgen.video_io import read_mp4, write_mp4

SIZE = (64, 80)


class InputsTest(unittest.TestCase):
    def test_places_belong_to_the_parts_at_every_time(self):
        """Put back from the part's axes into the robot's, the place that a pixel is said to show lies behind that pixel."""
        camera, q = camera_above().float(), measured(commands()).float()
        seen = paint.maps(q, camera, *SIZE)
        self.assertEqual(tuple(seen.shape), (17, paint.MAPS, *SIZE))
        parts, place = seen[:, : body.PARTS], seen[:, body.PARTS + 1 : body.PARTS + 4] / 8
        self.assertLessEqual(float(parts.sum(1).max()), 1)
        turn, origin = body.parts(q)
        for t in (0, 9, 16):
            for part in range(body.PARTS):
                rows, cols = (parts[t, part] == 1).nonzero(as_tuple=True)
                if len(rows):
                    x = place[t, :, rows, cols].T @ turn[t, part].T + origin[t, part]
                    u, _ = body.project(camera, x)
                    where = torch.stack([(cols + 0.5) / SIZE[1] - 0.5, ((rows + 0.5) / SIZE[0] - 0.5) * body.ASPECT], -1)
                    self.assertLess(float((u - where).abs().max()), 1e-3, (t, part))
        self.assertGreater(int((parts[16] == 1).sum()), 150)

    def test_the_gripper_carries_what_is_near_it(self):
        camera, q = camera_above().float(), measured(commands()).float()
        turn, origin = body.parts(q)
        middle, _ = body.project(camera, origin[:, paint.GRIPPER] + turn[:, paint.GRIPPER, :, 2] * FINGERS / 2)
        cols, rows = ((middle[:, 0] + 0.5) * 320).long(), ((middle[:, 1] / body.ASPECT + 0.5) * 256).long()
        self.assertGreater(int((cols[16] - cols[0]).abs() + (rows[16] - rows[0]).abs()), 40)
        picture = np.full((256, 320, 3), 90, np.uint8)
        cv2.circle(picture, (int(cols[0]), int(rows[0])), 6, (255, 0, 0), -1)
        moved = paint.carried(torch.from_numpy(picture), q, camera)
        colours, there = (moved[:, :3] + 1) / 2 * 255, moved[:, 3]
        self.assertTrue(bool(((colours[0] - torch.from_numpy(picture).permute(2, 0, 1)).abs() < 1.5)[:, there[0] > 0].all()))
        for t in (0, 8, 16):
            self.assertEqual(float(there[t, rows[t], cols[t]]), 1)
            self.assertLess(float((colours[t, :, rows[t], cols[t]] - torch.tensor([255.0, 0, 0])).abs().max()), 3)

    def test_the_table_under_the_arm(self):
        """Straight below the middle of the gripper, however high it is, and not far beside the arm."""
        camera, q = camera_above().float(), measured(commands()).float()
        x = body.points(q)
        middle = (x["body"] + x["tip"]) / 2
        foot = middle * torch.tensor([1.0, 1, 0])
        for place, under in ((foot, 1.0), (foot + torch.tensor([0.3, 0.3, 0]), 0.0)):
            u, _ = body.project(camera, place)
            for t in (0, 16):
                ray = torch.tensor([[u[t, 0], u[t, 1], 0]]) / camera[0].exp() + torch.tensor([[0.0, 0, 1]])
                found = paint.below(q, camera, ray)[t, 0]
                self.assertAlmostEqual(float(found[0]), under, delta=0.05)
                self.assertAlmostEqual(float(found[1]), under * float(middle[t, 2]) / 0.2, delta=0.05)

    def test_other_colours(self):
        """All pictures of a clip change in the same way, so that a rough video of changed pictures is the changed rough video."""
        x = torch.from_numpy(np.random.default_rng(0).integers(0, 256, (6, 5, 3), dtype=np.uint8))
        a, b = paint.recoloured([x, x[:2]], np.random.default_rng(1))
        self.assertEqual((a.dtype, tuple(a.shape)), (torch.uint8, (6, 5, 3)))
        torch.testing.assert_close(a[:2], b)
        self.assertGreater(float((a.float() - x.float()).abs().mean()), 5)

    def test_inputs(self):
        camera, act = camera_above(), commands()
        picture = painted(camera, measured(act)[0])
        scene = guide.scene(picture, act, camera, torch.zeros(6), SIZE)
        x, arm = paint.inputs(scene, [0, 7, 16])
        self.assertEqual((tuple(x.shape), tuple(arm.shape)), ((3, paint.INPUTS, *SIZE), (3, 1, *SIZE)))
        video, marks = rough.render(scene, scene["q"][[0, 7, 16]], scene["camera"])
        np.testing.assert_allclose(((x[:, :3] + 1) * 127.5).permute(0, 2, 3, 1).numpy(), video.numpy(), atol=1e-3)
        np.testing.assert_array_equal(arm[:, 0].bool().numpy(), (marks != rough.KEPT).numpy())
        self.assertEqual((int(arm[0].sum()), bool(torch.isfinite(x).all())), (0, True))
        self.assertTrue(bool((x[0, -body.PARTS :] == x[2, -body.PARTS :]).all()))  # where the parts were in the first picture


    def test_for_a_model_that_takes_rough_videos(self):
        """The numbers of a scene with the frames that the network draws: other latents, the same hints, the given picture as it is."""
        size, camera, act = (64, 96), camera_above(), commands()
        scenes = guide.together([guide.scene(painted(camera, measured(act)[0]), act, camera, torch.zeros(6), size), guide.nothing(size)])

        def encode(videos):
            means = F.avg_pool2d(videos.float().mean(-1), 16)[:, ::4]  # (B, 5, 4, 6)
            return means[:, None].expand(-1, 48, -1, -1, -1)

        net = paint.Painter((16, 32, 64, 64, 64))
        with torch.no_grad():
            net.end.bias[:3] = 1.0  # brighter wherever it draws
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(SystemExit, "paint.pt does not exist"):
                guide.drawer(Path(tmp), "cpu")
            torch.save({"net": net.state_dict(), "widths": net.widths, "step": 1, "steps": 1}, Path(tmp) / "paint.pt")
            better, name = guide.drawer(Path(tmp), "cpu")
            self.assertEqual(guide.drawer(Path(tmp), "cpu", name)[1], name)
            with self.assertRaisesRegex(SystemExit, "another network"):
                guide.drawer(Path(tmp), "cpu", "0" * 64)
        plain, drawn = guide.numbers(scenes, encode, "cpu"), guide.numbers(scenes, encode, "cpu", better)
        self.assertEqual(float(drawn[1].abs().max()), 0)  # no camera
        torch.testing.assert_close(drawn[0, :, guide.LATENTS :], plain[0, :, guide.LATENTS :])
        first = 2 * 3  # tokens of the given picture
        self.assertEqual(float(drawn[0, :first, : guide.LATENTS].abs().max()), 0)
        self.assertGreater(float((drawn - plain)[0, first:, : guide.LATENTS].min()), 2)
        one = {k: v[0] for k, v in scenes.items()}
        video, marks = rough.render(one, one["q"], one["camera"])
        self.assertTrue(bool((better(one, video, marks)[0] == video[0]).all()))


class NetworkTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.net = paint.Painter((16, 32, 64, 64, 64)).eval()
        self.x, self.times = torch.rand(6, paint.INPUTS, *SIZE) * 1.8 - 0.9, torch.tensor([0.0, 5, 16] * 2)

    def test_a_new_network_changes_nothing(self):
        with torch.no_grad():
            colour, share = self.net(self.x, self.times, 2)
        self.assertEqual((tuple(colour.shape), tuple(share.shape)), ((6, 3, *SIZE), (6, 1, *SIZE)))
        self.assertLess(float((colour - (self.x[:, :3] + 1) / 2).abs().max()), 1e-3)

    def test_who_sees_whom(self):
        """The frames of a clip see each other, above all the first one, and nothing of the other clip."""
        with torch.no_grad():
            for p in self.net.parameters():
                p.add_(torch.randn_like(p) * 0.05)
            before = self.net(self.x, self.times, 2)[0]
            alone = self.net(self.x[:3], self.times[:3], 1)[0]
            other = self.x.clone()
            other[3] = -other[3]
            after = self.net(other, self.times, 2)[0]
        torch.testing.assert_close(before[:3], alone, atol=1e-4, rtol=0)
        torch.testing.assert_close(before[:3], after[:3], atol=1e-4, rtol=0)
        self.assertGreater(float((before[5] - after[5]).abs().max()), 1e-3)

    def test_true_frames_are_laid_on_the_drawn_ones(self):
        rng = np.random.default_rng(0)
        big = torch.from_numpy(cv2.GaussianBlur(rng.random((96, 112, 3)).astype(np.float32), (0, 0), 3)).permute(2, 0, 1)[None]
        big = (big - big.min()) / (big.max() - big.min())
        drawn, true = big[..., 16:80, 16:96], big[..., 18:82, 12:92]  # shows the same 4 pixels further right and 2 further up
        self.assertLess(float((paint.aligned(true, drawn) - drawn).abs()[..., 8:-8, 8:-8].mean()), 0.15 * float((true - drawn).abs().mean()))
        torch.testing.assert_close(paint.aligned(drawn, drawn), drawn, atol=1e-5, rtol=0)


class TrainingTest(unittest.TestCase):
    def test_training_and_use(self):
        """Some steps on painted videos, going on from the saved state, then the videos of the generator."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root, camera, plain = Path(tmp), camera_above(), torchvision.models.resnet18
            act = torch.cat([commands(), commands()[-1:].repeat(16, 1)])
            film = [painted(camera, x, 240, 320) for x in torch.cat([measured(act[:16]), act[16:]])[:32]]
            (root / "data" / "videos").mkdir(parents=True)
            for e in (0, 1, 2):
                write_mp4(np.stack(film), root / "data" / "videos" / f"episode_{e:06d}.mp4")
                pd.DataFrame({"action": list(act.numpy().astype(np.float32))}).to_parquet(root / "data" / f"{e}.parquet")
            episode = np.array([0, 1] * 6 + [2, 2])  # the last one comes too late to be trained on
            plan = {"names": np.array(["u/d0", "u/d1"]), "dataset": episode % 2, "episode": episode, "start": np.zeros(14, int),
                    "video": np.array([f"videos/episode_{e:06d}.mp4" for e in (0, 1, 2)]), "parquet": np.array([f"{e}.parquet" for e in (0, 1, 2)])}
            np.savez(root / "plan.npz", **plan)
            np.savez(root / "cameras.npz", names=["u/d0"], dataset=[0, 0], episode=[0, 2], camera=[camera.numpy()] * 2, zero=[[0.0] * 6] * 2, share=[0.9] * 2)
            clips = root / "clips"
            for sub in ("images", "actions", "gt_videos"):
                (clips / sub).mkdir(parents=True)
            cv2.imwrite(str(clips / "images" / "one.png"), film[0][:, :, ::-1])
            np.save(clips / "actions" / "one.npy", act[:16].numpy().astype(np.float32))
            write_mp4(np.stack(film[:16]), clips / "gt_videos" / "one.mp4")
            found = {"camera": camera.tolist(), "zero": [0.0] * 6, "cost": 1.0, "motion": 1.0, "place": 0.0, "used": 9}
            (root / "found.json").write_text(json.dumps({"one": found}))
            table = cameras.load_table
            for m in (mock.patch.object(paint, "SIZE", SIZE), mock.patch.object(cameras, "load_table", lambda: table(root / "cameras.npz")),
                      mock.patch.object(torchvision.models, "resnet18", lambda weights: plain(weights=None))):
                m.start()
                self.addCleanup(m.stop)
            scenes = paint.Scenes(plan, None, SIZE)
            self.assertEqual((paint.usable(plan, scenes, 0, 9), paint.usable(plan, scenes, 9, 9, frozenset([0]))), ([0, 2, 4, 6, 8, 10, 12, 13], [12, 13]))
            argv = ["paint", "--plan", str(root / "plan.npz"), "--out", str(root / "run"), "--train-root", str(root / "data"), "--check-root", str(clips),
                    "--check-cameras", str(root / "found.json"), "--batch", "1", "--frames", "2", "--workers", "0", "--check-every", "2", "--warmup", "1",
                    "--widths", "16", "32", "64", "64", "64", "--device", "cpu", "--lr", "1e-2", "--save-minutes", "0", "--clips", "5"]
            (root / "run").mkdir()
            (root / "run" / "STOP").touch()
            with mock.patch.object(sys, "argv", argv), self.assertRaisesRegex(SystemExit, "stopped at step 1"):
                paint.main()
            (root / "run" / "STOP").unlink()
            with self.assertRaisesRegex(SystemExit, "1 of 5 steps"):
                paint.load(root / "run" / "paint.pt", "cpu")
            with mock.patch.object(sys, "argv", [*argv, "--seed", "1"]), self.assertRaisesRegex(SystemExit, r"other settings.*'seed': \(0, 1\)"):
                paint.main()
            with mock.patch.object(sys, "argv", argv):
                paint.main()
            log = [json.loads(line) for line in (root / "run" / "log.jsonl").read_text().splitlines()]
            self.assertEqual([(r["from_step"], r["clips"]) for r in log if "from_step" in r], [(0, 5), (1, 5)])  # u/d1 has no camera
            self.assertEqual(log[-1]["step"], 5)
            self.assertEqual(sorted(log[-1]["check"]), ["holdout", "known"])
            for one in log[-1]["check"].values():
                self.assertNotEqual(one["drawn pixels"], one["rough pixels"])

            argv = ["gen", "--adapter", str(root / "finder.pt"), "--eval-root", str(clips), "--out", str(root / "made" / "videos"), "--fallback", "none",
                    "--cameras", str(root / "found.json"), "--workers", "1", "--device", "cpu", "--drawer", "p1"]
            with mock.patch.object(gen, "DRAWERS", {"p1": root / "run" / "paint.pt"}), mock.patch.object(sys, "argv", argv):
                gen.main()
                drawn, before = (read_mp4(root / "made" / d / "one.mp4").astype(int) for d in ("videos", "rough"))
                self.assertEqual(drawn.shape, before.shape)
                self.assertLess(np.abs(drawn[0] - film[0]).mean(), 3)
                self.assertGreater(np.abs(drawn[15] - before[15]).mean(), 0.2)
                calls = []
                argv[argv.index("--out") + 1] = str(root / "again" / "videos")
                with mock.patch.object(sys, "argv", [*argv, "--repaint", "0.9", "--painter", "n1"]), mock.patch.object(gen, "run", lambda *a: calls.append(a)):
                    gen.main()
            self.assertEqual(calls[0][calls[0].index("--rough") + 1], str(root / "again" / "better"))
            self.assertTrue((root / "again" / "better" / "one.mp4").exists())
            stats, network = json.loads((root / "again" / "gen_stats.json").read_text()), (root / "run" / "paint.pt")
            self.assertEqual((Path(stats["drawer"]), stats["drawer_sha256"]), (network, hashlib.sha256(network.read_bytes()).hexdigest()))


if __name__ == "__main__":
    unittest.main()
