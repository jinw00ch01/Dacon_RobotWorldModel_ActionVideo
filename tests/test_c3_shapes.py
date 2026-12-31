"""Where the solid model lies in the clips of a training, worked out beforehand (CPU, painted arms)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from tests.test_arm import camera_above, commands, painted
from tests.test_arm_solid import model
from wmgen.arm import cameras, shown
from wmgen.c3 import guide, shapes
from wmgen.c3.pose import Corrections, measured
from wmgen.c3.vary import Change


def save_solid(path: Path) -> None:
    made = model()
    np.savez(path, dark=made.dark.numpy(), **{f"part{p}": g.detach().numpy().astype(np.float16) for p, g in enumerate(made.grids)})


class ShapesTest(unittest.TestCase):
    def setUp(self):
        """Two episodes of one robot; only the first has a camera that is known."""
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.root, self.camera, self.pictures = Path(tmp.name), camera_above().double(), {}
        for e in range(2):
            act = torch.cat([commands(), commands().flip(0)]).float()  # (32, 6)
            for s in range(3):
                self.pictures[f"e{e}.mp4", s] = painted(self.camera, measured(act[s : s + 16].double())[0])
            pd.DataFrame({"action": list(act.numpy())}).to_parquet(self.root / f"e{e}.parquet")
        n = 6
        self.plan = {"video": np.array(["episode_000000.mp4", "episode_000001.mp4"]), "parquet": np.array(["e0.parquet", "e1.parquet"]),
                     "episode": np.array([0, 1, 0, 0, 1, 0], np.int32), "start": np.array([0, 0, 2, 1, 2, 0], np.int32), "dataset": np.zeros(n, np.int32),
                     "names": np.array(["u/d"])}
        np.savez(self.root / "plan.npz", **self.plan)
        save_solid(self.root / "solid.npz")
        torch.save(shown.Shown().state_dict(), self.root / "joints.pt")
        table = {("u/d", 0): {"camera": self.camera, "zero": torch.zeros(6, dtype=torch.float64), "share": 0.9}}
        frames = lambda path, at: self.pictures[f"e{int(path.stem[-1])}.mp4", at[0]][None]
        for m in (mock.patch.object(cameras, "load_table", lambda: table), mock.patch.object(shapes.wdata, "decode_frames", frames),
                  mock.patch.object(shapes, "PIECE", 2)):
            m.start()
            self.addCleanup(m.stop)

    def run_it(self, out: str, first: int, last: int, *extra: str) -> None:
        argv = ["shapes", "--plan", str(self.root / "plan.npz"), "--solid", str(self.root / "solid.npz"), "--joints", str(self.root / "joints.pt"),
                "--root", str(self.root), "--first", str(first), "--last", str(last), "--out", str(self.root / out), "--steps", "12", "--rays", "256",
                "--threads", "2", *extra]
        with mock.patch.object(sys, "argv", argv):
            shapes.main()

    def test_answers_and_what_the_training_makes_of_them(self):
        self.run_it("shapes", 1, 5)
        folder = self.root / "shapes"
        self.assertEqual(sorted(p.name for p in folder.glob("*.npz")), ["000001.npz", "000003.npz"])
        made = json.loads((folder / "made.json").read_text())
        known = shapes.Shapes([folder], self.plan, made["solid"], made["joints"])
        self.assertEqual(known.missing(range(6)), [0, 1, 4, 5])  # not asked for, or without a camera
        with self.assertRaisesRegex(SystemExit, "another model"):
            shapes.Shapes([folder], self.plan, made["solid"], "")

        net, corrected = shown.load(self.root / "joints.pt"), Corrections(self.plan["names"], True, True)
        plain, own = (guide.Scenes(self.plan, corrected, (64, 96), 0, joints=net, shapes=s) for s in (None, known))
        for clip in (2, 3):
            s = int(self.plan["start"][clip])
            act = torch.cat([commands(), commands().flip(0)]).float()[s : s + 16]
            picture = self.pictures["e0.mp4", s]
            one, before = own(clip, picture, act), plain(clip, picture, act)
            self.assertEqual({"lens", "paint"}, set(one) - set(before))
            # the arm lies better in the picture than the camera with its errors says, and the mask is the arm. Clip 2 has one of the
            # cameras that have nothing to do with the arm (cameras.WRONG), and nothing near it to be brought onto.
            shape = known(clip)
            if clip != 2:
                self.assertLess(float(shape["error"][1]), float(shape["error"][0]))
            self.assertEqual((tuple(shape["mask"].shape), shape["mask"].dtype), ((240, 320), torch.bool))
            self.assertTrue(1000 < int(shape["mask"].sum()) < 30000)
            q = net(act.double())
            torch.testing.assert_close(one["q"][:, :5], (q[:, :5] + shape["zero"][:5]).float())
            torch.testing.assert_close(one["q"][:, 5], ((q[:, 5] + shape["zero"][5]) * shape["gain"]).float())
            torch.testing.assert_close(one["camera"], shape["camera"])
        self.assertFalse(bool(own(1, picture, act)["known"]))
        both = guide.together([own(2, self.pictures["e0.mp4", 2], act), own(1, picture, act)])
        self.assertEqual(both["known"].tolist(), [True, False])
        # in a changed clip the arm lies where the change takes it
        change = Change(hue=60.0, turn=4.0, zoom=1.2)
        moved = own(3, change.frames(picture[None])[0], act, change=change)
        torch.testing.assert_close(moved["camera"], change.camera(one["camera"]).float())
        torch.testing.assert_close(moved["q"], one["q"])
        self.assertGreater(float((moved["paint"] - one["paint"]).abs().max()), 0.05)

    def test_goes_on_and_knows_what_others_have_found(self):
        self.run_it("shapes", 0, 4)
        folder = self.root / "shapes"
        first = (folder / "000000.npz").read_bytes()
        (folder / "000002.npz").unlink()  # as if it had been stopped
        with mock.patch.object(shapes, "one", side_effect=shapes.one) as asked:
            self.run_it("shapes", 0, 4)
        self.assertEqual(sorted(c.args[0] for c in asked.call_args_list), [2, 3])
        self.assertEqual((folder / "000000.npz").read_bytes(), first)
        with self.assertRaisesRegex(SystemExit, "other files or settings"):
            self.run_it("shapes", 0, 4, "--seed", "1")
        # another order with the same clips and a new one: clip 5 is clip 0 again
        with mock.patch.object(shapes, "one", side_effect=shapes.one) as asked:
            self.run_it("more", 0, 6, "--known", str(folder))
        self.assertEqual(sorted(c.args[0] for c in asked.call_args_list), [1, 4])  # those without a camera are asked again, in vain
        made = json.loads((folder / "made.json").read_text())
        both = shapes.Shapes([folder, self.root / "more"], self.plan, made["solid"], made["joints"])
        self.assertEqual(both.missing(range(6)), [1, 4])
        self.assertTrue(torch.equal(both(0)["camera"], both(5)["camera"]))

    def test_many_clips_at_once(self):
        self.run_it("one", 0, 6)
        with mock.patch.object(shapes, "PIECE", 6):
            self.run_it("many", 0, 6, "--batch", "4")
        made = [json.loads((self.root / d / "made.json").read_text()) for d in ("one", "many")]
        self.assertEqual(made[1], {**made[0], "batch": 4})
        one, many = (shapes.Shapes([self.root / d], self.plan, made[0]["solid"], made[0]["joints"]) for d in ("one", "many"))
        self.assertEqual(many.missing(range(6)), [1, 4])
        for clip in (0, 3, 5):
            a, b = one(clip), many(clip)
            self.assertLess(float(b["error"][1]), float(b["error"][0]))
            self.assertLess(float((a["camera"] - b["camera"]).abs().max()), 0.05)
            both, either = (a["mask"] & b["mask"]).sum(), (a["mask"] | b["mask"]).sum()
            self.assertGreater(float(both / either), 0.85)


if __name__ == "__main__":
    unittest.main()
