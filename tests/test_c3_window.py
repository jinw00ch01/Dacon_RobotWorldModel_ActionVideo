"""wmgen.c3.window: pieces of large pictures for a training."""
import unittest
import unittest.mock

import torch

from wmgen.c3 import guide
from wmgen.c3 import window as wd


class WindowTest(unittest.TestCase):
    def clips(self, n: int) -> torch.Tensor:
        """n equal clips of 480x640 in which a square moves inside the tokens of rows 9, 10 and columns 14 to 16."""
        x = torch.full((17, 480, 640, 3), 100, dtype=torch.uint8)
        for t in range(1, 17):
            x[t, 300:340, 450 + 4 * t : 490 + 4 * t] = 200
        return x.expand(n, -1, -1, -1, -1)

    def test_movement(self):
        m = wd.movement(self.clips(1)[0])
        self.assertEqual(m.shape, (15, 20))
        rows, columns = m.nonzero().unbind(1)
        self.assertEqual((int(rows.min()), int(rows.max()), int(columns.min()), int(columns.max())), (9, 10, 14, 17))
        weaker = self.clips(1)[0].float()
        weaker = wd.movement((100 + (weaker - 100) * 0.4).byte())  # 40 instead of 100 grey levels, as a shadow
        self.assertLess(float(weaker.sum()), 0.3 * float(m.sum()))
        self.assertEqual(float(wd.movement((100 + (self.clips(1)[0].float() - 100) * 0.15).byte()).sum()), 0)

    def test_pieces_show_what_moves(self):
        rng = torch.Generator().manual_seed(0)
        x = self.clips(400)
        moving = wd.movement(x[0])
        with unittest.mock.patch.object(wd, "movement", lambda f: moving):  # equal clips
            corner = wd.corners(x, (256, 320), rng)
        self.assertEqual(corner.shape, (400, 2))
        self.assertTrue(((corner >= 0) & (corner <= torch.tensor([7, 10]))).all())
        inside = torch.stack([moving[t : t + 8, l : l + 10].sum() > 0 for t, l in corner.tolist()])
        self.assertGreater(float(inside.float().mean()), 0.9)
        self.assertGreater(len({tuple(c) for c in corner.tolist()}), 20)  # not always the same place in the piece
        still = wd.corners(torch.zeros(400, 17, 64, 96, 3, dtype=torch.uint8), (32, 64), rng)  # nothing moves: anywhere
        self.assertEqual({tuple(c) for c in still.tolist()}, {(r, c) for r in range(2) for c in range(2)})
        self.assertEqual(wd.corners(x[:1], (480, 640), rng).tolist(), [[0, 0]])

    def test_cut(self):
        x = torch.arange(2 * 96 * 128).view(2, 96, 128, 1)
        self.assertTrue(torch.equal(wd.cut(x, torch.tensor([1, 2]), (32, 64)), x[:, 32:64, 64:128]))
        small = torch.arange(2 * 6 * 8).view(2, 6, 8, 1)  # two places per token
        self.assertTrue(torch.equal(wd.cut(small, torch.tensor([1, 2]), (32, 64), 2), small[:, 2:4, 4:8]))

    def test_numbers_of_a_piece_are_those_of_the_whole(self):
        """With an "encoder" that only sees its own place, the rough video of a piece gives the numbers that the whole one has there."""
        import numpy as np

        size, piece = (96, 128), (64, 64)
        rng = np.random.default_rng(0)
        picture = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
        camera = torch.tensor([-0.105, 1.74, 0.95, -0.6, -0.05, 0.02, 0.8]).double()
        commands = torch.from_numpy(np.cumsum(rng.normal(size=(16, 6)) * 3, axis=0))
        scenes = guide.together([guide.scene(picture, commands, camera, torch.zeros(6), size), guide.nothing(size)])

        def encode(videos):  # (B, T, H, W, 3) -> (B, 48, 1 + (T - 1) / 4, H / 16, W / 16)
            x = videos[:, ::4, ::16, ::16].float().permute(0, 4, 1, 2, 3)
            return x.repeat(1, 16, 1, 1, 1)

        whole, near = guide.numbers(scenes, encode, "cpu", near=(a := [])), a[0]
        corner = torch.tensor([[1, 2], [0, 1]])
        part, near_part = guide.numbers(scenes, encode, "cpu", near=(b := []), piece=(piece, corner)), b[0]
        self.assertEqual(part.shape, (2, 5 * 2 * 2, guide.NUMBERS))
        want = whole[0].unflatten(0, (5, 3, 4))[:, 1:3, 2:4].flatten(0, 2)
        self.assertTrue(torch.equal(part[0], want))
        self.assertGreater(float(part[0].abs().sum()), 0)
        self.assertEqual(float(part[1].abs().sum()), 0)
        self.assertEqual(near_part.shape, (2, 4, 4, 4))
        self.assertTrue((near_part[0][:, 1:-1, 1:-1] == near[0][:, 2:6, 4:8][:, 1:-1, 1:-1]).all())


if __name__ == "__main__":
    unittest.main()
