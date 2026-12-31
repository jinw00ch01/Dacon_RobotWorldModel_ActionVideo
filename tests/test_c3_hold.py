"""The first arm stands still while the video is made if the commands belong to the second one (CPU, no data)."""
import unittest

import numpy as np
import torch

from tests.test_arm import REST, camera_above, commands, painted
from wmgen.c3 import gen, guide, hold

SIZE = (128, 192)
ZERO = torch.zeros(6, dtype=torch.float64)


def moved(camera: torch.Tensor, right: float) -> torch.Tensor:
    """The same camera, but the robot stands `right` metres farther to the right of its picture."""
    out = camera.clone()
    out[4] += right
    return out


def record(camera: torch.Tensor, used: int = 9) -> dict:
    return {"camera": camera.tolist(), "zero": [0.0] * 6, "used": used}


class PlacesTest(unittest.TestCase):
    def setUp(self):
        self.here, self.there = moved(camera_above(), -0.22), moved(camera_above(), 0.22)
        self.scene = guide.scene(painted(self.here, REST), commands(5.0), self.here, ZERO, SIZE)

    def test_the_other_arm_is_held_and_the_commanded_one_is_free(self):
        held = hold.places(self.scene, self.there, REST)
        self.assertEqual(held.shape, (1, 4, 8, 12))
        self.assertGreater(held[0, 0].sum(), 4)
        arm = hold.outline(self.there, REST, SIZE)
        for y, x in held[0, 0].nonzero().tolist():
            self.assertGreaterEqual(arm[y * 16 : y * 16 + 16, x * 16 : x * 16 + 16].float().mean(), hold.SHARE)
        marks = hold.rough.render(self.scene, self.scene["q"], self.scene["camera"])[1]
        for t in range(4):
            on = held[0, t].repeat_interleave(16, 0).repeat_interleave(16, 1).bool()
            self.assertFalse(((marks[1 + 4 * t : 5 + 4 * t] == hold.rough.MOVED) & on).any())

    def test_one_arm_seen_twice_is_not_held(self):
        self.assertEqual(hold.places(self.scene, moved(self.here, 0.02), REST).sum(), 0)

    def test_the_first_arm_is_held_only_where_the_second_moves_alone(self):
        q0, two = commands(5.0).numpy(), {**record(self.there), "second": record(self.here)}
        found = {**two, "moves": "second"}
        got = hold.of(self.scene, found, q0)
        torch.testing.assert_close(got, hold.places(self.scene, self.there, hold.measured(commands(5.0))[0]))
        self.assertEqual(found["held"], got.sum())
        other = hold.of(self.scene, dict(found), q0, lambda c: hold.measured(c) + torch.tensor([20.0, 0, 0, 0, 0, 0]))  # a model that counts the joints in its own way
        torch.testing.assert_close(other, hold.places(self.scene, self.there, hold.measured(commands(5.0))[0] + torch.tensor([20.0, 0, 0, 0, 0, 0])))
        self.assertFalse(torch.equal(other, got))
        for scene, found in ((self.scene, two), (self.scene, {**two, "moves": "both"}), (self.scene, {**two, "moves": "first"}), (guide.nothing(SIZE), None)):
            none = hold.of(scene, found, q0)
            self.assertEqual((tuple(none.shape), float(none.sum()), "held" in (found or {})), ((1, 4, 8, 12), 0, False))


class SamplerTest(unittest.TestCase):
    def test_held_places_end_in_the_still_picture(self):
        class Model:
            seen = []

            def velocity(self, xt, sigma, feats, **more):
                self.seen.append(xt.clone())
                return 0.3 * xt[:, :, 1:] - 0.2

        first, feats, still = torch.zeros(2, 4, 1, 4, 6), torch.zeros(2, 16, 6), torch.randn(2, 4, 5, 4, 6)
        held = torch.zeros(2, 1, 4, 4, 6)
        held[0, :, :, 1:3, 2:4] = 1
        for steps, guidance in ((4, 0.0), (7, 2.0)):
            model = Model()
            plain = gen.sample(model, first, feats, steps, 5.0, guidance, 0)
            model.seen.clear()
            got = gen.sample(model, first, feats, steps, 5.0, guidance, 0, still=(still, held))
            on = held.expand(-1, 4, -1, -1, -1).bool()
            torch.testing.assert_close(got[:, :, 1:][on], still[:, :, 1:][on], atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(got[1], plain[1])
            noise = torch.randn(4, 4, 4, 6, generator=torch.Generator().manual_seed(0))
            for s, x in zip(gen.wt.make_scheduler(steps, 5.0).sigmas.tolist(), model.seen, strict=False):  # the still picture under the noise of the start
                want = (1 - s) * still[0, :, 1:] + s * noise
                torch.testing.assert_close(x[0, :, 1:][on[0]], want[on[0]], atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
