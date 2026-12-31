import unittest

import cv2
import numpy as np

from wmgen.anchor import AnchorParams, anchor


class AnchorTest(unittest.TestCase):
    def test_static_background_restored_and_moving_block_kept(self):
        rng = np.random.default_rng(0)
        image = rng.integers(0, 256, size=(96, 128, 3), dtype=np.uint8)
        frames = np.repeat(image[None], 4, axis=0).astype(np.int16)
        frames[1:] += rng.integers(-4, 5, size=frames[1:].shape)  # small generator noise everywhere
        frames[2:, 40:60, 50:80] = 255  # a moving object appears
        frames = np.clip(frames, 0, 255).astype(np.uint8)
        out = anchor(frames, image, AnchorParams(dilate=3, feather_sigma=1.0))
        self.assertTrue(np.array_equal(out[0], image))
        self.assertTrue(np.array_equal(out[1, :20, :20], image[:20, :20]))  # noise removed far from motion
        self.assertGreater(out[3, 45:55, 55:75].min(), 240)  # moving object kept (colour-corrected)

    def test_only_the_detail_of_the_picture(self):
        """A blurred background gets its detail back, and a shadow too weak for the mask stays."""
        rng = np.random.default_rng(0)
        image = cv2.GaussianBlur(rng.normal(size=(96, 128, 3)).astype(np.float32), (0, 0), 1.0) * 30 + 128
        image = image.clip(0, 255).astype(np.uint8)
        frames = np.repeat(cv2.GaussianBlur(image, (0, 0), 1.5)[None], 3, axis=0)
        frames[1:, 40:70, 30:90] = (frames[1:, 40:70, 30:90].astype(int) - 12).clip(0, 255)
        old, new = (anchor(frames, image, AnchorParams(threshold=20.0, detail_sigma=s)).astype(int) for s in (0.0, 4.0))
        inside, outside = (slice(1, 3), slice(48, 62), slice(42, 78)), (slice(1, 3), slice(0, 24))
        self.assertTrue(np.array_equal(old[inside], np.repeat(image[None], 2, axis=0)[:, 48:62, 42:78]))
        self.assertLess(abs((new[inside] - old[inside]).mean() + 12), 2)
        self.assertLess(np.abs(new[outside] - old[outside]).mean(), 2)
        self.assertGreater(np.abs(frames[outside] - old[outside]).mean(), 3)  # what the coder had lost
        self.assertTrue(np.array_equal(new[0], image))


if __name__ == "__main__":
    unittest.main()
