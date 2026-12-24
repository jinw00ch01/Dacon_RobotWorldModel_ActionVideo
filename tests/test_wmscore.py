import tempfile
import unittest
from pathlib import Path

import av
import numpy as np
import torch

from wmscore.data import decode_frames, letterbox
from wmscore.features import EVAL_H, EVAL_W, framewise_cosine_distance, to_eval_frames
from wmscore.idm import InverseDynamics


class WmscoreTest(unittest.TestCase):
    def test_letterbox_640x480_into_eval_size(self):
        frame = np.full((480, 640, 3), 200, np.uint8)
        out = letterbox(frame, EVAL_H, EVAL_W)
        self.assertEqual(out.shape, (EVAL_H, EVAL_W, 3))
        self.assertEqual(out[:, :40].max(), 0)  # side bars (427 wide content, 42 px bars)
        self.assertEqual(out[:, 100:400].min(), 200)

    def test_decoding_turns_codec_messages_off(self):
        """With torchvision loaded they are on, and a decoder thread that sends one can hang the process."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = Path(tmp) / "a.mp4"
            with av.open(str(path), mode="w") as out:
                stream = out.add_stream("libx264", rate=6)
                stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
                for t in range(8):
                    out.mux(stream.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), 30 * t, np.uint8), format="rgb24")))
                out.mux(stream.encode())
            av.logging.set_level(av.logging.ERROR)  # as torchvision.io does when it is imported
            self.assertEqual(decode_frames(path, range(2, 5)).shape, (3, 48, 64, 3))
            self.assertIsNone(av.logging.get_level())

    def test_eval_frames_shape(self):
        video = np.zeros((16, 480, 640, 3), np.uint8)
        self.assertEqual(tuple(to_eval_frames(video).shape), (16, 3, EVAL_H, EVAL_W))

    def test_identical_features_have_zero_distance(self):
        f = torch.randn(16, 384)
        self.assertAlmostEqual(framewise_cosine_distance(f, f), 0.0, places=5)

    def test_idm_output_shape(self):
        model = InverseDynamics(pretrained=False)
        out = model(torch.rand(2, 16, 3, 64, 104))
        self.assertEqual(tuple(out.shape), (2, 16, 6))


if __name__ == "__main__":
    unittest.main()
