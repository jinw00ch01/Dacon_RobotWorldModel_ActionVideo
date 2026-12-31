"""Decoding a large picture in tiles has to give what the whole decoder gives."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from diffusers import AutoencoderKLWan

from wmgen.c3 import weights as wt


class TilesTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.vae = AutoencoderKLWan(base_dim=8, decoder_base_dim=8, z_dim=48, dim_mult=[1, 2, 4, 4], num_res_blocks=2, attn_scales=[],
                                    temperal_downsample=[False, True, True], is_residual=True, in_channels=12, out_channels=12,
                                    patch_size=2, scale_factor_spatial=16, scale_factor_temporal=4, latents_mean=[0.1] * 48,
                                    latents_std=[0.9] * 48).eval()
        for name, p in self.vae.named_parameters():
            if "norm" not in name:
                p.data.mul_(1.5)  # untrained weights let little through

    def test_the_same_video(self):
        z = torch.randn(1, 48, 3, 14, 18)
        with torch.no_grad():
            whole = self.vae.decode(z, return_dict=False)[0]
        self.assertEqual(whole.shape, (1, 3, 9, 224, 288))
        self.assertGreater(float(whole.std()), 0.02)
        for parts in ((2, 2), (1, 3)):
            tiled = wt.in_tiles(self.vae, z, *parts).clamp(-1, 1)
            self.assertLess(float((tiled - whole).abs().max()), 1e-4 * float(whole.std()) + 1e-5, parts)

    def test_only_large_pictures(self):
        with tempfile.TemporaryDirectory() as folder:
            self.vae.save_pretrained(Path(folder) / "vae")
            coder = wt.Vae(Path(folder), torch.device("cpu"), torch.float32)
        x = torch.randn(2, 48, 2, 6, 8)
        with mock.patch.object(wt, "in_tiles", side_effect=wt.in_tiles) as tiles:
            whole = coder.decode(x)
            self.assertEqual(tiles.call_count, 0)
            with mock.patch.object(wt, "WHOLE", 6 * 8 - 1):
                tiled = coder.decode(x)
            self.assertEqual(tiles.call_count, 2)
        self.assertLess(float((tiled - whole).abs().max()), 1e-4)


if __name__ == "__main__":
    unittest.main()
