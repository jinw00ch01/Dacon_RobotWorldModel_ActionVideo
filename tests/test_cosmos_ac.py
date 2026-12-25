import unittest
from unittest import mock

import torch

from wmgen import cosmos_ac
from wmgen.cosmos_ac import ActionEmbedder, ActionTimeEmbed


class CosmosActionTest(unittest.TestCase):
    def test_embedder_pads_conditioning_latent(self):
        emb = ActionEmbedder(d_in=4 * 6, model_dim=8, hidden=16)
        d, d3 = emb(torch.randn(2, 16, 6))
        self.assertEqual(tuple(d.shape), (2, 5, 8))
        self.assertEqual(tuple(d3.shape), (2, 5, 24))
        self.assertEqual(float(d[:, 0].abs().sum()), 0.0)

    def test_time_embed_without_action_matches_base(self):
        from diffusers.models.transformers.transformer_cosmos import CosmosEmbedding

        base = CosmosEmbedding(8, 8)
        wrapped = ActionTimeEmbed(base)
        h = torch.zeros(1, 4, 8)
        t = torch.rand(6)
        for a, b in zip(base(h, t), wrapped(h, t)):
            self.assertTrue(torch.allclose(a, b))
        wrapped.action_D, wrapped.action_3D = torch.ones(2, 3, 8), torch.ones(2, 3, 24)
        temb, _ = wrapped(h, t)
        self.assertTrue(torch.allclose(temb, base(h, t)[0] + 1))

    def test_a_long_first_step(self):
        """Every latent number is N(0, 1): the model is known exactly, and so is how far from the mean the samples end."""
        first, asked = torch.full((1, 16, 5, 30, 40), 0.7), []

        def velocity(transformer, latents, cond_latent, cond_mask, sigma, *args, **kwargs):
            s = float(sigma[0])
            asked.append(s)
            return (2 * s - 1) * latents / ((1 - s) ** 2 + s**2)

        def draw(jump):
            asked.clear()
            return cosmos_ac.sample(None, cosmos_ac.make_scheduler(), first, None, None, None, steps=30,
                                    generator=torch.Generator().manual_seed(0), jump=jump)

        with mock.patch.object(cosmos_ac, "velocity", velocity):
            usual = draw(0.0)
            self.assertEqual(len(asked), 30)
            self.assertAlmostEqual(float(usual[:, :, 1:].std()), 1.0, delta=0.05)
            for jump, steps in ((0.9, 20), (0.75, 12), (0.51, 6), (0.01, 1)):
                x = draw(jump)
                self.assertEqual(len(asked), steps)
                land = asked[1] if steps > 1 else 0.0
                self.assertAlmostEqual(float(x[:, :, 1:].std()), land / ((1 - land) ** 2 + land**2) ** 0.5, delta=0.05)
                self.assertTrue(torch.allclose(x[:, :, 0], first[:, :, 0], atol=1e-4))

    def test_a_given_video_is_repainted_from_a_noise_level(self):
        """The model holds every video for what it sees: from level 0.75 on only the steps after it are taken, and a model that
        knows nothing (velocity 0) shows the state that they start from."""
        asked = []

        def velocity(transformer, latents, cond_latent, cond_mask, sigma, text, action_D, action_3D, **kwargs):
            asked.append(float(sigma[0]))
            return torch.zeros_like(latents)

        first, video = torch.full((1, 16, 5, 4, 4), 7.0), torch.full((1, 16, 5, 4, 4), 3.0)
        noise = torch.randn(first.shape, generator=torch.Generator().manual_seed(0))
        with mock.patch.object(cosmos_ac, "velocity", velocity):
            x = cosmos_ac.sample(None, cosmos_ac.make_scheduler(), first, None, None, None, steps=30, generator=torch.Generator().manual_seed(0),
                                 jump=0.75, begin=video)
        self.assertEqual(len(asked), 11)
        self.assertLessEqual(asked[0], 0.75)
        self.assertTrue(torch.allclose(x[:, :, 1:], ((1 - asked[0]) * video + asked[0] * noise)[:, :, 1:], atol=1e-4))
        self.assertTrue(torch.allclose(x[:, :, 0], first[:, :, 0], atol=1e-4))

    def test_the_long_step_has_its_own_guidance(self):
        """The commanded clip is all ones and the one without commands all zeros: the first answer is 1 + g."""
        def velocity(transformer, latents, cond_latent, cond_mask, sigma, text, action_D, action_3D, **kwargs):
            return (latents - action_D) / sigma.view(-1, 1, 1, 1, 1)

        def one_step(**kw):
            return cosmos_ac.sample(None, cosmos_ac.make_scheduler(), torch.zeros(1, 16, 5, 4, 4), None, 1.0, None, steps=30, guidance=3.0,
                                    null_D=0.0, generator=torch.Generator().manual_seed(0), jump=0.01, **kw)[:, :, 1:].mean().item()

        with mock.patch.object(cosmos_ac, "velocity", velocity):
            self.assertAlmostEqual(one_step(), 4.0, places=2)
            self.assertAlmostEqual(one_step(first_guidance=0.0), 1.0, places=2)


if __name__ == "__main__":
    unittest.main()
