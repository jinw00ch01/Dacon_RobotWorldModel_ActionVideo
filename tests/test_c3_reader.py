"""wmgen.c3.reader and its uses in wmgen.c3.gen on small synthetic inputs (CPU)."""
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from wmgen.c3 import choose, gen, guide, pose
from wmgen.c3 import reader as rd
from wmgen.c3 import weights as wt
from wmgen.mirrored import MIRRORED
from wmgen.video_io import write_mp4

TAU = 0.5  # noise of the measured "action" in the Gaussian example


class GaussianWorld:
    """Every latent number is N(0, 1) and the wanted motion is one number a = x_0 + TAU n per latent number: the exact
    velocity, the exact likelihood and the exact posterior are known."""

    def velocity(self, lat, sigma, feats):
        s, x = float(sigma[0]), lat[:, :, 1:]
        return (2 * s - 1) * x / ((1 - s) ** 2 + s**2)

    @staticmethod
    def grad(reader, lat, sigma, want):
        s = float(sigma[0])
        var = (1 - s) ** 2 + s**2
        g = (want - (1 - s) * lat / var) / (s**2 / var + TAU**2) * (1 - s) / var
        g[:, :, 0] = 0
        return g, None


class SteerTest(unittest.TestCase):
    def test_steered_sampler_reaches_the_posterior(self):
        first, feats = torch.zeros(1, 48, 1, 16, 20), torch.zeros(1, 16, 18)
        plain = gen.sample(GaussianWorld(), first, feats, 30, 5.0, 0.0, 0)[:, :, 1:]
        self.assertAlmostEqual(float(plain.mean()), 0.0, delta=0.03)
        self.assertAlmostEqual(float(plain.std()), 1.0, delta=0.05)
        steer = gen.Steer(None, 1.0, limit=1e9, low=0.0, high=1.0 - 1e-6)
        with mock.patch.object(rd, "log_likelihood_grad", GaussianWorld.grad):
            for a in (0.0, 1.5):
                x = gen.sample(GaussianWorld(), first, feats, 30, 5.0, 0.0, 0, steer, torch.tensor(a))[:, :, 1:]
                self.assertAlmostEqual(float(x.mean()), a / (1 + TAU**2), delta=0.05)
                self.assertAlmostEqual(float(x.std()), (TAU**2 / (1 + TAU**2)) ** 0.5, delta=0.05)

    def test_a_long_first_step_stays_nearer_to_the_mean(self):
        first, feats, asked = torch.zeros(1, 48, 1, 16, 20), torch.zeros(1, 16, 18), []

        class World(GaussianWorld):
            def velocity(self, lat, sigma, feats):
                asked.append(float(sigma[0]))
                return super().velocity(lat, sigma, feats)

        for jump in (0.9, 0.5):
            asked.clear()
            x = gen.sample(World(), first, feats, 30, 5.0, 0.0, 0, jump=jump)[:, :, 1:]
            levels = wt.make_scheduler(30, 5.0).sigmas[:-1].tolist()
            rest = [s for s in levels if s <= jump]
            self.assertTrue(np.allclose(asked, [levels[0], *rest], atol=1e-3), asked)
            self.assertAlmostEqual(float(x.std()), rest[0] / ((1 - rest[0]) ** 2 + rest[0] ** 2) ** 0.5, delta=0.05)
        self.assertLess(len(asked), 8)
        # and from another video
        begin, noise = torch.full((1, 48, 5, 16, 20), 2.0), torch.randn(48, 4, 16, 20, generator=torch.Generator().manual_seed(0))
        draw = lambda **more: gen.sample(World(), first, feats, 30, 5.0, 0.0, 0, jump=0.85, begin=begin, **more)[:, :, 1:]
        plain = draw()
        for leap in (0.6, 0.01):
            asked.clear()
            x, high = draw(leap=leap), [s for s in levels if s <= 0.85]
            rest = [s for s in levels if s <= leap]
            self.assertTrue(np.allclose(asked, [high[0], *rest], atol=1e-3), asked)
            self.assertLess(float(x.std()), float(plain.std()) - 0.1)
        start, told = (1 - high[0]) * 2 + high[0] * noise, asked[0]  # in one step to the end
        self.assertTrue(torch.allclose(x[0], start * (1 - high[0] * (2 * told - 1) / ((1 - told) ** 2 + told**2)), atol=1e-4))
        self.assertTrue(torch.equal(draw(leap=0.85), plain))

    def test_less_noise_leads_nearer_to_the_middle(self):
        """Where the possible videos are spread like a Gaussian, a video lies as far from their middle as its noise was large, whether it
        starts from pure noise or from another video."""
        first, feats, seen = torch.zeros(1, 48, 1, 4, 5), torch.zeros(1, 16, 18), torch.full((1, 48, 5, 4, 5), 2.0)
        for start in ({}, {"jump": 0.85, "begin": seen}):
            draw = lambda t: gen.sample(GaussianWorld(), first, feats, 30, 5.0, 0.0, 0, temperature=t, **start)[:, :, 1:]
            middle, one = draw(0.0), draw(1.0)
            self.assertTrue(torch.equal(one, gen.sample(GaussianWorld(), first, feats, 30, 5.0, 0.0, 0, **start)[:, :, 1:]))
            self.assertLess(float(middle.std()), 1e-5)
            for t in (0.9, 0.5):
                self.assertTrue(torch.allclose(draw(t) - middle, t * (one - middle), atol=1e-4))

    def test_the_mean_of_the_samples_is_repainted(self):
        class Images:
            device = torch.device("cpu")

            def encode(self, frames):
                return torch.zeros(len(frames), 48, 1, 2, 2)

            def decode(self, lat):
                return [torch.zeros(3, 17, 32, 32) + x[:, 1:].mean() for x in lat]

        seen = []

        def fake(model, first, feats, steps, shift, guidance, seed, steer, want, jump, first_guidance=None, begin=None):
            seen.append((seed, jump, None if begin is None else begin.mean().item()))
            return torch.full((1, 48, 5, 2, 2), float(seed))

        with mock.patch.object(gen, "sample", fake):
            videos = gen.generate(None, Images(), [np.zeros((48, 64, 3), np.uint8)], torch.zeros(1, 16, 18), 32, 32, 30, 5.0, 3.0, 0,
                                  samples=3, repaint=0.75)
        self.assertEqual(seen, [(0, 0.0, None), (1, 0.0, None), (2, 0.0, None), (3, 0.75, 1.0)])
        self.assertEqual(videos[0].shape, (16, 48, 64, 3))

    def test_a_rough_video_is_the_start(self):
        """A model that changes nothing shows what the sampler does with the rough video: all of it at the start level, and at the
        moved places again after every step down to the hold level."""
        class Nothing:
            def velocity(self, lat, sigma, feats):
                asked.append((float(sigma[0]), lat[:, :, 1:].clone()))
                return torch.zeros_like(lat[:, :, 1:])

        first, feats, asked = torch.zeros(1, 48, 1, 2, 2), torch.zeros(1, 16, 18), []
        begin, places = torch.full((1, 48, 5, 2, 2), 3.0), torch.zeros(1, 1, 4, 2, 2)
        places[:, :, 2, 0, 1] = 1
        noise = gen.sample(Nothing(), first, feats, 30, 5.0, 0.0, 0)[:, :, 1:]
        asked.clear()
        gen.sample(Nothing(), first, feats, 30, 5.0, 0.0, 0, jump=0.9, begin=begin, places=places, hold=0.6)
        levels = [s for s in wt.make_scheduler(30, 5.0).sigmas[:-1].tolist() if s <= 0.9]
        self.assertEqual([round(s, 2) for s, _ in asked], [round(s, 2) for s in levels])
        there = places.expand_as(noise) == 1
        for s, (_, x) in zip(levels, asked):
            rough = (1 - s) * 3 + s * noise
            self.assertEqual(torch.allclose(x[there], rough[there], atol=1e-4), s >= 0.6, s)
            self.assertEqual(torch.allclose(x[~there], rough[~there], atol=1e-4), s == levels[0], s)

    def test_moved_places_of_a_rough_video(self):
        rough = torch.full((1, 17, 64, 64, 3), 100, dtype=torch.uint8)
        rough[0, 6, 20:28, 36:44, 1] = 130  # frame 6 is in the second latent frame after the first
        rough[0, 9, 0, 0] = 255  # a single pixel is noise
        want = torch.zeros(1, 1, 4, 4, 4)
        want[0, 0, 1, 1, 2] = 1
        self.assertTrue(torch.equal(guide.moved_places(rough), want))

    def test_rough_videos_get_the_size_of_the_model(self):
        with tempfile.TemporaryDirectory() as d:
            for n, frames in (("a", 16), ("b", 17)):
                v = np.zeros((frames, 48, 64, 3), np.uint8)
                v[-1] = 200
                write_mp4(v, Path(d) / f"{n}.mp4")
            out = gen.rough_videos(Path(d), [Path("a.png"), Path("b.png")], 32, 32)
        self.assertEqual(out.shape, (2, 17, 32, 32, 3))
        self.assertEqual([[int(round(x / 10)) for x in v[14:].mean((1, 2, 3))] for v in out], [[0, 20, 20], [0, 0, 20]])

    def test_the_long_step_has_its_own_guidance(self):
        """The commanded clip is all ones and the one without commands all zeros: the first answer is 1 + g."""
        class Told:
            def velocity(self, lat, sigma, feats):
                clean = feats.flatten(1).amax(1).view(-1, 1, 1, 1, 1)
                return (lat[:, :, 1:] - clean) / sigma.view(-1, 1, 1, 1, 1)

        first, feats = torch.zeros(1, 48, 1, 4, 4), torch.ones(1, 16, 18)
        one_step = lambda **kw: gen.sample(Told(), first, feats, 30, 5.0, 3.0, 0, jump=0.01, **kw)[:, :, 1:].mean().item()
        self.assertAlmostEqual(one_step(), 4.0, places=2)
        self.assertAlmostEqual(one_step(first_guidance=0.0), 1.0, places=2)
        told = lambda guidance, **kw: gen.sample(Told(), first, feats, 30, 5.0, guidance, 0, **kw)
        self.assertTrue(torch.equal(told(3.0, guided_above=1.01), told(0.0)))
        self.assertTrue(torch.equal(told(3.0, guided_above=0.05), told(3.0)))
        some = told(3.0, guided_above=0.8)
        self.assertFalse(torch.equal(some, told(3.0)) or torch.equal(some, told(0.0)))
        whole = gen.sample(Told(), first, feats, 30, 5.0, 3.0, 0, jump=0.5, first_guidance=0.0)[:, :, 1:].mean().item()
        self.assertAlmostEqual(whole, gen.sample(Told(), first, feats, 30, 5.0, 3.0, 0)[:, :, 1:].mean().item(), places=1)

    def test_what_the_guidance_leads_away_from(self):
        """The actions add 1 to what a clip shows and the rough video 2, or 5 with other weights: from the first answer it is easy to see
        which of them the other half of the guidance had."""
        class Shows(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.rough = torch.nn.Parameter(torch.tensor(2.0))

            def velocity(self, lat, sigma, feats, rough):
                clean = feats.flatten(1).amax(1) + self.rough * rough.flatten(1).amax(1)
                return (lat[:, :, 1:] - clean.view(-1, 1, 1, 1, 1)) / sigma.view(-1, 1, 1, 1, 1)

        model, first, feats = Shows(), torch.zeros(1, 48, 1, 4, 4), torch.ones(1, 16, 18)
        with tempfile.TemporaryDirectory() as d:
            torch.save({"seen": 8, "ema": {"rough": torch.tensor(5.0), "act_out.bias": torch.zeros(2)}}, Path(d) / "worse.pt")
            torch.save({"seen": 8, "ema": {"smooth": torch.tensor(5.0)}}, Path(d) / "another.pt")
            worse = gen.Others(model, Path(d) / "worse.pt")
            with self.assertRaisesRegex(SystemExit, "does not fit"):
                gen.Others(model, Path(d) / "another.pt")
        answer = lambda g, **kw: gen.sample(model, first, feats, 30, 5.0, g, 0, jump=0.01, numbers=torch.ones(1, 20, 7), **kw)[:, :, 1:].mean().item()
        for g, more, want in ((0.0, {}, 3), (1.0, {}, 6), (1.0, {"keeps_actions": True}, 5), (1.0, {"against": worse}, 0), (0.0, {"against": worse}, 3)):
            self.assertAlmostEqual(answer(g, **more), want, delta=0.03)
            self.assertEqual(float(model.rough), 2.0)

    def test_push_is_limited_and_only_in_range(self):
        steer = gen.Steer(None, 100.0, limit=0.5, low=0.2, high=0.99)
        lat, v = torch.randn(2, 48, 5, 4, 4), torch.randn(2, 48, 4, 4, 4)
        with mock.patch.object(rd, "log_likelihood_grad", GaussianWorld.grad):
            for s, active in ((0.1, False), (0.6, True), (0.995, False)):
                push = steer.push(lat, torch.full((2,), s), torch.tensor(3.0), v)
                ratio = push.flatten(1).norm(dim=1) / v.flatten(1).norm(dim=1)
                self.assertTrue(torch.allclose(ratio, torch.full((2,), 0.5 if active else 0.0), atol=1e-4), (s, ratio))

    def test_the_best_sample_stays(self):
        """Three samples per image; the reader's error picks a different one for each image."""
        class Vae:
            device = torch.device("cpu")

            def encode(self, small):
                return torch.zeros(len(small), 48, 1, 2, 2)

            def decode(self, lat):
                return [x[:3, :1, :1, :1].expand(3, 17, 32, 32) for x in lat]

        images = [np.zeros((48, 64, 3), np.uint8)] * 2
        fake = lambda model, first, feats, steps, shift, guidance, seed, steer, want, jump, first_guidance=None: torch.full((2, 48, 5, 2, 2), seed * 0.5 - 0.5)
        errors = {0: [0.3, 0.1], 1: [0.2, 0.4], 2: [0.5, 0.2]}
        score = lambda reader, x, want: torch.tensor(errors[int((float(x[0, 0, 0, 0, 0]) + 0.5) * 2)])
        notes = []
        with mock.patch.object(gen, "sample", fake), mock.patch.object(rd, "error", score):
            videos = gen.generate(None, Vae(), images, torch.zeros(2, 16, 18), 32, 32, 30, 5.0, 0.0, 0, gen.Steer(None, 0.0),
                                  torch.zeros(2, 16, 6), 3, notes)
        self.assertEqual([int(v[1, 0, 0, 0]) for v in videos], [128, 64])  # image 0 keeps seed 1 (latent 0), image 1 seed 0 (-0.5)
        self.assertEqual([[round(e, 1) for e in row] for row in notes], [[0.3, 0.2, 0.5], [0.1, 0.4, 0.2]])


class ChooseTest(unittest.TestCase):
    class Normal:
        """Knows that every number of a video is normal: around 1 with variance 1/4 if commanded, else around 0 with 5/4."""

        def velocity(self, lat, sigma, feats):
            told = feats.flatten(1).amax(1).view(-1, 1, 1, 1, 1)
            s, x, var = sigma.view(-1, 1, 1, 1, 1), lat[:, :, 1:], 1.25 - told
            clean = told + (1 - s) * var / ((1 - s) ** 2 * var + s ** 2) * (x - (1 - s) * told)
            return (x - clean) / s

    def test_the_evidence_is_the_likelihood_ratio(self):
        lats = torch.randn(3, 2, 48, 5, 4, 4, generator=torch.Generator().manual_seed(0)) / 2 + torch.tensor([0.0, 0.5, 1.0]).view(3, 1, 1, 1, 1, 1)
        x = lats[:, :, :, 1:]
        ratio = (float(np.log(5)) / 2 - 2 * (x - 1) ** 2 + x ** 2 / 2.5).sum(dim=(2, 3, 4, 5))  # log N(x; 1, 1/4) - log N(x; 0, 5/4)
        levels = tuple(np.linspace(0.995, 0.005, 100).tolist())
        found = choose.evidence(choose.velocity_errors(self.Normal(), lats, torch.ones(2, 16, 18), levels), levels)
        self.assertTrue(torch.allclose(found, ratio, atol=0.06 * x[0, 0].numel()), (found, ratio))
        chooser = choose.Chooser("evidence", self.Normal())
        self.assertEqual(chooser(lats, torch.ones(2, 16, 18), None, None).argmin(dim=0).tolist(), [2, 2])
        self.assertEqual(tuple(chooser.last["errors"].shape), (3, 2, len(choose.LEVELS), 2))

    def test_both_judges_count_the_same(self):
        said = {"evidence": torch.tensor([[9.0, 1.0], [8.0, 2.0], [1.0, 3.0]]), "idm": torch.tensor([[0.3, 0.1], [0.1, 0.3], [0.2, 0.2]])}
        value = {how: choose.combined(said, how).argmin(dim=0).tolist() for how in choose.HOW}
        self.assertEqual(value, {"evidence": [0, 2], "idm": [1, 0], "both": [1, 2]})  # clip 1: ranks 2 + 0, 1 + 2, 0 + 1


def blobs(n: int, gen_: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Clips with one blob whose horizontal path is the motion of joint 0."""
    speed = torch.rand(n, generator=gen_) * 2 - 1
    start = torch.rand(n, generator=gen_) * 4 + 6
    xs = torch.arange(16.0)
    lat = torch.zeros(n, 4, 5, 8, 16)
    for t in range(5):
        pos = start + speed * t
        lat[:, :, t] = (3 * torch.exp(-0.5 * (xs[None] - pos[:, None]) ** 2))[:, None, None, :]
    act = torch.zeros(n, 16, 6)
    act[:, :, 0] = speed[:, None] * torch.arange(16) / 4
    return lat, act


class ReaderTest(unittest.TestCase):
    def test_learns_a_simple_motion_and_its_gradient_points_there(self):
        torch.manual_seed(0)
        g = torch.Generator().manual_seed(0)
        model = rd.Reader(c_in=4, width=16, dim=64, blocks=1, layers=1, grid=(2, 4))
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        for _ in range(250):
            x0, act = blobs(32, g)
            sigma = rd.draw_sigma(32, 1.0, 0.3, g, "cpu")
            mean, scale = model(rd.noised(x0, sigma, g), sigma)
            loss = rd.nll(mean, scale, act, soft=0.02).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        x0, act = blobs(64, g)
        still = act[:, 1:].abs().mean()
        self.assertLess(float(rd.error(model, x0, act).mean()), 0.4 * float(still))
        # a step along the gradient makes the wanted (opposite) motion more likely
        sigma, want = torch.full((64,), 0.4), -act
        xt = rd.noised(x0, sigma, g)
        grad, before = rd.log_likelihood_grad(model, xt, sigma, want)
        self.assertEqual(float(grad[:, :, 0].abs().max()), 0.0)
        step = grad / grad.flatten(1).norm(dim=1).view(-1, 1, 1, 1, 1)
        after = rd.log_likelihood_grad(model, xt + 2 * step, sigma, want)[1]
        self.assertLess(float(after.mean()), float(before.mean()))

    def test_a_hard_joint_keeps_its_weight(self):
        """The same error of a joint with a wide scale moves its mean less under nll, and as much as any other under even_loss."""
        mean, scale = torch.zeros(2, 16, 6), torch.zeros(2, 16, 6)
        scale[..., 5] = 1.5
        for loss, share in ((lambda m, s, w: rd.nll(m, s, w, soft=0.02), math.exp(-1.5)), (rd.even_loss, 1.0)):
            m, s = mean.clone().requires_grad_(), scale.clone().requires_grad_()
            loss(m, s, torch.ones(2, 16, 6)).sum().backward()
            self.assertAlmostEqual(float(m.grad[0, 3, 5] / m.grad[0, 3, 0]), share, places=5)
            self.assertEqual(float(m.grad[:, 0].abs().max()), 0.0)  # the first step is zero by definition
            self.assertGreater(float(s.grad[0, 3, 5]), float(s.grad[0, 3, 0]))  # an error of 1 wants a scale of log 1 = 0

    def test_both_shard_layouts(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            plan = {"names": np.array(["ann/x", "bob/y"]), "dataset": np.array([0, 1, 0, 1, 0])}
            np.savez(d / "plan.npz", **plan)
            (d / "a").mkdir()
            (d / "b").mkdir()
            lat = torch.arange(5.0).view(5, 1, 1, 1, 1).expand(5, 4, 5, 8, 16).half().clone()
            act = torch.arange(5.0).view(5, 1, 1).expand(5, 16, 6).clone()
            torch.save({"clip": torch.arange(3), "latents": lat[:3].clone(), "actions": act[:3].clone()}, d / "a" / "clips_0000000_0000002.pt")
            torch.save({"clip": torch.arange(2, 5), "latents": lat[2:].clone(), "actions": act[2:].clone()}, d / "a" / "clips_0000002_0000004.pt")
            torch.save({"latents": lat[:2].clone(), "actions": act[:2].clone(), "episode": torch.zeros(2), "start": torch.zeros(2)},
                       d / "b" / "cid__z.pt")
            torch.save({"latents": lat[:1].clone(), "actions": act[:1].clone(), "names": ["dan/w"]}, d / "c.pt")
            one = rd.Shards([d / "a"], d / "plan.npz")
            two = rd.Shards([d / "b", d / "c.pt"])
            bob = rd.Shards([d / "a"], d / "plan.npz", use=lambda names, clips: (names == "bob/y") & (clips > 1))
            x, a = one.fetch(np.array([4, 2, 0]), "cpu")
            pool = rd.Shards([d / "a"], d / "plan.npz", keep=2, renew=1)
            held = {tuple(pool.draw(4, "cpu")[1][:, 0, 0].tolist()) for _ in range(30)}
        self.assertEqual(list(one.names), ["ann/x", "bob/y", "ann/x", "bob/y", "ann/x"])
        self.assertEqual(list(two.names), ["cid/z", "cid/z", "dan/w"])
        self.assertEqual((list(bob.names), bob.actions[:, 0, 0].tolist()), (["bob/y"], [3.0]))
        self.assertEqual(x[:, 0, 0, 0, 0].tolist(), [4.0, 2.0, 0.0])
        self.assertEqual(a[:, 0, 0].tolist(), [4.0, 2.0, 0.0])
        self.assertEqual(len(pool.latents), 2)
        self.assertEqual({v for t in held for v in t}, {0.0, 1.0, 2.0, 3.0, 4.0})  # over time every clip gets its turn

    def test_backwards_robots_are_turned_like_in_the_video_model(self):
        """A reader that learned the commands as written must not judge a model that learned them turned round, or the reverse."""
        robot = sorted(MIRRORED)[0]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            act = torch.arange(3 * 16 * 6.0).view(3, 16, 6)
            torch.save({"latents": torch.zeros(3, 4, 5, 8, 16).half(), "actions": act, "names": ["ann/x", robot, "ann/x"]}, d / "a.pt")
            for keep in (0, 3):
                with mock.patch.object(pose, "load_table", lambda: {robot: (-1, 30.0)}):
                    raw, fixed, both = (rd.Shards([d / "a.pt"], keep=keep, fixes=f) for f in ((False, False), (True, False), (True, True)))
                order = lambda s: s.actions[s.actions[:, 0, 0].argsort()]
                self.assertTrue(torch.equal(order(raw), act))
                want = act.clone()
                want[1, :, 1:3] = 180 - want[1, :, 1:3]
                self.assertTrue(torch.equal(order(fixed), want))
                want[1, :, 4] = 30 - want[1, :, 4]
                self.assertTrue(torch.equal(order(both), want))
            self.assertTrue(torch.equal(torch.load(d / "a.pt")["actions"], act))  # the file stays as it is
            model = rd.Reader(c_in=4, width=16, dim=64, blocks=1, layers=1, grid=(2, 4))
            for name, args in (("old", {}), ("no", {"fix_mirrored": "False"}), ("yes", {"fix_mirrored": "True"}),
                               ("both", {"fix_mirrored": "True", "fix_wrist": "True"})):
                torch.save({"ema": model.state_dict(), "config": model.config, "args": args}, d / f"{name}.pt")
            models = [{}, {"fix_mirrored": True}, {"fix_mirrored": True, "fix_wrist": True}]  # settings of the video model
            for name, fits in (("old", 0), ("no", 0), ("yes", 1), ("both", 2)):
                rd.load(d / f"{name}.pt", "cpu", models[fits])
                for other in (m for i, m in enumerate(models) if i != fits):
                    with self.assertRaisesRegex(SystemExit, "read the commands of some training robots differently"):
                        rd.load(d / f"{name}.pt", "cpu", other)

    def test_moved_clips_repeat_the_edge(self):
        x = torch.arange(20.0).view(1, 1, 1, 4, 5).expand(8, 2, 5, 4, 5)
        y = rd.moved(x, 1, torch.Generator().manual_seed(3))
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(all(set(v.flatten().tolist()) <= set(range(20)) for v in y))
        self.assertTrue(torch.equal(rd.moved(x, 0, torch.Generator()), x))


if __name__ == "__main__":
    unittest.main()
