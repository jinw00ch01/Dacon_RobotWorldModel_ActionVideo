"""wmgen.c3.byhand against autograd through tower.layer_forward (CPU, small random layers)."""
import unittest
from unittest import mock

import torch

from tests.test_c3_tower import build
from wmgen.c3 import byhand
from wmgen.c3 import tower as tw
from wmgen.c3.train import layers_that_fit


class ByHandTest(unittest.TestCase):
    def setUp(self):
        _, self.cfg, self.model, _, _ = build("nano", rank=4, train_small=True)
        with torch.no_grad():
            for p in self.model.lora.b.values():
                p.normal_(0, 0.05)
        g = torch.Generator().manual_seed(3)
        self.n = 3 * 2 * 3 + tw.ACTION_STEPS
        self.x = torch.randn(2, self.n, self.cfg.hidden, generator=g)
        self.g = torch.randn(self.x.shape, generator=g)
        self.cos, self.sin = self.model.rope(3, 2, 3, 30.0, self.x.device)

    def args(self, i: int = 1):
        m = self.model
        return m.store.views[i], m.norms(i), m.lora, i, m.text_k[i][None], m.text_v[i][None], self.cos, self.sin

    def by_autograd(self, i: int = 1):
        self.model.zero_grad(set_to_none=True)
        x = self.x.clone().requires_grad_(True)
        y = self.model.layer(i, x, self.model.store.views[i], self.cos, self.sin)
        y.backward(self.g)
        return y.detach(), x.grad, {n: p.grad.clone() for n, p in self.model.named_parameters() if p.grad is not None}

    def test_output_and_gradients_are_those_of_autograd(self):
        y, gx, want = self.by_autograd()
        self.assertEqual(len(want), 2 * 7 + 4)  # the LoRA pairs and the norms of one layer
        for keep in (False, True):
            self.model.zero_grad(set_to_none=True)
            got_y, trace = byhand.forward(self.cfg, self.x, *self.args(), keep=keep)
            self.assertEqual(trace.large is not None, keep)
            for _ in range(2):  # gradients add up over calls, as with backward()
                got_gx = byhand.backward(self.cfg, self.g, byhand.Trace(trace.x, trace.mid, None if trace.large is None else {k: v.clone() for k, v in trace.large.items()}), *self.args())
            self.assertLess(float((got_y - y).abs().max()), 1e-5 * float(y.abs().max()) + 1e-6)
            self.assertLess(float((got_gx - gx).abs().max()), 2e-5 * float(gx.abs().max()))
            got = {n: p.grad / 2 for n, p in self.model.named_parameters() if p.grad is not None}
            self.assertEqual(set(got), set(want))
            for n in want:
                self.assertLess(float((got[n] - want[n]).abs().max()), 3e-5 * float(want[n].abs().max()), n)

    def test_the_input_is_left_alone(self):
        x, g = self.x.clone(), self.g.clone()
        _, trace = byhand.forward(self.cfg, self.x, *self.args(), keep=True)
        byhand.backward(self.cfg, self.g, trace, *self.args())
        self.assertTrue(torch.equal(x, self.x))
        self.assertTrue(torch.equal(g, self.g))

    def test_bf16(self):
        """In bf16 the two ways round differently: their distance must be of the size of one way's own rounding error."""
        exact = self.by_autograd()
        views = self.model.store.views
        m = self.model
        half = lambda t: t.to(torch.bfloat16)
        m.store.views = [{k: half(v) for k, v in w.items()} for w in views]
        m.text_k, m.text_v = half(m.text_k), half(m.text_v)
        self.x, self.g, self.cos, self.sin = map(half, (self.x, self.g, self.cos, self.sin))
        rounded = self.by_autograd()
        m.zero_grad(set_to_none=True)
        y, trace = byhand.forward(self.cfg, self.x, *self.args())
        gx = byhand.backward(self.cfg, self.g, trace, *self.args())
        self.assertEqual((y.dtype, gx.dtype), (torch.bfloat16, torch.bfloat16))
        got = {n: p.grad for n, p in m.named_parameters() if p.grad is not None}
        self.assertTrue(all(g.dtype == torch.float32 for g in got.values()))
        off = lambda a, b: float((a.float() - b.float()).norm() / b.float().norm())
        for name, a, b, c in [("y", y, rounded[0], exact[0]), ("x", gx, rounded[1], exact[1])] + [(n, got[n], rounded[2][n], exact[2][n]) for n in got]:
            self.assertLess(off(a, c), 1.5 * off(b, c) + 1e-3, name)  # not further from the exact value than autograd

    def test_memory_of_the_kept_outputs(self):
        _, trace = byhand.forward(self.cfg, self.x, *self.args(), keep=True)
        numbers = sum(t.numel() for t in trace.large.values())
        self.assertEqual(byhand.kept_bytes(self.cfg, 2 * self.n), 2 * numbers)

    def test_number_of_layers_that_fit(self):
        """Free memory less gradients and moments, two states per layer, what one layer needs while it works, the reserve."""
        m, one = self.model, byhand.kept_bytes(self.cfg, 2 * self.n)
        params = [p for p in m.parameters() if p.requires_grad]
        trained, states = 4 * sum(p.numel() for p in params), 2 * self.cfg.layers * self.x.numel() * 4
        new, resumed = torch.optim.AdamW(params), torch.optim.AdamW(params)
        for p in params:
            resumed.state[p] = {"exp_avg": p}
        for opt, copies in ((new, 3), (resumed, 1)):
            for extra, fit in ((2.5 * one, 2), (0.5 * one, 0), (-5 * one, 0), (50 * one, self.cfg.layers)):
                free = copies * trained + states + 1000 + 2**20 + extra
                with mock.patch.multiple(torch.cuda, memory_allocated=lambda: 500, max_memory_allocated=lambda: 1500 + one,
                                         reset_peak_memory_stats=lambda: None, empty_cache=lambda: None, mem_get_info=lambda: (free, 0)):
                    self.assertEqual(layers_that_fit(m, opt, 2, self.n, 2**-10), fit)
                self.assertTrue(all(p.grad is None for p in params))


if __name__ == "__main__":
    unittest.main()
