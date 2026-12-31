"""wmgen.c3.tower against diffusers' Cosmos3OmniTransformer on tiny random models (CPU)."""
import unittest

import torch

from diffusers import Cosmos3OmniTransformer
from diffusers.pipelines.cosmos.pipeline_cosmos3_omni import get_3d_mrope_ids_text_tokens, get_3d_mrope_ids_vae_tokens
from wmgen.c3 import tower as tw

TINY = {
    "nano": dict(hidden_size=64, intermediate_size=96, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                 num_hidden_layers=3, hidden_act="silu", qk_norm_for_text=True, rms_norm_eps=1e-6, rope_theta=5e6),
    "edge": dict(hidden_size=64, intermediate_size=96, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                 num_hidden_layers=3, hidden_act="relu2", qk_norm_for_text=False, use_und_k_norm_for_gen=True,
                 rms_norm_eps=1e-5, rope_theta=1e8),
}


def build(kind: str, rank: int = 0, train_small: bool = False, joint: bool = False):
    torch.manual_seed(0)
    kw = TINY[kind] | dict(vocab_size=50, action_gen=True, action_dim=8, num_embodiment_domains=4, sound_gen=False,
                           rope_axes_dim=(4, 2, 2))
    ref = Cosmos3OmniTransformer(**kw).float().eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.copy_(torch.randn_like(p) * 0.2 + (1.0 if p.ndim == 1 else 0.0))
    cfg = tw.C3Config(hidden=64, inter=96, heads=4, kv_heads=2, head_dim=16, layers=3, act=kw["hidden_act"],
                      eps=kw["rms_norm_eps"], qk_norm_for_text=kw["qk_norm_for_text"],
                      und_k_norm_for_gen=kw.get("use_und_k_norm_for_gen", False), rope_theta=kw["rope_theta"],
                      rope_axes=(4, 2, 2), action_dim=8, vocab=50)
    state = ref.state_dict()
    read = state.__getitem__
    ids = [3, 7, 11, 2, 40]
    text = tw.build_text_cache(cfg, read, ids, "cpu", torch.float32)
    store = tw.ResidentStore(cfg, [tw.flatten_layer(cfg, read, i, torch.float32) for i in range(cfg.layers)], "cpu")
    domain = 2
    act_w = state["action_proj_in.fc.weight"][domain].view(8, 64).T
    model = tw.GenModel(cfg, store, {n: state[n] for n in tw.small_names(cfg)}, text, len(ids), 8,
                        tw.LoraSet(cfg, rank) if rank else None, dtype=torch.float32, train_small=train_small,
                        action_init={"weight": act_w, "bias": state["action_proj_in.bias.weight"][domain]}, joint=joint)
    if joint:
        with torch.no_grad():
            model.act_out.weight.copy_(state["action_proj_out.fc.weight"][domain].view(64, 8).T)
            model.act_out.bias.copy_(state["action_proj_out.bias.weight"][domain])
    return ref, cfg, model, ids, domain


def reference_velocity(ref, cfg, ids, domain, xt, sigma, feats, fps, noisy_actions=False):
    """The call Cosmos3OmniPipeline makes for one clip in forward-dynamics mode, or in policy mode (noisy actions).
    -> velocity of the video, velocity of the actions (None if they are given)."""
    t, h, w = xt.shape[2], xt.shape[3] // 2, xt.shape[4] // 2
    n_text, n_vid, n_act = len(ids), t * h * w, feats.shape[1]
    text_ids, nxt = get_3d_mrope_ids_text_tokens(n_text, 0, use_float_positions=True)
    vid, _ = get_3d_mrope_ids_vae_tokens(t, h, w, nxt + 15000, True, fps=fps, base_fps=24.0, temporal_compression_factor=4)
    act, _ = get_3d_mrope_ids_vae_tokens(n_act, 1, 1, nxt + 15000, True, fps=fps, base_fps=24.0, temporal_compression_factor=1,
                                         base_temporal_compression_factor=4, start_frame_offset=1)
    noisy = torch.arange(1, t)
    act_noisy = torch.arange(n_act if noisy_actions else 0)
    out = ref(input_ids=torch.tensor(ids), text_indexes=torch.arange(n_text), position_ids=torch.cat([text_ids, vid, act], 1),
              und_len=n_text, sequence_length=n_text + n_vid + n_act, vision_tokens=[xt], vision_token_shapes=[(t, h, w)],
              vision_sequence_indexes=torch.arange(n_text, n_text + n_vid),
              vision_mse_loss_indexes=torch.arange(n_text + h * w, n_text + n_vid),
              vision_timesteps=torch.full(((t - 1) * h * w,), float(sigma) * 1000), vision_noisy_frame_indexes=[noisy],
              action_tokens=[feats[0]], action_token_shapes=[(n_act, 1, 1)],
              action_sequence_indexes=torch.arange(n_text + n_vid, n_text + n_vid + n_act),
              action_mse_loss_indexes=n_text + n_vid + act_noisy, action_timesteps=torch.full((len(act_noisy),), float(sigma) * 1000),
              action_noisy_frame_indexes=[act_noisy], action_domain_ids=[torch.tensor([domain])], return_dict=False)
    return out[0][0][:, :, 1:], out[2][0] if noisy_actions else None


class TowerTest(unittest.TestCase):
    def inputs(self, b=2):
        g = torch.Generator().manual_seed(1)
        return (torch.randn(b, 48, 3, 4, 6, generator=g), torch.tensor([0.3, 0.8])[:b], torch.randn(b, 16, 8, generator=g))

    def test_matches_diffusers(self):
        for kind in TINY:
            ref, cfg, model, ids, domain = build(kind)
            xt, sigma, feats = self.inputs()
            got = model.velocity(xt, sigma, feats, fps=30.0)
            with torch.no_grad():
                want = torch.cat([reference_velocity(ref, cfg, ids, domain, xt[i : i + 1], sigma[i], feats[i : i + 1], 30.0)[0]
                                  for i in range(2)])
            self.assertGreater(float(want.abs().mean()), 1e-3)
            self.assertLess(float((got - want).abs().max() / want.abs().max()), 1e-4, kind)

    def test_noisy_actions_match_diffusers(self):
        """One clip with given actions and one whose actions are noisy, in the same batch."""
        ref, cfg, model, ids, domain = build("nano", rank=2, joint=True)
        xt, sigma, feats = self.inputs()
        noisy, got = torch.tensor([False, True]), {}

        def loss_fn(v, v_act):
            got.update(video=v.detach(), action=v_act.detach())
            return v.pow(2).mean() + v_act[1].pow(2).mean()

        model.loss_backward(xt, sigma, feats, loss_fn, fps=30.0, noisy=noisy)
        self.assertGreater(float(model.act_out.weight.grad.abs().max()), 0)
        for i in range(2):
            with torch.no_grad():
                video, action = reference_velocity(ref, cfg, ids, domain, xt[i : i + 1], sigma[i], feats[i : i + 1], 30.0, bool(noisy[i]))
            self.assertLess(float((got["video"][i] - video[0]).abs().max() / video.abs().max()), 1e-4)
            if action is not None:
                self.assertEqual(action.reshape(16, 8).shape, got["action"][i].shape)
                self.assertLess(float((got["action"][i] - action.reshape(16, 8)).abs().max() / action.abs().max()), 1e-4)

    def test_pieces_of_a_larger_picture(self):
        """Two clips that show different parts: their tokens have the places of those parts, by hand and with autograd."""
        _, cfg, model, _, _ = build("nano", rank=4, train_small=True)
        with torch.no_grad():
            for p in model.lora.b.values():
                p.normal_(0, 0.05)
        corner = torch.tensor([[1, 2], [3, 0]])
        whole = [x[:-tw.ACTION_STEPS].unflatten(0, (3, 5, 6)) for x in model.rope(3, 5, 6, 30.0, corner.device)]
        for got, x in zip(model.places(3, 2, 3, 30.0, corner.device, ((5, 6), corner)), whole):
            for i, (top, left) in enumerate(corner.tolist()):
                self.assertTrue(torch.equal(got[i, :18].unflatten(0, (3, 2, 3)), x[:, top : top + 2, left : left + 3]))
                self.assertTrue(torch.equal(got[i, 18:], got[0, 18:]))
        xt, sigma, feats = self.inputs()
        seen, grads = {}, {}
        for by_hand in (True, False):
            model.by_hand = by_hand
            for name, piece in (("two", ((5, 6), corner)), ("same", ((5, 6), corner[:1].expand(2, -1))), ("none", None), ("all", ((2, 3), 0 * corner))):
                model.zero_grad(set_to_none=True)
                model.loss_backward(xt, sigma, feats, lambda v: seen.__setitem__((name, by_hand), v.detach().clone()) or v.pow(2).mean(), fps=30.0, piece=piece)
                grads[name, by_hand] = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            self.assertTrue(torch.equal(seen["none", by_hand], seen["all", by_hand]))
            self.assertLess(float((seen["two", by_hand][0] - seen["same", by_hand][0]).abs().max()), 1e-5)  # each clip has its own places
            self.assertGreater(float((seen["two", by_hand][1] - seen["same", by_hand][1]).abs().max()), 1e-4)
        for name in ("two", "none"):
            self.assertLess(float((seen[name, True] - seen[name, False]).abs().max()), 1e-4)
            for n, want in grads[name, False].items():
                self.assertLess(float((grads[name, True][n] - want).abs().max()), 1e-5 + 1e-4 * float(want.abs().max()), n)

    def test_layerwise_backward_equals_autograd(self):
        for kind, by_hand, keep in (("nano", True, 0), ("nano", True, 2), ("nano", False, 0), ("nano", False, 2), ("edge", False, 1)):
            _, cfg, model, _, _ = build(kind, rank=4, train_small=True)
            self.assertEqual(model.by_hand, kind == "nano")
            model.by_hand = by_hand
            with torch.no_grad():
                for p in model.lora.b.values():
                    p.normal_(0, 0.05)
            xt, sigma, feats = self.inputs()
            target = torch.randn(2, 48, 2, 4, 6, generator=torch.Generator().manual_seed(2))
            loss_fn = lambda v: (v.float() - target).pow(2).mean()
            loss = model.loss_backward(xt, sigma, feats, loss_fn, fps=30.0, keep=keep)
            got = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            model.zero_grad(set_to_none=True)
            cos, sin = model.rope(3, 2, 3, 30.0, xt.device)
            x = model.embed(xt, sigma, feats)
            for i in range(cfg.layers):
                x = model.layer(i, x, model.store.views[i], cos, sin)
            plain = loss_fn(model.head(x, 3, 2, 3))
            plain.backward()
            self.assertAlmostEqual(float(loss), float(plain), places=5)
            want = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
            self.assertEqual(set(got), set(want))
            self.assertIn("act_in.weight", want)
            for n in want:
                self.assertLess(float((got[n] - want[n]).abs().max()), 1e-5 + 1e-4 * float(want[n].abs().max()), n)


if __name__ == "__main__":
    unittest.main()
