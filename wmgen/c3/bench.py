"""Memory and speed of Cosmos3 LoRA training and sampling on this GPU with random weights (nothing is downloaded).

Streamed mode cycles through a few distinct RAM buffers, so the copies have the real volume without 13GB of RAM.

python -m wmgen.c3.bench --size 480 640 --batch 1 --rank 64
python -m wmgen.c3.bench --size 256 320 --batch 4 --rank 64 --store resident   (cards with 24GB or more)
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from wmgen.c3 import tower as tw

PRESETS = {
    "nano": tw.C3Config(),
    "edge": tw.C3Config(hidden=2048, inter=9216, heads=16, layers=28, act="relu2", eps=1e-5, qk_norm_for_text=False,
                        und_k_norm_for_gen=True, rope_theta=1e8, vocab=131072),
}


def random_model(cfg: tw.C3Config, store_kind: str, rank: int, device, distinct: int, slots: int, text_len: int = 160,
                 pin: bool = True) -> tw.GenModel:
    n = cfg.layer_numel()
    std = 0.02
    if store_kind == "stream":
        flats = [torch.empty(n, dtype=torch.bfloat16, pin_memory=pin).normal_(0, std) for _ in range(min(distinct, cfg.layers))]
        store = tw.StreamStore(cfg, [flats[i % len(flats)] for i in range(cfg.layers)], device, slots=slots)
    else:
        store = tw.ResidentStore(cfg, [torch.empty(n, dtype=torch.bfloat16, device=device).normal_(0, std)
                                       for _ in range(cfg.layers)], device)
    d = cfg.hidden
    shapes = {"proj_in.weight": (d, 192), "proj_in.bias": (d,), "proj_out.weight": (192, d), "proj_out.bias": (192,),
              "time_embedder.linear_1.weight": (d, 256), "time_embedder.linear_1.bias": (d,),
              "time_embedder.linear_2.weight": (d, d), "time_embedder.linear_2.bias": (d,)}
    small = {k: torch.randn(s) * std for k, s in shapes.items()}
    small |= {"norm_moe_gen.weight": torch.ones(d), "action_modality_embed": torch.zeros(d)}
    for i in range(cfg.layers):
        small |= {f"layers.{i}.{suffix}": torch.ones(dim) for suffix, dim in cfg.norms().values()}
    shape = (cfg.layers, text_len, cfg.kv_heads, cfg.head_dim)
    text = {"k": torch.randn(shape), "v": torch.randn(shape)}
    lora = tw.LoraSet(cfg, rank)
    return tw.GenModel(cfg, store, small, text, text_len, 18, lora, train_small=True).to(device)


def bench_vae(sizes: list[tuple[int, int]], batch: int, device) -> None:
    """Seconds per 17-frame clip for the Wan2.2 VAE (random weights, the released architecture)."""
    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan(base_dim=160, decoder_base_dim=256, z_dim=48, dim_mult=[1, 2, 4, 4], num_res_blocks=2,
                           attn_scales=[], temperal_downsample=[False, True, True], is_residual=True, in_channels=12,
                           out_channels=12, patch_size=2, scale_factor_spatial=16, scale_factor_temporal=4).to(device, torch.bfloat16).eval()
    for h, w in sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        x = torch.rand(batch, 3, 17, h, w, device=device, dtype=torch.bfloat16) * 2 - 1
        out = {"vae": [h, w], "batch": batch}
        try:
            with torch.no_grad():
                for name, fn, arg in (("encode", lambda v: vae.encode(v).latent_dist.mode(), x),
                                      ("decode", lambda z: vae.decode(z, return_dict=False)[0],
                                       torch.randn(batch, 48, 5, h // 16, w // 16, device=device, dtype=torch.bfloat16))):
                    fn(arg)
                    torch.cuda.synchronize()
                    t0 = time.time()
                    for _ in range(2):
                        fn(arg)
                    torch.cuda.synchronize()
                    out[f"{name}_s_per_clip"] = round((time.time() - t0) / 2 / batch, 3)
                    out[f"{name}_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                    torch.cuda.reset_peak_memory_stats()
        except torch.cuda.OutOfMemoryError as e:
            out["oom"] = str(e)[:120]
        print(json.dumps(out), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae", type=int, nargs="*", default=None, metavar="H W",
                    help="time the Wan2.2 VAE instead, at these sizes (pairs of height and width)")
    ap.add_argument("--model", choices=sorted(PRESETS), default="nano")
    ap.add_argument("--size", type=int, nargs=2, default=(480, 640))
    ap.add_argument("--batch", type=int, nargs="+", default=[1])
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--store", choices=["stream", "resident"], default="stream")
    ap.add_argument("--keep", type=int, default=0, help="layers that keep their graph instead of being recomputed")
    ap.add_argument("--slots", type=int, default=3)
    ap.add_argument("--distinct", type=int, default=4)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--no-pin", action="store_true", help="pageable RAM buffers through two pinned staging buffers")
    args = ap.parse_args()
    device = torch.device("cuda")
    if args.vae is not None:
        bench_vae(list(zip(args.vae[::2], args.vae[1::2])), args.batch[0], device)
        return
    cfg = PRESETS[args.model]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model = random_model(cfg, args.store, args.rank, device, args.distinct, args.slots, pin=not args.no_pin)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-5, fused=True)
    print(json.dumps({"model": args.model, "store": args.store, "size": args.size, "rank": args.rank,
                      "trainable_m": round(sum(p.numel() for p in params) / 1e6, 1), "build_s": round(time.time() - t0, 1),
                      "gib_after_build": round(torch.cuda.memory_allocated() / 2**30, 2)}), flush=True)
    if args.store == "stream" and not args.no_pin:  # raw copy speed: the lower bound for one pass over the layers
        torch.cuda.synchronize()
        t0 = time.time()
        for i in range(8):
            model.store.slots[i % args.slots].copy_(model.store.flats[i], non_blocking=True)
        torch.cuda.synchronize()
        gb = 8 * model.store.flats[0].numel() * 2 / 1e9
        print(json.dumps({"copy_gb_s": round(gb / (time.time() - t0), 1)}), flush=True)
    h, w = args.size[0] // 16, args.size[1] // 16
    for b in args.batch:
        torch.cuda.reset_peak_memory_stats()
        x0 = torch.randn(b, cfg.latent_channels, 5, h, w, device=device)
        feats = torch.randn(b, 16, 18, device=device)
        sigma = torch.full((b,), 0.5, device=device)
        target = torch.randn(b, cfg.latent_channels, 4, h, w, device=device)
        loss_fn = lambda v: (v.float() - target).pow(2).mean()
        try:
            for it in range(args.iters + 1):
                if it == 1:
                    torch.cuda.synchronize()
                    t0 = time.time()
                model.loss_backward(x0, sigma, feats, loss_fn, keep=args.keep)
            torch.cuda.synchronize()
            step = (time.time() - t0) / args.iters
            t0 = time.time()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            opt_s = time.time() - t0
            peak = torch.cuda.max_memory_allocated() / 2**30
            model.velocity(x0, sigma, feats)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(2):
                model.velocity(x0, sigma, feats)
            torch.cuda.synchronize()
            fwd = (time.time() - t0) / 2
            print(json.dumps({"batch": b, "train_s_per_clip": round(step / b, 3), "optimizer_s": round(opt_s, 2),
                              "forward_s_per_clip": round(fwd / b, 3), "peak_train_gib": round(peak, 2),
                              "reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
                              "gen_tokens": 5 * (h // 2) * (w // 2) + 16}), flush=True)
        except torch.cuda.OutOfMemoryError as e:
            opt.zero_grad(set_to_none=True)
            print(json.dumps({"batch": b, "oom": str(e)[:160]}), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
