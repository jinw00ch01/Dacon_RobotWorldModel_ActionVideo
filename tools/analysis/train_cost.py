"""Time, memory and price of one LoRA training run per backbone and GPU (CPU only, nothing is downloaded).

Seconds per clip come from the RTX 5060 (wmgen.c3.bench for Cosmos3, the running v5 job for the 2B model). Backbones and
sizes we have not timed are scaled by FLOPs from the nearest timed run: each model is built on the meta device with 1 and
2 blocks (Cosmos3 with our training code wmgen.c3, the others with diffusers), one training clip is run through both under
a FLOP counter and saved-tensor hooks, and the per-block difference is extrapolated to the full depth. Other GPUs are
scaled from our Colab A100 runs. A run is one pass over the clips: encoding each clip once with the backbone's video
autoencoder, then training on it. Numbers and prices used in docs/GPU_RENTAL.md; expect errors of 20-30% on GPUs we have
not timed.

python tools/analysis/train_cost.py --clips 64000
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import torch
from diffusers import AutoencoderKLWan, CosmosTransformer3DModel, WanTransformer3DModel
from peft import LoraConfig
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from third_party import convert_cosmos_to_diffusers as conv  # noqa: E402
from wmgen.c3.bench import PRESETS, random_model  # noqa: E402

BF16 = torch.bfloat16
FRAMES = 5  # latent frames of a 17-frame clip
# Architecture fields of the published transformer/config.json file (read 2026-12-25).
WAN_5B = dict(patch_size=(1, 2, 2), num_attention_heads=24, attention_head_dim=128, in_channels=48, out_channels=48,
              text_dim=4096, freq_dim=256, ffn_dim=14336, cross_attn_norm=True, qk_norm="rms_norm_across_heads")
VAE_21 = {}  # diffusers defaults: 8x, 16 channels (Cosmos-Predict2.5)
VAE_22 = dict(base_dim=160, decoder_base_dim=256, z_dim=48, is_residual=True, in_channels=12, out_channels=12, patch_size=2,
              scale_factor_spatial=16, latents_mean=[0.0] * 48, latents_std=[1.0] * 48)  # 16x (Wan2.2-TI2V-5B, Cosmos3)

# Measured on the RTX 5060, seconds per clip with every block recomputed in the backward pass (2026-12-25).
V5, NANO, NANO_VGA = "Cosmos-Predict2.5-2B 240x320 (v5)", "Cosmos3-Nano 256x320", "Cosmos3-Nano 480x640"
ULTRA_SECONDS = {V5: 1.58,  # the v5 job: 12.6 s per step of 8 clips, auxiliary loss included (STATUS 25)
                 NANO: 0.88, NANO_VGA: 3.6}  # wmgen.c3.bench, rank 64, weights streamed from RAM, batch 4 and 1
ENCODE_SECONDS = 0.28  # Wan2.2 autoencoder at 256x320; 288x384 took 0.38 and 480x640 1.04, as the FLOPs predict
A100_OVER_ULTRA = 1.46 / 0.304  # the 2B model: STATUS 24 against Colab's A100 40GB (EXPERIMENTS, v4_aug)
# Speed relative to the A100 40GB: published training and generation benchmarks; the L4 is 0.39 by its data sheet and
# often lower because of its 72 W limit. Prices per hour: Hugging Face Jobs in dollars, Colab in compute units
# (100 units = $9.99; Google publishes no fixed rate, so the widest range of the two lists of user reports linked in
# docs/GPU_RENTAL.md section 4; Colab's G4 is the RTX PRO 6000).
RELATIVE_TO_A100 = {"RTX 5060 8GB": (1 / A100_OVER_ULTRA,) * 2, "L4 24GB": (0.25, 0.40), "A100 40GB": (1.0, 1.0),
                    "A100 80GB": (1.0, 1.1), "RTX PRO 6000 96GB": (1.37, 1.61), "H200 141GB": (2.3, 2.56)}
HF_USD = {"A100 80GB": 2.50, "RTX PRO 6000 96GB": 2.75, "H200 141GB": 5.00}
COLAB_UNITS = {"L4 24GB": (1.5, 4.8), "A100 40GB": (5.3, 15.0), "A100 80GB": (6.8, 15.0), "RTX PRO 6000 96GB": (9.0, 11.0)}


def gpu_attention(query, key, value, *args, **kwargs):
    """The kernel a GPU would pick. Meta tensors take the fallback, which also keeps the attention matrix."""
    return torch.ops.aten._scaled_dot_product_flash_attention(query, key, value)[0]


def step_of(model: torch.nn.Module, targets: str, kw: dict):
    """(weights, one training step that keeps its graph, one forward pass) of a diffusers transformer with LoRA."""
    model.to(BF16).requires_grad_(False)
    model.add_adapter(LoraConfig(r=32, lora_alpha=32, target_modules=targets, init_lora_weights="gaussian"))

    def forward():
        return model(**kw, return_dict=False)[0]

    return list(model.parameters()), lambda: forward().float().pow(2).mean().backward(), torch.no_grad()(forward)


def cosmos_2b(layers: int, h: int, w: int):
    """Our backbone. h, w: latent size of the 8x Wan2.1 VAE."""
    cfg = dict(conv.TRANSFORMER_CONFIGS["Cosmos-2.5-Predict-Base-2B"], num_layers=layers)
    return step_of(CosmosTransformer3DModel(**cfg),
                   r".*transformer_blocks\.\d+\.(attn1\.(to_q|to_k|to_v|to_out\.0)|ff\.net\.0\.proj|ff\.net\.2)",
                   dict(hidden_states=torch.randn(1, 16, FRAMES, h, w, dtype=BF16),
                        condition_mask=torch.zeros(1, 1, FRAMES, h, w, dtype=BF16),
                        timestep=torch.full((1, 1, FRAMES, 1, 1), 0.5, dtype=BF16),
                        encoder_hidden_states=torch.randn(1, 512, 100352, dtype=BF16),
                        padding_mask=torch.zeros(1, 1, h * 8, w * 8, dtype=BF16), fps=4.0))


def wan_5b(layers: int, h: int, w: int):
    """Wan2.2-TI2V-5B. h, w: latent size of the 16x Wan2.2 VAE."""
    return step_of(WanTransformer3DModel(num_layers=layers, **WAN_5B),
                   r".*blocks\.\d+\.(attn1\.(to_q|to_k|to_v|to_out\.0)|ffn\.net\.0\.proj|ffn\.net\.2)",
                   dict(hidden_states=torch.randn(1, 48, FRAMES, h, w, dtype=BF16),
                        timestep=torch.full((1, FRAMES * h * w // 4), 500.0),
                        encoder_hidden_states=torch.randn(1, 512, 4096, dtype=BF16)))


def cosmos3(layers: int, h: int, w: int, preset: str):
    """The video half of Cosmos3 with cached text, as we train it (wmgen.c3). h, w: latent size of the 16x Wan2.2 VAE."""
    model = random_model(replace(PRESETS[preset], layers=layers), "resident", 64, "meta", 1, 1)
    clip = torch.randn(1, 48, FRAMES, h, w), torch.full((1,), 0.5), torch.randn(1, 16, 18)
    weights = [*model.parameters(), *(m for v in model.store.views for m in v.values())]
    with torch.device("cpu"):  # the positions need real numbers
        rope = [t.to("meta") for t in model.rope(FRAMES, h // 2, w // 2, 30.0, torch.device("cpu"))]
    model.rope = lambda *_: rope
    return (weights, lambda: model.loss_backward(*clip, lambda v: v.float().pow(2).mean(), keep=layers),
            lambda: model.velocity(*clip))


# name -> (blocks, builder, clip to encode: (autoencoder, height, width), the timed run its seconds are scaled from)
RUNS = {
    V5: (28, lambda n: cosmos_2b(n, 30, 40), None, V5),  # latents exist already
    "Cosmos-Predict2.5-2B 320x512": (28, lambda n: cosmos_2b(n, 40, 64), (VAE_21, 320, 512), V5),
    "Wan2.2-TI2V-5B 480x640": (30, lambda n: wan_5b(n, 30, 40), (VAE_22, 480, 640), V5),
    "Cosmos3-Edge 480x640": (28, lambda n: cosmos3(n, 30, 40, "edge"), (VAE_22, 480, 640), NANO),
    NANO: (36, lambda n: cosmos3(n, 16, 20, "nano"), (VAE_22, 256, 320), NANO),
    "Cosmos3-Nano 320x416": (36, lambda n: cosmos3(n, 20, 26, "nano"), (VAE_22, 320, 416), NANO),
    NANO_VGA: (36, lambda n: cosmos3(n, 30, 40, "nano"), (VAE_22, 480, 640), NANO_VGA),
}


def flops(call) -> int:
    counter = FlopCounterMode(display=False)
    with counter:
        call()
    return counter.get_total_flops()


@torch.no_grad()
def encode_flops(cfg: dict, height: int, width: int) -> int:
    """FLOP to encode one 17-frame clip."""
    vae = AutoencoderKLWan(**cfg)
    return flops(lambda: vae.encode(torch.empty(1, 3, 17, height, width)))


def one_clip(weights: list[torch.Tensor], step, forward) -> tuple[int, int, int, int]:
    """(FLOP of a step that recomputes every block, FLOP of one that keeps them all, bytes kept, bytes of frozen weights)."""
    own = {w.untyped_storage()._cdata for w in weights}
    kept = {}  # holds every storage, so an address is never reused

    def pack(x: torch.Tensor) -> torch.Tensor:
        s = x.untyped_storage()
        if s._cdata not in own:
            kept[s._cdata] = s
        return x

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        keep = flops(step)
    return keep + flops(forward), keep, sum(s.nbytes() for s in kept.values()), sum(2 * w.numel() for w in weights if not w.requires_grad)


def full_depth(build, blocks: int) -> list[float]:
    one, two = (one_clip(*build(n)) for n in (1, 2))
    return [a + (blocks - 1) * (b - a) for a, b in zip(one, two)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=64_000, help="clips per run (the model of submission 5 saw 64,000)")
    ap.add_argument("--only", default="", help="substring of the backbone names to print")
    args = ap.parse_args()
    cost, encode = {}, {}
    torch.nn.functional.scaled_dot_product_attention = gpu_attention
    with torch.device("meta"):
        for name, (blocks, build, clip, _) in RUNS.items():
            if args.only in name or name in ULTRA_SECONDS:
                recompute, keep, kept, frozen = full_depth(build, blocks)
                cost[name], encode[name] = (recompute, keep), encode_flops(*clip) if clip else 0
                print(f"{name:34s} training {recompute / 1e12:5.1f} TFLOP per clip, {keep / 1e12:5.1f} if every block is kept "
                      f"({kept / 2**30:4.1f} GiB per clip)   encoding {encode[name] / 1e12:4.1f}   weights {frozen / 1e9:4.1f} GB")

    for name, (*_, base) in RUNS.items():
        if args.only not in name:
            continue
        train = [ULTRA_SECONDS[base] * f / cost[base][0] for f in cost[name]]  # RTX 5060 seconds per clip
        enc = ENCODE_SECONDS * encode[name] / encode[NANO]
        print(f"\n{name}, {args.clips:,} clips")
        for gpu, (slow, fast) in RELATIVE_TO_A100.items():
            hours = lambda seconds: [args.clips * seconds / (A100_OVER_ULTRA * r) / 3600 for r in (fast, slow)]
            cells = ["encoding {:5.1f}-{:5.1f} h".format(*hours(enc))]
            for label, seconds in zip(("recompute", "keep"), train):
                total = hours(enc + seconds)
                cell = f"with {label} {total[0]:5.1f}-{total[1]:5.1f} h"
                if gpu in HF_USD:
                    cell += f" ${total[0] * HF_USD[gpu]:.0f}-{total[1] * HF_USD[gpu]:.0f}"
                if gpu in COLAB_UNITS:
                    cell += f" {total[0] * COLAB_UNITS[gpu][0]:.0f}-{total[1] * COLAB_UNITS[gpu][1]:.0f} units"
                cells.append(cell)
            print(f"  {gpu:18s} " + "   ".join(cells))
    print("\nhours, prices and units of a run include the encoding")


if __name__ == "__main__":
    main()
