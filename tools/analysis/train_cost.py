"""Memory, time and price of one LoRA training run per backbone and GPU (CPU only, random weights, 1-2 minutes).

The real diffusers modules are built with 1 and 2 blocks, one training sample is run through each under a FLOP counter
and saved-tensor hooks, and the per-block difference is extrapolated to the full depth. Time comes from the sample
times we measured with wmgen.train_cosmos_ac (gradient checkpointing on) and wmgen.latent_cache, scaled by FLOPs, so it
assumes the other models reach the same FLOP/s. A run is one pass over the clips: encoding each clip once with the
backbone's video autoencoder, then training on it. Numbers and prices used in docs/GPU_RENTAL.md; expect errors of
20-30%.

python tools/analysis/train_cost.py --samples 128000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from diffusers import AutoencoderKLWan, Cosmos3OmniTransformer, CosmosTransformer3DModel, WanTransformer3DModel
from peft import LoraConfig
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from third_party import convert_cosmos_to_diffusers as conv  # noqa: E402

BF16 = torch.bfloat16
FRAMES = 5  # latent frames of a 17-frame clip
# Architecture fields of the published transformer/config.json files (read 2026-12-25).
NANO = dict(hidden_size=4096, intermediate_size=12288, num_attention_heads=32, num_key_value_heads=8)
EDGE = dict(hidden_size=2048, intermediate_size=9216, num_attention_heads=16, num_key_value_heads=8, hidden_act="relu2",
            qk_norm_for_text=False, use_und_k_norm_for_gen=True, rms_norm_eps=1e-5, rope_theta=1e8)
WAN_5B = dict(patch_size=(1, 2, 2), num_attention_heads=24, attention_head_dim=128, in_channels=48, out_channels=48,
              text_dim=4096, freq_dim=256, ffn_dim=14336, cross_attn_norm=True, qk_norm="rms_norm_across_heads")
VAE_21 = {}  # diffusers defaults: 8x, 16 channels (Cosmos-Predict2.5)
VAE_22 = dict(base_dim=160, decoder_base_dim=256, z_dim=48, is_residual=True, in_channels=12, out_channels=12, patch_size=2,
              scale_factor_spatial=16, latents_mean=[0.0] * 48, latents_std=[1.0] * 48)  # 16x (Wan2.2-TI2V-5B, Cosmos3)

# Measured seconds per sample of the 2B model at 240x320 with checkpointing: STATUS 24 and EXPERIMENTS (v4_aug).
SECONDS_PER_SAMPLE = {"RTX 5060 8GB": 1.46, "A100 40GB": 0.304}
ENCODE_SECONDS = 1 / 2.2  # per clip on the RTX 5060, Wan2.1 autoencoder at 240x320, video decoding included (STATUS 15)
# Published training / generation benchmarks relative to the A100, and the price per hour: Hugging Face Jobs in dollars,
# Colab in compute units (100 units = $9.99; Google publishes no fixed rate, so the range users reported).
RELATIVE_TO_A100 = {"A100 40GB": (1.0, 1.0), "A100 80GB": (1.0, 1.1), "RTX PRO 6000 96GB": (1.37, 1.61), "H200 141GB": (2.3, 2.56)}
HF_USD = {"A100 80GB": 2.50, "RTX PRO 6000 96GB": 2.75, "H200 141GB": 5.00}
COLAB_UNITS = {"A100 40GB": (5.3, 11.5), "A100 80GB": (6.8, 13.1)}


def with_lora(model: torch.nn.Module, targets: str) -> torch.nn.Module:
    model.to(BF16).requires_grad_(False)
    model.add_adapter(LoraConfig(r=32, lora_alpha=32, target_modules=targets, init_lora_weights="gaussian"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return model


def cosmos_2b(layers: int, h: int, w: int):
    """Our backbone. h, w: latent size of the 8x Wan2.1 VAE."""
    cfg = dict(conv.TRANSFORMER_CONFIGS["Cosmos-2.5-Predict-Base-2B"], num_layers=layers)
    model = with_lora(CosmosTransformer3DModel(**cfg),
                      r".*transformer_blocks\.\d+\.(attn1\.(to_q|to_k|to_v|to_out\.0)|ff\.net\.0\.proj|ff\.net\.2)")
    kw = dict(hidden_states=torch.randn(1, 16, FRAMES, h, w, dtype=BF16),
              condition_mask=torch.zeros(1, 1, FRAMES, h, w, dtype=BF16),
              timestep=torch.full((1, 1, FRAMES, 1, 1), 0.5, dtype=BF16),
              encoder_hidden_states=torch.randn(1, 512, 100352, dtype=BF16),
              padding_mask=torch.zeros(1, 1, h * 8, w * 8, dtype=BF16), fps=4.0, return_dict=False)
    return model, lambda: model(**kw)[0]


def wan_5b(layers: int, h: int, w: int):
    """Wan2.2-TI2V-5B. h, w: latent size of the 16x Wan2.2 VAE."""
    model = with_lora(WanTransformer3DModel(num_layers=layers, **WAN_5B),
                      r".*blocks\.\d+\.(attn1\.(to_q|to_k|to_v|to_out\.0)|ffn\.net\.0\.proj|ffn\.net\.2)")
    kw = dict(hidden_states=torch.randn(1, 48, FRAMES, h, w, dtype=BF16),
              timestep=torch.full((1, FRAMES * h * w // 4), 500.0),
              encoder_hidden_states=torch.randn(1, 512, 4096, dtype=BF16), return_dict=False)
    return model, lambda: model(**kw)[0]


def cosmos3(layers: int, h: int, w: int, cfg: dict, text: int = 100, actions: int = 16):
    """Cosmos3 generating video from a first frame and 16 clean action tokens (forward dynamics); LoRA on the generator."""
    model = with_lora(Cosmos3OmniTransformer(num_hidden_layers=layers, action_gen=True, action_dim=64, vocab_size=1000, **cfg),
                      r".*layers\.\d+\.(self_attn\.(add_q_proj|add_k_proj|add_v_proj|to_add_out)"
                      r"|mlp_moe_gen\.(up_proj|gate_proj|down_proj))")
    per_frame = h * w // 4
    vision = torch.arange(text, text + FRAMES * per_frame)
    length = text + len(vision) + actions
    none = torch.empty(0, dtype=torch.long)
    kw = dict(input_ids=torch.randint(0, 1000, (text,)), text_indexes=torch.arange(text), und_len=text,
              sequence_length=length, position_ids=torch.arange(length).float().expand(3, length).clone(),
              vision_tokens=[torch.randn(1, 48, FRAMES, h, w, dtype=BF16)], vision_token_shapes=[(FRAMES, h // 2, w // 2)],
              vision_sequence_indexes=vision, vision_mse_loss_indexes=vision[per_frame:],
              vision_timesteps=torch.full((len(vision) - per_frame,), 500.0),
              vision_noisy_frame_indexes=[torch.arange(1, FRAMES)],
              action_tokens=[torch.randn(actions, 64, dtype=BF16)], action_token_shapes=[(actions, 1, 1)],
              action_sequence_indexes=torch.arange(length - actions, length), action_mse_loss_indexes=none,
              action_timesteps=torch.empty(0), action_noisy_frame_indexes=[none], action_domain_ids=[torch.tensor(5)])
    return model, lambda: model(**kw).sample[0]


# name -> (blocks, weights of the published checkpoint in bf16 GB, builder, clip to encode: (autoencoder, height, width))
RUNS = {
    "Cosmos-Predict2.5-2B 240x320 (v5)": (28, 4.1, lambda n: cosmos_2b(n, 30, 40), None),  # latents exist already
    "Cosmos-Predict2.5-2B 320x512": (28, 4.1, lambda n: cosmos_2b(n, 40, 64), (VAE_21, 320, 512)),
    "Cosmos3-Edge 480x640": (28, 6.7, lambda n: cosmos3(n, 30, 40, EDGE), (VAE_22, 480, 640)),
    "Wan2.2-TI2V-5B 480x640": (30, 10.0, lambda n: wan_5b(n, 30, 40), (VAE_22, 480, 640)),
    "Cosmos3-Nano 256x320": (36, 30.4, lambda n: cosmos3(n, 16, 20, NANO), (VAE_22, 256, 320)),
    "Cosmos3-Nano 480x640": (36, 30.4, lambda n: cosmos3(n, 30, 40, NANO), (VAE_22, 480, 640)),
}


def encode_flops(cfg: dict, height: int, width: int) -> int:
    """FLOP to encode one 17-frame clip (shapes only, on the meta device)."""
    with torch.device("meta"):
        vae = AutoencoderKLWan(**cfg)
        counter = FlopCounterMode(display=False)
        with torch.no_grad(), counter:
            vae.encode(torch.empty(1, 3, 17, height, width))
    return counter.get_total_flops()


def one_sample(model: torch.nn.Module, call) -> tuple[int, int, int]:
    """(forward FLOP, backward FLOP, bytes kept for the backward pass besides the weights)."""
    weights = {p.untyped_storage().data_ptr() for p in model.parameters()}
    seen: dict[int, int] = {}
    alive = []  # keeps every storage alive so an address is never reused

    def pack(x: torch.Tensor) -> torch.Tensor:
        s = x.untyped_storage()
        if s.data_ptr() not in weights:
            seen[s.data_ptr()] = s.nbytes()
        alive.append(x)
        return x

    counter = FlopCounterMode(display=False)
    with counter, torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        with torch.autocast("cpu", dtype=BF16):
            out = call()
        forward = counter.get_total_flops()
        out.float().pow(2).mean().backward()
    return forward, counter.get_total_flops() - forward, sum(seen.values())


def full_depth(build, blocks: int) -> list[float]:
    one, two = (one_sample(*build(n)) for n in (1, 2))
    return [a + (blocks - 1) * (b - a) for a, b in zip(one, two)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=128_000, help="training samples per run (v5: 16k steps x batch 8)")
    ap.add_argument("--only", default="", help="substring of the backbone names to run")
    args = ap.parse_args()
    torch.manual_seed(0)
    train, encode = {}, {}
    for name, (blocks, weights, build, clip) in RUNS.items():
        if args.only in name or name.endswith("(v5)"):
            fwd, bwd, saved = full_depth(build, blocks)
            train[name], encode[name] = (2 * fwd + bwd, fwd + bwd), encode_flops(*clip) if clip else 0
            print(f"{name:34s} forward {fwd / 1e12:5.1f} TFLOP  backward {bwd / 1e12:5.1f}  encode {encode[name] / 1e12:5.1f}  "
                  f"kept without checkpointing {saved / 2**30:5.1f} GiB/sample  weights {weights:4.1f} GB", flush=True)

    ours = train["Cosmos-Predict2.5-2B 240x320 (v5)"][0]  # FLOP of a sample in the measured runs
    speed = {"RTX 5060 8GB": (ours / SECONDS_PER_SAMPLE["RTX 5060 8GB"],) * 2}
    speed |= {gpu: tuple(ours / SECONDS_PER_SAMPLE["A100 40GB"] * r for r in rel) for gpu, rel in RELATIVE_TO_A100.items()}
    # The autoencoder reaches another FLOP/s than the transformer: measured on the RTX 5060, same GPU ratios.
    vae_factor = encode_flops(VAE_21, 240, 320) / ENCODE_SECONDS / speed["RTX 5060 8GB"][0]
    for name in train:
        print(f"\n{name}, {args.samples:,} samples")
        for gpu, (lo, hi) in speed.items():
            enc = [args.samples * encode[name] / (v * vae_factor) / 3600 for v in (hi, lo)]
            cells = [f"encoding {enc[0]:4.1f}-{enc[1]:4.1f} h"]
            for label, flops in zip(("checkpointing", "none"), train[name]):
                hours = [args.samples * flops / v / 3600 for v in (hi, lo)]
                cell = f"{label} {hours[0]:5.1f}-{hours[1]:5.1f} h"
                total = [e + h for e, h in zip(enc, hours)]
                if gpu in HF_USD:
                    cell += f" (${total[0] * HF_USD[gpu]:.0f}-{total[1] * HF_USD[gpu]:.0f})"
                if gpu in COLAB_UNITS:
                    cell += f" ({total[0] * COLAB_UNITS[gpu][0]:.0f}-{total[1] * COLAB_UNITS[gpu][1]:.0f} units)"
                cells.append(cell)
            print(f"  {gpu:18s} " + "   ".join(cells))
    print("\nprices and units include the encoding")


if __name__ == "__main__":
    main()
