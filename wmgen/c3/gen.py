"""Videos from a trained Cosmos3 adapter, written in the layout of wmgen.gen_cosmos_ac (holdout or eval folders).

python -m wmgen.c3.gen --adapter C:/Dacon/WM_Shared/c3/runs/n1/adapter_0064000.pt --eval-root C:/Dacon/WM_Shared/holdout_v1 \
    --out C:/Dacon/WM_Shared/c3/holdout/n1_g3/videos --guidance 3 --abs-mode auto

--guidance g samples with v + g (v - v_null), where v_null sees zero action features (0: off), as in wmgen.gen_cosmos_ac.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from wmgen.actions import FEATURES_PER_STEP, action_features
from wmgen.c3 import clips as cl
from wmgen.c3 import tower as tw
from wmgen.c3 import weights as wt
from wmgen.c3.train import load_trainable
from wmgen.offset_route import ENVELOPES, load_envelope, routed_joints
from wmgen.video_io import NUM_FRAMES, write_mp4

LATENT_FRAMES = 1 + (cl.CLIP - 1) // tw.TEMPORAL


@torch.no_grad()
def sample(model: tw.GenModel, first: torch.Tensor, feats: torch.Tensor, steps: int, shift: float, guidance: float,
           seed: int) -> torch.Tensor:
    """first (B, C, 1, h, w) clean latents of the given images -> (B, C, T, h, w). Every clip starts from the same noise."""
    b, c, _, h, w = first.shape
    noise = torch.randn(c, LATENT_FRAMES - 1, h, w, generator=torch.Generator().manual_seed(seed)).to(first)
    x = noise.expand(b, -1, -1, -1, -1)
    scheduler = wt.make_scheduler(steps, shift)
    for t in scheduler.timesteps:
        lat = torch.cat([first, x], dim=2)
        sigma = torch.full((b,), float(t) / 1000, device=first.device)
        if guidance:
            v, null = model.velocity(lat.repeat(2, 1, 1, 1, 1), sigma.repeat(2), torch.cat([feats, torch.zeros_like(feats)])).float().chunk(2)
            v = v + guidance * (v - null)
        else:
            v = model.velocity(lat, sigma, feats).float()
        x = scheduler.step(v, t, x, return_dict=False)[0]
    return torch.cat([first, x], dim=2)


@torch.no_grad()
def generate(model: tw.GenModel, vae: wt.Vae, images: list[np.ndarray], feats: torch.Tensor, height: int, width: int,
             steps: int, shift: float, guidance: float, seed: int) -> list[np.ndarray]:
    """One 16-frame uint8 video per image; frame 0 is the image itself."""
    small = torch.from_numpy(np.stack([cl.resize_clip(im[None], height, width) for im in images]))
    lat = sample(model, vae.encode(small), feats.to(vae.device), steps, shift, guidance, seed)
    videos = []
    for image, video in zip(images, vae.decode(lat)):
        frames = F.interpolate(video[:, :NUM_FRAMES].transpose(0, 1), size=image.shape[:2], mode="bicubic", align_corners=False)
        frames = ((frames.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        frames[0] = image
        videos.append(frames)
    return videos


def load_adapted(snapshot: Path, adapter: Path, device, store: str, size: tuple[int, int] | None, cache_dir: Path):
    """-> model, saved state, (height, width)."""
    state = torch.load(adapter, map_location="cpu", weights_only=False)
    height, width = size or state["args"]["size"]
    cfg = tw.C3Config.from_json(snapshot / "transformer" / "config.json")
    model = wt.load_model(snapshot, height, width, device, store, tw.LoraSet(cfg, int(state["args"]["rank"])), FEATURES_PER_STEP,
                          cache_dir=cache_dir)
    load_trainable(model, state["ema"])
    return model.eval(), state, (height, width)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", type=Path, default=None, help="default: the pinned weights in the Hugging Face cache")
    ap.add_argument("--adapter", type=Path, required=True, help="adapter_<clips>.pt or resume.pt of wmgen.c3.train")
    ap.add_argument("--eval-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, nargs=2, default=None, metavar=("H", "W"), help="default: as trained")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--shift", type=float, default=None, help="default: as trained")
    ap.add_argument("--guidance", type=float, default=0.0)
    ap.add_argument("--abs-mode", choices=["keep", "auto", "rel"], default="keep",
                    help="keep: absolute reading as trained; auto: relative for joints outside the training envelope "
                         "(wmgen.offset_route, sub5 rule); rel: relative for every joint")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--store", choices=["auto", "resident", "stream"], default="auto")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device)
    snapshot = wt.find_snapshot(args.snapshot)
    args.out.mkdir(parents=True, exist_ok=True)
    model, state, (height, width) = load_adapted(snapshot, args.adapter, device, args.store, args.size, args.adapter.parent)
    shift = args.shift if args.shift is not None else float(state["args"]["shift"])
    vae = wt.Vae(snapshot, device, torch.bfloat16 if device.type == "cuda" else torch.float32)
    env = load_envelope(ENVELOPES["sub5"]) if args.abs_mode == "auto" else None
    paths = sorted((args.eval_root / "images").glob("*.png"))[: args.limit or None]
    todo = [p for p in paths if not (args.out / f"{p.stem}.mp4").exists()]
    routed, t0 = {}, time.time()
    for i in range(0, len(todo), args.batch):
        chunk = todo[i : i + args.batch]
        images = [np.asarray(Image.open(p).convert("RGB")) for p in chunk]
        feats = []
        for p in chunk:
            actions = np.load(args.eval_root / "actions" / f"{p.stem}.npy")
            rel = None
            if args.abs_mode == "rel":
                rel = np.ones(actions.shape[-1], bool)
            elif env is not None:
                rel = routed_joints(actions, env)
                if rel.any():
                    routed[p.stem] = [int(j) for j in np.flatnonzero(rel)]
            feats.append(action_features(actions, rel))
        videos = generate(model, vae, images, torch.stack(feats), height, width, args.steps, shift, args.guidance, args.seed)
        for p, frames in zip(chunk, videos):
            write_mp4(frames, args.out / f"{p.stem}.mp4")
    stats = {"adapter": str(args.adapter), "adapter_step": state["step"], "adapter_clips": state["seen"], "steps": args.steps,
             "shift": shift, "guidance": args.guidance, "seed": args.seed, "abs_mode": args.abs_mode, "routed": routed,
             "size": [height, width], "n": len(todo), "batch": args.batch,
             "sec_per_sample": round((time.time() - t0) / len(todo), 2) if todo else None,
             "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else 0}
    if todo:  # a resume that generated nothing keeps the earlier stats
        (args.out.parent / "gen_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
