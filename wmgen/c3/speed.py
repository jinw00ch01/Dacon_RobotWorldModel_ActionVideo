"""Is the hand-written backward pass (wmgen.c3.byhand) right and faster on this GPU, with the released weights and real clips?

1. Gradients of one training batch by hand against autograd. Both round to bf16 in a different order, so they are not equal
   bit for bit. The yardstick is autograd against itself with the batch cut in two, which also only rounds differently.
   What layers hold on to instead of computing it again must not change a single bit.
2. Seconds per clip of the whole training step (VAE, forward, backward, optimizer) with each way.
3. Single operations of one layer, and the VAE with other settings of cuDNN.

python -m wmgen.c3.speed --adapter C:/Dacon/WM_Shared/c3/runs/n1/adapter_0001600.pt --latents C:/Dacon/WM_Shared/c3/latents_256x320 \
    --out C:/Dacon/WM_Shared/c3/speed
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from wmgen.c3 import byhand
from wmgen.c3 import tower as tw
from wmgen.c3 import weights as wt
from wmgen.c3.pose import ActionInput
from wmgen.c3.train import auto_keep, load_trainable


def flat_grads(model: tw.GenModel) -> dict[str, torch.Tensor]:
    out = {n: p.grad.detach().to("cpu", copy=True) for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return out


def distance(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> dict:
    """Relative distance of all gradients together, and the median and the largest over the single parameters."""
    if set(a) != set(b):
        raise SystemExit(f"different parameters got a gradient: {sorted(set(a) ^ set(b))[:4]}")
    off = {n: float((a[n] - b[n]).norm()) for n in b}
    size = {n: float(b[n].norm()) for n in b}
    total = sum(s * s for s in size.values()) ** 0.5
    each = {n: off[n] / max(size[n], 1e-12) for n in b}
    worst = max(each, key=each.get)
    return {"all": round(sum(o * o for o in off.values()) ** 0.5 / total, 5),
            "median": round(sorted(each.values())[len(each) // 2], 5), "largest": round(each[worst], 5), "where": worst}


def timed(fn, repeat: int) -> float:
    """Milliseconds per call after one call to warm up."""
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(repeat):
        fn()
    torch.cuda.synchronize()
    return round((time.perf_counter() - t) / repeat * 1000, 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", type=Path, default=None)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--latents", type=Path, required=True, help="folder written by --save-latents")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=3, help="timed optimizer steps of two batches")
    ap.add_argument("--keep", type=int, nargs="*", default=[8, 12, 16], help="numbers of holding layers to time")
    ap.add_argument("--reserve-gib", type=float, default=0.6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device, b = torch.device("cuda"), args.batch
    result: dict = {"gpu": torch.cuda.get_device_name(0), "batch": b}

    def note(name: str, value) -> None:
        result[name] = value
        print(json.dumps({name: value}), flush=True)
        (args.out / "speed.json").write_text(json.dumps(result, indent=1), encoding="utf-8")

    snapshot = wt.find_snapshot(args.snapshot)
    state = torch.load(args.adapter, map_location="cpu", weights_only=False)
    said, (height, width) = state["args"], state["args"]["size"]
    action_input = ActionInput.parse(said.get("action_input", "joints"))
    lora = tw.LoraSet(tw.C3Config.from_json(snapshot / "transformer" / "config.json"), said["rank"])
    vae = wt.Vae(snapshot, device, parts="encode")
    model = wt.load_model(snapshot, height, width, device, "auto", lora, action_input, train_small=True, cache_dir=args.out,
                          view=said.get("view", wt.VIEW))
    load_trainable(model, state["ema"])
    cfg = model.cfg
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.0, weight_decay=0.0, fused=True)

    saved = torch.load(sorted(args.latents.glob("clips_*.pt"))[0], map_location="cpu", weights_only=True)
    x0 = saved["latents"][: 2 * b].to(device, torch.float32)
    feats = action_input.features(saved["actions"][: 2 * b]).to(device)
    noise = torch.randn(x0.shape, device=device, generator=torch.Generator(device).manual_seed(0))
    sigma = torch.linspace(0.2, 0.98, 2 * b, device=device)
    s = sigma.view(-1, 1, 1, 1, 1)
    xt = (1 - s) * x0 + s * noise
    xt[:, :, 0] = x0[:, :, 0]
    target = (noise - x0)[:, :, 1:]

    def run(part: slice, share: float, keep: int = 0) -> float:
        loss = lambda v: (v.float() - target[part]).pow(2).mean() * share
        return float(model.loss_backward(xt[part], sigma[part], feats[part], loss, keep=keep))

    model.by_hand = False
    losses = {"autograd": run(slice(0, b), 1)}
    want = flat_grads(model)
    losses["autograd, two halves"] = sum(run(slice(i, i + b // 2), 0.5) for i in (0, b // 2))
    halves = distance(flat_grads(model), want)
    model.by_hand = True
    losses["by hand"] = run(slice(0, b), 1)
    ours = flat_grads(model)
    losses["by hand, 8 layers hold"] = run(slice(0, b), 1, keep=8)
    again = flat_grads(model)
    note("loss", losses)
    note("gradients", {"autograd, two halves": halves, "by hand": distance(ours, want),
                       "holding changes nothing": all(torch.equal(ours[n], again[n]) for n in ours)})
    del want, ours, again

    frames = torch.randint(0, 256, (2 * b, wt.FRAMES, height, width, 3), dtype=torch.uint8).pin_memory()

    def step(keep: int) -> list[float]:
        """Seconds of the VAE, of forward and backward, and of the optimizer for two batches."""
        took = [0.0, 0.0, 0.0]
        for i in (0, b):
            t0 = time.perf_counter()
            vae.encode(frames[i : i + b])
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            run(slice(i, i + b), 0.5, keep)
            torch.cuda.synchronize()
            took[0] += t1 - t0
            took[1] += time.perf_counter() - t1
        t = time.perf_counter()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        took[2] = time.perf_counter() - t
        return took

    speeds = []
    for by_hand, keep in [(False, 0), (True, 0), *((True, k) for k in args.keep), (True, -1), (False, 0)]:
        model.by_hand = by_hand
        row = {"by_hand": by_hand, "keep": keep}
        try:
            if keep < 0:
                row["keep"] = keep = auto_keep(model, opt, b, xt.shape[2] * (height // 32) * (width // 32) + tw.ACTION_STEPS, args.reserve_gib)
                row["auto"] = args.reserve_gib
            torch.cuda.empty_cache()
            step(keep)
            torch.cuda.reset_peak_memory_stats()
            tries = torch.cuda.memory_stats().get("num_alloc_retries", 0)
            took = torch.tensor([step(keep) for _ in range(args.steps)]).mean(0) / (2 * b)
            free, whole = torch.cuda.mem_get_info()
            row |= {"s_per_clip": round(float(took.sum()), 3), "vae": round(float(took[0]), 3), "model": round(float(took[1]), 3),
                    "optimizer": round(float(took[2]), 3), "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    "reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2), "free_gib": round(free / 2**30, 2),
                    "alloc_retries": torch.cuda.memory_stats().get("num_alloc_retries", 0) - tries}
        except torch.cuda.OutOfMemoryError as e:
            opt.zero_grad(set_to_none=True)
            row["oom"] = str(e)[:120]
        speeds.append(row)
        print(json.dumps(row), flush=True)
    note("speed", speeds)
    torch.cuda.empty_cache()

    # one layer alone
    tokens = xt.shape[2] * (height // 32) * (width // 32) + tw.ACTION_STEPS
    cos, sin = model.rope(xt.shape[2], height // 32, width // 32, tw.FPS, device)
    order = list(range(cfg.layers))

    def only_copy() -> None:
        model.store.plan(order)
        for _ in order:
            model.store.get()
            model.store.done()

    note("ms to bring one layer's weights", round(timed(only_copy, 1) / cfg.layers, 2))
    model.store.plan([0])
    mats = model.store.get()
    x = model.embed(xt[:b], sigma[:b], feats[:b]).detach()
    rest = model.parts(0, mats, cos, sin)
    h, wide = x.reshape(-1, cfg.hidden), torch.randn(b * tokens, cfg.inter, device=device, dtype=x.dtype)
    trace = byhand.forward(cfg, x, *rest)[1]
    held = byhand.forward(cfg, x, *rest, keep=True)[1]

    def by_autograd(back: bool) -> None:
        xi = x.clone().requires_grad_(back)
        with torch.set_grad_enabled(back):
            y = model.layer(0, xi, mats, cos, sin)
        if back:
            y.backward(x)

    @torch.no_grad()
    def product(a: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return a @ w

    note("ms of one layer", {
        "gate products forward, 2 of": timed(lambda: product(h, mats["gate"].t()), 20), "backward, 3 of": timed(lambda: product(wide, mats["gate"]), 20),
        "q product": timed(lambda: product(h, mats["q"].t()), 20),
        "forward by hand": timed(lambda: byhand.forward(cfg, x, *rest), 10),
        "backward by hand": timed(lambda: byhand.backward(cfg, x, trace, *rest), 10),
        "backward by hand, outputs held": timed(
            lambda: byhand.backward(cfg, x, byhand.Trace(held.x, held.mid, dict(held.large)), *rest), 10),
        "forward, autograd off": timed(lambda: by_autograd(False), 10), "forward and backward, autograd": timed(lambda: by_autograd(True), 10)})
    model.zero_grad(set_to_none=True)
    del trace, held, h, wide, x
    model.store.done()
    torch.cuda.empty_cache()

    # the VAE
    clips = frames[:b]
    first = vae.encode(clips)
    row = {"as it is": timed(lambda: vae.encode(clips), 2) / b}
    torch.backends.cudnn.benchmark = True
    row["cudnn picks"] = timed(lambda: vae.encode(clips), 2) / b
    for m in vae.vae.modules():
        if isinstance(m, torch.nn.Conv3d):
            m.to(memory_format=torch.channels_last_3d)
    second = vae.encode(clips)
    row["channels last too"] = timed(lambda: vae.encode(clips), 2) / b
    row["change of the latents"] = round(float((second - first).pow(2).mean().sqrt()), 5)
    note("ms of the VAE per clip", row)


if __name__ == "__main__":
    main()
