"""Which GPU kernels does a training step spend its time in? For finding what to make faster next (docs/STATUS.md 44).

python -m wmgen.c3.kernels --adapter C:/Dacon/WM_Shared/c3/runs/n1/adapter_0001600.pt --latents C:/Dacon/WM_Shared/c3/latents_256x320 \
    --out C:/Dacon/WM_Shared/c3/kernels
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

from wmgen.c3 import byhand
from wmgen.c3 import tower as tw
from wmgen.c3 import weights as wt
from wmgen.c3.pose import ActionInput
from wmgen.c3.speed import timed
from wmgen.c3.train import load_trainable


def grouped(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scores=torch.float32) -> torch.Tensor:
    """tower.attend with plain products: the query heads that share a key head are more rows of the same product."""
    b, n, h, d = q.shape
    m, kv = k.shape[1:3]
    q = q.view(b, n, kv, -1, d).permute(0, 2, 1, 3, 4).reshape(b * kv, -1, d)
    k = k.permute(0, 2, 3, 1).reshape(b * kv, d, m)
    v = v.permute(0, 2, 1, 3).reshape(b * kv, m, d)
    s = torch.bmm(q, k, out_dtype=scores) if q.is_cuda and scores != q.dtype else torch.bmm(q.to(scores), k.to(scores))
    out = torch.bmm((s * d**-0.5).softmax(-1).to(v.dtype), v)
    return out.view(b, kv, n, -1, d).permute(0, 2, 1, 3, 4).reshape(b, n, h * d)


def profile(name: str, fn, out: Path, repeat: int = 5) -> dict:
    """Runs fn under the profiler: wall time, time in kernels, and the kernels and operations that take most of it."""
    from torch.profiler import ProfilerActivity

    fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        t = time.perf_counter()
        for _ in range(repeat):
            fn()
        torch.cuda.synchronize()
        wall = time.perf_counter() - t
    kernels: dict[str, list[float]] = {}
    for e in prof.profiler.kineto_results.events():
        if e.device_type() == torch.autograd.DeviceType.CUDA:
            kernels.setdefault(e.name(), []).append(e.duration_ns() / 1e6)
    (out / f"{name}.txt").write_text(
        prof.key_averages(group_by_input_shape=True).table(sort_by="self_cuda_time_total", row_limit=70, max_name_column_width=60,
                                                           max_shapes_column_width=110) + "\n\n"
        + "\n".join(f"{sum(v) / repeat:9.3f} ms  {len(v) / repeat:7.1f}x  {k[:200]}"
                    for k, v in sorted(kernels.items(), key=lambda kv: -sum(kv[1]))), encoding="utf-8")
    top = sorted(kernels.items(), key=lambda kv: -sum(kv[1]))[:14]
    return {"wall_ms": round(wall / repeat * 1000, 2), "kernel_ms": round(sum(map(sum, kernels.values())) / repeat, 2),
            "kernels": round(sum(map(len, kernels.values())) / repeat, 1),
            "top": {k[:90]: [round(sum(v) / repeat, 3), round(len(v) / repeat, 1)] for k, v in top}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", type=Path, default=None)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--latents", type=Path, required=True, help="folder written by --save-latents")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device, b = torch.device("cuda"), args.batch
    result: dict = {}

    def note(name: str, make) -> None:
        """One measurement; if it fails the others still run."""
        try:
            result[name] = make()
        except Exception:
            result[name] = traceback.format_exc()[-1500:]
            torch.cuda.empty_cache()
        print(json.dumps({name: result[name]}), flush=True)
        (args.out / "kernels.json").write_text(json.dumps(result, indent=1), encoding="utf-8")

    snapshot = wt.find_snapshot(args.snapshot)
    state = torch.load(args.adapter, map_location="cpu", weights_only=False)
    said, (height, width) = state["args"], state["args"]["size"]
    action_input = ActionInput.parse(said.get("action_input", "joints"))

    vae = wt.Vae(snapshot, device, parts="encode")
    frames = torch.randint(0, 256, (1, wt.FRAMES, height, width, 3), dtype=torch.uint8).pin_memory()
    note("vae, one clip", lambda: profile("vae", lambda: vae.encode(frames), args.out, 3))
    del vae
    torch.cuda.empty_cache()

    lora = tw.LoraSet(tw.C3Config.from_json(snapshot / "transformer" / "config.json"), said["rank"])
    model = wt.load_model(snapshot, height, width, device, "auto", lora, action_input, train_small=True, cache_dir=args.out,
                          view=said.get("view", wt.VIEW))
    load_trainable(model, state["ema"])
    cfg = model.cfg
    saved = torch.load(sorted(args.latents.glob("clips_*.pt"))[0], map_location="cpu", weights_only=True)
    x0 = saved["latents"][:b].to(device, torch.float32)
    feats = action_input.features(saved["actions"][:b]).to(device)
    noise = torch.randn(x0.shape, device=device, generator=torch.Generator(device).manual_seed(0))
    sigma = torch.linspace(0.2, 0.98, b, device=device)
    s = sigma.view(-1, 1, 1, 1, 1)
    xt = (1 - s) * x0 + s * noise
    xt[:, :, 0] = x0[:, :, 0]
    target = (noise - x0)[:, :, 1:]
    whole = lambda: model.loss_backward(xt, sigma, feats, lambda v: (v.float() - target).pow(2).mean())
    note("whole batch", lambda: profile("batch", whole, args.out, 2))
    model.zero_grad(set_to_none=True)

    cos, sin = model.rope(xt.shape[2], height // 32, width // 32, tw.FPS, device)
    model.store.plan([0])
    mats = model.store.get()
    x = model.embed(xt, sigma, feats).detach()
    rest = model.parts(0, mats, cos, sin)
    trace = byhand.forward(cfg, x, *rest)[1]
    note("forward", lambda: profile("forward", lambda: byhand.forward(cfg, x, *rest), args.out))
    note("backward", lambda: profile("backward", lambda: byhand.backward(cfg, x, trace, *rest), args.out))
    model.zero_grad(set_to_none=True)

    # the parts of a layer, one by one
    t = x.reshape(-1, cfg.hidden)
    wide = torch.randn(len(t), cfg.inter, device=device, dtype=x.dtype)
    low = {m: byhand.lower(lora, 0, m, x.dtype) for m in mats}
    c, sn = cos[:, None], sin[:, None]
    norms = model.norms(0)

    text_k, text_v = rest[4], rest[5]
    with torch.no_grad():
        h, kept = byhand.norm(t, norms["nin"], cfg.eps)
        large = {m: byhand.project(h, mats[m], low[m], 1.0) for m in ("q", "k", "v")}
        q, k, v, _, _ = byhand.heads(cfg, b, large, norms, c, sn)
        k, v = torch.cat([text_k.expand(b, -1, -1, -1), k], 1), torch.cat([text_v.expand(b, -1, -1, -1), v], 1)
    leaves = [a.detach().requires_grad_(True) for a in (q, k, v)]
    half = lambda *a: grouped(*a, torch.bfloat16)

    def both(attention) -> None:
        with torch.enable_grad():
            y = attention(*leaves)
        torch.autograd.grad(y, leaves, y.detach())

    def off(attention) -> float:
        exact = grouped(q.float(), k.float(), v.float())
        return round(float((attention(q, k, v).float() - exact).norm() / exact.norm()), 6)

    for name, fn in {
        "norm": lambda: byhand.norm(t, norms["nin"], cfg.eps), "norm back": lambda: byhand.norm_back(t, kept, norms["nin"]),
        "heads": lambda: byhand.heads(cfg, b, large, norms, c, sn), "turn q": lambda: byhand.turn(q, c, sn),
        "lower": lambda: [byhand.lower(lora, 0, m, x.dtype) for m in mats],
        "gate product": lambda: h @ mats["gate"].t(), "gate product as F.linear": lambda: F.linear(h, mats["gate"]),
        "gate product and lora": lambda: byhand.project(h, mats["gate"], low["gate"], 1.0),
        "gate product back": lambda: wide @ mats["gate"],
        "gate product back and lora": lambda: byhand.project_back(wide, h, mats["gate"], low["gate"], 1.0),
        "silu and times": lambda: F.silu(wide).mul_(wide),
        "attention": lambda: tw.attend(q, k, v), "attention, products": lambda: grouped(q, k, v),
        "attention, products in bf16": lambda: half(q, k, v), "attention and back": lambda: both(tw.attend),
        "attention and back, products": lambda: both(grouped), "attention and back, products in bf16": lambda: both(half)}.items():
        with torch.no_grad():
            note(f"ms: {name}", lambda: timed(fn, 20))
    for name, attention in {"attention": tw.attend, "attention, products": grouped, "attention, products in bf16": half}.items():
        with torch.no_grad():
            note(f"off from fp32: {name}", lambda: off(attention))
    free, whole_memory = torch.cuda.mem_get_info()
    note("memory", lambda: {"free_gib": round(free / 2**30, 2), "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)})


if __name__ == "__main__":
    main()
