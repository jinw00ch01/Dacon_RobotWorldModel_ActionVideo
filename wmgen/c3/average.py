"""One model from two trainings that share a beginning: the mean of what each adds to the released weights.

The product of a LoRA pair is not linear in the pair, so the pairs of both runs are put side by side: a = [a1; a2] and
b = [b1, b2] / 2 give exactly (b1 a1 + b2 a2) / 2, at twice the rank. The small modules are averaged number by number.
The result is an ordinary adapter for wmgen.c3.gen, wmgen.c3.follow and wmgen.c3.stage (docs/STATUS.md 33).

python -m wmgen.c3.average --adapters <n1>/adapter_0064000.pt <n2>/adapter_0128000.pt --out <n12>/adapter_0064000.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from wmgen.c3.train import parser, write

SAME = ("size", "shift", "action_input", "view", "fix_mirrored", "fix_wrist", "pose_dropout", "rough", "drawer", "solid", "joints")  # what sampling takes from the training


def average(states: list[dict]) -> dict:
    """States of wmgen.c3.train (their running averages) -> state of the mean model."""
    first, options = states[0], parser()
    for s in states[1:]:
        # a run from before an option existed was trained with its default, as in train.changed_settings
        pairs = {k: tuple(x["args"].get(k, options.get_default(k)) for x in (first, s)) for k in SAME}
        other = {k: (a, b) for k, (a, b) in pairs.items() if a != b}
        if other or set(first["ema"]) != set(s["ema"]):
            raise ValueError(f"these runs are different models: {other or sorted(set(first['ema']) ^ set(s['ema']))[:6]}")
    ema = {}
    for name in first["ema"]:
        parts = [s["ema"][name].float() for s in states]
        if name.startswith("lora.a."):
            ema[name] = torch.cat(parts, dim=0)
        elif name.startswith("lora.b."):
            ema[name] = torch.cat(parts, dim=1) / len(states)
        else:
            ema[name] = torch.stack(parts).mean(dim=0)
        ema[name] = ema[name].to(first["ema"][name].dtype)
    seen = [int(s["seen"]) for s in states]
    return {"ema": ema, "step": max(int(s["step"]) for s in states), "seen": max(seen),
            "args": {**first["args"], "rank": sum(int(s["args"]["rank"]) for s in states), "average_of_clips": seen}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapters", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    state = average([torch.load(p, map_location="cpu", weights_only=False) for p in args.adapters])
    state["args"]["average_of"] = [str(p) for p in args.adapters]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, state)
    print(json.dumps({"out": str(args.out), "of": state["args"]["average_of"], "clips": state["args"]["average_of_clips"],
                      "rank": state["args"]["rank"], "mb": round(args.out.stat().st_size / 1e6)}))


if __name__ == "__main__":
    main()
