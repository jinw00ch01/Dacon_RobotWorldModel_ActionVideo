"""Does the untouched release follow our robot when the commands come in its own action format (wmgen.c3.pose)?

On fixed training clips and fixed noise it measures the velocity error of the release, without any training, for several
ways of writing the same motion. The controls: no motion input at all, a robot that stands still, and the motion turned
around. A way of writing is understood if its error is lower than theirs. Nothing is trained and no holdout clip is used.

The registered choice (docs/STATUS.md 28): of the ways that give the true motion, the one with the lowest error at the
places that move. It is only used if it beats each control by more than two standard errors of the paired difference.

python -m wmgen.c3.zeroshot --latents C:/Dacon/WM_Shared/c3/latents_256x320 --plan C:/Dacon/WM_Shared/c3/runs/n1_a/plan.npz \
    --out C:/Dacon/WM_Shared/c3/zeroshot
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from wmgen.c3 import pose as ps
from wmgen.c3 import tower as tw
from wmgen.c3 import weights as wt
from wmgen.c3.reader import relative_z
from wmscore.data import load_action_stats

SIZE = (256, 320)
BRIDGE, DROID, UR, FRACTAL = "bridge_orig_lerobot", "droid_lerobot", "robomind-ur", "fractal"


@dataclass(frozen=True)
class Way:
    robot: str = BRIDGE
    scale: bool = True
    roll: float | None = -90.0
    motion: str = "own"  # own, none (zeros into the projection), still, reversed (every joint turns the other way)
    view: str = wt.VIEW  # camera sentence of the prompt

    def features(self, commands: torch.Tensor) -> torch.Tensor:
        if self.motion == "still":
            commands = commands[..., :1, :].expand_as(commands)
        elif self.motion == "reversed":
            turned = 2 * commands[..., :1, :] - commands
            commands = torch.cat([turned[..., :5], commands[..., 5:]], dim=-1)
        x = ps.ActionInput(self.robot, self.scale, self.roll).pose(commands)
        return x * 0 if self.motion == "none" else x


WAYS = {
    "none": Way(motion="none"),
    "still": Way(motion="still"),
    "reversed": Way(motion="reversed"),
    "bridge": Way(),
    "bridge roll+90": Way(roll=90.0),
    "bridge no roll": Way(roll=None),
    "bridge raw": Way(scale=False),
    "bridge ego": Way(view="ego_view"),
    "none ego": Way(motion="none", view="ego_view"),
    "droid raw": Way(DROID, scale=False),
    "droid": Way(DROID),
    "ur": Way(UR),
    "fractal raw": Way(FRACTAL, scale=False),
    "fractal": Way(FRACTAL),
}


def choose(rows: pd.DataFrame) -> dict:
    """The registered choice, as options of wmgen.c3.train; no options if the release does not follow our robot."""
    wide = rows.pivot_table(index="clip", columns="way", values="moving")  # mean over the noise levels
    way = min((w for w in wide if WAYS[w].motion == "own"), key=lambda w: wide[w].mean())
    against = {}
    for control in ("none", "still", "reversed"):
        d = wide[way] - wide[control]
        against[control] = {"difference": float(d.mean()), "se": float(d.std(ddof=1) / len(d) ** 0.5)}
    understood = all(a["difference"] < -2 * a["se"] for a in against.values())
    w = WAYS[way]
    if w.view != wt.VIEW and "none ego" in wide:  # not part of the rule: how much of it is the camera sentence alone
        d = wide[way] - wide["none ego"]
        against["none ego"] = {"difference": float(d.mean()), "se": float(d.std(ddof=1) / len(d) ** 0.5)}
    flags = ["--action-input", str(ps.ActionInput(w.robot, w.scale, w.roll)), "--view", w.view] if understood else []
    return {"way": way, "against": against, "understood": understood, "flags": flags}


def pick_clips(folder: Path, plan: Path, count: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Latents and commands of clips in which the arm moves, from as many datasets as possible."""
    files = sorted(folder.glob("clips_*.pt"))
    dataset = np.load(plan)["dataset"]
    std = torch.from_numpy(load_action_stats()[1]).float()
    lat, act, ids = [], [], []
    for f in files:
        d = torch.load(f, map_location="cpu", weights_only=True)
        moved = relative_z(d["actions"].float(), std)[..., :5].abs().mean(dim=(1, 2))
        keep = moved > 0.25
        lat.append(d["latents"][keep]), act.append(d["actions"][keep].float()), ids.extend(d["clip"][keep].tolist())
    lat, act = torch.cat(lat), torch.cat(act)
    table = pd.DataFrame({"row": range(len(ids)), "dataset": dataset[ids]}).sample(frac=1, random_state=seed)
    table["turn"] = table.groupby("dataset").cumcount()
    rows = table.sort_values("turn", kind="stable")["row"].to_numpy()[:count].copy()
    return lat[rows].float(), act[rows], [ids[r] for r in rows]


def set_way(model: tw.GenModel, read, way: Way, texts: dict) -> None:
    """The release's projection for this robot and the prompt with this camera sentence."""
    weight, bias = ps.released_projection(read, way.robot)
    model.act_in = torch.nn.Linear(weight.shape[1], weight.shape[0], device=model.text_k.device)
    model.act_in.weight.data.copy_(weight)
    model.act_in.bias.data.copy_(bias)
    text, model.text_len = texts[way.view]
    model.text_k, model.text_v = text["k"].to(model.text_k), text["v"].to(model.text_v)
    model._rope_key = None


@torch.no_grad()
def errors(model: tw.GenModel, x0: torch.Tensor, feats: torch.Tensor, noise: torch.Tensor, sigma: float, batch: int,
           rough: torch.Tensor | None = None) -> np.ndarray:
    """(clips, 2): velocity error over the whole picture, and over the places that change in the clip. rough: what a model that
    takes rough videos gets of them (wmgen.c3.guide.numbers)."""
    device, out = model.text_k.device, []
    for i, (x, f, e) in enumerate(zip(x0.split(batch), feats.split(batch), noise.split(batch))):
        x, e = x.to(device), e.to(device)
        xt = (1 - sigma) * x + sigma * e
        xt[:, :, 0] = x[:, :, 0]
        more = {} if rough is None else {"rough": rough[i * batch :][: len(x)].to(device)}
        v = model.velocity(xt, torch.full((len(x),), sigma, device=device), f.to(device), **more).float()
        err = (v - (e - x)[:, :, 1:]).pow(2).mean(dim=1)
        moves = (x[:, :, 1:] - x[:, :, :1]).pow(2).mean(dim=1)
        out.append(torch.stack([err.mean(dim=(1, 2, 3)), (err * moves).sum(dim=(1, 2, 3)) / moves.sum(dim=(1, 2, 3))], dim=1).cpu())
    return torch.cat(out).numpy()


def table(rows: pd.DataFrame, against: str = "none") -> pd.DataFrame:
    """Mean error of every way, and its paired difference to the control in percent of the control's error, with the
    standard error over the clips."""
    out = []
    for part in ("all", "moving"):
        wide = rows.pivot_table(index="clip", columns="way", values=part)  # mean over the noise levels
        for way in wide:
            d = wide[way] - wide[against]
            scale = 100 / wide[against].mean()
            out.append({"part": part, "way": way, "error": wide[way].mean(), "minus_none_%": d.mean() * scale,
                        "se_%": d.std(ddof=1) / len(d) ** 0.5 * scale})
    return pd.DataFrame(out).sort_values(["part", "error"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--latents", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True, help="plan.npz of the training that saved the latents")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, default=None)
    ap.add_argument("--clips", type=int, default=48)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[1.0, 0.9, 0.7])
    ap.add_argument("--ways", nargs="+", default=list(WAYS))
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--store", choices=["auto", "resident", "stream"], default="auto")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device, start = torch.device(args.device), time.time()
    x0, commands, ids = pick_clips(args.latents, args.plan, args.clips)
    noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(77))
    snapshot = wt.find_snapshot(args.snapshot)
    # The prompts come first and through files. Their pass maps the other 15GB of the weights, and Windows counts mapped
    # pages as memory of the process until the map is closed, so it must be closed before the video half is loaded.
    read = wt.Reader(snapshot / "transformer")
    cfg = tw.C3Config.from_json(snapshot / "transformer" / "config.json")
    texts = {view: wt.text_cache(snapshot, cfg, read, *SIZE, device, args.out, view)
             for view in dict.fromkeys([wt.VIEW, *(WAYS[w].view for w in args.ways)])}
    del read
    model = wt.load_model(snapshot, *SIZE, device, args.store, cache_dir=args.out).eval()
    read = wt.Reader(snapshot / "transformer")
    print(json.dumps({"clips": len(x0), "loaded_sec": round(time.time() - start, 1)}), flush=True)
    rows = []
    for name in args.ways:
        t = time.time()
        set_way(model, read, WAYS[name], texts)
        feats = WAYS[name].features(commands)
        for sigma in args.sigmas:
            for clip, (whole, moving) in zip(ids, errors(model, x0, feats, noise, sigma, args.batch)):
                rows.append({"way": name, "sigma": sigma, "clip": clip, "all": whole, "moving": moving})
        got = pd.DataFrame(rows)
        got.to_csv(args.out / "errors.csv", index=False)
        mine = got[got.way == name].groupby("sigma")[["all", "moving"]].mean().round(4)
        print(json.dumps({"way": name, "sec": round(time.time() - t, 1), **{f"{p}_{s}": float(mine.loc[s, p]) for p in mine for s in mine.index}}), flush=True)
    out = table(pd.DataFrame(rows))
    out.round(4).to_csv(args.out / "summary.csv", index=False)
    print(out.round(3).to_string())
    choice = choose(pd.DataFrame(rows))
    (args.out / "choice.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
    print(json.dumps(choice))
    print(json.dumps({"minutes": round((time.time() - start) / 60, 1),
                      "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else 0}))


if __name__ == "__main__":
    main()
