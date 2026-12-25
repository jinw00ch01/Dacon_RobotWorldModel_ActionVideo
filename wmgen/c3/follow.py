"""Which of two trainings knows better how the arm will move? Both predict the same training clips, from episodes that neither
has seen, from the same noise: with the true commands, without commands, and with the motion turned around.

The registered choice (docs/STATUS.md 29): the second replaces the first if its error with the true commands is lower at the
places that move by more than two standard errors of the paired difference, and not higher over the whole picture by more
than two. The clips come from a part of the plan that is trained later: moving ones, one from each dataset as far as they go.

One model per process:
python -m wmgen.c3.follow --adapter <run a>/adapter_0001600.pt --plan <run a>/plan.npz --out <folder>
python -m wmgen.c3.follow --adapter <run b>/adapter_0001600.pt --plan <run a>/plan.npz --out <folder> --against <name of run a>

Models that have not seen the same clips are compared on a fixed list of holdout windows instead (docs/STATUS.md 33):
--windows configs/splits/holdout_v1_choice_windows.csv in place of --plan. A model that takes rough videos as an input finds the
camera of every clip in its first picture, as it does for a new scene (--finder, default: finder.pt beside the adapter).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from wmgen.arm.look import trusted
from wmgen.c3 import clips as cl
from wmgen.c3 import guide
from wmgen.c3 import weights as wt
from wmgen.c3.gen import load_adapted
from wmgen.c3.pose import Corrections, turned_robots
from wmgen.c3.reader import relative_z
from wmgen.c3.zeroshot import errors
from wmscore import data as wdata

MOTIONS = ("own", "none", "reversed")


def fresh_clips(data: cl.PlannedClips, trained: int, first: int, pool: int, count: int) -> list[int]:
    """Positions in the plan from `first` on, of clips in which the arm moves, from episodes of which none of the first
    `trained` clips is. Every dataset gives one before any gives a second."""
    plan, std = data.plan, torch.from_numpy(wdata.load_action_stats()[1]).float()
    seen = set(plan["episode"][:trained].tolist())
    data.without_video = set(range(first, min(first + pool, len(data))))
    order = np.random.default_rng(0).permutation(sorted(i for i in data.without_video if int(plan["episode"][i]) not in seen))
    moving = [i for i in order.tolist() if float(relative_z(data[i][1][None], std)[..., :5].abs().mean()) > 0.25]
    data.without_video = set()
    table = pd.DataFrame({"i": moving, "dataset": plan["dataset"][moving]})
    table["turn"] = table.groupby("dataset").cumcount()
    return table.sort_values("turn", kind="stable")["i"].tolist()[:count]


def windows_plan(path: Path) -> dict:
    """A list of windows (configs/splits) in the form of a training plan: clip i is row i."""
    rows = pd.read_csv(path)
    names, dataset = np.unique((rows["user"] + "/" + rows["dataset"]).to_numpy(str), return_inverse=True)
    return {"start": rows["start_frame"].to_numpy(), "episode": np.arange(len(rows)), "dataset": dataset, "names": names,
            "parquet": rows["parquet"].to_numpy(str), "video": rows["video"].to_numpy(str)}


def commands_for(motion: str, commands: torch.Tensor) -> torch.Tensor:
    if motion != "reversed":
        return commands
    turned = 2 * commands[:, :1] - commands
    return torch.cat([turned[..., :5], commands[..., 5:]], dim=-1)


def rough_inputs(seer: guide.Cameras, data: cl.PlannedClips, ids: list[int], commands: torch.Tensor, encode, device, better=None) -> torch.Tensor:
    """What a model gets of the rough videos that follow these commands. The camera is looked for with the first commands it is called with."""
    size, out = (data.height, data.width), []
    data.without_video = set(ids)  # the first picture is enough
    for i, asked in zip(ids, commands):
        data.scenes = lambda clip, picture, _: seer.scene(str(clip), picture, asked.numpy(), size)
        out.append(guide.numbers(guide.together([data[i][3]]), encode, device, better).cpu())
    return torch.cat(out)


def difference(d: np.ndarray) -> list[float] | None:
    """Mean and standard error over the clips."""
    return [round(float(d.mean()), 6), round(float(d.std(ddof=1) / len(d) ** 0.5), 6)] if len(d) > 1 else None


def verdict(rows: pd.DataFrame) -> dict:
    """The registered choice between the two runs, in the order in which they come. For the record also what each run gains
    from the commands, and the difference without the robots that count lift and elbow backwards."""
    runs = list(dict.fromkeys(rows["run"]))
    out = {"runs": runs, "clips": int(rows["clip"].nunique())}
    for part in ("moving", "all"):
        wide = rows.pivot_table(index=["clip", "backwards"], columns=["run", "motion"], values=part)  # mean over the noise levels
        backwards = wide.index.get_level_values("backwards").to_numpy(bool)
        error = {(r, m): wide[r, m].to_numpy() for r in runs for m in MOTIONS}
        d = error[runs[1], "own"] - error[runs[0], "own"]
        out[part] = {"difference": difference(d), "difference_without_backwards": difference(d[~backwards]),
                     "backwards": int(backwards.sum())}
        for r in runs:
            out[part][r] = {**{m: round(float(error[r, m].mean()), 5) for m in MOTIONS},
                            **{f"own - {m}": difference(error[r, "own"] - error[r, m]) for m in MOTIONS[1:]}}
    (moving, moving_se), (whole, whole_se) = out["moving"]["difference"], out["all"]["difference"]
    out["replaces"] = bool(moving < -2 * moving_se and whole <= 2 * whole_se)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--against", default=None, help="name of the run measured before into the same folder: then the choice is made")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--plan", type=Path)
    source.add_argument("--windows", type=Path, help="all clips of this list, whatever the runs were trained on")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--finder", type=Path, default=None, help="network of wmgen.arm.learn, for a model that takes rough videos")
    ap.add_argument("--snapshot", type=Path, default=None)
    ap.add_argument("--train-root", type=Path, default=wdata.TRAIN_ROOT)
    ap.add_argument("--first", type=int, default=60_000, help="first position in the plan that may be used")
    ap.add_argument("--pool", type=int, default=1_000)
    ap.add_argument("--clips", type=int, default=96)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[1.0, 0.9, 0.7])
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--store", choices=["auto", "resident", "stream"], default="auto")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device, start = torch.device(args.device), time.time()
    snapshot, name = wt.find_snapshot(args.snapshot), args.adapter.parent.name
    model, state, size, action_input = load_adapted(snapshot, args.adapter, device, args.store, None, args.adapter.parent)
    plan = dict(np.load(args.plan)) if args.windows is None else windows_plan(args.windows)
    trained = int(state["seen"]) if args.windows is None else str(args.windows.name)
    kept, clips = args.out / "clips.pt", cl.PlannedClips(plan, args.train_root, *size)  # the second run gets the very same clips
    seer = guide.Cameras(args.finder or args.adapter.parent / "finder.pt", None, device) if state["args"].get("rough") else None
    better = guide.drawer(args.adapter.parent, device, state["args"]["drawer"])[0] if state["args"].get("drawer") else None
    if seer is not None or not kept.exists():
        vae = wt.Vae(snapshot, device, torch.bfloat16 if device.type == "cuda" else torch.float32, parts="encode")
    if not kept.exists():
        ids = fresh_clips(clips, trained, args.first, args.pool, args.clips) if args.windows is None else list(range(len(clips)))
        items = [clips[i] for i in ids]
        x0 = torch.cat([vae.encode(frames[None]).cpu() for frames, _, _ in items])
        torch.save({"clip": ids, "x0": x0, "commands": torch.stack([a for _, a, _ in items]), "size": list(size),
                    "trained": trained}, kept)
        del items
    data = torch.load(kept, map_location="cpu", weights_only=True)
    if data["size"] != list(size) or data["trained"] != trained:
        raise SystemExit(f"{kept} was made for another picture size, number of trained clips or list of windows")
    ids, x0, commands = data["clip"], data["x0"], data["commands"]
    backwards = turned_robots(plan)[torch.tensor(ids)]
    fixes = (bool(state["args"].get(k)) for k in ("fix_mirrored", "fix_wrist"))  # every run reads the commands as it was trained
    commands = Corrections(plan["names"], *fixes)(commands, plan["dataset"][ids])
    noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(78))
    rows = []
    for motion in MOTIONS:
        asked = commands_for(motion, commands)
        feats = action_input.features(asked) * (motion != "none")
        rough = rough_inputs(seer, clips, ids, asked, vae.encode, device, better) if seer is not None and motion != "none" else None
        for sigma in args.sigmas:
            for clip, turned, (whole, moving) in zip(ids, backwards.tolist(), errors(model, x0, feats, noise, sigma, args.batch, rough)):
                rows.append({"run": name, "motion": motion, "sigma": sigma, "clip": clip, "backwards": turned,
                             "all": float(whole), "moving": float(moving)})
    rows = pd.DataFrame(rows)
    rows.to_csv(args.out / f"errors_{name}.csv", index=False)
    if seer is not None:
        (args.out / f"cameras_{name}.json").write_text(json.dumps(seer.found, indent=0), encoding="utf-8")
    print(json.dumps({"run": name, "clips": len(ids), "datasets": len(set(plan["dataset"][ids].tolist())),
                      **({} if seer is None else {"with a camera": sum(map(trusted, seer.found.values()))}),
                      "backwards": int(backwards.sum()), "minutes": round((time.time() - start) / 60, 1),
                      "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device.type == "cuda" else 0}), flush=True)
    if args.against is not None:
        result = verdict(pd.concat([pd.read_csv(args.out / f"errors_{args.against}.csv"), rows]))
        (args.out / "verdict.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        print(json.dumps(result))


if __name__ == "__main__":
    main()
