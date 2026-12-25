"""GPU jobs behind the gate of a Cosmos3 candidate: can its videos be made to follow the commands better without more
training? Both ideas are measured on holdout_v1_sub64 against the videos of the same adapter that the gate's guidance sweep
made (30 steps, seed 0). The rules were fixed before the first result (docs/STATUS.md 46). Here an idea only earns a trial on
the other 128 windows, so one standard error is enough. Nothing is decided about the candidate itself, and nothing is done
if that has failed its gate. Resumable: finished steps are skipped.

several  SAMPLES videos per clip with STEPS steps each, of which one is chosen by the judges of wmgen.c3.choose. The judge that
         is a network of ours is idm_v1, so its choices are scored with idm_v2 only. Two samples of a clip differ so much that
         a gain of 0.01 would drown in a comparison with the one video of the gate. So a choice has to beat the average of
         the samples it was made from by the rule, and the video of the gate on average.
steer    a motion reader (wmgen.c3.reader), trained on the training clips that the candidate has seen, pushes the sampler
         towards the commanded motion, with each strength in WEIGHTS.

python -m wmgen.c3.study several --adapter C:/Dacon/WM_Shared/c3/runs/n1w/adapter_0064000.pt --gate C:/Dacon/WM_Shared/c3_gates/n1 \
    --out C:/Dacon/WM_Shared/c3/study/n1
python -m wmgen.c3.study steer (the same) --latents C:/Dacon/WM_Shared/c3/latents_256x320
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from wmgen.c2_gate import per_window
from wmgen.c2_run import IDMS, THRESHOLD, run
from wmgen.c3 import choose as ch
from wmgen.c3.reader import FIXES
from wmgen.c3.stage import GENERATOR, movement
from wmgen.v5_run import SUB64, claim, n_mp4

SAMPLES, STEPS, WEIGHTS = 4, 15, (1, 3)
READER_MINUTES, READER_POOL = 60, 30_000  # clips in RAM at a time
VAL_WINDOWS = "configs/splits/holdout_v1_val_windows.csv"
BETTER, WORSE_ACTION, MOVES = 0.005, 0.005, 0.9


def scored(name: str, videos: Path, out: Path, anchor: str = "none") -> Path:
    """Scores videos with both IDMs, after the background anchor unless it is "none". -> where the scores are, without the suffix"""
    if anchor != "none":
        done = videos.parent / f"anchor_t{THRESHOLD}" / "videos"
        if n_mp4(done) < n_mp4(videos):
            run("wmgen.apply_anchor", "--pred", str(videos), "--eval-root", str(SUB64), "--out", str(done), "--threshold", THRESHOLD)
        videos = done
    for idm, weights in IDMS.items():
        dst = out / f"{name}_{idm}.json"
        if not dst.exists():
            run("wmscore.score", "--pred", str(videos), "--holdout", str(SUB64), "--idm", str(weights), "--out", str(dst), "--save-pred")
    return out / name


def read(prefix: Path) -> pd.DataFrame:
    """One row per window: the parts of the score, T with both IDMs and how much idm_v2 sees moving."""
    v1, v2 = (per_window(prefix.with_name(f"{prefix.name}_{idm}.csv")) for idm in ("idm_v1", "idm_v2"))
    return pd.DataFrame({"user": v2.user, "dino": v2.dino, "r3d": v2.r3d, "action_v1": v1.action, "action_v2": v2.action,
                         "T_v1": v1["T"], "T_v2": v2["T"], "moved": movement(prefix.with_name(f"{prefix.name}_idm_v2.idm_pred.npz"))}).sort_index()


def against(new: pd.DataFrame, base: pd.DataFrame, judges: tuple[str, ...]) -> dict:
    """The registered comparison of two sets of videos of the same windows."""
    assert list(new.index) == list(base.index)
    d = sum(new[f"T_{j}"] - base[f"T_{j}"] for j in judges) / len(judges)
    parts = {k: round(float((new[k] - base[k]).mean()), 4) for k in ("dino", "r3d", *(f"action_{j}" for j in judges), *(f"T_{j}" for j in judges))}
    mean, se, moved = float(d.mean()), float(d.std(ddof=1) / len(d) ** 0.5), float(new.moved.mean() / base.moved.mean())
    stopped = [w for w, bad in (("action", any(parts[f"action_{j}"] > WORSE_ACTION for j in judges)), ("movement", moved < MOVES)) if bad]
    return {**{j: round(float(new[f"T_{j}"].mean()), 4) for j in judges}, "dT": round(mean, 4), "se": round(se, 4), "d": parts,
            "moved": round(moved, 3), "by_user": d.groupby(base.user).mean().round(4).to_dict(), "stopped_by": stopped,
            "goes_on": bool(mean < -BETTER and mean < -se and not stopped)}


def chosen(sets: list[pd.DataFrame], said: dict[str, dict[str, torch.Tensor]], how: str) -> pd.DataFrame:
    """The windows of the samples that a judge keeps. said: what gen.py --keep-all wrote down, by window."""
    rows = []
    for i in sets[0].index:
        k = int(ch.combined({name: v[:, None] for name, v in said[i].items()}, how).argmin())
        rows.append(sets[k].loc[i])
    return pd.DataFrame(rows).infer_objects()


def report_several(base: pd.DataFrame, sets: list[pd.DataFrame], said: dict) -> dict:
    """Every judge against the average of its samples (what choosing gains) and against the video of the gate (what is left of it
    with fewer steps)."""
    numbers = [c for c in sets[0].columns if c != "user"]
    average = sum(s[numbers] for s in sets) / len(sets)
    average.insert(0, "user", base.user)
    out = {"one_sample": against(average, base, ("v1", "v2"))}
    for how in ch.HOW:
        judges = ("v1", "v2") if how == "evidence" else ("v2",)
        picked = chosen(sets, said, how)
        gain, net = against(picked, average, judges), against(picked, base, judges)
        out[how] = {"gain": gain, "against_the_gate": net, "goes_on": gain["goes_on"] and net["dT"] < 0 and net["moved"] >= MOVES}
    out["choice"] = min(ch.HOW, key=lambda how: out[how]["gain"]["v2"])
    out["goes_on"] = out[out["choice"]]["goes_on"]
    return out


def several(adapter: Path, guidance: str, anchor: str, base: pd.DataFrame, latents: Path | None, out: Path) -> dict:
    every, videos = out / "samples", out / "both" / "videos"
    if n_mp4(videos) < len(base):
        run(GENERATOR, "--adapter", str(adapter), "--eval-root", str(SUB64), "--out", str(videos), "--guidance", guidance, "--steps",
            str(STEPS), "--seed", "0", "--abs-mode", "auto", "--samples", str(SAMPLES), "--choose", "both", "--idm", str(IDMS["idm_v1"]),
            "--keep-all", str(every))
    sets = [read(scored(f"s{k}", every / f"s{k}" / "videos", out, anchor)) for k in range(SAMPLES)]
    said = {i: {k: v for k, v in torch.load(every / f"{i}.pt", weights_only=True).items() if k in ("evidence", "idm")} for i in base.index}
    return report_several(base, sets, said)


def steer(adapter: Path, guidance: str, anchor: str, base: pd.DataFrame, latents: Path | None, out: Path) -> dict:
    trained = torch.load(adapter, map_location="cpu", weights_only=False, mmap=True)
    val, reader = out / "latents_holdout.pt", out / "reader.pt"
    if not val.exists():
        run("wmgen.c3.encode", "--windows", VAL_WINDOWS, "--out", str(val), "--size", *map(str, trained["args"]["size"]))
    if not reader.exists():
        fixes = [f"--{name.replace('_', '-')}" for name in (*FIXES, "skip_frozen") if trained["args"].get(name)]
        run("wmgen.c3.reader", "--latents", str(latents), "--plan", str(adapter.with_name("plan.npz")), "--clips", "0", str(trained["seen"]),
            "--val-latents", str(val), "--minutes", str(READER_MINUTES), "--pool", str(READER_POOL), "--out", str(reader), *fixes)
    result = {"reader": torch.load(reader, map_location="cpu", weights_only=False)["log"][-1]["val"]}
    for w in WEIGHTS:
        videos = out / f"w{w}" / "videos"
        if n_mp4(videos) < len(base):
            run(GENERATOR, "--adapter", str(adapter), "--eval-root", str(SUB64), "--out", str(videos), "--guidance", guidance, "--steps", "30",
                "--seed", "0", "--abs-mode", "auto", "--reader", str(reader), "--reader-weight", str(w))
        result[f"w{w}"] = against(read(scored(f"w{w}", videos, out, anchor)), base, ("v1", "v2"))
    result["choice"] = min((f"w{w}" for w in WEIGHTS), key=lambda k: result[k]["dT"])
    result["goes_on"] = result[result["choice"]]["goes_on"]
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("idea", choices=("several", "steer"))
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--gate", type=Path, required=True, help="--out of the candidate's wmgen.c3.stage")
    ap.add_argument("--latents", type=Path, default=None, help="steer: latents that the training saved, for the reader")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if (args.idea == "steer") != (args.latents is not None):
        raise SystemExit("--latents belongs to steer")
    verdict = json.loads((args.gate / "verdict.json").read_text())
    if not verdict["PASS"]:
        print("the candidate has failed its gate: nothing to improve", flush=True)
        return
    sweep = args.gate.with_name(args.gate.name + "_guidance")
    guidance, anchor = str(json.loads((sweep / "choice.json").read_text())["guidance"]), verdict["anchor_choice"]["anchor"]
    claim(args.out, {"adapter": str(args.adapter), "guidance": guidance, "anchor": anchor, "samples": SAMPLES, "steps": STEPS,
                     "weights": list(WEIGHTS)})
    base = read(scored("gate", sweep / f"g{guidance}" / ("raw" if anchor == "none" else f"anchor_t{THRESHOLD}") / "videos", args.out))
    (args.out / args.idea).mkdir(exist_ok=True)
    result = {"several": several, "steer": steer}[args.idea](args.adapter, guidance, anchor, base, args.latents, args.out / args.idea)
    (args.out / f"{args.idea}.json").write_text(json.dumps({"guidance": guidance, "anchor": anchor, **result}, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
