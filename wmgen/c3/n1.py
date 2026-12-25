"""The registered N1 training as one GPU job (docs/STATUS.md 26): three short runs over the same first clips with different
learning rates, the registered choice between them, and the chosen run continued to 64,000 clips. A learning rate that is
only good at the start is caught at 16,000 clips: if the validation error is not lower than at 1,600, and 96 other holdout
windows do not say otherwise (STATUS 35), the run goes back to the next lower setting (or drops the action format of
--released first). Resumable: finished steps are skipped and a stopped training continues where it was.

With --released (STATUS 28) the chosen learning rates get one more short run, whose actions enter in the format that the
release knows from its own robots. Both runs then predict clips from episodes that neither has seen (wmgen.c3.follow), and
the winner is continued. With --look the 64 small holdout clips are generated and scored at 16,000 clips (wmgen.c3.probe,
STATUS 34). Nothing about the candidate follows from them, and the training goes on whatever they show.

--decided starts from what these comparisons have chosen (STATUS 32: the learning rates of a, the format of the release) with the
commands corrected as in STATUS 41, and does not repeat them. This is the command of the candidate N1:

python -m wmgen.c3.n1 --out C:/Dacon/WM_Shared/c3/runs/n1w --latents C:/Dacon/WM_Shared/c3/latents_256x320 --decided \
    --look C:/Dacon/WM_Shared/c3/probe/n1_16k
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from tools.analysis.compare_runs import compare, last_validation
from wmscore.data import REPO

CREATE_NO_WINDOW = 0x08000000
COMMON = ["--batch", "4", "--workers", "1", "--seed", "0"]
ARMS = {  # in the order of their learning rates; the warmup is 400 clips in each
    "a": ["--accum", "2", "--lr", "1e-4", "--small-lr", "5e-5", "--action-lr", "3e-4", "--ema", "0.999", "--warmup", "50"],
    "b": ["--accum", "1", "--lr", "2e-4", "--small-lr", "5e-5", "--action-lr", "6e-4", "--ema", "0.9995", "--warmup", "100"],
    "c": ["--accum", "1", "--lr", "4e-4", "--small-lr", "5e-5", "--action-lr", "1.2e-3", "--ema", "0.9995", "--warmup", "100"],
}
RELEASED = ["--action-input", "pose:bridge_orig_lerobot:scaled:-90", "--view", "ego_view", "--fix-mirrored"]
DECIDED = {"chosen": "a", "flags": ARMS["a"], "input": [*RELEASED, "--fix-wrist", "--skip-frozen"], "steps": [{"decided": "docs/STATUS.md 32 and 41"}]}
COMPARED = (800, 1_600)  # the arms stop at the second number and are compared on the clips in between
CHECK, TOTAL, FINAL = 16_000, 64_000, 16_000
WINDOWS = REPO / "configs" / "splits" / "holdout_v1_choice_windows.csv"  # no episode of the gate's windows


def call(args: list[str], module: str = "wmgen.c3.train") -> int:
    cmd = [sys.executable, "-m", module, *args]
    print("running:", " ".join(cmd), flush=True)
    return subprocess.call(cmd, creationflags=CREATE_NO_WINDOW, stdout=sys.stdout, stderr=sys.stderr)


def last_row(folder: Path) -> dict:
    log = folder / "log.jsonl"
    return json.loads(log.read_text(encoding="utf-8").splitlines()[-1]) if log.exists() else {}


def train(folder: Path, samples: int, flags: list[str]) -> bool:
    """False if the run diverged. Any other early end, also one by a STOP file, stops the job; it can be started again."""
    finished = lambda row: bool(row.get("done")) and row["clip"] >= samples
    row = last_row(folder)
    if not (finished(row) or row.get("failed")):
        code, row = call(["--out", str(folder), "--samples", str(samples), *COMMON, *flags]), last_row(folder)
        if not (finished(row) or row.get("failed")):
            raise SystemExit(f"{folder.name} ended before clip {samples} (code {code})")
    return not row.get("failed")


def replaces(chosen: Path, other: Path) -> tuple[bool, dict]:
    """The registered rule: the training error is lower by more than two standard errors of the paired difference, and the
    validation error with the actions (mean over the noise levels) is lower too."""
    pair = compare([chosen, other], *COMPARED)[1]
    val = [last_validation(r)["act_mean"] for r in (chosen, other)]
    better = pair["minus_first"] < -2 * pair["se"] and val[1] < val[0]
    return better, {"against": chosen.name, **pair, "val": val, "replaces": better}


def predict(first: Path, second: Path, clips: list[str], out: Path) -> dict:
    """The comparison of wmgen.c3.follow between two adapters: does the second predict the clips clearly better?"""
    name = first.parent.name
    for adapter, against, result in ((first, [], f"errors_{name}.csv"), (second, ["--against", name], "verdict.json")):
        if not (out / result).exists():  # a process for each, so that only one model is in memory
            code = call(["--adapter", str(adapter), *clips, "--out", str(out), *against], "wmgen.c3.follow")
            if code or not (out / result).exists():
                raise SystemExit(f"the comparison in {out.name} failed at {adapter} (code {code})")
    return json.loads((out / "verdict.json").read_text(encoding="utf-8"))


def follows_better(chosen: Path, other: Path) -> tuple[bool, dict]:
    """The registered choice between two action inputs, on clips from episodes that neither run has seen."""
    adapters = [run / f"adapter_{COMPARED[1]:07d}.pt" for run in (chosen, other)]
    row = predict(*adapters, ["--plan", str(chosen / "plan.npz")], other.with_name(f"{other.name}_check"))
    return row["replaces"], {"run": other.name, "against": chosen.name, **row}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="run folder; the short runs go to <out>_a, _b and _c")
    ap.add_argument("--size", nargs=2, default=["256", "320"], metavar=("H", "W"))
    ap.add_argument("--latents", type=Path, default=None, help="folder of encoded clips: those that are there are read, the others added")
    ap.add_argument("--released", action="store_true", help="also try the action format that the release knows")
    ap.add_argument("--decided", action="store_true", help="no comparisons: start with what they have chosen")
    ap.add_argument("--look", type=Path, default=None, help="folder for an early look at the videos after the check")
    args = ap.parse_args()
    size = ["--size", *args.size]
    keep = [] if args.latents is None else ["--save-latents", str(args.latents), "--read-latents", str(args.latents)]
    note = args.out.with_name(args.out.name + "_choice.json")
    if args.decided and not note.exists():
        note.write_text(json.dumps(DECIDED, indent=1), encoding="utf-8")
    if not note.exists():
        folders = {arm: args.out.with_name(f"{args.out.name}_{arm}") for arm in ARMS}
        steps, chosen = [], "a"
        for arm, flags in ARMS.items():  # one after the other over the same clips; the first of them writes their latents
            ok = train(folders[arm], COMPARED[1], [*size, *flags, "--val-every", str(COMPARED[0]), *keep])
            if arm == "a" and not ok:
                raise SystemExit("the first setting diverged")
            if arm == "a":
                continue
            better, row = replaces(folders[chosen], folders[arm]) if ok else (False, {"run": folders[arm].name, "failed": True})
            steps.append(row)
            print(json.dumps(row), flush=True)
            chosen = arm if better else chosen
        note.write_text(json.dumps({"chosen": chosen, "flags": ARMS[chosen], "steps": steps}, indent=1), encoding="utf-8")
    choice = json.loads(note.read_text(encoding="utf-8"))
    short_run = lambda arm, flags: args.out.with_name(f"{args.out.name}_{'p' if flags else ''}{arm}")
    first = lambda arm, flags: train(short_run(arm, flags), COMPARED[1], [*size, *ARMS[arm], *flags, "--val-every", str(COMPARED[0]), *keep])
    if args.released and "input" not in choice:
        runs = [short_run(choice["chosen"], flags) for flags in ([], RELEASED)]
        ok = first(choice["chosen"], RELEASED)
        better, row = follows_better(*runs) if ok else (False, {"run": runs[1].name, "failed": True})
        choice["steps"].append(row)
        choice["input"] = RELEASED if better else []
        note.write_text(json.dumps(choice, indent=1), encoding="utf-8")
        print(json.dumps(row), flush=True)
    given = choice.get("input", [])
    while True:
        chosen, short = choice["chosen"], short_run(choice["chosen"], given)
        if not first(chosen, given):
            raise SystemExit(f"{short.name} diverged")
        if not args.out.exists():  # the short run is the beginning of the long one
            tmp = args.out.with_name(args.out.name + "_tmp")
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.copytree(short, tmp)
            tmp.rename(args.out)
        if choice.get("checked") == chosen:
            break
        print(f"continuing {chosen} to {CHECK} clips", flush=True)
        ok = train(args.out, CHECK, [*size, *ARMS[chosen], *given, *keep])
        val = [last_validation(r)["act_mean"] for r in (short, args.out)]
        step, passed = {"run": chosen, "clips": [COMPARED[1], CHECK], "val": val, "finite": ok}, ok and val[1] < val[0]
        if ok and not passed:  # 24 windows, read once with the weights of that step: ask the running averages on 96 others
            step["again"] = predict(short / f"adapter_{COMPARED[1]:07d}.pt", args.out / f"adapter_{CHECK:07d}.pt",
                                    ["--windows", str(WINDOWS)], short.with_name(f"{short.name}_again"))
            passed = step["again"]["replaces"]
        choice["steps"].append(step)
        if passed:
            choice["checked"] = chosen
        elif given:  # back to the run that the new input had replaced
            args.out.rename(args.out.with_name(f"{args.out.name}_dropped_p{chosen}"))
            choice["input"] = given = []
        elif chosen == "a":
            raise SystemExit("the lowest learning rate does not improve either, look at the runs")
        else:
            args.out.rename(args.out.with_name(f"{args.out.name}_dropped_{chosen}"))
            choice["chosen"] = list(ARMS)[list(ARMS).index(chosen) - 1]
        note.write_text(json.dumps(choice, indent=1), encoding="utf-8")
        print(json.dumps(choice["steps"][-1]), flush=True)
    if args.look is not None:
        code = call(["--adapter", str(args.out / f"adapter_{CHECK:07d}.pt"), "--out", str(args.look)], "wmgen.c3.probe")
        print(f"early look in {args.look} (code {code})", flush=True)
    print(f"continuing {chosen} to {TOTAL} clips", flush=True)
    if not train(args.out, TOTAL, [*size, *ARMS[chosen], *given, "--final-clips", str(FINAL), *keep]):
        raise SystemExit("the long run diverged")


if __name__ == "__main__":
    main()
