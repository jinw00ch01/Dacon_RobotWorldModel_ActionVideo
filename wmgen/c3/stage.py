"""One GPU job for a trained Cosmos3 adapter: choose the guidance on holdout_v1_sub64, then the gate and, only on PASS, the
eval build with the submission kit CSV (wmgen.v5_run). Resumable: finished steps are skipped.

The guidance rule was fixed before any result (docs/STATUS.md 26, 46). Of 0, 1, 2 and 3 those are equally good whose mean T
(idm_v2, t20 anchor) is within MARGIN of the lowest. Among them the one wins whose videos move most nearly as much as the
true videos, because T hardly notices missing motion. If that is 3, 4 is made too and the rule is applied to all five.
Only these 64 holdout windows are looked at.
The adapter says how its actions go in: one that gets the gripper's path is judged with --true-angles (docs/STATUS.md 31).
--rough-only, for a model that takes rough videos as an input: wmgen.c3.gen gives it the numbers only where the camera is not known.
--judge, for such a model too: with this network of wmgen.arm.match both arms move where nobody knows which one is commanded.
--solid, for such a model that has learned with capsules: this model of the arm draws the rough videos (docs/STATUS.md 62).
--ask-model beside --judge: the model itself says which one it is, and that one moves alone (wmgen.c3.which and hold, docs/STATUS.md 56).
--which-arm: this model of the arm says which one it is, and that one moves alone (wmgen.arm.which, docs/STATUS.md 64).
--reader with --reader-weight: a motion reader steers the sampler (wmgen.c3.gen), in the sweep, the gate and the eval build.
--guidance: no sweep, because the same adapter had one that chose this value (docs/STATUS.md 53).
--again: every video is drawn twice (wmgen.c3.gen, docs/STATUS.md 60). --again-adapter: the second time with these weights.
--again-guidance, --again-against: how strongly the second drawing is guided, and away from what.
--temperature, --again-temperature: the size of the noise that the first and the second drawing start from (wmgen.c3.gen).
--first-from GATE SUBMISSION: the first time was done already, by an earlier run with the same model and settings (wmgen.v5_run).
--anchor-detail: the anchor takes only detail finer than this from the given picture (wmgen.anchor), in the gate and in the eval build.
--steps, --judged-only: a shorter gate, with fewer steps of the sampler and without the two sets that nothing depends on (wmgen.v5_gate).

python -m wmgen.c3.stage --adapter C:/Dacon/WM_Shared/c3/runs/n1w/adapter_0064000.pt --out C:/Dacon/WM_Shared/c3_gates/n1 \
    --submission C:/Dacon/WM_Shared/submissions/c3_n1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from wmgen.arm.match import JUDGES
from wmgen.c2_gate import per_window
from wmgen.c2_run import IDMS, THRESHOLD, run
from wmgen.v5_run import SUB64, claim, n_mp4

GUIDANCES, NEXT = (0, 1, 2, 3), 4
MARGIN = 0.004  # about the standard error of the difference between two guidance values on these windows
GENERATOR = "wmgen.c3.gen"
FLAGS = ["--steps", "30", "--seed", "0", "--abs-mode", "auto"]


def movement(readings: Path) -> pd.Series:
    """How much moves in each video: the mean distance of the joints that an IDM read from it (wmscore.score --save-pred) to
    their place in the first frame, in z units."""
    seen = np.load(readings)
    return pd.Series({i: float(np.abs(seen[i] - seen[i][:1]).mean()) for i in seen.files}).sort_index()


def choose(t: dict[int, float], moved: dict[int, float], true: float) -> int:
    """Of the guidances whose T is within MARGIN of the lowest, the one whose videos move most nearly as much as the true ones."""
    best = min(t.values())
    return min((g for g in sorted(t) if t[g] <= best + MARGIN), key=lambda g: abs(moved[g] - true))


def needs_true_angles(adapter: Path) -> bool:
    """Does the model get the gripper's path (--action-input pose:...)? That only follows from true joint angles."""
    trained = torch.load(adapter, map_location="cpu", weights_only=False, mmap=True)["args"]
    return trained.get("action_input", "joints").startswith("pose:")


def measure(name: str, videos: Path, folder: Path) -> tuple[float, float]:
    """-> mean T and mean movement, both with idm_v2."""
    dst = folder / f"{name}_idm_v2.json"
    if not dst.with_suffix(".csv").exists():  # written last
        run("wmscore.score", "--pred", str(videos), "--holdout", str(SUB64), "--idm", str(IDMS["idm_v2"]), "--out", str(dst), "--save-pred")
    return float(per_window(dst.with_suffix(".csv"))["T"].mean()), float(movement(dst.with_suffix(".idm_pred.npz")).mean())


def sweep(adapter: Path, folder: Path, flags: list[str] = FLAGS) -> dict:
    """The choice and what it rests on."""
    claim(folder, {"adapter": str(adapter), "flags": flags})
    n, t, moved = len(list((SUB64 / "images").glob("*.png"))), {}, {}

    def add(g: int) -> None:
        raw, anchored = folder / f"g{g}" / "raw" / "videos", folder / f"g{g}" / f"anchor_t{THRESHOLD}" / "videos"
        if n_mp4(raw) < n:
            run(GENERATOR, "--adapter", str(adapter), "--eval-root", str(SUB64), "--out", str(raw), "--guidance", str(g), *flags)
        if n_mp4(anchored) < n:
            run("wmgen.apply_anchor", "--pred", str(raw), "--eval-root", str(SUB64), "--out", str(anchored), "--threshold", THRESHOLD)
        t[g], moved[g] = measure(f"g{g}", anchored, folder)

    true = measure("true", SUB64 / "gt_videos", folder)[1]
    for g in GUIDANCES:
        add(g)
    if choose(t, moved, true) == max(GUIDANCES):
        add(NEXT)
    return {"T": t, "moved": moved, "true": true, "margin": MARGIN, "guidance": choose(t, moved, true)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="gate folder; the guidance sweep goes next to it")
    ap.add_argument("--submission", type=Path, required=True)
    ap.add_argument("--rough-only", action="store_true")
    ap.add_argument("--judge", choices=JUDGES, default=None)
    ap.add_argument("--ask-model", action="store_true")
    ap.add_argument("--solid", type=Path, default=None)
    ap.add_argument("--which-arm", type=Path, default=None)
    ap.add_argument("--reader", type=Path, default=None)
    ap.add_argument("--reader-weight", type=float, default=0.0)
    ap.add_argument("--guidance", type=int, default=None)
    ap.add_argument("--again", type=float, default=None, metavar="LEVEL")
    ap.add_argument("--again-adapter", type=Path, default=None)
    ap.add_argument("--again-guidance", type=float, default=0.0)
    ap.add_argument("--again-against", type=Path, default=None)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--again-temperature", type=float, default=1.0)
    ap.add_argument("--first-from", type=Path, nargs=2, metavar=("GATE", "SUBMISSION"), default=None)
    ap.add_argument("--anchor-detail", type=float, default=0.0, metavar="PIXELS")
    ap.add_argument("--steps", type=int, default=int(FLAGS[1]))
    ap.add_argument("--judged-only", action="store_true")
    args = ap.parse_args()
    if (args.reader is None) != (args.reader_weight == 0):
        raise SystemExit("--reader and --reader-weight belong together")
    if (args.again_adapter is not None or args.again_guidance or args.again_temperature != 1) and args.again is None:
        raise SystemExit("--again-adapter, --again-guidance and --again-temperature need --again")
    if args.again_against is not None and not args.again_guidance:
        raise SystemExit("--again-against needs --again-guidance")
    if args.ask_model and not args.judge:
        raise SystemExit("--ask-model needs --judge")
    if args.which_arm and args.judge:
        raise SystemExit("--which-arm and --judge are two answers to the same question")
    flags = ["--steps", str(args.steps), *FLAGS[2:], *(["--rough-only"] if args.rough_only else []), *(["--judge", args.judge] if args.judge else []),
             *(["--ask-model"] if args.ask_model else []), *(["--solid", args.solid.as_posix()] if args.solid else []),
             *(["--which-arm", args.which_arm.as_posix()] if args.which_arm else []),
             *(["--temperature", f"{args.temperature:g}"] if args.temperature != 1 else []),
             *(["--again", f"{args.again:g}"] if args.again is not None else []),
             *(["--again-adapter", args.again_adapter.as_posix()] if args.again_adapter else []),
             *(["--again-guidance", f"{args.again_guidance:g}"] if args.again_guidance else []),
             *(["--again-against", args.again_against.as_posix()] if args.again_against else []),
             *(["--again-temperature", f"{args.again_temperature:g}"] if args.again_temperature != 1 else []),
             *(["--reader", args.reader.as_posix(), "--reader-weight", f"{args.reader_weight:g}"] if args.reader else [])]
    files = args.adapter, args.reader, args.again_adapter, args.again_against, args.solid, args.which_arm
    assert all(f is None or f.exists() for f in files), files
    rule = ["--true-angles"] if needs_true_angles(args.adapter) else []
    if args.judged_only:
        if not rule:
            raise SystemExit("--judged-only: every set counts in the gate of a model that does not need true joint angles")
        rule.append("--judged-only")
    if args.first_from:
        rule += ["--first-from", *map(str, args.first_from)]
    if args.anchor_detail:
        rule += ["--anchor-detail", f"{args.anchor_detail:g}"]
    g = args.guidance
    if g is None:
        folder = args.out.with_name(args.out.name + "_guidance")
        choice = sweep(args.adapter, folder, flags)
        g = choice["guidance"]
        (folder / "choice.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
        print(f"guidance {g}: {choice}", flush=True)
    run("wmgen.v5_run", "--generator", GENERATOR, "--soup", str(args.adapter), "--gen-flags", " ".join(["--guidance", str(g), *flags]),
        "--out", str(args.out), "--submission", str(args.submission), *rule)


if __name__ == "__main__":
    main()
