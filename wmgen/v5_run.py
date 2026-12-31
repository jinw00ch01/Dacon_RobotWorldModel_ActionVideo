"""GPU job for a weight candidate: gate (wmgen.v5_gate) on the clean holdout, the D1 offset set and the clean windows with
every joint relative, then, only on PASS, the eval build (216 clips, the gate's anchor choice, submission kit CSV).
Resumable: finished steps are skipped.

Every set is scored with the t20 anchor and without it; the gate picks the anchor setting on the clean holdout. The
generation flags are fixed with the gate before the run (docs/STATUS.md); a model trained with --rel-only switches itself
to relative readings in wmgen.gen_cosmos_ac.

python -m wmgen.v5_run --soup C:/Dacon/WM_Shared/cosmos_ac/soups/soup_mean_v5_30500-32000.pt --gen-flags "--guidance 3 --abs-mode auto"
Another backbone: --generator wmgen.c3.gen, a module that takes --adapter, --eval-root, --out and --abs-mode like
wmgen.gen_cosmos_ac and writes the same gen_stats.json. G1 then counts ruined windows net (wmgen.v5_gate --net-blowups).
--true-angles, for a model that gets the gripper's path: one more set and the rule of the same name in wmgen.v5_gate.
--judged-only beside it: without the two sets that this rule does not judge.
--first-from GATE SUBMISSION, for flags with --again: the first drawings are those of this earlier run, which had the same model and the
same flags but for the second drawing (docs/STATUS.md 66).
"""
from __future__ import annotations

import argparse
import json
import shlex
import shutil
from pathlib import Path

from wmgen.c2_run import IDMS, THRESHOLD, run
from wmgen.v5_gate import NOT_JUDGED

SH = Path(r"C:\Dacon\WM_Shared")
FULL, SUB64, SIM = SH / "holdout_v1", SH / "holdout_v1_sub64", SH / "holdout_v1_sub64_d1"
NEWER = SH / "holdout_v1_sub64_newer"  # written as wmgen.conventions.to_newer does (docs/STATUS.md 40)
EVAL = Path(r"C:\Dacon\RobotWorldModel_ActionVideo\open\data\eval")
GENERATOR = "wmgen.gen_cosmos_ac"  # the backbone of submission 5, which every candidate is compared with
# folder, inputs, scoring targets, --abs-mode (None: the candidate pipeline's own)
PARTS = (("full", FULL, FULL, None), ("shift", SIM, SUB64, "keep"), ("rel", SUB64, SUB64, "rel"))
TRUE_ANGLES = (("newer", NEWER, SUB64, None),)  # one set more for a model that needs true joint angles (docs/STATUS.md 31)


def n_mp4(d: Path) -> int:
    return len(list(d.glob("*.mp4"))) if d.exists() else 0


def claim(folder: Path, run_args: dict, write: bool = True) -> None:
    """Finished steps are skipped by file name, so a folder made with another model or other flags must not be reused:
    its videos would be judged, and submitted, under the new model's name."""
    record = folder / "run_args.json"
    if record.exists():
        if json.loads(record.read_text()) != run_args:
            raise SystemExit(f"{folder} holds results of {record.read_text()}: give this run its own --out and --submission")
    elif any(f for pattern in ("*.mp4", "submission*.csv") for f in folder.rglob(pattern)):
        raise SystemExit(f"{folder} holds results that do not say which model they belong to: use another folder")
    if write:
        folder.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps(run_args, indent=1))


def anchor_name(detail: float = 0.0) -> str:
    return f"anchor_t{THRESHOLD}" + (f"_detail{detail:g}" if detail else "")


def gen_anchor(generator: str, adapter: Path, root: Path, out: Path, flags: list[str], detail: float = 0.0) -> tuple[Path, Path]:
    """-> (raw videos, t20-anchored videos). What the generator lists as "finished" in its gen_stats.json are final videos of an
    earlier submission: they get no second anchor. detail: see wmgen.anchor."""
    n = len(list((root / "images").glob("*.png")))
    raw, anchored = out / "raw" / "videos", out / anchor_name(detail) / "videos"
    if n_mp4(raw) < n:
        run(generator, "--adapter", str(adapter), "--eval-root", str(root), "--out", str(raw), *flags)
    if n_mp4(anchored) < n:
        run("wmgen.apply_anchor", "--pred", str(raw), "--eval-root", str(root), "--out", str(anchored), "--threshold", THRESHOLD,
            *(["--detail-sigma", f"{detail:g}"] if detail else []))
    stats = raw.parent / "gen_stats.json"
    for name in json.loads(stats.read_text(encoding="utf-8")).get("finished", []) if stats.exists() else []:
        shutil.copyfile(raw / f"{name}.mp4", anchored / f"{name}.mp4")
    return raw, anchored


def take_first(old: Path, new: Path, run_args: dict, parts=("",)) -> None:
    """Copies the first drawings (wmgen.c3.gen --again) of an earlier gate or eval build, if they were made as this run would make them."""
    from wmgen.c3.gen import of_the_first

    way = lambda r: (r["soup"], r["generator"], of_the_first(shlex.split(r["gen_flags"])))
    theirs = json.loads((old / "run_args.json").read_text())
    if way(theirs) != way(run_args):
        raise SystemExit(f"the first drawings in {old} were made in another way: {way(theirs)}, not {way(run_args)}")
    for part in parts:
        src, dst = old / part / "first", new / part / "first"
        if not dst.exists():
            shutil.copytree(src, dst.with_name("first.part"), dirs_exist_ok=True)  # keeps the times of the files
            dst.with_name("first.part").rename(dst)


def score(pred: Path, targets: Path, dst_dir: Path, name: str) -> None:
    for idm_name, idm in IDMS.items():
        dst = dst_dir / f"{name}_{idm_name}.json"
        if not dst.exists():
            run("wmscore.score", "--pred", str(pred), "--holdout", str(targets), "--idm", str(idm), "--out", str(dst))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--soup", type=Path, required=True)
    ap.add_argument("--gen-flags", required=True, help="--generator flags of the candidate pipeline")
    ap.add_argument("--generator", default=GENERATOR)
    ap.add_argument("--true-angles", action="store_true")
    ap.add_argument("--judged-only", action="store_true")
    ap.add_argument("--first-from", type=Path, nargs=2, metavar=("GATE", "SUBMISSION"), default=None)
    ap.add_argument("--anchor-detail", type=float, default=0.0, metavar="PIXELS", help="detail_sigma of the t20 anchor (wmgen.anchor)")
    ap.add_argument("--out", type=Path, default=SH / "v5_gates")
    ap.add_argument("--submission", type=Path, default=SH / "submissions" / "sub8")
    args = ap.parse_args()
    assert args.soup.exists(), args.soup
    if args.judged_only and not args.true_angles:
        raise SystemExit("--judged-only belongs to --true-angles: without that rule every set is judged")
    flags = shlex.split(args.gen_flags)
    if args.first_from and "--again" not in flags:
        raise SystemExit("--first-from is for videos that are drawn twice (--again)")
    run_args = {"soup": str(args.soup), "gen_flags": args.gen_flags, "generator": args.generator,
                **({"true_angles": True} if args.true_angles else {}), **({"judged_only": True} if args.judged_only else {}),
                **({"first_from": [str(f) for f in args.first_from]} if args.first_from else {}),
                **({"anchor_detail": args.anchor_detail} if args.anchor_detail else {})}
    claim(args.submission, run_args, write=False)  # stop now rather than after the gate
    claim(args.out, run_args)
    parts = [p for p in PARTS if p[0] not in NOT_JUDGED] if args.judged_only else PARTS
    parts = (*parts, *(TRUE_ANGLES if args.true_angles else ()))
    if args.first_from:
        take_first(args.first_from[0], args.out, run_args, [p[0] for p in parts])
    for part, root, targets, abs_mode in parts:
        part_flags = flags if abs_mode is None else [*flags, "--abs-mode", abs_mode]  # argparse takes the last one
        raw, anchored = gen_anchor(args.generator, args.soup, root, args.out / part, part_flags, args.anchor_detail)
        score(anchored, targets, args.out, f"{part}_v5")
        score(raw, targets, args.out, f"{part}_v5raw")
    run("wmgen.v5_gate", "--dir", str(args.out), *([] if args.generator == GENERATOR else ["--net-blowups"]),
        *(["--true-angles"] if args.true_angles else []), *(["--judged-only"] if args.judged_only else []))
    verdict = json.loads((args.out / "verdict.json").read_text())
    if not verdict["PASS"]:
        print("gate FAILED: no eval build", flush=True)
        return
    claim(args.submission, run_args)
    if args.first_from:
        take_first(args.first_from[1], args.submission, run_args)
    raw, anchored = gen_anchor(args.generator, args.soup, EVAL, args.submission, flags, args.anchor_detail)
    anchor = verdict["anchor_choice"]["anchor"]
    videos = raw if anchor == "none" else anchored
    tag = "_".join(Path(f).stem if "/" in f else f.lstrip("-") for f in flags) + ("_noanchor" if anchor == "none" else f"_{anchor_name(args.anchor_detail)}")
    csv = args.submission / f"submission_{args.submission.name}_{tag}.csv"
    if not csv.exists():
        run("wmgen.make_kit_csv", "--videos", str(videos), "--out", str(csv))
    print("submission:", csv, flush=True)


if __name__ == "__main__":
    main()
