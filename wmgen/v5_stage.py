"""One GPU job for a point of the v5 run: average its last checkpoints up to --step, then the v5 gate and, only on PASS,
the eval build with the submission kit CSV (wmgen.v5_run). Resumable: finished steps are skipped.

Lets the 52-hour run on the 8GB GPU be read out half way without changing it: queue train --steps 24000, this with
--step 24000, train --steps 32000 (which resumes), this with --step 32000.

python -m wmgen.v5_stage --run C:/Dacon/WM_Shared/cosmos_ac/runs/v5u --step 24000 --out C:/Dacon/WM_Shared/v5_gates_24k \
    --submission C:/Dacon/WM_Shared/submissions/sub8
"""
from __future__ import annotations

import argparse
from pathlib import Path

from wmgen.c2_run import run

SOUPS = Path(r"C:\Dacon\WM_Shared\cosmos_ac\soups")


def soup_sources(run_dir: Path, step: int, every: int, n: int) -> list[Path]:
    """The n checkpoints ending at step, every apart; all of them must exist."""
    paths = [run_dir / f"adapter_{s:06d}.pt" for s in range(step - (n - 1) * every, step + 1, every)]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"checkpoints missing in {run_dir}: {missing}")
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--every", type=int, default=500)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--gen-flags", default="--guidance 3 --abs-mode auto --convert-newer")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--submission", type=Path, required=True)
    args = ap.parse_args()
    sources = soup_sources(args.run, args.step, args.every, args.n)
    soup = SOUPS / f"soup_mean_{args.run.name}_{args.step - (args.n - 1) * args.every}-{args.step}.pt"
    if not soup.exists():
        run("wmgen.make_soup", "--out", str(soup), "--mode", "mean", *map(str, sources))
    run("wmgen.v5_run", "--soup", str(soup), "--gen-flags", args.gen_flags, "--out", str(args.out), "--submission", str(args.submission))


if __name__ == "__main__":
    main()
