"""Leaderboard scores against the baseline submission and the targets in docs/TARGETS.md. Standard library only.

python tools/targets.py read --public 0.2463 --private 0.2341 --changed 216
python tools/targets.py read --public 0.19 --private 0.20 --candidate n1
python tools/targets.py budget

read    C = both scores weighed by clip count, compared with the baseline submission. A move inside the tie band is board
        noise. The rule and SIGMA were fixed in docs/STATUS.md 9 before submission 6; do not tune them after seeing a
        score. If the candidate pre-registered another band, pass it with --band. Candidates that were registered against
        submission 5 keep their limits: name them with --candidate (docs/STATUS.md 39).
budget  Reference DINO / R3D / action values on our own holdout for each Public target: the same share of the error above
        each term's floor is removed. After a new best model, pass its numbers with --holdout and --public.
"""
from __future__ import annotations

import argparse
import json
import math

PUBLIC_CLIPS, PRIVATE_CLIPS = 65, 151
SIGMA = 0.13  # per-clip board noise of a paired difference (RMS over submissions 2-5)
SUBMISSION_5 = (0.2263, 0.2141)
SUB5_NEWER = (0.18858, 0.20894)  # submission 5 with the joint conversion, the baseline from 2026-12-25 until R1
BASELINE = (0.15733, 0.17729)  # R1 (submissions/c3_r1), since 2026-12-26 (docs/STATUS.md 52)
# Candidates registered before that one was read: reference, tie band, band that a win needs (docs/STATUS.md 23, 25, 26, 33).
# Of all winners the one with the lowest C is the new baseline.
REGISTERED = {"v5_24k": (SUBMISSION_5, 0.0177, 0.0202), "v5_32k": (SUBMISSION_5, 0.0177, 0.0177),
              "n1": (SUBMISSION_5, 0.0231, 0.0231), "n12": (SUBMISSION_5, 0.0231, 0.0231)}
FIRST_PLACE = 0.08919  # Public rank 1 on 2026-12-25; read the board again before calling the goal reached
TARGETS = (0.200, 0.175, 0.150, 0.139, FIRST_PLACE)

WEIGHTS = {"dino": 0.3, "r3d": 0.3, "action": 0.4}
HOLDOUT = {"dino": 0.1264, "r3d": 0.0416, "action": 0.2856}  # R1, guidance 2, t20 anchor, holdout_v1 192 windows, idm_v2
# What a perfect generator would still score: Wan VAE round trip at 240x320, and idm_v2 on the true videos.
FLOOR = {"dino": 0.0397, "r3d": 0.0042, "action": 0.184}


def combined(public: float, private: float) -> float:
    return (PUBLIC_CLIPS * public + PRIVATE_CLIPS * private) / (PUBLIC_CLIPS + PRIVATE_CLIPS)


def tie_band(changed: int) -> float:
    """Two standard errors of C when `changed` clips differ from the baseline submission."""
    return 2 * SIGMA * math.sqrt(changed) / (PUBLIC_CLIPS + PRIVATE_CLIPS)


def read_board(public: float, private: float, changed: int, base=BASELINE, band: float | None = None,
               win_band: float | None = None) -> dict:
    c, base_c = round(combined(public, private), 4), combined(*base)
    band = tie_band(changed) if band is None else band
    win_at, loss_at = round(base_c - (win_band or band), 4), round(base_c + band, 4)
    verdict = "win" if c <= win_at and private < base[1] else "loss" if c >= loss_at else "tie"
    return {"C": c, "baseline_C": round(base_c, 4), "tie_band": round(band, 4), "win_at": win_at, "loss_at": loss_at,
            "verdict": verdict, "public_targets_met": [t for t in TARGETS if public < t or (public == t != FIRST_PLACE)],
            "public_gap_to_first": round(public - FIRST_PLACE, 5)}


def read_registered(name: str, public: float, private: float) -> dict:
    """A candidate of REGISTERED (all 216 clips change) against its own reference, and where it stands to today's baseline.
    clearly_better is only for the wording: lower than today's baseline by more than the tie band."""
    base, band, win_band = REGISTERED[name]
    row = read_board(public, private, 216, base, band, win_band)
    now = combined(*BASELINE)
    return {"candidate": name, **row, "todays_baseline_C": round(now, 4),
            "new_baseline": row["verdict"] == "win" and row["C"] < round(now, 4), "clearly_better": row["C"] <= round(now - band, 4)}


def total(terms: dict) -> float:
    return sum(WEIGHTS[k] * terms[k] for k in WEIGHTS)


def budget(target: float, public: float = BASELINE[0], holdout: dict = HOLDOUT) -> dict:
    """Holdout terms for a Public target, assuming holdout total / Public stays as it is now (a rough one-point fit)."""
    goal = total(holdout) * target / public
    share = (total(holdout) - goal) / (total(holdout) - total(FLOOR))
    terms = {k: holdout[k] - share * (holdout[k] - FLOOR[k]) for k in WEIGHTS}
    return {"public": target, "holdout": goal, **terms, "error_removed": share}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    read = sub.add_parser("read")
    read.add_argument("--public", type=float, required=True)
    read.add_argument("--private", type=float, required=True)
    read.add_argument("--changed", type=int, help="clips that differ from the baseline submission (1-216)")
    read.add_argument("--candidate", choices=sorted(REGISTERED), help="a candidate that was registered against submission 5")
    read.add_argument("--base", type=float, nargs=2, default=BASELINE, metavar=("PUBLIC", "PRIVATE"))
    read.add_argument("--band", type=float, help="tie band that this candidate pre-registered")
    plan = sub.add_parser("budget")
    plan.add_argument("--public", type=float, default=BASELINE[0])
    plan.add_argument("--holdout", type=float, nargs=3, default=tuple(HOLDOUT.values()), metavar=("DINO", "R3D", "ACTION"))
    args = ap.parse_args(argv)
    if args.command == "read":
        if (args.changed is None) == (args.candidate is None):
            ap.error("read needs --changed or --candidate")
        if args.candidate:
            print(json.dumps(read_registered(args.candidate, args.public, args.private), indent=1))
            return
        print(json.dumps(read_board(args.public, args.private, args.changed, tuple(args.base), args.band), indent=1))
        return
    print("| Public | holdout | DINO | R3D | Action | error removed |\n|---|---|---|---|---|---|")
    for target in TARGETS:
        row = budget(target, args.public, dict(zip(WEIGHTS, args.holdout)))
        print(f"| {target:g} | {row['holdout']:.3f} | {row['dino']:.3f} | {row['r3d']:.3f} | {row['action']:.3f} "
              f"| {row['error_removed']:.0%} |")


if __name__ == "__main__":
    main()
