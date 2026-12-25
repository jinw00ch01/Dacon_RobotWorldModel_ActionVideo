"""An early look at a training that is still going: the 64 clips of holdout_v1_sub64 from one adapter at a few guidance
values, scored with and without the t20 anchor by both IDMs. It decides nothing about the candidate, whose guidance and
gate come from wmgen.c3.stage. Resumable: finished steps are skipped.

python -m wmgen.c3.probe --adapter C:/Dacon/WM_Shared/c3/runs/n1w/adapter_0016000.pt --out C:/Dacon/WM_Shared/c3/probe/n1_16k
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from wmgen.c2_run import IDMS, THRESHOLD, run
from wmgen.c3.stage import FLAGS, GENERATOR
from wmgen.v5_run import SUB64, claim, n_mp4
from wmscore.score import WEIGHTS

PARTS = list(WEIGHTS)


def parts(csv: Path) -> pd.Series:
    """Means over the clips: the three parts and T."""
    mean = pd.read_csv(csv)[PARTS].mean()
    return pd.concat([mean, pd.Series({"T": sum(w * mean[k] for k, w in WEIGHTS.items())})]).round(4)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--guidance", type=float, nargs="+", default=[0, 2])
    ap.add_argument("--flags", default=" ".join(FLAGS), help="the other options of the generator")
    args = ap.parse_args()
    flags = args.flags.split()
    claim(args.out, {"adapter": str(args.adapter), "flags": flags})
    n, table = len(list((SUB64 / "images").glob("*.png"))), {}
    for g in args.guidance:
        folder = args.out / f"g{g:g}"
        raw, anchored = folder / "raw" / "videos", folder / f"anchor_t{THRESHOLD}" / "videos"
        if n_mp4(raw) < n:
            run(GENERATOR, "--adapter", str(args.adapter), "--eval-root", str(SUB64), "--out", str(raw), "--guidance", f"{g:g}", *flags)
        if n_mp4(anchored) < n:
            run("wmgen.apply_anchor", "--pred", str(raw), "--eval-root", str(SUB64), "--out", str(anchored), "--threshold", THRESHOLD)
        for name, videos in (("raw", raw), (f"t{THRESHOLD}", anchored)):
            for idm, weights in IDMS.items():
                dst = args.out / f"g{g:g}_{name}_{idm}.json"
                if not dst.exists():
                    run("wmscore.score", "--pred", str(videos), "--holdout", str(SUB64), "--idm", str(weights), "--out", str(dst))
                table[f"g{g:g} {name} {idm}"] = parts(dst.with_suffix(".csv"))
        out = pd.DataFrame(table).T
        out.to_csv(args.out / "summary.csv")
        print(json.dumps(out.to_dict(orient="index"), indent=1), flush=True)


if __name__ == "__main__":
    main()
