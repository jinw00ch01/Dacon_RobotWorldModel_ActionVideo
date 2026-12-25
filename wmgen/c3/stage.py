"""One GPU job for a trained Cosmos3 adapter: choose the guidance on holdout_v1_sub64, then the gate and, only on PASS, the
eval build with the submission kit CSV (wmgen.v5_run). Resumable: finished steps are skipped.

The guidance rule was fixed before any result (docs/STATUS.md 26): of 0, 1, 2 and 3 the lowest mean T (idm_v2, t20 anchor)
wins, and a smaller value is taken when it is within MARGIN of the best. Only these 64 holdout windows are looked at.
The adapter says how its actions go in: one that gets the gripper's path is judged with --true-angles (docs/STATUS.md 31).

python -m wmgen.c3.stage --adapter C:/Dacon/WM_Shared/c3/runs/n1w/adapter_0064000.pt --out C:/Dacon/WM_Shared/c3_gates/n1 \
    --submission C:/Dacon/WM_Shared/submissions/c3_n1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from wmgen.c2_gate import per_window
from wmgen.c2_run import IDMS, THRESHOLD, run
from wmgen.v5_run import SUB64, claim, n_mp4

GUIDANCES = (0, 1, 2, 3)
MARGIN = 0.002
GENERATOR = "wmgen.c3.gen"
FLAGS = ["--steps", "30", "--seed", "0", "--abs-mode", "auto"]


def choose(t: dict[int, float]) -> int:
    """The smallest guidance whose T is within MARGIN of the lowest."""
    best = min(t.values())
    return min(g for g, v in t.items() if v <= best + MARGIN)


def needs_true_angles(adapter: Path) -> bool:
    """Does the model get the gripper's path (--action-input pose:...)? That only follows from true joint angles."""
    trained = torch.load(adapter, map_location="cpu", weights_only=False, mmap=True)["args"]
    return trained.get("action_input", "joints").startswith("pose:")


def sweep(adapter: Path, folder: Path) -> dict[int, float]:
    claim(folder, {"adapter": str(adapter), "flags": FLAGS})
    n, out = len(list((SUB64 / "images").glob("*.png"))), {}
    for g in GUIDANCES:
        raw, anchored = folder / f"g{g}" / "raw" / "videos", folder / f"g{g}" / f"anchor_t{THRESHOLD}" / "videos"
        if n_mp4(raw) < n:
            run(GENERATOR, "--adapter", str(adapter), "--eval-root", str(SUB64), "--out", str(raw), "--guidance", str(g), *FLAGS)
        if n_mp4(anchored) < n:
            run("wmgen.apply_anchor", "--pred", str(raw), "--eval-root", str(SUB64), "--out", str(anchored), "--threshold", THRESHOLD)
        dst = folder / f"g{g}_idm_v2.json"
        if not dst.exists():
            run("wmscore.score", "--pred", str(anchored), "--holdout", str(SUB64), "--idm", str(IDMS["idm_v2"]), "--out", str(dst))
        out[g] = float(per_window(dst.with_suffix(".csv"))["T"].mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="gate folder; the guidance sweep goes next to it")
    ap.add_argument("--submission", type=Path, required=True)
    args = ap.parse_args()
    assert args.adapter.exists(), args.adapter
    rule = ["--true-angles"] if needs_true_angles(args.adapter) else []
    folder = args.out.with_name(args.out.name + "_guidance")
    t = sweep(args.adapter, folder)
    g = choose(t)
    (folder / "choice.json").write_text(json.dumps({"T": t, "guidance": g, "margin": MARGIN}, indent=1), encoding="utf-8")
    print(f"guidance {g}, T by guidance: {t}", flush=True)
    run("wmgen.v5_run", "--generator", GENERATOR, "--soup", str(args.adapter), "--gen-flags", " ".join(["--guidance", str(g), *FLAGS]),
        "--out", str(args.out), "--submission", str(args.submission), *rule)


if __name__ == "__main__":
    main()
