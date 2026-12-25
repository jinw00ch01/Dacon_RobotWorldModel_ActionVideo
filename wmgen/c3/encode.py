"""Latents of clips ahead of a training: a motion reader (wmgen.c3.reader) can learn from them before the training reaches
them, and several runs can share them (--read-latents of wmgen.c3.train). Clips that are in the folder already are left
out, so a stopped job is simply started again.

python -m wmgen.c3.encode --plan C:/Dacon/WM_Shared/c3/runs/n1w/plan.npz --clips 16000 32000 --out C:/Dacon/WM_Shared/c3/latents_256x320
python -m wmgen.c3.encode --windows configs/splits/holdout_v1_val_windows.csv --out C:/Dacon/WM_Shared/c3/latents_holdout_256x320.pt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from wmgen.c3 import clips as cl
from wmgen.c3 import weights as wt
from wmgen.c3.train import LatentLog, SavedLatents, write
from wmscore import data as wdata


def window_clip(row, train_root: Path, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The 17 frames and 16 raw actions of one row of a window table."""
    actions = wdata.read_actions(Path(train_root) / row.parquet)
    s = max(0, min(int(row.start_frame), len(actions) - cl.CLIP))
    frames = wdata.decode_frames((Path(train_root) / row.video).resolve(), range(s, s + cl.CLIP))
    return torch.from_numpy(cl.resize_clip(frames, height, width)), torch.from_numpy(actions[s : s + cl.STEPS].astype(np.float32))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", type=Path, default=None, help="default: the pinned weights in the Hugging Face cache")
    ap.add_argument("--plan", type=Path, default=None, help="plan.npz of the run that will use the clips")
    ap.add_argument("--clips", type=int, nargs=2, default=None, metavar=("FIRST", "LAST"), help="positions in the plan")
    ap.add_argument("--windows", type=Path, default=None, help="a table of windows instead of a plan; --out is then one file")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, nargs=2, default=[256, 320], metavar=("H", "W"))
    ap.add_argument("--train-root", type=Path, default=wdata.TRAIN_ROOT)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device)
    vae = wt.Vae(wt.find_snapshot(args.snapshot), device, torch.bfloat16 if device.type == "cuda" else torch.float32, parts="encode")
    t0 = time.time()
    if args.windows is not None:
        rows, latents, actions = pd.read_csv(args.windows), [], []
        for row in rows.itertuples():
            frames, act = window_clip(row, args.train_root, *args.size)
            latents.append(vae.encode(frames[None]).to("cpu", torch.float16))
            actions.append(act)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write(args.out, {"latents": torch.cat(latents), "actions": torch.stack(actions), "names": (rows.user + "/" + rows.dataset).tolist()})
        count = len(rows)
    else:
        there = SavedLatents(args.out if args.out.exists() else None).at
        todo = [c for c in range(*args.clips) if c not in there]
        data = cl.PlannedClips(dict(np.load(args.plan)), args.train_root, *args.size)
        loader = DataLoader(Subset(data, todo), batch_size=args.batch, num_workers=args.workers, pin_memory=device.type == "cuda",
                            prefetch_factor=2 if args.workers else None)
        log, count = LatentLog(args.out), 0
        for frames, act, clips in loader:
            log.add(clips, vae.encode(frames), act)
            count += len(clips)
            if count % 2048 < args.batch:
                print(json.dumps({"clips": count, "of": len(todo), "sec_per_clip": round((time.time() - t0) / count, 3)}), flush=True)
        log.flush()
    print(json.dumps({"encoded": count, "sec": round(time.time() - t0), "out": str(args.out)}), flush=True)


if __name__ == "__main__":
    main()
