"""Rough videos as the videos of a candidate, for wmgen.v5_run --generator wmgen.arm.gen.

The camera of every clip is found in its image (wmgen.arm.look), and the arm of the image is carried along by the commands
(wmgen.arm.rough). A clip whose camera is not trusted gets the video of another model: FALLBACKS, or the folder --fallback.

python -m wmgen.arm.gen --adapter <finder.pt> --eval-root <folder with images/ and actions/> --out <folder for videos>
--cameras <cameras.json> of an earlier run instead of looking again. Next to the folder for the videos: cameras.json, gen_stats.json.
With --repaint the rough videos only are the start: submission 5's model draws them again from this noise level, so that the arm
stays where they have it, but looks like an arm that has turned, and moved things and shadows can appear.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from wmgen.arm import look, rough
from wmgen.c2_run import ADAPTER, run
from wmgen.c3.pose import measured
from wmgen.conventions import looks_newer
from wmgen.mirrored import MIRRORED_AT, looks_mirrored
from wmgen.video_io import NUM_FRAMES, write_mp4

SH = Path(r"C:\Dacon\WM_Shared")
SUB64 = SH / "holdout_v1_sub64" / "pred" / "16k_g3_anchor_t20" / "videos"
FALLBACKS = {  # name of the eval root -> submission 5's videos of its clips; eval: those of the submission sub5_newer
    "holdout_v1": SH / "arm" / "reference" / "videos",  # made by wmgen.arm.stage
    "holdout_v1_sub64": SUB64,
    "holdout_v1_sub64_newer": SUB64,  # the same clips, which submission sub5_newer also makes from the rewritten commands
    "holdout_v1_sub64_d1": SH / "d1_shift" / "pred" / "16k_keep_anchor_t20" / "videos",
    "eval": SH / "submissions" / "sub5_newer" / "anchor_t20" / "videos",
}
REPAINT = ["--guidance", "3", "--steps", "30", "--seed", "0", "--abs-mode", "auto", "--convert-newer"]  # as in sub5_newer


class Maker:
    """The rough video of one clip, in the folder `made`, and the record of its camera. all_clips: also with a camera that is not
    trusted."""

    def __init__(self, finder: Path | None, known: dict, all_clips: bool, root: Path, made: Path, device: str, threads: int = 2):
        torch.set_num_threads(threads)
        self.seer = look.Looker(finder, device) if finder is not None else None
        self.known, self.all_clips, self.root, self.made = known, all_clips, root, made

    def __call__(self, name: str) -> tuple[str, dict]:
        picture = np.asarray(Image.open(self.root / "images" / f"{name}.png").convert("RGB"))
        q = measured(look.commands_of(self.root / "actions" / f"{name}.npy"))[:NUM_FRAMES]
        found = self.known[name] if self.seer is None else look.record(self.seer(picture, q[0]))
        if self.all_clips or look.trusted(found):
            camera, zero = (torch.tensor(found[k], dtype=torch.float64) for k in ("camera", "zero"))
            video, _ = rough.rough_video(picture, q + zero, camera, picture.shape[:2], source=1)
            write_mp4(video.numpy(), self.made / f"{name}.mp4")
        return name, found


def begin(*args) -> None:
    global maker
    maker = Maker(*args)


def one(name: str) -> tuple[str, dict]:
    return maker(name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", type=Path, required=True, help="the network of wmgen.arm.learn")
    ap.add_argument("--eval-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fallback", default=None, help="folder with a video <id>.mp4 of every clip, or none: every clip gets a rough video")
    ap.add_argument("--cameras", type=Path, default=None)
    ap.add_argument("--repaint", type=float, default=0.0, help="noise level from which the model draws the rough videos again (0: they stay)")
    ap.add_argument("--abs-mode", default=None, help="taken from wmgen.v5_run; the geometry always needs the readings as they are")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.fallback is None and args.eval_root.name not in FALLBACKS:
        raise SystemExit(f"which videos are for the clips of {args.eval_root.name} without a camera? --fallback <folder>, or none")
    fallback = FALLBACKS[args.eval_root.name] if args.fallback is None else None if args.fallback == "none" else Path(args.fallback)
    names = sorted(p.stem for p in (args.eval_root / "images").glob("*.png"))
    if fallback is not None and (missing := [n for n in names if not (fallback / f"{n}.mp4").exists()]):
        raise SystemExit(f"{fallback} has no video of {missing[:3]}")
    made = args.out.parent / "rough" if args.repaint else args.out
    for folder in (args.out, made):
        folder.mkdir(parents=True, exist_ok=True)
    known = json.loads(args.cameras.read_text(encoding="utf-8")) if args.cameras else {}
    setup, start = (None if args.cameras else args.adapter, known, fallback is None, args.eval_root, made, args.device), time.time()
    if args.workers > 1:
        with get_context("spawn").Pool(args.workers, begin, setup) as pool:
            found = dict(pool.imap_unordered(one, names))
    else:
        found = dict(map(Maker(*setup), names))
    counts = {n: np.load(args.eval_root / "actions" / f"{n}.npy") for n in names}
    newer = [n for n in names if looks_newer(counts[n])]
    without = [n for n in names if not look.trusted(found[n])]
    stats = {"adapter": str(args.adapter), "cameras": str(args.cameras) if args.cameras else None, "fallback": str(fallback) if fallback else None,
             "n": len(names), "newer": newer, "turned": [n for n in names if n not in newer and looks_mirrored(counts[n], MIRRORED_AT)],
             "not_trusted": without, "finished": [] if fallback is None else without, "sure_points": look.SURE_POINTS,
             **({"repaint": args.repaint, "model": str(ADAPTER), "flags": REPAINT} if args.repaint else {})}

    def note() -> None:
        stats["sec_per_sample"] = round((time.time() - start) / max(len(names), 1), 2)
        (args.out.parent / "gen_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")

    (args.out.parent / "cameras.json").write_text(json.dumps({n: found[n] for n in names}, indent=0), encoding="utf-8")
    note()  # before the last videos: whoever finds a video of every clip also finds which of them are finished
    for n in stats["finished"]:
        shutil.copyfile(fallback / f"{n}.mp4", args.out / f"{n}.mp4")
    if args.repaint:  # it leaves the clips alone that have a video in --out
        run("wmgen.gen_cosmos_ac", "--adapter", str(ADAPTER), "--eval-root", str(args.eval_root), "--out", str(args.out),
            "--repaint", str(made), "--jump", str(args.repaint), *REPAINT)
    note()
    print(json.dumps({k: len(v) if isinstance(v, list) else v for k, v in stats.items()}), flush=True)


if __name__ == "__main__":
    main()
