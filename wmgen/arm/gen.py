"""Rough videos as the videos of a candidate, for wmgen.v5_run --generator wmgen.arm.gen.

The camera of every clip is found in its image (wmgen.arm.look), and the arm of the image is carried along by the commands
(wmgen.arm.rough). A clip whose camera is not trusted gets the video of another model: FALLBACKS, or the folder --fallback.

python -m wmgen.arm.gen --adapter <finder.pt> --eval-root <folder with images/ and actions/> --out <folder for videos>
--cameras <cameras.json> of an earlier run instead of looking again. Next to the folder for the videos: cameras.json, gen_stats.json.
With --judge the network of wmgen.arm.match chooses between the arm that is found first and another one.
With --drawer the network of wmgen.arm.paint draws the arm of the rough videos properly.
With --repaint the rough videos, or what the drawer has made of them, only are the start: a video model (--painter) draws them again
from this noise level, so that the arm stays where they have it, but looks like an arm that has turned, and moved things and shadows
can appear. With --like it leaves alone the clips whose rough video is the same file as in an earlier run with the same settings.
"""
from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import shutil
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from wmgen.arm import look, paint, rough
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
DRAWERS = {"p1": SH / "arm" / "paint1" / "paint.pt"}
JUDGES = {"j1": SH / "arm" / "match" / "judge.pt"}
EARLIER = {"r0_n1": (SH / "arm_gates" / "r0_n1", SH / "submissions" / "arm_r0_n1")}  # a gate and its submission, see --like
PAINTERS = {  # who draws rough videos again: program, adapter, its options for the folder with them and for the noise level, others
    "sub5": ("wmgen.gen_cosmos_ac", ADAPTER, "--repaint", "--jump",  # as in sub5_newer
             ["--guidance", "3", "--steps", "30", "--seed", "0", "--abs-mode", "auto", "--convert-newer"]),
    "n1": ("wmgen.c3.gen", SH / "c3" / "runs" / "n1w" / "adapter_0016000.pt", "--rough", "--rough-level",
           ["--guidance", "0", "--steps", "30", "--seed", "0", "--abs-mode", "auto"]),
}


class Maker:
    """The rough video of one clip, in the folder `made`, and the record of its camera. all_clips: also with a camera that is not
    trusted."""

    def __init__(self, finder: Path | None, known: dict, all_clips: bool, root: Path, made: Path, device: str, judge: Path | None = None, threads: int = 2):
        torch.set_num_threads(threads)
        self.seer = look.Looker(finder, device, judge=judge) if finder is not None else None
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


def made_before(name: str, raw: Path, stats: dict) -> Path:
    """Where the videos of an earlier gate or its submission lie that belong to this run's folder `raw`: the same clips, made in the same way."""
    gate, submission = EARLIER[name]
    folder = next((f for f in (gate / raw.parent.name / raw.name, submission / raw.name) if (f / "gen_stats.json").exists()), None)
    if folder is None:
        raise SystemExit(f"{name} has no videos for {raw}")
    old = json.loads((folder / "gen_stats.json").read_text(encoding="utf-8"))
    keys = ("adapter", "fallback", "n", "newer", "turned", "sure_points", "drawer_sha256", "repaint", "model", "flags")
    if other := {k: (old.get(k), stats.get(k)) for k in keys if old.get(k) != stats.get(k)}:
        raise SystemExit(f"{folder} was made with other settings (then, now): {other}")
    return folder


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
    ap.add_argument("--judge", choices=JUDGES, default=None, help="network that chooses between two arms in the picture")
    ap.add_argument("--drawer", choices=DRAWERS, default=None, help="network that draws the arm of the rough videos properly")
    ap.add_argument("--like", choices=EARLIER, default=None, help="with --repaint: use the videos of this gate again where the rough ones are the same")
    ap.add_argument("--repaint", type=float, default=0.0, help="noise level from which a model draws the rough videos again (0: they stay)")
    ap.add_argument("--painter", choices=PAINTERS, default="sub5", help="which model does that")
    ap.add_argument("--abs-mode", default=None, help="taken from wmgen.v5_run; the geometry always needs the readings as they are")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.fallback is None and args.eval_root.name not in FALLBACKS:
        raise SystemExit(f"which videos are for the clips of {args.eval_root.name} without a camera? --fallback <folder>, or none")
    fallback = FALLBACKS[args.eval_root.name] if args.fallback is None else None if args.fallback == "none" else Path(args.fallback)
    if args.judge and args.cameras or args.like and not args.repaint:
        raise SystemExit("--judge is for looking, not for cameras that are known, and --like for videos that are drawn again")
    names = sorted(p.stem for p in (args.eval_root / "images").glob("*.png"))
    if fallback is not None and (missing := [n for n in names if not (fallback / f"{n}.mp4").exists()]):
        raise SystemExit(f"{fallback} has no video of {missing[:3]}")
    # a model that draws again gets folders of its own: it writes a gen_stats.json too, and --out is full only when all is done
    drawn = args.out.parent / "repainted" / "videos" if args.repaint else args.out
    made = args.out.parent / "rough" if args.repaint or args.drawer else args.out
    better = args.out.parent / "better" if args.repaint and args.drawer else args.out if args.drawer else made
    for folder in (args.out, made, better, drawn):
        folder.mkdir(parents=True, exist_ok=True)
    net = paint.load(DRAWERS[args.drawer], args.device) if args.drawer else None
    known = json.loads(args.cameras.read_text(encoding="utf-8")) if args.cameras else {}
    judge = JUDGES[args.judge] if args.judge else None
    setup, start = (None if args.cameras else args.adapter, known, fallback is None, args.eval_root, made, args.device, judge), time.time()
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
             **({"judge": str(judge), "judge_sha256": hashlib.sha256(judge.read_bytes()).hexdigest(), "second": [n for n in names if found[n]["second"]]}
                if judge else {}),
             **({"drawer": str(DRAWERS[args.drawer]), "drawer_sha256": hashlib.sha256(DRAWERS[args.drawer].read_bytes()).hexdigest()}
                if args.drawer else {}),
             **({"repaint": args.repaint, "model": str(PAINTERS[args.painter][1]), "flags": PAINTERS[args.painter][4]} if args.repaint else {})}

    if args.like:
        before = made_before(args.like, args.out.parent, stats)
        same = filecmp.cmpfiles(made, before / made.name, [f"{n}.mp4" for n in names if n not in without], shallow=False)[0]  # in both folders
        stats |= {"like": str(before), "kept": sorted(Path(f).stem for f in same)}

    def note() -> None:
        stats["sec_per_sample"] = round((time.time() - start) / max(len(names), 1), 2)
        (args.out.parent / "gen_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")

    (args.out.parent / "cameras.json").write_text(json.dumps({n: found[n] for n in names}, indent=0), encoding="utf-8")
    note()  # before the last videos: whoever finds a video of every clip also finds which of them are finished
    for n in stats["finished"]:
        shutil.copyfile(fallback / f"{n}.mp4", drawn / f"{n}.mp4")
    for n in stats.get("kept", []):
        shutil.copyfile(before / "repainted" / "videos" / f"{n}.mp4", drawn / f"{n}.mp4")
    if net is not None:
        for n in names:
            if (made / f"{n}.mp4").exists():
                picture = np.asarray(Image.open(args.eval_root / "images" / f"{n}.png").convert("RGB"))
                camera, zero = (torch.tensor(found[n][k], dtype=torch.float64) for k in ("camera", "zero"))
                video = paint.draw(net, picture, look.commands_of(args.eval_root / "actions" / f"{n}.npy"), camera, zero)
                write_mp4(video, better / f"{n}.mp4")
    if args.repaint:
        program, adapter, folder, level, flags = PAINTERS[args.painter]
        run(program, "--adapter", str(adapter), "--eval-root", str(args.eval_root), "--out", str(drawn),  # clips with a video there are left alone
            folder, str(better), level, str(args.repaint), *flags)
        for p in sorted(drawn.glob("*.mp4")):
            shutil.copyfile(p, args.out / p.name)
    note()
    print(json.dumps({k: len(v) if isinstance(v, list) else v for k, v in stats.items()}), flush=True)


if __name__ == "__main__":
    main()
