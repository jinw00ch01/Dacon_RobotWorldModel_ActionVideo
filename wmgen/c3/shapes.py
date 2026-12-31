"""Where the solid model of the arm (wmgen.arm.solid) lies in the first pictures of a training's clips, worked out beforehand.

To bring the model onto a picture takes longer than to learn from the clip, but it needs no GPU. So it is done once, from the same
cameras with the same errors as wmgen.c3.guide.Scenes draws for the clip, and the training reads the answers (Shapes).

python -m wmgen.c3.shapes --plan <run>/plan.npz --solid solid.npz --joints joints.pt --first 48000 --last 64000 --out <run>/shapes

With --device cuda --batch 32 --threads 6 many clips at once, for longer trainings.

A stopped run goes on after its last piece. A clip is known by its file and its first frame, so a training with another order can
use the same answers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from wmgen.arm import shown
from wmgen.arm import solid as sd
from wmgen.c3 import clips as cl
from wmgen.c3 import guide
from wmgen.c3.pose import Corrections, measured
from wmscore import data as wdata

PIECE = 200  # clips per file
KEPT = ("camera", "zero", "gain", "lens", "paint", "error")


def names(plan: dict, clips) -> list[str]:
    """What a clip is known by: its file and its first frame."""
    return [f"{plan['parquet'][plan['episode'][i]]}:{plan['start'][i]}" for i in clips]


def begin(clip: int, plan: dict, root: Path, scenes: guide.Scenes) -> tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Where the search begins for a clip of the plan: its first picture (H, W, 3), the joints there (6,), the camera (7,) and the errors of
    the joints' zero points (6,). None if the camera of its episode is not known."""
    cv2.setNumThreads(1)
    e, s = int(plan["episode"][clip]), int(plan["start"][clip])
    commands = torch.from_numpy(wdata.read_actions(root / str(plan["parquet"][e]))[s : s + cl.STEPS].astype(np.float32))
    found = scenes.found(clip, commands)
    if found is None:
        return None
    commands, camera, zero = found
    picture = wdata.decode_frames(root / str(plan["video"][e]), range(s, s + 1))[0]
    return picture, (scenes.joints(commands.double())[0] + zero).float(), camera, zero


def several(clips: list[int], plan: dict, root: Path, scenes: guide.Scenes, solid: sd.Solid, how: dict) -> list[dict[str, np.ndarray] | None]:
    """What wmgen.c3.guide.scene needs of the solid model for some clips of the plan, None for those without a known camera. They are worked
    out at once, which is what a GPU is good at; the rays are drawn by chance for all of them, so the answer for a clip depends a little
    on the others."""
    asked = [begin(i, plan, root, scenes) for i in clips]
    there, out = [n for n, a in enumerate(asked) if a is not None], [None] * len(clips)
    if there:
        pictures, joints, camera, zero = zip(*(asked[n] for n in there))
        shapes = sd.fitted(solid, list(pictures), torch.stack(joints), torch.stack(camera), seed=clips[0], **how)
        for n, shape, z in zip(there, shapes, zero):
            shape["zero"] = shape["zero"] + z.float()  # so that the joints as they are and the shape are enough
            ok, mask = cv2.imencode(".png", shape["mask"].numpy().astype(np.uint8) * 255)
            out[n] = {**{k: shape[k].numpy().astype(np.float32) for k in KEPT}, "mask": mask.reshape(-1)}
    return out


def one(clip: int, plan: dict, root: Path, scenes: guide.Scenes, solid: sd.Solid, how: dict) -> dict[str, np.ndarray] | None:
    return several([clip], plan, root, scenes, solid, how)[0]


def write(path: Path, plan: dict, clips: list[int], answers: list[dict | None]) -> None:
    """One piece. A clip without a known camera is only named."""
    there = [i for i, a in enumerate(answers) if a is not None]
    out = {"clips": np.array(names(plan, clips)), "there": np.array(there, np.int32)}
    for k in KEPT if there else ():
        out[k] = np.stack([answers[i][k] for i in there])
    masks = [answers[i]["mask"] for i in there]
    out["masks"], out["ends"] = np.concatenate([np.empty(0, np.uint8), *masks]), np.cumsum([len(m) for m in masks], dtype=np.int64)
    part = path.with_suffix(".part")
    with part.open("wb") as f:
        np.savez(f, **out)
    part.replace(path)


class Shapes:
    """The answers of one or more folders for the clips of a plan: shapes(clip) is what wmgen.c3.guide.scene takes as `shape`."""

    def __init__(self, folders: list[Path], plan: dict, solid: str, joints: str):
        """solid, joints: sha256 of the files that the training uses. Answers that were found with others do not count."""
        self.plan, self.where, self.pieces = {k: plan[k] for k in ("parquet", "episode", "start")}, {}, []
        for folder in map(Path, folders):
            made = json.loads((folder / "made.json").read_text(encoding="utf-8"))
            if (made["solid"], made["joints"]) != (solid, joints):
                raise SystemExit(f"the shapes in {folder} belong to another model of the arm or of its joints")
            for file in sorted(folder.glob("*.npz")):
                with np.load(file) as z:
                    piece = {k: z[k] for k in z.files}
                self.where.update({str(piece["clips"][i]): (len(self.pieces), n) for n, i in enumerate(piece["there"])})
                self.pieces.append(piece)

    def missing(self, clips) -> list[int]:
        return [i for i, name in zip(clips, names(self.plan, clips)) if name not in self.where]

    def __call__(self, clip: int) -> dict[str, torch.Tensor]:
        p, n = self.where[names(self.plan, [clip])[0]]
        piece = self.pieces[p]
        start, end = (int(piece["ends"][n - 1]) if n else 0), int(piece["ends"][n])
        mask = cv2.imdecode(piece["masks"][start:end], cv2.IMREAD_GRAYSCALE) > 127
        return {**{k: torch.from_numpy(piece[k][n]) if piece[k][n].ndim else torch.tensor(float(piece[k][n])) for k in KEPT},
                "mask": torch.from_numpy(mask)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--solid", type=Path, required=True)
    ap.add_argument("--joints", type=Path, default=None, help="network of wmgen.arm.shown (without: wmgen.c3.pose.measured)")
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=wdata.TRAIN_ROOT)
    for name, usual in sd.QUICK.items():
        ap.add_argument(f"--{name}", type=type(usual), default=usual, help="of wmgen.arm.solid.align")
    ap.add_argument("--seed", type=int, default=0, help="that of the training, for the errors of the cameras")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=1, help="clips that are worked out at once, by each of the threads")
    ap.add_argument("--known", type=Path, nargs="+", default=[], help="folders with answers for clips that need not be worked out again")
    args = ap.parse_args()
    torch.set_num_threads(1)
    root, plan, solid = args.root.resolve(), dict(np.load(args.plan)), sd.load(args.solid, args.device)
    joints, sha = (measured, "") if args.joints is None else (shown.load(args.joints), hashlib.sha256(args.joints.read_bytes()).hexdigest())
    how = {name: getattr(args, name) for name in sd.QUICK}
    made = {"solid": solid.sha256, "joints": sha, "seed": args.seed, **how, **({"batch": args.batch} if args.batch > 1 else {})}
    args.out.mkdir(parents=True, exist_ok=True)
    note = args.out / "made.json"
    if note.exists() and json.loads(note.read_text(encoding="utf-8")) != made:
        raise SystemExit(f"{args.out} was begun with other files or settings: {note.read_text(encoding='utf-8')}")
    note.write_text(json.dumps(made), encoding="utf-8")
    scenes = guide.Scenes(plan, Corrections(plan["names"], True, True), (32, 32), args.seed, joints=joints)
    wanted = list(range(args.first, args.last))
    if args.known:
        wanted = Shapes(args.known, plan, solid.sha256, sha).missing(wanted)
    start, done = time.time(), 0
    with ThreadPoolExecutor(args.threads, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for k in range(0, len(wanted), PIECE):
            piece = wanted[k : k + PIECE]
            path = args.out / f"{piece[0]:06d}.npz"
            if path.exists():
                continue
            if args.batch == 1:
                answers = list(pool.map(lambda i: one(i, plan, root, scenes, solid, how), piece))
            else:
                parts = [piece[i : i + args.batch] for i in range(0, len(piece), args.batch)]
                answers = [a for part in pool.map(lambda c: several(c, plan, root, scenes, solid, how), parts) for a in part]
            write(path, plan, piece, answers)
            done += len(piece)
            errors = np.array([a["error"] for a in answers if a is not None])
            pace = (time.time() - start) / done
            print(json.dumps({"clip": piece[-1] + 1, "known": len(errors), "error": [round(float(e), 4) for e in errors.mean(0)] if len(errors) else None,
                              "s_per_clip": round(pace, 2), "hours_to_go": round((len(wanted) - k - len(piece)) * pace / 3600, 1)}), flush=True)


if __name__ == "__main__":
    main()
