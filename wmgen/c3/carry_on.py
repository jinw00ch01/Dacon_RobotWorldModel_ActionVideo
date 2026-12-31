"""Take a Cosmos3 training to another machine and go on with it there, through a folder that both can see (Google Drive).

`put` writes the last saved state of a run into the folder, in the form of the trainer's own mirror; the run may be going on
meanwhile. With --clip the copy continues at another place of the clip order: a second branch that sees other clips than the
run it comes from. `go` starts the trainer with the settings of the state, wherever it is called, and the trainer keeps the
folder up to date. Only one machine may train a run at a time: `go` refuses while another one has saved less than an hour ago.

With --motion-reader the copy learns with a motion loss from there on. The reader of a motion loss goes into the folder too.

python -m wmgen.c3.carry_on put --run C:/Dacon/WM_Shared/c3/runs/n1w --shared "G:/내 드라이브/dacon_wm/c3/n2" --clip 64000
python -m wmgen.c3.carry_on put --run C:/Dacon/WM_Shared/c3/runs/r1 --shared "G:/내 드라이브/dacon_wm/c3/r3" --motion-reader <reader> --motion-loss 0.1
python -m wmgen.c3.carry_on go --shared <folder> --out <local run folder> --samples 128000 --batch 2 --accum 4
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

from wmgen.c3 import train

CREATE_NO_WINDOW = 0x08000000
BUSY_SECONDS = 3600  # the trainer saves every 25 minutes
READER = "motion_reader.pt"
SETTLED = 60  # seconds after which the size of a file that was written to Drive has to be right
MACHINE = "colab" if "COLAB_RELEASE_TAG" in os.environ else platform.node()  # every Colab session has another host name


def recipe_flags(settings: dict) -> list[str]:
    """The options that give the trainer the recipe of a saved run. What a run from before an option lacks is left out."""
    out = []
    for name in train.RECIPE:
        value, flag = settings.get(name), "--" + name.replace("_", "-")
        if value is None or value is False:
            continue
        out += [flag] if value is True else [flag, *map(str, value if isinstance(value, (list, tuple)) else [value])]
    return out


def put(run: Path, shared: Path, clip: int | None = None, reader: Path | None = None, motion_loss: float = 0.0) -> tuple[int, int]:
    """Copies the saved state without the optimizer moments, like every mirrored state. Returns its place in the clips and the
    place where the copy goes on."""
    if (reader is None) != (not motion_loss):
        raise SystemExit("--motion-reader and --motion-loss belong together")
    mirror = train.Mirror(run, shared, 0)
    with tempfile.TemporaryDirectory(dir=run, ignore_cleanup_errors=True) as tmp:  # a running trainer replaces its file
        state = torch.load(shutil.copyfile(run / "resume.pt", Path(tmp) / "resume.pt"), map_location="cpu", weights_only=False, mmap=True)
        seen = state["seen"]
        at, newer = seen if clip is None else clip, max(mirror.notes().values(), default=-1)
        if at < seen:
            raise SystemExit(f"the run has already seen the clips from {at} to {seen}")
        if newer >= at:
            raise SystemExit(f"{shared} already holds a state at clip {newer}, this one is at {at}")
        settings = {**state["args"], "comes_from": f"{run.name} at clip {seen}"}
        if reader is not None:
            settings.update(motion_reader=str(reader), motion_loss=motion_loss)
        if settings.get("motion_loss"):
            shutil.copyfile(settings["motion_reader"], shared / READER)
        mirror._copy({"params": train.pack(state["params"].items()), "ema": state["ema"], "step": state["step"], "seen": at,
                      "args": settings}, None)
        (shared / "config.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
        del state
    for _ in range(SETTLED):
        if at in mirror.notes().values():
            return seen, at
        time.sleep(1)
    raise SystemExit(f"the copy in {shared} is not complete")


def claim(shared: Path, take_over: bool) -> None:
    """Notes this machine as the one that trains the run."""
    note = shared / "machine.json"
    before = json.loads(note.read_text(encoding="utf-8")) if note.exists() else {}
    touched = max((p.stat().st_mtime for p in (note, *shared.glob("resume_*.json")) if p.exists()), default=0)
    if before.get("name", MACHINE) != MACHINE and time.time() - touched < BUSY_SECONDS and not take_over:
        raise SystemExit(f"{before['name']} trained this run {(time.time() - touched) / 60:.0f} minutes ago (--take-over if it has stopped)")
    note.write_text(json.dumps({"name": MACHINE, "since": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}), encoding="utf-8")


def go(shared: Path, out: Path, more: list[str], take_over: bool = False) -> list[str]:
    """The arguments of the trainer. A local state that is older than the shared one makes way for it."""
    notes = train.Mirror(out, shared, 0).notes()
    if not notes:
        raise SystemExit(f"{shared} holds no complete state")
    settings = json.loads((shared / "config.json").read_text(encoding="utf-8"))
    reader = ["--motion-reader", str(shared / READER)] if settings.get("motion_loss") else []
    if reader and not (shared / READER).exists():
        raise SystemExit(f"{shared / READER} has not arrived")
    claim(shared, take_over)
    here = out / "resume.pt"
    if here.exists() and torch.load(here, map_location="cpu", weights_only=False, mmap=True)["seen"] < max(notes.values()):
        here.replace(out / "resume_before.pt")
    return ["--out", str(out), "--mirror", str(shared), *recipe_flags(settings), *reader, *more]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["put", "go"])
    ap.add_argument("--shared", type=Path, required=True)
    ap.add_argument("--run", type=Path, help="put: the run folder")
    ap.add_argument("--clip", type=int, help="put: where the copy goes on in the clip order (default: where the run is)")
    ap.add_argument("--motion-reader", type=Path, help="put: a reader of wmgen.c3.reader for --motion-loss")
    ap.add_argument("--motion-loss", type=float, default=0.0, help="put: its weight in the training from there on")
    ap.add_argument("--out", type=Path, help="go: the run folder on this machine")
    ap.add_argument("--take-over", action="store_true", help="go: the other machine has stopped")
    args, more = ap.parse_known_args()
    if args.what == "put":
        seen, at = put(args.run, args.shared, args.clip, args.motion_reader, args.motion_loss)
        print(f"{args.shared} holds the state of {args.run.name} after {seen} clips and goes on at clip {at}", flush=True)
        return
    cmd = [sys.executable, "-m", "wmgen.c3.train", *go(args.shared, args.out, more, args.take_over)]
    print("running:", " ".join(cmd), flush=True)
    raise SystemExit(subprocess.call(cmd, creationflags=CREATE_NO_WINDOW if sys.platform == "win32" else 0))


if __name__ == "__main__":
    main()
