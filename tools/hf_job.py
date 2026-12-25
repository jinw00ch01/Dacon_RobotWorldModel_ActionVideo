"""The training N2 (docs/STATUS.md 42 and 46) as a paid Hugging Face job, for when Colab gives no GPU.

python -m tools.hf_job pack open.zip train.tar
    A tar of data/train and nothing else: the evaluation inputs and the submission kit stay on this computer (rules 3, 7).
    It goes to a bucket as train.tar, and the state to start from (wmgen.c3.carry_on put) as the folder c3/<name>. A new bucket
    is public unless --private is given. This one holds competition data, so it must be private before anything is copied:
    hf buckets create <account>/dacon-wm --private
    hf buckets cp train.tar hf://buckets/<account>/dacon-wm/train.tar
    hf buckets sync "G:/내 드라이브/dacon_wm/c3/n2" hf://buckets/<account>/dacon-wm/c3/n2
python -m tools.hf_job start --bucket <account>/dacon-wm --commit <pushed commit> [--check] [--submit]
    Prints the job. With --submit it starts, and costs money from then on. It goes on from the state in c3/<name>, which it
    replaces every 25 minutes, as colab/train_cosmos3_nano.ipynb does in Drive. Without a state it stops, unless --start-new
    says to begin with the public weights. --take-over is for a job that follows another one within the hour.
    --check runs the preparation alone on the cheapest CPU machine and tries how the bucket takes a state.
python -m tools.hf_job train --shared /shared
    The command inside the job.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

REPOSITORY = "https://github.com/jinw00ch01/Dacon_RobotWorldModel_ActionVideo"
IMAGE = "pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime"  # the PyTorch of Ultra, with the CUDA that an RTX PRO 6000 needs
PACKAGES = ["diffusers==0.40.0", "peft==0.21.2", "transformers==5.18.0", "accelerate", "safetensors", "einops", "av",
            "opencv-python-headless", "pandas", "pyarrow"]  # as in the notebook
PRICES = {"rtx-pro-6000": 2.75, "cpu-basic": 0.01}  # dollars an hour, `hf jobs hardware` on 2026-12-25
TRAIN = "data/train/"
SPARE = 20  # minutes for the preparation and the last save, on top of --hours
SWITCHES = ("check", "start_new", "take_over")


def pack(archive: Path, out: Path) -> int:
    with zipfile.ZipFile(archive) as z, tarfile.open(out, "w") as t:
        files = [i for i in z.infolist() if i.filename.startswith(TRAIN) and not i.is_dir()]
        for i in files:
            info = tarfile.TarInfo(i.filename)
            info.size = i.file_size
            with z.open(i) as f:
                t.addfile(info, f)
    return len(files)


def job(a: argparse.Namespace) -> list[str]:
    inside = ["python", "-m", "tools.hf_job", "train", "--shared", "/shared", "--name", a.name, "--first", str(a.first),
              "--samples", str(a.samples), "--hours", str(a.hours),
              *(f"--{x.replace('_', '-')}" for x in SWITCHES if getattr(a, x))]
    steps = ["apt-get -qq update", "apt-get -qq install -y git > /dev/null", f"git clone -q {REPOSITORY} /work/repo",
             "cd /work/repo", f"git checkout -q {a.commit}", " ".join(inside)]
    return ["jobs", "run", "--detach", "--flavor", flavor(a), "--timeout", f"{minutes(a)}m", "--name", f"dacon-{a.name}",
            "--volume", f"hf://buckets/{a.bucket}:/shared", IMAGE, "bash", "-c", " && ".join(steps)]


def flavor(a: argparse.Namespace) -> str:
    return "cpu-basic" if a.check else "rtx-pro-6000"


def minutes(a: argparse.Namespace) -> int:  # the job is stopped after this long whatever it does
    return 45 if a.check else round(a.hours * 60) + SPARE


def training(a: argparse.Namespace, root: Path, workers: int) -> list[str]:
    """The module and its options, chosen like in the notebook: from the state in the folder, else from the public weights."""
    from wmgen.c3.n1 import DECIDED
    from wmgen.c3.train import Mirror
    folder, out = a.shared / "c3" / a.name, a.work / "run"
    end = ["--out", str(out), "--train-root", str(root), "--samples", str(a.samples), "--final-clips", "16000",
           "--finish-in-session", "--max-hours", str(a.hours),
           "--batch", "8", "--accum", "1", "--workers", str(workers)]  # after a recipe for 8 GB
    if Mirror(out, folder, 0).notes():
        return ["wmgen.c3.carry_on", "go", "--shared", str(folder), *(["--take-over"] if a.take_over else []), *end]
    if not a.start_new:
        raise SystemExit(f"{folder} holds no complete state to go on from (--start-new begins with the public weights)")
    return ["wmgen.c3.train", "--mirror", str(folder), "--size", "256", "320", "--first-sample", str(a.first),
            *DECIDED["flags"], *DECIDED["input"], *end]


def try_state(folder: Path, mib: int = 900) -> None:
    """Write a file as large as a state twice in the same place, as wmgen.c3.train.Mirror does, and look at it again. A folder
    in the cloud may show an older size for a moment (Google Drive did), but not for as long as a minute."""
    folder.mkdir(parents=True, exist_ok=True)
    path, block = folder / "try.bin", os.urandom(2**20)
    for size in (mib, mib // 2):
        start = time.time()
        with open(path, "wb") as f:
            for _ in range(size):
                f.write(block)
        written = time.time()
        while path.stat().st_size != size * 2**20:
            if time.time() - written > 60:
                raise SystemExit("the bucket shows another size than what was written")
            time.sleep(1)
        print(f"bucket: {size} MiB written in {written - start:.0f}s, its size right after {time.time() - written:.0f}s", flush=True)
    path.unlink()


def train(a: argparse.Namespace) -> None:
    clock = time.time()
    say = lambda text: print(f"[{time.time() - clock:.0f}s] {text}", flush=True)
    say(f"{os.cpu_count()} CPUs, /dev/shm {shutil.disk_usage('/dev/shm').free / 2**30:.1f} GiB, disk "
        f"{shutil.disk_usage(a.work).free / 2**30:.0f} GiB")
    run = lambda *cmd, **kw: subprocess.check_call([sys.executable, "-m", *cmd], **kw)
    run("pip", "-q", "install", *PACKAGES)
    say("packages installed")
    data = a.work / "data"
    with tarfile.open(a.shared / "train.tar") as t:
        t.extractall(data, filter="data")
    root = data / TRAIN
    if [p.name for p in (data / "data").iterdir()] != ["train"] or not (root / "so100_action_statistics.json").exists():
        raise SystemExit("train.tar must hold data/train and nothing else")
    say(f"{sum(1 for p in root.rglob('*') if p.is_file())} files unpacked")
    command = training(a, root, min(16, max(2, os.cpu_count() - 2)))  # stops here if there is nothing to go on from
    say(" ".join(command))
    if a.check:
        try_state(a.shared / "c3" / f"{a.name}_check")
        return say("the preparation works")
    from wmgen.c3 import weights as wt
    run("wmgen.fetch", wt.REPO, "--revision", wt.REVISION, "--include", *wt.NEEDED)
    say("weights here")
    run(*command, env={**os.environ, "WM_ACTION_STATS": str(root / "so100_action_statistics.json")})


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("pack")
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    for name in ("start", "train"):
        p = sub.add_parser(name)
        p.add_argument("--name", default="n2")
        p.add_argument("--first", type=int, default=64_000, help="with --start-new: where the run starts in the clip order")
        p.add_argument("--samples", type=int, default=128_000, help="where it ends")
        p.add_argument("--hours", type=float, default=3.25, help="the training ends by then, with the learning rates let down")
        for switch in SWITCHES:
            p.add_argument(f"--{switch.replace('_', '-')}", action="store_true")
        if name == "start":
            p.add_argument("--bucket", required=True)
            p.add_argument("--commit", required=True)
            p.add_argument("--submit", action="store_true")
        else:
            p.add_argument("--shared", type=Path, required=True)
            p.add_argument("--work", type=Path, default=Path("/work"))
    return ap


def main() -> None:
    a = parser().parse_args()
    if a.what == "pack":
        print(f"{pack(a.archive, a.out)} files, {a.out.stat().st_size / 1e9:.2f} GB")
    elif a.what == "train":
        train(a)
    else:
        print(f"{flavor(a)} for at most {minutes(a)} minutes, at most ${minutes(a) / 60 * PRICES[flavor(a)]:.2f}", flush=True)
        hf = shutil.which("hf", path=str(Path(sys.executable).parent)) or "hf"
        cmd = job(a)
        subprocess.check_call([hf, *(cmd if a.submit else [*cmd[:2], "--dry-run", *cmd[2:]])],
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), stdout=sys.stdout, stderr=sys.stderr)


if __name__ == "__main__":
    main()
