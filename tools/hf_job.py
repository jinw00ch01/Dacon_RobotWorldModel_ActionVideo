"""The training N2 (docs/STATUS.md 42) as a paid Hugging Face job, for when Colab gives no GPU.

python -m tools.hf_job pack open.zip train.tar
    A tar of data/train and nothing else: the evaluation inputs and the submission kit stay on this computer (rules 3, 7).
python -m tools.hf_job start --bucket <account>/dacon-wm --commit <pushed commit> [--check] [--submit]
    Prints the job. With --submit it starts, and costs money from then on. The private bucket holds train.tar and gets the
    state of the run every 25 minutes in c3/<name>, laid out like the Drive folder of colab/train_cosmos3_nano.ipynb.
    --check runs the preparation alone on the cheapest CPU machine and tries how the bucket takes a state.
python -m tools.hf_job train --shared /shared
    The command inside the job. The same job started again goes on from the state in the bucket.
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
              "--samples", str(a.samples), "--hours", str(a.hours), *(["--check"] if a.check else [])]
    steps = ["apt-get -qq update", "apt-get -qq install -y git > /dev/null", f"git clone -q {REPOSITORY} /work/repo",
             "cd /work/repo", f"git checkout -q {a.commit}", " ".join(inside)]
    return ["jobs", "run", "--detach", "--flavor", flavor(a), "--timeout", f"{minutes(a)}m", "--name", f"dacon-{a.name}",
            "--volume", f"hf://buckets/{a.bucket}:/shared", IMAGE, "bash", "-c", " && ".join(steps)]


def flavor(a: argparse.Namespace) -> str:
    return "cpu-basic" if a.check else "rtx-pro-6000"


def minutes(a: argparse.Namespace) -> int:  # the job is stopped after this long whatever it does
    return 45 if a.check else round(a.hours * 60) + SPARE


def training(a: argparse.Namespace, root: Path, workers: int) -> list[str]:
    from wmgen.c3.n1 import DECIDED
    return ["--out", str(a.work / "run"), "--mirror", str(a.shared / "c3" / a.name), "--train-root", str(root),
            "--size", "256", "320", "--first-sample", str(a.first), *DECIDED["flags"], *DECIDED["input"],
            "--samples", str(a.samples), "--final-clips", "16000", "--finish-in-session", "--max-hours", str(a.hours),
            "--batch", "8", "--accum", "1", "--workers", str(workers)]  # after the recipe, whose batch is for 8 GB


def try_state(folder: Path, mib: int = 900) -> None:
    """Write a file as large as a state twice in the same place, as wmgen.c3.train.Mirror does, and look at it again."""
    folder.mkdir(parents=True, exist_ok=True)
    path, block = folder / "try.bin", os.urandom(2**20)
    for size in (mib, mib // 2):
        start = time.time()
        with open(path, "wb") as f:
            for _ in range(size):
                f.write(block)
        assert path.stat().st_size == size * 2**20, "the bucket shows another size than what was written"
        print(f"bucket: {size} MiB written in {time.time() - start:.0f}s", flush=True)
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
    if a.check:
        try_state(a.shared / "c3" / f"{a.name}_check")
        return say("the preparation works")
    from wmgen.c3 import weights as wt
    run("wmgen.fetch", wt.REPO, "--revision", wt.REVISION, "--include", *wt.NEEDED)
    say("weights here")
    run("wmgen.c3.train", *training(a, root, min(16, max(2, os.cpu_count() - 2))),
        env={**os.environ, "WM_ACTION_STATS": str(root / "so100_action_statistics.json")})


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("pack")
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    for name in ("start", "train"):
        p = sub.add_parser(name)
        p.add_argument("--name", default="n2")
        p.add_argument("--first", type=int, default=64_000, help="where the run starts in the clip order")
        p.add_argument("--samples", type=int, default=128_000, help="where it ends")
        p.add_argument("--hours", type=float, default=3.25, help="the training ends by then, with the learning rates let down")
        p.add_argument("--check", action="store_true")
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
