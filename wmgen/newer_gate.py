"""Submission 5 with one more step in front: commands of a robot that counts lift and elbow as newer LeRobot software does are
rewritten to the older way (wmgen.conventions). Registered in docs/STATUS.md 31; the limits below were fixed before the GPU run.

One GPU job: generate, score, judge, and only on PASS build the 216 clips and the CSV. Resumable: finished steps are skipped.

The test is made of the 64 holdout windows with their commands written the newer way (made by the verifier). Pictures and true
videos are those of holdout_v1_sub64, and so are the commands that the videos are scored against.
  w  submission 5 as it is
  r  with the rewriting. It gives back the original commands bit for bit, so these videos exist: they are submission 5's for
     the untouched windows. Four of them are generated again to show it.
T = 0.3 DINO + 0.3 R3D + 0.4 Action per window; every number is r - w, paired by window. PASS only if all of LIMITS hold.
T_written scores the motion against the commands as this robot writes them. That is what the leaderboard compares with; if its
extractor reads joints the older way, only the picture part can improve there. So T_written must not get worse.

Finished on 2026-12-25 (docs/STATUS.md 37) at commit 6eefd6b, before wmgen.conventions turned the wrist too: run it there.

python -m wmgen.newer_gate
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from wmgen.c2_gate import DINO_BLOWUP, bootstrap_ci, cluster_ci
from wmgen.c2_run import ADAPTER, GUIDANCE, IDMS, THRESHOLD, psnr, run
from wmgen.conventions import looks_newer, to_newer
from wmgen.video_io import read_mp4
from wmscore.data import load_action_stats

SH = Path(r"C:\Dacon\WM_Shared")
EVAL = Path(r"C:\Dacon\RobotWorldModel_ActionVideo\open\data\eval")
FULL, SUB64, NEW64, ROUTED = (SH / n for n in ("holdout_v1", "holdout_v1_sub64", "holdout_v1_sub64_newdegrees", "holdout_v1_route5"))
OUT = SH / "newer_gates"
SUB5, SUBMISSION = SH / "submissions" / "sub5", SH / "submissions" / "sub5_newer"
NAME = "submission_v2long_s16000_g3_absauto_newer_anchor_t20.csv"
ANCHORED = f"anchor_t{THRESHOLD}"
CHANGED = 62  # inference clips that the rule rewrites; a check that the rule is still the registered one

LIMITS = {
    "rewritten windows recognized, at least": 60,  # of 64
    "untouched holdout windows recognized, at most": 0,  # of 192: only then does the step cost nothing elsewhere
    "mean T, idm_v2, at most": -0.012,
    "mean T, idm_v1, at most": -0.006,
    "upper end of both 95% intervals of T, idm_v2, below": 0.0,  # bootstrap over windows and over uploaders
    "mean picture part, below": 0.0,  # 0.3 DINO + 0.3 R3D
    "mean T_written, each idm, at most": 0.0,
    "windows with DINO worse by 0.15, at most": 2,
}


def as_written(commands: np.ndarray) -> np.ndarray:
    """What this gate took for the newer way: the wrist roll was still left as it is."""
    out = to_newer(commands)
    out[..., 4] = commands[..., 4]
    return out


def commands(root: Path) -> dict[str, np.ndarray]:
    return {p.stem: np.load(p) for p in sorted((root / "actions").glob("*.npy"))}


def scores(folder: Path, name: str, idm: str) -> pd.DataFrame:
    """Per window: the scorer's numbers, plus those against the commands as a robot of the newer kind writes them."""
    d = pd.read_csv(folder / f"{name}_{idm}.csv").set_index("sample_id")
    read, true, (mean, std) = np.load(folder / f"{name}_{idm}.idm_pred.npz"), commands(SUB64), load_action_stats()
    d["picture"] = 0.3 * d.dino + 0.3 * d.r3d
    d["T"] = d.picture + 0.4 * d.action
    d["action_written"] = [float(np.abs(read[i] - (as_written(true[i]) - mean) / std).mean()) for i in d.index]
    d["T_written"] = d.picture + 0.4 * d.action_written
    return d


def judge(folder: Path, found: int, wrong: int) -> dict:
    """found: rewritten windows that the rule recognizes; wrong: untouched holdout windows that it takes for rewritten ones."""
    numbers = ["dino", "r3d", "action", "action_written", "picture", "T", "T_written"]
    r, w = ({i: scores(folder, name, i) for i in IDMS} for name in "rw")
    diff = {i: r[i][numbers] - w[i].loc[r[i].index, numbers] for i in IDMS}
    user, t = r["idm_v2"].user.to_numpy(), diff["idm_v2"]["T"].to_numpy()
    ends = {"windows": bootstrap_ci(t), "uploaders": cluster_ci(t, user)}
    worse = int((diff["idm_v2"].dino > DINO_BLOWUP).sum())
    limit = list(LIMITS.values())
    held = [found >= limit[0], wrong <= limit[1], t.mean() <= limit[2], diff["idm_v1"]["T"].mean() <= limit[3],
            max(e[1] for e in ends.values()) < limit[4], diff["idm_v2"].picture.mean() < limit[5],
            max(d.T_written.mean() for d in diff.values()) <= limit[6], worse <= limit[7]]
    return {"PASS": bool(all(held)), "held": {k: bool(h) for k, h in zip(LIMITS, held)}, "limits": LIMITS, "n": len(t),
            "recognized": found, "wrongly_recognized": wrong, "windows_with_dino_worse": worse, "T_interval": ends,
            "difference": {i: d.mean().round(5).to_dict() for i, d in diff.items()},
            "w": {i: d[numbers].mean().round(5).to_dict() for i, d in w.items()}}


def videos(folder: Path) -> list[Path]:
    return sorted(folder.glob("*.mp4"))


def generate(root: Path, out: Path, *more: str, n: int | None = None) -> None:
    if len(videos(out)) < (n or len(commands(root))):
        run("wmgen.gen_cosmos_ac", "--adapter", str(ADAPTER), "--eval-root", str(root), "--out", str(out), "--guidance", GUIDANCE,
            "--abs-mode", "auto", *more)


def anchor(root: Path, raw: Path, out: Path) -> None:
    if len(videos(out)) < len(videos(raw)):
        run("wmgen.apply_anchor", "--pred", str(raw), "--eval-root", str(root), "--out", str(out), "--threshold", THRESHOLD)


def test() -> bool:
    """Generate and score w, collect and score r, judge."""
    true, written = commands(SUB64), commands(NEW64)
    assert all(np.array_equal(written[i], as_written(true[i])) for i in true) and len(written) == len(true)
    found = [i for i in written if looks_newer(written[i])]
    wrong = sum(looks_newer(a) for a in commands(FULL).values())

    w, r = OUT / "w" / ANCHORED / "videos", OUT / "r" / "videos"
    generate(NEW64, OUT / "w" / "raw" / "videos")
    anchor(NEW64, OUT / "w" / "raw" / "videos", w)
    r.mkdir(parents=True, exist_ok=True)
    for i in true:
        routed = ROUTED / "pred" / "auto_anchor_t20" / "videos" / f"{i}.mp4"  # submission 5 reads a joint of these relative
        usual = SUB64 / "pred" / "v2long_s16000_g3_anchor_t20" / "videos" / f"{i}.mp4"
        shutil.copy2((routed if routed.exists() else usual) if i in found else w / f"{i}.mp4", r / f"{i}.mp4")
    generate(NEW64, OUT / "again" / "videos", "--convert-newer", "--limit", "4", n=4)
    same = {p.stem: psnr(read_mp4(p), read_mp4(SUB64 / "pred" / "v2long_s16000_g3" / "videos" / p.name)) for p in videos(OUT / "again" / "videos")}
    (OUT / "again.json").write_text(json.dumps(same, indent=1), encoding="utf-8")
    assert min(same.values()) >= 99, f"rewritten commands do not give the known videos: {same}"

    for name, pred in (("w", w), ("r", r)):
        for idm, path in IDMS.items():
            if not (OUT / f"{name}_{idm}.json").exists():
                run("wmscore.score", "--pred", str(pred), "--holdout", str(SUB64), "--idm", str(path), "--out", str(OUT / f"{name}_{idm}.json"),
                    "--save-pred")
    verdict = judge(OUT, len(found), wrong)
    (OUT / "verdict.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    print(json.dumps(verdict, indent=1), flush=True)
    return verdict["PASS"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def still_the_same(given, changed, new: Path, old: Path) -> list[str]:
    """Every clip outside `changed` must be the old file. Returns the changed ones that are too: without any motion in the
    commands the anchored video is the first picture, whichever way they are read."""
    same = {i for i in given if sha(new / f"{i}.mp4") == sha(old / f"{i}.mp4")}
    untouched = set(given) - set(changed)
    assert untouched <= same, f"{len(untouched - same)} clips differ from submission 5 without a reason: {sorted(untouched - same)[:5]}"
    return sorted(same - untouched)


def build() -> None:
    """The 216 clips: submission 5's own files where nothing changes, new ones for the robots that the rule recognizes."""
    given = commands(EVAL)
    changed = [i for i, a in given.items() if looks_newer(a)]
    assert len(given) == 216 and len(changed) == CHANGED, f"{len(changed)} of {len(given)} clips would change, {CHANGED} are registered"
    raw, anchored = SUBMISSION / "raw" / "videos", SUBMISSION / ANCHORED / "videos"
    raw.mkdir(parents=True, exist_ok=True)
    for i in set(given) - set(changed):
        shutil.copy2(SUB5 / "raw" / "videos" / f"{i}.mp4", raw / f"{i}.mp4")
    generate(EVAL, raw, "--convert-newer")
    anchor(EVAL, raw, anchored)
    same = still_the_same(given, changed, anchored, SUB5 / ANCHORED / "videos")
    choice = {"chosen": "v2long_s16000", "adapter": str(ADAPTER), "guidance": float(GUIDANCE), "anchor_threshold": float(THRESHOLD),
              "abs_mode": "auto", "convert_newer": True, "seed": 0, "gate": str(OUT / "verdict.json"), "changed": changed, "changed_but_same_video": same}
    (SUBMISSION / "choice.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
    csv = SUBMISSION / NAME
    if not csv.exists():
        run("wmgen.make_kit_csv", "--videos", str(anchored), "--out", str(csv))
    print(json.dumps({"csv": str(csv), "bytes": csv.stat().st_size, "sha256": sha(csv), "changed": len(changed), "of them the same video": len(same)}), flush=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if test():
        build()
    else:
        print("the gate is not passed: no CSV, submission 5 stays the base", flush=True)


if __name__ == "__main__":
    main()
