import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from tests.test_verify_rough import IDS, WHO, commanded, reads, table
from tools.verify import verify_r3 as r3
from tools.verify import verify_rough as vr
from tools.verify import verify_stage as vs
from wmgen.c3 import reader as rd
from wmgen.c3 import train

COMMAND = """--size 256 320 --batch 4 --accum 2 --workers 2 --seed 0 --lr 1e-4 --small-lr 5e-5 --action-lr 3e-4 --ema 0.999 --warmup 50
--action-input pose:bridge_orig_lerobot:scaled:-90 --view ego_view --fix-mirrored --fix-wrist --skip-frozen --rough --rough-dropout 0.1 --rough-only 0.5
--rough-lr 1e-4 --rough-start 0.1 --samples 128000 --final-clips 16000 --milestone 8000 --motion-loss 0.1 --change-settings"""  # STATUS 51 (마)


def run(what, folder, *options):
    """-> exit code and report"""
    with mock.patch.object(vs, "SCORES", str(folder)), mock.patch.object(sys, "argv", ["verify_r3.py", what, *options]), \
            contextlib.redirect_stdout(io.StringIO()):
        code = r3.main()
    report = json.loads((Path(folder) / f"c3_r3_{what}.json").read_text())
    return code, report


class Folder(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)


class SettingsTest(Folder):
    def test_the_registered_command(self):
        args = vars(train.parser().parse_args([*COMMAND.split(), "--motion-reader", r3.READER, "--out", "x"]))
        wanted = {**r3.TRAINED, **r3.MOTION}
        self.assertEqual({k: str(args[k]) if k == "motion_reader" else args[k] for k in wanted}, wanted)
        self.assertLessEqual(set(train.RECIPE), set(wanted))  # everything that shapes a training

    def test_the_options_for_the_gate(self):
        with mock.patch.object(vs, "main", lambda: sys.argv), mock.patch.object(sys, "argv", ["verify_r3.py", "gate"]):
            argv = r3.main()
        trained = vs.settings(argv[argv.index("--trained") + 1 :])
        self.assertEqual(trained, {**r3.TRAINED, **r3.MOTION, "step": 14000, "seen": 128000})
        self.assertEqual(argv[argv.index("--beat") + 1], "R1")
        self.assertEqual(Path(argv[argv.index("--adapter") + 1]).name, "adapter_0128000.pt")
        with mock.patch.object(vs, "main", lambda: sys.argv), mock.patch.object(sys, "argv", ["verify_r3.py", "gate", "--no-motion"]):
            argv = r3.main()
        self.assertEqual({k: v for k, v in vs.settings(argv[argv.index("--trained") + 1 :]).items() if trained[k] != v}, {"motion_loss": 0.0, "motion_reader": None})


class StartTest(Folder):
    def check(self, config=None, log=("from_clip", 64000), before=None, reader=None, options=()):
        run_, old = self.d / "r3", self.d / "r1"
        for folder in (run_, old):
            folder.mkdir(exist_ok=True)
            (folder / "plan.npz").write_text("the plan")
            (folder / "finder.pt").write_text("the finder")
        (self.d / "reader.pt").write_text("weights")
        said = {"verdict": {"motion loss": True}, "sha256": vr.sha256(self.d / "reader.pt"), **(reader or {})}
        (self.d / "c3_r3_reader.json").write_text(json.dumps(said))
        first = json.dumps({"from_clip": 16000}) + "\n" + json.dumps({"done": True, "clip": 64000}) + "\n"
        (old / "log.jsonl").write_text(first)
        (run_ / "log.jsonl").write_text((first if before is None else before) + json.dumps(dict([log])) + "\n")
        now = {**r3.TRAINED, **r3.MOTION, "motion_reader": str(self.d / "reader.pt"), "out": "x", "keep": -1}
        (run_ / "config.json").write_text(json.dumps({**now, **(config or {})}))
        r1 = {**{k: v for k, v in r3.TRAINED.items() if k != "drawer"}, **r3.STILL, "samples": 64000, "out": "y", "keep": -1}  # it knew no drawer
        with mock.patch.multiple(r3, R1=str(old), READER=str(self.d / "reader.pt"), MOTION={**r3.MOTION, "motion_reader": str(self.d / "reader.pt")}), \
                mock.patch.object(vs, "trained_with", lambda path: r1):
            return run("start", self.d, "--run", str(run_), *options)

    def test_a_right_start(self):
        code, report = self.check()
        self.assertEqual((code, report["problems"], report["began_at"]), (0, [], [64000]))
        self.assertEqual(self.check({"motion_loss": 0.0, "motion_reader": None}, options=("--no-motion",))[1]["problems"], [])

    def test_a_wrong_start(self):
        for change, n in (({"config": {"lr": 8e-5}}, 2), ({"config": {"motion_loss": 0.3}}, 1), ({"config": {"motion_reader": "x"}}, 1),  # lr: not as registered, not as R1
                          ({"config": {"keep": 4}}, 1), ({"log": ("from_clip", 0)}, 1), ({"log": ("step", 1)}, 1), ({"before": ""}, 2),
                          ({"reader": {"verdict": {"motion loss": False}}}, 1), ({"reader": {"sha256": "x"}}, 1), ({"options": ("--no-motion",)}, 2)):
            code, report = self.check(**change)
            self.assertEqual((code, len(report["problems"])), (1, n), (change, report["problems"]))


class ReaderTest(Folder):
    """A reader that always gives the same answer, on windows that all move in the same way."""

    def check(self, answer=1.0, told=None, args=None, names=None):
        """answer: what it reads, over the true motion; told: its own last line."""
        std = np.array(vs.read_json(vs.REPO, "open", "data", "train", "so100_action_statistics.json")["std"])
        moved = np.linspace(0, 1, 16)[:, None] * np.ones(6)
        (self.d / "actions").mkdir(exist_ok=True)
        for i in IDS[:4]:
            np.save(self.d / "actions" / f"{i}.npy", (20 + moved * std).astype(np.float32))
        pd.DataFrame({"sample_id": IDS[:4], "user": "u", "dataset": "d"}).to_csv(self.d / "windows.csv", index=False)
        torch.save({"latents": torch.randn(4, 4, 5, 8, 8).half(), "actions": torch.from_numpy(np.tile(20 + moved * std, (4, 1, 1))).float(),
                    "names": names or ["u/d"] * 4}, self.d / "latents.pt")
        net = rd.Reader(4, 1, 16, 64, 1, 1, (2, 2))
        with torch.no_grad():
            net.head[1].bias.copy_(torch.stack([torch.from_numpy(answer * moved).float().reshape(4, 4, 6).mean(0), torch.zeros(4, 6)], -1).flatten())
        still = float(moved[1:].mean())
        read = net(torch.zeros(1, 4, 5, 8, 8), torch.zeros(1))[0][0].detach().numpy()  # the same for each of the four latent frames
        right = float(np.abs(read[1:] - moved[1:]).mean())
        learned = {**r3.LEARNED, "plan": str(self.d / "r1" / "plan.npz"), "val_latents": str(self.d / "latents.pt"), "latents": str([Path("c3/latents_256x320")]),
                   **(args or {})}
        log = [{"step": 9500}, {"step": 10000, "final": True, "val": {"0.3": right, "still": still, **(told or {})}}]
        torch.save({"ema": net.state_dict(), "config": net.config, "args": learned, "log": log}, self.d / "reader.pt")
        with mock.patch.multiple(r3, READER=str(self.d / "reader.pt"), READ64=str(self.d / "latents.pt"), R1=str(self.d / "r1")), \
                mock.patch.object(vs, "SUB64", str(self.d)):
            return run("reader", self.d)

    def test_the_condition(self):
        for answer, good in ((1.0, True), (0.0, False)):  # it knows how far such a clip goes, it says that nothing moves
            code, report = self.check(answer)
            self.assertEqual((code, report["problems"], report["verdict"]), (0, [], {"motion loss": good}), report)
        self.assertAlmostEqual(report["ours"]["share"], 1.0, places=5)

    def test_what_is_wrong_is_found(self):
        for change, n in (({"args": {"steps": "20000"}}, 1), ({"args": {"plan": "other.npz"}}, 1), ({"args": {"latents": str([Path("c3/latents_256x320"), Path("more")])}}, 1),
                          ({"names": ["u/other"] * 4}, 1),
                          ({"answer": 0.0, "told": {"0.3": 0.3}}, 2)):  # another error than ours, and so another answer
            code, report = self.check(**change)
            self.assertEqual((code, len(report["problems"])), (1, n), (change, report["problems"]))


@mock.patch.object(vr, "DRAWS", 200)
@mock.patch.object(vr, "commanded", commanded)
class LookTest(Folder):
    def check(self, worse=0.0, visual=0.0, off=0.0, seen=72000):
        """worse, visual: by how much the action and the visual part of T are higher than those of R1. off: error of the T that the lead's file has."""
        old = {m: table(np.random.default_rng(0)).loc[IDS[:64]] for m in vs.IDMS}
        new = {m: t.assign(visual=t.visual + visual, T=t["T"] + visual + worse) for m, t in old.items()}
        found = {"c3_probe_r3_72k": new, "c3_probe_r1_48k": old}
        for name, t in (("r3_72k", new), ("r1_48k", old)):
            (self.d / "probe" / name).mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"T": {f"g0 t20 {m}": x["T"].mean() + off for m, x in t.items()}}).to_csv(self.d / "probe" / name / "summary.csv")
        for m in vs.IDMS:
            old[m].rename_axis("sample_id").to_csv(self.d / f"c3_gates_r1_sweep_g0_{m}_cpu.csv")
        self.asked = []
        settings = lambda folder, model, want, root, trained: self.asked.append((Path(folder).parent.name, Path(model).name, want["adapter_clips"], want["rough_only"])) or []
        usual = reads(pd.Series(np.full(192, 0.3), IDS))
        with mock.patch.object(r3, "C3", str(self.d)), \
                mock.patch.multiple(vs, check_settings=settings, trained_with=lambda path: {**r3.TRAINED, **r3.MOTION, "seen": seen, "step": 7000},
                                    score=lambda prefix, holdout, arms: {("g0", m): t for m, t in found[prefix].items()}), \
                mock.patch.multiple(vr, clips=lambda root: IDS[:64], windows=lambda: WHO, readings=lambda name: usual):
            return run("look", self.d)

    def test_the_rule(self):
        for worse, visual, good in ((0.0, 0.0, True), (0.004, 0.0, True), (0.006, 0.0, False), (0.0, 0.0029, True), (-0.02, 0.0031, False)):
            code, report = self.check(worse, visual)
            self.assertEqual((code, report["problems"], report["verdict"]), (0, [], {"motion loss": good}), (worse, visual))
            self.assertAlmostEqual(report["against_r1_48k"]["T"]["mean"], worse + visual)
        self.assertEqual(self.asked, [("r3_72k", "adapter_0072000.pt", 72000, False), ("r1_48k", "adapter_0048000.pt", 48000, False)])

    def test_what_is_wrong_is_found(self):
        self.assertEqual(len(self.check(off=0.01)[1]["problems"]), 4)  # two folders, two IDMs
        self.assertEqual(len(self.check(seen=71992)[1]["problems"]), 1)


class LaterTest(Folder):
    def test_a_second_look(self):
        for run_, clips, act in (("r1", 48000, 0.2), ("better", 96000, 0.19), ("worse", 96000, 0.21)):
            (self.d / run_).mkdir()
            (self.d / run_ / "log.jsonl").write_text(json.dumps({"clip": clips, "val": {"act_0.3": act, "act_1.0": act, "act_skill": 0.5, "rough_0.3": 0.1}}))
        for run_, second in (("better", False), ("worse", True)):
            with mock.patch.object(r3, "R1", str(self.d / "r1")):
                code, report = run("later", self.d, "--run", str(self.d / run_))
            self.assertEqual((code, report["verdict"], os.path.basename(report["run"])), (0, {"second look": second}, run_))


if __name__ == "__main__":
    unittest.main()
