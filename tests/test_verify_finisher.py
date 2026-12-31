"""The check of the finisher F (STATUS 66): the clips that it may learn, its settings, what it wrote down on the way, its last weights, and the options
with which the gate of R1F is checked."""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from tests.test_verify_r1a import COMMAND as COMMAND_OF_R1, HELD, Recordings, order, path
from tools.verify import verify_finisher as vf
from tools.verify import verify_r1a as va
from tools.verify import verify_rough as vr
from tools.verify import verify_stage as vs
from wmgen.c3 import train

COMMAND = """--size 480 640 --window 256 320 --noise-below 0.85 --batch 4 --accum 2 --workers 2 --seed 0 --lr 1e-4 --small-lr 5e-5 --action-lr 3e-4 --ema 0.999
--warmup 50 --action-input pose:bridge_orig_lerobot:scaled:-90 --view ego_view --fix-mirrored --fix-wrist --skip-frozen --rough --rough-dropout 0.1
--rough-only 0 --rough-lr 1e-4 --action-dropout 0 --first-sample 48000 --samples 58000 --final-clips 10000 --milestone 5000 --val-every 0
--init-adapter r1/adapter_0064000.pt --solid c36381d060dbede5992ec0c859f8aff6cc3b6f8a9898c8680082ba56e722a5f1
--joints adc110cf9e5b2b199241fbd8bc3b16119ac39b2906e0a76e7b6fb40d3cd2faaf --shapes s1 r1_last --out f"""  # as the text of STATUS 66 has it


class SettingsTest(unittest.TestCase):
    def test_the_registered_settings(self):
        said, usual = (vars(train.parser().parse_args(c.split())) for c in (COMMAND, COMMAND_OF_R1 + " --out x"))
        self.assertEqual({k: said[k] for k in vf.TRAINED}, vf.TRAINED)
        self.assertFalse([k for k in said if said[k] != usual[k] and k not in {*vf.TRAINED, *va.FREE}])  # all else is as in the training of R1
        self.assertLessEqual({*train.RECIPE, "window", "noise_below"}, set(vf.TRAINED))
        self.assertEqual((vf.STEPS * said["batch"] * said["accum"], vf.LAST), (said["samples"] - said["first_sample"], "adapter_0058000.pt"))

    def test_the_learning_rate(self):
        self.assertEqual([round(vf.rate(*x), 4) for x in ((1, 48008), (25, 48200), (50, 48400), (625, 53000), (1250, 58000))], [0.02, 0.491, 0.964, 0.55, 0.1])

    def test_the_options_for_the_gate(self):
        with mock.patch.object(vs, "main", lambda: sys.argv), mock.patch.object(sys, "argv", ["verify_finisher.py", "gate"]):
            argv = vf.main()
        at = argv.index
        names = lambda o, n=1: ["/".join(Path(x).parts[-2:]) for x in argv[at(o) + 1 : at(o) + 1 + n]]
        self.assertEqual([names(o) for o in ("--gate", "--submission", "--adapter", "--again-adapter")], [["c3_gates/r1f"], ["submissions/c3_r1f"], ["r1/adapter_0064000.pt"], ["f/adapter_0058000.pt"]])
        self.assertEqual((names("--first-from", 2), argv[at("--again") + 1], argv[at("--beat") + 1]), (["c3_gates/r1n", "submissions/c3_r1n"], "0.85", "R1n"))
        self.assertTrue({"--net-blowups", "--judged-only"} < set(argv))
        self.assertEqual(vs.settings(argv[at("--expect") + 1 : at("--again-trained")]), {"guidance": 2, "size": [256, 320], "shift": 5.0, "rough_only": False, "adapter_clips": 64000})
        self.assertEqual(vs.settings(argv[at("--again-trained") + 1 :]), {**vf.TRAINED, "step": 1250, "seen": 58000})
        self.assertIn("R1F", vr.RIVALS)


class StartTest(Recordings):
    """A training of four clips, the third to the sixth of R1's order. b/two 3 is a recording of c/three 0, which judges, from another camera."""

    ORDER = [("a/one", 0, 0), ("b/two", 0, 7), ("a/one", 1, 3), ("b/two", 3, 1), ("a/one", 2, 5), ("b/two", 2, 9), ("a/one", 3, 0)]

    def start(self, config=None, log=(), clips=ORDER, finder="the finder", first=7, shapes=(2, 3, 5), errors=((2, 0.85), (3, 0.3), (4, 0.7), (5, 0.1)), judges=(("c/three", 0), ("b/two", 1)),
              own_order=None, last=None):
        """`start` on it. shapes: the clips whose arm has a place; the camera of the clip 4 is not known. errors: the noise level of the clips that were
        learned. last: what is changed in the weights at the end, None: they are not there yet"""
        run, r1, splits, places = (self.d / n for n in ("f", "r1", "splits", "places"))
        for folder in (run, r1, splits, places):
            folder.mkdir(exist_ok=True)
        np.savez(r1 / "plan.npz", **order(clips))
        (run / "plan.npz").write_bytes((r1 / "plan.npz").read_bytes())
        if own_order:
            np.savez(run / "plan.npz", **order(own_order))
        for f, text in ((run / "finder.pt", finder), (r1 / "finder.pt", "the finder"), (run / "solid.npz", "the model"), (run / "joints.pt", "the network")):
            f.write_text(text)
        own = {k: vr.sha256(run / f) for k, f in va.OWN.items()}
        registered = {**vf.TRAINED, **own, "first_sample": 2, "samples": 6, "final_clips": 4}
        weights = {"a": torch.arange(4.0), "b": torch.ones(2, 2)}
        torch.save({"ema": weights, "args": {}, "seen": first, "step": 1}, r1 / "adapter_0000007.pt")
        end = {"seen": 6, "step": 1, "a": torch.arange(4.0) + 0.1, "b": torch.zeros(2, 2), **(last or {})}
        (run / "adapter_0000006.pt").unlink(missing_ok=True)
        if last is not None:
            torch.save({"ema": {k: v for k, v in end.items() if torch.is_tensor(v)}, "args": {**registered, **end.get("args", {})}, "seen": end["seen"], "step": end["step"]}, run / "adapter_0000006.pt")
        for (name, f), e in zip(va.JUDGES.items(), judges):
            pd.DataFrame({"parquet": [path(*e)]}).to_csv(splits / f, index=False)
        (splits / "holdout_v1.json").write_text(json.dumps({"val_datasets": HELD}))
        (places / "made.json").write_text(json.dumps({**own, **va.SHAPES}))
        names = np.array([f"{path(r, i)}:{s}" for r, i, s in [*clips, ("d/four", 1, 0)]])  # the places were worked out for other trainings too
        np.savez(places / "000000.npz", clips=names, there=np.array([*shapes, len(clips)], np.int32), error=np.array([[0.1, 0.05]] * (len(shapes) + 1)))
        (r1 / "config.json").write_text(json.dumps({**va.REGISTERED, "samples": 7, "autograd": False, "workers": 2, "out": "x"}))
        (run / "config.json").write_text(json.dumps({**registered, "autograd": False, "workers": 2, "out": "y", "init_adapter": str(r1 / "adapter_0000007.pt"), "shapes": [str(places)], **(config or {})}))
        (run / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [{"from_clip": 2}, {"step": 1, "clip": 4, "lr_scale": 0.011}, *log]))
        (run / "clip_errors.csv").write_text("".join(f"{c},{s:.4f},{0.1 + c / 100:.5f}\n" for c, s in errors) + "5,0.9")  # half a line
        with mock.patch.multiple(vf, BEGIN=2, END=6, STEPS=1, OWN=own, TRAINED=registered, IN_THE_END={**registered, "step": 1, "seen": 6}, LAST="adapter_0000006.pt"), \
                mock.patch.multiple(va, R1=str(r1), KNOWS=7, SPLITS=str(splits), index=lambda: self.episodes, MODELS={"R1n": str(r1 / "adapter_0000007.pt")}), \
                mock.patch.object(vs, "SCORES", str(self.d)), mock.patch.object(vr, "learned_from", lambda plan, count: [(k, "robot", 0) for k in range(count) if k != 4]), \
                mock.patch.object(sys, "argv", ["verify_finisher.py", "start", "--run", str(run)]), contextlib.redirect_stdout(io.StringIO()):
            code = vf.main()
        return code, json.loads((self.d / "c3_f_start.json").read_text())

    def test_a_right_training(self):
        code, report = self.start()
        self.assertEqual((code, report["problems"], report["began_at"], report["learned"]), (0, [], [2], 4))
        self.assertEqual(report["order"], {"clips": 4, "episodes": 4, "robots": 2, "from another camera": {"clips": 1, "windows": ["holdout 0"]}})
        self.assertEqual((report["shapes"]["clips"], report["errors"], "weights" in report), (3, {"clips": 4, "highest noise level": 0.85}, False))
        code, report = self.start(last={})
        self.assertEqual((code, report["problems"], report["weights"]["tensors"], report["errors"]["error in the first and the last quarter"]), (0, [], 2, [0.12, 0.15]))
        self.assertAlmostEqual(report["weights"]["changed by"], (4.04 / 18) ** 0.5, places=3)

    def test_what_is_wrong_is_found(self):
        change = lambda k, c: self.ORDER[:k] + [c] + self.ORDER[k + 1 :]
        for how, what in (({"config": {"window": None}}, "the training runs with window"), ({"config": {"noise_below": 1.0}}, "with noise_below"), ({"config": {"size": [256, 320]}}, "with size"),
                          ({"config": {"solid": None}}, "with solid"), ({"config": {"joints": None}}, "with joints"), ({"config": {"action_dropout": 0.1}}, "with action_dropout"),
                          ({"config": {"autograd": True}}, "R1 had"), ({"config": {"init_adapter": "r3.pt"}}, "the training began with"), ({"first": 6}, "the training began with"),
                          ({"finder": "another"}, "finder.pt is not"), ({"log": [{"from_clip": 0}]}, "began at the clips"), ({"log": [{"step": 2, "clip": 6, "lr_scale": 0.5}]}, "learning rate"),
                          ({"shapes": (2, 3)}, "3 clips have a known camera, but 2 a shape"), ({"shapes": (2, 3, 4, 5)}, "but 4 a shape"),
                          ({"clips": change(4, ("c/three", 1, 0))}, "1 episodes are of robots that the split has kept"), ({"judges": (("c/three", 0), ("a/one", 2))}, "windows that judge come from 1"),
                          ({"own_order": change(6, ("a/one", 3, 1))}, "the order of the clips is not"), ({"errors": ((2, 0.8), (6, 0.8))}, "1 clips lie outside"),
                          ({"errors": ((2, 0.8), (3, 0.8512))}, "above the noise level"), ({"last": {}, "errors": ((2, 0.8), (3, 0.1), (5, 0.1))}, "1 clips are missing"),
                          ({"last": {"seen": 5}}, "were trained with seen"), ({"last": {"args": {"window": None}}}, "were trained with window"), ({"last": {"b": torch.ones(2, 2)}}, "1 of 2 tensors have not changed"),
                          ({"last": {"b": torch.ones(2)}}, "holds other tensors"), ({"last": {"a": torch.full((4,), torch.nan)}}, "not finite")):
            code, report = self.start(**how)
            self.assertTrue(code == 1 and len(report["problems"]) == 1 and what in report["problems"][0], (how, report["problems"]))


if __name__ == "__main__":
    unittest.main()
