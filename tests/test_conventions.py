"""LeRobot's older and newer way of counting shoulder lift and elbow."""
import json
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from wmgen import conventions, gen_cosmos_ac, newer_gate
from wmgen.c3 import gen as c3_gen
from wmgen.c3.pose import ActionInput
from wmgen.conventions import looks_newer, score, to_newer, to_older
from wmgen.mirrored import turn_round
from wmgen.offset_route import ENVELOPES, load_envelope
from wmscore import data as wdata

REPO = Path(__file__).resolve().parents[1]


def window(lift, elbow, flex, seed=0):
    """16 commands that go from the first to the second value of each joint, with a little noise."""
    t = np.linspace(0, 1, 16)
    x = np.random.default_rng(seed).normal(0, 0.3, (16, 6))
    for j, (a, b) in ((1, lift), (2, elbow), (3, flex)):
        x[:, j] += a + (b - a) * t
    return x.astype(np.float32)


class ConversionTest(unittest.TestCase):
    def test_formula_of_the_documentation(self):
        x = window((120, 80), (100, 60), (60, 70)) + np.float32([0, 0, 0, 0, 40, 0])
        before = x.copy()
        y = to_newer(x)
        np.testing.assert_array_equal(x, before)
        np.testing.assert_array_equal(y[:, [0, 3, 5]], x[:, [0, 3, 5]])
        np.testing.assert_array_equal(y[:, 4], -x[:, 4])
        np.testing.assert_allclose(y[:, 1], -(x[:, 1] - 90), rtol=1e-6)
        np.testing.assert_allclose(y[:, 2], x[:, 2] - 90, rtol=1e-6)
        np.testing.assert_allclose(to_older(y), x, atol=1e-4)
        no_wrist = y.copy()
        no_wrist[:, 4] = x[:, 4]
        np.testing.assert_array_equal(newer_gate.as_written(x), no_wrist)
        self.assertEqual((looks_newer(y), looks_newer(x)), (looks_newer(no_wrist), False))  # the rule does not look at the wrist

    def test_batches_and_torch(self):
        x = np.stack([window((120, 80), (100, 60), (60, 70), s) for s in range(3)])
        t = torch.from_numpy(x)
        for convert in (to_older, to_newer):
            np.testing.assert_array_equal(convert(t).numpy(), convert(x))
        np.testing.assert_array_equal(t.numpy(), x)
        np.testing.assert_allclose(score(x), [score(w) for w in x])


class RuleTest(unittest.TestCase):
    def test_everyday_windows(self):
        """Folded rest, reaching down to the table, and lifting something, as each kind of robot writes them."""
        rest, reach, lift = window((189, 188), (166, 165), (77, 76)), window((130, 70), (120, 70), (60, 70)), window((60, 110), (60, 90), (70, 60))
        for x in (rest, reach, lift):
            self.assertFalse(looks_newer(x))
            self.assertTrue(looks_newer(to_newer(x)))
        # a robot that counts backwards is told by its motion; at rest it writes what a newer one writes with its arm upright
        self.assertFalse(looks_newer(turn_round(reach)))
        self.assertFalse(looks_newer(turn_round(lift)))
        self.assertTrue(looks_newer(turn_round(rest)))

    def test_both_generators_read_a_clip_the_same_way(self):
        """keep leaves the commands alone, auto and rel rewrite a newer robot's first; then joints out of range are relative."""
        env, reach = load_envelope(ENVELOPES["sub5"]), window((190, 100), (166, 40), (60, 80), 0)
        far = (reach + np.array([200, 0, 0, 0, 0, 0])).astype(np.float32)
        for commands, newer in ((reach, False), (to_newer(reach), True), (far, False)):
            for mode in ("keep", "auto", "rel"):
                given = env if mode == "auto" else None
                a, rel, rewritten = gen_cosmos_ac.read_commands(commands, mode, True, given)
                b, other, _, counts = c3_gen.read_commands(commands, mode, ActionInput.parse("joints"), {}, given)
                np.testing.assert_array_equal(a, b)
                self.assertEqual((None if rel is None else rel.tolist(), rewritten), (None if other is None else other.tolist(), counts == "newer"))
                self.assertEqual(rewritten, newer and mode != "keep")
            self.assertFalse(gen_cosmos_ac.read_commands(commands, "auto", False, env)[2])
        self.assertEqual(gen_cosmos_ac.read_commands(far, "auto", True, env)[1].tolist(), [True] + [False] * 5)

    def test_wrong_shape(self):
        for shape in ((6,), (15, 6), (2, 16, 6), (16, 18)):
            with self.assertRaises(ValueError):
                looks_newer(np.zeros(shape))

    def test_rule_file(self):
        rule = conventions.load_rule()
        self.assertEqual(len(rule["coef"]), conventions.features(np.zeros((16, 6))).shape[-1])
        self.assertEqual([r["threshold"] for r in rule["uploader_left_out"]], list(conventions.THRESHOLDS))
        used = next(r for r in rule["uploader_left_out"] if r["threshold"] == 0)
        self.assertGreater(used["newer_found"], 0.99)
        self.assertLess(used["ordinary_wrongly_flagged"], 0.005)

    @unittest.skipUnless((wdata.TRAIN_ROOT / "frk2").is_dir(), "needs open/data/train")
    def test_real_windows(self):
        """All episodes of three robots: in the first six of frk2/so100large the rule misses 2 of 36 windows, in all 50 it misses 2 of 300."""
        for key in ("00ri/so100_battery", "lirislab/put_banana_bowl", "frk2/so100large"):
            hits = []
            for f in sorted((wdata.TRAIN_ROOT / key).glob("data/chunk-000/*.parquet")):
                a = wdata.read_actions(f)
                hits += [(looks_newer(a[s:s + 16]), looks_newer(to_newer(a[s:s + 16]))) for s in range(0, len(a) - 15, 8)]
            as_is, rewritten = np.mean(hits, axis=0)
            self.assertLess(as_is, 0.02, key)
            self.assertGreater(rewritten, 0.95, key)

    def test_training_does_not_know_about_it(self):
        """The robots that this is for were found among the inference inputs, so nothing that trains may use it (rule 3)."""
        code = ("import sys, wmgen.c3.train, wmgen.c3.n1, wmgen.c3.encode, wmgen.c3.reader, wmgen.train_cosmos_ac, wmgen.latent_idm, "
                "wmgen.latent_cache, wmgen.arm.fit, wmgen.arm.frames, wmgen.arm.learn, wmgen.arm.label, wmgen.arm.match, wmgen.arm.paint, wmscore.idm; print('wmgen.conventions' in sys.modules)")
        out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))  # the flag exists on Windows only
        self.assertEqual(out.stdout.strip(), "False", out.stderr[-500:])
        for name in ("follow", "zeroshot"):  # they choose between trainings; from the generator they take only the loading
            self.assertNotIn("read_commands", (REPO / "wmgen" / "c3" / f"{name}.py").read_text(encoding="utf-8"))
        for path in ("arm/label.py", "arm/paint.py", "c3/guide.py", "c3/train.py", "c3/follow.py"):  # from wmgen.arm.look they take only the network
            self.assertNotIn("commands_of", (REPO / "wmgen" / path).read_text(encoding="utf-8"))


class GateTest(unittest.TestCase):
    def test_files_that_stay(self):
        """b is rewritten and moves, c is rewritten but its commands do not move, a and d must stay as they were."""
        with tempfile.TemporaryDirectory() as d:
            new, old = Path(d) / "new", Path(d) / "old"
            for folder in (new, old):
                folder.mkdir()
                for i in "abcd":
                    (folder / f"{i}.mp4").write_bytes(i.encode())
            (new / "b.mp4").write_bytes(b"other motion")
            self.assertEqual(newer_gate.still_the_same("abcd", "bc", new, old), ["c"])
            (new / "d.mp4").write_bytes(b"re-encoded")
            with self.assertRaisesRegex(AssertionError, "1 clips differ"):
                newer_gate.still_the_same("abcd", "bc", new, old)

    def test_every_limit_counts(self):
        """Made-up scores of 64 windows: clearly better passes, and each limit alone can stop it."""
        rng, ids = np.random.default_rng(0), [f"hold_{i:06d}" for i in range(64)]
        true = {i: window((120, 80), (100, 60), (60, 70), k) for k, i in enumerate(ids)}
        mean, std = wdata.load_action_stats()
        users = [f"u{k % 12}" for k in range(64)]

        def verdict(dino=-0.05, action=-0.05, found=64, wrong=0, blowups=0, spread=0.01, v1=None):
            with tempfile.TemporaryDirectory() as d:
                for idm in newer_gate.IDMS:
                    for name in "wr":
                        gain = np.zeros(64) if name == "w" else (action if idm == "idm_v2" or v1 is None else v1) + rng.normal(0, spread, 64)
                        look = np.full(64, 0.25) + (0 if name == "w" else dino + rng.normal(0, spread, 64))
                        look[:blowups] += 0.3 * (name == "r")
                        pd.DataFrame({"sample_id": ids, "dino": look, "r3d": 0.06, "action": 0.5 + gain, "user": users}).to_csv(
                            Path(d) / f"{name}_{idm}.csv", index=False)
                        np.savez(Path(d) / f"{name}_{idm}.idm_pred.npz", **{i: (true[i] - mean) / std for i in ids})
                with mock.patch.object(newer_gate, "commands", lambda root: true):
                    return newer_gate.judge(Path(d), found, wrong)

        good = verdict()
        self.assertTrue(good["PASS"], json.dumps(good, indent=1))
        self.assertAlmostEqual(good["difference"]["idm_v2"]["action_written"], 0, places=6)
        self.assertAlmostEqual(good["difference"]["idm_v2"]["T"], 0.3 * -0.05 + 0.4 * -0.05, delta=0.003)
        names = list(newer_gate.LIMITS)
        for k, change in ((0, {"found": 59}), (1, {"wrong": 1}), (2, {"action": 0.02}), (3, {"v1": 0.03}), (4, {"spread": 0.4}),
                          (5, {"dino": 0.01, "action": -0.2}), (6, {"dino": 0.01, "action": -0.2}), (7, {"blowups": 3})):
            bad = verdict(**change)
            self.assertFalse(bad["held"][names[k]], (names[k], bad))
            self.assertFalse(bad["PASS"])


if __name__ == "__main__":
    unittest.main()
