"""The job behind the gate of a Cosmos3 candidate (wmgen.c3.study): its comparisons, and which steps it starts."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from wmgen.c3 import study
from wmgen.v5_run import SUB64


def windows(n: int = 64, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"user": [f"u{i % 4}" for i in range(n)], "dino": rng.uniform(0.1, 0.3, n), "r3d": rng.uniform(0.03, 0.09, n),
                      "action_v1": rng.uniform(0.4, 0.7, n), "action_v2": rng.uniform(0.3, 0.6, n), "moved": rng.uniform(0.2, 0.5, n)},
                     index=[f"hold_{i:06d}" for i in range(n)])
    return totals(d)


def totals(d: pd.DataFrame) -> pd.DataFrame:
    for v in ("v1", "v2"):
        d[f"T_{v}"] = 0.3 * d.dino + 0.3 * d.r3d + 0.4 * d[f"action_{v}"]
    return d


class CompareTest(unittest.TestCase):
    def test_the_rule(self):
        base = windows()
        cases = {"better": ({"action_v1": -0.05, "action_v2": -0.05}, 1.0, True), "too little": ({"action_v1": -0.01, "action_v2": -0.01}, 1.0, False),
                 "stands still": ({"action_v1": -0.05, "action_v2": -0.05}, 0.8, False), "pictures only": ({"dino": -0.1, "action_v1": 0.01}, 1.0, False)}
        for name, (shifts, moves, goes_on) in cases.items():
            new = base.copy()
            for part, shift in shifts.items():
                new[part] += shift
            new["moved"] *= moves
            got = study.against(totals(new), base, ("v1", "v2"))
            self.assertEqual(got["goes_on"], goes_on, (name, got))
        self.assertEqual(study.against(base, base, ("v2",))["dT"], 0)
        noisy = base.copy()  # 0.02 on average, but the windows disagree
        noisy["action_v2"] += np.where(np.arange(64) % 2, 1.0, -1.1)
        self.assertEqual([study.against(totals(d), base, ("v2",))["goes_on"] for d in (noisy, base.assign(action_v2=base.action_v2 - 0.05))], [False, True])

    def test_every_judge_gets_its_own_choice(self):
        """Sample k of a window is better the closer k is to the window's number modulo 4, and only the evidence knows it."""
        base, sets, said = windows(), [], {}
        for k in range(4):
            s = base.copy()
            s[["action_v1", "action_v2"]] += np.array([0.02 * ((i - k) % 4) - 0.03 for i in range(64)])[:, None]
            sets.append(totals(s))
        for i, name in enumerate(base.index):
            said[name] = {"evidence": torch.tensor([-float((i - k) % 4) for k in range(4)]), "idm": torch.tensor([0.1, 0.2, 0.3, 0.4])}
        got = study.report_several(base, sets, said)
        self.assertEqual((got["choice"], got["goes_on"]), ("evidence", True))
        for against in ("gain", "against_the_gate"):
            self.assertAlmostEqual(got["evidence"][against]["dT"], -0.012, places=4)
        self.assertAlmostEqual(got["one_sample"]["dT"], 0, places=4)
        self.assertEqual(got["idm"]["gain"]["v2"], round(float(sets[0].T_v2.mean()), 4))
        self.assertNotIn("v1", got["idm"]["gain"])  # idm_v1 does not score its own choice
        for s in sets:  # fewer steps cost more than the choice gains
            s[["action_v1", "action_v2"]] += 0.04
            totals(s)
        got = study.report_several(base, sets, said)["evidence"]
        self.assertEqual((got["gain"]["goes_on"], got["goes_on"]), (True, False))


class JobTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.root, self.calls = Path(self.tmp.name), []
        self.ids = sorted(p.stem for p in (SUB64 / "images").glob("*.png")) or [f"hold_{i:06d}" for i in range(64)]
        (self.root / "run").mkdir()
        torch.save({"seen": 64000, "args": {"size": [256, 320], "fix_mirrored": True, "fix_wrist": True, "skip_frozen": True}}, self.root / "run" / "adapter.pt")
        (self.root / "n1").mkdir()
        self.videos(self.root / "n1_guidance" / "g2" / "raw" / "videos"), self.videos(self.root / "n1_guidance" / "g2" / "anchor_t20" / "videos")
        (self.root / "n1_guidance" / "choice.json").write_text(json.dumps({"guidance": 2}))

    def videos(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for i in self.ids:
            (folder / f"{i}.mp4").write_bytes(b"")

    def fake(self, module: str, *args: str) -> None:
        o = {a: args[k + 1] if k + 1 < len(args) else None for k, a in enumerate(args) if a.startswith("--")}
        self.calls.append((module, o))
        out = Path(o["--out"])
        if module == "wmgen.c3.gen":
            self.videos(out)
            if "--keep-all" in o:
                for k in range(study.SAMPLES):
                    self.videos(Path(o["--keep-all"]) / f"s{k}" / "videos")
                for i in self.ids:
                    torch.save({"latents": torch.zeros(4, 1), "evidence": torch.arange(4.0), "idm": torch.arange(4.0)}, Path(o["--keep-all"]) / f"{i}.pt")
        elif module == "wmgen.apply_anchor":
            self.videos(out)
        elif module == "wmscore.score":
            d = windows(len(self.ids), seed=len(self.calls))
            v = "v1" if "idm_v1" in o["--idm"] else "v2"
            pd.DataFrame({"sample_id": self.ids, "user": d.user.to_numpy(), "dino": d.dino.to_numpy(), "r3d": d.r3d.to_numpy(),
                          "action": d[f"action_{v}"].to_numpy()}).to_csv(out.with_suffix(".csv"), index=False)
            np.savez(out.with_suffix(".idm_pred.npz"), **{i: np.random.default_rng(0).normal(size=(16, 6)) for i in self.ids})
            out.write_text("{}")
        elif module == "wmgen.c3.encode":
            out.write_bytes(b"")
        elif module == "wmgen.c3.reader":
            torch.save({"log": [{"val": {"0": 0.3, "still": 0.46}}]}, out)

    def start(self, idea: str, passed: bool = True, anchor: str = "t20") -> list:
        (self.root / "n1" / "verdict.json").write_text(json.dumps({"PASS": passed, "anchor_choice": {"anchor": anchor}}))
        argv = ["study", idea, "--adapter", str(self.root / "run" / "adapter.pt"), "--gate", str(self.root / "n1"), "--out", str(self.root / "out"),
                *(["--latents", "lat"] if idea == "steer" else [])]
        self.calls = []
        with mock.patch.object(sys, "argv", argv), mock.patch.object(study, "run", self.fake):
            study.main()
        return self.calls

    def test_steps_and_resume(self):
        self.assertEqual(self.start("several", passed=False), [])
        calls = self.start("several") + self.start("steer")
        made = [o for module, o in calls if module == "wmgen.c3.gen"]
        self.assertEqual([(o["--guidance"], o["--steps"], o.get("--samples"), o.get("--reader-weight")) for o in made],
                         [("2", "15", "4", None), ("2", "30", None, "1"), ("2", "30", None, "3")])
        self.assertIn("idm_v1", made[0]["--idm"])
        reader = next(o for module, o in calls if module == "wmgen.c3.reader")
        self.assertTrue({"--fix-mirrored", "--fix-wrist", "--skip-frozen"} <= set(reader))
        self.assertEqual(sum(module == "wmgen.apply_anchor" for module, _ in calls), 6)  # four samples and two strengths
        self.assertEqual(sum(module == "wmscore.score" for module, _ in calls), 14)
        several, steer = (json.loads((self.root / "out" / f"{idea}.json").read_text()) for idea in ("several", "steer"))
        self.assertEqual((several["guidance"], several["choice"] in ("evidence", "idm", "both"), steer["reader"]["0"]), ("2", True, 0.3))
        self.assertEqual(self.start("several") + self.start("steer"), [])  # everything is there
        with self.assertRaises(SystemExit):
            self.start("steer", anchor="none")  # the folder holds results behind another anchor

    def test_without_the_anchor(self):
        calls = self.start("several", anchor="none")
        self.assertFalse(any(module == "wmgen.apply_anchor" for module, _ in calls))
        self.assertIn("raw", next(o for module, o in calls if module == "wmscore.score")["--pred"])


if __name__ == "__main__":
    unittest.main()
