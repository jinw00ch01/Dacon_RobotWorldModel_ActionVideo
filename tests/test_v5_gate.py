import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from wmgen import gen_cosmos_ac, v5_gate, v5_run
from wmgen.c3 import gen as c3_gen
from wmgen.c3 import stage


def scores(n: int, **shift: float) -> pd.DataFrame:
    """n windows with plausible terms; shift adds a constant to a term."""
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"sample_id": [f"hold_{i:06d}" for i in range(n)], "dino": 0.22 + 0.02 * rng.standard_normal(n),
                      "r3d": 0.05 + 0.005 * rng.standard_normal(n), "action": 0.45 + 0.05 * rng.standard_normal(n),
                      "user": [f"u{i % 6}" for i in range(n)]})
    for k, v in shift.items():
        d[k] += v
    return d


class V5GateTest(unittest.TestCase):
    """The gate decides without a person whether the eval videos are generated, so a broken model must not get through."""

    def judge(self, clean=None, offset=None, rel=None, raw=None, edit=None, net_blowups=False, newer=None, true_angles=False, judged_only=False) -> dict:
        """clean, offset, rel: term shifts of v5 against 16k on the 192 clean windows, the 64 offset windows and the 64
        windows read relatively (False: not scored); raw: what leaving out the anchor adds to clean (default: a little
        worse); newer: what the newer way of counting adds to the model's own clean windows."""
        clean = clean or {}
        raw = {k: clean.get(k, 0) + (raw or {"dino": 0.01}).get(k, 0) for k in ("dino", "r3d", "action")}
        with tempfile.TemporaryDirectory() as tmp:
            d, ref = Path(tmp) / "v5", Path(tmp) / "ref"
            d.mkdir(), ref.mkdir()
            for idm in v5_gate.IDMS:
                scores(192).to_csv(ref / f"full_{idm}.csv", index=False)
                scores(192, **clean).to_csv(d / f"full_v5_{idm}.csv", index=False)
                scores(192, **raw).to_csv(d / f"full_v5raw_{idm}.csv", index=False)
                for part, shift in (("shift", offset), ("rel", rel)):
                    scores(64).to_csv(ref / f"{part}_16k_{idm}.csv", index=False)
                    for sfx in ("", "raw") if shift is not False else ():
                        scores(64, **(shift or {})).to_csv(d / f"{part}_v5{sfx}_{idm}.csv", index=False)
                for sfx, own in (("", clean), ("raw", raw)) if true_angles and newer is not False else ():
                    t = scores(192, **own).iloc[::3]
                    for k, v in (newer or {}).items():
                        t[k] += v
                    t.to_csv(d / f"newer_v5{sfx}_{idm}.csv", index=False)
            if edit:
                edit(d)
            with mock.patch.object(v5_gate, "baseline_full", lambda idm: v5_gate.per_window(ref / f"full_{idm}.csv")), \
                    mock.patch.object(v5_gate, "D1", ref):
                return v5_gate.gate(d, net_blowups, true_angles, judged_only)

    def test_equal_model_passes_with_the_anchor(self):
        v = self.judge()
        self.assertTrue(v["PASS"])
        self.assertEqual(v["anchor_choice"]["anchor"], "t20")

    def test_worse_action_on_clean_windows_fails(self):
        self.assertTrue(self.judge(clean={"action": 0.010})["PASS"])  # dT +0.004
        v = self.judge(clean={"action": 0.015})  # dT +0.006
        self.assertFalse(v["G1"]["pass"])
        self.assertFalse(v["PASS"])

    def test_worse_picture_fails_even_if_the_action_term_improves(self):
        self.assertFalse(self.judge(clean={"dino": 0.03, "action": -0.10})["PASS"])

    def test_a_few_ruined_windows_fail(self):
        def ruin(d):
            for idm in v5_gate.IDMS:
                t = pd.read_csv(d / f"full_v5_{idm}.csv")
                t.loc[:4, "dino"] += 0.2
                t["dino"] -= 5 * 0.2 / len(t)  # the mean stays the same
                t.to_csv(d / f"full_v5_{idm}.csv", index=False)
        v = self.judge(edit=ruin)
        self.assertEqual(v["G1"]["idm_v2"]["dino_blowups"], 5)
        self.assertFalse(v["PASS"])

    def test_net_count_forgives_only_what_goes_both_ways(self):
        jumps = lambda worse, better: {"dino": np.repeat([0.2, -0.2, 0], [worse, better, 192 - worse - better])}
        self.assertFalse(self.judge(clean=jumps(10, 10))["PASS"])
        v = self.judge(clean=jumps(10, 10), net_blowups=True)  # another backbone draws other samples
        self.assertEqual((v["G1"]["idm_v2"]["dino_blowups"], v["G1"]["ruined_windows"], v["PASS"]), (10, 0, True))
        self.assertTrue(self.judge(clean=jumps(10, 6), net_blowups=True)["PASS"])
        self.assertFalse(self.judge(clean=jumps(10, 5), net_blowups=True)["PASS"])

    def test_broken_or_missing_relative_route_fails(self):
        self.assertTrue(self.judge(rel={"action": 0.045})["PASS"])  # dT +0.018
        v = self.judge(rel={"action": 0.055})  # dT +0.022
        self.assertTrue(v["G1"]["pass"] and v["G2"]["pass"])
        self.assertFalse(v["PASS"])
        self.assertFalse(self.judge(rel=False)["PASS"])

    def test_worse_or_missing_offset_set_fails(self):
        v = self.judge(offset={"action": 0.02})
        self.assertTrue(v["G1"]["pass"])
        self.assertFalse(v["PASS"])
        self.assertFalse(self.judge(offset=False)["PASS"])

    def test_a_model_that_needs_true_angles(self):
        """Judged on the clean windows and on the ones written in the newer way; the two others are only reported."""
        v = self.judge(true_angles=True, offset={"action": 0.3}, rel={"action": 0.3})
        self.assertTrue(v["PASS"])
        self.assertAlmostEqual(v["not_judged"]["offset_set"]["idm_v2"]["dT"], 0.12)
        self.assertAlmostEqual(v["not_judged"]["relative_route"]["idm_v2"]["dT"], 0.12)
        self.assertNotIn("G3", v)
        self.assertEqual((v["G2"]["idm_v2"]["n"], v["G2"]["idm_v2"]["dT"]), (64, 0))
        better = {"dino": -0.1}  # the newer set is compared with the model itself, not with 16k
        self.assertTrue(self.judge(true_angles=True, clean=better, newer={"action": 0.012})["PASS"])  # dT +0.0048
        self.assertFalse(self.judge(true_angles=True, clean=better, newer={"action": 0.013})["PASS"])  # dT +0.0052
        self.assertFalse(self.judge(true_angles=True, clean={"action": 0.015})["PASS"])
        for missing in ("newer", "offset", "rel"):
            self.assertFalse(self.judge(true_angles=True, **{missing: False})["PASS"], missing)
            self.assertEqual(self.judge(true_angles=True, judged_only=True, **{missing: False})["PASS"], missing != "newer")
        self.assertFalse(self.judge(true_angles=True, judged_only=True, offset=False, rel=False, clean={"action": 0.015})["PASS"])
        self.assertFalse(self.judge(judged_only=True, offset=False)["PASS"])  # another model's sets all count
        self.assertEqual(self.judge(true_angles=True, raw={"dino": -0.02})["G2"]["idm_v2"]["dT"], 0)  # without the anchor on both sides

    def test_missing_windows_or_nan_fail(self):
        def drop(d):
            for idm in v5_gate.IDMS:
                scores(191).to_csv(d / f"full_v5_{idm}.csv", index=False)

        def nan(d):
            t = scores(192)
            t.loc[0, "action"] = np.nan
            t.to_csv(d / "full_v5_idm_v2.csv", index=False)
        self.assertFalse(self.judge(edit=drop)["PASS"])
        self.assertFalse(self.judge(edit=nan)["G1"]["idm_v2"]["dT"] <= v5_gate.G1_MAX_DT)
        self.assertFalse(self.judge(edit=nan)["PASS"])

    def test_anchor_is_dropped_only_for_a_clear_gain(self):
        self.assertEqual(self.judge(raw={"dino": -0.005})["anchor_choice"]["anchor"], "t20")  # -0.0015
        self.assertEqual(self.judge(raw={"dino": -0.02})["anchor_choice"]["anchor"], "none")  # -0.006


class V5RunPipelineTest(unittest.TestCase):
    """Which videos are generated and how, and that a failed gate never reaches the eval clips."""

    def calls(self, passed, *extra):
        """-> [(module, {option: last value}, name of the input or target folder)] of one run with every step faked."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp, seen = Path(tmp), []
            at = {p: tmp / name for p, name in ((v5_run.FULL, "clean192"), (v5_run.SUB64, "clean64"), (v5_run.SIM, "offset64"),
                                                (v5_run.NEWER, "newer64"), (v5_run.EVAL, "eval"))}
            for p in at.values():
                (p / "images").mkdir(parents=True)
                (p / "images" / "a.png").write_bytes(b"")
            (tmp / "soup_x.pt").write_bytes(b"")

            def run(module, *cmd):
                opts = {cmd[i]: cmd[i + 1] if i + 1 < len(cmd) else None for i in range(len(cmd)) if cmd[i].startswith("--")}
                seen.append((module, opts, Path(opts.get("--eval-root") or opts.get("--holdout") or "").name))
                if module == "wmgen.v5_gate":
                    (tmp / "gate" / "verdict.json").write_text(json.dumps({"PASS": passed, "anchor_choice": {"anchor": "t20"}}))

            argv = ["v5_run", "--soup", str(tmp / "soup_x.pt"), "--gen-flags", "--guidance 3 --abs-mode auto", "--out", str(tmp / "gate"),
                    "--submission", str(tmp / "sub"), *extra]
            parts, more = (tuple((part, at[root], at[targets], mode) for part, root, targets, mode in p) for p in (v5_run.PARTS, v5_run.TRUE_ANGLES))
            with mock.patch.multiple(v5_run, PARTS=parts, TRUE_ANGLES=more, EVAL=at[v5_run.EVAL], run=run), mock.patch.object(sys, "argv", argv):
                v5_run.main()
            return seen

    def test_three_sets_then_the_gate_then_the_eval_clips(self):
        seen = self.calls(True)
        made = [(folder, o["--abs-mode"], o["--guidance"]) for module, o, folder in seen if module == "wmgen.gen_cosmos_ac"]
        self.assertEqual(made, [("clean192", "auto", "3"), ("offset64", "keep", "3"), ("clean64", "rel", "3"), ("eval", "auto", "3")])
        scored = [(Path(o["--out"]).stem, folder) for module, o, folder in seen if module == "wmscore.score"]
        want = {"full": "clean192", "shift": "clean64", "rel": "clean64"}  # always against the true clips and actions
        self.assertEqual(scored, [(f"{p}_v5{sfx}_{m}", t) for p, t in want.items() for sfx in ("", "raw") for m in v5_run.IDMS])
        self.assertNotIn("--net-blowups", next(o for module, o, _ in seen if module == "wmgen.v5_gate"))
        self.assertEqual(Path(seen[-1][1]["--out"]).name, "submission_sub_guidance_3_abs-mode_auto_anchor_t20.csv")

    def test_a_failed_gate_stops_before_the_eval_clips(self):
        self.assertEqual(self.calls(False)[-1][0], "wmgen.v5_gate")

    def test_another_backbone_uses_its_own_generator_and_the_net_count(self):
        seen = self.calls(True, "--generator", "wmgen.c3.gen")
        self.assertEqual(sum(module == "wmgen.c3.gen" for module, *_ in seen), 4)
        self.assertNotIn("wmgen.gen_cosmos_ac", [module for module, *_ in seen])
        self.assertIn("--net-blowups", next(o for module, o, _ in seen if module == "wmgen.v5_gate"))

    def hand_over(self, *more, **trained) -> list[tuple]:
        """What this script does when wmgen.c3.stage calls it for an adapter with these training options (more: options of the stage). It gets there
        after an hour of guidance clips, so a renamed option would cost a night."""
        handed = []
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "n1_guidance").mkdir()
            torch.save({"args": trained}, tmp / "a.pt")
            (tmp / "reader_v0.pt").touch()
            argv = ["stage", "--adapter", str(tmp / "a.pt"), "--out", str(tmp / "n1"), "--submission", str(tmp / "sub"),
                    *(str(tmp / m) if m == "reader_v0.pt" else m for m in more)]
            with mock.patch.multiple(stage, sweep=lambda *_: {"guidance": 2}, run=lambda *cmd: handed.append(cmd)), \
                    mock.patch.object(sys, "argv", argv):
                stage.main()
        ((module, *cmd),) = handed
        self.assertEqual(module, "wmgen.v5_run")
        for own in ("--soup", "--out", "--submission"):
            del cmd[cmd.index(own):cmd.index(own) + 2]
        return self.calls(True, *cmd)

    def test_the_cosmos3_job_and_this_script_fit_together(self):
        plain = [("clean192", "auto", "2", "30"), ("offset64", "keep", "2", "30"), ("clean64", "rel", "2", "30")]
        for trained, more in (({}, []), ({"action_input": "joints"}, []), ({"action_input": "pose:x:scaled:-90"}, [("newer64", "auto", "2", "30")])):
            seen = self.hand_over(**trained)
            made = [(folder, o["--abs-mode"], o["--guidance"], o["--steps"]) for module, o, folder in seen if module == "wmgen.c3.gen"]
            self.assertEqual(made, [*plain, *more, ("eval", "auto", "2", "30")])
            gate = next(o for module, o, _ in seen if module == "wmgen.v5_gate")
            self.assertIn("--net-blowups", gate)
            self.assertEqual("--true-angles" in gate, bool(more))
            if more:  # against the true clips, which the original commands describe
                self.assertEqual([folder for module, o, folder in seen if module == "wmscore.score" and "newer_v5" in o["--out"]], ["clean64"] * 4)
                self.assertNotIn("--judged-only", gate)
        with self.assertRaisesRegex(SystemExit, "every set counts"):
            self.hand_over("--judged-only", action_input="joints")

    def test_a_shorter_gate(self):
        """Fewer steps, and only the sets that the rule judges."""
        seen = self.hand_over("--steps", "15", "--judged-only", action_input="pose:x:scaled:-90")
        made = [(folder, o["--abs-mode"], o["--steps"]) for module, o, folder in seen if module == "wmgen.c3.gen"]
        self.assertEqual(made, [("clean192", "auto", "15"), ("newer64", "auto", "15"), ("eval", "auto", "15")])
        self.assertEqual(sum(module == "wmscore.score" for module, *_ in seen), 8)
        gate = next(o for module, o, _ in seen if module == "wmgen.v5_gate")
        self.assertTrue({"--judged-only", "--true-angles", "--net-blowups"} <= set(gate))
        with self.assertRaisesRegex(SystemExit, "belongs to"):
            self.calls(True, "--judged-only")

    def test_an_anchor_with_less_of_the_picture(self):
        seen = self.hand_over("--anchor-detail", "4", action_input="pose:x:scaled:-90")
        self.assertEqual([(o["--threshold"], o["--detail-sigma"], Path(o["--out"]).parent.name) for module, o, _ in seen if module == "wmgen.apply_anchor"],
                         [("20", "4", "anchor_t20_detail4")] * 5)
        self.assertTrue(Path(seen[-1][1]["--out"]).name.endswith("_abs-mode_auto_anchor_t20_detail4.csv"))
        self.assertTrue(all("--detail-sigma" not in o for module, o, _ in self.calls(True) if module == "wmgen.apply_anchor"))

    def test_another_second_drawing_after_the_first_of_an_earlier_run(self):
        taken, twice = [], ("--guidance", "2", "--again", "0.85", "--again-adapter", "reader_v0.pt", "--judged-only", "--first-from", "r1n", "c3_r1n")
        with mock.patch.object(v5_run, "take_first", lambda old, new, run_args, parts=("",): taken.append((old.name, new.name, list(parts)))):
            seen = self.hand_over(*twice, action_input="pose:x:scaled:-90")
            self.assertEqual(taken, [("r1n", "gate", ["full", "newer"]), ("c3_r1n", "sub", [""])])
            self.assertEqual([(o["--again"], Path(o["--again-adapter"]).name) for module, o, _ in seen if module == "wmgen.c3.gen"], [("0.85", "reader_v0.pt")] * 3)
            with self.assertRaisesRegex(SystemExit, "drawn twice"):
                self.hand_over("--first-from", "r1n", "c3_r1n")

    def test_a_reader_reaches_every_set(self):
        """The CSV's name is made of the flags, and a path cannot be a part of it."""
        seen = self.hand_over("--reader", "reader_v0.pt", "--reader-weight", "3", "--guidance", "1", action_input="pose:x:scaled:-90")
        made = [(Path(o["--reader"]).name, o["--reader-weight"], o["--guidance"]) for module, o, _ in seen if module == "wmgen.c3.gen"]
        self.assertEqual(made, [("reader_v0.pt", "3", "1")] * 5)
        name = Path(seen[-1][1]["--out"]).name
        self.assertEqual(name, "submission_sub_guidance_1_steps_30_seed_0_abs-mode_auto_reader_reader_v0_reader-weight_3_anchor_t20.csv")

    def test_both_generators_take_the_flags(self):
        argv = ["gen", "--adapter", "a.pt", "--eval-root", "x", "--out", "y", "--guidance", "2", "--steps", "30", "--seed", "0",
                "--abs-mode", "auto", "--abs-mode", "rel"]
        steered = [*argv, "--reader", "r.pt", "--reader-weight", "3"]
        for main, owner, first_step, argv in ((gen_cosmos_ac.main, gen_cosmos_ac, "load_adapted", argv), (c3_gen.main, c3_gen.wt, "find_snapshot", argv),
                                              (c3_gen.main, c3_gen.wt, "find_snapshot", steered)):
            with mock.patch.object(sys, "argv", argv), mock.patch.object(owner, first_step, side_effect=KeyError):
                with self.assertRaises(KeyError):  # argparse would have exited before
                    main()


class V5RunFolderTest(unittest.TestCase):
    """Finished steps are skipped by file name, so a second model must never find the first one's videos."""

    a, b = {"soup": "a.pt", "gen_flags": "--guidance 3"}, {"soup": "b.pt", "gen_flags": "--guidance 3"}

    def test_same_run_resumes_and_another_model_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "v5_gates"
            v5_run.claim(out, self.a)
            v5_run.claim(out, self.a)
            with self.assertRaises(SystemExit):
                v5_run.claim(out, self.b)
            with self.assertRaises(SystemExit):
                v5_run.claim(out, self.b, write=False)
            self.assertIn("a.pt", (out / "run_args.json").read_text())

    def test_check_only_leaves_no_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            v5_run.claim(Path(tmp) / "sub8", self.a, write=False)
            self.assertFalse((Path(tmp) / "sub8").exists())

    def test_unlabelled_videos_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "notes.txt").write_text("x")
            v5_run.claim(Path(tmp), self.a, write=False)
            (Path(tmp) / "raw" / "videos").mkdir(parents=True)
            (Path(tmp) / "raw" / "videos" / "sample_000.mp4").write_bytes(b"")
            with self.assertRaises(SystemExit):
                v5_run.claim(Path(tmp), self.a)

    def test_first_drawings_of_an_earlier_run(self):
        """They are taken only if this run would make the same ones."""
        run = {"soup": "a.pt", "generator": "wmgen.c3.gen", "gen_flags": "--guidance 2 --steps 30 --again 0.85"}
        mine = {**run, "gen_flags": "--guidance 2 --steps 30 --again 0.85 --again-adapter f.pt", "judged_only": True}
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp) / "r1n", Path(tmp) / "r1f"
            v5_run.claim(old, run)
            v5_run.claim(new, mine)
            for part in ("full", "newer", "rel"):
                (old / part / "first" / "videos").mkdir(parents=True)
                (old / part / "first" / "videos" / "a.mp4").write_text(part)
            for _ in range(2):  # a second start finds them there
                v5_run.take_first(old, new, mine, ["full", "newer"])
            self.assertEqual(sorted(f.relative_to(new).as_posix() for f in new.rglob("*.mp4")), ["full/first/videos/a.mp4", "newer/first/videos/a.mp4"])
            self.assertEqual((new / "newer" / "first" / "videos" / "a.mp4").read_text(), "newer")
            for other in ({"soup": "b.pt"}, {"gen_flags": "--guidance 2 --steps 15 --again 0.85 --again-adapter f.pt"}):
                with self.assertRaisesRegex(SystemExit, "in another way"):
                    v5_run.take_first(old, new, {**mine, **other}, ["rel"])


if __name__ == "__main__":
    unittest.main()
