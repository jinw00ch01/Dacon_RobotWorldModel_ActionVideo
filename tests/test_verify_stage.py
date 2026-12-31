import contextlib
import hashlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from tests.test_v5_gate import scores
from tools.verify import verify_rough, verify_stage as vs, verify_which
from wmgen import v5_gate
from wmgen.c3 import stage
from wmgen.mirrored import turn_round


class JudgeTest(unittest.TestCase):
    """The rule was written twice, in wmgen.v5_gate and in verify_stage; both must read the same scores the same way."""

    def both(self, rng, net_blowups, pose):
        near = lambda s: {"dino": rng.normal(0, s), "r3d": rng.normal(0, s / 2), "action": rng.normal(0, s)}
        with tempfile.TemporaryDirectory() as tmp:
            d, ref = Path(tmp) / "v5", Path(tmp) / "ref"
            d.mkdir(), ref.mkdir()
            sets = {"full": near(0.01), "shift": near(0.012), "rel": near(0.04)}
            sets["full"]["dino"] += np.repeat([0.2, -0.2, 0], [rng.integers(9), 9, 183])[-192:] if rng.random() < 0.5 else 0
            raw = {k: v + rng.normal(-0.004, 0.01) for k, v in sets["full"].items()}
            if pose:  # against the model's own first 64 windows
                more = near(0.012)
                own = lambda s: {k: np.broadcast_to(v, 192)[:64] + more[k] for k, v in s.items()}
                sets["newer"] = own(sets["full"])
            for m in vs.IDMS:
                for part, shift in sets.items():
                    n = 192 if part == "full" else 64
                    scores(n).to_csv(ref / f"{part}_16k_{m}.csv", index=False)
                    scores(n, **shift).to_csv(d / f"{part}_v5_{m}.csv", index=False)
                    scores(n, **(raw if part == "full" else own(raw) if part == "newer" else shift)).to_csv(d / f"{part}_v5raw_{m}.csv", index=False)
            get = lambda folder, name: {m: vs.table(folder / f"{name}_{m}.csv") for m in vs.IDMS}
            arms = lambda p: {(a, m): x for a, sfx in (("t20", ""), ("raw", "raw")) for m, x in get(d, f"{p}_v5{sfx}").items()}
            ours = vs.judge({p: arms(p) for p in sets}, {p: get(ref, f"{p}_16k") for p in vs.PARTS}, net_blowups, pose)
            with mock.patch.object(v5_gate, "baseline_full", lambda m: v5_gate.per_window(ref / f"full_16k_{m}.csv")), \
                    mock.patch.object(v5_gate, "D1", ref), mock.patch("wmgen.c2_gate.BOOTSTRAP", 10):
                lead = v5_gate.gate(d, net_blowups, pose)
            sfx = "raw" if ours["anchor"] == "none" else ""
            dT = lambda name, base: vs.table(d / f"{name}{sfx}_idm_v2.csv")["T"] - vs.table(ref / f"{base}_idm_v2.csv")["T"]
            extra = (dT("shift_v5", "shift_16k") - dT("full_v5", "full_16k")).mean()  # only the shifted windows are in both
            self.assertAlmostEqual(ours["extra_loss_under_offset"]["idm_v2"], extra)
        return ours, lead

    def test_two_implementations_agree(self):
        rng = np.random.default_rng(0)
        for pose, gates in ((False, ("G1", "G2", "G3")), (True, ("G1", "G2"))):
            seen = set()
            for i in range(40):
                ours, lead = self.both(rng, i % 2 == 1, pose)
                a = (ours["anchor"], *(ours[g] for g in gates), ours["PASS"])
                self.assertEqual(a, (lead["anchor_choice"]["anchor"], *(lead[g]["pass"] for g in gates), lead["PASS"]))
                self.assertEqual(("G3" in ours, "G3" in lead), (not pose, not pose))
                self.assertEqual(ours["ruined_windows"], lead["G1"]["ruined_windows"])
                seen.add(a)
            for values in zip(*seen):  # the random cases must show every part passing and failing, and both anchor choices
                self.assertEqual(len(set(values)), 2)

    def test_registered_limits_are_the_gates_limits(self):
        self.assertEqual(vs.RULE, {k: getattr(v5_gate, k) for k in vs.RULE})

    def test_a_missing_set_fails(self):
        one = {(a, m): scores(192).set_index("sample_id").assign(T=0.2, visual=0.1).drop(columns="user") for a in ("t20", "raw") for m in vs.IDMS}
        v = vs.judge({"full": one}, {"full": {m: one["t20", m] for m in vs.IDMS}})
        self.assertEqual((v["G1"], v["G2"], v["G3"], v["PASS"]), (True, False, False, False))

    def test_rule_for_a_model_that_reads_poses(self):
        """STATUS 31: G2 are the windows written the newer way, against the model's own clean ones; the other two sets do not count."""
        def arms(n, t, **changed):
            x = scores(n).set_index("sample_id").assign(T=t, visual=0.1, **changed).drop(columns="user")
            return {(a, m): x for a in ("t20", "raw") for m in vs.IDMS}

        base = {p: {m: arms(n, 0.2)["t20", m] for m in vs.IDMS} for p, n in (("full", 192), ("shift", 64), ("rel", 64))}
        sets = {"full": arms(192, 0.19), "shift": arms(64, 0.9), "rel": arms(64, 0.9), "newer": arms(64, 0.194)}
        v = vs.judge(sets, base, pose=True)
        self.assertEqual((v["G1"], v["G2"], v["PASS"], "G3" in v), (True, True, True, False))
        self.assertAlmostEqual(v["newer"]["idm_v2"]["T"], 0.004)
        self.assertAlmostEqual(v["rel"]["idm_v2"]["T"], 0.7)  # still reported
        self.assertFalse(vs.judge({**sets, "newer": arms(64, 0.196)}, base, pose=True)["PASS"])  # better than submission 5, but the rewriting costs something
        for part in ("newer", "shift", "rel"):  # all of them have to be there, or only those that count (STATUS 65)
            some = {p: s for p, s in sets.items() if p != part}
            self.assertEqual([vs.judge(some, base, pose=True, judged_only=only)["PASS"] for only in (False, True)], [False, part != "newer"], part)
        self.assertFalse(vs.judge({"full": arms(192, 0.206), "newer": arms(64, 0.206)}, base, pose=True, judged_only=True)["PASS"])
        self.assertFalse(vs.judge(sets, base)["PASS"])  # the same numbers from a model that reads joints


class SettingsTest(unittest.TestCase):
    def test_guidance_rule(self):
        """STATUS 46: of the settings whose T ties the one that moves like the true videos."""
        t, moved = {0: 0.260, 1: 0.252, 2: 0.2465, 3: 0.2430}, {0: 0.2, 1: 0.3, 2: 0.34, 3: 0.42}
        self.assertEqual(vs.choose_guidance(t, moved, 0.40), 3)
        self.assertEqual(vs.choose_guidance(t, moved, 0.35), 2)
        self.assertEqual(vs.choose_guidance(t, moved, 0.30), 2)  # 1 moves just right, but its T is too high
        self.assertEqual(vs.choose_guidance({**t, 2: 0.2471}, moved, 0.35), 3)
        self.assertEqual(vs.choose_guidance(t, {**moved, 2: 0.5, 3: 0.25}, 0.375), 2)  # as near: the smaller one

    def test_the_guidance_rule_is_the_one_of_the_sweep(self):
        rng, seen = np.random.default_rng(1), set()
        for i in range(500):
            n = 4 + i % 2
            t, moved = ({g: float(round(v, d)) for g, v in enumerate(x)} for x, d in ((rng.normal(0.25, 0.004, n), 4), (rng.uniform(0.2, 0.5, n), 2)))
            ours = vs.choose_guidance(t, moved, 0.4)
            self.assertEqual(ours, stage.choose(t, moved, 0.4), (t, moved))
            seen.add(ours)
        self.assertEqual(seen, set(range(5)))

    def sweep(self, t, moved, true, made, choice, off=0.0):
        """check_sweep on made-up scores. made: the guidances with videos; choice: what the gate wrote down; off: the error of its T."""
        with tempfile.TemporaryDirectory() as tmp:
            for g in made:
                (Path(tmp) / f"g{g}").mkdir()
            lead = {"T": {g: t[g] + off for g in made}, "moved": {g: moved[g] for g in made}, "true": true, "margin": 0.004, "guidance": choice}
            (Path(tmp) / "choice.json").write_text(json.dumps(lead))

            def score(prefix, holdout, arms):
                for a in arms:
                    x = np.zeros((16, 6))
                    x[1:] = (true if a == "true" else moved[int(a[1])]) * 16 / 15
                    np.savez(Path(tmp) / f"{prefix}_{a}_idm_v2_cpu.pred.npz", a=x + 1, b=2 - x)
                return {(a, m): scores(64).set_index("sample_id").assign(T=0 if a == "true" else t[int(a[1])]) for a in arms for m in vs.IDMS}

            asked = []
            with mock.patch.multiple(vs, score=score, SCORES=tmp, check_settings=lambda folder, model, want, *_: asked.append(want["guidance"]) or []):
                bad, facts = vs.check_sweep(tmp, "x_sweep", "a.pt", dict(vs.SETTINGS), {})
            return bad, facts, asked

    def test_the_choice_of_the_guidance_is_repeated(self):
        t, moved = {0: 0.27, 1: 0.26, 2: 0.25, 3: 0.247, 4: 0.249}, {0: 0.2, 1: 0.28, 2: 0.33, 3: 0.37, 4: 0.39}
        bad, facts, asked = self.sweep(t, moved, 0.40, range(5), 4)
        self.assertEqual((bad, facts["guidance"], asked), ([], 4, [0, 1, 2, 3, 4]))  # 3 wins the first round, 4 the second
        self.assertAlmostEqual(facts["moved"][2], 0.33)
        self.assertEqual(self.sweep(t, moved, 0.32, range(4), 2)[::2], ([], [0, 1, 2, 3]))  # 2 wins, so nobody asks for 4
        for made, choice, off, n in ((range(4), 3, 0, 1),  # 4 is missing
                                     (range(5), 3, 0, 1),  # the wrong one of the five
                                     (range(5), 4, 0.01, 5)):  # other scores than ours
            self.assertEqual(len(self.sweep(t, moved, 0.40, made, choice, off)[0]), n, (made, choice, off))
        self.assertEqual(len(self.sweep(t, moved, 0.32, range(5), 2)[0]), 1)  # 4 took part although 2 had won

    def test_a_set_generated_another_way_is_found(self):
        want = {**vs.SETTINGS, "adapter_step": [1, 2], "abs_mode": "rel"}
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "raw").mkdir()
            write = lambda **kw: (Path(tmp) / "raw" / "gen_stats.json").write_text(json.dumps({**want, "adapter": "x/soup.pt", **kw}))
            write()
            self.assertEqual(vs.check_settings(tmp, os.path.join("x", "soup.pt"), want), [])
            write(abs_mode="auto")  # the relative set must not have come from the normal pipeline
            self.assertEqual(len(vs.check_settings(tmp, "x/soup.pt", want)), 1)
            write(adapter="y/soup.pt")  # another run's checkpoint has the same file name
            self.assertEqual(len(vs.check_settings(tmp, "x/soup.pt", want)), 1)


class ReadingTest(unittest.TestCase):
    """What the generator must have noted about the commands of each clip, computed again in verify_stage."""

    POSE = {"action_input": "pose:bridge_orig_lerobot:scaled:-90", "pose_dropout": 0.25, "fix_mirrored": True}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "actions").mkdir()
        mean = np.array(vs.read_json(vs.REPO, "open", "data", "train", "so100_action_statistics.json")["mean"])
        folded = np.array([0.0, 190, 166, 60, 0, 5])  # the resting pose of an ordinary robot
        clips = {"a_mean": mean, "b_pan": mean + [200, 0, 0, 0, 0, 0], "c_elbow": mean + [0, 0, -200, 0, 0, 0], "d_folded": folded,
                 "e_backwards": turn_round(folded)}
        for name, pose in clips.items():
            np.save(self.root / "actions" / f"{name}.npy", np.tile(pose, (16, 1)).astype(np.float32))

    def test_notes(self):
        with mock.patch("wmgen.mirrored.looks_mirrored", lambda a, t: bool(a[0, 1] == -10 and t == 3)):
            get = lambda mode, trained, last=None, converts=True: vs.expected_notes(self.root, mode, trained, converts, last)
            routed = {"b_pan": [0], "c_elbow": [2]}
            self.assertEqual(get("auto", self.POSE), {"newer": [], "routed": routed, "turned": ["e_backwards"], "pose_hidden": ["c_elbow"], "mirrored_at": 3.0})
            for mode, turned in (("keep", []), ("rel", ["e_backwards"])):
                got = get(mode, self.POSE)
                self.assertEqual((got["routed"], got["turned"], len(got["pose_hidden"])), ({}, turned, 5))
            self.assertEqual(get("auto", self.POSE, last=2), {"newer": [], "routed": {}, "turned": ["e_backwards"], "pose_hidden": [], "mirrored_at": 3.0})
            joints = get("auto", {"action_input": "joints"})  # submission 5's rule: such a robot is outside the range of the old envelope
            self.assertEqual((set(joints), joints["routed"]["c_elbow"]), ({"newer", "routed"}, [2]))
            folded = np.array([0.0, 190, 166, 60, 0, 5]) * [1, -1, 1, 1, 1, 1] + [0, 90, -90, 0, 0, 0]  # as newer software writes it
            np.save(self.root / "actions" / "f_newer.npy", np.tile(folded, (16, 1)).astype(np.float32))
            with mock.patch.object(vs, "written_newer", lambda root, clip: clip == "f_newer"):
                for trained in (self.POSE, {"action_input": "joints"}):  # rewritten before anything else, for every kind of model
                    got = get("auto", trained)
                    self.assertEqual((got["newer"], "f_newer" in got["routed"]), (["f_newer"], False))
                self.assertNotIn("f_newer", get("auto", self.POSE)["turned"])
                self.assertEqual((get("keep", self.POSE)["newer"], get("rel", self.POSE)["newer"]), ([], ["f_newer"]))
                left = get("auto", {}, converts=False)
                self.assertEqual((left["newer"], left["routed"]["f_newer"]), ([], [1]))
                folded[4] = 170  # such a robot also counts its wrist backwards: -170 is outside the training robots' range, 170 is not
                np.save(self.root / "actions" / "f_newer.npy", np.tile(folded, (16, 1)).astype(np.float32))
                self.assertEqual(get("auto", self.POSE)["routed"]["f_newer"], [4])
                straightened = {**self.POSE, "fix_wrist": True}  # with their wrists corrected the training robots turn as far as that
                self.assertNotIn(4, get("auto", straightened)["routed"].get("f_newer", []))

    def test_which_clips_are_written_the_newer_way(self):
        self.assertEqual([vs.written_newer(vs.EVAL, f"sample_{i:06d}") for i in (0, 153, 154, 215)], [False, False, True, True])
        self.assertEqual([vs.written_newer(r, "hold_000189") for r in (vs.FULL, vs.SUB64, vs.D1, vs.NEW64)], [False, False, False, True])

    def test_a_clip_read_another_way_is_found(self):
        (self.root / "raw").mkdir()
        want = {**vs.SETTINGS, "abs_mode": "auto"}
        notes = {**want, "n": 5, "adapter": "x/a.pt", **vs.expected_notes(self.root, "auto", self.POSE, True)}
        for change, problems in (({}, 0), ({"pose_hidden": []}, 1), ({"turned": []}, 1), ({"routed": {}}, 1), ({"mirrored_at": 6.0}, 1),
                                 ({"newer": ["a_mean"]}, 1)):
            (self.root / "raw" / "gen_stats.json").write_text(json.dumps({**notes, **change}))
            self.assertEqual(len(vs.check_settings(self.root, "x/a.pt", want, self.root, self.POSE)), problems, change)

    def test_a_set_that_was_drawn_twice(self):
        """STATUS 60: the second drawing begins with the first one's videos, keeps its cameras and arms, is larger and has no guidance."""
        want = {**vs.SETTINGS, "size": [256, 320], "guidance": 2, "abs_mode": "auto"}
        notes = {**want, "n": 5, "adapter": "x/a.pt", **vs.expected_notes(self.root, "auto", self.POSE, True)}
        second = {**notes, "size": [480, 640], "guidance": 0.0, "rough": str(self.root / "first" / "videos"), "again": 0.85, "rough_level": 0.85, "rough_hold": 0.0}
        seen = {n: {"camera": [1.0], "used": 9, "moves": "second", "held": 40} for n in ("a_mean", "b_pan")}

        def problems(cameras=None, clips=("a_mean", "b_pan"), later="raw", first=seen, want=want, finisher=None, **stats):
            for d, there in (("first", ("a_mean", "b_pan")), ("raw", clips)):
                shutil.rmtree(self.root / d, ignore_errors=True)
                (self.root / d / "videos").mkdir(parents=True)
                for n in there:
                    (self.root / d / "videos" / f"{n}.mp4").write_text("x")
                    os.utime(self.root / d / "videos" / f"{n}.mp4", (2000, 2000) if d == later else (1000, 1000))
            larger = {n: {**c, "held": 150} for n, c in seen.items()}  # the same arm stands still in more places of a larger picture
            for d, x, y in (("first", notes, first), ("raw", {**second, **stats}, {**larger, **(cameras or {})})):
                (self.root / d / "gen_stats.json").write_text(json.dumps(x))
                (self.root / d / "cameras.json").write_text(json.dumps(y))
            return vs.check_again(self.root, "x/a.pt", want, self.root, self.POSE, 0.85, finisher)

        self.assertEqual(problems(), [])
        for change in ({"guidance": 2.0}, {"size": [384, 480]}, {"rough_level": 0.7}, {"again": 0.7}, {"rough_hold": 0.5}, {"judge": "j1.pt"}, {"rough": "another/first/videos"}, {"routed": {}},
                       {"cameras": {"b_pan": {**seen["b_pan"], "moves": "first"}}}, {"cameras": {"b_pan": {**seen["b_pan"], "camera": [2.0]}}},
                       {"first": {"b_pan": seen["b_pan"]}},  # a first drawing that was taken up again writes down the cameras of its last run alone
                       {"clips": ("a_mean",)}, {"later": "first"}):
            self.assertEqual(len(problems(**change)), 1, change)

        # STATUS 66: other weights draw the second time, with their own model of the arm. If they know the joints from another network, they look for the arm themselves
        want = {**want, "adapter_clips": 64000, "solid": "s.npz", "solid_sha256": "of the first"}
        by, elsewhere = {"adapter": "f/b.pt", "adapter_clips": 58000}, {"cameras": {"b_pan": {**seen["b_pan"], "camera": [2.0]}}}
        for joints, change, n in ((None, {}, 0), (None, elsewhere, 1), ("n", elsewhere, 0), ("n", {"adapter": "x/a.pt"}, 1), ("n", {"adapter_clips": 64000}, 1),
                                  ("n", {"guidance": 2.0}, 1), ("n", {"later": "first"}, 1)):
            weights = "f/b.pt", {**self.POSE, "seen": 58000, "solid": "of the second", "joints": joints}
            self.assertEqual(len(problems(want=want, finisher=weights, **{**by, **change})), n, (joints, change))

    def test_first_drawings_that_were_taken_over(self):
        """STATUS 66: they and what was written down about them are the files of the earlier candidate, whatever their names and times say."""
        for top in ("new", "old"):
            (self.root / top / "first" / "videos").mkdir(parents=True)
            for f, text in (("videos/a.mp4", "video a"), ("videos/b.mp4", "video b"), ("cameras.json", "{}"), ("gen_stats.json", "[]")):
                (self.root / top / "first" / f).write_text(text)
        say = lambda: vs.check_copied(self.root / "new", self.root / "old")
        self.assertEqual(say(), [])
        for f, text in (("videos/b.mp4", "video c"), ("cameras.json", "[]"), ("videos/c.mp4", "one more")):
            there = (self.root / "new" / "first" / f).read_text() if (self.root / "new" / "first" / f).exists() else None
            (self.root / "new" / "first" / f).write_text(text)
            self.assertRegex(say()[0], "^1 of")
            (self.root / "new" / "first" / f).unlink() if there is None else (self.root / "new" / "first" / f).write_text(there)
        (self.root / "new" / "first" / "videos" / "a.mp4").unlink()
        self.assertRegex(say()[0], "^1 of 4 files")
        shutil.rmtree(self.root / "old")
        shutil.rmtree(self.root / "new")
        self.assertRegex(say()[0], "^0 of 0 files")

    def test_a_model_that_drew_only_some_of_the_clips(self):
        """As the painters of wmgen.arm.gen: a folder of their own, and nothing about the clips that they did not get."""
        (self.root / "raw" / "second").mkdir(parents=True)
        want, folder = {**vs.SETTINGS, "abs_mode": "auto"}, os.path.join("raw", "second")
        notes = {**want, "n": 3, "adapter": "x/a.pt", "newer": [], "routed": {"b_pan": [0]}, "turned": [], "pose_hidden": [], "mirrored_at": 3.0}
        (self.root / folder / "gen_stats.json").write_text(json.dumps(notes))
        check = lambda without: vs.check_settings(self.root, "x/a.pt", want, self.root, self.POSE, folder, without)
        self.assertEqual(check(["c_elbow", "e_backwards"]), [])
        self.assertEqual(len(check(["c_elbow"])), 1)  # it did not say that e_backwards was turned,
        self.assertEqual(len(check(["e_backwards"])), 2)  # nor how it has read c_elbow and without what


class ScoreTest(unittest.TestCase):
    def test_what_has_scores_is_not_scored_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            old, new, asked = Path(tmp) / "old", Path(tmp) / "new", []
            for folder in (old, new):
                folder.mkdir()
                (folder / "a.mp4").write_text("x")
                os.utime(folder / "a.mp4", (1000, 1000))

            def write(arm):
                for m in vs.IDMS:
                    scores(2).to_csv(Path(tmp) / f"x_{arm}_{m}_cpu.csv", index=False)

            def start(cmd, **_):
                arms = [c.split("=")[1] for c in cmd if c.startswith("--arm=")]
                asked.append(arms)
                for arm in arms:
                    write(arm)
                return mock.Mock(wait=lambda: 0)

            write("old")
            with mock.patch.multiple(vs, SCORES=tmp, free_shards=lambda: 1), mock.patch.object(vs.subprocess, "Popen", start):
                got = vs.score("x", "holdout", {"old": str(old), "new": str(new)})
                self.assertEqual((asked, set(got)), ([["new"]], {(a, m) for a in ("old", "new") for m in vs.IDMS}))
                vs.score("x", "holdout", {"old": str(old), "new": str(new)})
                self.assertEqual(len(asked), 1)
                os.utime(old / "a.mp4")  # made again after its scores
                later = max(p.stat().st_mtime for p in Path(tmp).glob("*.csv")) + 5
                os.utime(old / "a.mp4", (later, later))
                vs.score("x", "holdout", {"old": str(old), "new": str(new)})
                self.assertEqual(asked[1:], [["old"]])


class WholeCheckTest(unittest.TestCase):
    """main() with the options of R1 and made-up scores, beside a gate that makes one more set whenever the check waits."""

    TRAINED = {"fix_mirrored": True, "fix_wrist": True, "skip_frozen": True, "seed": 0, "rough": True, "rough_dropout": 0.1, "rough_only": 0.5,
               "rough_lr": 0.0001, "rough_start": 0.1}
    FLAGS = "--guidance 2 --steps 30 --seed 0 --abs-mode auto"
    T, MOVED = {"g0": 0.26, "g1": 0.25, "g2": 0.24, "g3": 0.24, "t20": 0.19, "raw": 0.18}, {"g0": 0.2, "g1": 0.25, "g2": 0.3, "g3": 0.4, "true": 0.3}

    STEPS = ("g0", "g1", "g2", "g3", "choice", "full", "shift", "rel", "newer", "verdict")  # as the gate writes them

    def check(self, flags=FLAGS, finder="accepted", numbers=True, passed=True, beat=(), against=(-0.02, 1.0), outside=-0.01, first=-0.01, expect=(), swept="new", ruined=0, short=False,
              taken=None, before=("done", [])):
        """-> exit code, report, what was scored, the guidances and ways of reading that the sets were compared with.
        beat: the options of this name. against: T minus that of R1, and how many times its share of the commanded motion; outside: the first of
        them on the 128 windows that are not in SUB64; first: on those of SUB64, with the guidance that was chosen for each of the two.
        swept: the candidate that the guidance was chosen for, None: it was chosen before. ruined: by how many more windows are ruined than saved.
        short: the gate has made only the sets that it judges. taken: the folders from which it says that it took the first drawings; before: state
        and problems of our report on the first of them"""
        with tempfile.TemporaryDirectory() as tmp:
            root, asked, compared, steps, only = Path(tmp), [], [], iter(x for x in self.STEPS if not short or x not in ("shift", "rel")), {"judged_only": True} if short else {}
            gate, sweep, run, sub = (root / n for n in ("c3_gates/new", f"c3_gates/{swept}_guidance", "runs/r1", "sub"))
            for folder in (gate, sweep, run, sub):
                folder.mkdir(parents=True)
            (run / "finder.pt").write_text(finder)
            (root / "c3_gates_old.json").write_text(json.dumps(dict(zip(("state", "problems"), before))))
            (root / "finder.pt").write_text("accepted")
            (sub / "submission_x.csv").write_text("x")
            for folder, text in ((root / "best", "the same"), (sub / "raw" / "videos", "another")):
                folder.mkdir(parents=True)
                for i in range(3):
                    (folder / f"{i}.mp4").write_text(text if i else "the same")
            write = lambda folder, name, x: (folder.mkdir(parents=True, exist_ok=True), (folder / name).write_text(json.dumps(x)))
            write(root, "c3_gates_r1.json", {"guidance": {"guidance": 1}})
            [write(sub / d, "gen_stats.json", {"sec_per_sample": s}) for d, s in (("first", 20.0), ("raw", 18.0))]
            sheet = lambda name, t: scores(64).assign(dino=0.0, r3d=0.0, action=t / 0.4).to_csv(root / f"{name}_cpu.csv", index=False)
            for m in vs.IDMS:
                sheet(f"c3_gates_r1_sweep_g1_{m}", self.T["g2"] - first)
            write(gate, "run_args.json", {"soup": str(run / "a.pt"), "gen_flags": flags, "generator": "wmgen.c3.gen", "true_angles": True, **only, **({"first_from": taken} if taken else {})})
            same = {m: {"dT": 0.0} for m in vs.IDMS}

            def works(_):
                step = next(steps)
                if step == "choice":
                    write(sweep, "choice.json", {"T": {g[1]: t for g, t in self.T.items() if g[0] == "g"}, "moved": {g[1]: v for g, v in self.MOVED.items() if g != "true"},
                                                 "true": self.MOVED["true"], "margin": 0.004, "guidance": 2})
                elif step == "verdict":
                    write(gate, "verdict.json", {"thresholds": {**vs.RULE, "net_blowups": True, "true_angles": True, **only}, "anchor_choice": {"anchor": "none"},
                                                 "G1": {"pass": passed, **same}, "G2": {"pass": True, **same}, "PASS": passed})
                else:
                    folder = (sweep if step[0] == "g" else gate) / step
                    write(folder / "raw", "gen_stats.json", {"rough_only": not numbers})
                    write(folder / "anchor_t20", "anchor.json", {})

            def score(prefix, holdout, arms):
                asked.append((prefix, sorted(arms)))
                for a in set(arms) & set(self.MOVED):
                    x = np.zeros((16, 6))
                    x[1:] = self.MOVED[a] * 16 / 15
                    np.savez(root / f"{prefix}_{a}_idm_v2_cpu.pred.npz", a=x)
                    if a in self.T:
                        [sheet(f"{prefix}_{a}_{m}", self.T[a]) for m in vs.IDMS]
                n = 192 if holdout == vs.FULL else 64
                return {(a, m): scores(n).set_index("sample_id").drop(columns="user").assign(T=self.T.get(a, 0), visual=0.1) for a in arms for m in vs.IDMS}

            base = {p: {m: scores(n).set_index("sample_id").drop(columns="user").assign(T=0.2, visual=0.1) for m in vs.IDMS} for p, n in (("full", 192), ("shift", 64), ("rel", 64))}
            settings = lambda folder, model, want, *_: compared.append((want["guidance"], want["abs_mode"], want["adapter_clips"], *(want.get(k.split("=")[0]) for k in expect), *([want.get("reader_weight")] if "--steer" in beat else []),
                                                                     *([want.get("judge")] if "--ask" in beat else []), *([want.get("solid_sha256")] if "--solid" in beat else []))) or []
            beside = lambda found, name: {"name": name, "R1": {"192": {"n": 192, "T": {"mean": against[0]}, "followed": against[1], "ruined": ruined}, "128": {"n": 128, "T": {"mean": outside}}}}
            command = ["verify_stage.py", "--gate", str(gate), "--submission", str(sub), "--adapter", str(run / "a.pt"), *(["--sweep", str(sweep)] if swept else []), "--net-blowups", *beat,
                       "--expect", "size=[256, 320]", "shift=5.0", "adapter_clips=64000", *expect, "--trained", *(f"{k}={json.dumps(v)}" for k, v in self.TRAINED.items())]
            trained = {**self.TRAINED, "action_input": "pose:bridge_orig_lerobot:scaled:-90"}
            with mock.patch.multiple(vs, SH=tmp, SCORES=tmp, BEST=str(root / "best"), score=score, baselines=lambda: base, trained_with=lambda _: trained, check_settings=settings,
                                     check_eval=lambda sub, anchor, how_made: (how_made(sub), {"anchor": anchor})), \
                    mock.patch.multiple(verify_rough, the_finder=lambda: str(root / "finder.pt"), beside=beside), \
                    mock.patch.object(vs.time, "sleep", lambda s: works(s) if s == 60 else None), mock.patch.object(vs.sys, "argv", command), \
                    mock.patch("builtins.print"):
                code = vs.main()
            return code, vs.read_json(root / "c3_gates_new.json"), asked, compared

    def test_a_candidate_that_passes(self):
        code, report, asked, compared = self.check()
        self.assertEqual((code, report["state"], report["problems"]), (0, "done", []))
        sweep = [("c3_gates_new_sweep", ["g0", "true"]), *(("c3_gates_new_sweep", [f"g{g}"]) for g in (1, 2, 3))]
        parts = [("c3_gates_new_full", ["raw", "t20"]), *((f"c3_gates_new_{p}", ["raw"]) for p in ("shift", "rel", "newer"))]  # the scores of `full` say raw
        together = [("c3_gates_new_sweep", ["g0", "g1", "g2", "g3", "true"])]
        self.assertEqual(asked, sweep + together + parts + parts)  # each as soon as it was there, and the check itself asks for nothing else
        self.assertEqual(compared, [*((g, "auto", 64000) for g in range(4)), *((2, mode, 64000) for mode in ("auto", "keep", "rel", "auto", "auto"))])
        self.assertEqual((report["guidance"]["guidance"], report["eval"], report["beside"]["name"]), (2, {"anchor": "none", "changed": 2, "sec_per_clip": 18.0}, "c3_gates_new_full_raw"))
        self.assertFalse({"beats", "first"} & set(report))

    def test_a_gate_that_is_over_before_all_is_scored(self):
        steps = iter(self.STEPS)
        with mock.patch.object(vs, "score_ahead", lambda *_: [vs.time.sleep(60) for _ in steps]):  # as if the check began now
            code, report, asked, _ = self.check()
        self.assertEqual((code, report["problems"], asked[0]), (0, [], ("c3_gates_new_sweep", ["g0", "g1", "g2", "g3", "true"])))

    def test_a_gate_that_fails(self):
        with mock.patch.dict(self.T, {"raw": 0.21, "t20": 0.21}):
            code, report, *_ = self.check(passed=False)
        self.assertEqual((report["problems"], "eval" in report), (["anchor: ours t20, lead none"], False))
        self.assertIn("no submission", report["state"])

    def test_a_candidate_that_has_to_beat_an_earlier_one(self):
        """STATUS 51 (라): T has to be lower by more than 0.005 and at least 0.95 times the share of the command be there. The gate has passed in any case."""
        for against, better in (((-0.0051, 0.95), True), ((-0.0049, 1.2), False), ((-0.03, 0.949), False), ((0.01, 1.0), False)):
            code, report, *_ = self.check(beat=("--beat", "R1"), against=against)
            self.assertEqual((code, report["problems"], report["beats"]["PASS"], "eval" in report), (0, [], better, better), against)
            self.assertEqual("no submission" in report["state"], not better)
        self.assertFalse(vs.beats({"n": 128, "T": {"mean": -0.1}, "followed": 1.0}))  # all windows have to be there
        with self.assertRaises(KeyError):
            self.check(beat=("--beat", "r1"))

    def test_a_candidate_that_was_thought_of_on_sub64(self):
        """STATUS 53: the same rule, and T has to be lower outside of SUB64 too. The look at SUB64 is written down; the lead decides on it by his own."""
        both = ("--beat", "R1", "--beat-outside")
        for against, outside, better in ((-0.02, -0.0001, True), (-0.02, 0.0001, False), (-0.004, -0.02, False)):
            code, report, *_ = self.check(beat=both, against=(against, 1.0), outside=outside)
            self.assertEqual((code, report["problems"], report["beats"]["PASS"], report["beats"]["T_outside"], "eval" in report), (0, [], better, outside, better))
        self.assertTrue(self.check(beat=both[:2], outside=0.0001)[1]["beats"]["PASS"])  # it does not count for another candidate
        full = {"n": 192, "T": {"mean": -0.1}, "followed": 1.0}
        self.assertFalse(vs.beats(full, {"n": 127, "T": {"mean": -0.1}}))
        for first, good in ((-0.0051, True), (-0.0049, False)):
            report = self.check(beat=both, first=first)[1]
            self.assertEqual((report["first"]["n"], report["first"]["PASS"], report["beats"]["PASS"]), (64, good, True))
            self.assertAlmostEqual(report["first"]["T"], first, places=6)

    def test_a_candidate_that_may_not_ruin_windows(self):
        """STATUS 61: at most four more of the 192 windows may be worse by 0.1 than better by 0.1. This does not count for another candidate."""
        for ruined, counts, better in ((4, True, True), (5, True, False), (5, False, True)):
            code, report, *_ = self.check(beat=("--beat", "R1", *(["--beat-ruined"] if counts else [])), ruined=ruined)
            said = report["beats"]
            self.assertEqual((code, report["problems"], said["PASS"], said["ruined"], said["ruined_counts"], "eval" in report), (0, [], better, ruined, counts, better))

    def test_a_guidance_that_was_chosen_before(self):
        """STATUS 61: R1a is drawn as R1n was, once or twice, and nothing is chosen anew."""
        again, drawn = lambda folder, model, want, root, trained, level, finisher: drawn.append((want["guidance"], level)) or [], []
        with mock.patch.object(vs, "check_again", again):
            for twice in ((), ("--again", "0.85")):
                code, report, asked, compared = self.check(beat=twice, flags=" ".join([self.FLAGS, *twice]), swept=None, expect=("guidance=2",))
                self.assertEqual((code, report["problems"], report["state"], "guidance" in report), (0, [], "done", False))
                self.assertEqual([x[:2] for x in compared], [(2, mode) for mode in ("auto", "keep", "rel", "auto", "auto")])
                self.assertFalse([p for p, _ in asked if "sweep" in p])
        self.assertEqual(drawn, [(2, 0.85)] * 5)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.check(beat=("--steer", "C:/r.pt", "3"), swept=None)

    def test_a_steered_candidate(self):
        """STATUS 53: the guidance was chosen without the reader, for R1n, and all other videos are made with it."""
        steer, flags = ("--steer", "C:/readers/reader_v2.pt", "3"), self.FLAGS + " --reader C:/readers/reader_v2.pt --reader-weight 3"
        code, report, asked, compared = self.check(beat=steer, flags=flags, swept="old")
        self.assertEqual((code, report["problems"], report["state"]), (0, [], "done"))
        self.assertEqual([x[3] for x in compared], [None] * 4 + [3.0] * 5)
        self.assertEqual({p for p, _ in asked}, {"c3_gates_old_sweep", *(f"c3_gates_new_{p}" for p in ("full", "shift", "rel", "newer"))})
        for other in (self.FLAGS, flags.replace("v2", "v1"), flags[:-1] + "1", flags + " --reader-limit 1"):
            self.assertEqual(len(self.check(beat=steer, flags=other)[1]["problems"]), 1, other)
        self.assertEqual(len(self.check(flags=flags)[1]["problems"]), 1)  # nobody has registered a reader

    def test_a_candidate_whose_model_was_asked(self):
        """STATUS 56: which of two arms moves. The guidance was chosen without that, and nobody uses it unless our own check has accepted it."""
        flags, looked, says, drawn = self.FLAGS + " --judge j1 --ask-model", [], [], set()

        def look(folder, root, notes, made):
            looked.append(root)
            drawn.add(made)
            if notes is not None:
                notes["n"] = 1
            return []

        with mock.patch.multiple(verify_which, rule=lambda: {"judge": "j1.pt", "asked": {"seeds": 8}}, check_asked=look,
                                 may_ask=lambda model, want: says and [f"{want['guidance']} {want.get('reader_weight')}"]):
            code, report, _, compared = self.check(beat=("--ask",), flags=flags)
            self.assertEqual((code, report["problems"], report["state"]), (0, [], "done"))
            self.assertEqual([x[3] for x in compared], [None] * 4 + ["j1.pt"] * 5)
            self.assertEqual(looked, [vs.FULL, vs.D1, vs.SUB64, vs.NEW64, vs.EVAL])
            self.assertEqual(report["asked"], {part: {"n": 1} for part in ("full", "shift", "rel", "newer")})  # nothing of the eval clips
            self.assertEqual(drawn, {"raw"})
            for other in (self.FLAGS, flags.replace(" --ask-model", ""), flags.replace("j1", "j2")):
                self.assertEqual(len(self.check(beat=("--ask",), flags=other)[1]["problems"]), 1, other)
            self.assertEqual(len(self.check(flags=flags)[1]["problems"]), 1)  # not without the option
            says.append(True)
            both = ("--ask", "--steer", "C:/r.pt", "3")
            self.assertEqual(self.check(beat=both, flags=flags + " --reader C:/r.pt --reader-weight 3")[1]["problems"], ["2 3.0"])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()), mock.patch.object(vs.sys, "argv", ["x", "--gate", "g", "--submission", "s", "--ask"]):
            vs.main()

    def test_a_candidate_that_was_drawn_twice(self):
        """STATUS 60: the guidance was chosen on videos that were drawn once. The model is asked about the arms in the first drawing alone."""
        drawn, asked = [], []
        again = lambda folder, model, want, root, trained, level, finisher: drawn.append((root, want["guidance"], want["abs_mode"], level)) or []
        ask = lambda folder, root, notes, made: asked.append((root, made)) or []
        sets = [(vs.FULL, "auto"), (vs.D1, "keep"), (vs.SUB64, "rel"), (vs.NEW64, "auto"), (vs.EVAL, "auto")]
        with mock.patch.object(vs, "check_again", again), mock.patch.multiple(verify_which, rule=lambda: {"asked": {"seeds": 8}}, check_asked=ask, may_ask=lambda *_: []):
            code, report, _, compared = self.check(beat=("--ask", "--again", "0.85"), flags=self.FLAGS + " --judge j1 --ask-model --again 0.85")
            self.assertEqual((code, report["problems"], report["state"], report["eval"]["sec_per_clip"]), (0, [], "done", 38.0))
            self.assertEqual((len(compared), drawn), (9, [(root, 2, mode, 0.85) for root, mode in sets]))
            self.assertEqual(asked, [(root, "first") for root, _ in sets])
            for other in (self.FLAGS, self.FLAGS + " --again 0.7", self.FLAGS + " --again 0.85 --again-size 384 480"):
                self.assertEqual(len(self.check(beat=("--again", "0.85"), flags=other)[1]["problems"]), 1, other)
        self.assertEqual(len(self.check(flags=self.FLAGS + " --again 0.85")[1]["problems"]), 1)  # not without the option
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.check(beat=("--again", "0.85", "--steer", "C:/r.pt", "3"))

    def test_a_candidate_that_other_weights_finish(self):
        """STATUS 66: the first drawings are those of an earlier candidate that we have checked, and the second ones were made by a finisher."""
        with tempfile.TemporaryDirectory() as tmp:
            f, old, copied, drawn, lines = Path(tmp) / "b.pt", ("c3_gates/old", "submissions/old"), [], [], {"T": True, "ruined": True}
            (f.parent / "finder.pt").write_text("accepted")
            again = lambda folder, model, want, root, trained, level, finisher: drawn.append((Path(model).name, finisher[0], finisher[1]["seed"])) or []
            both = ("--again", "0.85", "--again-adapter", str(f), "--first-from", *old, "--judged-only", "--beat", "R1")
            flags = f"{self.FLAGS} --again 0.85 --again-adapter {f.as_posix()}"

            def result(beat=both, flags=flags, taken=old, **more):
                copied.clear(), drawn.clear()
                with mock.patch.multiple(vs, check_again=again, check_copied=lambda folder, source: copied.append((Path(folder).name, source)) or [], finishes=lambda d, outside: lines,
                                         named=lambda folder, usual=vs.named: "c3_gates_old" if folder == old[0] else usual(folder)):
                    code, report, *_ = self.check(beat=beat, flags=flags, taken=taken, swept=None, expect=("guidance=2",), short=True, **more)
                return code, report["problems"], report

            code, problems, report = result()
            self.assertEqual((code, problems, report["state"], report["beats"]["lines"], report["beats"]["PASS"], report["beats"]["limits"]), (0, [], "done", lines, True, vs.FINISH))
            self.assertEqual(copied, [("full", os.path.join(old[0], "full")), ("newer", os.path.join(old[0], "newer")), ("sub", old[1])])
            self.assertEqual(drawn, [("a.pt", str(f), 0)] * 3)
            told = lambda **more: result(beat=(*both, "--again-trained", *(f"{k}={json.dumps(v)}" for k, v in more.items())))[1]
            self.assertEqual((told(seed=0), len(told(seed=1, window=[1, 2]))), ([], 2))
            for how, words in (({"flags": f"{self.FLAGS} --again 0.85"}, "gen_flags"), ({"flags": flags.replace("b.pt", "c.pt")}, "gen_flags"), ({"taken": None}, "first drawings from"),
                               ({"taken": old[::-1]}, "first drawings from"), ({"before": ("done", ["x"])}, "our check of"), ({"before": ("waiting", [])}, "our check of")):
                problems = result(**how)[1]
                self.assertTrue(len(problems) == 1 and words in problems[0], (how, problems))
            (f.parent / "finder.pt").write_text("another")
            self.assertIn("not the accepted network", result()[1][0])
            (f.parent / "finder.pt").write_text("accepted")
            lines["ruined"] = False
            code, problems, report = result()
            self.assertEqual((code, problems, report["beats"]["PASS"], "eval" in report), (0, [], False, False))
            self.assertIn("does not beat", report["state"])
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.check(beat=both[2:])

    def test_the_limits_of_a_finisher(self):
        """STATUS 66, 1 to 3. The windows of one episode are alike: two standard errors are those of 64 episodes, not of 192 windows."""
        ids = [f"hold_{i:06d}" for i in range(192)]
        who = pd.DataFrame({"robot": [f"r{i // 12}" for i in range(192)], "user": [f"u{i // 48}" for i in range(192)], "episode": [f"e{i // 3}" for i in range(192)]}, index=ids)
        told = np.repeat(np.repeat(np.linspace(0, 2, 16)[None, :, None], 6, 2), 192, 0)
        swing = np.repeat(np.tile([1.0, -1.0], 32), 3)

        def says(T=-0.0031, action=(0.0, 0.0), follows=1.0, more=0.0, outside=-0.001, worse=0):
            table = lambda t, a: pd.DataFrame({"dino": 0.0, "r3d": 0.0, "action": a, "visual": 0.0, "T": t}, index=ids)
            base = {m: table(0.2, 0.3) for m in vs.IDMS}
            new = {m: table(0.2 + T + np.where(np.arange(192) < worse, 0.2, 0), 0.3 + a) for m, a in zip(vs.IDMS, action)}
            noise = np.random.default_rng(0).normal(size=told.shape) * (told > 0)
            read = lambda s, n: dict(zip(ids, s * told + n * noise))
            with mock.patch.object(verify_rough, "DRAWS", 10):
                d = verify_rough.compare(new, base, read(follows, more), read(1.0, 0.0), ids, who, told)
            return [k for k, v in vs.finishes(d, {"n": 128, "T": {"mean": outside}}).items() if not v]

        self.assertEqual(says(), [])
        self.assertEqual(says(T=-0.0029), ["T"])
        self.assertEqual((says(T=-0.005 + 0.019 * swing), says(T=-0.005 + 0.021 * swing)), ([], ["T"]))  # their standard error is 0.126 of it, that of windows would be 0.072
        self.assertEqual(says(outside=0.0001), ["T_outside"])
        self.assertEqual((says(action=(0.0049, -0.1)), says(action=(-0.1, 0.0051)), says(action=(0.0051, -0.1))), ([], ["action"], ["action"]))
        self.assertEqual((says(follows=0.951), says(follows=0.949)), ([], ["followed", "movement"]))
        self.assertEqual(says(follows=0.94, more=0.8), ["followed"])  # it moves as much, but not as commanded
        self.assertEqual((says(T=-0.02, worse=4), says(T=-0.02, worse=5)), ([], ["ruined"]))
        self.assertFalse(vs.finishes({"n": 191, "T": {"mean": -0.1, "episodes": {"se": 0.001}}, "action_idm_v1": {"mean": 0}, "action_idm_v2": {"mean": 0}, "followed": 1, "movement": 1,
                                      "ruined": 0}, {"n": 128, "T": {"mean": -0.1}})["T"])

    def test_a_candidate_with_a_model_of_the_arm(self):
        """STATUS 62: it draws the rough videos of weights that have learned with capsules, but not those that chose the guidance."""
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "solid.npz"
            file.write_text("the model")
            solid, flags, says = ("--solid", file.as_posix()), f"{self.FLAGS} --solid {file.as_posix()}", hashlib.sha256(b"the model").hexdigest()
            for swept, before in (("old", [None] * 4), (None, [])):
                code, report, _, compared = self.check(beat=solid, flags=flags, swept=swept, expect=() if swept else ("guidance=2",))
                self.assertEqual((code, report["problems"], report["state"]), (0, [], "done"))
                self.assertEqual([x[-1] for x in compared], before + [says] * 5)
            for other in (self.FLAGS, flags.replace("solid.npz", "another.npz")):
                self.assertEqual(len(self.check(beat=solid, flags=other)[1]["problems"]), 1, other)
            self.assertEqual(len(self.check(flags=flags)[1]["problems"]), 1)  # nobody has registered it

    def test_a_shorter_gate(self):
        """STATUS 65: fewer steps of the sampler, and not the two sets that nothing depends on. The check has to know both."""
        flags, fewer, told = self.FLAGS.replace("30", "15"), ("steps=15",), ("--judged-only",)
        code, report, asked, compared = self.check(beat=told, flags=flags, expect=fewer, short=True)
        self.assertEqual((code, report["problems"], report["state"]), (0, [], "done"))
        self.assertEqual(compared[4:], [(2, "auto", 64000, 15)] * 3)  # full, newer and the eval clips
        self.assertFalse({"c3_gates_new_shift", "c3_gates_new_rel"} & {p for p, _ in asked})
        for how, words in (({"beat": told, "flags": flags, "short": True}, ["gen_flags"]), ({"beat": told, "expect": fewer, "short": True}, ["gen_flags"]),
                           ({"beat": told}, ["the gate used judged_only", "the gate ran with judged_only"]),
                           ({"short": True}, ["the gate used judged_only", "no shift set", "no rel set", "PASS: ours False", "the gate ran with judged_only"])):
            problems = self.check(**how)[1]["problems"]
            self.assertEqual([[w in p for w in words].count(True) for p in problems], [1] * len(words), problems)
        with mock.patch.dict(self.TRAINED, action_input="joints"), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            with mock.patch.multiple(vs, baselines=dict, trained_with=lambda _: self.TRAINED, SCORES=tempfile.gettempdir()), \
                    mock.patch.object(vs.sys, "argv", ["x", "--gate", "g", "--submission", "s", "--adapter", "a.pt", *told]):
                vs.main()

    def test_a_setting_that_the_text_says(self):
        """R1n gets the commands as numbers, though the rule of R1 leaves them out: what the text says is given to every comparison."""
        compared = self.check(expect=("rough_only=false",), flags=self.FLAGS)[3]
        self.assertEqual({x[3] for x in compared}, {False})
        self.assertEqual(len(compared), 9)

    def test_a_generator_that_ran_in_another_way(self):
        for change, n in (({"flags": self.FLAGS + " --finder other.pt"}, 1), ({"flags": self.FLAGS.replace("2", "3")}, 1), ({"finder": "another"}, 1),
                          ({"flags": self.FLAGS + " --judge j1"}, 1),  # two arms do not move in the videos of such a model
                          ({"numbers": False}, 1), ({"numbers": False, "flags": self.FLAGS + " --rough-only"}, 0)):
            code, report, *_ = self.check(**change)
            self.assertEqual((code, len(report["problems"])), (min(n, 1), n), (change, report["problems"]))


class SoupTest(unittest.TestCase):
    def test_wrong_average_is_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [os.path.join(tmp, f"{i}.pt") for i in range(3)]
            w = [{"lora": {"a": torch.randn(4, 3)}, "embedder": {"b": torch.randn(5)}} for _ in paths]
            for p, s in zip(paths, w):
                torch.save(s, p)
            mean = lambda n: {k: {x: sum(s[k][x] for s in w[:n]) / n for x in w[0][k]} for k in w[0]}
            torch.save(mean(3), os.path.join(tmp, "good.pt"))
            torch.save(mean(2), os.path.join(tmp, "bad.pt"))
            self.assertEqual(vs.check_soup(os.path.join(tmp, "good.pt"), paths), [])
            self.assertEqual(len(vs.check_soup(os.path.join(tmp, "bad.pt"), paths)), 1)


if __name__ == "__main__":
    unittest.main()
