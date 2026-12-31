"""The Cosmos3 trainer and generator end to end on a tiny random model and two synthetic episodes (CPU)."""
import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import av
import numpy as np
import pandas as pd
import torch
from diffusers import AutoencoderKLWan, Cosmos3OmniTransformer
from PIL import Image

from tests.test_c3_shapes import save_solid
from tools.analysis import compare_runs
from wmgen.arm import cameras, finder, paint, shown, solid
from wmgen.c3 import average, carry_on, choose, encode, follow, gen, guide, n1, pose, reader, shapes, train, weights, zeroshot
from wmgen.c3.vary import Vary
from wmgen import mirrored
from wmgen.video_io import read_mp4
from wmscore.idm import InverseDynamics

H, W, FRAMES = 64, 96, 30


def save_snapshot(folder: Path) -> None:
    torch.manual_seed(0)
    Cosmos3OmniTransformer(hidden_size=64, intermediate_size=96, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                           num_hidden_layers=2, hidden_act="silu", qk_norm_for_text=True, rms_norm_eps=1e-6, rope_theta=5e6,
                           vocab_size=50, action_gen=True, action_dim=12, num_embodiment_domains=32, sound_gen=False,
                           rope_axes_dim=(4, 2, 2)).to(torch.bfloat16).save_pretrained(folder / "transformer")
    AutoencoderKLWan(base_dim=8, decoder_base_dim=8, z_dim=48, dim_mult=[1, 2, 4, 4], num_res_blocks=1, attn_scales=[],
                     temperal_downsample=[False, True, True], is_residual=True, in_channels=12, out_channels=12, patch_size=2,
                     scale_factor_spatial=16, scale_factor_temporal=4, latents_mean=[0.1] * 48,
                     latents_std=[0.9] * 48).save_pretrained(folder / "vae")


def save_episodes(root: Path) -> dict:
    rng = np.random.default_rng(0)
    videos, parquets = [], []
    for e in range(2):
        video, parquet = f"u/d{e}/videos/episode_{e:06d}.mp4", f"u/d{e}/data/episode_{e:06d}.parquet"
        (root / video).parent.mkdir(parents=True)
        (root / parquet).parent.mkdir(parents=True)
        with av.open(str(root / video), mode="w") as out:
            stream = out.add_stream("libx264", rate=6)
            stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
            for t in range(FRAMES):
                frame = np.full((H, W, 3), 90 + 40 * e, np.uint8)
                frame[20:36, 2 * t : 2 * t + 16] = (200, 40, 30)
                for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                    out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)
        actions = np.cumsum(rng.normal(size=(FRAMES, 6)), axis=0).astype(np.float32)
        pd.DataFrame({"action": list(actions)}).to_parquet(root / parquet)
        videos.append(video)
        parquets.append(parquet)
    n = 40
    return {"video": np.array(videos), "parquet": np.array(parquets), "episode": rng.integers(2, size=n).astype(np.int32),
            "start": rng.integers(FRAMES - 17 + 1, size=n).astype(np.int32), "dataset": np.zeros(n, np.int32),
            "names": np.array(["u/d0", "u/d1"]), "windows": np.int64(28), "seed": np.int64(0), "stride": np.int64(1)}


class TrainAndGenerateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self.tmp.name)
        save_snapshot(self.root / "snap")
        plan = save_episodes(self.root / "data")
        windows = pd.DataFrame({"user": "u", "dataset": ["d0", "d1"], "parquet": plan["parquet"], "video": plan["video"], "start_frame": [3, 9]})
        windows.to_csv(self.root / "windows.csv", index=False)
        for m in (mock.patch.object(weights, "prompt_ids", lambda *a, **k: [3, 7, 11, 2, 40]),
                  mock.patch.object(train, "VAL_WINDOWS", self.root / "windows.csv"),
                  mock.patch.object(train.cl, "build_plan", lambda *a, **k: plan),
                  *(mock.patch(f"{m}.load_action_stats", lambda: (np.zeros(6, np.float32), np.ones(6, np.float32)))
                    for m in ("wmgen.actions", "wmscore.data", "wmgen.c3.pose", "wmgen.c3.zeroshot"))):
            m.start()
            self.addCleanup(m.stop)
        self.addCleanup(self.tmp.cleanup)

    def train(self, out: Path, samples: int, *extra: str) -> list[dict]:
        argv = ["train", "--snapshot", str(self.root / "snap"), "--out", str(out), "--train-root", str(self.root / "data"),
                "--size", str(H), str(W), "--samples", str(samples), "--batch", "2", "--accum", "2", "--rank", "4", "--lr", "1e-2",
                "--warmup", "1", "--workers", "0", "--val-clips", "2", "--val-every", "8", "--milestone", "8", "--device", "cpu", *extra]
        with mock.patch.object(sys, "argv", argv):
            train.main()
        return [json.loads(line) for line in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()]

    def test_train_resume_move_and_generate(self):
        out, mirror = self.root / "run", self.root / "drive"
        log = self.train(out, 10, "--mirror", str(mirror), "--mirror-keep", "1")
        self.assertEqual([r["clip"] for r in log if "loss" in r], [4, 8])  # the 5th pair of clips has no partner
        self.assertTrue(all(np.isfinite(r["loss"]) for r in log if "loss" in r))
        self.assertIn("act_skill", next(r["val"] for r in log if "val" in r))
        first = torch.load(out / "adapter_0000008.pt", weights_only=False)
        self.assertEqual((first["step"], first["seen"]), (2, 8))
        self.assertGreater(max(float(v.abs().max()) for n, v in first["ema"].items() if n.startswith("lora.b")), 0)
        self.assertGreater(float(first["ema"]["act_in.weight"].abs().max()), 0)

        # the same machine: exact state, moments included
        log = self.train(out, 16, "--mirror", str(mirror), "--mirror-keep", "1")
        self.assertEqual([r["from_clip"] for r in log if "from_clip" in r], [0, 8])
        self.assertEqual(log[-1]["clip"], 16)
        state = torch.load(out / "resume.pt", weights_only=False)
        self.assertEqual((state["step"], state["fresh_at"]), (4, 0))

        # another machine that sees only the mirror: parameters and average, moments start again
        self.assertEqual([p.name for p in mirror.glob("adapter_*.pt")], ["adapter_0000016.pt"])
        moved = self.root / "moved"
        log = self.train(moved, 20, "--mirror", str(mirror))
        self.assertEqual([r["from_clip"] for r in log if "from_clip" in r], [0, 8, 16])
        state = torch.load(moved / "resume.pt", weights_only=False)
        self.assertEqual((state["step"], state["seen"], state["fresh_at"]), (5, 20, 4))

        # a damaged copy falls back to the older one
        notes = train.Mirror(self.root / "x", mirror, 1).notes()
        self.assertEqual(sorted(notes.values()), [16, 20])
        newest = max(notes, key=notes.get)
        (mirror / f"{newest}.pt").write_bytes(b"\0" * (mirror / f"{newest}.pt").stat().st_size)
        (self.root / "x").mkdir()
        train.Mirror(self.root / "x", mirror, 1).pull()
        self.assertEqual(torch.load(self.root / "x" / "resume.pt", weights_only=False)["seen"], 16)

        self.generate(moved / "adapter_0000020.pt")

    def test_rough_videos_as_an_input(self):
        """From a run without them: the same clips and noise, one robot with a camera and one without, then videos."""
        self.train(self.root / "plain", 8)
        camera = [-0.105, 1.74, 0.95, -0.6, -0.05, 0.02, 0.8]  # looks at the robot from above
        table = self.root / "cameras.npz"
        np.savez(table, names=["u/d0", "u/d1"], dataset=[0, 1], episode=[0, 1], camera=[camera, camera], zero=[[0, 1.0, 0, 0, 0, 0], [0.0] * 6], share=[0.9, 0.3])
        load, val_cameras = cameras.load_table, self.root / "val_cameras.json"
        val_cameras.write_text(json.dumps({"hold_000001": {"camera": camera, "zero": [0] * 6, "used": 7}}))  # none for the first window
        for m in (mock.patch.object(cameras, "load_table", lambda: load(table)), mock.patch.object(train, "VAL_CAMERAS", val_cameras)):
            m.start()
            self.addCleanup(m.stop)
        out = self.root / "rough"
        log = self.train(out, 16, "--rough", "--init-adapter", str(self.root / "plain" / "adapter_0000008.pt"), "--first-sample", "8",
                         "--save-latents", str(self.root / "latents"))
        self.assertEqual([r["from_clip"] for r in log if "from_clip" in r], [8])
        val = next(r["val"] for r in log if "val" in r)
        self.assertEqual({k.split("_")[0] for k in val}, {"act", "noact", "bare", "rough"})
        errors = {tuple(val[f"{k}_{s}"] for s in train.VAL_SIGMAS) for k in ("act", "noact", "bare", "rough")}  # rounded, so all levels
        self.assertEqual(len(errors), 4)
        state = torch.load(out / "adapter_0000016.pt", weights_only=False)
        layer = state["ema"]["rough_in.weight"]
        self.assertEqual(tuple(layer.shape), (64, guide.NUMBERS))
        self.assertGreater(float(layer[:, guide.LATENTS :].abs().max()), 0)  # the hints have been learned

        # resumed, with the latents of the first pass read back: only the first picture is decoded
        log = self.train(out, 24, "--rough", "--read-latents", str(self.root / "latents"))
        self.assertEqual([r["from_clip"] for r in log if "from_clip" in r], [8, 16])
        with self.assertRaisesRegex(SystemExit, "rough"):
            self.train(out, 32)

        # a copy of its end goes on in a new folder with a motion loss, as R3 does with R1
        longer, net = self.root / "longer", reader.Reader(48, width=16, dim=64, blocks=1, layers=1, grid=(1, 2))
        with torch.no_grad():
            net.head[1].weight.normal_(0, 0.1)
        torch.save({"ema": net.state_dict(), "config": net.config}, self.root / "reader.pt")
        for folder in (longer, self.root / "as_before"):
            shutil.copytree(out, folder)
        more = ["--rough", "--motion-reader", str(self.root / "reader.pt"), "--motion-loss", "0.1"]
        with self.assertRaisesRegex(SystemExit, "motion_loss"):
            self.train(longer, 32, *more)
        log = self.train(longer, 32, *more, "--change-settings")
        self.assertEqual([r["from_clip"] for r in log if "from_clip" in r], [8, 16, 24])
        self.train(self.root / "as_before", 32, "--rough")
        a, b, start = (torch.load(d / "resume.pt", weights_only=False) for d in (longer, self.root / "as_before", out))
        self.assertEqual((a["step"], a["seen"], a["fresh_at"]), (start["step"] + 2, 32, start["fresh_at"]))
        self.assertEqual((b["step"], b["seen"]), (a["step"], a["seen"]))
        self.assertGreater(max(float((a["params"][n] - b["params"][n]).abs().max()) for n in a["params"]), 0)  # the loss counts

        # the same with more weight on the places near the arm: from the same start the same clips and noise, but another step
        heavy, plain = self.root / "heavy", self.root / "as_before"
        shutil.copytree(out, heavy)
        with self.assertRaisesRegex(SystemExit, "arm_weight"):
            self.train(heavy, 32, "--rough", "--arm-weight", "4")
        log = self.train(heavy, 32, "--rough", "--arm-weight", "4", "--change-settings")
        with self.assertRaisesRegex(SystemExit, "needs --rough"):
            self.train(self.root / "heavy2", 8, "--arm-weight", "4")
        weighted = torch.load(heavy / "resume.pt", weights_only=False)
        self.assertEqual((weighted["seen"], weighted["args"]["arm_weight"]), (32, 4.0))
        self.assertGreater(max(float((weighted["params"][n] - b["params"][n]).abs().max()) for n in b["params"]), 0)
        every, near = ({d.name: compare_runs.load(d, f"{k}_errors.csv") for d in (heavy, plain)} for k in ("clip", "near"))
        first = range(24, 28)  # before the first step the two runs are the same, and what is logged has no weight
        for t in (every, near):
            pd.testing.assert_frame_equal(*(t[d.name].loc[lambda x: x.index.isin(first)] for d in (heavy, plain)))
            self.assertEqual(t["heavy"].index.tolist(), t["as_before"].index.tolist())
        self.assertEqual(every["heavy"].index.tolist(), list(range(8, 32)))
        self.assertTrue(0 < len(near["heavy"]) < 24)  # some clips were shown no rough video
        said = compare_runs.compare([plain, heavy], 24, 32, "near_errors.csv")
        self.assertEqual((said[0]["minus_first"], said[1]["clips"]), (0.0, int((near["heavy"].index >= 24).sum())))

        # some of the clips in other colours and from another camera: the given picture, the video and the rough video all change
        with self.assertRaisesRegex(SystemExit, "latents"):
            self.train(self.root / "varied", 8, "--rough", "--vary", "0.5", "--read-latents", str(self.root / "latents"))
        self.train(self.root / "varied", 16, "--rough", "--vary", "0.5")
        self.train(self.root / "as_filmed", 16, "--rough")
        a, b = (compare_runs.load(self.root / d, "clip_errors.csv").loc[:3] for d in ("varied", "as_filmed"))  # before the first step
        changed = [Vary(0.5, 0)(i) is not None for i in range(4)]
        self.assertTrue(any(changed) and not all(changed))
        self.assertEqual((a - b).abs().iloc[:, -1].gt(0).tolist(), changed)
        self.train(self.root / "low", 8, "--rough", "--noise-below", "0.5")
        self.assertLessEqual(pd.read_csv(self.root / "low" / "clip_errors.csv", header=None)[1].max(), 0.5)

        # pieces of the pictures
        for wrong, why in ((["--window", "48", "64"], "multiples"), (["--window", "96", "64"], "fit"), (["--window", "32", "64", "--save-latents", str(self.root / "x")], "latents")):
            with self.assertRaisesRegex(SystemExit, why):
                self.train(self.root / "pieces", 8, "--rough", *wrong)
        log = self.train(self.root / "pieces", 16, "--rough", "--window", "32", "64")
        self.assertEqual(next(r["tokens"] for r in log if "tokens" in r), 5 * 2 + 16)
        self.assertEqual(log[-1]["clip"], 16)
        self.assertEqual(torch.load(self.root / "pieces" / "adapter_0000016.pt", weights_only=False)["args"]["window"], [32, 64])
        with self.assertRaisesRegex(SystemExit, "window"):
            self.train(self.root / "pieces", 24, "--rough")

        # against the run without rough videos, on the same windows; the camera is looked for once in every first picture
        asked = []

        class Looker:
            def __init__(self, path, device, judge=None, bent=None):
                self.path = path

            def __call__(self, picture, q):
                asked.append((self.path.name, picture.shape))
                return {"camera": torch.tensor(camera), "zero": torch.zeros(6), "cost": torch.tensor(1.0), "used": torch.ones(9) * (len(asked) == 1)}

        for folder, adapter, more in (("plain", "adapter_0000008.pt", ()), ("rough", "adapter_0000016.pt", ("--against", "plain"))):
            argv = ["follow", "--adapter", str(self.root / folder / adapter), "--windows", str(self.root / "windows.csv"), "--out", str(self.root / "check"),
                    "--batch", "2", "--snapshot", str(self.root / "snap"), "--train-root", str(self.root / "data"), "--device", "cpu", *more]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(guide.look, "Looker", Looker):
                follow.main()
        self.assertEqual(asked, [("finder.pt", (H, W, 3))] * 2)
        rows = pd.read_csv(self.root / "check" / "errors_rough.csv").pivot_table(index="clip", columns="motion", values="all")
        self.assertTrue(bool((rows["own"] != rows["reversed"]).all()))
        self.assertEqual({k: v["used"] for k, v in json.loads((self.root / "check" / "cameras_rough.json").read_text()).items()}, {"0": 9, "1": 0})
        self.assertEqual(json.loads((self.root / "check" / "verdict.json").read_text())["runs"], ["plain", "rough"])

        # videos: with the cameras of a file, one clip without
        given = {f"sample_{i}": {"camera": camera, "zero": [0] * 6, "used": 9 if i else 0} for i in range(3)}
        (self.root / "given.json").write_text(json.dumps(given))
        with self.assertRaisesRegex(SystemExit, "needs --finder"):
            with mock.patch.object(sys, "argv", ["gen", "--snapshot", str(self.root / "snap"), "--adapter", str(out / "adapter_0000016.pt"),
                                                 "--eval-root", str(self.root), "--out", str(self.root / "none"), "--device", "cpu"]):
                gen.main()
        self.generate(out / "adapter_0000016.pt", 16, "--cameras", str(self.root / "given.json"))
        self.assertEqual(json.loads((self.root / "a" / "gen_stats.json").read_text())["without_camera"], ["sample_0"])
        argv = ["gen", "--snapshot", str(self.root / "snap"), "--adapter", str(out / "adapter_0000016.pt"), "--eval-root", str(self.root / "holdout"),
                "--out", str(self.root / "c" / "videos"), "--guidance", "3", "--steps", "4", "--batch", "3", "--device", "cpu",
                "--cameras", str(self.root / "given.json"), "--rough-only"]
        with mock.patch.object(sys, "argv", argv):
            gen.main()
        same = [(self.root / "b" / "videos" / f"sample_{i}.mp4").read_bytes() == (self.root / "c" / "videos" / f"sample_{i}.mp4").read_bytes() for i in range(3)]
        self.assertEqual(same, [True, False, False])  # without a camera the numbers stay

        # a judge lets a second arm move in the rough video of the second clip
        class Pair:
            def __init__(self, path, device, judge=None, bent=None):
                self.judge, self.bent, self.asked = judge, bent, 0

            def __call__(self, picture, q):
                self.asked += 1
                r = {"camera": torch.tensor(camera), "zero": torch.zeros(6), "cost": torch.tensor(1.0), "used": torch.ones(9)}
                other = {**r, "camera": r["camera"] + torch.tensor([0, 0, 0, 0, 0.3, 0, 0])} if self.asked == 2 else None
                if self.bent is not None:
                    return {**r, "fits": [(0.4, 0.1), (0.8, 0.1)] if other else [], "second": other, "moves": "second" if other else "first"}
                return r if self.judge is None else {**r, "scores": [0.0, 1.0 if other else -1.0], "second": other}

        (self.root / "judge.pt").write_text("a network")
        argv[argv.index("--cameras") : argv.index("--rough-only") + 1] = ["--finder", str(self.root / "judge.pt")]
        for folder, more in (("one", ()), ("two", ("--judge", "j1"))):
            argv[argv.index("--out") + 1] = str(self.root / folder / "videos")
            with mock.patch.object(sys, "argv", [*argv, *more]), mock.patch.object(guide.look, "Looker", Pair), \
                    mock.patch.object(gen, "JUDGES", {"j1": self.root / "judge.pt"}):
                gen.main()
        same = [(self.root / "one" / "videos" / f"sample_{i}.mp4").read_bytes() == (self.root / "two" / "videos" / f"sample_{i}.mp4").read_bytes() for i in range(3)]
        self.assertEqual(same, [True, False, True])
        stats = json.loads((self.root / "two" / "gen_stats.json").read_text())
        self.assertEqual((stats["second"], stats["judge_sha256"]), (["sample_1"], hashlib.sha256(b"a network").hexdigest()))

        # asked for it, the model says which of the two moves
        for folder, moves, more in (("asked", "first", ()), ("asked2", "second", ()), ("asked3", "both", ()), ("looked", "second", ("--only-look",))):
            argv[argv.index("--out") + 1] = str(self.root / folder / "videos")
            with mock.patch.object(sys, "argv", [*argv, "--judge", "j1", "--ask-model", *more]), mock.patch.object(guide.look, "Looker", Pair), \
                    mock.patch.object(gen, "JUDGES", {"j1": self.root / "judge.pt"}), mock.patch.object(gen.which, "says", lambda evidence: moves):
                gen.main()
        video = lambda folder, i: (self.root / folder / "videos" / f"sample_{i}.mp4").read_bytes()
        self.assertEqual([[video("one", i) == video(f, i) for i in range(3)] for f in ("asked", "asked2", "asked3")], [[True] * 3, *[[True, False, True]] * 2])
        self.assertEqual((video("two", 1) == video("asked2", 1), video("two", 1) == video("asked3", 1)), (False, True))
        self.assertEqual(list((self.root / "looked").rglob("*.mp4")), [])
        found, again = (json.loads((self.root / f / "cameras.json").read_text()) for f in ("asked2", "looked"))
        self.assertEqual((found, found["sample_1"]["moves"], len(found["sample_1"]["evidence"]), "moves" in found["sample_0"]), (again, "second", gen.which.SEEDS, False))
        self.assertGreater(found["sample_1"]["held"], 0)
        self.assertEqual(json.loads((self.root / "looked" / "gen_stats.json").read_text())["moves"], {"first": [], "second": ["sample_1"], "both": []})
        argv[argv.index("--out") + 1] = str(self.root / "known" / "videos")
        argv[argv.index("--finder") : argv.index("--finder") + 2] = ["--cameras", str(self.root / "looked" / "cameras.json")]
        with mock.patch.object(sys, "argv", argv):  # what was found is used again without asking
            gen.main()
        self.assertEqual([video("asked2", i) == video("known", i) for i in range(3)], [True] * 3)
        with self.assertRaisesRegex(SystemExit, "--ask-model needs"), mock.patch.object(sys, "argv", [*argv, "--ask-model"]):
            gen.main()

        # or the solid model says it, and the same arm moves and the same one is held
        save_solid(self.root / "arm.npz")
        by_model = ["--which-arm", str(self.root / "arm.npz")]
        with self.assertRaisesRegex(SystemExit, "cameras that are known"), mock.patch.object(sys, "argv", [*argv, *by_model]):
            gen.main()
        argv[argv.index("--cameras") : argv.index("--cameras") + 2] = ["--finder", str(self.root / "judge.pt")]
        argv[argv.index("--out") + 1] = str(self.root / "bent" / "videos")
        with mock.patch.object(sys, "argv", [*argv, *by_model]), mock.patch.object(guide.look, "Looker", Pair):
            gen.main()
        self.assertEqual([video("asked2", i) == video("bent", i) for i in range(3)], [True] * 3)
        stats, name = json.loads((self.root / "bent" / "gen_stats.json").read_text())["which_arm"], hashlib.sha256((self.root / "arm.npz").read_bytes()).hexdigest()
        self.assertEqual((stats["two"], stats["second"], stats["solid_sha256"]), (["sample_1"], ["sample_1"], name))
        self.assertEqual({n: r["moves"] for n, r in json.loads((self.root / "bent" / "cameras.json").read_text()).items()}, {"sample_0": "first", "sample_1": "second", "sample_2": "first"})

        # every video drawn twice: as before, and again larger from a noise level of that, with what was found the first time
        def run(module, *a):
            self.assertEqual(module, "wmgen.c3.gen")
            with mock.patch.object(sys, "argv", ["gen", *a]):
                gen.main()

        argv[argv.index("--out") + 1] = str(self.root / "twice" / "raw" / "videos")
        twice = [*argv, "--judge", "j1", "--ask-model", "--again", "0.7", "--again-size", "96", "128", "--again-adapter", str(out / "adapter_0000016.pt")]
        first, second = ((lambda i, f=f: (self.root / "twice" / f / "videos" / f"sample_{i}.mp4")) for f in ("first", "raw"))
        made = []
        with mock.patch.object(gen, "run", run), mock.patch.object(guide.look, "Looker", Pair), mock.patch.object(gen, "JUDGES", {"j1": self.root / "judge.pt"}), \
                mock.patch.object(gen.which, "says", lambda evidence: "second"):
            for stopped in (False, True):
                with mock.patch.object(sys, "argv", twice):
                    gen.main()
                self.assertEqual([first(i).read_bytes() == video("asked2", i) for i in range(3)], [True] * 3)
                self.assertEqual([second(i).read_bytes() == video("asked2", i) for i in range(3)], [False] * 3)
                made.append(second(2).read_bytes())
                self.assertEqual(made[-1], made[0])
                known = [json.loads((self.root / "twice" / f / "cameras.json").read_text()) for f in ("first", "raw")]
                self.assertEqual(known[0], found)  # of all clips, also after a stop
                held = [k["sample_1"].pop("held") for k in known]  # a larger picture has more places
                self.assertGreater(held[1], held[0])
                self.assertEqual(*known)
                first(2).unlink(), second(2).unlink()  # as if it had been stopped before the last clip
            with self.assertRaisesRegex(SystemExit, "one plain video"), mock.patch.object(sys, "argv", [*twice, "--repaint", "0.9"]):
                gen.main()
        (self.root / "lost.json").write_text(json.dumps({k: v for k, v in found.items() if k != "sample_2"}))
        lost = [*argv[: argv.index("--finder")], "--cameras", str(self.root / "lost.json"), *argv[argv.index("--finder") + 2 :]]
        with self.assertRaisesRegex(SystemExit, "nothing about 1 clips"), mock.patch.object(sys, "argv", lost):
            gen.main()
        stats = json.loads((self.root / "twice" / "raw" / "gen_stats.json").read_text())
        self.assertEqual([stats[k] for k in ("again", "rough_level", "rough_hold", "guidance", "size")], [0.7, 0.7, 0, 0, [96, 128]])
        self.assertEqual((Path(stats["rough"]), "judge" in stats), (self.root / "twice" / "first" / "videos", False))
        # and the second time with guidance: away from the clip without actions, or from what earlier weights would draw
        look = {"raw": made[0]}
        with mock.patch.object(gen, "run", run), mock.patch.object(guide.look, "Looker", Pair), mock.patch.object(gen, "JUDGES", {"j1": self.root / "judge.pt"}), \
                mock.patch.object(gen.which, "says", lambda evidence: "second"):
            for name, more in (("guided", ("--again-guidance", "1")), ("against", ("--again-guidance", "1", "--again-against", str(self.root / "as_filmed" / "adapter_0000008.pt"))),
                               ("cooler", ("--again-temperature", "0.5")), ("leap", ("--again-jump", "0.4"))):
                twice[twice.index("--out") + 1] = str(self.root / "twice" / name / "videos")
                with mock.patch.object(sys, "argv", [*twice, *more]), mock.patch.object(gen, "sample", wraps=gen.sample) as sampled:
                    gen.main()
                self.assertEqual(sampled.call_args.kwargs.get("leap"), 0.4 if name == "leap" else None)
                if name != "leap":  # with so few steps there is none to leave out
                    look[name] = (self.root / "twice" / name / "videos" / "sample_2.mp4").read_bytes()
                stats = json.loads((self.root / "twice" / name / "gen_stats.json").read_text())
                self.assertEqual((stats["guidance"], stats.get("against_clips"), "guided_without" in stats, stats.get("temperature")),
                                 (name in ("guided", "against"), 8 if name == "against" else None, False, 0.5 if name == "cooler" else None))
                self.assertEqual((stats.get("rough_jump"), "jump" in stats), (0.4 if name == "leap" else None, False))
            # a long first step of the first drawing
            twice[twice.index("--out") + 1] = str(self.root / "longer" / "raw" / "videos")
            with mock.patch.object(sys, "argv", [*twice, "--jump", "0.8", "--first-guidance", "0"]):
                gen.main()
        stats = [json.loads((self.root / "longer" / f / "gen_stats.json").read_text()) for f in ("first", "raw")]
        self.assertEqual([(s.get("jump"), s.get("first_guidance"), s.get("rough_jump")) for s in stats], [(0.8, 0.0, None), (None, None, None)])
        self.assertEqual((len(set(look.values())), first(2).read_bytes()), (4, video("asked2", 2)))
        for wrong in (("--guidance", "0", "--against", "a.pt"), ("--again-against", "a.pt"), ("--again-guidance", "1"), ("--again-temperature", "0.5"), ("--again-jump", "0.5")):
            with self.assertRaisesRegex(SystemExit, "needs --(guidance|again)"), mock.patch.object(sys, "argv", [*argv, *wrong]):
                gen.main()
        argv[argv.index("--finder") : argv.index("--finder") + 2] = ["--cameras", str(self.root / "given.json"), "--rough-only"]
        with self.assertRaisesRegex(SystemExit, "cameras that are known"), mock.patch.object(sys, "argv", [*argv, "--judge", "j1"]):
            gen.main()

        # the arm of the rough videos drawn by a small network first, which moves with the run
        on, (drawn, drive, moved) = ["--rough", "--drawer"], (self.root / d for d in ("drawn", "drive", "moved"))
        with self.assertRaisesRegex(SystemExit, "paint.pt does not exist"):
            self.train(drawn, 24, *on)
        net = paint.Painter((16, 32, 64, 64, 64))
        with torch.no_grad():
            net.end.bias[:] = 2.0
        torch.save({"net": net.state_dict(), "widths": net.widths, "step": 1, "steps": 1}, drawn / "paint.pt")
        name = hashlib.sha256((drawn / "paint.pt").read_bytes()).hexdigest()
        more = [*on, "--init-adapter", str(out / "adapter_0000016.pt"), "--first-sample", "16"]
        log = self.train(drawn, 24, *more, "--mirror", str(drive))
        same = self.train(self.root / "not_drawn", 24, "--rough", *more[2:])
        a, b = (next(r["val"] for r in rows if "val" in r) for rows in (log, same))
        self.assertNotEqual([a[f"rough_{s}"] for s in train.VAL_SIGMAS], [b[f"rough_{s}"] for s in train.VAL_SIGMAS])
        self.train(moved, 32, *on, "--mirror", str(drive))
        self.assertEqual(torch.load(moved / "resume.pt", weights_only=False)["args"]["drawer"], name)
        self.assertEqual(carry_on.recipe_flags({"rough": True, "drawer": name}), ["--rough", "--drawer", name])
        with self.assertRaisesRegex(SystemExit, "drawer"):
            self.train(moved, 40, "--rough")
        argv[argv.index("--adapter") + 1], argv[argv.index("--out") + 1] = str(drawn / "adapter_0000024.pt"), str(self.root / "d" / "videos")
        with mock.patch.object(sys, "argv", argv):
            gen.main()
            self.assertEqual(json.loads((self.root / "d" / "gen_stats.json").read_text())["drawer_sha256"], name)
            torch.save({"net": net.state_dict(), "widths": net.widths, "step": 2, "steps": 2}, drawn / "paint.pt")
            with self.assertRaisesRegex(SystemExit, "another file"):
                gen.main()

    def test_rough_videos_of_the_solid_model(self):
        """A training whose rough videos show the solid model with the learned joints, and videos from its adapter."""
        camera = [-0.105, 1.74, 0.95, -0.6, -0.05, 0.02, 0.8]
        np.savez(self.root / "cameras.npz", names=["u/d0", "u/d1"], dataset=[0, 1], episode=[0, 1], camera=[camera, camera], zero=[[0.0] * 6] * 2, share=[0.9, 0.3])
        load, val_cameras = cameras.load_table, self.root / "val_cameras.json"
        val_cameras.write_text(json.dumps({"hold_000001": {"camera": camera, "zero": [0] * 6, "used": 7}}))
        for m in (mock.patch.object(cameras, "load_table", lambda: load(self.root / "cameras.npz")), mock.patch.object(train, "VAL_CAMERAS", val_cameras),
                  mock.patch.object(solid.align, "__defaults__", (2, 64, 0, 8, 1.0))):
            m.start()
            self.addCleanup(m.stop)
        out, on = self.root / "run", ["--rough", "--solid", "--joints"]
        with self.assertRaisesRegex(SystemExit, "solid.npz does not exist"):
            self.train(out, 8, *on)
        save_solid(out / "solid.npz")
        net = shown.Shown()
        torch.save(net.state_dict(), out / "joints.pt")
        names = [hashlib.sha256((out / f).read_bytes()).hexdigest() for f in ("solid.npz", "joints.pt")]
        ahead = ["shapes", "--plan", str(out / "plan.npz"), "--solid", str(out / "solid.npz"), "--joints", str(out / "joints.pt"), "--root", str(self.root / "data"),
                 "--out", str(out / "shapes"), "--steps", "2", "--rays", "64", "--threads", "1", "--first", "0", "--last"]
        with mock.patch.object(sys, "argv", [*ahead, "8"]):
            shapes.main()
        with self.assertRaisesRegex(SystemExit, "not known for"):
            self.train(out, 16, *on)
        with mock.patch.object(sys, "argv", [*ahead, "16"]):
            shutil.rmtree(out / "shapes")
            shapes.main()
        with self.assertRaisesRegex(SystemExit, "for --rough"):
            self.train(out, 16, *on[1:])
        log = self.train(out, 16, *on)
        self.assertEqual(log[-1]["clip"], 16)
        varied = self.root / "varied"  # changed clips need no shapes of their own
        shutil.copytree(out / "shapes", varied / "shapes")
        for f in ("solid.npz", "joints.pt"):
            shutil.copyfile(out / f, varied / f)
        self.assertEqual(self.train(varied, 8, *on, "--vary", "0.5")[-1]["clip"], 8)
        args = torch.load(out / "adapter_0000016.pt", weights_only=False)["args"]
        self.assertEqual([args["solid"], args["joints"]], names)
        self.assertEqual(carry_on.recipe_flags({"rough": True, "solid": names[0], "joints": names[1]}), ["--rough", "--solid", names[0], "--joints", names[1]])
        with self.assertRaisesRegex(SystemExit, "solid"):
            self.train(out, 24, "--rough")

        eval_root = self.root / "eval"
        for d in ("images", "actions"):
            (eval_root / d).mkdir(parents=True)
        for i in range(2):
            Image.fromarray(np.full((48, 64, 3), 100, np.uint8)).save(eval_root / "images" / f"s{i}.png")
            np.save(eval_root / "actions" / f"s{i}.npy", np.cumsum(np.ones((16, 6), np.float32), 0))
        found = {"s0": {"camera": camera, "zero": [0] * 6, "used": 7}, "s1": {"camera": camera, "zero": [0] * 6, "used": 1}}
        (self.root / "found.json").write_text(json.dumps(found))
        argv = ["gen", "--snapshot", str(self.root / "snap"), "--adapter", str(out / "adapter_0000016.pt"), "--eval-root", str(eval_root), "--steps", "2",
                "--cameras", str(self.root / "found.json"), "--device", "cpu", "--out", str(self.root / "made" / "videos")]
        with mock.patch.object(sys, "argv", argv), self.assertRaisesRegex(SystemExit, "with other joints"):
            gen.main()
        (self.root / "found.json").write_text(json.dumps({n: {**one, "joints": names[1]} for n, one in found.items()}))
        with mock.patch.object(sys, "argv", argv):
            gen.main()
        stats = json.loads((self.root / "made" / "gen_stats.json").read_text())
        self.assertEqual([stats["solid_sha256"], stats["joints_sha256"], stats["without_camera"]], [*names, ["s1"]])
        self.assertEqual(set(stats["solid_seconds"]), {"found", "drawn"})
        self.assertGreater(min(stats["solid_seconds"].values()), 0)
        self.assertEqual(json.loads((self.root / "made" / "cameras.json").read_text())["s0"]["shapes"]["model"], names[0])
        with mock.patch.object(sys, "argv", [*argv, "--solid", str(out / "solid.npz")]), self.assertRaisesRegex(SystemExit, "its own solid model"):
            gen.main()
        torch.save({k: v + 1 for k, v in net.state_dict().items()}, out / "joints.pt")
        with mock.patch.object(sys, "argv", argv), self.assertRaisesRegex(SystemExit, "another file"):
            gen.main()

    def test_other_weights_for_the_second_drawing(self):
        """They take over the cameras of the first, unless they count the joints in another way."""
        for name, known in (("capsules", {}), ("solid", {"solid": "a", "joints": "b"}), ("better", {"solid": "c", "joints": "b"})):
            torch.save({"args": {"rough": True, **known}}, self.root / f"{name}.pt")
        cameras, arm = self.root / "first" / "cameras.json", self.root / "arm.npz"

        def then(first, second, **more):
            made = mock.Mock(side_effect=lambda *a: (cameras.parent.mkdir(exist_ok=True), cameras.write_text("{}")))
            args = {"adapter": self.root / f"{first}.pt", "again_adapter": second and self.root / f"{second}.pt", "again": 0.85, "again_size": [480, 640],
                    "out": self.root / "raw" / "videos", "which_arm": None, "solid": None, "again_guidance": 0.0, "again_against": None, "against": arm, "batch": 4,
                    "temperature": 0.7, "again_temperature": 1.0, "jump": 0.75, "first_guidance": 0.0, "again_jump": 0.0, **more}
            with mock.patch.object(gen, "run", made), mock.patch.object(sys, "argv", ["gen", "--steps", "2", "--again", "0.85"]):
                r = gen.drawn_once(argparse.Namespace(**args))
            self.assertEqual(made.call_args.args, ("wmgen.c3.gen", "--steps", "2", "--out", str(self.root / "first" / "videos")))
            self.assertEqual((r.size, r.rough, r.rough_level, r.finder), ([480, 640], self.root / "first" / "videos", 0.85, None))
            self.assertEqual((r.guidance, r.against, r.temperature), (more.get("again_guidance", 0.0), more.get("again_against"), more.get("again_temperature", 1.0)))
            self.assertEqual((r.jump, r.first_guidance, r.rough_jump), (0.0, None, more.get("again_jump", 0.0)))
            self.assertEqual(r.batch, 2 if r.guidance and r.against is None else 4)  # both halves of the guidance are on the card at once
            return r.adapter.stem, r.cameras, r.solid

        self.assertEqual(then("capsules", None, solid=arm), ("capsules", cameras, arm))
        self.assertEqual(then("capsules", "solid", solid=arm), ("solid", None, None))
        self.assertEqual(then("solid", "better", which_arm=arm), ("better", cameras, None))
        self.assertEqual(then("solid", "better", again_guidance=1.0, again_against=cameras), ("better", cameras, None))
        self.assertEqual(then("solid", "better", again_guidance=1.0), ("better", cameras, None))
        self.assertEqual(then("solid", "better", again_temperature=0.8), ("better", cameras, None))
        self.assertEqual(then("solid", "better", again_jump=0.6), ("better", cameras, None))
        self.assertEqual(gen.of_the_first(["--temperature", "0.9", "--jump", "0.7", "--again", "0.85", "--again-temperature", "0.8", "--again-jump", "0.6", "--steps", "2"]),
                         ["--temperature", "0.9", "--jump", "0.7", "--steps", "2"])
        with self.assertRaisesRegex(SystemExit, "might move another arm"):
            then("capsules", "solid", which_arm=arm)

    def test_numbers_of_a_rough_video(self):
        """Every token gets the numbers of its own place and time."""
        latents, hints = torch.zeros(1, 48, 5, 4, 6), torch.zeros(1, 17, 8, 12, 9)
        latents[0, 7, 0], latents[0, 7, 3, 2, 5] = 9, 2.0  # third latent frame after the first: frames 9 to 12
        hints[0, 10, 5, 9, 4] = 1.0
        x = guide.tokens(latents, hints)
        self.assertEqual(tuple(x.shape), (1, 5 * 2 * 3, guide.NUMBERS))
        token = 3 * 6 + 1 * 3 + 2
        self.assertEqual(x[0, :, : guide.LATENTS].nonzero().tolist(), [[token, (0 * 2 + 1) * 48 + 7]])
        self.assertEqual(x[0, :, guide.LATENTS : -1].nonzero().tolist(), [[token, ((1 * 4 + 1) * 4 + 1) * 9 + 4]])
        self.assertTrue(bool((x[..., -1] == 1).all()))

    def test_carry_on(self):
        """A run goes on elsewhere with its own settings and comes back; only one machine trains it at a time."""
        here, shared, there = self.root / "here", self.root / "shared", self.root / "there"
        self.train(here, 8, "--action-dropout", "0.3", "--milestone", "0")
        self.assertEqual(carry_on.put(here, shared), (8, 8))
        with self.assertRaisesRegex(SystemExit, "already holds a state at clip 8"):
            carry_on.put(here, shared)
        with self.assertRaisesRegex(SystemExit, "already seen"):
            carry_on.put(here, shared, 4)
        self.assertEqual([p.name for p in here.iterdir() if p.is_dir()], [])

        def go(out: Path, samples: int, machine: str, **kw) -> list[int]:
            with mock.patch.object(carry_on, "MACHINE", machine):
                argv = carry_on.go(shared, out, ["--samples", str(samples), "--batch", "4", "--accum", "1", "--snapshot", str(self.root / "snap"),
                                                 "--train-root", str(self.root / "data"), "--workers", "0", "--val-every", "0", "--device", "cpu"], **kw)
            with mock.patch.object(sys, "argv", ["train", *argv]):
                train.main()
            rows = [json.loads(line) for line in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()]
            return [r["from_clip"] for r in rows if "from_clip" in r] + [rows[-1]["clip"]]

        self.assertEqual(go(there, 16, "colab"), [0, 8, 16])
        self.assertEqual(torch.load(there / "resume.pt", weights_only=False)["args"]["action_dropout"], 0.3)
        with self.assertRaisesRegex(SystemExit, "colab trained this run"):
            go(here, 24, "laptop")
        self.assertEqual(go(here, 24, "laptop", take_over=True), [0, 8, 16, 24])  # its own state at clip 8 is older
        self.assertTrue((here / "resume_before.pt").exists())

        # a second branch: the same weights, other clips
        self.assertEqual(carry_on.put(here, self.root / "branch", 32), (24, 32))
        shared = self.root / "branch"
        self.assertEqual(go(self.root / "second", 40, "colab"), [0, 8, 16, 32, 40])
        a, b = (torch.load(d / "resume.pt", weights_only=False) for d in (here, self.root / "second"))
        self.assertEqual((a["step"], b["step"], b["fresh_at"]), (6, 8, 6))

    def test_a_motion_loss_moves_with_its_reader(self):
        first, more = self.root / "first", ("--snapshot", str(self.root / "snap"), "--train-root", str(self.root / "data"), "--workers", "0",
                                            "--val-every", "0", "--device", "cpu", "--batch", "4", "--accum", "1")
        self.train(first, 8, "--milestone", "0")
        net, path = reader.Reader(48, width=16, dim=64, blocks=1, layers=1, grid=(1, 2)), self.root / "reader.pt"
        torch.save({"ema": net.state_dict(), "config": net.config}, path)
        with self.assertRaisesRegex(SystemExit, "belong together"):
            carry_on.put(first, self.root / "drive", motion_loss=0.1)
        carry_on.put(first, self.root / "drive", reader=path, motion_loss=0.1)

        def go(shared: Path, out: Path, samples: int) -> list[dict]:
            with mock.patch.object(sys, "argv", ["train", *carry_on.go(shared, out, ["--samples", str(samples), *more])]):
                train.main()
            return [json.loads(line) for line in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()]
        there = self.root / "there"
        with mock.patch.object(train, "MotionJudge", wraps=train.MotionJudge) as judge:
            go(self.root / "drive", there, 16)
        self.assertEqual(judge.call_args.args[0], self.root / "drive" / "motion_reader.pt")
        self.assertEqual(torch.load(there / "resume.pt", weights_only=False)["args"]["motion_loss"], 0.1)
        carry_on.put(there, self.root / "next")  # takes the reader along by itself
        self.assertEqual((self.root / "next" / "motion_reader.pt").read_bytes(), path.read_bytes())
        self.assertEqual(go(self.root / "next", self.root / "later", 24)[-1]["clip"], 24)
        (self.root / "next" / "motion_reader.pt").unlink()
        with self.assertRaisesRegex(SystemExit, "has not arrived"):
            carry_on.go(self.root / "next", self.root / "later", [])

    def test_a_session_ends_with_falling_learning_rates(self):
        """The end is fixed once, when the time left is that of the final clips."""
        end = lambda seconds, seen=1_000, last=400_000, paces=(0.5,) * 5: train.session_end(seen, last, seconds, list(paces), 16_000, 8)
        self.assertEqual(end(36_000), 400_000)  # ten hours: too early to say
        self.assertEqual(end(8_400), 1_000 + 15_960)  # 16,800 clips of time, a twentieth to spare
        self.assertEqual(end(8_401, seen=1_004), 16_960)  # whole optimizer steps
        self.assertEqual(end(8_400, last=10_000), 10_000)  # the run ends before the session
        self.assertEqual(end(0), 1_000)
        self.assertEqual(end(8_400, paces=[0.5] * 4), 400_000)  # the speed is not known yet
        self.assertEqual(end(36_000, paces=[9.0, 0.5, 0.5, 0.5, 0.5]), 400_000)  # the first line holds the start of the loader
        self.assertEqual(end(36_000, paces=[0.5] * 9 + [9.0]), 400_000)  # one pause of an hour
        self.assertEqual(end(36_000, paces=[0.5] * 9 + [2.5] * 5), 1_000 + 13_680)  # a GPU that stays slow
        with self.assertRaisesRegex(SystemExit, "needs --final-clips and --max-hours"):
            self.train(self.root / "run", 40, "--finish-in-session", "--final-clips", "8")
        asked, one_session = [], ("--finish-in-session", "--final-clips", "16", "--max-hours", "1")
        with mock.patch.object(train, "session_end", lambda seen, last, *a: asked.append((seen, last, *a[2:])) or 12):
            (self.root / "run").mkdir()
            (self.root / "run" / "STOP").touch()  # cut after the first step
            self.assertEqual(self.train(self.root / "run", 40, *one_session)[-1]["clip"], 4)
            (self.root / "run" / "STOP").unlink()
            log = self.train(self.root / "run", 40, *one_session)  # goes on to the same end
        self.assertEqual(asked, [(4, 40, 16, 4)])  # once
        self.assertEqual([r["ends_at"] for r in log if "ends_at" in r], [12])
        self.assertEqual([r["lr_scale"] for r in log if "lr_scale" in r], [1.0, 0.325])  # 4 of 16 clips left after the second step
        self.assertEqual((log[-1]["done"], log[-1]["clip"]), (True, 12))
        self.assertTrue((self.root / "run" / "adapter_0000012.pt").exists())
        with self.assertRaisesRegex(SystemExit, "has ended as planned at clip 12"):  # the notebook was started once more
            self.train(self.root / "run", 40, *one_session)

    def test_a_reader_of_the_old_file_does_not_stop_the_training(self):
        path, tries = self.root / "state.pt", []
        replace = Path.replace

        def busy(tmp, dst):
            tries.append(dst)
            if len(tries) < 3:
                raise PermissionError("in use")
            return replace(tmp, dst)
        with mock.patch.object(Path, "replace", busy), mock.patch.object(train.time, "sleep"):
            train.write(path, {"a": 1})
        self.assertEqual((len(tries), torch.load(path)), (3, {"a": 1}))

    def test_the_colab_notebook_knows_the_options(self):
        """A session costs units and an hour of preparation before its first training step."""
        cells = json.loads((Path(__file__).parents[1] / "colab" / "train_cosmos3_nano.ipynb").read_text(encoding="utf-8"))["cells"]
        text = "".join("".join(c["source"]) + "\n" for c in cells if c["cell_type"] == "code")
        for cell in (c for c in cells if c["cell_type"] == "code"):  # shell and magic lines aside, every cell is valid Python
            compile(re.sub(r"(?m)^( *)!.*$", r"\1pass", "".join(cell["source"])), "cell", "exec")
        lines = [line for line in text.splitlines() if "wmgen.c3.train" in line or "python -m $PROGRAM" in line]
        self.assertEqual(len(lines), 2)
        used = {w.strip("\"'") for line in (*lines, *re.findall(r"END = .*", text)) for w in line.split() if w.startswith(("--", "'--"))}
        self.assertLessEqual({"--shared", "--mirror", "--out", "--samples", "--max-hours", "--finish-in-session"}, used)
        self.assertLessEqual(used - {"--shared"}, {o for a in train.parser()._actions for o in a.option_strings})

    def test_a_new_training_in_the_notebook_has_the_settings_of_n1(self):
        cells = json.loads((Path(__file__).parents[1] / "colab" / "train_cosmos3_nano.ipynb").read_text(encoding="utf-8"))["cells"]
        text = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
        first = int(re.search(r"(?m)^FIRST_CLIP = (\d+)", text)[1])
        names = {"STARTED": False, "RUN": "/drive/n2", "HEIGHT": 256, "WIDTH": 320, "FIRST_CLIP": first, "DECIDED": n1.DECIDED}
        exec("\n".join(re.findall(r"(?m)^(?:RECIPE|PROGRAM) = .*$", text)), names)
        module, *flags = shlex.split(names["PROGRAM"])
        got = train.parser().parse_args([*flags, "--out", "x", "--batch", "8", "--accum", "1"])
        want = train.parser().parse_args(["--out", "x", *n1.DECIDED["flags"], *n1.DECIDED["input"], "--size", "256", "320"])
        self.assertEqual((module, got.first_sample, got.batch * got.accum), ("wmgen.c3.train", n1.TOTAL, want.batch * want.accum))
        self.assertEqual({k: getattr(got, k) for k in train.RECIPE}, {k: getattr(want, k) for k in train.RECIPE})
        self.assertTrue(got.fix_wrist and got.skip_frozen)
        names["STARTED"] = True
        exec("\n".join(re.findall(r"(?m)^PROGRAM = .*$", text)), names)
        self.assertEqual(shlex.split(names["PROGRAM"]), ["wmgen.c3.carry_on", "go", "--shared", "/drive/n2"])

    def test_the_notebook_looks_at_the_state_before_the_long_preparation(self):
        cells = json.loads((Path(__file__).parents[1] / "colab" / "train_cosmos3_nano.ipynb").read_text(encoding="utf-8"))["cells"]
        part = next(re.search(r"(?ms)^def saved.*?(?=^free =)", s)[0] for s in map("".join, (c["source"] for c in cells)) if "def saved(" in s)

        def look(**settings) -> dict:
            names = {"json": json, "os": os, "Path": Path, "RUN": str(self.root), "START_NEW": False, "ONE_SESSION": True, "TARGET_CLIPS": 336_000, **settings}
            with mock.patch("builtins.print"):
                exec(part, names)
            return names

        def state(slot: str, seen: int, size: int) -> None:
            (self.root / f"{slot}.pt").write_bytes(b"abc")
            (self.root / f"{slot}.json").write_text(json.dumps({"seen": seen, "bytes": size}), encoding="utf-8")

        with self.assertRaisesRegex(AssertionError, "다 올라온 학습 상태가 없습니다"):
            look()
        self.assertFalse(look(START_NEW=True)["STARTED"])
        state("resume_a", 72_000, 4)  # the upload is not complete
        with self.assertRaisesRegex(AssertionError, "다 올라온 학습 상태가 없습니다"):
            look()
        state("resume_b", 64_000, 3)
        self.assertEqual((look()["SEEN"], look()["GOAL"]), (64_000, 336_000))
        (self.root / "log.jsonl").write_text('{"clip": 1}\n{"ends_at": 200000, "clip": 184000}\n', encoding="utf-8")
        self.assertEqual((look()["GOAL"], look(ONE_SESSION=False, TARGET_CLIPS=128_000)["GOAL"]), (200_000, 128_000))
        state("resume_a", 200_000, 3)
        with self.assertRaisesRegex(AssertionError, "할 일이 없습니다"):
            look()
        (self.root / "config.json").write_text('{"motion_loss": 0.1}', encoding="utf-8")
        with self.assertRaisesRegex(AssertionError, "motion_reader.pt 가 없습니다"):
            look()
        (self.root / "motion_reader.pt").touch()
        self.assertEqual(look(TARGET_CLIPS=270_000, ONE_SESSION=False)["SEEN"], 200_000)

    def test_recipe_flags(self):
        saved = vars(train.parser().parse_args(["--out", "x", *n1.ARMS["a"], *n1.DECIDED["input"], "--size", "480", "640", "--motion-loss", "0.5"]))
        again = vars(train.parser().parse_args(["--out", "y", *carry_on.recipe_flags(json.loads(json.dumps(saved, default=str)))]))
        self.assertEqual({k: again[k] for k in train.RECIPE}, {k: saved[k] for k in train.RECIPE})
        old = {k: v for k, v in saved.items() if k not in ("fix_mirrored", "fix_wrist", "skip_frozen", "action_input", "view")}  # from before these options
        self.assertEqual(train.changed_settings(old, {**vars(train.parser().parse_args(["--out", "y", *carry_on.recipe_flags(old)])),
                                                      "batch": saved["batch"], "accum": saved["accum"]}), {})

    def test_latent_log_and_joint_actions(self):
        """The latents kept on the side do not change the training; joint training continues a plain adapter."""
        plain, kept, folder = self.root / "plain", self.root / "kept", self.root / "latents"
        self.train(plain, 8)
        with mock.patch.object(train.LatentLog.__init__, "__defaults__", (4,)):
            self.train(kept, 8, "--save-latents", str(folder))
        a, b = (torch.load(d / "adapter_0000008.pt", weights_only=False)["ema"] for d in (plain, kept))
        self.assertTrue(all(torch.equal(a[n], b[n]) for n in a))
        files = sorted(folder.glob("*.pt"))
        self.assertEqual([f.name for f in files], ["clips_0000000_0000003.pt", "clips_0000004_0000007.pt"])
        saved = torch.load(files[1], weights_only=True)
        self.assertEqual((saved["clip"].tolist(), tuple(saved["latents"].shape), tuple(saved["actions"].shape)),
                         ([4, 5, 6, 7], (4, 48, 5, H // 16, W // 16), (4, 16, 6)))

        log = self.train(self.root / "joint", 8, "--joint-prob", "0.5", "--init-adapter", str(plain / "adapter_0000008.pt"),
                         "--final-clips", "8")
        self.assertEqual([r["lr_scale"] for r in log if "lr_scale" in r], [0.55, 0.1])
        self.assertTrue(any(r.get("action", 0) > 0 for r in log))
        state = torch.load(self.root / "joint" / "adapter_0000008.pt", weights_only=False)["ema"]
        self.assertGreater(float(state["act_out.weight"].abs().max()), 0)
        self.generate(self.root / "joint" / "adapter_0000008.pt", clips=8)

        higher = self.root / "higher"
        self.train(higher, 8, "--lr", "1e-1")
        same, other = (compare_runs.compare([plain, run], 0, 8)[1] for run in (kept, higher))
        self.assertEqual((same["clips"], same["minus_first"], same["se"]), (8, 0.0, 0.0))
        self.assertNotEqual(other["minus_first"], 0.0)
        self.assertEqual(compare_runs.last_validation(plain)["clip"], 8)

    def test_encoding_ahead_and_a_reader_from_it(self):
        """The latents written ahead are the ones a training would write; a reader learns from them, also from a pool."""
        out, folder, ahead = self.root / "run", self.root / "latents", self.root / "ahead"
        self.train(out, 8, "--save-latents", str(folder), "--val-every", "0")

        def call(module, *args):
            with mock.patch.object(sys, "argv", [module.__name__, *map(str, args), "--device", "cpu"]):
                module.main()

        common = ["--snapshot", self.root / "snap", "--train-root", self.root / "data", "--size", H, W, "--workers", 0]
        call(encode, *common, "--plan", out / "plan.npz", "--clips", 2, 8, "--out", ahead)
        call(encode, *common, "--plan", out / "plan.npz", "--clips", 0, 12, "--out", ahead)  # only what is missing
        self.assertEqual(sorted(p.name for p in ahead.glob("*.pt")), ["clips_0000000_0000011.pt", "clips_0000002_0000007.pt"])
        a, b = (train.SavedLatents(d).get(torch.arange(8)) for d in (folder, ahead))
        self.assertLess(float((a - b).abs().max()), 1e-2)
        call(encode, *common, "--windows", self.root / "windows.csv", "--out", self.root / "holdout.pt")
        with mock.patch.object(reader, "load_action_stats", lambda: (np.zeros(6, np.float32), np.ones(6, np.float32))):
            for pool in (0, 4):
                call(reader, "--latents", ahead, "--plan", out / "plan.npz", "--clips", 0, 10, "--val-latents", self.root / "holdout.pt",
                     "--steps", 3, "--batch", 4, "--width", 16, "--dim", 64, "--log-every", 2, "--pool", pool, "--loss", "even" if pool else "nll",
                     "--out", self.root / "r.pt")
            held = io.StringIO()
            with mock.patch.object(reader.cl, "frozen_clips", lambda plan: np.arange(len(plan["episode"])) < 7), contextlib.redirect_stdout(held):
                call(reader, "--latents", ahead, "--plan", out / "plan.npz", "--clips", 0, 10, "--val-latents", self.root / "holdout.pt",
                     "--steps", 1, "--batch", 2, "--width", 16, "--dim", 64, "--skip-frozen", "--out", self.root / "r2.pt")
            self.assertEqual(json.loads(held.getvalue().splitlines()[0])["train"], 3)  # clips 7, 8 and 9 of the ten
        net = reader.load(self.root / "r.pt", "cpu")
        self.assertEqual(net(b[:3].float(), torch.zeros(3))[0].shape, (3, 16, 6))

    def test_motion_loss_and_saved_latents(self):
        """A motion reader adds to the loss, judges the validation and steers the sampler; saved clips are read back."""
        torch.manual_seed(5)
        net = reader.Reader(48, width=16, dim=64, blocks=1, layers=1, grid=(1, 2))
        with torch.no_grad():
            net.head[1].weight.normal_(0, 0.1)
        torch.save({"ema": net.state_dict(), "config": net.config}, self.root / "reader.pt")
        plain, again, moved, folder = (self.root / d for d in ("plain", "again", "moved", "latents"))
        self.train(plain, 8, "--save-latents", str(folder))
        with mock.patch.object(train.cl.wdata, "decode_frames", side_effect=AssertionError("no video needed")):
            self.train(again, 8, "--read-latents", str(folder), "--save-latents", str(folder), "--val-every", "0")
        self.assertEqual(len(list(folder.glob("*.pt"))), 1)  # nothing is written twice
        stored, k = train.SavedLatents(folder), torch.arange(4)
        there = torch.load(next(folder.glob("*.pt")), weights_only=True)["actions"]
        self.assertTrue(torch.equal(stored.get(k, there[:4]), stored.get(k)))
        with self.assertRaisesRegex(SystemExit, "another order"):  # the same places of another order are other clips
            stored.get(k, there[1:5])
        self.assertLess(abs(compare_runs.compare([plain, again], 0, 8)[1]["minus_first"]), 1e-3)  # saved in half precision

        log = self.train(moved, 8, "--motion-reader", str(self.root / "reader.pt"), "--motion-loss", "0.5", "--val-reader",
                         str(self.root / "reader.pt"))
        self.assertTrue(all(r["motion"] > 0 for r in log if "loss" in r))
        val = [r["val"] for r in log if "val" in r][-1]
        self.assertGreater(val["act_motion_1.0"], 0)
        plain_errors = [val[f"act_{s}"] for s in (0.3, 0.6, 0.85, 1.0)]
        self.assertAlmostEqual(compare_runs.last_validation(moved)["act_mean"], float(np.mean(plain_errors)), 3)
        self.assertGreater(abs(compare_runs.compare([plain, moved], 0, 8)[1]["minus_first"]), 0)
        with self.assertRaisesRegex(SystemExit, "motion_loss"):
            self.train(plain, 12, "--motion-reader", str(self.root / "reader.pt"), "--motion-loss", "0.5")
        self.generate(moved / "adapter_0000008.pt", 8, "--reader", str(self.root / "reader.pt"), "--reader-weight", "0.1", "--samples", "2")
        rows = [json.loads(line) for line in (self.root / "a" / "reader_errors.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([len(r["errors"]) for r in rows], [2, 2, 2])

    def test_released_action_input(self):
        """Training and sampling from the release's own projection of the gripper motion, and the test without training."""
        out, folder, name = self.root / "run", self.root / "latents", "pose:bridge_orig_lerobot:scaled:-90"
        self.train(out, 8, "--action-input", name, "--save-latents", str(folder), "--lr", "0", "--small-lr", "0", "--action-lr", "0")
        ema = torch.load(out / "adapter_0000008.pt", weights_only=False)["ema"]
        weight, bias = pose.released_projection(weights.Reader(self.root / "snap" / "transformer"), "bridge_orig_lerobot")
        torch.testing.assert_close(ema["act_in.weight"].float(), torch.cat([weight, torch.zeros(64, 18)], dim=1), atol=1e-3, rtol=0)
        torch.testing.assert_close(ema["act_in.bias"].float(), bias, atol=1e-3, rtol=0)
        with self.assertRaisesRegex(SystemExit, "action_input"):
            self.train(out, 12, "--action-input", "joints", "--lr", "0", "--small-lr", "0", "--action-lr", "0")
        self.generate(out / "adapter_0000008.pt", 8, "--abs-mode", "rel")
        self.assertEqual(json.loads((self.root / "a" / "gen_stats.json").read_text())["action_input"], name)
        trained = {p.stem: read_mp4(p) for p in sorted((self.root / "a" / "videos").glob("*.mp4"))}
        for d in ("holdout", "a", "b"):
            shutil.rmtree(self.root / d)
        self.generate(None, 0, "--action-input", name, "--abs-mode", "rel", "--size", str(H), str(W))  # nothing was learned at rate 0
        for k, video in trained.items():
            self.assertLess(float(np.abs(video.astype(int) - read_mp4(self.root / "a" / "videos" / f"{k}.mp4")).mean()), 1.0)

        hidden = self.root / "hidden"  # hiding the ten numbers in half of the clips changes nothing else
        self.train(hidden, 8, "--action-input", name, "--pose-dropout", "0.5", "--lr", "0", "--small-lr", "0", "--action-lr", "0")
        errors = [compare_runs.load(d) for d in (out, hidden)]
        self.assertTrue((errors[0].sigma == errors[1].sigma).all())
        same = (errors[0].error - errors[1].error).abs() < 1e-4
        self.assertTrue(0 < same.sum() < len(same))

        argv = ["zeroshot", "--snapshot", str(self.root / "snap"), "--latents", str(folder), "--plan", str(out / "plan.npz"),
                "--out", str(self.root / "zero"), "--clips", "4", "--batch", "3", "--sigmas", "1.0", "0.5", "--device", "cpu"]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(zeroshot, "SIZE", (H, W)):
            zeroshot.main()
        table = pd.read_csv(self.root / "zero" / "summary.csv").set_index(["part", "way"])
        self.assertEqual(len(table), 2 * len(zeroshot.WAYS))
        self.assertEqual(table.loc[("all", "none"), "minus_none_%"], 0)
        self.assertNotEqual(table.loc[("all", "bridge"), "minus_none_%"], 0)
        choice = json.loads((self.root / "zero" / "choice.json").read_text(encoding="utf-8"))
        self.assertEqual(bool(choice["flags"]), choice["understood"])

    def test_robots_that_count_backwards_and_the_check_on_fresh_clips(self):
        """Turned robots are read like the others, in training and in the check, which compares two runs on unseen clips."""
        name, still = "pose:bridge_orig_lerobot:scaled:-90", ("--lr", "0", "--small-lr", "0", "--action-lr", "0")
        runs = {k: self.root / k for k in ("joints", "recorded", "turned", "again", "wrist", "wrist_again")}
        self.train(runs["joints"], 8, *still)
        self.train(runs["recorded"], 8, "--action-input", name, *still)
        with mock.patch.object(pose, "MIRRORED", frozenset({"u/d0"})):  # the dataset of every clip in this plan
            self.train(runs["turned"], 8, "--action-input", name, "--fix-mirrored", *still, "--save-latents", str(self.root / "raw"))
            flip = mirrored.turn_round
            with mock.patch.object(train.cl.wdata, "read_actions", lambda p, read=train.cl.wdata.read_actions: flip(read(p))):
                self.train(runs["again"], 8, "--action-input", name, "--fix-mirrored", *still)  # turned twice: as recorded
        change = lambda a, b: compare_runs.compare([runs[a], runs[b]], 0, 8)[1]
        self.assertGreater(change("recorded", "turned")["se"], 1e-4)
        self.assertLess(abs(change("recorded", "again")["minus_first"]), 1e-4)
        with mock.patch.object(pose, "load_table", lambda: {"u/d0": (-1, 50.0)}):  # the same for the wrist roll
            self.train(runs["wrist"], 8, "--action-input", name, "--fix-wrist", *still)
            straight = lambda a: np.concatenate([a[..., :4], 50 - a[..., 4:5], a[..., 5:]], axis=-1).astype(a.dtype)
            with mock.patch.object(train.cl.wdata, "read_actions", lambda p, read=train.cl.wdata.read_actions: straight(read(p))):
                self.train(runs["wrist_again"], 8, "--action-input", name, "--fix-wrist", *still)
        self.assertGreater(change("recorded", "wrist")["se"], 1e-5)
        self.assertLess(abs(change("recorded", "wrist_again")["minus_first"]), 1e-5)
        saved = torch.load(next((self.root / "raw").glob("*.pt")), weights_only=True)
        plan = np.load(runs["turned"] / "plan.npz")
        raw = train.cl.wdata.read_actions(self.root / "data" / str(plan["parquet"][plan["episode"][0]]))
        np.testing.assert_allclose(saved["actions"][0].numpy(), raw[plan["start"][0] :][:16], rtol=1e-5)  # kept as recorded

        check = self.root / "check"
        with mock.patch.object(follow, "fresh_clips", lambda data, trained, first, pool, count: list(range(first, first + count))), \
                mock.patch.object(pose, "MIRRORED", frozenset({"u/d0"})):
            for k, more in (("joints", ()), ("turned", ("--against", "joints"))):
                argv = ["follow", "--adapter", str(runs[k] / "adapter_0000008.pt"), "--plan", str(runs["joints"] / "plan.npz"),
                        "--out", str(check), "--snapshot", str(self.root / "snap"), "--train-root", str(self.root / "data"),
                        "--first", "10", "--clips", "6", "--batch", "4", "--device", "cpu", *more]
                self.assertFalse((check / "verdict.json").exists())
                with mock.patch.object(sys, "argv", argv):
                    follow.main()
        got = json.loads((check / "verdict.json").read_text(encoding="utf-8"))
        self.assertEqual((got["runs"], got["clips"], got["moving"]["backwards"]), (["joints", "turned"], 6, 6))
        rows = pd.read_csv(check / "errors_joints.csv")
        self.assertEqual((len(rows), rows["clip"].min()), (3 * 3 * 6, 10))
        wide = rows.pivot_table(index="clip", columns="motion", values="moving")
        self.assertLess(float((wide["own"] - wide["none"]).abs().max()), 1e-6)  # its projection is still zero
        wide = pd.read_csv(check / "errors_turned.csv").pivot_table(index="clip", columns="motion", values="moving")
        self.assertGreater(float((wide["own"] - wide["reversed"]).abs().max()), 1e-5)

    def test_frozen_videos_do_not_count(self):
        runs = {k: self.root / k for k in ("plain", "none", "all")}
        self.train(runs["plain"], 8)
        for name, share in (("none", np.zeros), ("all", np.ones)):
            with mock.patch.object(train.cl, "frozen_clips", lambda plan: share(len(plan["episode"]), bool)):
                self.train(runs[name], 8, "--skip-frozen")
        plain, none, still = (torch.load(d / "adapter_0000008.pt", weights_only=False)["ema"] for d in runs.values())
        self.assertTrue(all(torch.equal(plain[n], none[n]) for n in plain))
        self.assertGreater(max(float(plain[n].abs().max()) for n in plain if n.startswith("lora.b.")), 0)
        self.assertEqual(max(float(still[n].abs().max()) for n in still if n.startswith("lora.b.")), 0)
        plan = {"video": np.array(["x.mp4", json.loads(train.cl.FROZEN_PATH.read_text(encoding="utf-8"))["videos"][3]]), "episode": np.array([0, 1, 1, 0])}
        self.assertEqual(train.cl.frozen_clips(plan).tolist(), [False, True, True, False])

    def test_average_of_two_trainings(self):
        """Side by side the LoRA pairs give exactly the mean of what both runs add; the comparison takes any list of windows."""
        runs = {k: self.root / k for k in ("n1", "n2", "other")}
        self.train(runs["n1"], 8)
        self.train(runs["n2"], 16, "--first-sample", "8", "--seed", "1")
        self.train(runs["other"], 8, "--shift", "3")
        files = [runs["n1"] / "adapter_0000008.pt", runs["n2"] / "adapter_0000016.pt"]
        out = self.root / "n12" / "adapter_0000008.pt"
        with mock.patch.object(sys, "argv", ["average", "--adapters", *map(str, files), "--out", str(out)]):
            average.main()
        one, two, mean = (torch.load(f, weights_only=False) for f in (*files, out))
        self.assertEqual((mean["args"]["rank"], mean["args"]["average_of_clips"], mean["seen"]), (8, [8, 16], 16))
        for name in (n for n in one["ema"] if n.startswith("lora.a.")):
            other = name.replace("lora.a.", "lora.b.")
            a, b, c = ((s["ema"][other].float() @ s["ema"][name].float()) for s in (one, two, mean))
            self.assertGreater(float((a - b).abs().max()), 1e-4)
            torch.testing.assert_close(c, (a + b) / 2, atol=1e-6, rtol=1e-3)
        torch.testing.assert_close(mean["ema"]["act_in.weight"], (one["ema"]["act_in.weight"] + two["ema"]["act_in.weight"]) / 2)
        with self.assertRaisesRegex(ValueError, "different models: {'shift'"):
            average.average([one, torch.load(runs["other"] / "adapter_0000008.pt", weights_only=False)])
        before = {**one, "args": {k: v for k, v in one["args"].items() if k != "rough"}}  # N1 started before this option existed
        self.assertEqual(average.average([before, two])["seen"], 16)
        with self.assertRaisesRegex(ValueError, "different models: {'rough'"):
            average.average([before, {**two, "args": {**two["args"], "rough": True}}])

        check = self.root / "check"
        for adapter, more in ((out, ()), (files[1], ("--against", "n12"))):
            argv = ["follow", "--adapter", str(adapter), "--windows", str(self.root / "windows.csv"), "--out", str(check), "--batch", "2",
                    "--snapshot", str(self.root / "snap"), "--train-root", str(self.root / "data"), "--device", "cpu", *more]
            with mock.patch.object(sys, "argv", argv):
                follow.main()
        got = json.loads((check / "verdict.json").read_text(encoding="utf-8"))
        self.assertEqual((got["runs"], got["clips"], got["moving"]["backwards"]), (["n12", "n2"], 2, 0))
        self.assertNotEqual(got["all"]["difference"][0], 0)
        self.generate(out, clips=16)

    def test_fresh_clips_come_from_unseen_episodes(self):
        """Moving clips only, none from an episode of the trained part, and every dataset once before any comes twice."""
        n = 60
        plan = {"start": np.zeros(n, np.int32), "episode": np.r_[np.arange(20) % 8, 5 + np.arange(40) % 15].astype(np.int32),
                "dataset": np.r_[np.zeros(20, np.int32), np.arange(40) % 15 % 4]}

        class Data(list):
            without_video: set = set()
            __len__ = lambda self: n
            __getitem__ = lambda self, i: (None, torch.arange(16.0)[:, None].expand(16, 6) * (9.0 if i % 3 else 0.0), i)

        data = Data()
        data.plan = plan
        ids = follow.fresh_clips(data, 20, 20, 40, 10)
        self.assertEqual((len(ids), len(set(ids))), (10, 10))
        self.assertTrue(all(i >= 20 and i % 3 and plan["episode"][i] >= 8 for i in ids), ids)
        self.assertEqual(set(plan["dataset"][ids[:4]].tolist()), {0, 1, 2, 3})
        self.assertEqual(data.without_video, set())

    def test_verdict_on_fresh_clips(self):
        """The second run replaces the first only if it is clearly better where the arm moves and not worse overall."""
        rng = np.random.default_rng(0)
        base = rng.uniform(0.2, 0.6, 40)

        def rows(moving: float, whole: float) -> pd.DataFrame:
            return pd.DataFrame([{"run": r, "motion": m, "sigma": s, "clip": c, "backwards": c < 3, "moving": base[c] + (r == "b") * moving + rng.normal(0, 0.01),
                                  "all": base[c] + (r == "b") * whole + rng.normal(0, 0.01)}
                                 for r in "ab" for m in follow.MOTIONS for s in (1.0, 0.7) for c in range(40)])

        for moving, whole, want in ((-0.02, 0, True), (-0.02, -0.02, True), (0, 0, False), (0.02, 0, False), (-0.02, 0.02, False)):
            got = follow.verdict(rows(moving, whole))
            self.assertEqual(got["replaces"], want, (moving, whole))
            self.assertEqual(got["moving"]["backwards"], 3)
            self.assertAlmostEqual(got["moving"]["difference_without_backwards"][0], moving, delta=0.01)

    def test_choice_of_the_action_format(self):
        """The way with the lowest error wins, but only if it is clearly better than no, no real, and a wrong motion."""
        rng = np.random.default_rng(0)
        base = rng.uniform(0.2, 0.6, 30)

        def rows(**shift: float) -> pd.DataFrame:
            return pd.DataFrame([{"way": w.replace("_", " "), "sigma": s, "clip": c, "all": 0.0, "moving": base[c] + d + rng.normal(0, 0.004)}
                                 for w, d in shift.items() for c in range(30) for s in (1.0, 0.7)])

        got = zeroshot.choose(rows(none=0, still=0, reversed=0.01, bridge=-0.02, droid_raw=-0.01, bridge_ego=-0.03))
        self.assertIn("none ego", zeroshot.choose(rows(none=0, still=0, reversed=0.01, bridge_ego=-0.03, none_ego=-0.02))["against"])
        self.assertEqual((got["way"], got["flags"]), ("bridge ego", ["--action-input", "pose:bridge_orig_lerobot:scaled:-90", "--view", "ego_view"]))
        self.assertEqual(zeroshot.choose(rows(none=0, still=-0.02, reversed=0.01, bridge=-0.02))["flags"], [])

    def test_n1_plan(self):
        """Three short runs, the registered choice, and the chosen one continued; a second start only finishes what is left."""
        calls = []

        def call(args: list[str], module: str = "wmgen.c3.train") -> int:
            calls.append(args)
            if module == "wmgen.c3.probe":
                self.assertTrue(Path(args[1]).exists())
                return 1  # a failed look does not stop the training
            if module == "wmgen.c3.follow":
                check, name = Path(args[args.index("--out") + 1]), Path(args[args.index("--adapter") + 1]).parent.name
                check.mkdir(exist_ok=True)
                (check / f"errors_{name}.csv").write_text("", encoding="utf-8")
                if "--against" in args:
                    seen = {"replaces": check.parent.name != "n4", "moving": {"difference": [higher, 0.001]}}
                    (check / "verdict.json").write_text(json.dumps(seen), encoding="utf-8")
                return 0
            tiny = ["--snapshot", str(self.root / "snap"), "--train-root", str(self.root / "data"), "--rank", "4", "--workers", "0",
                    "--val-clips", "2", "--device", "cpu"]
            with mock.patch.object(sys, "argv", ["train", *args, *tiny]):
                try:
                    train.main()
                except SystemExit:
                    return 1
            return 0

        out, higher = self.root / "runs" / "n1", 0.0021
        folders = lambda some: [Path(a[a.index("--out") + 1]).name for a in some]
        argv = ["n1", "--out", str(out), "--size", str(H), str(W), "--latents", str(self.root / "latents")]
        vals = {"n1_a": 0.5, "n1_b": 0.4, "n1_c": 0.45}
        with (mock.patch.multiple(n1, call=call, COMPARED=(8, 16), CHECK=24, TOTAL=32, FINAL=8), mock.patch.object(sys, "argv", argv),
              mock.patch.object(n1, "compare", lambda runs, *_: [{}, {"minus_first": -1.0, "se": 0.1}]),
              mock.patch.object(n1, "last_validation", lambda run: {"act_mean": vals.get(run.name) or next(val)})):
            val = iter([0.45, 0.45])  # no better at the check than in the short run
            with self.assertRaisesRegex(SystemExit, "clearly worse"):  # and the 96 windows say worse
                n1.main()
            looked = ["n1_a", "n1_b", "n1_c", "n1", "n1_b_again", "n1_b_again"]
            self.assertEqual(folders(calls), looked)
            self.assertEqual([Path(a[1]).parent.name for a in calls[4:6]], ["n1_b", "n1"])
            self.assertEqual(calls[5][2:4], ["--windows", str(n1.WINDOWS)])
            self.assertTrue(n1.WINDOWS.exists())
            higher = 0.0019  # not clearly worse: the run goes on
            shutil.rmtree(out.parent / "n1_b_again")
            n1.main()
            self.assertEqual(folders(calls), [*looked, "n1_b_again", "n1_b_again", "n1"])
            choice = json.loads((out.parent / "n1_choice.json").read_text(encoding="utf-8"))
            self.assertEqual([s.get("against") for s in choice["steps"]], ["n1_a", "n1_b", None, None])
            self.assertEqual((choice["chosen"], choice["checked"]), ("b", "b"))
            state = train.torch.load(out / "adapter_0000032.pt", weights_only=False)
            self.assertEqual((state["seen"], state["args"]["lr"], state["args"]["final_clips"]), (32, 2e-4, 8))
            log = [json.loads(line) for line in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r["from_clip"] for r in log if "from_clip" in r], [0, 16, 24])
            self.assertEqual(sorted(int(f.name[6:13]) for f in (self.root / "latents").glob("*.pt")), [0, 16, 24])
            n1.main()
            self.assertEqual(len(calls), 9)

            # the release's own action format gets one more short run and is continued if it wins (n3) or not (n4)
            for name in ("n3", "n4"):
                out, start = self.root / name / "n1", len(calls)
                vals.update({"n1_c": 0.45, "n1_pb": 0.3})
                val = iter([0.1])
                look = ["--look", str(self.root / name / "look")] if name == "n3" else []
                with mock.patch.object(sys, "argv", ["n1", "--out", str(out), *argv[3:6], "--released", *look]):
                    n1.main()
                    if not look:
                        n1.main()
                self.assertEqual(folders(calls[start:]),
                                 ["n1_a", "n1_b", "n1_c", "n1_pb", "n1_pb_check", "n1_pb_check", "n1", *(["look"] if look else []), "n1"])
                if look:
                    self.assertEqual(calls[start + 7][:2], ["--adapter", str(out / "adapter_0000024.pt")])
                self.assertEqual([Path(a[1]).parent.name for a in calls[start + 4 : start + 6]], ["n1_b", "n1_pb"])
                self.assertEqual(calls[start + 5][-2:], ["--against", "n1_b"])
                self.assertEqual(json.loads((out.parent / "n1_choice.json").read_text(encoding="utf-8"))["input"],
                                 n1.RELEASED if name == "n3" else [])
                state = train.torch.load(out / "adapter_0000032.pt", weights_only=False)["args"]
                self.assertEqual([state[k] for k in ("action_input", "view", "pose_dropout", "fix_mirrored")],
                                 [n1.RELEASED[1], "ego_view", 0.0, True] if name == "n3" else ["joints", "third_person_view", 0.0, False])

            # the validation says no and the 96 other windows do not say that it is worse: it goes on (n6)
            out, start = self.root / "n6" / "n1", len(calls)
            val = iter([0.35])
            with mock.patch.object(sys, "argv", ["n1", "--out", str(out), *argv[3:6], "--released"]):
                n1.main()
            self.assertEqual(folders(calls[start + 6 :]), ["n1", "n1_pb_again", "n1_pb_again", "n1"])
            note = json.loads((out.parent / "n1_choice.json").read_text(encoding="utf-8"))
            self.assertEqual((note["checked"], note["input"], note["steps"][-1]["again"]["moving"]), ("b", n1.RELEASED, {"difference": [higher, 0.001]}))

            # what the comparisons have chosen is taken as it is, with the wrist corrected as well: no other run is started (n7)
            out, start = self.root / "n7" / "n1w", len(calls)
            out.parent.mkdir()
            vals["n1w_pa"], val = 0.3, iter([0.1])
            with mock.patch.object(sys, "argv", ["n1", "--out", str(out), *argv[3:], "--decided"]):
                n1.main()
                n1.main()
            self.assertEqual(folders(calls[start:]), ["n1w_pa", "n1w", "n1w"])
            state = train.torch.load(out / "adapter_0000032.pt", weights_only=False)["args"]
            self.assertEqual([state[k] for k in ("action_input", "view", "fix_mirrored", "fix_wrist", "skip_frozen", "lr", "final_clips")],
                             [n1.RELEASED[1], "ego_view", True, True, True, 1e-4, 8])

            # a setting whose gradients are not finite is left out, any other failure stops the job
            row = {"failed": "gradient is not finite"}
            broken = out.parent / "n2_b"
            broken.mkdir()
            (broken / "log.jsonl").write_text(json.dumps(row), encoding="utf-8")
            self.assertFalse(n1.train(broken, 16, []))
            for code in (1, 0):  # 0: a STOP file ended it early
                with mock.patch.object(n1, "call", lambda args, code=code: code), self.assertRaises(SystemExit):
                    n1.train(out.parent / "n3_a", 16, [])

    def test_n1_rule(self):
        """b replaces a only if both the paired training error and the validation error are clearly lower."""
        rng = np.random.default_rng(0)
        base, sigma = rng.uniform(0.05, 0.5, 40), rng.uniform(0.1, 1, 40)

        def save(name: str, shift: float, val: float) -> Path:
            folder = self.root / name
            folder.mkdir()
            noise = rng.normal(0, 0.002, 40)
            (folder / "clip_errors.csv").write_text("".join(f"{i},{s:.4f},{e + shift + z:.5f}\n" for i, (s, e, z) in
                                                            enumerate(zip(sigma, base, noise))), encoding="utf-8")
            (folder / "log.jsonl").write_text(json.dumps({"clip": 40, "val": {"act_0.3": val, "act_1.0": val, "act_skill": 9}}),
                                              encoding="utf-8")
            return folder

        with mock.patch.object(n1, "COMPARED", (20, 40)):
            a = save("a", 0, 0.3)
            for name, shift, val, want in (("lower", -0.01, 0.29, True), ("worse_val", -0.01, 0.31, False), ("same", 0, 0.29, False)):
                self.assertEqual(n1.replaces(a, save(name, shift, val))[0], want, name)

    def test_a_resumed_run_keeps_its_settings(self):
        out = self.root / "run"
        self.train(out, 8)
        with self.assertRaisesRegex(SystemExit, "other settings.*'ema': .0.999, 0.9.*"):
            self.train(out, 16, "--ema", "0.9")
        with self.assertRaisesRegex(SystemExit, "batch x accum"):
            self.train(out, 16, "--accum", "1")
        self.train(out, 12, "--batch", "4", "--accum", "1")  # another GPU: the same clips per optimizer step
        self.assertEqual(self.train(out, 16, "--ema", "0.9", "--change-settings")[-1]["clip"], 16)

    def test_choosing_among_samples(self):
        self.train(self.root / "run", 8)
        torch.save({"model": InverseDynamics(pretrained=False).state_dict()}, self.root / "idm.pt")
        every = self.root / "every"
        self.generate(self.root / "run" / "adapter_0000008.pt", 8, "--samples", "3", "--choose", "both", "--idm", str(self.root / "idm.pt"),
                      "--keep-all", str(every))
        rows = {r["id"]: r["errors"] for r in map(json.loads, (self.root / "b" / "both_errors.jsonl").read_text().splitlines())}
        for i in range(3):
            said = torch.load(every / f"sample_{i}.pt", weights_only=True)
            self.assertEqual((said["latents"].shape[:3], said["errors"].shape, said["idm"].shape), ((3, 48, 5), (3, len(choose.LEVELS), 2), (3,)))
            ranks = [sum(v[j] < v[k] for j in range(3) for v in (-said["evidence"], said["idm"])) for k in range(3)]
            self.assertEqual([int(e) for e in rows[f"sample_{i}"]], ranks)
            best = min(range(3), key=lambda k: (ranks[k], -said["evidence"][k]))
            self.assertTrue(np.array_equal(read_mp4(every / f"s{best}" / "videos" / f"sample_{i}.mp4"),
                                           read_mp4(self.root / "b" / "videos" / f"sample_{i}.mp4")))
        self.assertEqual(json.loads((self.root / "b" / "gen_stats.json").read_text())["choose"], "both")

    def generate(self, adapter: Path | None, clips: int = 20, *extra: str):
        root = self.root / "holdout"
        for d in ("images", "actions"):
            (root / d).mkdir(parents=True)
        rng = np.random.default_rng(1)
        images = {}
        for i in range(3):
            images[f"sample_{i}"] = np.kron(rng.integers(0, 256, (H // 8, W // 8, 3), np.uint8), np.ones((16, 16, 1), np.uint8))
            Image.fromarray(images[f"sample_{i}"]).save(root / "images" / f"sample_{i}.png")
            np.save(root / "actions" / f"sample_{i}.npy", np.cumsum(rng.normal(size=(16, 6)), axis=0))
        videos = {}
        for name, batch in (("a", "2"), ("b", "3")):
            argv = ["gen", "--snapshot", str(self.root / "snap"), *(["--adapter", str(adapter)] if adapter else []), "--eval-root", str(root),
                    "--out", str(self.root / name / "videos"), "--guidance", "3", "--steps", "4", "--batch", batch, "--device", "cpu", *extra]
            with mock.patch.object(sys, "argv", argv):
                gen.main()
            videos[name] = {p.stem: read_mp4(p) for p in sorted((self.root / name / "videos").glob("*.mp4"))}
        self.assertEqual(sorted(videos["a"]), sorted(images))
        for k, image in images.items():
            self.assertEqual(videos["a"][k].shape, (16, 2 * H, 2 * W, 3))
            self.assertLessEqual(int(np.abs(videos["a"][k][0].astype(int) - image).max()), 3)  # RGB to YUV and back
            self.assertLess(float(np.abs(videos["a"][k].astype(int) - videos["b"][k]).mean()), 1.0)  # batching changes nothing
        stats = json.loads((self.root / "a" / "gen_stats.json").read_text())
        self.assertEqual((stats["n"], stats["size"], stats["adapter_clips"]), (3, [H, W], clips))


if __name__ == "__main__":
    unittest.main()
