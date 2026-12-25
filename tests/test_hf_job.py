import json
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

from tools import hf_job
from wmgen.c3 import carry_on
from wmgen.c3 import train as c3_train
from wmgen.c3.n1 import DECIDED


class HfJob(unittest.TestCase):
    def test_only_the_training_data_is_packed(self):
        with tempfile.TemporaryDirectory() as d:
            archive, out = Path(d) / "open.zip", Path(d) / "train.tar"
            with zipfile.ZipFile(archive, "w") as z:
                for name in ("data/train/a/x.mp4", "data/train/so100_action_statistics.json", "data/eval/first.png",
                             "data/train_labels.csv", "submission_kit/checkpoints/action_extractor.ckpt"):
                    z.writestr(name, name)
                z.mkdir("data/train/empty")
            self.assertEqual(hf_job.pack(archive, out), 2)
            with tarfile.open(out) as t:
                self.assertEqual(t.getnames(), ["data/train/a/x.mp4", "data/train/so100_action_statistics.json"])
                self.assertEqual(t.extractfile("data/train/a/x.mp4").read(), b"data/train/a/x.mp4")

    def test_the_job_has_a_limit_and_carries_no_secret(self):
        base = ["start", "--bucket", "me/wm", "--commit", "abc1234"]
        cmd = hf_job.job(hf_job.parser().parse_args(base))
        self.assertEqual(cmd[cmd.index("--timeout") + 1], "215m")
        self.assertEqual(cmd[cmd.index("--flavor") + 1], "rtx-pro-6000")
        self.assertIn("git checkout -q abc1234", cmd[-1])
        self.assertFalse([c for c in cmd if "secret" in c or "TOKEN" in c])
        check = hf_job.job(hf_job.parser().parse_args([*base, "--check"]))
        self.assertEqual(check[check.index("--flavor") + 1], "cpu-basic")
        self.assertTrue(check[-1].endswith("--check"))
        inside = cmd[-1].split("tools.hf_job ")[1].split()  # what the job runs is what this file understands
        self.assertEqual(hf_job.parser().parse_args(inside).samples, 128_000)

    def test_a_new_training_is_the_registered_one(self):
        with tempfile.TemporaryDirectory() as d:
            base = ["train", "--shared", d, "--work", d]
            with self.assertRaises(SystemExit):  # paid hours must not go to a fresh start by mistake
                hf_job.training(hf_job.parser().parse_args(base), Path("data/train"), 16)
            module, *argv = hf_job.training(hf_job.parser().parse_args([*base, "--start-new"]), Path("data/train"), 16)
        self.assertEqual(module, "wmgen.c3.train")
        got = c3_train.parser().parse_args(argv)
        self.assertEqual((got.first_sample, got.samples, got.final_clips, got.batch * got.accum), (64_000, 128_000, 16_000, 8))
        self.assertEqual((got.fix_wrist, got.skip_frozen, got.fix_mirrored), (True, True, True))
        self.assertEqual(got.action_input, "pose:bridge_orig_lerobot:scaled:-90")
        self.assertEqual((got.lr, got.small_lr, got.action_lr, got.ema, got.warmup), (1e-4, 5e-5, 3e-4, 0.999, 50))
        self.assertTrue(got.finish_in_session)

    def test_a_state_in_the_bucket_is_carried_on(self):
        saved = vars(c3_train.parser().parse_args(["--out", "x", "--batch", "4", *DECIDED["flags"], *DECIDED["input"]]))
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "c3" / "n2"
            folder.mkdir(parents=True)
            (folder / "resume_a.pt").write_bytes(b"state")
            (folder / "config.json").write_text(json.dumps(saved, default=str), encoding="utf-8")
            a = hf_job.parser().parse_args(["train", "--shared", d, "--work", d])
            (folder / "resume_a.json").write_text(json.dumps({"seen": 64_000, "bytes": 4}), encoding="utf-8")
            with self.assertRaises(SystemExit):  # half of it has arrived
                hf_job.training(a, Path("data/train"), 16)
            (folder / "resume_a.json").write_text(json.dumps({"seen": 64_000, "bytes": 5}), encoding="utf-8")
            module, what, _, shared, *more = hf_job.training(a, Path("data/train"), 16)
            self.assertEqual((module, what, Path(shared)), ("wmgen.c3.carry_on", "go", folder))
            got = vars(c3_train.parser().parse_args(carry_on.go(Path(shared), Path(d) / "run", more)))
        self.assertEqual(c3_train.changed_settings(json.loads(json.dumps(saved, default=str)), got), {})
        self.assertEqual((got["samples"], got["final_clips"], got["batch"], got["accum"]), (128_000, 16_000, 8, 1))
        self.assertEqual(got["mirror"], folder)

    def test_a_state_is_written_twice_in_the_same_place(self):
        with tempfile.TemporaryDirectory() as d:
            hf_job.try_state(Path(d) / "c3" / "x", mib=4)
            self.assertEqual(list((Path(d) / "c3" / "x").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
