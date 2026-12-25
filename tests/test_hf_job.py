import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

from tools import hf_job
from wmgen.c3 import train as c3_train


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

    def test_the_training_is_the_registered_one(self):
        a = hf_job.parser().parse_args(["train", "--shared", "/shared"])
        got = c3_train.parser().parse_args(hf_job.training(a, Path("/work/data/data/train"), 16))
        self.assertEqual((got.first_sample, got.samples, got.final_clips, got.batch * got.accum), (64_000, 128_000, 16_000, 8))
        self.assertEqual((got.fix_wrist, got.skip_frozen, got.fix_mirrored), (True, True, True))
        self.assertEqual(got.action_input, "pose:bridge_orig_lerobot:scaled:-90")
        self.assertEqual((got.lr, got.small_lr, got.action_lr, got.ema, got.warmup), (1e-4, 5e-5, 3e-4, 0.999, 50))
        self.assertTrue(got.finish_in_session)

    def test_a_state_is_written_twice_in_the_same_place(self):
        with tempfile.TemporaryDirectory() as d:
            hf_job.try_state(Path(d) / "c3" / "x", mib=4)
            self.assertEqual(list((Path(d) / "c3" / "x").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
