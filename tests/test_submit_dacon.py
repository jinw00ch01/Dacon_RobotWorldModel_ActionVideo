import contextlib
import hashlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from tools import submit_dacon

TOKEN = "secret-token-value"


def write_csv(path: Path, samples: int = 216, header: str = "sample_id,feature_component,feature_json") -> str:
    long_field = '"[' + ",".join(["0.123456789"] * 15000) + ']"'  # longer than the csv module's default limit
    rows = [f"sample_{i:06d},{c},{long_field if (i, c) == (0, 'dino') else '[1.0]'}" for i in range(samples) for c in ("action", "dino", "video")]
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SubmitDaconTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.csv, self.log = self.dir / "submission.csv", self.dir / "log" / "sent.jsonl"
        self.token_file = self.dir / "token.txt"
        self.token_file.write_text(TOKEN.encode("utf-16-le").hex() + "\r\n", encoding="utf-8")
        self.calls = []
        self.api = types.ModuleType("dacon_submit_api.dacon_submit_api")
        self.api.post_submission_file = self.fake_post
        self.reply = {"isSubmitted": True, "detail": "Success"}
        package = types.ModuleType("dacon_submit_api")
        package.dacon_submit_api = self.api
        self.enterContext(mock.patch.dict(sys.modules, {"dacon_submit_api": package, "dacon_submit_api.dacon_submit_api": self.api}))
        self.enterContext(mock.patch.object(submit_dacon, "_unprotect", lambda blob: blob))

    def fake_post(self, *args):
        self.calls.append(args)
        print("uploading with", args[1])
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    def run_main(self, action: str, sha256: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = submit_dacon.main([action, "--csv", str(self.csv), "--sha256", sha256, "--memo", "sub8",
                                      "--token-file", str(self.token_file), "--log", str(self.log)])
        return code, out.getvalue()

    def test_submit_sends_verified_file_once_and_hides_token(self):
        sha = write_csv(self.csv)
        code, out = self.run_main("submit", sha.upper())
        self.assertEqual(code, 0)
        self.assertEqual(self.calls, [(str(self.csv), TOKEN, "236736", "JIN_W00_CH01", "sub8")])
        self.assertNotIn(TOKEN, out + self.log.read_text(encoding="utf-8"))
        self.assertTrue(json.loads(self.log.read_text(encoding="utf-8"))["submitted"])
        code, out = self.run_main("submit", sha)
        self.assertEqual((code, len(self.calls)), (1, 1))
        self.assertIn("already sent", out)

    def test_check_sends_nothing(self):
        code, out = self.run_main("check", write_csv(self.csv))
        self.assertEqual((code, self.calls), (0, []))
        self.assertFalse(self.log.exists())
        self.assertNotIn(TOKEN, out)

    def test_wrong_file_is_refused(self):
        write_csv(self.csv)
        self.assertEqual(self.run_main("submit", "0" * 64)[0], 1)
        self.assertEqual(self.run_main("submit", write_csv(self.csv, samples=215))[0], 1)
        self.assertEqual(self.run_main("submit", write_csv(self.csv, header="id,component,json"))[0], 1)
        self.assertEqual(self.calls, [])

    def test_badly_pasted_token_is_refused(self):
        self.token_file.write_text("\x16".encode("utf-16-le").hex(), encoding="utf-8")
        code, out = self.run_main("submit", write_csv(self.csv))
        self.assertEqual((code, self.calls), (1, []))
        self.assertIn("save it again", out)

    def test_rejected_file_can_be_sent_again(self):
        sha = write_csv(self.csv)
        self.reply = {"isSubmitted": False, "detail": "daily limit"}
        code, out = self.run_main("submit", sha)
        self.assertEqual(code, 1)
        self.assertIn("daily limit", out)
        self.reply = {"isSubmitted": True, "detail": "Success"}
        self.assertEqual(self.run_main("submit", sha)[0], 0)

    def test_error_during_upload_blocks_a_blind_retry(self):
        sha = write_csv(self.csv)
        self.reply = ConnectionError(f"timed out for {TOKEN}")
        code, out = self.run_main("submit", sha)
        self.assertEqual(code, 1)
        self.assertIn("unknown outcome", out)
        self.assertNotIn(TOKEN, out + self.log.read_text(encoding="utf-8"))
        self.assertIn("already sent", self.run_main("submit", sha)[1])
        self.assertEqual(len(self.calls), 1)


if __name__ == "__main__":
    unittest.main()
