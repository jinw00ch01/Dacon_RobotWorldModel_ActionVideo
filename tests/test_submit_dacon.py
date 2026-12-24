import contextlib
import email
import hashlib
import io
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from tools import submit_dacon

TOKEN = "secret-token-value"
OK = (200, '{"message": "ok"}')


def write_csv(path: Path, samples: int = 216, header: str = "sample_id,feature_component,feature_json") -> str:
    long_field = '"[' + ",".join(["0.123456789"] * 15000) + ']"'  # longer than the csv module's default limit
    rows = [f"sample_{i:06d},{c},{long_field if (i, c) == (0, 'dino') else '[1.0]'}" for i in range(samples) for c in ("action", "dino", "video")]
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FakeDacon(BaseHTTPRequestHandler):
    """Keeps every form it receives, then sends server.reply, or drops the connection when that is None."""

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        form = email.message_from_bytes(f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode() + body)
        self.server.received.append({part.get_param("name", header="Content-Disposition"): part.get_payload(decode=True) for part in form.get_payload()})
        if self.server.reply:
            status, text = self.server.reply
            self.send_response(status)
            self.send_header("Location", "/elsewhere")
            self.send_header("Content-Length", str(len(text.encode())))
            self.end_headers()
            self.wfile.write(text.encode())

    def log_message(self, *args):
        pass


class SubmitDaconTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.csv, self.log = self.dir / "submission.csv", self.dir / "log" / "sent.jsonl"
        self.token_file = self.dir / "token.txt"
        self.token_file.write_text(TOKEN.encode("utf-16-le").hex() + "\r\n", encoding="utf-8")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeDacon)
        self.server.received, self.server.reply = [], OK
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.enterContext(mock.patch.object(submit_dacon, "API", f"http://127.0.0.1:{self.server.server_port}/submission"))
        self.enterContext(mock.patch.object(submit_dacon, "_unprotect", lambda blob: blob))

    def run_main(self, action: str, sha256: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = submit_dacon.main([action, "--csv", str(self.csv), "--sha256", sha256, "--memo", "sub8 메모",
                                      "--token-file", str(self.token_file), "--log", str(self.log)])
        self.assertNotIn(TOKEN, out.getvalue() + (self.log.read_text(encoding="utf-8") if self.log.exists() else ""))
        return code, out.getvalue()

    def last_entry(self) -> dict:
        return json.loads(self.log.read_text(encoding="utf-8").splitlines()[-1])

    def test_submit_sends_the_verified_file_once(self):
        sha = write_csv(self.csv)
        self.assertEqual(self.run_main("submit", sha.upper())[0], 0)
        self.assertEqual(self.server.received, [{
            "cpt_id": b"236736", "team_name": b"JIN_W00_CH01", "file_name": b"submission.csv", "memo": "sub8 메모".encode(),
            "api_token": TOKEN.encode(), "api_version": b"2.0", "file": self.csv.read_bytes()}])
        self.assertIs(self.last_entry()["submitted"], True)
        code, out = self.run_main("submit", sha)
        self.assertEqual((code, len(self.server.received)), (1, 1))
        self.assertIn("already sent", out)

    def test_check_sends_nothing(self):
        code, out = self.run_main("check", write_csv(self.csv))
        self.assertEqual((code, self.server.received), (0, []))
        self.assertFalse(self.log.exists())

    def test_wrong_file_is_refused(self):
        write_csv(self.csv)
        self.assertEqual(self.run_main("submit", "0" * 64)[0], 1)
        self.assertEqual(self.run_main("submit", write_csv(self.csv, samples=215))[0], 1)
        self.assertEqual(self.run_main("submit", write_csv(self.csv, header="id,component,json"))[0], 1)
        self.assertEqual(self.server.received, [])

    def test_badly_pasted_token_is_refused(self):
        self.token_file.write_text("\x16".encode("utf-16-le").hex(), encoding="utf-8")
        code, out = self.run_main("submit", write_csv(self.csv))
        self.assertEqual((code, self.server.received), (1, []))
        self.assertIn("save it again", out)

    def test_refused_file_can_be_sent_again(self):
        sha = write_csv(self.csv)
        self.server.reply = (200, '{"message": "day_max_count"}')
        code, out = self.run_main("submit", sha)
        self.assertEqual((code, self.last_entry()["submitted"]), (1, False))
        self.assertIn("day_max_count", out)
        self.server.reply = OK
        self.assertEqual(self.run_main("submit", sha)[0], 0)

    def test_unsettled_outcome_blocks_a_blind_retry(self):
        replies = [None, (307, ""), (502, "<html>bad gateway</html>"), (200, '["ok"]'), (200, f'{{"message": "대회 마감 {TOKEN}"}}')]
        sha = write_csv(self.csv)
        for reply in replies:
            with self.subTest(reply=reply):
                self.server.reply = reply
                self.server.received.clear()
                self.log.unlink(missing_ok=True)
                code, out = self.run_main("submit", sha)
                self.assertEqual((code, self.last_entry()["submitted"]), (1, None))
                self.assertIn("unknown outcome", out)
                self.assertIn("already sent", self.run_main("submit", sha)[1])
                self.assertEqual(len(self.server.received), 1)
        self.assertIn("대회 마감 ***", self.last_entry()["detail"])

    def test_killed_upload_blocks_a_blind_retry(self):
        sha = write_csv(self.csv)
        with mock.patch.object(submit_dacon, "send", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.run_main("submit", sha)
        self.assertIn("already sent", self.run_main("submit", sha)[1])
        self.assertEqual(self.server.received, [])


if __name__ == "__main__":
    unittest.main()
