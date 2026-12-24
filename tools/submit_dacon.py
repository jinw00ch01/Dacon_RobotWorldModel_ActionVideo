"""Submit one verified CSV to DACON through its official submission API (https://dacon.io/en/forum/403557).

python tools/submit_dacon.py check  --csv <file> --sha256 <hex>
python tools/submit_dacon.py submit --csv <file> --sha256 <hex> --memo "sub8 v5 soup"

--sha256 is the value the verifier reported, so the uploaded bytes are the verified ones. One call sends one file and
never retries: a daily limit applies and a submission cannot be withdrawn. Scores are shown only on the submission page.

The personal token is stored once, encrypted for the Windows account (DPAPI), by its owner in PowerShell:
    Read-Host "DACON token" -AsSecureString | ConvertFrom-SecureString | Set-Content C:\\Dacon\\WM_Runtime\\dacon_token.txt
It is never printed or logged.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import ctypes
import hashlib
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

COMPETITION = "236736"
TEAM = "JIN_W00_CH01"
TOKEN_FILE = Path(r"C:\Dacon\WM_Runtime\dacon_token.txt")
LOG_FILE = Path(r"C:\Dacon\WM_Shared\submissions\dacon_submissions.jsonl")
MAX_BYTES = 100 * 1000 * 1000  # limit stated by DACON for a normal submission
COLUMNS = ["sample_id", "feature_component", "feature_json"]
SAMPLES, COMPONENTS = 216, 3


def check_csv(path: Path, sha256: str) -> dict:
    """Raise ValueError unless the file is the verified one and has the submission kit's shape."""
    size = path.stat().st_size
    if size > MAX_BYTES:
        raise ValueError(f"{size:,} bytes is over DACON's limit of {MAX_BYTES:,}")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != sha256.strip().lower():
        raise ValueError(f"sha256 is {digest}, not the verified {sha256}")
    csv.field_size_limit(2**31 - 1)  # one DINO row is longer than the csv module's default field limit
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        if header != COLUMNS:
            raise ValueError(f"columns are {header}, not {COLUMNS}")
        keys = Counter((row[0], row[1]) for row in reader)
    per_sample = Counter(sample for sample, _ in keys)
    if len(per_sample) != SAMPLES or set(per_sample.values()) != {COMPONENTS} or max(keys.values()) != 1:
        raise ValueError(f"{sum(keys.values())} rows for {len(per_sample)} samples, not {SAMPLES} x {COMPONENTS} unique rows")
    return {"csv": str(path), "bytes": size, "sha256": digest}


def previous(sha256: str, log: Path) -> dict | None:
    """The log entry that already sent these bytes (or may have: an error after sending counts)."""
    if not log.exists():
        return None
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    return next((e for e in entries if e["sha256"] == sha256 and e["submitted"] is not False), None)


def _unprotect(blob: bytes) -> bytes:
    """Decrypt a DPAPI blob made by the same Windows account."""
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_char))]

    buffer = ctypes.create_string_buffer(blob, len(blob))
    source, plain = Blob(len(blob), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char))), Blob()
    ui_forbidden = 0x1
    if not ctypes.windll.crypt32.CryptUnprotectData(ctypes.byref(source), None, None, None, None, ui_forbidden, ctypes.byref(plain)):
        raise ctypes.WinError()
    try:
        return ctypes.string_at(plain.data, plain.size)
    finally:
        ctypes.windll.kernel32.LocalFree(plain.data)


def read_token(path: Path) -> str:
    """Token saved by ConvertFrom-SecureString: hex of a DPAPI blob that holds UTF-16 text."""
    token = _unprotect(bytes.fromhex(path.read_text(encoding="utf-8-sig").strip())).decode("utf-16-le").strip()
    if not token or not token.isprintable() or " " in token:  # e.g. Ctrl+V typed into the prompt as a control character
        raise ValueError(f"{path} does not hold a usable token ({len(token)} characters): save it again")
    return token


def load_api():
    from dacon_submit_api import dacon_submit_api
    return dacon_submit_api


def send(path: Path, token: str, memo: str, team: str) -> dict:
    """Call the API once. "submitted" is None when an error leaves it unknown whether DACON got the file."""
    api, printed = load_api(), io.StringIO()
    try:
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            result = api.post_submission_file(str(path), token, COMPETITION, team, memo)
        submitted, detail = result.get("isSubmitted") is True, str(result.get("detail"))
    except Exception as error:  # the package can fail before or after the upload
        submitted, detail = None, f"{type(error).__name__}: {error}"
    return {"submitted": submitted, "detail": detail.replace(token, "***"), "printed": printed.getvalue().replace(token, "***").strip()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["check", "submit"])
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--memo", default="")
    ap.add_argument("--team", default=TEAM)
    ap.add_argument("--token-file", type=Path, default=TOKEN_FILE)
    ap.add_argument("--log", type=Path, default=LOG_FILE)
    args = ap.parse_args(argv)

    try:
        info = check_csv(args.csv, args.sha256)
        before = previous(info["sha256"], args.log)
        if before:
            raise ValueError(f"these bytes were already sent at {before['utc']} (submitted={before['submitted']})")
        token = read_token(args.token_file)
    except ValueError as error:
        print(f"refused: {error}")
        return 1
    print(json.dumps({**info, "team": args.team, "competition": COMPETITION}, ensure_ascii=False), flush=True)
    if args.action == "check":
        load_api()
        print("ready: file, token and API package are in place; nothing was sent")
        return 0

    outcome = send(args.csv, token, args.memo, args.team)
    entry = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **info, "memo": args.memo, **outcome}
    args.log.parent.mkdir(parents=True, exist_ok=True)
    with args.log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(json.dumps(outcome, ensure_ascii=False))
    if outcome["submitted"] is None:
        print("unknown outcome: look at the submission page before sending anything again")
    return 0 if outcome["submitted"] else 1


if __name__ == "__main__":
    sys.exit(main())
