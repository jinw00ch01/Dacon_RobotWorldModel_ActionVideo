#!/usr/bin/env bash
# Check a branch or pull request before it is merged into main (run on Linux, e.g. a cloud thread).
#
#   bash .claude/skills/pr-merge/scripts/check_pr.sh <branch | PR number> [base branch, default main]
#
# 1. Trial-merges it into the base in a throwaway worktree, so your checkout and the remote stay untouched.
# 2. Runs the unit tests on the base and on the merged tree at the same time and compares the failures.
# 3. Lists files that must never be committed, in any commit of the branch because a merge keeps them all, and added
#    lines to read against the competition rules.
#
# Exit code: 0 nothing blocks the merge, 1 new test failures or forbidden files, 2 usage or setup error or a PR from a
# fork (its code is not run), 3 merge conflict.
# Lines marked REVIEW do not change the exit code; a person or agent has to read them.
#
# Linux stand-ins, so that only real regressions show up: the action statistics (competition data, not in git) come
# from the rounded values in docs/DATA_ANALYSIS.md, `taskkill` is emulated, and the test that asserts Windows process
# flags runs with os.name patched. Tests that need the holdout videos on the Ultra are skipped.
set -uo pipefail
git() { command git -c core.quotepath=off "$@"; }  # Korean file names unquoted, so that the patterns below match them

REF=${1:-}; BASE=${2:-main}
[ -n "$REF" ] || { sed -n '2,4p' "$0"; exit 2; }
REPO=$(git rev-parse --show-toplevel) || exit 2
CACHE=${WM_PR_CHECK_CACHE:-$HOME/.cache/wm-pr-check}
TMP=$(mktemp -d)
NS=refs/pr-check/$$
cleanup() {
  for side in base merged; do git -C "$REPO" worktree remove --force "$TMP/$side" 2>/dev/null; done
  for ref in head base; do git -C "$REPO" update-ref -d "$NS/$ref"; done
  rm -rf "$TMP"
}
trap cleanup EXIT

# --- code under test -------------------------------------------------------------------------------------------------
cd "$REPO" || exit 2
# A shallow clone makes merged branches look unmerged and hides merge bases.
[ "$(git rev-parse --is-shallow-repository)" = true ] && git fetch -q --unshallow origin
BRANCH=$REF
if [[ $REF =~ ^[0-9]+$ ]]; then
  # The repository is public: anyone can open a PR from a fork, and the tests below would run its code with our credentials.
  # Asks the API and then reads the branch, because GitHub creates and moves refs/pull/N/head up to minutes after a push.
  SLUG=$(git remote get-url origin | sed -E 's#(\.git)?/*$##; s#^.*[/:]([^/:]+/[^/]+)$#\1#')
  BRANCH=$(gh api "repos/$SLUG/pulls/$REF" --jq 'if .head.repo.full_name == .base.repo.full_name then .head.ref else "" end') ||
    { echo "cannot read PR $REF with gh; pass its branch name instead"; exit 2; }
  [ -n "$BRANCH" ] || { echo "REFUSED: PR $REF comes from a fork. Nothing was run; ask JINWOO."; exit 2; }
fi
# Private refs instead of FETCH_HEAD: two checks in one clone would read each other's FETCH_HEAD.
git fetch -q --no-write-fetch-head origin "+refs/heads/$BRANCH:$NS/head" "+refs/heads/$BASE:$NS/base" || { echo "cannot fetch $BRANCH and $BASE"; exit 2; }
HEAD_SHA=$(git rev-parse --verify "$NS/head") && BASE_SHA=$(git rev-parse --verify "$NS/base") || exit 2
MB=$(git merge-base "$BASE_SHA" "$HEAD_SHA") || { echo "no common history with $BASE"; exit 2; }
echo "head   $HEAD_SHA ($BRANCH)"
echo "base   $BASE_SHA ($BASE), $(git rev-list --count "$BASE_SHA..$HEAD_SHA") commits to merge, $(git rev-list --count "$HEAD_SHA..$BASE_SHA") behind"
git worktree add -q --detach "$TMP/base" "$BASE_SHA" && git worktree add -q --detach "$TMP/merged" "$BASE_SHA" || exit 2
if ! git -C "$TMP/merged" -c commit.gpgsign=false -c user.name=check -c user.email=check@localhost \
     merge -q --no-ff -m "trial merge" "$HEAD_SHA" >"$TMP/merge.log" 2>&1; then
  echo "CONFLICT with $BASE in:"
  git -C "$TMP/merged" diff --name-only --diff-filter=U | sed 's/^/  /'
  exit 3
fi
git diff --stat "$MB" "$HEAD_SHA" | tail -n 25

# --- files and lines -------------------------------------------------------------------------------------------------
BLOCK=0
MERGED_SHA=$(git -C "$TMP/merged" rev-parse HEAD)
OPTS=(--no-renames --diff-filter=ACMT)
# Every file version the merge brings into main's history, also one that a later commit deletes: "<blob> <bytes> <path>".
BLOBS=$(git rev-list --objects "$HEAD_SHA" "^$BASE_SHA" | git cat-file --batch-check='%(objecttype) %(objectname) %(objectsize) %(rest)' | sed -n 's/^blob //p')
PATHS=$(cut -d' ' -f3- <<<"$BLOBS" | sort -u)
# Added lines of a diff as "file: text". They stay whole: a paragraph of STATUS.md runs to thousands of characters.
added() { awk '/^\+\+\+ b\//{f = substr($0, 7); sub(/\t$/, "", f); next} /^\+/{print f": "substr($0, 2)}'; }
git diff -U0 "${OPTS[@]}" "$BASE_SHA" "$MERGED_SHA" | added >"$TMP/added"
{ cat "$TMP/added"; git log -p -U0 "${OPTS[@]}" --format= "$HEAD_SHA" "^$BASE_SHA" | added; } | sort -u >"$TMP/added_ever"
# lines <pattern> [grep options]: every match in the added lines on stdin, with a little context.
lines() {
  local LC_ALL=C.UTF-8
  export LC_ALL
  grep -aE "${@:2}" -e "$1" | while IFS= read -r line; do
    grep -aoE "${@:2}" -e ".{0,60}($1).{0,80}" <<<"${line#*: }" | while IFS= read -r match; do echo "${line%%: *}: $match"; done
  done
}
report() {  # <title> <findings, one per line>
  [ -n "$2" ] || return 0
  echo "$1:"
  while IFS= read -r x; do
    [ -z "$x" ] || [ -e "$TMP/merged/${x%%: *}" ] || x="$x (deleted again, but the merge would keep it in main's history)"
    echo "  $x"
  done <<<"$2"
}
IMAGE='\.(jpe?g|png|gif|webp)$'
FORBIDDEN=$(grep -iE '(^|/)open/|\.(zip|7z|tar|t?gz|mp4|avi|mov|mkv|ckpt|safetensors|pt|pth|bin|onnx|parquet|npy|npz|h5)$|submission[^/]*\.csv$|(^|/)(Rule4Competition|Overview|Evaluation|Dataset Description)\.md$|(^|/)\.env' <<<"$PATHS" |
  grep -vxF 'configs/arm_cameras.npz')  # camera numbers of training episodes: tests/test_arm.py checks that it holds nothing else
# A submission or an answer table keeps its columns, whatever the file is called.
TABLES=$(while read -r blob _ path; do
  grep -qaE '^[^[:alnum:]]*sample_id[^[:alnum:]_]+feature_component' < <(git cat-file blob "$blob" 2>/dev/null | head -c 300) && echo "$path"
done <<<"$BLOBS" | sort -u)
SECRETS=$(lines '\b(hf_[A-Za-z0-9]{25,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|sk-[A-Za-z0-9_-]{30,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,})|-----BEGIN [A-Z ]*PRIVATE KEY' <"$TMP/added_ever" |
  sed -E 's/([A-Za-z0-9_-]{8})[A-Za-z0-9_-]{12,}/\1***/g')
[ -n "$FORBIDDEN$TABLES$SECRETS" ] && BLOCK=1
report "FORBIDDEN files (data, weights, videos, submissions)" "$FORBIDDEN"
report "FORBIDDEN submission or answer tables" "$TABLES"
report "FORBIDDEN possible secrets, in any commit of the branch" "$SECRETS"
report "REVIEW files over 1 MB" "$(awk '$2 > 1000000 {b = $2; sub(/^[^ ]+ [^ ]+ /, ""); print $0": "b" bytes"}' <<<"$BLOBS")"
report "REVIEW binary files" "$(git log --numstat "${OPTS[@]}" --format= "$HEAD_SHA" "^$BASE_SHA" | awk -F'\t' '$1 == "-" {print $3}' | grep -viE "$IMAGE" | sort -u)"
report "REVIEW images (holdout scenes only, never eval scenes)" "$(grep -iE "$IMAGE" <<<"$PATHS")"
report "REVIEW lines on the kit, eval inputs or history rewriting (rules 3, 4, 7)" \
  "$(lines 'submission_kit|action_extractor|data[/\\]+eval|reset --hard|push (-f|--force)' <"$TMP/added")"
report "REVIEW outside sources (never outside data or evaluation answers; code and weights need an allowed licence)" \
  "$(sed 's#github\.com/jinw00ch01/##gI' "$TMP/added" | lines '(github|githubusercontent|huggingface|hf|kaggle|drive\.google|dropbox|zenodo)\.(com|co|org)/|git\+https|load_dataset|snapshot_download|hf_hub_download|torch\.hub' -i)"
report "REVIEW quoted values that look like credentials" \
  "$(lines "(token|password|secret|api_?key)[\"']?\s*[:=]\s*[\"'][^\"' ]{8,}[\"']" -i <"$TMP/added")"
[ "$BLOCK" = 0 ] && echo "files: no data, weights, videos or known secret formats"

CHANGED=$(git diff --name-only --no-renames "$BASE_SHA" "$MERGED_SHA")
if ! grep -qvE '\.(md|jpe?g|png|gif|svg)$' <<<"$CHANGED"; then
  echo "tests: skipped, only documents and images change"
  exit $BLOCK
fi

# --- test environment (built once, CPU only) -------------------------------------------------------------------------
PY=$CACHE/env/bin/python
if ! "$PY" -c "import torch, torchvision, cv2, av, diffusers, peft, timm, pandas, psutil" 2>/dev/null; then
  echo "building the CPU test environment in $CACHE (about 1 minute)"
  mkdir -p "$CACHE"
  { curl -fsSL -o "$CACHE/micromamba" https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-linux-64 &&
    chmod +x "$CACHE/micromamba" &&
    # PyPI's Linux torch is the CUDA build and download.pytorch.org may be blocked; conda-forge has a CPU build.
    MAMBA_ROOT_PREFIX=$CACHE/mamba "$CACHE/micromamba" create -y -q -p "$CACHE/env" -c conda-forge \
      python=3.12 'pytorch=2.8.0=cpu*' 'torchvision=0.23.0=cpu*' pip; } >"$TMP/env.log" 2>&1 || { tail -5 "$TMP/env.log"; exit 2; }
  # The Ultra's pinned versions, without torch and with the display-free OpenCV build.
  sed 's/^\xEF\xBB\xBF//; s/\r$//' "$TMP/base/requirements/lock-ultra5060.txt" |
    grep -iE '^(numpy|pandas|polars|pyarrow|av|imageio|imageio-ffmpeg|pillow|tqdm|psutil|pyyaml|einops|timm|safetensors|huggingface[_-]hub|transformers|diffusers|accelerate|peft|scipy|scikit-learn|matplotlib|opencv-python)==' |
    sed 's/^opencv-python==/opencv-python-headless==/' >"$CACHE/requirements.txt"
  "$PY" -m pip install -q -r "$CACHE/requirements.txt" >"$TMP/env.log" 2>&1 || { tail -5 "$TMP/env.log"; exit 2; }
fi
mkdir -p "$TMP/bin"
"$PY" - "$TMP/base/docs/DATA_ANALYSIS.md" "$TMP/stats.json" <<'PYEOF' || { echo "no action statistics in docs/DATA_ANALYSIS.md"; exit 2; }
import json, re, sys
text = open(sys.argv[1], encoding="utf-8").read()
mean, std = (json.loads(re.search(rf"{k} `(\[[^\]]+\])`", text).group(1)) for k in ("mean", "std"))
assert len(mean) == len(std) == 6
json.dump({"mean": mean, "std": std}, open(sys.argv[2], "w"))
PYEOF
for side in base merged; do  # where the Ultra has the file, because not everything reads it through wmscore.data
  mkdir -p "$TMP/$side/open/data/train" && cp "$TMP/stats.json" "$TMP/$side/open/data/train/so100_action_statistics.json" || exit 2
done
cat >"$TMP/bin/taskkill" <<PYEOF
#!$PY
import sys, psutil
process = psutil.Process(int(sys.argv[sys.argv.index("/PID") + 1]))
for p in process.children(recursive=True) + [process]:
    p.kill()
PYEOF
chmod +x "$TMP/bin/taskkill"
cat >"$TMP/run_tests.py" <<'PYEOF'
"""Run the unit tests of the current directory and write the result of every test as JSON."""
import json, os, sys, unittest
sys.path.insert(0, os.getcwd())
WINDOWS_ONLY = "tests.test_wm_ops.WmOpsTests.test_job_rules_and_launch_command"


class WindowsOs:
    name = "nt"

    def __getattr__(self, key):
        return getattr(os, key)


class Result(unittest.TextTestResult):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.states = {}

    def stopTest(self, test):
        bad = {t.id() for t, _ in self.failures + self.errors} | {getattr(t, "test_case", t).id() for t, _ in self.failures + self.errors}
        skipped = {t.id() for t, _ in self.skipped}
        self.states[test.id()] = "fail" if test.id() in bad else "skip" if test.id() in skipped else "pass"
        super().stopTest(test)


def cases(suite):
    for t in suite:
        yield from cases(t) if isinstance(t, unittest.TestSuite) else [t]


def run(tests):
    result = unittest.TextTestRunner(stream=sys.stderr, resultclass=Result).run(unittest.TestSuite(tests))
    # Import errors and setUpClass failures never reach stopTest.
    return {**{t.id(): "fail" for t, _ in result.errors + result.failures if hasattr(t, "id")}, **result.states}


found = list(cases(unittest.defaultTestLoader.discover("tests", top_level_dir=".")))
states = run([t for t in found if t.id() != WINDOWS_ONLY])
if any(t.id() == WINDOWS_ONLY for t in found):
    import wm_ops.jobs as jobs
    saved = {k: getattr(jobs, k) for k in ("os", "NO_WINDOW", "DETACHED") if hasattr(jobs, k)}
    jobs.os, jobs.NO_WINDOW, jobs.DETACHED = WindowsOs(), 0x08000000, 0x00000200 | 0x08000000
    states |= run([t for t in found if t.id() == WINDOWS_ONLY])
    for k, v in saved.items():
        setattr(jobs, k, v)
json.dump(states, open(sys.argv[1], "w"))
PYEOF

# --- tests, base and merged tree at the same time ----------------------------------------------------------------------
for side in base merged; do
  (cd "$TMP/$side" && PATH=$TMP/bin:$PATH PYTHONDONTWRITEBYTECODE=1 \
    timeout "${WM_PR_CHECK_TIMEOUT:-600}" "$PY" "$TMP/run_tests.py" "$TMP/$side.json" >"$TMP/$side.log" 2>&1) &
done
wait
"$PY" - "$TMP" <<'PYEOF'
import json, os, sys
tmp = sys.argv[1]
side = {}
for s in ("base", "merged"):
    path = os.path.join(tmp, s + ".json")
    if not os.path.exists(path):
        print(f"tests: the run on the {s} tree did not finish\n" + "".join(open(os.path.join(tmp, s + ".log"), errors="replace").readlines()[-15:]))
        sys.exit(1)
    side[s] = json.load(open(path))
count = lambda d: ", ".join(f"{sum(v == k for v in d.values())} {k}" for k in ("pass", "skip", "fail"))
print(f"tests on base:   {len(side['base'])} ({count(side['base'])})")
print(f"tests on merged: {len(side['merged'])} ({count(side['merged'])})")
broken = sorted(t for t, v in side["merged"].items() if v == "fail" and side["base"].get(t) != "fail")
gone = sorted(t for t in side["base"] if t not in side["merged"])
still = sorted(t for t, v in side["merged"].items() if v == "fail" and side["base"].get(t) == "fail")
for title, names in (("NEW FAILURES", broken), ("REVIEW tests removed or renamed", gone), ("already failing on base", still)):
    if names:
        print(title + ":", *names, sep="\n  ")
if broken:
    log = open(os.path.join(tmp, "merged.log"), errors="replace").read()
    for name in broken[:5]:
        at = log.find(f"({name})")
        print(log[max(0, at - 80):at + 1500] if at >= 0 else f"(no traceback found for {name})")
sys.exit(1 if broken else 0)
PYEOF
TESTS=$?
[ $TESTS = 0 ] && [ $BLOCK = 0 ] && { echo "OK: nothing blocks the merge (read any REVIEW lines first); merge with sha $HEAD_SHA"; exit 0; }
echo "BLOCKED"
exit 1
