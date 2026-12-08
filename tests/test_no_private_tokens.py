"""No private name in the tracked tree (tests/_private_tokens.py holds the two as digests).

* The owner's HPCC login: in no tracked file.
* The SLURM account built into 1.1.6: only where the behavior that still writes it lives (ALLOWED, each file with
  the most lines that may hold it, for its reason), and in the released sections of CHANGELOG.md (below
  ``## [1.1.6]``: release notes stay as they were published). Unreleased notes, docs, comments, sample data and
  recorded runs name it nowhere: recorded data holds placeholders (tests/data/README.md).

Every text file ``git ls-files`` lists is read (golden and fixture files included); a file with a NUL byte in its
first 8 KiB is binary and skipped (no tracked compressed member holds either name)."""
import subprocess

import pytest

import _private_tokens as P
from conftest import REPO_ROOT

# file -> (the most lines that may hold the account, why). Each count only goes down: the behavior that writes the
# account into job scripts, and the tests and goldens that pin that behavior's values.
ALLOWED = {}
RELEASED_FROM = "## [1.1.6]"


def _tracked_texts():
    r = subprocess.run(["git", "-C", str(REPO_ROOT), "ls-files", "-z"], capture_output=True)
    if r.returncode != 0:
        pytest.skip("not a git checkout")
    for rel in r.stdout.decode("utf-8", "replace").split("\0"):
        path = REPO_ROOT / rel
        if not rel or not path.is_file() or path.is_symlink():
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            continue
        yield rel, data.decode("utf-8", "replace")


@pytest.fixture(scope="module")
def tree():
    return dict(_tracked_texts())


def test_the_login_is_in_no_tracked_file(tree):
    bad = {rel: P.lines_with(text, P.LOGIN_ONLY) for rel, text in tree.items() if P.contains_private(text, P.LOGIN_ONLY)}
    assert bad == {}, f"the owner's login (files: lines): {bad}"


def test_the_account_only_where_the_behavior_writes_it(tree):
    bad = {}
    for rel, text in tree.items():
        if not P.contains_private(text, P.ACCOUNT_ONLY):
            continue
        if rel == "CHANGELOG.md":
            head = text.split(RELEASED_FROM, 1)[0]
            lines = P.lines_with(head, P.ACCOUNT_ONLY)
            if lines:
                bad[rel] = f"unreleased notes, lines {lines}"
            continue
        lines = P.lines_with(text, P.ACCOUNT_ONLY)
        most = ALLOWED.get(rel, (0, ""))[0]
        if len(lines) > most:
            bad[rel] = f"{len(lines)} lines (allowed {most}): {lines[:20]}"
    assert bad == {}, f"the built-in account outside the allow-list: {bad}"


def test_the_allow_list_names_files_that_exist(tree):
    assert sorted(set(ALLOWED) - set(tree)) == []


def test_a_planted_decoy_is_found_and_the_placeholders_are_not():
    decoy = {**P.decoy("decoy_q"), **P.decoy("decoyuser", fold=False)}
    for text in ("#SBATCH -A decoy_q", "echo '#SBATCH -A DECOY_Q # or general' >> $1.sh", "partition decoy_q_long",
                 "sbatch --test-only -A decoy_q.x", "/mnt/scratch/decoyuser/run", "decoyuser@login.example.org"):
        assert P.contains_private(text, decoy), text
    for text in ("#SBATCH -A lab_q", "lab_q_long", "/mnt/scratch/user/run", "user@login.example.org",
                 "DecoyUser@host", "decoy_qq", "xdecoy_q"):
        assert not P.contains_private(text, decoy), text
    # the real digests are digests, not names
    assert all(len(d) == 64 and set(d) <= set("0123456789abcdef") for d in P.DIGESTS)
    assert P.DIGESTS[P.ACCOUNT_SHA256][0] is True and P.DIGESTS[P.LOGIN_SHA256][0] is False
    assert not P.contains_private("lab_q lab_q_long grp_example open_q site_q shared_p user tester testcluster")
