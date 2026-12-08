"""PX-ACCT stage 2: SLURM account detection, the site record and the account rule (brief section 8.1-8.3, 8.8).

MACE ships no account name. On SLURM it reads the user's associations and default account (``sacctmgr``) and keeps
them in ``site_detected.json`` under ``accounts["<ClusterName>/<login>"]``; nothing detected is ever written into a
job script: detection gives only the note, the names in summaries and (session 2.3) the list MACE asks from. The
line comes from, first that exists: the job's own value; ``MACE_SLURM_ACCOUNT``; ``[slurm] account`` (``""``: no
line); inside a running job ``SLURM_JOB_ACCOUNT``; else no line.

The association shapes are the ones measured on MSU HPCC on 2026-11-16 (SLURM 26.05.3), recorded in
``tests/data/slurm/assoc_*.json`` with placeholder names; they are fed through ``tests/fake_slurm.py``
(``assoc``, ``default_account``, ``cluster_name``).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from fake_slurm import FakeSlurm
from test_array_default_path_golden import SP_D12
from test_site_generic_cluster import OTHER_HOST
from test_site_jobscript import _deck, _env, _mace

from mace.codes import versions
from mace.submission import site

DATA = Path(__file__).resolve().parent / "data" / "slurm"
KEY = "testcluster/tester"
SHAPES = ("owner", "open_one_buyin", "open_two_buyins", "open_site", "unreadable")

pytestmark = pytest.mark.account_detect


def _shape(name):
    return json.loads((DATA / f"assoc_{name}.json").read_text())


@pytest.fixture(autouse=True)
def _fresh():
    site._MEMO.clear()
    site._SLURM_MEMO.clear()
    site._SAID.clear()
    yield
    site._MEMO.clear()
    site._SLURM_MEMO.clear()
    site._SAID.clear()


def _cluster(tmp, shape="owner", toml=None, **extra):
    """(env, fake): a SLURM cluster named testcluster where the user ``tester`` has the recorded shape."""
    sh = _shape(shape)
    state = {"assoc": sh["assoc"], "cluster_name": "testcluster"}
    if sh["default_account"]:
        state["default_account"] = sh["default_account"]
    fake = FakeSlurm(tmp / "fs", state)
    env = _env(tmp, PATH=fake.env["PATH"], FAKE_SLURM_STATE=fake.env["FAKE_SLURM_STATE"],
               FAKE_SLURM_LOG=fake.env["FAKE_SLURM_LOG"], MACE_HOSTNAME=OTHER_HOST, **extra)
    env.pop("MACE_ACCOUNT_DETECT", None)
    if toml is not None:
        d = tmp / "xdg" / "mace"
        d.mkdir(parents=True, exist_ok=True)
        (d / "site.toml").write_text(toml)
    return env, fake


def _record(tmp):
    p = tmp / "xdg" / "mace" / versions.RECORD
    return json.loads(p.read_text()) if p.is_file() else None


def _script(tmp, env, *args):
    d = tmp / "decks"
    _deck(d, "m.d12", SP_D12)
    p = _mace(d, env, "submit", "--nosubmit", *args, "m.d12")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return (d / "m.sh").read_text(), p.stdout + p.stderr


def _a_lines(text):
    return [l for l in text.splitlines() if "#SBATCH -A" in l or "--account" in l]


# ---------------------------------------------------------------- the recorded shapes
@pytest.mark.parametrize("shape", SHAPES)
def test_the_recorded_shapes_use_placeholder_names_only(shape):
    sh = _shape(shape)
    assert sh["recorded"] == "2026-11-16" and sh["slurm"] == "26.05.3"
    assert set(sh["assoc"]) <= {"lab_q", "lab_q_long", "open_q", "site_q", "shared_p"}
    assert sh["default_account"] in sh["assoc"] or (sh["default_account"] is None and not sh["assoc"])


# ---------------------------------------------------------------- the record (8.2)
def test_site_check_stores_the_entry_by_cluster_and_login(tmp_path):
    env, _ = _cluster(tmp_path)
    r = _mace(tmp_path, env, "site", "check", "--no-sbatch", "--json")
    assert r.returncode in (0, 1, 2), r.stdout + r.stderr
    rec = _record(tmp_path)
    entry = rec["accounts"][KEY]
    assert entry["accounts"] == sorted(_shape("owner")["assoc"]) and entry["default"] == "lab_q"
    assert entry["readable"] is True and entry["command"] == "sacctmgr"
    assert entry["detected_at"][:4].isdigit() and "T" in entry["detected_at"]
    assert "codes" in rec                       # the code versions' section is kept beside it


def test_site_check_says_what_changed_since_the_last_check(tmp_path):
    env, fake = _cluster(tmp_path)
    _mace(tmp_path, env, "site", "check", "--no-sbatch")
    fake.update(assoc=["lab_q", "open_q"])
    r = _mace(tmp_path, env, "site", "check", "--no-sbatch", "--json")
    item = [i for i in json.loads(r.stdout)["items"] if i["item"] == "Account"][0]
    assert "was " in item["detail"] and "now lab_q, open_q" in item["detail"], item
    assert _record(tmp_path)["accounts"][KEY]["accounts"] == ["lab_q", "open_q"]


def test_unreadable_accounting_is_recorded_as_unreadable(tmp_path):
    env, _ = _cluster(tmp_path, "unreadable")
    _mace(tmp_path, env, "site", "check", "--no-sbatch")
    entry = _record(tmp_path)["accounts"][KEY]
    assert entry["readable"] is False and entry["accounts"] == [] and entry["default"] is None


@pytest.mark.parametrize("args", [("site",), ("site", "--json")])
def test_mace_site_never_writes_the_record(tmp_path, args):
    env, _ = _cluster(tmp_path)
    r = _mace(tmp_path, env, *args)
    assert r.returncode == 0, r.stdout + r.stderr
    rec = _record(tmp_path)
    assert rec is None or KEY not in rec.get("accounts", {})


def test_previews_read_and_never_write(tmp_path, monkeypatch):
    env, _ = _cluster(tmp_path)
    for k in ("PATH", "FAKE_SLURM_STATE", "FAKE_SLURM_LOG", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "HOME",
              "USER", "MACE_HOSTNAME"):
        monkeypatch.setenv(k, env[k])
    monkeypatch.delenv("MACE_ACCOUNT_DETECT", raising=False)
    site.describe(env, check_account=True)
    site.account_summary(env)
    assert _record(tmp_path) is None
    assert "not determined yet: mace site check" in site.describe(env)["account"]["source"]


def _submit(tmp, env):
    """A real mace submit (the fake sbatch queues it): ``--nosubmit`` is a dry run, which reads the record and
    never writes it (brief section 8.2; tests/test_px_acct_record_readonly.py), so the writer is checked here."""
    d = tmp / "decks"
    _deck(d, "m.d12", SP_D12)
    p = _mace(d, env, "submit", "m.d12")
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]


def test_a_submit_writes_a_missing_entry(tmp_path):
    """Through a real submit (until session 2.3: --nosubmit, now a dry run that never writes)."""
    env, fake = _cluster(tmp_path)
    _submit(tmp_path, env)
    assert fake.calls("sbatch")
    assert _record(tmp_path)["accounts"][KEY]["default"] == "lab_q"


def test_a_job_never_writes(tmp_path):
    """Through a real submit (until session 2.3: --nosubmit, which now never writes anywhere, so it would pass
    without the job rule)."""
    env, fake = _cluster(tmp_path, SLURM_JOB_ID="77", SLURM_JOB_ACCOUNT="lab_q")
    _submit(tmp_path, env)
    assert fake.calls("sbatch")
    assert _record(tmp_path) is None


def test_refresh_drops_the_entry_and_keeps_the_rest(tmp_path):
    env, _ = _cluster(tmp_path)
    _mace(tmp_path, env, "site", "check", "--no-sbatch")
    assert KEY in _record(tmp_path)["accounts"]
    _mace(tmp_path, env, "site", "--refresh")
    rec = _record(tmp_path)
    assert KEY not in rec.get("accounts", {}) and "codes" in rec


def test_no_record_with_site_config_none(tmp_path):
    env, _ = _cluster(tmp_path, MACE_SITE_CONFIG="none")
    _mace(tmp_path, env, "site", "check", "--no-sbatch")
    assert _record(tmp_path) is None
    assert versions.store_section("accounts", KEY, {"accounts": []}, env)[0] is None


def test_store_keeps_sections_it_does_not_write(tmp_path):
    env = {"MACE_SITE_CONFIG": str(tmp_path / "site.toml")}
    versions.store_section("accounts", KEY, {"accounts": ["lab_q"], "default": "lab_q"}, env)
    versions.store({}, env)
    data = versions.stored(env)
    assert data["accounts"][KEY]["accounts"] == ["lab_q"] and data["schema"] == versions.SCHEMA
    data["pinned"] = {"crystal": "23"}
    (tmp_path / versions.RECORD).write_text(json.dumps(data))
    versions.store_section("accounts", "other/tester", {"accounts": []}, env)
    data = versions.stored(env)
    assert data["pinned"] == {"crystal": "23"} and set(data["accounts"]) == {KEY, "other/tester"}
    versions.store_section("accounts", KEY, None, env)
    assert set(versions.stored(env)["accounts"]) == {"other/tester"}


WRITER = r"""
import sys
sys.path.insert(0, sys.argv[1])
from mace.codes import versions
env = {"MACE_SITE_CONFIG": sys.argv[2]}
for i in range(int(sys.argv[4])):
    if sys.argv[3] == "codes":
        versions.store({}, env)
    else:
        versions.store_section("accounts", "c/u%d" % i, {"accounts": ["lab_q"]}, env)
"""


def test_two_writers_in_parallel_keep_both_sections(tmp_path):
    """A code-versions store and an account store at the same time (two processes, 40 writes each): every
    account entry survives the other writer's rewrites (the lock and the re-read; CRT M3)."""
    repo = str(Path(__file__).resolve().parent.parent)
    cfg = str(tmp_path / "site.toml")
    procs = [subprocess.Popen([sys.executable, "-c", WRITER, repo, cfg, kind, "40"])
             for kind in ("codes", "accounts")]
    assert [p.wait(timeout=120) for p in procs] == [0, 0]
    data = versions.stored({"MACE_SITE_CONFIG": cfg})
    assert "codes" in data and len(data["accounts"]) == 40


# ---------------------------------------------------------------- the rule and the precedence (8.3)
def test_nothing_set_writes_no_line_even_for_a_member_of_the_built_in_account(tmp_path):
    """Detection never writes a name: also when the associations hold the account 1.1.6 had built in."""
    env, fake = _cluster(tmp_path)
    builtin = site.DEFAULTS.get("account")
    if builtin:
        fake.update(assoc=["lab_q", builtin], default_account=builtin)
    text, _ = _script(tmp_path, env)
    assert _a_lines(text) == []


def test_a_workstation_writes_no_line(tmp_path):
    env = _env(tmp_path, PATH="/usr/bin:/bin", MACE_HOSTNAME="laptop")
    text, out = _script(tmp_path, env)
    assert _a_lines(text) == [] and "several SLURM accounts" not in out


def test_precedence_2_the_environment_wins_over_site_toml(tmp_path):
    env, _ = _cluster(tmp_path, toml='[slurm]\naccount = "lab_q"\n', MACE_SLURM_ACCOUNT="lab_q_long")
    text, _ = _script(tmp_path, env)
    assert _a_lines(text) == ["#SBATCH -A lab_q_long"]


@pytest.mark.parametrize("value,want", [("lab_q", "lab_q"), ("", None)])
def test_precedence_3_site_toml(tmp_path, value, want):
    env, _ = _cluster(tmp_path, toml=f'[slurm]\naccount = "{value}"\n')
    text, out = _script(tmp_path, env)
    assert _a_lines(text) == ([f"#SBATCH -A {want}"] if want else [])
    assert "several SLURM accounts" not in out


def test_precedence_4_inside_a_running_job(tmp_path):
    env, _ = _cluster(tmp_path, SLURM_JOB_ID="77", SLURM_JOB_ACCOUNT="lab_q_long")
    acct, status, _ = site.resolve_account(site.load(env), env)
    assert (acct, status) == ("lab_q_long", "job")
    env.pop("SLURM_JOB_ID")                     # the variable alone, outside a job, is not a job's account
    site._SLURM_MEMO.clear()
    assert site.resolve_account(site.load(env), env)[0] is None


def test_precedence_1_the_checks_own_account(tmp_path):
    env, _ = _cluster(tmp_path, toml='[slurm]\naccount = "lab_q"\n')
    r = _mace(tmp_path, env, "site", "check", "--no-sbatch", "--json", "--account", "lab_q_long")
    item = [i for i in json.loads(r.stdout)["items"] if i["item"] == "Account"][0]
    assert item["status"] == "ok" and item["detail"].startswith("lab_q_long is one of your SLURM accounts"), item


@pytest.mark.parametrize("shape", ["owner", "open_one_buyin", "open_two_buyins", "open_site"])
def test_several_accounts_nothing_chosen_note_once(tmp_path, shape):
    env, _ = _cluster(tmp_path, shape)
    text, out = _script(tmp_path, env)
    sh = _shape(shape)
    assert _a_lines(text) == []
    note = [l for l in out.splitlines() if "several SLURM accounts" in l]
    assert len(note) == 1, out[-3000:]
    assert f"({', '.join(sorted(sh['assoc']))})" in note[0]
    assert f"SLURM charges your default account ({sh['default_account']})" in note[0]
    assert "mace site set slurm.account <name>" in note[0]


def test_one_account_no_note(tmp_path):
    env, fake = _cluster(tmp_path)
    fake.update(assoc=["lab_q"], default_account="lab_q")
    text, out = _script(tmp_path, env)
    assert _a_lines(text) == [] and "several SLURM accounts" not in out


def test_unreadable_accounting_no_line_and_its_note(tmp_path):
    env, _ = _cluster(tmp_path, "unreadable")
    text, out = _script(tmp_path, env)
    assert _a_lines(text) == []
    assert out.count("SLURM accounting cannot be read here") == 1, out[-3000:]


def test_detection_off_reads_nothing_and_says_nothing(tmp_path):
    env, fake = _cluster(tmp_path)
    env["MACE_ACCOUNT_DETECT"] = "0"
    text, out = _script(tmp_path, env)
    assert _a_lines(text) == [] and "several SLURM accounts" not in out
    assert not [c for c in fake.calls("sacctmgr") if "assoc" in c["argv"] or "user" in c["argv"]]
    assert _record(tmp_path) is None


def test_mace_site_and_the_summary_name_the_default_and_the_date(tmp_path):
    env, _ = _cluster(tmp_path)
    _mace(tmp_path, env, "site", "check", "--no-sbatch")
    day = _record(tmp_path)["accounts"][KEY]["detected_at"][:10]
    r = _mace(tmp_path, env, "site")
    assert (f"Account:     (your SLURM default account, lab_q)  (detected {day}; mace site check updates it)"
            in r.stdout), r.stdout
    d = json.loads(_mace(tmp_path, env, "site", "--json").stdout)["account"]
    assert d["value"] is None and d["check"] == "several"
    assert d["detected"]["accounts"] == sorted(_shape("owner")["assoc"]) and d["detected"]["default"] == "lab_q"


WARN_ONE = ("only lab_q is outside slurm.general_accounts; if lab_q is an open account too, add it there (list "
            "every open account, scavenger and site-wide ones included)")


@pytest.mark.parametrize("general,warns", [('["open_q", "site_q"]', True), ('["open_q"]', False)])
def test_general_accounts_leaving_one_account_warns(tmp_path, general, warns):
    """open_q is the default; with open_q and site_q listed, lab_q is the only other account: warn, never fail."""
    env, _ = _cluster(tmp_path, "open_one_buyin", toml=f"[slurm]\ngeneral_accounts = {general}\n")
    r = _mace(tmp_path, env, "site", "check", "--no-sbatch", "--json")
    item = [i for i in json.loads(r.stdout)["items"] if i["item"] == "Account"][0]
    assert (item["status"], WARN_ONE in item["detail"]) == (("warn", True) if warns else ("ok", False)), item


# ---------------------------------------------------------------- isolation (8.8)
def test_a_marked_test_keeps_detection_and_a_record_outside_the_real_home():
    """This module is marked account_detect: MACE_ACCOUNT_DETECT is not set for it (tests/test_px_acct_isolation.py
    checks an unmarked module); the site record never resolves under the real home."""
    real = Path(os.path.expanduser("~")).resolve() / ".config" / "mace"
    p = versions.record_path()
    assert p is not None and real not in p.resolve().parents
    assert os.environ.get("MACE_ACCOUNT_DETECT") is None
