"""P8-A2: the material-id pre-check for grammar names, the naming tokens setting (``[naming] tokens`` in
the profile and ``site.toml``, ``--name-tokens``) and its reader ``mace.config.naming`` (CORE contract §13,
N4 and N5; SPEC §5.7).

The pre-check gives a name in MACE's naming grammar the material of its name; every other name keeps the
legacy rule's id. The setting decides which parts new file names write; in 1.1.7 no CRYSTAL generator
writes grammar names (N6), so it changes no output yet. The corpus half of the id check skips without
the read-only ``test/`` corpus; run it under ``$RO``.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from corpus_golden import item_08
from helpers import MACE_CLI, REPO_ROOT, mace_env, minimal_env, run_mace
from test_core_naming import _corpus_names, _names_under

from mace.config import naming as naming_cfg
from mace.core import naming
from mace.database.materials import create_material_id_from_file
from mace.submission import site

GRAMMAR = "SOD_dft_crys_opt_HSEsol3c"


def _legacy_id(name, monkeypatch):
    """The id the legacy rule alone gives (the pre-check sees no grammar name)."""
    with monkeypatch.context() as m:
        m.setattr(naming, "parse_name", lambda *a, **k: None)
        return create_material_id_from_file(name)


# --- 1. the pre-check -----------------------------------------------------------------------------

@pytest.mark.parametrize("name", [GRAMMAR + ".out", GRAMMAR + ".d12", str(Path("runs") / "a" / (GRAMMAR + ".out"))])
def test_precheck_grammar_names(name, monkeypatch):
    # CORE §13 N1: the material is the tokens before the leftmost class/code/calc/method window
    # (dft, crys, opt, HSEsol3c), so "SOD"; N4(b): the legacy rule alone stops at "opt" and gives
    # "SOD_dft_crys", which is why the pre-check exists.
    assert create_material_id_from_file(name) == "SOD"
    assert _legacy_id(name, monkeypatch) == "SOD_dft_crys"


def test_precheck_material_with_underscore():
    # CORE §13 N1: the window starts at the first "dft" (token 2), so the material is "4LG" + "_" + "AA".
    assert create_material_id_from_file("4LG_AA_dft_crys_sp_PBE.out") == "4LG_AA"


def test_reduced_and_legacy_names_keep_the_legacy_rule(monkeypatch):
    # A reduced name (no code token) does not parse without its run record (CORE §13 N1), so the legacy
    # rule decides: SOD and dft are kept, "opt" is a calc type and stops it, so "SOD_dft".
    assert naming.parse_name("SOD_dft_opt_PBE") is None
    assert create_material_id_from_file("SOD_dft_opt_PBE.out") == "SOD_dft" == _legacy_id("SOD_dft_opt_PBE.out",
                                                                                           monkeypatch)
    # the function's own docstring examples (1.1.6 CRYSTAL names)
    assert create_material_id_from_file(
        "test1_opt_BULK_OPTGEOM_symm_CRYSTAL_OPT_symm_PBE-D3_POB-TZVP-REV2.d12") == "test1"
    assert create_material_id_from_file(
        "test3-RCSR-ums_BULK_OPTGEOM_TZ_symm_CRYSTAL_OPT_symm_PBE-D3_POB-TZVP-REV2.d12") == "test3-RCSR-ums"


# --- 2. the pre-check changes no existing id (N4(a); P8.md:74 "only if no id changes") --------------

def _check_same_ids(names, label, monkeypatch):
    now = [create_material_id_from_file(n) for n in names]
    with monkeypatch.context() as m:
        m.setattr(naming, "parse_name", lambda *a, **k: None)
        legacy = [create_material_id_from_file(n) for n in names]
    moved = [(n, a, b) for n, a, b in zip(names, legacy, now) if a != b]
    print("P8-A2 pre-check %s: %d names, %d ids moved" % (label, len(names), len(moved)))
    # F456-05's 13 suite final structures move to their run's id (tests/final_ids.py), and nothing else
    from final_ids import FINAL_ID_MOVES
    want = FINAL_ID_MOVES if label == "suite" else {}
    assert {n: (a, b) for n, a, b in moved} == want, "an existing name changes id (a stop; hand the list over): %r" % (
        [x for x in moved if want.get(x[0]) != x[1:]] or sorted(set(want) - {x[0] for x in moved}),)


@pytest.mark.parametrize("label,least", [("suite", 132), ("examples/gui", 12), ("tests/data", 113)])
def test_precheck_changes_no_repo_id(label, least, monkeypatch):
    names = item_08._suite_names(REPO_ROOT) if label == "suite" else _names_under(label)
    assert len(names) >= least
    _check_same_ids(names, label, monkeypatch)


def test_precheck_changes_no_corpus_id(monkeypatch):
    names = _corpus_names()
    assert len(names) >= 1673
    _check_same_ids(names, "corpus", monkeypatch)


# --- 3. the setting's sources (N5: flag > profile > site > legacy) ------------------------------------

def _sources(tmp, monkeypatch, *, profile=None, site_toml=None, flag=None):
    """An environment with the given profile value, site.toml text and flag carrier; returns the env
    for ``policy(env=...)`` (the profile is read from os.environ's XDG_CONFIG_HOME, as the GUI does)."""
    tmp.mkdir(parents=True, exist_ok=True)
    xdg = tmp / "xdg"
    (xdg / "mace").mkdir(parents=True, exist_ok=True)
    if profile is not None:
        (xdg / "mace" / "gui.json").write_text(json.dumps({"version": 2, "settings": {"naming.tokens": profile}}))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    monkeypatch.delenv(naming_cfg.FLAG_ENV, raising=False)
    extra = {}
    if site_toml is not None:
        (tmp / "site.toml").write_text(site_toml)
        extra["MACE_SITE_CONFIG"] = str(tmp / "site.toml")
    else:
        extra["MACE_SITE_CONFIG"] = "none"
    if flag is not None:
        extra[naming_cfg.FLAG_ENV] = flag
    return mace_env(tmp, **extra)


@pytest.fixture(autouse=True)
def _fresh_warnings(monkeypatch):
    monkeypatch.setattr(naming_cfg, "_WARNED", set())


def test_each_source_alone_gives_the_same_policy(tmp_path, monkeypatch):
    value = "material,calc,method"
    got = [naming_cfg.policy(env=_sources(tmp_path / "p", monkeypatch, profile=value)),
           naming_cfg.policy(env=_sources(tmp_path / "s", monkeypatch, site_toml='[naming]\ntokens = "%s"\n' % value)),
           naming_cfg.policy(env=_sources(tmp_path / "f", monkeypatch, flag=value))]
    assert [p.origin for p in got] == ["profile", "site", "flag"]
    # N5: an explicit list writes its slots in grammar order (SLOTS), material first
    assert {(p.mode, p.slots) for p in got} == {("list", ("material", "calc", "method"))}


def test_precedence(tmp_path, monkeypatch):
    toml = '[naming]\ntokens = "material,calc"\n'
    p = naming_cfg.policy(env=_sources(tmp_path / "a", monkeypatch, profile="auto", site_toml=toml, flag="full"))
    assert (p.mode, p.origin) == ("full", "flag")
    p = naming_cfg.policy(env=_sources(tmp_path / "b", monkeypatch, profile="auto", site_toml=toml))
    assert (p.mode, p.origin) == ("auto", "profile")
    p = naming_cfg.policy(env=_sources(tmp_path / "c", monkeypatch, site_toml=toml))
    assert (p.mode, p.slots, p.origin) == ("list", ("material", "calc"), "site")
    p = naming_cfg.policy(env=_sources(tmp_path / "d", monkeypatch))
    assert (p.mode, p.slots, p.origin) == ("legacy", (), "default")
    assert naming_cfg.describe(p) == "legacy (default)"


def test_bad_profile_warns_once_and_falls_to_site(tmp_path, monkeypatch, capsys):
    env = _sources(tmp_path, monkeypatch, profile="bogus", site_toml='[naming]\ntokens = "full"\n')
    for _ in range(2):
        p = naming_cfg.policy(env=env)
        assert (p.mode, p.origin) == ("full", "site")
    err = capsys.readouterr().err
    assert err.count("N5:") == 1 and "naming tokens in" in err and "using the next setting" in err, err


@pytest.mark.parametrize("toml,why", [('[naming]\ntokens = "bogus"\n', "N5:"),
                                      ('[naming]\ntokens = ""\n', "N5:"),
                                      ("[naming]\ntokens = 3\n", "must be a str")])
def test_bad_site_value_warns_and_falls_to_legacy(toml, why, tmp_path, monkeypatch, capsys):
    p = naming_cfg.policy(env=_sources(tmp_path, monkeypatch, site_toml=toml))
    assert (p.mode, p.origin) == ("legacy", "default")
    err = capsys.readouterr().err
    assert why in err and "using the next setting" in err, err


def test_non_str_profile_value_warns_and_falls_through(tmp_path, monkeypatch, capsys):
    p = naming_cfg.policy(env=_sources(tmp_path, monkeypatch, profile=3))
    assert (p.mode, p.origin) == ("legacy", "default")
    assert "must be a str" in capsys.readouterr().err


def test_bad_flag_raises(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match=r"^N5: "):
        naming_cfg.policy(env=_sources(tmp_path, monkeypatch, profile="full", flag="bogus"))


def test_describe():
    assert naming_cfg.describe(naming.token_policy(None, "full", None)) == "full (site.toml)"
    assert naming_cfg.describe(naming.token_policy("auto", None, None)) == "auto (profile)"
    assert naming_cfg.describe(naming.token_policy(None, None, "calc")) == \
        "material,calc (--name-tokens; %s)" % naming.MATERIAL_ADDED


def test_naming_table_is_not_unknown_to_site(tmp_path):
    (tmp_path / "site.toml").write_text('[slurm]\naccount = "grp_a"\n\n[naming]\ntokens = "legacy"\n')
    s = site.load(mace_env(tmp_path, MACE_SITE_CONFIG=str(tmp_path / "site.toml")))
    assert s.account == "grp_a"
    assert not any("unknown" in w for w in s.warnings), s.warnings


# --- 4. --name-tokens ------------------------------------------------------------------------------

def _cli_env(tmp):
    env = mace_env(tmp)
    env.pop(naming_cfg.FLAG_ENV, None)
    return env


def test_cli_flag_values(tmp_path):
    env = _cli_env(tmp_path)
    # A-7: the folded-command check takes the first word without a dash ("full" here); no folded command
    # is named "full", so the flag's value passes through it as --theme's does.
    for argv in (["--name-tokens", "full", "version"], ["--name-tokens=material,calc,method", "version"]):
        r = run_mace(*argv, cwd=tmp_path, env=env)
        assert r.returncode == 0, (argv, r.stderr)
    r = run_mace("--name-tokens", "bogus", "version", cwd=tmp_path, env=env)
    assert r.returncode == 2 and "N5:" in r.stderr, (r.returncode, r.stderr)
    for argv in (["--name-tokens"], ["--name-tokens", "--theme", "mono", "version"]):
        r = run_mace(*argv, cwd=tmp_path, env=env)
        assert r.returncode == 2 and "--name-tokens requires a value" in r.stderr, (argv, r.returncode, r.stderr)


def test_cli_help_lists_the_flag():
    r = subprocess.run([sys.executable, str(MACE_CLI), "--help"], cwd=str(REPO_ROOT), capture_output=True,
                       text=True, timeout=120, stdin=subprocess.DEVNULL, env=minimal_env(COLUMNS="80"))
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.lstrip().startswith("--name-tokens"))
    entry = [lines[start]] + [ln for ln in lines[start + 1:start + 4] if ln.startswith(" " * 6)]
    assert all(len(ln) <= 80 for ln in entry), entry


PROBE = """import os, runpy, subprocess, sys
sys.argv = [{cli!r}, "--no-banner", "--name-tokens", "full", "version"]
try:
    runpy.run_path({cli!r}, run_name="__main__")
except SystemExit as exc:
    assert not exc.code, exc.code
child = subprocess.run([sys.executable, "-c", "import os; print(os.environ.get('MACE_NAME_TOKENS'))"],
                       capture_output=True, text=True)
print("CHILD=" + child.stdout.strip())
"""


def test_cli_flag_reaches_child_processes(tmp_path):
    r = subprocess.run([sys.executable, "-c", PROBE.format(cli=str(MACE_CLI))], cwd=str(REPO_ROOT),
                       env=_cli_env(tmp_path), capture_output=True, text=True, timeout=120,
                       stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
    assert "CHILD=full" in r.stdout.splitlines(), r.stdout


# --- 5. nothing of this at startup (tests/test_startup_imports.py's pattern) ----------------------------

def test_no_startup_import():
    r = subprocess.run([sys.executable, "-X", "importtime", str(MACE_CLI), "--help"], cwd=str(REPO_ROOT),
                       capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL, env=minimal_env())
    assert r.returncode == 0, r.stderr[-2000:]
    names = {ln.split("|")[-1].strip() for ln in r.stderr.splitlines() if ln.startswith("import time:")}
    assert len(names) > 20, "no import tree read from -X importtime"
    assert not names & {"mace.config.naming", "mace.core.naming"}, sorted(names & {"mace.config.naming",
                                                                                  "mace.core.naming"})
