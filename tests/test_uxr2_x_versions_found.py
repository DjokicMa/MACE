"""The installed versions of CRYSTAL and Quantum ESPRESSO from the module system, and what ``mace codes`` and
``mace site check`` say when none is found.

``versions.module_hint`` asks ``envmodules.avail`` for a code's full module name ("CRYSTAL/23-intel-2023a"), and
``parse_avail`` kept only the lines that start with that name followed by "/": the line "CRYSTAL/23-intel-2023a"
never does, so a module that loads was never found. ``parse_avail`` now keeps a line equal to the name too (a bare
name keeps its own result). ``mace codes`` no longer says "not detected yet": it names the version MACE assumes and
the two ways to give it; ``mace site check``'s "Code versions" item names each code with what it found or why not.

No module system is needed: a ``module`` shell function passed in the environment answers ``module -t avail`` with
the terse listing of a module tree.
"""
import json

from mace.utils import envmodules

from test_cli_code_qe import child_env, mace

LISTING = "/x/modules/all:\nCRYSTAL/23-intel-2023a\nQuantumESPRESSO/7.4.1-foss-2023b\n"
#: the terse listing of ``module -t avail`` (Lmod prints its folder as a header line ending in ":")
FAKE_MODULE = "() {  if [ \"$2\" = avail ]; then printf '%s'; fi\n}" % LISTING.replace("\n", "\\n")
UNKNOWN = ("unknown (MACE assumes {ref}). mace site check detects it; docs/versions.md says how to pin it.")


def test_parse_avail_keeps_the_full_name():
    text = "/x/modules/all:\nCRYSTAL/23-intel-2023a\n"
    assert envmodules.parse_avail(text, "CRYSTAL/23-intel-2023a") == ["CRYSTAL/23-intel-2023a"]
    # a bare name: as before (every version of it)
    assert envmodules.parse_avail(text, "CRYSTAL") == ["CRYSTAL/23-intel-2023a"]
    assert envmodules.parse_avail(text + "CRYSTAL/17-intel-2020b(default)\n", "CRYSTAL") == [
        "CRYSTAL/23-intel-2023a", "CRYSTAL/17-intel-2020b"]
    # a longer name that only starts with the asked one is not it
    assert envmodules.parse_avail("CRYSTAL/23-intel-2023a-debug\n", "CRYSTAL/23-intel-2023a") == []


def _env(tmp_path, module=True):
    env = child_env(tmp_path, MACE_MODULES_NO_PROFILE="1", MACE_VERSION_PROBE="0")
    for k in [k for k in env if k.startswith(("LMOD", "MODULE", "BASH_FUNC_module"))]:
        env.pop(k)
    if module:
        env["BASH_FUNC_module%%"] = FAKE_MODULE
    return env


def _codes(env, cwd):
    r = mace(env, "codes", "--json", cwd=cwd)
    assert r.returncode == 0, r.stderr
    return {c["name"]: c for c in json.loads(r.stdout)["codes"]}


def _versions_item(env, cwd):
    r = mace(env, "site", "check", "--json", "--no-sbatch", cwd=cwd)
    rep = json.loads(r.stdout)
    return next(i for i in rep["items"] if i["item"] == "Code versions")


def test_site_check_finds_the_modules_and_mace_codes_shows_them(tmp_path):
    env = _env(tmp_path)
    item = _versions_item(env, tmp_path)
    assert "CRYSTAL 23" in item["detail"] and "module: CRYSTAL/23-intel-2023a" in item["detail"], item
    assert "QE 7.4.1" in item["detail"] and "module: QuantumESPRESSO/7.4.1-foss-2023b" in item["detail"], item
    rows = _codes(env, tmp_path)
    assert rows["crystal"]["installed"].startswith("23") and "CRYSTAL/23-intel-2023a" in rows["crystal"]["installed"]
    assert rows["qe"]["installed"].startswith("7.4.1"), rows["qe"]


def test_without_a_module_system_each_code_says_why(tmp_path):
    env = _env(tmp_path, module=False)
    item = _versions_item(env, tmp_path)
    parts = item["detail"].split("; ")
    assert "CRYSTAL: not found (no module system here)" in parts, item
    assert "QE: not found (no module system here)" in parts, item
    assert any(p.startswith("LAMMPS: ") for p in parts), item
    shown = mace(env, "codes", cwd=tmp_path)
    assert shown.returncode == 0, shown.stderr
    words = " ".join(shown.stdout.split())
    assert "yet" not in words
    assert UNKNOWN.format(ref="23 v1.0.1") in words and UNKNOWN.format(ref="7.4.1") in words, shown.stdout
