"""``mace codes CODE``, ``mace codes --features`` and the "Features:" line of ``mace codes``: what this build of a
code runs, feature by feature (round 229, item 9 (a) and (b)).

``mace codes`` named each code's installed and reference versions and the calculation types it runs, but not what an
older build or a build without a package runs: that was told one feature at a time, as a note or a refusal when a
calculation was set up. ``mace codes CODE`` now prints one table per group ("Calculation types", "Methods",
"Keywords") with the columns Feature, Status here and Note, one line per row of the code's version table; ``--json``
gives the same rows. The status is one of five: validated, checked, untested (the table's words for the installed
version), "needs <code> <version>" (the row's version is above the installed one) and "not in this build" (the
recorded build lacks what the row requires). Plain ``mace codes`` gains one "Features:" line per code with the counts,
and ``--features`` prints the three tables in one output.

Every case runs ``mace_cli`` in a subprocess with its own site file; a version is pinned or recorded in the
``site_detected.json`` beside it (``docs/versions.md``, "Which version is installed"), or found by ``mace site check``
through the suite's fake module list.
"""
import json
import re

import pytest

from mace import codes

from test_cli_code_qe import child_env, mace
from test_uxr2_w1_ui import _lines, _mace, _pty_run
from test_uxr2_x_versions_found import _env as _module_env

GROUPS = ("Calculation types", "Methods", "Keywords")
HEAD = ("Feature", "Status here", "Note")
REFERENCE_LINE = "  Status here is for the reference version: no installed version is known."


def _env(tmp_path, record=None):
    env = child_env(tmp_path, MACE_VERSION_PROBE="0", MACE_MODULES_NO_PROFILE="1")
    for k in [k for k in env if k.startswith(("LMOD", "MODULE", "BASH_FUNC_module"))]:
        env.pop(k)
    if record is not None:
        (tmp_path / "site_detected.json").write_text(json.dumps(dict({"schema": "mace.site_detected/1", "codes": {},
                                                                       "pinned": {}}, **record)), encoding="utf-8")
    return env


def _ok(env, cwd, *args):
    r = mace(env, *args, cwd=cwd)
    assert r.returncode == 0, (args, r.stdout, r.stderr)
    return r.stdout


def _cells(line):
    return re.split(r" {2,}", line.strip())


def _table(text, group):
    """The rows of one group's table in a piped text: [[feature, status, note?], ...]."""
    lines = text.splitlines()
    i = lines.index(group)
    assert _cells(lines[i + 1]) == list(HEAD), lines[i:i + 2]
    out = []
    for ln in lines[i + 2:]:
        if not ln.strip():
            break
        out.append(_cells(ln))
    return out


def _rows_by_feature(text):
    out = {}
    for g in GROUPS:
        if g in text.splitlines():
            for cells in _table(text, g):
                out[cells[0]] = cells
    return out


def _count(code):
    return len(codes.get(code).capabilities.versions.features)


def test_codes_qe_prints_the_three_groups_one_line_per_row(tmp_path):
    text = _ok(_env(tmp_path), tmp_path, "codes", "qe")
    lines = text.splitlines()
    assert lines[0] == "Quantum ESPRESSO (qe)", lines[:5]
    assert REFERENCE_LINE in lines, lines[:6]
    at = [lines.index(g) for g in GROUPS]
    assert at == sorted(at), at
    rows = sum((_table(text, g) for g in GROUPS), [])
    assert len(rows) == _count("qe") == 24
    assert {r[1] for r in rows} == {"validated"}                     # no installed version: as on the reference
    names = [r[0] for r in rows]
    assert "SP" in names and "r2SCAN" in names and "diagonalization = 'ppcg'" in names
    assert "starting_magnetization of 1 or more" in names and "the closed spin mode" in names


def test_json_rows_equal_the_text_rows(tmp_path):
    env = _env(tmp_path)
    data = json.loads(_ok(env, tmp_path, "codes", "qe", "--json"))
    assert data["schema"] == "mace.codes.features/1"
    assert (data["code"], data["installed"], data["reference"]) == ("qe", None, "7.4.1")
    assert [list(r) for r in data["rows"]] == [["id", "group", "feature", "status", "note"]] * len(data["rows"])
    text = _ok(env, tmp_path, "codes", "qe")
    shown = sum(([[g] + c for c in _table(text, g)] for g in GROUPS), [])
    assert shown == [[r["group"], r["feature"], r["status"]] + ([r["note"]] if r["note"] else [])
                     for r in data["rows"]]
    # --list with a code means text
    assert _ok(env, tmp_path, "codes", "qe", "--list") == text


def test_crystal_17_needs_crystal_23_for_19_rows(tmp_path):
    env = _env(tmp_path, {"pinned": {"crystal": "17 v1.0.2"}})
    text = _ok(env, tmp_path, "codes", "crystal")
    assert "  Installed: 17 v1.0.2 (reported)" in text.splitlines()
    assert REFERENCE_LINE not in text
    rows = _rows_by_feature(text)
    assert len(rows) == _count("crystal") == 41
    needs = {f: r for f, r in rows.items() if r[1].startswith("needs")}
    assert len(needs) == 19 and {r[1] for r in needs.values()} == {"needs CRYSTAL 23"}, needs
    assert needs["r2SCAN"][2] == "CRYSTAL 23 added the r2SCAN functional"
    assert rows["QHA"][1] == "checked" and rows["XFAC"][1] == "untested" and rows["CAM-B3LYP"][1] == "untested"
    data = json.loads(_ok(env, tmp_path, "codes", "crystal", "--json"))
    assert data["installed"] == "17 v1.0.2"
    assert sum(r["status"] == "needs CRYSTAL 23" for r in data["rows"]) == 19


def test_a_lammps_build_without_the_molecule_packages(tmp_path):
    record = {"codes": {"lammps": {"version": "2Aug2023_update2", "source": "binary", "module": None, "build": None,
                                   "features": ["pkg:KSPACE", "pair:lj/cut"]}}}
    text = _ok(_env(tmp_path, record), tmp_path, "codes", "lammps")
    rows = _rows_by_feature(text)
    assert len(rows) == _count("lammps") == 3
    assert rows["UFF"][1:] == rows["UFF4MOF"][1:] == [
        "not in this build", "needs a LAMMPS build with pkg:EXTRA-MOLECULE, pkg:MOLECULE"]
    assert rows["thermo_modify colname"][1] == "validated"
    assert "  Status here is for the reference version, which is the installed one." in text.splitlines()
    listing = _ok(_env(tmp_path, record), tmp_path, "codes")
    assert "    Features: 1 validated, 2 not available on this build (mace codes lammps)" in listing.splitlines()


def test_an_older_qe_reads_checked_where_the_table_says_so(tmp_path):
    env = _env(tmp_path, {"pinned": {"qe": "7.2"}})
    rows = _rows_by_feature(_ok(env, tmp_path, "codes", "qe"))
    assert rows["SP"][1] == rows["OPT"][1] == "checked"
    assert {r[1] for f, r in rows.items() if f not in ("SP", "OPT")} == {"untested"}
    lines = _ok(env, tmp_path, "codes").splitlines()
    assert "    Features: 2 checked, 22 untested (mace codes qe)" in lines, lines


def _features_lines(text):
    return [ln for ln in text.splitlines() if ln.startswith("    Features: ")]


def _numbers(line):
    return [int(n) for n in re.findall(r"(\d+) (?:validated|checked|untested|not available)", line)]


def test_mace_codes_prints_one_features_line_per_code(tmp_path):
    lines = _features_lines(_ok(_env(tmp_path), tmp_path, "codes"))
    assert lines == ["    Features: 41 validated (mace codes crystal)", "    Features: 24 validated (mace codes qe)",
                     "    Features: 3 validated (mace codes lammps)"]
    # the suite's module list: CRYSTAL/23-intel-2023a reads as "23", not the reference "23 v1.0.1"
    env = _module_env(tmp_path)
    r = mace(env, "site", "check", "--json", "--no-sbatch", cwd=tmp_path)
    assert "CRYSTAL 23" in r.stdout, r.stdout + r.stderr
    lines = _features_lines(_ok(env, tmp_path, "codes"))
    assert lines[0] == "    Features: 19 validated, 22 untested (mace codes crystal)", lines
    for line, code in zip(lines, ("crystal", "qe", "lammps")):
        assert sum(_numbers(line)) == _count(code), line
    data = json.loads(_ok(env, tmp_path, "codes", "--json"))
    feats = {c["name"]: c["features"] for c in data["codes"]}
    assert feats["crystal"] == {"validated": 19, "checked": 0, "untested": 22, "needs_version": 0, "not_in_build": 0}


def test_codes_features_holds_the_three_tables(tmp_path):
    env = _env(tmp_path, {"pinned": {"crystal": "17 v1.0.2"}})
    text = _ok(env, tmp_path, "codes", "--features")
    lines = text.splitlines()
    heads = [lines.index(h) for h in ("CRYSTAL23 (crystal)", "Quantum ESPRESSO (qe)", "LAMMPS (lammps)")]
    assert heads == sorted(heads), heads
    for code, h in zip(("crystal", "qe", "lammps"), heads):
        assert text.split("\n\n\n")[heads.index(h)].rstrip("\n") == _ok(env, tmp_path, "codes", code).rstrip("\n")
    docs = json.loads(_ok(env, tmp_path, "codes", "--features", "--json"))
    assert [d["code"] for d in docs] == ["crystal", "qe", "lammps"]
    assert [len(d["rows"]) for d in docs] == [41, 24, 3]
    assert docs[0] == json.loads(_ok(env, tmp_path, "codes", "crystal", "--json"))


def test_an_unknown_code_names_the_nearest(tmp_path):
    env = _env(tmp_path)
    r = mace(env, "codes", "qee", cwd=tmp_path)
    assert (r.returncode, r.stdout, r.stderr) == (2, "", "mace codes: unknown code 'qee'. Nearest: qe.\n")
    r = mace(env, "codes", "nope", cwd=tmp_path)
    assert r.returncode == 2 and r.stdout == "" and r.stderr.startswith("mace codes: unknown code 'nope'."), r.stderr
    r = mace(env, "codes", "qe", "lammps", cwd=tmp_path)            # a second code: argparse, as before
    assert r.returncode == 2 and "unrecognized arguments: lammps" in r.stderr, r.stderr


def _env_pty(tmp_path, record=None):
    env = _env(tmp_path, record)
    for k in ("COLUMNS", "COLORTERM", "TERM", "NO_COLOR"):
        env.pop(k, None)
    return env


@pytest.mark.parametrize("cols", [80, 120])
@pytest.mark.parametrize("args", [("codes", "crystal"), ("codes", "qe"), ("codes", "--features")])
def test_tables_fit_79_columns_on_a_terminal(tmp_path, args, cols):
    env = _env_pty(tmp_path, {"pinned": {"crystal": "17 v1.0.2", "qe": "7.2"}})
    text, _, status = _pty_run(_mace(*args), cols, env, str(tmp_path))
    lines = _lines(text)
    assert status == 0 and len(lines) > 10, text
    assert max(len(ln) for ln in lines) <= 79, [ln for ln in lines if len(ln) > 79]
    piped = _ok(env, tmp_path, *args)
    assert max(len(ln) for ln in piped.splitlines()) > 79       # a pipe gets each row whole
