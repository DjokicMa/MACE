"""A name the property filter reads is read the same way by the filter's warning and by ``--units``: one resolver
(``mace.properties.select.stored_keys``). ``band_gap`` is the Database view's cell of the Key result family "gap"
(stored as ``band_fundamental_gap_ev`` for a BAND run): ``--filter "band_gap > 3.0"`` matches diamond, so it never
warns that no material stores it, and ``--units band_gap:meV`` shows that gap in meV.

On the example suite's diamond runs (OPT, SP, BAND, DOSS, TRANSPORT), recorded through ``mace analyze
--extract-properties`` (``mace_cli`` as a subprocess):
- ``mace/README.md``'s two filters on ``band_gap`` (rc 0, diamond listed, no warning);
- every Key result family name and every stored key of a family (``select.view_columns``) that the filter matches on
  this database: no warning (in process, the function the command calls), and ``--units NAME:UNIT`` never answers
  "no stored property";
- a name no material stores is still said (the warning stays for it).

Source of the expected values (V2): the suite's diamond BAND run stores ``band_fundamental_gap_ev`` 5.99113 eV
(its ``--units band_fundamental_gap_ev:meV`` line, 5991.13 meV, read at the base before this change), above 3 eV."""
import lzma
import shutil
import sqlite3
import subprocess
import sys

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

SUITE = REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond"


def _env(tmp):
    env = mace_env(tmp)
    for k in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH"):
        env.pop(k, None)
    return env


def _mace(cwd, env, *args):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *map(str, args)], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)


@pytest.fixture(scope="module")
def diamond(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("dia")
    work = tmp / "runs"
    for k in ("OPT", "SP", "BAND", "DOSS", "TRANSPORT"):
        dst = work / k
        dst.mkdir(parents=True)
        for f in (SUITE / k).iterdir():
            if f.is_file():
                if f.name.endswith(".xz"):
                    (dst / f.name[:-3]).write_bytes(lzma.decompress(f.read_bytes()))
                else:
                    shutil.copy(f, dst / f.name)
    env = _env(tmp)
    p = _mace(work, env, "analyze", "--extract-properties", ".")
    assert p.returncode == 0, (p.stdout + p.stderr)[-3000:]
    with sqlite3.connect(work / "materials.db") as c:
        assert c.execute("SELECT 1 FROM properties WHERE property_name = 'band_fundamental_gap_ev'").fetchone()
        assert not c.execute("SELECT 1 FROM properties WHERE property_name = 'band_gap'").fetchone()
    return work, env


@pytest.mark.parametrize("flt", ["band_gap > 3.0",
                                 "(formula LIKE 'C%' AND band_gap > 2) OR (space_group IN (227, 229) AND "
                                 "total_energy_ev < -500)"])
def test_the_readme_s_band_gap_filters_match_without_a_warning(diamond, flt):
    work, env = diamond
    p = _mace(work, env, "database", "--action", "query", "--filter", flt)
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-3000:]
    assert "No material stores" not in out, out[-3000:]
    assert "diamond" in out, out[-3000:]


def _matched(conn):
    from mace.properties import select
    names = sorted(set(select.view_columns()) | set(select.families()))
    return [n for n in names if select.rows_for(conn, [n])]


def test_every_name_the_filter_matches_is_not_called_unstored(diamond):
    from mace.database.query.filters import unknown_names
    work, _env_ = diamond
    with sqlite3.connect(work / "materials.db") as conn:
        matched = _matched(conn)
        assert "band_gap" in matched and "gap" in matched, matched
        warned = [n for n in matched if unknown_names(conn, [f"{n} IS NOT NULL"])]
        assert warned == [], warned
        assert unknown_names(conn, ["no_such_property_ev > 1"]) == ["no_such_property_ev"]


def test_units_read_every_name_the_filter_matches(diamond):
    from mace.properties import select, units as unit_rules
    work, env = diamond
    with sqlite3.connect(work / "materials.db") as conn:
        matched = _matched(conn)
        stored = dict(conn.execute("SELECT property_name, MAX(property_unit) FROM properties GROUP BY property_name"))
    refused = []
    for name in matched:
        key = next(k for k in select.stored_keys(name) if k in stored)
        got = unit_rules.info(key, stored[key])
        unit = next((u for u in unit_rules.units_of(got["dim"]) if u != got.get("unit_id")), None) \
            if got["convertible"] else "eV"
        p = _mace(work, env, "database", "--action", "properties", "--material-id", "diamond", "--units",
                  f"{name}:{unit}")
        if "no stored property" in p.stdout + p.stderr:
            refused.append(name)
    assert refused == [], refused


@pytest.mark.parametrize("name", ["band_gap", "gap", "band_fundamental_gap_ev"])
def test_band_gap_in_mev(diamond, name):
    """The stored key, its family and its display name convert the one stored gap alike (5991.13 meV: the
    stored key's own --units line at the base, where the other two were refused)."""
    work, env = diamond
    p = _mace(work, env, "database", "--action", "properties", "--material-id", "diamond", "--units", f"{name}:meV")
    out = p.stdout + p.stderr
    assert p.returncode == 0, out[-3000:]
    rows = [ln for ln in out.splitlines() if "Fundamental gap along the path" in ln]
    assert rows and rows[0].endswith(" 5991.13 meV"), rows or out[-3000:]
