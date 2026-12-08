"""Going on with the lowest magnetic ordering of a material run in more than one code (MAG-SPEC §11.4; Marcus's
ruling of 2026-12-04: the user names the code). Energies of different codes are never ranked against each other:
``--select`` ranks only the table of the code ``--code`` names (MCP: ``code``), and the result names that table;
without it nothing is selected and the line names the tables and the ``--code`` choices; a code the material's
tables do not have is refused by name; a name MACE does not know is refused with the names it knows; one code with
two tables (here SP and OPT) is not ranked either, its line naming both.

The databases are tests/test_mag_h_rows.py's: the example suite's four magnetic studies (NiO and the CrI3
monolayer, each in CRYSTAL and in Quantum ESPRESSO, real runs), and its two Quantum ESPRESSO studies alone, built
with the suite's own folder build; the command runs as ``mace_cli`` subprocesses.
"""
import json
import sqlite3
import subprocess
import sys

import pytest

from conftest import REPO_ROOT
import test_mag_h_rows as R

MACE_CLI = REPO_ROOT / "mace_cli"
QE = ("qe/2-dense-3d/NiO/MAGNETIC", "qe/3-slab-2d/CrI3/MAGNETIC")
#: each code's study of each material in the suite
STUDY = {("crystal", "NiO"): "2-dense-3d/NiO/MAGNETIC/NiO", ("qe", "NiO"): "qe/2-dense-3d/NiO/MAGNETIC/NiO",
         ("crystal", "CrI3"): "3-slab-2d/CrI3/MAGNETIC/CrI3", ("qe", "CrI3"): "qe/3-slab-2d/CrI3/MAGNETIC/CrI3"}
QE_CAP = "Quantum ESPRESSO · PBE · PseudoDojo NC SR PBE v0.4.1 · SP"


@pytest.fixture(scope="module")
def dbs(tmp_path_factory):
    pytest.importorskip("ase")
    pytest.importorskip("spglib")
    tmp = tmp_path_factory.mktemp("orderings_code")
    real = R._copy_studies(tmp / "real")
    qe = R._copy_studies(tmp / "qe", QE)
    return {"real": R.build(real, tmp), "root_real": real, "qe": R.build(qe, tmp)}


def _orderings(db, mid):
    from mace.properties import rows
    with sqlite3.connect(str(db)) as conn:
        return rows.orderings(conn, mid)


def _sel(db, tmp_path, *args, check=True):
    p = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "database", "--action", "orderings",
                        "--db-path", str(db), *args], cwd=str(tmp_path), env=R._env(tmp_path), capture_output=True,
                       text=True, stdin=subprocess.DEVNULL, timeout=600)
    if check:
        assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    return p


def _alone(doc, code, rule="lowest"):
    """What ``rule`` selects from ``code``'s table alone (the material as if it had been run in that code only)."""
    from mace.properties import rows
    g, = [x for x in doc["groups"] if x["code"] == code]
    return g, rows.select_orderings({**doc, "groups": [g]}, rule)


def test_without_code_nothing_is_selected_and_the_line_names_the_tables_and_the_choice(dbs, tmp_path):
    from mace.properties import rows
    doc = _orderings(dbs["real"], "CrI3")
    assert [g["code"] for g in doc["groups"]] == ["crystal", "qe"]
    got = rows.select_orderings(doc, "lowest")
    assert got["selected"] == [] and got["group"] is None and not got.get("refused")
    line = (f"CrI3: 2 runs at CRYSTAL · PBESOL03C · SP and 2 at {QE_CAP}: not compared; runs of different codes are "
            "never ranked together: give --code crystal or --code qe to select from one code's table")
    assert got["lines"] == [line], got["lines"]
    d = tmp_path / "D"
    p = _sel(dbs["real"], tmp_path, "--select", "lowest", "--copy-to", str(d))
    assert line in p.stdout.splitlines()
    assert (f"NiO: 3 runs at CRYSTAL · HSESOL3C · SP and 4 at {QE_CAP}: not compared; runs of different codes are "
            "never ranked together: give --code crystal or --code qe to select from one code's table") in p.stdout
    # nothing is written, and the closing line does not say there was nothing to compare
    assert not d.exists()
    assert p.stdout.splitlines()[-1] == "Nothing was selected, so nothing was copied.", p.stdout


@pytest.mark.parametrize("mid", ["CrI3", "NiO"])
@pytest.mark.parametrize("code", ["crystal", "qe"])
def test_code_takes_the_lowest_of_that_codes_table_and_names_it(dbs, tmp_path, code, mid):
    """``--code`` ranks that code's table as if the material had been run in that code only: the same ordering's
    magnetic CIF, byte for byte from that code's study, the pointer naming it, the table named on the command's line
    and in the README."""
    from mace.magnetic import study
    doc = _orderings(dbs["real"], mid)
    g, alone = _alone(doc, code)
    oid = alone["selected"][0]["ordering"]
    d = tmp_path / "D"
    p = _sel(dbs["real"], tmp_path, "--material-id", mid, "--select", "lowest", "--code", code, "--copy-to", str(d))
    assert (f"{mid}: ranked within {g['caption']} (--code {code}); the runs of other codes are not ranked against "
            "it") in p.stdout.splitlines(), p.stdout
    src = dbs["root_real"] / STUDY[(code, mid)] / oid / f"{mid}.mcif"
    assert (d / f"{mid}.mcif").read_bytes() == src.read_bytes()
    found = study.find(d / f"{mid}.mcif")
    own = json.loads((src.parent.parent / study.STUDY_FILE).read_text(encoding="utf-8"))
    assert found[1]["id"] == oid and found[0].get("study") == own.get("study")
    assert f"{mid} ({g['caption']}):" in (d / "README.txt").read_text(encoding="utf-8")
    assert f"Selected 1 ordering of 1 material into {d}." in p.stdout


def test_energies_of_different_codes_are_never_ranked_together(dbs):
    """For each code of each material, every rule ranks exactly that code's table alone: the same runs, the same
    energies against that table's lowest, none of another code's."""
    from mace.properties import rows
    for mid in ("NiO", "CrI3"):
        doc = _orderings(dbs["real"], mid)
        for code in ("crystal", "qe"):
            for rule in ("lowest", "lowest:2", "within:1000", "all"):
                g, alone = _alone(doc, code, rule)
                got = rows.select_orderings(doc, rule, code=code)
                assert got["group"] == g["caption"]
                assert [(x["calc_id"], x["de_mev"]) for x in got["selected"]] == \
                    [(x["calc_id"], x["de_mev"]) for x in alone["selected"]], (mid, code, rule)
                assert {x["calc_id"] for x in got["selected"]} <= {r["calc_id"] for r in g["rows"]}
                assert got["warnings"] == alone["warnings"]


def test_one_code_for_every_material(dbs, tmp_path):
    d = tmp_path / "D"
    p = _sel(dbs["real"], tmp_path, "--select", "lowest", "--code", "qe", "--copy-to", str(d), "--sequence", "OPT,SP")
    assert sorted(x.name for x in d.iterdir()) == ["CrI3.mcif", "NiO.mcif", "README.txt", "magnetic_ordering.json",
                                                    "workflow_spec.json"]
    assert f"Selected 2 orderings of 2 materials into {d}." in p.stdout
    for mid in ("NiO", "CrI3"):
        oid = _alone(_orderings(dbs["real"], mid), "qe")[1]["selected"][0]["ordering"]
        assert (d / f"{mid}.mcif").read_bytes() == (dbs["root_real"] / STUDY[("qe", mid)] / oid /
                                                    f"{mid}.mcif").read_bytes()


def test_a_code_with_no_table_is_refused_by_name_and_a_matching_one_is_accepted(dbs, tmp_path):
    d = tmp_path / "D"
    p = _sel(dbs["qe"], tmp_path, "--material-id", "NiO", "--select", "lowest", "--code", "crystal", "--copy-to",
             str(d), check=False)
    assert p.returncode == 2, p.stdout + p.stderr
    assert p.stderr.strip().splitlines()[-1] == (f"mace database: NiO: no table of CRYSTAL (--code crystal); its "
                                                 f"table is {QE_CAP}: not selected")
    assert not d.exists()
    # every material refused: one sentence naming each
    p = _sel(dbs["qe"], tmp_path, "--select", "lowest", "--code", "CRYSTAL", "--copy-to", str(d), check=False)
    assert p.returncode == 2 and not d.exists()
    assert p.stderr.strip().splitlines()[-1] == (
        f"mace database: CrI3: no table of CRYSTAL (--code crystal); its table is {QE_CAP}: not selected; "
        f"NiO: no table of CRYSTAL (--code crystal); its table is {QE_CAP}: not selected")
    # the matching code: what --select lowest alone writes, and the line naming the table
    a, b = tmp_path / "A", tmp_path / "B"
    p = _sel(dbs["qe"], tmp_path, "--material-id", "NiO", "--select", "lowest", "--code", "qe", "--copy-to", str(a))
    _sel(dbs["qe"], tmp_path, "--material-id", "NiO", "--select", "lowest", "--copy-to", str(b))
    assert (a / "NiO.mcif").read_bytes() == (b / "NiO.mcif").read_bytes()
    assert f"NiO: ranked within {QE_CAP} (--code qe)" in p.stdout.splitlines()


@pytest.mark.parametrize("args, sentence", [
    (("--select", "lowest", "--code", "vasp", "--copy-to", "D"), "mace database: --code vasp: not a code MACE knows ("),
    (("--code", "qe"), "mace database: --code goes with --select RULE (the code whose table is ranked)"),
])
def test_refusals_of_the_option(dbs, tmp_path, args, sentence):
    p = _sel(dbs["qe"], tmp_path, *args, check=False)
    assert p.returncode == 2 and p.stderr.strip().splitlines()[-1].startswith(sentence), p.stderr
    assert not (tmp_path / "D").exists()
    if "vasp" in args:
        known = p.stderr.strip().splitlines()[-1]
        assert "crystal" in known and "qe" in known


def test_one_code_with_two_tables_is_not_ranked(dbs, tmp_path):
    """NiO with two OPT follow-ups of its Quantum ESPRESSO runs (tests/test_mag_h_rows.py's ``_with_opt``): the code
    holds an SP and an OPT table; ``--code qe`` names both and selects nothing (an optimized energy is never ranked
    against a single point); ``--code crystal`` still takes CRYSTAL's lowest."""
    from mace.properties import rows
    db, _ids = R._with_opt(dbs, tmp_path)
    doc = _orderings(db, "NiO")
    assert [(g["code"], g["calc_type"]) for g in doc["groups"]] == [("crystal", "SP"), ("qe", "SP"), ("qe", "OPT")]
    sp, opt = doc["groups"][1], doc["groups"][2]
    got = rows.select_orderings(doc, "lowest", code="qe")
    assert got["selected"] == [] and got["lines"] == [
        f"NiO: {len(sp['rows'])} runs at {sp['caption']} and {len(opt['rows'])} at {opt['caption']}: not compared"]
    none = rows.select_orderings(doc, "lowest")
    assert none["selected"] == [] and none["lines"][0].endswith(
        "give --code crystal or --code qe to select from one code's table")
    cr = rows.select_orderings(doc, "lowest", code="crystal")
    assert [x["ordering"] for x in cr["selected"]] == [x["ordering"] for x in _alone(doc, "crystal")[1]["selected"]]


def test_mcp_names_the_code_and_its_table(dbs, tmp_path):
    """MCP's ``db_material``: ``select`` with ``code`` takes that code's lowest and names its table (``group``);
    without ``code`` nothing, and its line names the choice."""
    import shutil
    from test_mag_h_database_cli import _mcp
    shutil.copy2(dbs["real"], tmp_path / "materials.db")
    doc = _orderings(dbs["real"], "CrI3")
    for code in ("crystal", "qe"):
        (got,), p = _mcp(tmp_path, [("db_material", {"material_id": "CrI3", "select": "lowest", "code": code})])
        g, alone = _alone(doc, code)
        assert got["selected"]["orderings"] == [alone["selected"][0]["ordering"]], p.stderr[-2000:]
        assert got["selected"]["group"] == g["caption"]
    (none,), p = _mcp(tmp_path, [("db_material", {"material_id": "CrI3", "select": "lowest"})])
    assert none["selected"]["orderings"] == [] and none["selected"]["group"] is None, p.stderr[-2000:]
    assert none["selected"]["lines"][-1].endswith("give --code crystal or --code qe to select from one code's table")
