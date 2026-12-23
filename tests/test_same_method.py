"""One rule says whether two runs used the same method (mace.properties.same_method): the Database's compare and the
reference energies read it. The truth is CRYSTAL23's own energies (tests/data/same_method)."""
import csv
import itertools
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mace.properties import reference as RF, rows, same_method as SM  # noqa: E402
from mace.properties.defs import run_info  # noqa: E402

DATA = ROOT / "tests" / "data" / "same_method"
RUNS = list(csv.DictReader(open(DATA / "energies.tsv"), delimiter="\t"))


def _part(out, props=None, **kw):
    if props is None:
        text = out.read_text(errors="replace")
        props = {k: float(v[-1]) for k, v in (
            ("total_energy_au", re.findall(r"== SCF ENDED - CONVERGENCE ON ENERGY +E\(AU\) +(\S+)", text)),
            ("d3_dispersion_energy_au", re.findall(r"D3 DISPERSION ENERGY \(AU\) +(\S+)", text))) if v}
    return RF.Part(out.stem, props, output_file=out, **kw)


def test_two_runs_have_one_method_exactly_when_crystal_gives_one_energy(tmp_path):
    """Every pair of the measured single points of one molecule, from their decks. Exceptions, all
    on the safe side: a three-body term is zero for two atoms, own D3 parameters are not compared without the outputs'
    tables, and GRIMME's own D2 is never one method with the D3 module's."""
    methods = {}
    for r in RUNS:
        lines = r["input block 3"].split(" / ")
        (tmp_path / f"{r['run']}.d12").write_text("\n".join(["t", "MOLECULE", "1", "BASISSET", "POB-TZVP-REV2", *lines, "END"]) + "\n")
        out = tmp_path / f"{r['run']}.out"
        disp = r["with dispersion (Ha)"] != "-"
        methods[r["run"]] = SM.read(out, functional=run_info.functional("", out), basis=run_info.basis(out),
                                    energies={"d3": disp and "GRIMME" not in lines, "gcp": False, "srb": False}, text="")
    n = 0
    for a, b in itertools.combinations(RUNS, 2):
        if a["molecule"] != b["molecule"]:
            continue
        ea, eb = (float(x["SCF energy (Ha)" if x["with dispersion (Ha)"] == "-" else "with dispersion (Ha)"]) for x in (a, b))
        ma, mb = methods[a["run"]], methods[b["run"]]
        got = SM.compare(ma, mb, a["run"], b["run"])
        want = abs(ea - eb) < 5e-10
        if "pbe_grimme" in (a["run"], b["run"]):
            assert got.same is False              # its GRIMME energy is not one of the D3 module's
        elif a["molecule"] == "N2" and want and ma.dispersion != mb.dispersion:
            assert {ma.dispersion, mb.dispersion} in ({"D3BJ", "D3BJ-3B"}, {"D3ZERO", "D3ZERO-3B"}) and got.same is False
        elif ma.parameters != mb.parameters and ma.dispersion == mb.dispersion and ma.functional == mb.functional:
            assert got.same is None and "the D3 parameters are not compared" in got.unknown[0]
        else:
            assert got.same is want, (a["run"], b["run"], ea - eb, got)
        n += 1
    assert n > 300


@pytest.mark.parametrize("a, b, want", [
    ("co2_hse06d3", "co2_hse06_v4", None), ("pbe", "pbexc", None), ("pbe_v2", "pbe_v2s6", None),
    ("co2_hse06_v3", "co2_hse06_v4", "the dispersion correction differs: co2_hse06_v3 D3ZERO, co2_hse06_v4 D3BJ"),
    ("co2_hse06_v3", "co2_hse06d3", "the dispersion correction differs: co2_hse06_v3 D3ZERO, co2_hse06d3 D3BJ"),
    ("co2_hse06_abc", "co2_hse06_v4", "the dispersion correction differs: co2_hse06_abc D3BJ-3B, co2_hse06_v4 D3BJ"),
    ("opt_v3", "co2_hse06d3", "the dispersion correction differs: opt_v3 D3ZERO, co2_hse06d3 D3BJ"),
    ("co2_hse06", "co2_hse06_v4", "D3 dispersion is in co2_hse06_v4 and not in co2_hse06"),
    ("hse06_s8", "n2_hse06_v4", "the D3 parameters differ: hse06_s8 s8 1.5, n2_hse06_v4 s8 2.31"),
    ("co2_pbe0_v4", "co2_pbe0_pair_v4", "the D3 parameters differ: co2_pbe0_v4 s8 1.2177 a1 0.4145 a2 4.8593, "
     "co2_pbe0_pair_v4 s8 0.7875 a1 0.4289 a2 4.4407"),
    ("pbe", "pbe0_pair", "the functional differs: pbe PBE, pbe0_pair PBE/PBE HYBRID 25")])
def test_reference_energies_refuse_another_method(a, b, want, tmp_path):
    pair = [_part(DATA / f"{x}.out") for x in (a, b)]
    assert RF.check(*pair)[0] == ([want] if want else [])
    # the outputs alone say the same, where they print the form (an optimization with a block does not)
    for x in (a, b):
        shutil.copy(DATA / f"{x}.out", tmp_path)
    refuse, warn = RF.check(*(_part(tmp_path / f"{x}.out") for x in (a, b)))
    if want and "dispersion" in want and not a.startswith("opt"):
        assert refuse == [want]
    if a == "opt_v3":
        assert refuse == [] and "D3 version not recorded for opt_v3: extract again" in warn


@pytest.mark.parametrize("block, name", [
    ("HSE06 / SR-OMEGA / 0.2", "HSE06 SR-OMEGA 0.2"), ("HSE06-D3 / SR-OMEGA / 0.2", "HSE06-D3 SR-OMEGA 0.2"),
    ("B3LYP / NONLOCAL / 0.5 0.5", "B3LYP NONLOCAL 0.5 0.5"), ("LSRSH-PBE / 0.11 0.25 0.00001", "LSRSH-PBE 0.11 0.25 1e-05"),
    ("EXCHANGE / BECKE / CORRELAT / LYP / HYBRID / 20 / NONLOCAL / 0.9 0.81", "BECKE/LYP HYBRID 20 NONLOCAL 0.9 0.81")])
def test_a_record_that_changes_the_functional_is_in_its_name(block, name, tmp_path):
    (tmp_path / "x.d12").write_text("\n".join(["t", "DFT", "SPIN", *block.split(" / "), "XLGRID", "ENDDFT", "END"]) + "\n")
    assert run_info.functional("", tmp_path / "x.out") == name


def test_a_spin_orbit_run_is_another_method(tmp_path):
    deck = (ROOT / "tests" / "data" / "hpcc_116" / "soc" / "W_soc.d12").read_text()
    for name, text in (("soc", deck), ("scalar", deck.replace("TWOCOMPON\nSOC\nEND\n", ""))):
        (tmp_path / f"{name}.d12").write_text(text)
        (tmp_path / f"{name}.out").write_text("")
    soc, scalar = (_part(tmp_path / f"{x}.out", {"total_energy_au": -1.0}) for x in ("soc", "scalar"))
    assert RF.check(soc, scalar)[0] == ["soc is a two-component (spin-orbit) run and scalar is not"]
    assert RF.check(soc, soc)[0] == []


def test_a_quantum_espresso_spin_orbit_run_is_another_method(tmp_path):
    """pw.x's own energies of fcc Pt: noncollinear spins change nothing, lspinorb 0.26 Ry. Its output tells, else its
    input."""
    ry = {x: float(re.search(r"^! +total energy += +(\S+) Ry", (DATA / "qe" / f"{x}.pwo").read_text(), re.M).group(1))
          for x in ("pt_plain", "pt_noncolin", "pt_soc")}
    assert ry["pt_plain"] == ry["pt_noncolin"] and ry["pt_soc"] - ry["pt_plain"] == pytest.approx(0.2603, abs=1e-4)
    for x in ry:
        shutil.copy(DATA / "qe" / f"{x}.pwi", tmp_path)           # beside an output that stopped before its header
        (tmp_path / f"{x}.pwo").write_text("")
    for folder in (DATA / "qe", tmp_path):
        soc, plain, nc = (_part(folder / f"{x}.pwo", {"total_energy_au": ry[x] / 2, "dft_functional": "PBEsol"}, code="qe")
                          for x in ("pt_soc", "pt_plain", "pt_noncolin"))
        assert RF.check(soc, plain)[0] == ["pt_soc is a two-component (spin-orbit) run and pt_plain is not"]
        assert RF.check(nc, soc)[0] == ["pt_soc is a two-component (spin-orbit) run and pt_noncolin is not"]
        assert RF.check(nc, plain)[0] == []
    # the Database's compare, of rows as a build stores them
    runs = tmp_path / "runs"
    for x in ry:
        (runs / x).mkdir(parents=True)
        for e in (".pwi", ".pwo"):
            shutil.copy(DATA / "qe" / f"{x}{e}", runs / x)
    db = tmp_path / "m.db"
    _extract(tmp_path, db)
    with sqlite3.connect(db) as conn:
        for (cid,) in conn.execute("SELECT calc_id FROM calculations").fetchall():       # the pseudopotential is not here
            conn.execute("UPDATE calculations SET method_json = ?, method_fingerprint = 'f' WHERE calc_id = ?",
                         (json.dumps({"name": "PBEsol", "dispersion": None}), cid))
    ids = _ids(db)
    doc = _compare(db, "pt_soc", "pt_plain")
    said = f"{ids['pt_soc']} is a two-component (spin-orbit) run and {ids['pt_plain']} is not"
    assert doc["energies_comparable"] is False and said in doc["energy_note"] and said in doc["reason"], doc["energy_note"]
    assert not [r for r in doc["rows"] if r["energy"]]
    assert _compare(db, "pt_noncolin", "pt_plain")["energies_comparable"] is True


def test_a_run_without_its_deck_is_compared_by_the_printed_expression(tmp_path):
    shutil.copy(DATA / "pbe0_pair.out", tmp_path)
    shutil.copy(DATA / "pbexc.out", tmp_path)
    pbe = _part(DATA / "pbe.out")
    assert "the functional differs" in RF.check(pbe, _part(tmp_path / "pbe0_pair.out"))[0][0]
    refuse, warn = RF.check(pbe, _part(tmp_path / "pbexc.out"))
    assert refuse == [] and "the functional is not compared" in warn[0]


# --- a database -------------------------------------------------------------------------------------------------
NAMES = ("co2_hse06d3", "co2_hse06_v4", "co2_hse06_v3", "co2_hse06_abc")


def _extract(tmp, db):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME")}
    p = subprocess.run([sys.executable, str(ROOT / "mace_cli"), "analyze", "--extract-properties", str(tmp / "runs"), "--db-path",
                        str(db)], cwd=tmp, env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr


def _ids(db):
    with sqlite3.connect(db) as conn:
        return {Path(o).stem: c for c, o in conn.execute("SELECT calc_id, output_file FROM calculations")}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("same")
    for x in NAMES:
        (tmp / "runs" / x).mkdir(parents=True)
        for s in (".d12", ".out"):
            shutil.copy(DATA / f"{x}{s}", tmp / "runs" / x)
    _extract(tmp, tmp / "m.db")
    return tmp


def _compare(db, *names):
    ids = _ids(db)
    with sqlite3.connect(db) as conn:
        return rows.compare(conn, [ids[n] for n in names])


def _old(db):
    """The rows as an earlier MACE stored them: the functional's short name, no dispersion form."""
    with sqlite3.connect(db) as conn:
        for cid, text in conn.execute("SELECT calc_id, method_json FROM calculations").fetchall():
            m = dict(json.loads(text), dispersion=None)
            if "d3" not in cid_name(conn, cid):
                conn.execute("UPDATE calculations SET method_json = ?, method_fingerprint = 'old' WHERE calc_id = ?",
                             (json.dumps(m), cid))


def cid_name(conn, cid):
    return Path(conn.execute("SELECT output_file FROM calculations WHERE calc_id = ?", (cid,)).fetchone()[0]).stem


def test_a_database_stores_the_form_and_compares_by_it(built):
    db = built / "m.db"
    with sqlite3.connect(db) as conn:
        stored = {cid_name(conn, c): (json.loads(m)["dispersion"], f) for c, m, f in
                  conn.execute("SELECT calc_id, method_json, method_fingerprint FROM calculations")}
    assert {k: v[0] for k, v in stored.items()} == dict(zip(NAMES, ("D3BJ", "D3BJ", "D3ZERO", "D3BJ-3B")))
    assert stored["co2_hse06d3"][1] == stored["co2_hse06_v4"][1]
    one = _compare(db, "co2_hse06d3", "co2_hse06_v4")
    assert one["energies_comparable"] is True and one["energy_note"] is None
    two = _compare(db, "co2_hse06_v3", "co2_hse06_v4")
    assert two["energy_note"] == "Energies are not shown: the runs use different methods (HSE06-D3ZERO, HSE06-D3BJ)."
    assert not [r for r in two["rows"] if r["energy"]]


def test_an_old_row_is_read_from_its_deck_and_never_taken_as_equal(built, tmp_path):
    shutil.copytree(built / "runs", tmp_path / "runs")
    db = tmp_path / "m.db"
    _extract(tmp_path, db)
    _old(db)
    with sqlite3.connect(db) as conn:
        before = conn.execute("SELECT * FROM calculations ORDER BY calc_id").fetchall()
    # the decks are there: they tell
    assert _compare(db, "co2_hse06d3", "co2_hse06_v4")["energies_comparable"] is True
    assert "(HSE06-D3ZERO, HSE06-D3BJ)" in _compare(db, "co2_hse06_v3", "co2_hse06_v4")["energy_note"]
    # the files are gone: what is known is said, for equal names too
    (tmp_path / "runs").rename(tmp_path / "away")
    doc, ids = _compare(db, "co2_hse06_v3", "co2_hse06_v4"), _ids(db)
    both = f"{ids['co2_hse06_v3']} and {ids['co2_hse06_v4']}"
    assert doc["energies_comparable"] is False and not [r for r in doc["rows"] if r["energy"]]
    assert doc["energy_note"] == f"Energies are not shown: D3 version not recorded for {both}: extract again."
    assert {c["method"] for c in doc["calcs"]} == {"HSE06-D3 (version not recorded)"}
    with sqlite3.connect(db) as conn:
        found = {Path(p.output_file).stem: p for p in RF.candidates(conn)}
        refuse, warn = RF.check(found["co2_hse06d3"], found["co2_hse06_v4"])
        assert refuse == [] and "D3 version not recorded for co2_hse06_v4.out: extract again" in warn
        # reading changes no row
        assert conn.execute("SELECT * FROM calculations ORDER BY calc_id").fetchall() == before
    # extracting again records the form
    (tmp_path / "away").rename(tmp_path / "runs")
    _extract(tmp_path, db)
    with sqlite3.connect(db) as conn:
        assert {cid_name(conn, c): json.loads(m)["dispersion"] for c, m in conn.execute(
            "SELECT calc_id, method_json FROM calculations")} == dict(zip(NAMES, ("D3BJ", "D3BJ", "D3ZERO", "D3BJ-3B")))


def test_a_reaction_energy_of_two_forms_is_not_stored(tmp_path):
    """One molecule as product and reactant: 0 eV with one method; 1.2.0's preview stored 0.0138 eV for VERSION 3
    against VERSION 4, and refused HSE06-D3 against VERSION 4."""
    got = {}
    for run in ("co2_hse06_v3", "co2_hse06d3"):
        tmp = tmp_path / run
        (tmp / "runs").mkdir(parents=True)
        for s in (".d12", ".out"):
            shutil.copy(DATA / f"{run}{s}", tmp / "runs" / f"product{s}")
            shutil.copy(DATA / f"co2_hse06_v4{s}", tmp / "runs" / f"reactant{s}")
        db = tmp / "m.db"
        _extract(tmp, db)
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME")}
        p = subprocess.run([sys.executable, str(ROOT / "mace_cli"), "analyze", "--extract-properties", "--output-file",
                            str(tmp / "runs" / "product.out"), "--db-path", str(db), "--reference",
                            f"reactants={_ids(db)['reactant']}"], cwd=tmp, env=env, capture_output=True, text=True, timeout=300)
        assert p.returncode == 0, p.stdout + p.stderr
        with sqlite3.connect(db) as conn:
            energy = conn.execute("SELECT property_value FROM properties WHERE property_name = 'reaction_energy_ev'").fetchall()
            prov = [json.loads(r[0])["derived"]["reaction_energy"] for r in conn.execute(
                "SELECT property_value_text FROM properties WHERE property_name = 'extraction_provenance' AND calc_id = ?",
                (_ids(db)["product"],))][0]
        got[run] = (energy, prov.get("reason"))
    assert got["co2_hse06d3"][0] == [(pytest.approx(0, abs=1e-7),)], got
    assert got["co2_hse06_v3"] == ([], "not combined: the dispersion correction differs: product.out D3ZERO, reactant.out D3BJ")
