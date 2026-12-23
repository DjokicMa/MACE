"""The Database explorer reads what the database stores, through the one row builder the Properties tab and the CLI
use (the repository rule: every property stored in materials.db and shown in the GUI, the GUI and the CLI in parity):

4. every calculation of the example database: the explorer's rows (``properties/run?db=&calc=``, the Properties
   tab's JSON) name exactly the stored keys (twins merged, never dropped), with ``rows.py``'s labels and units, and
   equal ``mace database --action properties --calc-id ID --json``;
5. Key results: each value is the stored value of the calculation it names (read here with SQL), from a type that
   gives it; ``mace database --action calculations --summary --json`` lists the same rows;
6. a property filter in the CLI's grammar gives the Materials view the materials ``mace database --action query
   --filter`` lists;
7. DB-10 / DB-12: hBN's layer group "LG 78 (p-6m2)" (number and symbol read here from its stored record), diamond's
   "SG 227 (Fd-3m)", the phonon runs "Phonon bands (FREQ)" and "Phonon DOS (FREQ)";
8. a QE output without its MACE record, stored by a folder build, records the method its pseudopotentials give.

The example database is built as a user gets it (`mace examples copy` + `mace examples hydrate`); the GUI is a real
`mace gui` server.
"""
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

import pytest

REPO = Path(__file__).resolve().parents[1]
CLI = REPO / "mace_cli"
DATA = Path(__file__).resolve().parent / "data"
TIMEOUT = 1200
sys.path.insert(0, str(Path(__file__).resolve().parent / "gui"))


def _env(root: Path, **extra) -> dict:
    e = {k: v for k, v in os.environ.items()
         if k not in ("COLORTERM", "TERM", "NO_COLOR", "MACE_HOME", "PYTHONPATH", "MACE_DOS_TEMPERATURE_K")}
    e.update(MACE_SITE_CONFIG=str(root / "site.toml"), MACE_FOLDER_SETTINGS="none", MPLBACKEND="Agg",
             XDG_DATA_HOME=str(root / "xdg-data"))
    e.update(extra)
    return e


def cli(root: Path, *args, check: bool = True) -> subprocess.CompletedProcess:
    p = subprocess.run([sys.executable, str(CLI), "--no-banner", *args], cwd=str(root), env=_env(root),
                       capture_output=True, text=True, timeout=TIMEOUT)
    if check:
        assert p.returncode == 0, p.stdout[-4000:] + p.stderr[-4000:]
    return p


def rows(db: Path, sql: str, args=()) -> list:
    with sqlite3.connect(str(db)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, args)]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    import guiharness as H
    root = tmp_path_factory.mktemp("db_gui_parity")
    cli(root, "examples", "copy", "suite")
    cli(root, "examples", "hydrate", "suite")
    proc, base, _ = H.start_server(root, root / "xdg", MACE_GUI_NO_WARMUP="1")
    try:
        yield root, root / "suite" / "materials.db", base
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def get(base, path):
    import p4util as U
    st, _, doc = U.req(base, "api/" + path)
    assert st == 200, (path, doc)
    return doc


DB = "suite/materials.db"


# --- 4 ---------------------------------------------------------------------------------------------------------------

def test_every_calculation_shows_its_stored_rows(app):
    from mace.properties import rows as R
    from mace.utils import property_keys
    root, db, base = app
    calcs = rows(db, "SELECT calc_id, code FROM calculations ORDER BY calc_id")
    per_code = {r["code"]: r["n"] for r in rows(db, "SELECT code, count(*) AS n FROM calculations GROUP BY code")}
    assert per_code == {"crystal": 107, "qe": 16, "lammps": 15} and len(calcs) == 138     # every code's example cells
    for c in calcs:
        cid = c["calc_id"]
        doc = get(base, f"properties/run?db={DB}&calc={quote(cid)}")
        assert doc["state"] == "db" and doc["calc"]["calc_id"] == cid
        stored = rows(db, "SELECT property_name, calc_id, material_id FROM properties WHERE calc_id = ? UNION ALL "
                          "SELECT property_name, calc_id, material_id FROM property_blobs WHERE calc_id = ?", (cid, cid))
        names = {r["property_name"] for r in property_keys.normalize_rows(stored)}
        shown = {r["name"] for r in doc["rows"]}
        assert shown == names, (cid, sorted(shown ^ names))
        # a merged twin is still a row, and the row it is merged into is there
        assert all(r["merged_into"] in shown for r in doc["rows"] if r.get("merged_into")), cid
        for r in doc["rows"]:
            ref = R.row(r["name"], None, None, r["unit"], None, None, None, {"code": c["code"]}, r["blob"], None)
            assert (r["label"], r["unit_text"]) == (ref["label"], ref["unit_text"]) or r["label"] == "HOMO", r
        cli_doc = json.loads(cli(root, "database", "--action", "properties", "--calc-id", cid, "--json",
                                 "--db-path", str(db)).stdout)
        assert cli_doc["rows"] == doc["rows"], cid


def test_a_calculation_whose_output_is_gone_still_shows_its_rows(app, tmp_path):
    root, db, base = app
    (c,) = rows(db, "SELECT calc_id, output_file FROM calculations WHERE output_file LIKE '%diamond_band.out'")
    before = get(base, f"properties/run?db={DB}&calc={quote(c['calc_id'])}")
    out = root / "suite" / c["output_file"]
    kept = tmp_path / out.name
    shutil.move(str(out), str(kept))
    try:
        doc = get(base, f"properties/run?db={DB}&calc={quote(c['calc_id'])}")
        assert doc["run"] == "" and doc["extract"] is None
        assert doc["rows"] == before["rows"]
    finally:
        shutil.move(str(kept), str(out))


def test_transport_and_modes_of_a_run_whose_files_are_gone(app, tmp_path):
    """The Calculation page's transport plot and mode table (db/x/plot) once the run's folder is emptied: the numbers
    the files gave, from the database (results.transport_data and freq.read_modes, the readers mace plotting uses)."""
    root, db, base = app
    for name, kind in (("diamond_transport.out", "transport"), ("hBN_transport.out", "transport"),
                       ("diamond_freq.out", "modes"), ("EC_freq.out", "modes")):
        (c,) = rows(db, "SELECT calc_id, output_file FROM calculations WHERE output_file LIKE ?", ("%" + name,))
        folder = (root / "suite" / c["output_file"]).parent
        url = f"db/x/plot?path={DB}&calc={quote(c['calc_id'])}&kind={kind}"
        here = get(base, url)
        assert here["source"] == "file", name
        kept = tmp_path / name
        shutil.copytree(folder, kept)
        for f in list(folder.iterdir()):
            if f.is_file():
                f.unlink()
        try:
            gone = get(base, url)
            assert gone["source"] == "database" and gone["file"] == here["file"], name
            if kind == "modes":
                assert gone["modes"] == here["modes"] and len(here["modes"]) in (6, 30), name
                continue
            assert here["file"] == name.replace(".out", ".SEEBECK.DAT") and gone["quantity"] == "SEEBECK"
            for c in ["avg"] + here["components"]:
                assert [b[c] for b in gone["blocks"]] == [b[c] for b in here["blocks"]], (name, c)
            assert [(t["name"], t["x"], t["y"]) for t in gone["traces"]] == \
                [(t["name"], t["x"], t["y"]) for t in here["traces"]], name
            assert (gone["xtitle"], gone["ytitle"], gone["temperature"]) == \
                (here["xtitle"], here["ytitle"], here["temperature"])
        finally:
            for f in kept.iterdir():
                if f.is_file():
                    shutil.copyfile(f, folder / f.name)


# --- 5 ---------------------------------------------------------------------------------------------------------------

#: the calculation types each Key result comes from (DB_UX_AUDIT §3.2: "gap (BAND, else DOSS)", moduli from
#: ELASTIC, B0 from EOS, ZPE and G from FREQ, ε∞ from CPHF/FREQ, PF/ZT from TRANSPORT, α and B(T) from QHA)
SOURCES = {"energy": {"OPT", "SP"}, "gap": {"BAND", "DOSS", "SP", "OPT"}, "direct_gap": {"BAND"}, "fermi": {"SP", "OPT"},
           "homo_lumo_gap": {"ORBITALS", "SP", "OPT"}, "a": {"OPT", "SP"}, "b": {"OPT", "SP"}, "c": {"OPT", "SP"},
           "volume": {"OPT", "SP"}, "area": {"OPT", "SP"}, "length": {"OPT", "SP"}, "density": {"OPT", "SP"},
           "bulk_modulus": {"ELASTIC"}, "eos_bulk_modulus": {"EOS"}, "shear_modulus": {"ELASTIC"},
           "youngs_modulus": {"ELASTIC"}, "zpe": {"FREQ"}, "gibbs": {"FREQ"}, "eps_inf": {"CPHF", "FREQ"},
           "m_e": {"BAND"}, "m_h": {"BAND"}, "pf_max": {"TRANSPORT"}, "zte_max": {"TRANSPORT"},
           "qha_alpha": {"QHA"}, "qha_bulk": {"QHA"}}


def test_key_results_are_the_stored_values_of_their_calculations(app):
    root, db, base = app
    n = 0
    for m in rows(db, "SELECT material_id FROM materials"):
        mid = m["material_id"]
        doc = get(base, f"db/x/material?path={DB}&id={quote(mid)}")
        keys = doc["key_results"]
        for k in keys["rows"]:
            (src,) = rows(db, "SELECT calc_type, status, material_id FROM calculations WHERE calc_id = ?",
                          (k["calc_id"],))
            assert src["material_id"] == mid and src["status"] == "completed", k
            assert src["calc_type"] in SOURCES[k["family"]], k
            (v,) = rows(db, "SELECT property_value FROM properties WHERE calc_id = ? AND property_name = ?",
                        (k["calc_id"], k["key"]))
            stored = v["property_value"]           # a Fermi energy: stored in Hartree, given in eV (CODATA 2018)
            assert k["value"] == (stored * 27.211386245988 if k["key"] == "fermi_energy_au" else stored), k
            # an energy is shown in eV, a Fermi energy stored in Hartree too (the HOMO of EC: fermi_energy_au)
            if k["family"] in ("energy", "gap", "direct_gap", "fermi", "homo_lumo_gap", "zpe", "gibbs"):
                assert k["unit_text"] == "eV", k
            n += 1
        cli_doc = json.loads(cli(root, "database", "--action", "calculations", "--material-id", mid, "--summary",
                                 "--json", "--db-path", str(db)).stdout)
        assert cli_doc == keys, mid
    assert n >= 40          # 8 materials, a dozen headline values for the fully computed ones
    text = cli(root, "database", "--action", "calculations", "--material-id", "diamond", "--summary",
               "--db-path", str(db)).stdout
    assert re.search(r"Band gap \.+ \S+ eV\s+BAND", text), text


# --- 6 ---------------------------------------------------------------------------------------------------------------

def _cli_query(root, db, *filters) -> set:
    args = []
    for f in filters:
        args += ["--filter", f]
    text = cli(root, "database", "--action", "query", *args, "--db-path", str(db)).stdout
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if set(ln.strip()) == {"-"})
    return {ln.split()[0] for ln in lines[start + 1:] if ln.strip() and not ln.startswith(("...", "Use"))}


@pytest.mark.parametrize("filters", [("band_gap > 3",), ("band_gap > 3", "space_group_number == 227"),
                                     ("density < 2.5",), ("(band_gap > 3) OR formula LIKE 'C%'",)])
def test_the_property_filter_is_the_cli_query(app, filters):
    root, db, base = app
    want = _cli_query(root, db, *filters)
    doc = get(base, f"db/page?path={DB}&limit=200&expr=" + quote("\n".join(filters)))
    assert {r["material_id"] for r in doc["rows"]} == want, (filters, want)
    assert doc["total"] == len(want)


# --- 7 ---------------------------------------------------------------------------------------------------------------

def test_symmetry_and_phonon_labels(app):
    root, db, base = app
    (hbn,) = rows(db, "SELECT metadata_json FROM materials WHERE material_id = 'hBN'")
    sym = json.loads(hbn["metadata_json"])["symmetry"]
    # the stored layer group and its symbol as CRYSTAL prints it ("P -6 M 2"); a layer group's lattice letter is
    # written in lower case (International Tables vol. E)
    assert sym["kind"] == "layer" and sym["number"] == 78
    lg = "LG 78 (" + sym["symbol"].replace(" ", "").lower() + ")"
    assert lg == "LG 78 (p-6m2)"
    page = {r["material_id"]: r for r in get(base, f"db/page?path={DB}&limit=200")["rows"]}
    assert page["hBN"]["symmetry"] == lg
    assert page["diamond"]["symmetry"] == "SG 227 (Fd-3m)"       # International Tables vol. A, No. 227
    assert page["hBN"]["dim_label"] == "2D (slab)" and page["diamond"]["dim_label"] == "3D (bulk)"
    assert page["EC"]["reduced_formula"] == "C3H4O3"              # carbon first, Hill order (round 140 "6B")
    assert page["bcu-f"]["formula_note"] == "no structure in this material's runs"
    labels = {c["type_label"] for c in get(base, f"db/x/material?path={DB}&id=diamond")["calculations"]}
    assert {"Phonon bands (FREQ)", "Phonon DOS (FREQ)", "FREQ"} <= labels, labels


# --- 8 ---------------------------------------------------------------------------------------------------------------

def _upf(element: str, functional: str) -> str:
    return (f'<UPF version="2.0.1">\n<PP_HEADER element="{element}" pseudo_type="NC" functional="{functional}" '
            f'z_valence="4.0"/>\n</UPF>\n')


def test_a_qe_run_without_its_record_keeps_its_method(tmp_path):
    fixture = "F27_handwritten_default_outdir"
    work = tmp_path / "hw" / "run"
    work.mkdir(parents=True)
    shutil.copyfile(DATA / "qe" / fixture / (fixture + ".pwi"), work / "job.pwi")
    shutil.copyfile(DATA / "qe" / fixture / (fixture + ".pwo"), work / "job.pwo")
    assert not (work / "job.mace.json").exists()
    (work / "pseudo").mkdir()
    # the UPF header's functional (QE's "PBE", XClib/qe_dft_list.f90 dft_full(7): sla+pw+pbx+pbc)
    (work / "pseudo" / "Si_std.upf").write_text(_upf("Si", "PBE"))
    cli(tmp_path, "analyze", "--extract-properties", "hw", "--db-path", "hw/materials.db", "--register")
    (row,) = rows(tmp_path / "hw" / "materials.db", "SELECT code, method_json FROM calculations")
    assert row["code"] == "qe" and row["method_json"], row
    assert json.loads(row["method_json"])["name"] == "PBE"


# --- the explorer's routes keep to the served folder -------------------------------------------------------------------

def test_the_explorer_reads_no_database_outside_the_folder(app, tmp_path):
    import os
    import p4util as U
    root, db, base = app
    outside = tmp_path / "outside"
    outside.mkdir()
    shutil.copyfile(db, outside / "secret.db")
    os.symlink(outside, root / "linkdir")
    try:
        for path in ("../outside/secret.db", str(outside / "secret.db"), "linkdir/secret.db", "%2e%2e/outside/secret.db"):
            for route in ("db/x/material?id=diamond", "db/x/calcs?sort=finished", "db/x/compare?calcs=a,b",
                          "properties/run?calc=x&db=" + quote(path, safe="%")):
                q = route if route.startswith("properties/") else f"{route}&path={quote(path, safe='%')}"
                st, _, r = U.req(base, "api/" + q)
                assert st in (400, 403, 404), (q, st, r)
    finally:
        (root / "linkdir").unlink()
