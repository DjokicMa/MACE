"""The 1.1.7 CRYSTAL property kinds in the GUI, as the CLI and the database have them (FIX-P456l).

R456-F-2 (DB = GUI = CLI): the GUI's COOP/COHP routes take the quantity, as ``mace plotting --coop-quantity``: the
file route (``dos?path=&coop=``) and the database route (``db/x/plot?…&kind=dos&coop=``) give the −COHP curves
``mace plotting --coop`` draws (``f25.coop_curves``, which ``handlers/coop.py`` calls) and the database stores
(``arrays.stored_coop``), for the example suite's COOP runs, from the file and with the file gone.

R456-F-1: the GUI's figure builder (``docs/bandfig.js``, run in node as tests/test_plotly_bands.py runs it) draws a
COOP/COHP payload on one signed axis whatever its spin and the DOS spin setting: the range of ``mace plotting
--coop`` (1.08 × the largest value in the window, both signs), no mirrored tick labels, no "down ↓ / ↑ up" words,
β drawn with its own sign in spin down's line style; a DOS keeps its mirrored axis.
"""
import json
import lzma
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

import pytest

from conftest import REPO_ROOT

sys.path.insert(0, str(Path(__file__).resolve().parent / "gui"))

MACE_CLI = REPO_ROOT / "mace_cli"
DATA = REPO_ROOT / "tests" / "data" / "cry_prop"
DB = "suite/materials.db"
COOP_RUNS = ("diamond_coop", "hBN_coop", "polyacetylene_coop")


def _cli(cwd, *args):
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR")}
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=cwd, capture_output=True,
                       text=True, timeout=600, env=env)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    """The example suite as a user gets it (`mace examples copy` + `mace examples hydrate`), served by `mace gui`."""
    import guiharness as H
    root = tmp_path_factory.mktemp("fix_p456l_suite")
    _cli(root, "examples", "copy", "suite")
    _cli(root, "examples", "hydrate", "suite")
    proc, base, _ = H.start_server(root, root / "xdg", MACE_GUI_NO_WARMUP="1")
    try:
        yield root, root / "suite" / "materials.db", base
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def _get(base, path, status=200):
    import p4util as U
    st, _, doc = U.req(base, "api/" + path)
    assert st == status, (path, st, doc)
    return doc


def _coop_calcs(db):
    with sqlite3.connect(str(db)) as conn:
        got = {Path(o).name[:-len(".out")]: (c, o) for c, o in conn.execute(
            "SELECT calc_id, output_file FROM calculations WHERE output_file LIKE '%_coop.out'")}
    assert set(COOP_RUNS) <= set(got), sorted(got)
    return got


def _curves(payload):
    return [{"label": p["label"], "up": p["up"], "down": p["down"]} for p in payload["projections"]]


def test_the_routes_give_cohp_as_mace_plotting_and_the_database_have_it(suite):
    from mace.database import arrays
    from mace.plotting import f25
    root, db, base = suite
    calcs = _coop_calcs(db)
    seen = {}
    for stem in COOP_RUNS:
        calc_id, out = calcs[stem]
        f = (Path(out) if Path(out).is_absolute() else db.parent / out).with_name(stem + ".f25")   # relative: to the db
        assert f.is_file(), f
        rel = quote(f.relative_to(root).as_posix())
        data = f25.read_coop(f, db="none")            # the file alone, as mace plotting --coop reads it
        assert set(data["quantities"]) == {"COOP", "COHP"}, stem
        cli = f25.coop_curves(data, "COHP")           # what handlers/coop.py render() draws for --coop-quantity cohp
        stored = arrays.stored_coop(f, str(db))       # what materials.db holds
        assert [c["up"] for c in cli] == [[-v for v in a] for a in stored["quantities"]["COHP"]["alpha"]]
        by_file = _get(base, f"dos?path={rel}&coop=COHP")
        by_db = _get(base, f"db/x/plot?path={DB}&calc={quote(calc_id)}&kind=dos&coop=COHP")
        for d in (by_file, by_db):
            assert d["coop"] == "COHP" and d["axis_title"] == "−COHP", stem
            assert d["name"] == f"{stem}.f25 · −COHP"
            assert d["notes"] == ["−COHP > 0: bonding, −COHP < 0: antibonding (COHP drawn with its sign reversed)"]
            assert d["energy"] == data["energy_ev"] and _curves(d) == cli, stem
        # no quantity asked: COOP, as before
        plain = _get(base, f"dos?path={rel}")
        assert plain["coop"] == "COOP" and _curves(plain) == f25.coop_curves(data, "COOP")
        assert _get(base, f"db/x/plot?path={DB}&calc={quote(calc_id)}&kind=dos")["coop"] == "COOP"
        seen[stem] = (calc_id, f, cli)
    # a quantity that is not one: refused by name
    calc_id, f, _ = seen["diamond_coop"]
    bad = _get(base, f"dos?path={quote(f.relative_to(root).as_posix())}&coop=ICOHP", status=400)
    assert "coop is COOP or COHP" in json.dumps(bad, ensure_ascii=False)
    # the fort.25 files gone: the database route and mace plotting --coop --db give the same −COHP curves
    for stem, (calc_id, f, cli) in seen.items():
        f.unlink()
        gone = _get(base, f"db/x/plot?path={DB}&calc={quote(calc_id)}&kind=dos&coop=COHP")
        assert gone["source"] == "database" and gone["coop"] == "COHP" and _curves(gone) == cli, stem
        r = _cli(f.parent, "plotting", "--coop", f.name, "--coop-quantity", "cohp", "--format", "png",
                 "--db", str(db))
        assert f"Generated: {stem}.COHP.png" in r.stdout and (f.parent / f"{stem}.COHP.png").is_file(), r.stdout


# --- R456-F-1: the figure builder in node -----------------------------------------------------------------------------

NODE_COOP = """
import * as BF from %(bf)s;
import * as PP from %(pp)s;
import { readFileSync } from "node:fs";
const cases = JSON.parse(readFileSync(%(data)s, "utf8"));
const out = cases.map((c) => {
  const css = (n) => (c.tokens[n] ?? "");
  const look = BF.lookOf(c.o, c.base, PP);
  const env = { css, look, tone: "light", paper: c.paper, presets: PP, elementColors: c.ec, width: c.width, marginR: 14 };
  const fig = BF.bandFigure(null, c.dos, c.o, env);
  return { traces: fig.traces.map((t) => ({ name: t.name, x: t.x, dash: t.line && t.line.dash, meta: t.meta })),
           xaxis: fig.layout.xaxis, annotations: (fig.layout.annotations || []).map((a) => a.name || a.text) };
});
console.log(JSON.stringify(out));
"""


def _figures(cases, tmp_path):
    js = REPO_ROOT / "mace" / "gui" / "static" / "js"
    data = tmp_path / "cases.json"
    data.write_text(json.dumps(cases))
    script = tmp_path / "coop.mjs"
    script.write_text(NODE_COOP % {"bf": json.dumps((js / "docs" / "bandfig.js").as_uri()),
                                   "pp": json.dumps((js / "plotpresets.js").as_uri()), "data": json.dumps(str(data))})
    r = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout)


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
@pytest.mark.parametrize("dos_spin", [None, "auto", "mirrored", "overlaid"])
def test_a_coop_payload_is_drawn_on_one_signed_axis(tmp_path, dos_spin):
    from test_plotly_bands import _case
    from mace.gui import results
    f = tmp_path / "diamond_coop.f25"
    f.write_bytes(lzma.decompress((DATA / "diamond_coop.f25.xz").read_bytes()))
    cases, payloads = [], []
    for kind in ("COOP", "COHP"):
        d = results.coop_data(f, kind)
        assert d["spin_polarized"], kind                          # the CRYSTAL23 run of diamond is spin-polarized
        assert all(p["down"] == p["up"] for p in d["projections"]), kind   # and non-magnetic: α = β
        # α = β is drawn once (U-130); β's own sign on α's axis is checked on the same payload with β = -0.5 α
        split = {**d, "projections": [{**p, "down": [-0.5 * v for v in p["up"]]} for p in d["projections"]]}
        for one in (d, split):
            payloads.append(one)
            cases.append(_case(None, one, look={"dos_spin": dos_spin} if dos_spin else None))
    for d, fig in zip(payloads, _figures(cases, tmp_path)):
        drawn = [t for t in fig["traces"] if t["meta"] == "dos"]
        if all(p["down"] == p["up"] for p in d["projections"]):
            assert [t["name"] for t in drawn] == [p["label"] for p in d["projections"]]
            assert [t["x"] for t in drawn] == [p["up"] for p in d["projections"]] and all(t["dash"] == "solid" for t in drawn)
            continue
        assert [t["name"] for t in drawn] == [n for p in d["projections"] for n in (f"{p['label']} ↑", f"{p['label']} ↓")]
        for p, up, down in zip(d["projections"], drawn[0::2], drawn[1::2]):
            assert up["x"] == p["up"] and down["x"] == p["down"]   # β with its own sign, on the same axis as α
            assert up["dash"] == "solid" and down["dash"] != "solid"
        top = max(abs(v) for p in d["projections"] for s in ("up", "down") for v, e in zip(p[s], d["energy"])
                  if -6 <= e <= 6)                                # mace plotting --coop: ±1.08 × the largest value
        lo, hi = fig["xaxis"]["range"]
        assert lo == pytest.approx(-1.08 * top, rel=1e-9) and hi == pytest.approx(1.08 * top, rel=1e-9)
        assert "tickvals" not in fig["xaxis"] and "ticktext" not in fig["xaxis"], fig["xaxis"]   # no mirrored labels
        assert "spin-up-label" not in fig["annotations"] and "spin-down-label" not in fig["annotations"]
        assert fig["xaxis"]["title"]["text"] == d["axis_title"]


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_a_spin_polarized_dos_keeps_its_mirrored_axis(tmp_path):
    from test_plotly_bands import FE, _case
    from mace.gui import results
    d = results.dos_data(FE / "fe_doss.DOSS.DAT")
    assert d["spin_polarized"] and not d.get("coop")
    fig = _figures([_case(None, d)], tmp_path)[0]
    lo, hi = fig["xaxis"]["range"]
    assert lo < 0 < hi and "tickvals" in fig["xaxis"]              # magnitudes on both sides of zero
    assert all(not str(t).startswith("−") and not str(t).startswith("-") for t in fig["xaxis"]["ticktext"])
    assert "spin-up-label" in fig["annotations"] and "spin-down-label" in fig["annotations"]


# --- l2 -----------------------------------------------------------------------------------------------------------------

# V1-456-1: the approved Upgrading line of CRY-PROP-b's listed change, byte for byte (briefs/P5A/CRY-PROP-b.md:104,
# "the pin's exact line, only with the approval"; approved by Marcus 2026-11-16, round 116 item 7, "7 a")
SPOLBP_UPGRADING = ("Properties job scripts written by MACE 1.2.0 keep unit 27 of a POLARI run beside the output (as "
                    "`<job>.f27`) and stage `<job>.f28` and `<job>.f29` for a SPOLBP deck; a job with none of these "
                    "files runs as before.")


def test_the_spolbp_listed_change_holds_the_approved_upgrading_line():
    pin = json.loads((REPO_ROOT / "tests" / "data" / "listed_changes" / "CRY-PROP-b-spolbp-template.json")
                     .read_text(encoding="utf-8"))
    assert pin["approval"]["quote"] == "7 a"
    assert pin["upgrading"] == SPOLBP_UPGRADING


# R456-B-1: a slab's or a chain's XFAC run has no powder pattern. structure_and_factors builds the run's structure
# with the run's periodicity (CRYSTAL sets a non-periodic lattice vector formally to 500 Å: hBN_xfac.out's
# "DIRECT LATTICE VECTOR COMPONENTS" c = 500, polyacetylene_xfac.out's b = c = 500) and refuses it with the sentence
# the SCF route prints (`mace analyze pxrd hBN_sp.out`, 1.1.6 and 1.1.7), for every factor choice, with and without
# --out, on the CLI and the GUI's PXRD tab (POST analysis/run, the same function), from the file and the database.
LOW_DIM_XFAC = {"3-slab-2d/hBN/XFAC/hBN_xfac.out": 2, "4-polymer-1d/polyacetylene/XFAC/polyacetylene_xfac.out": 1}


def _pxrd_cli(cwd, *args):
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR")}
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "analyze", "pxrd", *args], cwd=cwd,
                          capture_output=True, text=True, timeout=300, env=env)


def test_a_slab_or_a_chains_xfac_run_has_no_powder_pattern(suite, tmp_path):
    pytest.importorskip("ase")
    import p4util as U
    from mace.codes.crystal.properties.xfac import structure_and_factors
    root, db, base = suite
    for rel, dim in LOW_DIM_XFAC.items():
        out = root / "suite" / rel
        sentence = f"Powder diffraction needs a 3D periodic crystal; this structure is periodic in {dim} direction(s)"
        for factors in ([], ["--factors", "computed"], ["--factors", "atomic"]):
            for dest in ([], ["--out", str(tmp_path / f"{out.stem}{len(factors)}.xy")]):
                r = _pxrd_cli(out.parent, out.name, *factors, *dest)
                assert r.returncode == 2 and sentence in r.stdout + r.stderr, (rel, factors, dest, r.stdout, r.stderr)
                assert not dest or not Path(dest[1]).exists(), (rel, factors)
        st, _, doc = U.post(base, "api/analysis/run", {"tool": "pxrd", "params": {
            "factors": "computed", "xfac": out.relative_to(root).as_posix()}})
        assert st == 400 and sentence in json.dumps(doc, ensure_ascii=False), (rel, st, doc)
        # the file gone: the stored factors' structure is refused the same way
        away = out.with_name(out.name + ".away")
        out.rename(away)
        try:
            with pytest.raises(ValueError, match=r"needs a 3D periodic crystal; this structure is periodic in "
                                                 rf"{dim} direction"):
                structure_and_factors(out, str(db))
        finally:
            away.rename(out)
    # diamond unchanged (REVIEW-P456-B §R456-B-1: 44.219 100.0 (1,1,1) 8; 75.849 33.1 (2,2,0) 12)
    out = root / "suite" / "2-dense-3d" / "diamond" / "XFAC" / "diamond_xfac.out"
    r = _pxrd_cli(out.parent, out.name, "--json")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    got = json.loads(r.stdout)
    assert got["factors"] == "computed"
    assert [(round(p["two_theta"], 3), round(p["intensity"], 1), p["hkl"], p["multiplicity"]) for p in got["peaks"][:2]] \
        == [(44.219, 100.0, [1, 1, 1], 8), (75.849, 33.1, [2, 2, 0], 12)]


# R456-B-13: an XFAC run records the density it ran from, as the CHARGE+POTENTIAL branch records a PATO run's
# (chargepot_density_matrix = "atomic_superposition", absent for the SCF density): the summary's density_matrix and
# the row xfac_density_matrix, stored by the folder build and shown in the GUI's Properties rows. The PATO run is
# tests/data/cry_prop/diamond_xfac_pato.out, a CRYSTAL23 run on HPCC of 2026-11-18 (its deck diamond_xfac_pato.d3:
# PATO / 0 0 / XFAC / -4 1 / END / END; the output's "PATO" step line before XFAC); the SCF-density run is
# diamond_xfac.out of the same structure (XFAC / -4 1 / END / END).
def test_an_xfac_run_records_the_density_it_ran_from(suite):
    import p4util as U
    root, _, base = suite
    folder = root / "xfac_density"
    folder.mkdir()
    for name in ("diamond_xfac", "diamond_xfac_pato"):
        shutil.copyfile(DATA / f"{name}.out", folder / f"{name}.out")
        shutil.copyfile(DATA / f"{name}.d3", folder / f"{name}.d3")
    assert (folder / "diamond_xfac_pato.d3").read_text().split() == ["PATO", "0", "0", "XFAC", "-4", "1", "END", "END"]
    _cli(folder, "analyze", "--extract-properties", str(folder), "--db-path", str(folder / "materials.db"), "--register")
    with sqlite3.connect(str(folder / "materials.db")) as conn:
        calcs = {Path(o).stem: c for c, o in conn.execute("SELECT calc_id, output_file FROM calculations")}
        props = {stem: {n: (v, t) for n, v, t in conn.execute(
            "SELECT property_name, property_value, property_value_text FROM properties WHERE calc_id = ?", (cid,))}
            for stem, cid in calcs.items()}
    assert set(calcs) == {"diamond_xfac", "diamond_xfac_pato"}
    pato, scf = props["diamond_xfac_pato"], props["diamond_xfac"]
    assert pato["xfac_density_matrix"][1] == "atomic_superposition"
    assert json.loads(pato["structure_factors"][1])["density_matrix"] == "atomic_superposition"
    assert "xfac_density_matrix" not in scf and "density_matrix" not in json.loads(scf["structure_factors"][1])
    # the GUI's Properties rows of each run (properties/run, the explorer's Properties tab) and the CLI's table
    # (mace database --action properties), the one rows path; the label reads as CHARGE's chargepot_density_matrix
    for stem, want in (("diamond_xfac_pato", "atomic_superposition"), ("diamond_xfac", None)):
        st, _, doc = U.req(base, f"api/properties/run?db=xfac_density/materials.db&calc={quote(calcs[stem])}")
        assert st == 200, doc
        gui = json.dumps(doc, ensure_ascii=False)
        cli = _cli(folder, "database", "--action", "properties", "--calc-id", calcs[stem], "--db-path",
                   str(folder / "materials.db")).stdout
        for text in (gui, cli):
            assert ("Xfac density matrix" in text and want in text) if want else "Xfac density matrix" not in text, \
                (stem, text[:3000])


# R456-B-3: SPOLBP on a slab, a chain and a molecule. The values below are the outputs' own lines (the suite's
# *_disp_spolbp.out): hBN "QUANTUM  12.135764   7.0065862808.412676", "c=500.00000", "V=    2.85248";
# polyacetylene "QUANTUM  57.215216****…", "b=500.00000", "V=    0.68868"; EC (0D) "a=500.00000" …, "V=    0.14818",
# "P   0.474492   0.123434  -0.119479"; KNbO3 (3D) "P   0.000000   0.000000   0.358931", "QUANTUM   0.986581
# 0.986581   1.002872". CRYSTAL's V for 2D/1D/0D is the area × 1 bohr, the length × 1 bohr², 1 bohr³ (hand values:
# 2.49486² sin 120° × 0.529177 = 2.85248; 2.45932 × 0.529177² = 0.68868; 0.529177³ = 0.14818).
BOHR = 0.529177210903
SPOLBP_RUNS = {
    "hBN_disp_spolbp": {"quanta": {"x": 12.135764, "y": 7.006586}, "words": ("a slab", "V = 2.85248 Å³", "z is not")},
    "polyacetylene_disp_spolbp": {"quanta": {"x": 57.215216}, "words": ("a chain", "V = 0.68868 Å³", "y and z")},
    "EC_disp_spolbp": {"quanta": {}, "words": ("a molecule", "V = 0.14818 Å³", "dipole change")},
    "KNbO3_l1_spolbp": {"quanta": {"x": 0.986581, "y": 0.986581, "z": 1.002872}, "words": None},
}


def test_spolbp_of_a_slab_a_chain_and_a_molecule_says_what_crystal_divides_by(suite):
    import p4util as U
    root, db, base = suite
    # (the printed a, b carry 5 decimals: the products agree to 1e-5)
    assert 2.49486 ** 2 * 3 ** 0.5 / 2 * BOHR == pytest.approx(2.85248, abs=2e-5)
    assert 2.45932 * BOHR ** 2 == pytest.approx(0.68868, abs=2e-5) and BOHR ** 3 == pytest.approx(0.14818, abs=1e-5)
    with sqlite3.connect(str(db)) as conn:
        calcs = {Path(o).stem: c for c, o in conn.execute(
            "SELECT calc_id, output_file FROM calculations WHERE output_file LIKE '%_spolbp.out'")}
        for stem, want in SPOLBP_RUNS.items():
            got = {n: (v, t) for n, v, t in conn.execute(
                "SELECT property_name, property_value, property_value_text FROM properties WHERE calc_id = ? AND "
                "property_name LIKE 'polarization%'", (calcs[stem],))}
            quanta = {n.split("_")[2]: v for n, (v, _) in got.items() if n.startswith("polarization_quantum_")}
            assert quanta == want["quanta"], stem
            if want["words"] is None:
                assert "polarization_note" not in got, stem
                assert [got[f"polarization_{a}_c_m2"][0] for a in "xyz"] == [0.0, 0.0, 0.358931]
                continue
            note = got["polarization_note"][1]
            assert all(w in note for w in want["words"]), (stem, note)
            # the GUI's Properties rows and the CLI's table show the same note
            st, _, doc = U.req(base, f"api/properties/run?db=suite/materials.db&calc={quote(calcs[stem])}")
            assert st == 200 and note in json.dumps(doc, ensure_ascii=False), stem
    # the molecule: P × 1 bohr³ in e·bohr, P in e/bohr² (1 e/bohr² = 57.214766 C/m²) times V in bohr³
    p = (0.474492, 0.123434, -0.119479)
    v = 0.14818 / BOHR ** 3
    d = [x / 57.214766 * v for x in p]
    with sqlite3.connect(str(db)) as conn:
        (note,) = conn.execute("SELECT property_value_text FROM properties WHERE calc_id = ? AND property_name = "
                               "'polarization_note'", (calcs["EC_disp_spolbp"],)).fetchone()
    assert f"({', '.join(f'{x:.6f}' for x in d)}) e·bohr" in note and f"{sum(x * x for x in d) ** 0.5:.6f} e·bohr" in note
    r = _cli(root, "database", "--action", "properties", "--calc-id", calcs["hBN_disp_spolbp"], "--db-path", str(db))
    assert "Quantum of P_z" not in r.stdout and "a slab: CRYSTAL divides" in r.stdout, r.stdout[-3000:]


# R456-B-15: P and its quanta at CRYSTAL's printed precision, six decimals in C/m² (KNbO3_l1_spolbp.out "QUANTUM
# 0.986581   0.986581   1.002872"), scaled per unit as an energy's decimals are (μC/cm² 4, e/bohr² 8: the
# resolution 1e-6 C/m² in each unit): the CLI's table, the GUI's Properties rows (the stored unit from the server,
# the other two from prop_units.js with the server's catalog) and the CSV export show the same digits.
NODE_UNITS = """
import * as PU from %(pu)s;
import { readFileSync } from "node:fs";
const doc = JSON.parse(readFileSync(%(data)s, "utf8"));
const out = {};
for (const row of doc.rows) {
  if (!row.name.startsWith("polarization_")) continue;
  out[row.name] = Object.fromEntries(["C/m²", "μC/cm²", "e/bohr²"].map((u) => [u, PU.shown(row, doc.units, { unit: u, norm: "total" }).text]));
}
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_polarization_rows_show_crystals_six_decimals_on_every_route(suite, tmp_path):
    import p4util as U
    from mace.properties.units import E_BOHR2_C_M2
    root, db, base = suite
    with sqlite3.connect(str(db)) as conn:
        (cid,) = conn.execute("SELECT calc_id FROM calculations WHERE output_file LIKE '%KNbO3_l1_spolbp.out'").fetchone()
    printed = {"polarization_z_c_m2": "0.358931", "polarization_quantum_x_c_m2": "0.986581",
               "polarization_quantum_z_c_m2": "1.002872"}
    st, _, doc = U.req(base, f"api/properties/run?db=suite/materials.db&calc={quote(cid)}")
    assert st == 200, doc
    rows = {r["name"]: r for r in doc["rows"]}
    data = tmp_path / "doc.json"
    data.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    script = tmp_path / "units.mjs"
    script.write_text(NODE_UNITS % {"pu": json.dumps((REPO_ROOT / "mace" / "gui" / "static" / "js" / "lazy" /
                                                      "prop_units.js").as_uri()), "data": json.dumps(str(data))})
    r = subprocess.run(["node", str(script)], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    js = json.loads(r.stdout)
    cli = _cli(root, "database", "--action", "properties", "--calc-id", cid, "--db-path", str(db)).stdout
    csv_path = tmp_path / "props.csv"
    _cli(root, "database", "--action", "export", "--format", "csv", "--output", str(csv_path), "--db-path", str(db))
    csv_text = csv_path.read_text(encoding="utf-8")
    for name, text in printed.items():
        v = float(text)
        assert rows[name]["display"] == text, (name, rows[name]["display"])
        assert js[name] == {"C/m²": text, "μC/cm²": f"{v * 100:.4f}", "e/bohr²": f"{v / E_BOHR2_C_M2:.8f}"}, js[name]
        assert f"{text} C/m²" in cli, (name, cli[-3000:])
        assert text in csv_text, name


# R456-B-4: with E_F in a gap (NEWK's "INSULATING STATE" for each spin of hBN_coop.out and polyacetylene_coop.out;
# diamond_coop.out states none, "SPIN LOCKING: NO ENERGY GAP COMPUTED", and its total DOS is zero at E_F), ICOOP and
# ICOHP to E_F are CRYSTAL's sums of the occupied bands of "BAND INTEGRATED DOSS PER PROJECTION AND TOTAL" (both spins;
# COHP in hartree × 27.211386); the curve's integral stays beside them (icoop_curve, icohp_curve_ev: the 1.1.7 values).
# Hand sums of the outputs' lines (REVIEW-P456-B §R456-B-4; diamond alpha 0.21018 + 0.11318 + 0.15503 + 0.13712 =
# 0.61551, beta the same; COHP alpha -0.15909 - 0.06059 - 0.09579 - 0.07846 = -0.39393 Ha).
BAND_SUMS = {"diamond_coop": {"C1-C2": (1.23102, -21.4388, 1.22767, -21.3732)},
             "hBN_coop": {"B1-N2": (1.17654, -20.6992, 1.15676, -20.3899)},
             "polyacetylene_coop": {"C1-C2": (0.98850, -19.0730, 0.97522, -18.7743),
                                    "C1-H3": (0.35336, -7.0401, 0.35227, -7.0140)}}


def test_icoop_and_icohp_to_ef_are_crystals_band_sums(suite):
    import p4util as U
    root, db, base = suite
    assert 2 * (0.21018 + 0.11318 + 0.15503 + 0.13712) == pytest.approx(1.23102, abs=1e-9)
    assert 2 * -(0.15909 + 0.06059 + 0.09579 + 0.07846) * 27.211386 == pytest.approx(-21.4388, abs=1e-4)
    for stem, (cid, _) in _coop_calcs(db).items():
        if stem not in BAND_SUMS:
            continue
        with sqlite3.connect(str(db)) as conn:
            got = {n: (v, t) for n, v, t in conn.execute(
                "SELECT property_name, property_value, property_value_text FROM properties WHERE calc_id = ?", (cid,))}
            (blob,) = conn.execute("SELECT property_value_text FROM property_blobs WHERE calc_id = ? AND "
                                   "property_name = 'bond_integrals'", (cid,)).fetchone()
        rows = {r["label"]: r for r in json.loads(blob)}
        assert set(rows) == set(BAND_SUMS[stem]), (stem, sorted(rows))
        for label, (icoop, icohp, icoop_curve, icohp_curve) in BAND_SUMS[stem].items():
            r = rows[label]
            assert r["integral"] == "bands", (stem, r)
            assert r["icoop"] == pytest.approx(icoop, abs=1e-5) and r["icohp_ev"] == pytest.approx(icohp, abs=1e-4)
            assert r["icoop_curve"] == pytest.approx(icoop_curve, abs=1e-5), (stem, r)
            assert r["icohp_curve_ev"] == pytest.approx(icohp_curve, abs=1e-4), (stem, r)
        top = max(BAND_SUMS[stem].values())
        assert got["icoop_max"][0] == pytest.approx(top[0], abs=1e-5), stem
        assert got["icohp_min_ev"][0] == pytest.approx(min(v[1] for v in BAND_SUMS[stem].values()), abs=1e-4)
        # the GUI's Properties rows and the CLI's table show the stored values and say which integral they are
        st, _, doc = U.req(base, f"api/properties/run?db=suite/materials.db&calc={quote(cid)}")
        assert st == 200, doc
        shown = {r["name"]: r for r in doc["rows"]}
        assert shown["icoop_max"]["display"] == f"{top[0]:.4g}", shown["icoop_max"]     # precision=4
        assert "occupied bands" in json.dumps(doc, ensure_ascii=False)
        cli = _cli(root, "database", "--action", "properties", "--calc-id", cid, "--db-path", str(db), "--json").stdout
        assert f"{top[0]}" in cli and "icoop_max" in cli, cli[-3000:]


def test_a_metal_or_an_output_without_band_tables_keeps_the_curves_integral():
    from mace.properties.defs import bonding
    text = (DATA / "hBN_coop.out").read_text(errors="replace")
    fermi = -0.239633 * 27.211386245988
    assert bonding.band_sums(text, fermi)["COOP"] == pytest.approx([1.17654], abs=1e-5)
    # the same run said to be conducting, and the band tables gone: no band sums
    assert bonding.band_sums(text.replace("INSULATING STATE", "CONDUCTING STATE"), fermi) == {}
    assert bonding.band_sums(text.replace("BAND     INTEGRATED DOSS", "BAND     INTEGRATED XXXX"), fermi) == {}
    row = {"label": "B1-N2", "icoop_curve": 1.15676, "icohp_curve_ev": -20.3899}
    assert bonding._with_band_sums(row, 0, {}) == {**row, "icoop": 1.15676, "icohp_ev": -20.3899, "integral": "curve"}


# R456-B-2: the map extremes keep their values (the grid's, the complete record: hBN's maximum 84,826,870,686 V at
# (-1.4404, 0, 0), REVIEW-P456-B §R456-B-2) and name the atom nearest to each point with the distance: hBN's
# maximum sits on B1 (hBN_potential.out "1    5 B     7    -1.440    -0.000     0.000"; the plane's first point in
# hBN_potential.d3, "COORDINA / -1.4404 0.0 0.0"), and the descriptions say that a plane through nuclei puts its
# extremes there. No second pair "away from nuclei" is stored (no cited convention).
def test_the_map_extremes_name_the_nearest_atom(suite):
    import p4util as U
    root, db, base = suite
    with sqlite3.connect(str(db)) as conn:
        (cid,) = conn.execute("SELECT calc_id FROM calculations WHERE output_file LIKE '%hBN_potential.out'").fetchone()
        (blob,) = conn.execute("SELECT property_value_text FROM property_blobs WHERE calc_id = ? AND property_name = "
                               "'map_extrema'", (cid,)).fetchone()
        (vmax,) = conn.execute("SELECT property_value FROM properties WHERE calc_id = ? AND property_name = "
                               "'map_potential_max'", (cid,)).fetchone()
    (m,) = json.loads(blob)["maps"]
    assert vmax == pytest.approx(84826870686, rel=1e-9) and m["max_at"] == [-1.4404, 0.0, 0.0]
    assert m["max_nearest"] == {"atom": "B1", "distance_A": 0.0}
    assert m["min_nearest"]["atom"] in ("B1", "N2") and m["min_nearest"]["distance_A"] > 1.0
    assert set(m) == {"map", "unit", "min", "min_at", "max", "max_at", "min_nearest", "max_nearest"}
    st, _, doc = U.req(base, f"api/properties/run?db=suite/materials.db&calc={quote(cid)}")
    assert st == 200 and "at a nucleus" in json.dumps(doc, ensure_ascii=False)


# R456-B-7 and F456-103: one spelling, λ, in every user text of SPOLBP (the prompt and GUI Setup row already say
# "λ = 0": d3_interactive.py, gui/setup.py), read where each route shows it: the refusal (`mace opt2d3 -t SPOLBP`
# without --reference), opt2d3's --reference help, the MCP tool's schema and the stored polarization note; the
# refusal is one sentence that ends with the route's way to give the reference (the CLI's flag; GUI_HOW for Setup).
def test_spolbp_texts_spell_lambda_one_way(tmp_path):
    import mace.mcp_server.tools.setup as mcp_setup
    from mace.codes.crystal.properties import spolbp
    from mace.properties.defs import polarization
    out = tmp_path / "diamond_disp_sp.out"
    out.write_bytes(lzma.decompress((REPO_ROOT / "examples" / "suite" / "2-dense-3d" / "diamond" / "SPOLBP" /
                                     "diamond_disp_sp.out.xz").read_bytes()))
    (tmp_path / "diamond_disp_sp.f9").write_text("placeholder\n")
    env = {k: v for k, v in os.environ.items() if k not in ("COLORTERM", "TERM", "NO_COLOR")}
    r = subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "opt2d3", "--input", out.name, "-t", "SPOLBP",
                        "--non-interactive"], cwd=tmp_path, capture_output=True, text=True, timeout=300, env=env)
    refusal = r.stdout + r.stderr
    assert "No SPOLBP deck written" in refusal and spolbp.NO_REFERENCE in " ".join(refusal.split()), refusal[-2000:]
    helptext = _cli(tmp_path, "opt2d3", "--help").stdout
    tools = {}

    class Reg:
        def tool(self, name, desc, schema, **kw):
            tools[name] = schema
            return lambda fn: fn
    mcp_setup.register(Reg())
    texts = {"refusal": refusal, "help": " ".join(helptext.split()), "note": polarization.HALF_QUANTUM_NOTE,
             "mcp": tools["setup_d3_preview"]["properties"]["reference"]["description"]}
    for where, text in texts.items():
        assert "lambda =" not in text and "λ = " in text, (where, text[-600:])
    assert spolbp.NO_REFERENCE.endswith("give it with --reference FILE")
    gui = spolbp.no_reference(spolbp.GUI_HOW)
    assert gui.endswith("choose it in the Reference structure row") and "--reference" not in gui
    assert gui[:-len(spolbp.GUI_HOW)] == spolbp.NO_REFERENCE[:-len("give it with --reference FILE")]
