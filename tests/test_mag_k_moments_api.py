"""The spins a document carries (``mace.gui.related.moments`` and ``GET /api/moments``; MAG-SPEC §4.8's table and
JSON, key for key), for the 3D view's Spin arrows.

Real files only: the magnetic CIF of NiO (R-3m), the CRYSTAL NiO deck the Quantum ESPRESSO handoff writes with its
own CRYSTAL23 start beside it (``tests/data/handoff_structures``), the O2 molecule with ATOMSPIN and its output, the
AFM-2 deck of the magnetic-order goldens, the suite's Quantum ESPRESSO NiO single point (input and output) and diamond,
a real spin-polarized CRYSTAL run, the suite's CRYSTAL diamond, two plain CIFs, and the three NiO decks of the
magnetic-order goldens with their real CRYSTAL23 starts (``tests/data/mag_golden/crystal/starts``). A run's
``intended`` and ``changed`` come from its stored ``magnetic_order_details``: the suite's NiO run as the AFM-2
entry of a real Quantum ESPRESSO study (``mace.magnetic.study`` and ``mace analyze --extract-properties``, the tree
of ``test_mag_g_extract``), a copy whose stored details name one changed site, and the same output in a folder no
database holds. ``/api/spins`` answers as before for every file.
"""
import json
import lzma
import re
import shutil
import sqlite3
import sys
from pathlib import Path

import pytest

from mace.gui import related

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tests" / "gui"))
import guiharness as H  # noqa: E402
import p4util as U  # noqa: E402

DATA = REPO / "tests" / "data"
SUITE_QE = REPO / "examples" / "suite" / "qe" / "2-dense-3d"
NIO_QE = SUITE_QE / "NiO" / "SP" / "NiO_afm_R-3m_dft_qe_sp_PBE_pdnc04"
DIA_QE = SUITE_QE / "diamond" / "SP" / "diamond_dft_qe_sp_HSE06-D3_pdnc04"
MCIF = DATA / "mcif" / "NiO_afm_R-3m.mcif"
HANDOFF = DATA / "handoff_structures"
O2 = DATA / "fix2_p456b" / "rohf_o2_atomspin"
AFM2 = DATA / "mag_golden" / "crystal" / "AFM-2.d12"
GOLDEN = DATA / "mag_golden" / "crystal"
STARTS = GOLDEN / "starts"
#: each NiO deck's ATOMSPIN signs on the atoms read_d12 draws, in its order (O first, then Ni)
DRAWN_SIGNS = {"FM": [0, 0, 0, 0, 1, 1, 1, 1], "AFM-1": [0, 0, 1, -1],
               "AFM-2": [0, 0, 0, 0, 0, 0, 1, 1, 1, -1, -1, -1]}
#: the final Mulliken spins (μB) of each real start, as /api/spins reads them
START_SPINS = {"FM": (["O", "Ni"], [0.312, 1.688]), "AFM-1": (["O", "O", "Ni", "Ni"], [-0.096, 0.097, 1.74, -1.741]),
               "AFM-2": (["O", "O", "Ni", "Ni"], [0.0, 0.0, 1.64, -1.64])}
HIDDEN_TEXT = "is a hidden folder or file; MACE GUI does not"
SLAB = DATA / "label_band" / "hbn_p1_slab.d12"
CRY_SPIN = DATA / "label_band" / "ag2s_sg11_sp.out"
DIA_CRY = REPO / "examples" / "suite" / "2-dense-3d" / "diamond" / "SP" / "diamond_sp.out.xz"
PLAIN = [DATA / "mcif" / "NiO_afm.cif", REPO / "examples" / "gui" / "structures" / "diamond.cif"]
KEYS = ["state", "kind", "source", "symbols", "values", "unit", "intended", "changed", "note"]
NIO_SITES = [1.3825, -1.3825, 0.0, 0.0]


def ask(p, stored=None):
    out = related.moments(Path(p), inside=lambda f: f.name, stored=stored)
    assert sorted(out) == sorted(KEYS), out
    return out


def unxz(src, dst):
    dst.write_bytes(lzma.decompress(Path(src).read_bytes()))
    return dst


# ------------------------------------------------------------------ the server function, file by file
def test_a_magnetic_cif_gives_its_own_moments():
    pytest.importorskip("ase")
    from mace.codes import cli
    atoms = cli._read_cif(MCIF)
    r = ask(MCIF)
    assert (r["state"], r["kind"], r["unit"], r["source"]) == ("ok", "starting", "μB", MCIF.name), r
    assert r["symbols"] == list(atoms.get_chemical_symbols())
    assert r["values"] == [round(float(x), 4) for x in atoms.get_initial_magnetic_moments()]
    ni = [v for s, v in zip(r["symbols"], r["values"]) if s == "Ni"]
    assert sorted(set(ni)) == [-1.9, 1.9] and ni.count(1.9) == ni.count(-1.9)
    assert all(v == 0 for s, v in zip(r["symbols"], r["values"]) if s == "O")
    assert (r["intended"], r["changed"], r["note"]) == (None, None, None)


def test_a_symmetric_deck_without_its_output_is_unmapped():
    """The AFM-2 deck of the goldens (R-3m): the GUI's deck reader draws the hexagonal cell (12 atoms), CRYSTAL
    numbers the 4 atoms of the primitive one, so no arrow is put on a guessed atom."""
    pytest.importorskip("ase")
    r = ask(AFM2)
    assert (r["state"], r["kind"], r["unit"], r["values"]) == ("unmapped", "starting", "sign", []), r
    assert r["note"] == ("This deck sets starting spins on atoms 3, 4 in CRYSTAL's numbering; open its output to see "
                         "them on the atoms."), r


def test_a_deck_with_its_output_beside_it_has_its_spins_on_the_atoms(tmp_path):
    """The handoff's NiO deck (ATOMSPIN 1 +1, 2 -1 in CRYSTAL's numbering) beside its own CRYSTAL23 start: each of the
    deck's 12 drawn atoms takes the sign of the output's atom at its site."""
    pytest.importorskip("ase")
    deck = tmp_path / "nio.d12"
    shutil.copyfile(HANDOFF / "nio_afm.d12", deck)
    alone = ask(deck)
    assert alone["state"] == "unmapped" and "atoms 1, 2 in CRYSTAL's numbering" in alone["note"], alone
    shutil.copyfile(HANDOFF / "nio_afm_scf_start.out", tmp_path / "nio.out")
    r = ask(deck)
    assert (r["state"], r["kind"], r["unit"], r["note"]) == ("ok", "starting", "sign", None), r
    from mace.gui.structures import read_d12
    doc = read_d12(deck)
    assert r["symbols"] == doc["symbols"] and len(r["values"]) == 12
    ni = [v for s, v in zip(r["symbols"], r["values"]) if s == "Ni"]
    assert sorted(ni) == [-1, -1, -1, 1, 1, 1], r
    assert all(v == 0 for s, v in zip(r["symbols"], r["values"]) if s == "O")
    # AFM-II: ferromagnetic Ni planes alternating along the hexagonal c axis. CRYSTAL's atom 1 (up) is at z = 0 and
    # atom 2 (down) at z = 1/2 of its crystallographic cell (the output's table), so with the R centering every Ni at
    # z = 0, 1/3, 2/3 is up and every Ni at z = 1/6, 1/2, 5/6 is down
    for i, (s, v) in enumerate(zip(r["symbols"], r["values"])):
        if s == "Ni":
            z = doc["frac"][i][2] % (1 / 3)
            up = min(z, 1 / 3 - z) < 1e-4
            assert up or abs(z - 1 / 6) < 1e-4, (i, z)
            assert v == (1 if up else -1), (i, z, v)


def _crystal_numbering(out):
    """CRYSTAL's own atom list, the numbering ATOMSPIN uses: (symbol, Cartesian position in Å) of each row of the
    output's "CARTESIAN COORDINATES - PRIMITIVE CELL" table."""
    lines = out.read_text().splitlines()
    i = next(k for k, line in enumerate(lines) if "CARTESIAN COORDINATES - PRIMITIVE CELL" in line) + 4
    rows = []
    for line in lines[i:]:
        p = line.split()
        if len(p) != 6 or not p[0].isdigit():
            break
        rows.append((p[2].capitalize(), [float(x) for x in p[3:6]]))
    return rows


def test_the_deck_reader_numbers_a_symmetric_deck_as_crystal_does_only_for_afm1():
    """The probe on the three NiO decks against their real starts: the atom list ``read_d12`` gives (element and
    position, in order) against CRYSTAL's. AFM-1 (P4/mmm) is the same atom for atom; FM (Fm-3m) and AFM-2 (R-3m) are
    not (the reader draws the conventional cell: 8 and 12 atoms; CRYSTAL numbers the 2 and 4 of the primitive one),
    so a symmetric deck with no output beside it is unmapped."""
    pytest.importorskip("ase")
    import numpy as np
    from mace.gui.structures import read_d12
    for name, (drawn, crystal) in {"FM": (8, 2), "AFM-1": (4, 4), "AFM-2": (12, 4)}.items():
        doc = read_d12(GOLDEN / f"{name}.d12")
        rows = _crystal_numbering(STARTS / f"NiO_{name}.out")
        assert (len(doc["symbols"]), len(rows)) == (drawn, crystal), name
        if drawn != crystal:
            continue
        cell = np.asarray(doc["cell"], float)
        for k, (sym, cart) in enumerate(rows):
            d = np.linalg.solve(cell.T, np.asarray(doc["cart"][k], float) - np.asarray(cart))
            assert doc["symbols"][k] == sym and float(np.abs(d - np.round(d)).max()) < 1e-6, (name, k)
        assert ask(GOLDEN / f"{name}.d12")["state"] == "unmapped", name


@pytest.mark.parametrize("name", sorted(DRAWN_SIGNS))
def test_each_nio_deck_beside_its_own_start_has_its_spins_on_the_atoms(tmp_path, name):
    """FM (a centered group: the crystallographic-cell table), AFM-1 (a primitive group: CRYSTAL prints no such
    table, so the output's own atom list names the atoms) and AFM-2: alone each is unmapped; beside its real start
    each drawn atom takes the sign of CRYSTAL's atom at its site."""
    pytest.importorskip("ase")
    from mace.gui.structures import read_d12
    deck = tmp_path / f"NiO_{name}.d12"
    shutil.copyfile(GOLDEN / f"{name}.d12", deck)
    assert ask(deck)["state"] == "unmapped"
    shutil.copyfile(STARTS / f"NiO_{name}.out", tmp_path / f"NiO_{name}.out")
    r = ask(deck)
    assert (r["state"], r["kind"], r["unit"], r["note"]) == ("ok", "starting", "sign", None), r
    assert r["symbols"] == read_d12(deck)["symbols"] and r["values"] == DRAWN_SIGNS[name], r


def test_a_crystal_nio_start_has_the_moments_the_spins_api_reads():
    for name, (syms, values) in START_SPINS.items():
        out = STARTS / f"NiO_{name}.out"
        s = related.spins(out, inside=lambda f: f.name)
        r = ask(out)
        assert (r["state"], r["kind"], r["unit"], r["source"]) == ("ok", "computed", "μB", out.name), r
        assert (r["symbols"], r["values"]) == (s["symbols"], s["values"]) == (syms, values), (r, s)
        assert (r["intended"], r["changed"], r["note"]) == (None, None, None)
    # the default deck's converged run: every atomic spin 0.000
    default = STARTS / "NiO_default.out"
    assert related.spins(default, inside=lambda f: f.name)["closed"] and ask(default)["state"] == "none"


def test_decks_without_symmetry_are_ok(tmp_path):
    """A molecule (O2, ATOMSPIN on both atoms) and a slab of layer group 1 with ATOMSPIN on its two atoms."""
    pytest.importorskip("ase")
    deck = tmp_path / "o2.d12"
    shutil.copyfile(O2.with_suffix(".d12"), deck)
    r = ask(deck)
    assert (r["state"], r["unit"], r["values"], r["symbols"]) == ("ok", "sign", [1, 1], ["O", "O"]), r
    text = SLAB.read_text()
    assert "ATOMSPIN" not in text
    slab = tmp_path / "slab.d12"
    # in the deck's last section (the SCF one), as CRYSTAL reads ATOMSPIN
    head, end, tail = text.rstrip().rpartition("\nEND")
    assert end and not tail.strip(), tail
    slab.write_text(head + "\nATOMSPIN\n2\n1 1 2 -1" + end + "\n")
    r = ask(slab)
    assert (r["state"], r["unit"], r["values"]) == ("ok", "sign", [1, -1]), r


def test_a_pw_input_gives_its_species_starting_magnetization():
    pytest.importorskip("ase")      # the element symbols (structures._symbols)
    r = ask(NIO_QE.with_suffix(".pwi"))
    assert (r["state"], r["kind"], r["unit"]) == ("ok", "starting", "fraction"), r
    assert r["symbols"] == ["Ni", "Ni", "O", "O"] and r["values"] == [0.1056, -0.1056, 0.0, 0.0], r


def test_the_default_pw_input_sets_no_pattern():
    """diamond: 0.1 on every species (MACE's default) is no pattern."""
    assert ask(DIA_QE.with_suffix(".pwi"))["state"] == "none"


def test_a_run_in_no_database_has_its_moments_and_no_order(tmp_path):
    pytest.importorskip("ase")      # the element symbols (structures._symbols)
    for suffix in (".pwi", ".pwo"):
        shutil.copyfile(NIO_QE.with_suffix(suffix), tmp_path / ("nio" + suffix))
    r = ask(tmp_path / "nio.pwo", stored=lambda run: None)
    assert (r["state"], r["kind"], r["unit"], r["values"]) == ("ok", "computed", "μB", NIO_SITES), r
    assert r["symbols"] == ["Ni", "Ni", "O", "O"]
    assert (r["intended"], r["changed"]) == (None, None)


def test_a_stored_order_gives_intended_and_changed(tmp_path):
    pytest.importorskip("ase")      # the element symbols (structures._symbols)
    shutil.copyfile(NIO_QE.with_suffix(".pwo"), tmp_path / "nio.pwo")
    kept = {"details": {"intended": [1, -1, 0, 0], "reached": [1, -1, 0, 0], "changed_sites": []}}
    r = ask(tmp_path / "nio.pwo", stored=lambda run: kept)
    assert (r["intended"], r["changed"]) == ([1, -1, 0, 0], []), r
    changed = {"details": {"intended": [1, 1, 0, 0], "reached": [1, -1, 0, 0], "changed_sites": [2]}}
    assert ask(tmp_path / "nio.pwo", stored=lambda run: changed)["changed"] == [2]
    # a run of no magnetic study: stored, but no details
    assert ask(tmp_path / "nio.pwo", stored=lambda run: {"details": None})["intended"] is None


def test_a_crystal_run_without_a_magnetic_site_has_nothing_to_show():
    """A real spin-polarized CRYSTAL run (Ag2S) whose Mulliken spins /api/spins reads (closed: all under 1e-3): no
    atom reaches the magnetic threshold, so there is no arrow to draw."""
    s = related.spins(CRY_SPIN, inside=lambda f: f.name)
    assert s["state"] == "ok" and s["closed"], s
    assert ask(CRY_SPIN)["state"] == "none"


def test_nothing_to_show(tmp_path):
    pytest.importorskip("ase")
    cases = [unxz(DIA_CRY, tmp_path / "diamond_sp.out"), DIA_QE.with_suffix(".pwo")] + PLAIN
    for p in cases:
        assert ask(p) == {"state": "none", "kind": None, "source": None, "symbols": [], "values": [], "unit": None,
                          "intended": None, "changed": None, "note": None}, p


# ------------------------------------------------------------------ the route, with the Properties tab's lookup
def _qe_study(root):
    """The suite's NiO run as the AFM-2 entry of a real Quantum ESPRESSO study under ``root``, extracted into
    ``root/materials.db`` (``test_mag_g_extract``'s tree): its input."""
    from test_mag_g_extract import build, qe_tree
    inputs = qe_tree(root, ids=("AFM-2",))
    build(root, "setup", root / "materials.db")
    return inputs["AFM-2"]


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    pytest.importorskip("ase")
    tmp = tmp_path_factory.mktemp("magk")
    root = tmp / "root"
    root.mkdir()
    kept = _qe_study(root / "kept")
    changed = _qe_study(root / "doctored")
    db = root / "doctored" / "materials.db"
    with sqlite3.connect(str(db)) as conn:
        n = 0
        for table in ("properties", "property_blobs"):
            for calc, text in conn.execute("SELECT calc_id, property_value_text FROM %s WHERE property_name = "
                                           "'magnetic_order_details'" % table).fetchall():
                d = json.loads(text)
                d["changed_sites"] = [2]
                conn.execute("UPDATE %s SET property_value_text = ? WHERE calc_id = ? AND property_name = "
                             "'magnetic_order_details'" % table, (json.dumps(d), calc))
                n += 1
        assert n == 1
    nodb = root / "nodb"
    nodb.mkdir()
    for suffix in (".pwi", ".pwo"):
        shutil.copyfile(NIO_QE.with_suffix(suffix), nodb / ("nio" + suffix))
    files = root / "files"
    files.mkdir()
    for p in [MCIF, AFM2, NIO_QE.with_suffix(".pwi"), DIA_QE.with_suffix(".pwi"), DIA_QE.with_suffix(".pwo"),
              CRY_SPIN] + PLAIN:
        shutil.copyfile(p, files / p.name)
    unxz(DIA_CRY, files / "diamond_sp.out")
    shutil.copyfile(GOLDEN / "AFM-1.d12", files / "NiO_AFM-1.d12")
    shutil.copyfile(STARTS / "NiO_AFM-1.out", files / "NiO_AFM-1.out")
    hidden = root / ".hidden"
    hidden.mkdir()
    shutil.copyfile(MCIF, hidden / MCIF.name)
    proc, base, _ = H.start_server(root, tmp / "xdg", MACE_GUI_NO_WARMUP="1", MACE_GUI_MAX_WORKERS="2")
    yield root, base, kept, changed
    proc.terminate()
    proc.wait(timeout=15)


def api(base, route, rel):
    st, _, r = U.req(base, f"api/{route}?path={rel}")
    assert st == 200, (route, rel, st, r)
    return r


def test_the_route_answers_a_stored_run_its_order(served):
    root, base, kept, changed = served
    out = kept.with_suffix(".pwo").relative_to(root).as_posix()
    r = api(base, "moments", out)
    assert (r["state"], r["kind"], r["values"], r["source"]) == ("ok", "computed", NIO_SITES, out), r
    assert (r["intended"], r["changed"]) == ([1, -1, 0, 0], []), r
    r = api(base, "moments", changed.with_suffix(".pwo").relative_to(root).as_posix())
    assert (r["intended"], r["changed"]) == ([1, -1, 0, 0], [2]), r
    r = api(base, "moments", "nodb/nio.pwo")
    assert (r["state"], r["values"], r["intended"], r["changed"]) == ("ok", NIO_SITES, None, None), r


def test_the_route_answers_as_the_function(served):
    root, base, _kept, _changed = served
    for p in sorted((root / "files").iterdir()):
        rel = p.relative_to(root).as_posix()
        got = api(base, "moments", rel)
        want = related.moments(p, inside=lambda f: f.relative_to(root).as_posix())
        assert got == want, rel


def test_the_route_reads_no_hidden_path(served):
    root, base, _kept, _changed = served
    st, _, r = U.req(base, "api/moments?path=.hidden/" + MCIF.name)
    assert st == 403 and HIDDEN_TEXT in json.dumps(r), (st, r)


def test_the_route_maps_a_primitive_deck_through_its_start(served):
    root, base, _kept, _changed = served
    r = api(base, "moments", "files/NiO_AFM-1.d12")
    assert (r["state"], r["values"]) == ("ok", DRAWN_SIGNS["AFM-1"]), r


#: /api/spins before the Spin arrows, for each file of the route's folder (unchanged: the same answer)
SPINS_BEFORE = {
    "AFM-2.d12": {"reason": "No CRYSTAL output named like AFM-2.d12 beside it: Magnetic needs the run's Mulliken spins",
                  "state": "none"},
    "NiO_afm_R-3m.mcif": {"closed": False, "source": "files/NiO_afm_R-3m.mcif", "state": "ok", "symbols": ["Ni", "Ni", "Ni", "Ni", "Ni", "Ni", "O", "O", "O", "O", "O", "O"], "values": [1.9, 1.9, 1.9, -1.9, -1.9, -1.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
    "NiO_afm.cif": {"reason": "No CRYSTAL output named like NiO_afm.cif beside it: Magnetic needs the run's Mulliken "
                              "spins", "state": "none"},
    "diamond.cif": {"reason": "No CRYSTAL output named like diamond.cif beside it: Magnetic needs the run's Mulliken "
                              "spins", "state": "none"},
    "diamond_sp.out": {"closed": True, "source": "files/diamond_sp.out", "state": "ok", "symbols": ["C", "C"],
                       "values": [-0.0, -0.0]},
}


def test_the_spins_api_is_unchanged(served):
    root, base, _kept, _changed = served
    for name, want in SPINS_BEFORE.items():
        assert api(base, "spins", "files/" + name) == want, name
    for p in sorted((root / "files").iterdir()):
        rel = p.relative_to(root).as_posix()
        assert api(base, "spins", rel) == related.spins(p, inside=lambda f: f.relative_to(root).as_posix()), rel


# ------------------------------------------------------------------ the lines added to the 3D view's JavaScript
STATIC = REPO / "mace" / "gui" / "static" / "js" / "viewport"
#: (file, first line's text, last line's text) of what this work added, found by content
ADDED = [("spin_arrows.js", "/* Spin arrows on the 3D view", "legend: { title: \"↑ up   ↓ down\", lines } };\n}"),
         ("scene.js", "/* ---------------------------------------------------------------- spin arrows", "    drawSpins(doc);\n  }"),
         ("scene.js", "    setSpins, clearSpins: (doc) => setSpins(doc, null),", "    refreshSpins() {"),
         ("display_panel.js", "  /* Spin arrows (MAG-SPEC §4.5)", "  function styleHtml() {")]
COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b|\brgba?\(|\bhsla?\(|\b(?:red|blue|green|white|black|gray|grey|orange|yellow)\b")  # british-ok: a CSS color name


def test_the_added_lines_hold_no_color_literal():
    for name, start, end in ADDED:
        text = (STATIC / name).read_text(encoding="utf-8")
        i = text.index(start)
        block = text[i:text.index(end, i) + len(end)]
        assert not COLOR.findall(block), (name, COLOR.findall(block))
    # the mutation: a literal in such a block is found
    assert COLOR.findall('spinLegend.style.color = "#2166ac";')
