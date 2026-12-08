"""Adapters for the FIX-W10 listed pins (tests/data/listed_changes/FIX10-*.json).

Each takes the case text, as tests/test_listed_changes.py calls it; a reader that takes a path gets the
text written to a temporary file. The frozen scripts import their siblings by bare name, so
Crystal_d12/ and Crystal_d3/ are put on sys.path (tests/conftest.py does the same). The adapters that
need ase, which CI's base test set does not install, skip the pin without it (as listed_p4_dim_geom does).

    defects_atoms       mace.defects.structure.parse_geometry: [label, Z, symbol, x, y, z] per atom
    gui_atoms           mace.gui.structures.read_out_frames: the last frame's atomic numbers and the
                        first atom's Cartesian position (Angstrom, 6 decimals)
    bz_atoms            seekpath_interface._geometry_blocks (d3_bz and the GUI): the last block's
                        atomic numbers
    fragments_atoms     mace.utils.ion_fragments.final_structure: the element symbols
    extractor_positions CrystalPropertyExtractor._extract_atomic_positions (stored as
                        atomic_positions): [atom_number, x, y, z] per atom
    related_atoms       mace.gui.related._props_geometry: the atomic numbers and the Cartesian
                        positions (Angstrom, 6 decimals)
    band_format         Crystal_d3/d3_kpoints.default_band_format of the text as an output file
    defects_scf         mace.defects.outputs.summarize: [energy, reason, cycles, cycles_overflow]
                        (cycles_overflow is None where the summary has no such field: before FIX-W10)
    planner_deck_keys   the workflow planner's menu answers (tests/listed_ver_fix.py), then the deck
                        NewCifToD12 writes from that configuration: its HF/spin keyword lines
    deck_keys           text = JSON options over the planner's default configuration; the HF/spin
                        keyword lines of the deck NewCifToD12 writes from them
    opt_energies        mace.codes.crystal.facts.parse: [energy_au of each optimization point]
    gui_opt_energies    mace.gui.outindex.build(...).opt_energies(): the GUI's optimizer surface per frame
    odd_count_hf        Crystal_d12/ion_charges.plan_charge_setup on the CH3 radical (9 electrons, net charge 0,
                        BASISSET MINIX) with SPINLOCK 1; text = JSON {"hf_method", "spin"}: the SPINLOCK set,
                        or "refused: <reason>"
    deck_open_shell     Crystal_d12/ion_charges.deck_method(text).spin: the deck's Hamiltonian is open shell
    facts_version       [mace.codes.crystal.facts.VERSION, the "version" facts.parse writes]
    outindex_version    [mace.gui.outindex.VERSION, the "index_version" outindex.summary writes for the text]
"""
import json
import sys
import tempfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
for _sub in ("Crystal_d12", "Crystal_d3"):
    if str(REPO_ROOT / _sub) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / _sub))

DECK_KEYS = ("RHF", "UHF", "HF3C", "HFSOL3C", "DFT", "SPIN", "SPINLOCK")
# the planar CH3 radical (9 electrons; C-H 1.079 A), as a MOLECULE
CH3 = [(0.0, 0.0, 0.0), (1.079, 0.0, 0.0), (-0.5395, 0.934441, 0.0), (-0.5395, -0.934441, 0.0)]


def _with_file(text, fn, name="case.out"):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / name
        path.write_text(text)
        return fn(path)


def defects_atoms(text):
    from mace.defects.structure import parse_geometry
    g = parse_geometry(text)
    if g is None:
        return None
    return [[a.label, a.z, a.symbol] + [float(v) for v in a.cart] for a in g.atoms]


def gui_atoms(text):
    pytest.importorskip("ase")  # the GUI structure reader uses ase.data and ase.geometry
    from mace.gui.structures import read_out_frames

    def run(path):
        s = read_out_frames(path)["frames"][-1]["structure"]
        return [list(s["numbers"]), [round(float(v), 6) for v in s["cart"][0]]]
    return _with_file(text, run)


def bz_atoms(text):
    from mace.codes.crystal.d3.seekpath_interface import _geometry_blocks
    return [list(b["numbers"]) for b in _geometry_blocks(text.splitlines())][-1]


def fragments_atoms(text):
    from mace.utils import ion_fragments
    s = ion_fragments.final_structure(text)
    return None if s is None else list(s["symbols"])


def extractor_positions(text):
    from mace.utils.property_extractor import CrystalPropertyExtractor
    x = CrystalPropertyExtractor(db_path=None, enable_tracking=False)
    return [[p["atom_number"], p["x"], p["y"], p["z"]] for p in x._extract_atomic_positions(text)]


def related_atoms(text):
    from mace.gui import related

    def run(path):
        g = related._props_geometry(path)
        return None if g is None else [list(g["numbers"]), [[round(float(v), 6) for v in row] for row in g["cart"]]]
    return _with_file(text, run)


def band_format(text):
    from mace.codes.crystal.d3 import d3_kpoints
    return _with_file(text, lambda p: d3_kpoints.default_band_format(str(p)))


def defects_scf(text):
    from mace.defects.outputs import summarize
    s = summarize("case", text)
    return [s.energy, s.reason, s.cycles, getattr(s, "cycles_overflow", None)]


def _keys(deck_text):
    return [ln.strip() for ln in deck_text.splitlines() if ln.strip() in DECK_KEYS]


def planner_deck_keys(text, menu="basic"):
    pytest.importorskip("ase")  # NewCifToD12 reads the CIF with ase
    import listed_ver_fix as L
    cfg = L._config(text, menu)
    with tempfile.TemporaryDirectory() as tmp:
        return _keys(L.write_deck(cfg, tmp))


def deck_keys(text):
    pytest.importorskip("ase")  # NewCifToD12 reads the CIF with ase
    import listed_ver_fix as L
    from mace.workflow.planner import WorkflowPlanner
    with tempfile.TemporaryDirectory() as tmp:
        cfg = WorkflowPlanner(work_dir=tmp).get_default_cif_config("SP")
    cfg.update(json.loads(text))
    with tempfile.TemporaryDirectory() as tmp:
        return _keys(L.write_deck(cfg, tmp))


def opt_energies(text):
    from mace.codes.crystal import facts
    return _with_file(text, lambda p: [pt["energy_au"] for pt in facts.parse(p)["points"]])


def gui_opt_energies(text):
    from mace.gui import outindex
    return _with_file(text, lambda p: outindex.build(p, live=False).opt_energies())


def odd_count_hf(text):
    from mace.codes.crystal.d12.ion_charges import BasisInfo, IonChargeError, MethodInfo, plan_charge_setup
    opts = json.loads(text)
    try:
        setup = plan_charge_setup(["C", "H", "H", "H"], [6, 1, 1, 1], CH3, basis=BasisInfo(internal="MINIX"),
                                  net_charge=0, spinlock=1,
                                  method=MethodInfo(method="HF", hf_method=opts["hf_method"], spin=opts["spin"]))
    except IonChargeError as exc:
        return "refused: %s" % exc
    return list(setup.spinlock)


def facts_version(text):
    from mace.codes.crystal import facts
    out = " CRYSTAL23\n TOTAL ENERGY(DFT)(AU)(   9) -4.5031659630561E+02 DE 1.5E-08 tester 4.0E-12\n"
    return [facts.VERSION, _with_file(out, lambda p: facts.parse(p)["version"])]


def outindex_version(text):
    pytest.importorskip("ase")  # outindex.summary reads the structure through mace.gui.structures
    from mace.gui import outindex
    return [outindex.VERSION,
            _with_file(text, lambda p: outindex.summary(outindex.build(p, live=False), "case.out")["index_version"])]


def deck_open_shell(text):
    from mace.codes.crystal.d12.ion_charges import deck_method
    return deck_method(text).spin
