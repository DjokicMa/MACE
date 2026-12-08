"""PQ-A parts 5-12: QE's option catalog (sections, specs, defaults, the cell-freedom and new-spec rules), the pw.x
key table, the closed ``input_dft`` list and decision 58 over the catalog (QE.md Q0, Q18; QE_PARITY.md §1.1, §2,
§3.3, §4.1; PQ-A §2).

Every expected number names its source (VERIFY_RULES V2). The suite cells are written from the suite's own
decks: diamond ``examples/suite/2-dense-3d/diamond/SP/diamond_sp.d12:3-7`` (227, a = 3.54481120 Å, C at 1/8),
hBN ``examples/suite/3-slab-2d/hBN/SP/hBN_sp.d12:2-7`` (SLAB 78, a = 2.49485643 Å, B (1/3, -1/3, 0),
N (-1/3, 1/3, 0)) and polyacetylene ``examples/suite/4-polymer-1d/polyacetylene/SP/polyacetylene_sp.d12:2-9``
(POLYMER, a = 2.45932205 Å, x fractional, y and z in Å).
"""
import dataclasses
import math
import subprocess
import sys

import pytest

from helpers import REPO_ROOT
from mace import codes
from mace.codes import base, schema
from mace.codes.qe import capabilities as caps
from mace.codes.qe import defaults as qdefaults
from mace.codes.qe import dft_names
from mace.codes.qe import schema as qs
from mace.core import kmesh as core_kmesh
from mace.core import units
from mace.core.kmesh import KMesh
from mace.core.options import NO_MANUAL_DEFAULT, DefaultRule
from mace.core.selection import OfferContext, PartialSelection
from mace.core.structure import Structure

ENTRY = codes.entry("qe")  # the registry's own entry, every field (REV-W20b 10)
A_DIAMOND, A_HBN, A_PA = 3.54481120, 2.49485643, 2.45932205


def diamond():
    a = A_DIAMOND
    cell = [[0.0, a / 2, a / 2], [a / 2, 0.0, a / 2], [a / 2, a / 2, 0.0]]       # fcc primitive vectors
    return Structure.from_cell([6, 6], [[0.0, 0.0, 0.0], [a / 4, a / 4, a / 4]], cell, pbc=(True, True, True))


def hbn():
    a = A_HBN
    a1, a2 = (a, 0.0, 0.0), (-a / 2, a * math.sqrt(3) / 2, 0.0)
    frac = [(1 / 3, -1 / 3), (-1 / 3, 1 / 3)]
    pos = [[f1 * a1[0] + f2 * a2[0], f1 * a1[1] + f2 * a2[1], 0.0] for f1, f2 in frac]
    return Structure.from_cell([5, 7], pos, [list(a1), list(a2), None], pbc=(True, True, False))


def polyacetylene():
    a = A_PA
    rows = [(6, -2.801186843956e-03, 5.325196, 4.999961), (6, 4.842936961276e-01, 4.674804, 5.000034),
            (1, -2.808976196399e-03, 6.420295, 5.000011), (1, 4.843014627128e-01, 3.579705, 4.999994)]
    return Structure.from_cell([r[0] for r in rows], [[r[1] * a, r[2], r[3]] for r in rows], [[a, 0.0, 0.0], None, None],
                               pbc=(True, False, False))


@pytest.fixture
def qe(monkeypatch):
    added = False
    try:
        codes.entry("qe")
    except codes.UnknownCode:            # registered unless PQ-H1a's permanent entry is there
        codes.register(ENTRY)
        added = True
    try:
        backend = codes.get("qe")                 # imports the backend, which registers its scf_density wrapper
        # that wrapper calls PQ-B's writer (absent on this branch): a stand-in mesh for the structure runs
        monkeypatch.setitem(core_kmesh._POLICY_IMPLS, "scf_density", lambda s, parent_kmesh=None: KMesh(grid=(4, 4, 1)))
        yield backend
    finally:
        if added:
            codes._unregister("qe")


def sel(kind, cls="dft"):
    return PartialSelection(code="qe", calc_type=kind, extra={"method_class": cls})


def specs(kind):
    return schema.specs_for(sel(kind))


def resolved(kind, values=None, structure=None, **kw):
    ctx = OfferContext(structure=structure) if structure is not None else None
    return schema.validate_with_origins(specs(kind), values or {}, sel(kind), ctx=ctx, **kw)


def reasons(kind, values, structure=None):
    return [r.reason for r in resolved(kind, values, structure)[1]]


# --- 5. sections -------------------------------------------------------------------------------------------------

def test_sections_order(qe):
    # UX-2 §1 (CRYSTAL23's layout; the calc_type mirror's section is in no layout, issue 18)
    assert qs.SECTIONS == (("structure", "Structure"), ("method", "Method"), ("kpoints_scf", "k-points and SCF"),
                           ("optimization", "Optimization"), ("charge", "Charged system"),
                           ("soc", "Spin-orbit coupling"), ("pw_keys", "Other pw.x keys"))
    assert qs.SECTION_NOTES == {"soc": "Spin-orbit coupling with Quantum ESPRESSO is not in this release"}
    order = [s for s, _, _ in qs.CATALOG if s != qs.MIRROR_SECTION]
    assert order == sorted(order, key=qs.SECTION_IDS.index)              # the catalog follows SECTIONS
    assert [k for s, k, _ in qs.CATALOG if s == qs.MIRROR_SECTION] == ["calc_type"]
    for section in qs.SECTION_IDS:
        flags = [adv for s, _, adv in qs.CATALOG if s == section]
        assert flags == sorted(flags), section                              # basic before advanced
    own = [s for s in qs.SPECS]
    surface = [k for _, k, _ in qs.CATALOG if k in {s.key for s in own}]
    surface.remove("qe.periodicity")                                    # before qe.vacuum, whose gate reads it (S3)
    surface.insert(surface.index("qe.vacuum"), "qe.periodicity")
    assert [s.key for s in own] == surface
    layout_adv = {k: a for _, k, a in qs.CATALOG}
    for s in own:
        assert qs.section_of(s) == next(sec for sec, k, _ in qs.CATALOG if k == s.key), s.key
        assert s.advanced == layout_adv[s.key] or s.key == "qe.periodicity", s.key   # prompts.ADVANCED
    assert not any(s.section in ("pw_keys", "soc") for s in own)
    for kind in ("SP", "OPT"):
        for s in specs(kind):
            assert qs.section_of(s) in qs.SECTION_IDS + (qs.MIRROR_SECTION,), (kind, s.key)


# --- 6. the option keys ------------------------------------------------------------------------------------------

def test_option_keys(qe):
    hidden = {"scf.max_cycles_floor", "scf.mixing_fraction", "scf.mixing_method", "scf.level_shift",
              "scf.initial_guess", "opt.disp_rms_tol"}
    for kind in ("SP", "OPT"):
        own = qe.option_specs(sel(kind))
        assert own == qs.specs_for_kind(kind)
        got = specs(kind)
        keys = [s.key for s in got]
        assert keys[-len(own):] == [s.key for s in own]
        generic = set(keys[:-len(own)])
        assert generic == {k for k in qs.GENERIC_SECTIONS if kind == "OPT" or not k.startswith("opt.")}
        assert not hidden & set(keys)
        schema.validate_specs(got, host="setup", label="QE")                 # S1-S6, the CRYSTAL regex collision
        for s in own:                       # qe.tot_charge takes CRYSTAL's --net-charge (PQ-CHG)
            want = "--net-charge" if s.key == "qe.tot_charge" else "--magnetic-moment" if s.key == "magnetic.moments" \
                else "--" + s.key.replace(".", "-").replace("_", "-")
            assert s.cli_flag == want, s.key
    assert {"calc_type", "method.functional", "method.dispersion", "qe.pseudo_family"} <= {s.key for s in qs.SPECS}
    assert not any(s.section == "optimization" for s in qe.option_specs(sel("SP")))
    by = {s.key: s for s in qs.SPECS}
    # V2: INPUT_PW.def @ qe-7.4.1 as QE_PARITY.md §1.1 quotes each row (the canonical values listed; the aliases
    # taken on input and never listed, UX-2 §1 "Every choice list", issue 12)
    full = {
        "qe.diagonalization": ("david", "cg", "ppcg", "paro", "rmm-davidson"),
        "qe.smearing": ("gaussian", "methfessel-paxton", "marzari-vanderbilt", "fermi-dirac"),
        "qe.exxdiv_treatment": ("gygi-baldereschi", "vcut_spherical", "vcut_ws", "none"),
        "qe.assume_isolated": ("none", "makov-payne", "martyna-tuckerman", "esm", "2D"),
        "qe.mixing_mode": ("plain", "TF", "local-TF"),
        "qe.startingwfc": ("atomic", "atomic+random", "random", "file"),
        "qe.startingpot": ("atomic", "file"),
        "qe.disk_io": ("high", "medium", "low", "nowf", "minimal", "none"),
        "qe.ion_dynamics": ("bfgs", "damp", "fire"),                         # relax/vc-relax values
        "qe.cell_dynamics": ("bfgs", "none", "damp-pr", "damp-w"),           # vc-relax values but 'sd' (not implemented)
        "qe.pot_extrapolation": ("none", "atomic", "first_order", "second_order"),
        "qe.wfc_extrapolation": ("none", "first_order", "second_order"),
    }
    for key, values in full.items():
        assert by[key].choices == values, key
    aliases = {"qe.diagonalization": ("ParO", "rmm-paro"),
               "qe.smearing": ("gauss", "m-p", "mp", "cold", "m-v", "mv", "f-d", "fd"),
               "qe.assume_isolated": ("m-p", "mp", "m-t", "mt")}
    for key, names in aliases.items():
        assert tuple(qs.ALIASES[key]) == names, key
        assert not set(names) & set(by[key].choices), key                  # never listed
    assert not any("same as" in lab for s in qs.SPECS for lab in s.choice_labels)
    # D30: every INPUT_PW cell_dofree value, in PQ-A §1.3's fixed order
    assert by["qe.cell_dofree"].choices == (
        "all", "shape", "2Dxy", "2Dshape", "x", "ibrav", "a", "b", "c", "fixa", "fixb", "fixc", "y", "z", "xy", "xz",
        "yz", "xyz", "volume", "epitaxial_ab", "epitaxial_ac", "epitaxial_bc")
    # aliases (E17): accepted and written in their canonical spelling
    assert reasons("SP", {"qe.diagonalization": "ParO", "scf.smearing": True, "qe.smearing": "cold"}) == []
    assert qs.canonical("qe.diagonalization", "ParO") == "paro"
    assert qs.canonical("qe.smearing", "f-d") == "fermi-dirac"
    assert qs.canonical("qe.assume_isolated", "mt") == "martyna-tuckerman"
    assert qs.canonical("qe.mixing_mode", "TF") == "TF"
    # the functional labels are the names alone (UX-1 §1.9), a nonlocal-vdW name with its suffix (README rule 3)
    from mace.codes import labels
    for name, label in zip(by["method.functional"].choices, by["method.functional"].choice_labels):
        assert label == name + (labels.NONLOCAL_VDW_SUFFIX if name in caps.NONLOCAL_VDW else ""), name


# --- 7. defaults -------------------------------------------------------------------------------------------------

RY, BOHR = units.RY_TO_EV, units.BOHR_TO_ANGSTROM

# (kind, spec key, tier, value in the spec's units): INPUT_PW default (QE_PARITY §1.1) x the
# DEFAULTS_DEVIATIONS.md §3 factor (tests/data/defaults_deviations.md rows), by hand:
DEFAULT_CASES = [
    ("SP", "scf.energy_tol", "Standard", 1e-6 * 0.1 * RY),       # conv_thr 1e-6 Ry x 0.1 = 1e-7 Ry
    ("SP", "scf.energy_tol", "Tight", 1e-6 * 1e-3 * RY),         # x 0.001 = 1e-9 Ry
    ("SP", "scf.energy_tol", "VeryTight", 1e-6 * 1e-5 * RY),     # x 1e-5 = 1e-11 Ry
    ("SP", "scf.energy_tol", "Loose", 1e-6 * RY),                # Loose row "none": 1e-6 Ry
    ("OPT", "scf.energy_tol", "Standard", 1e-6 * RY),            # OPT Standard row "none"
    ("OPT", "scf.energy_tol", "Tight", 1e-6 * 0.01 * RY),        # x 0.01 = 1e-8 Ry
    ("SP", "scf.max_cycles", None, 300),                         # electron_maxstep 100 x 3 (QE's row, §10)
    ("OPT", "scf.max_cycles", None, 300),                        # the same row for every kind
    ("OPT", "opt.grad_rms_tol", "Standard", 1e-3 * RY / BOHR),   # forc_conv_thr 1e-3 Ry/bohr
    ("OPT", "opt.grad_rms_tol", "Tight", 3e-4 * RY / BOHR),      # x 0.3 = 3e-4 Ry/bohr (QE's row, §10)
    ("OPT", "opt.grad_rms_tol", "VeryTight", 1e-4 * RY / BOHR),  # x 0.1
    ("OPT", "opt.grad_rms_tol", "Loose", 3e-3 * RY / BOHR),      # x 3
    ("OPT", "opt.energy_tol", "Standard", 1e-4 * RY),            # etot_conv_thr 1e-4 Ry
    ("OPT", "opt.energy_tol", "Tight", 1e-5 * RY),               # x 0.1
    ("OPT", "opt.energy_tol", "VeryTight", 1e-6 * RY),           # x 0.01
    ("OPT", "opt.energy_tol", "Loose", 1e-3 * RY),               # x 10
    ("OPT", "opt.max_steps", None, 400),                         # nstep 50 x 8
]


@pytest.mark.parametrize("kind,key,tier,want", DEFAULT_CASES)
def test_defaults_resolve(qe, kind, key, tier, want):
    spec = next(s for s in specs(kind) if s.key == key)
    got = schema.resolve_default(spec, code="qe", selection=sel(kind), tier=tier)
    assert got.value == pytest.approx(want, rel=1e-12), got


def test_defaults_resolve_rest(qe):
    by = {k: r for k, r in resolved("SP")[0].items()}
    assert (by["spin.polarized"].value, by["spin.polarized"].origin) == (True, "deviation")      # nspin 2
    # D12: the row value 0.068028 eV exactly (a qe.* spec on a mace_choice row carries eV, QE.md Q0 units rule)
    assert (by["qe.float_smearing"].value, by["qe.float_smearing"].origin) == (0.068028, "deviation")
    # V2: 0.068028 eV / RY_TO_EV 13.605693122994 eV/Ry (mace/core/units.py:11, HARTREE_TO_EV 27.211386245988 at
    # mace/constants.py:18 halved) = 0.0049999658 Ry, 3.42e-8 Ry below D57's 0.005 Ry
    assert abs(0.068028 / RY - 0.005) < 1e-7
    assert format(0.068028 / RY, ".5g") == "0.005"                       # the writer's degauss format (QE.md W1)
    assert (by["qe.cutoff_hint"].value, by["qe.cutoff_hint"].origin) == ("hint:normal", "deviation")
    opt = resolved("OPT")[0]
    assert opt["qe.cutoff_hint"].value == "hint:high"
    assert by.get("qe.nqx") is None or by["qe.nqx"].value is None                                # ruling 6: the k mesh
    # manual_default per kind (CRT-D M1, CRT-E E5)
    with pytest.raises(KeyError):
        qe.manual_default("opt.cell_dofree", "SP")
    assert qe.manual_default("opt.cell_dofree", "OPT").value is NO_MANUAL_DEFAULT
    for setting in ("box.vacuum", "structure.periodicity", "basis.pw_cutoff", "kmesh.density", "scf.tier"):
        for kind in ("SP", "OPT"):
            assert qe.manual_default(setting, kind).value is NO_MANUAL_DEFAULT, (setting, kind)
    assert qe.manual_default("opt.tier", "OPT").value is NO_MANUAL_DEFAULT
    for setting in [s for s in qdefaults.settings("OPT") if s.startswith("opt.")]:
        with pytest.raises(KeyError):
            qe.manual_default(setting, "SP")
    assert {s for s in qdefaults.settings("OPT") if s.startswith("opt.")} >= {
        "opt.cell_dofree", "opt.stress_tol", "opt.cell_relax", "opt.tier", "opt.grad_rms_tol", "opt.energy_tol",
        "opt.max_steps", "opt.trust_radius_max"}
    # a Loose parent's follow-up stays Loose (QC7)
    parent = {"scf.tier": "Loose", "opt.tier": "Loose"}
    got = resolved("OPT", parent_values=parent)[0]
    assert (got["scf.tier"].value, got["scf.tier"].origin) == ("Loose", "parent")
    assert got["opt.grad_rms_tol"].value == pytest.approx(3e-3 * RY / BOHR, rel=1e-12)   # Loose x 3
    # periodicity, cell freedom and vacuum from the detected dimensionality (origins policy / deviation)
    for make, d, dofree in ((diamond, 3, "all"), (hbn, 2, "2Dxy"), (polyacetylene, 1, "x")):
        got = resolved("OPT", structure=make())[0]
        assert (got["qe.periodicity"].value, got["qe.periodicity"].origin) == (d, "policy")
        assert (got["qe.cell_dofree"].value, got["qe.cell_dofree"].origin) == (dofree, "policy")
        if d < 3:
            assert (got["qe.vacuum"].value, got["qe.vacuum"].origin) == (20.0, "deviation")
        else:
            assert "qe.vacuum" not in got                                   # hidden for 3D
    assert resolved("SP", structure=hbn())[1] == []


# --- 8. the OPT labels and cell_dofree -----------------------------------------------------------------------------

def test_opt_labels_and_cell_dofree(qe):
    by = {s.key: s for s in qs.SPECS}
    labels = dict(zip(by["qe.cell_dofree"].choices, by["qe.cell_dofree"].choice_labels))
    # UX-2 §1, each against INPUT_PW 7.5 cell_dofree https://www.quantum-espresso.org/Doc/INPUT_PW.html#cell_dofree
    assert labels["all"] == "Cell and atoms" and labels["2Dxy"] == "In-plane cell and atoms"          # QC17
    assert labels["x"] == "Only x (chain length)" and labels["fixc"] == "Fix c"
    assert labels["shape"] == "Cell shape and atoms (constant volume)"                              # E13
    assert labels["2Dshape"] == "In-plane shape and atoms (constant area)"
    assert labels["epitaxial_ab"] == "Epitaxial ab (only c moves)" and labels["volume"] == "Volume only (shape kept)"
    # V2: cell_base.f90:751-755@qe-7.4.1 (volume stops unless ibrav=1), latgen.f90:749-751 ("With ibrav=0,
    # cell_dofree='ibrav' has no effect"), INPUT_PW.def:1685-1686 (2D: 2Dxy/2Dshape keep the vacuum axis fixed)
    assert reasons("OPT", {"qe.cell_dofree": "volume"}) == [caps.R38]
    assert reasons("OPT", {"qe.cell_dofree": "ibrav"}) == [caps.R39]
    r41_2 = caps.R41.format(d=2, allowed="2Dxy, 2Dshape or fixc")
    r41_1 = caps.R41.format(d=1, allowed="x")
    for v in ("all", "shape"):
        assert reasons("OPT", {"qe.cell_dofree": v}, hbn()) == [r41_2], v
    for v in ("2Dxy", "2Dshape", "fixc"):
        assert reasons("OPT", {"qe.cell_dofree": v}, hbn()) == [], v
    assert reasons("OPT", {"qe.cell_dofree": "2Dxy"}, polyacetylene()) == [r41_1]
    assert reasons("OPT", {"qe.cell_dofree": "x"}, polyacetylene()) == []
    assert reasons("OPT", {"qe.periodicity": 3, "qe.cell_dofree": "all"}, hbn()) == []
    from mace.calculations import deviations
    assert by["method.functional"].default == "HSE06" == deviations.deviation_for("method.functional", "OPT").value
    assert by["method.dispersion"].default == "D3BJ" == deviations.deviation_for("method.dispersion", "OPT").value
    opt_relax = next(s for s in specs("OPT") if s.key == "opt.cell_relax")
    assert opt_relax.check_fn is None                                     # R21, R22 are the writer's (CRT-C M1)


# --- 9. the new specs ----------------------------------------------------------------------------------------------

def test_new_specs(qe):
    r35 = "Quantum ESPRESSO writes the dimensionality MACE detected (3D): give a structure cut to 2D to change it"
    assert reasons("SP", {"qe.periodicity": 2}, diamond()) == [r35]
    assert reasons("SP", {"qe.periodicity": 3}, hbn()) == []
    assert reasons("SP", {"qe.periodicity": 2}) == []                     # no structure: the writer re-checks
    assert reasons("SP", {"qe.periodicity": 0}) == []                     # 0D: a Martyna-Tuckerman box
    assert reasons("OPT", {"qe.cell_only": True, "qe.fixed_atoms": [1]}) == [caps.R36]
    assert reasons("OPT", {"qe.cell_only": True}) == []
    base_vals = {"scf.smearing": True, "qe.smearing_temperature": 298.15}
    assert reasons("SP", {**base_vals, "qe.smearing": "gaussian"}) == [caps.R37b]
    assert reasons("SP", {**base_vals, "qe.smearing": "fermi-dirac"}) == []
    assert reasons("SP", {**base_vals, "qe.smearing": "fd"}) == []
    assert reasons("SP", base_vals) == []                                 # None: the writer's Fermi-Dirac (E6)
    # V2: CRYSTAL's form (Crystal_d12/d12_interactive.py:897-898, width_Ha = T / 315775); by hand
    # 298.15 / 315775 = 9.441849418e-4 Ha, x 2 = 0.0018883698836 Ry
    assert qs.degauss_from_temperature(298.15) == pytest.approx(0.0018883698836, rel=1e-10)
    by = {s.key: s for s in qs.SPECS}
    assert by["qe.press"].units == "kbar" and by["qe.press_conv_thr"].units == "kbar"
    assert (by["qe.symprec"].constraints.min, by["qe.symprec"].constraints.max) == (1e-8, 0.1)
    assert reasons("SP", {"qe.symprec": 0.5}) and reasons("SP", {"qe.symprec": 1e-5}) == []
    assert by["qe.cell"].choices == ("primitive", "conventional", "input")
    # Makov-Payne on a molecule (pw.x 7.4.1 reads the cubic ibrav=0 box MACE writes, input.f90:1698-1703) or a charged
    # simple-cubic 3D cell (tests/test_qe_charged_cells.py), so a neutral crystal gets R34_NEUTRAL; ESM on a 2D slab
    # only (MACE centers it at z = 0); without a structure the writer checks again
    assert reasons("SP", {"qe.assume_isolated": "makov-payne"}, diamond()) == [caps.R34_NEUTRAL]
    assert reasons("SP", {"qe.assume_isolated": "mp"}, hbn()) == [caps.R34]
    assert reasons("SP", {"qe.assume_isolated": "makov-payne", "qe.periodicity": 0}) == []
    assert reasons("SP", {"qe.assume_isolated": "makov-payne"}) == []
    assert reasons("SP", {"qe.assume_isolated": "esm"}, hbn()) == []
    assert reasons("SP", {"qe.assume_isolated": "esm"}, diamond()) == [caps.ESM_CENTERED]
    assert reasons("SP", {"qe.assume_isolated": "esm", "qe.periodicity": 0}) == [caps.ESM_CENTERED]
    # use_all_frac with a hybrid ("may lead to wrong results for hybrid functionals", INPUT_PW.def:987)
    assert reasons("SP", {"qe.use_all_frac": True}) == [caps.USE_ALL_FRAC_HYBRID]      # the HSE06 default
    assert reasons("SP", {"qe.use_all_frac": True, "method.functional": "PBE"}) == []
    assert reasons("SP", {"qe.startingwfc": "file"}) == [caps.R28k]
    # QC9 (input.f90:2113-2119@qe-7.4.1, INPUT_PW ecutfock "Not implemented for stress calculation"); R17 (pw.x stops
    # at ecutrho <= ecutwfc); INPUT_PW cell_dynamics: bfgs needs ion_dynamics bfgs, and back (INPUT_PW.def:2510, 2871)
    assert reasons("SP", {"qe.ecutwfc": 40.0, "qe.ecutfock": 30.0}) == [caps.ECUTFOCK_RANGE.format(lo=40.0, hi=160.0)]
    assert reasons("SP", {"qe.ecutwfc": 40.0, "qe.ecutfock": 80.0}) == []
    assert reasons("OPT", {"qe.ecutwfc": 40.0, "qe.ecutfock": 80.0}) == [caps.R23]
    assert reasons("OPT", {"qe.ecutfock": 80.0}) == []                    # cutoffs unknown: the writer re-checks
    assert reasons("SP", {"qe.ecutwfc": 40.0, "qe.ecutrho": 40.0}) == [caps.R17.format(x=40.0)]
    assert reasons("OPT", {"qe.cell_dynamics": "damp-w"}) == [caps.ION_BFGS_CELL]
    assert reasons("OPT", {"qe.cell_dynamics": "damp-w", "qe.ion_dynamics": "damp"}) == []
    assert reasons("OPT", {"qe.ion_dynamics": "damp"}) == [caps.ION_CELL_BFGS]
    assert reasons("OPT", {"qe.ion_dynamics": "fire"}) == [caps.ION_FIRE_CELL]
    assert reasons("OPT", {"qe.ion_dynamics": "fire", "opt.cell_relax": False}) == []
    assert reasons("OPT", {"qe.exxdiv_treatment": "vcut_ws", "qe.x_gamma_extrapolation": False}) == [caps.R25]
    assert reasons("SP", {"qe.exxdiv_treatment": "vcut_ws", "qe.x_gamma_extrapolation": False}) == []


# --- 10. the KEYS table --------------------------------------------------------------------------------------------

# V2: the "pw.x keys" column of QE_PARITY.md §2's L120 rows (A7, A8, B13, C11, H5-H7, I1-I2, J7, K5, L8, N1-N3, O2,
# P1-P3, Q6), the two CRT-C B2 value rows (B5 volume, ibrav) and the P rows (Q0 plumbing, §2.4 D4/D5/D8, §2.17 Q4,
# §1.1 wfcdir); B_field (H7) is not an INPUT_PW 7.4.1 variable
L_PAIRS = [("calculation", "bands"), ("calculation", "nscf"), ("calculation", "md"), ("calculation", "vc-md"),
           ("ion_velocities", None), ("ion_temperature", None), ("tempw", None), ("tolp", None), ("delta_t", None),
           ("nraise", None), ("ATOMIC_VELOCITIES", None), ("CONSTRAINTS", None), ("cell_dofree", "volume"),
           ("cell_dofree", "ibrav")] + [(k, None) for k in (
               "dipfield", "tefield", "edir", "emaxpos", "eopreg", "eamp", "gate", "zgate", "relaxz", "block",
               "block_1", "block_2", "block_height", "noncolin", "angle1", "angle2", "lforcet",
               "starting_spin_angle", "report", "lspinorb", "constrained_magnetization", "lambda",
               "fixed_magnetization", "HUBBARD", "Hubbard_occ", "Hubbard_alpha", "Hubbard_beta",
               "starting_ns_eigenvalue", "mixing_fixed_ns")] + [
           ("occupations", "from_input"), ("OCCUPATIONS", None), ("one_atom_occupations", None),
           ("K_POINTS", "tpiba_b"), ("K_POINTS", "crystal_b"), ("K_POINTS", "tpiba_c"), ("K_POINTS", "crystal_c"),
           ("ADDITIONAL_K_POINTS", None), ("startingwfc", "file"), ("startingpot", "file")] + [(k, None) for k in (
               "lelfield", "efield", "efield_cart", "efield_phase", "lberry", "gdir", "nppstr", "nberrycyc", "lorbm",
               "nextffield", "trism", "SOLVENTS", "lfcp", "starting_charge")]
P_PAIRS = [(k, None) for k in ("prefix", "outdir", "wfcdir", "pseudo_dir", "tprnfor", "tstress", "restart_mode",
                               "ibrav", "celldm", "A", "B", "C", "cosAB", "cosAC", "cosBC", "nat", "ntyp",
                               "space_group", "uniqueb", "origin_choice", "rhombohedral", "ion_positions")] + [
    ("ATOMIC_POSITIONS", "crystal_sg")]
# curated specs that write no pw.x key of their own (writer data, recorded only, or the selection's hint)
NO_KEY = {"qe.symprec", "qe.cutoff_hint", "scf.tier", "opt.tier", "qe.periodicity", "qe.vacuum", "qe.cell"}


def test_keys_table(qe):
    pairs = [(r.key, r.value) for r in qs.KEYS]
    assert len(pairs) == len(set(pairs))                                  # unique on (key, value)
    g_specs = {k for r in qs.KEY_TABLE if r.tag in ("G", "O") for k in r.spec}   # O: PQ-B2's generated overrides
    shown = {s.key for kind in ("SP", "OPT") for s in specs(kind)}
    assert g_specs <= shown | {"opt.cell_relax"}, g_specs - shown
    writers = shown - NO_KEY - {"scf.mixing_fraction"} - {k for k in shown if k.startswith("magnetic.")}
    assert writers - g_specs == set() or writers - g_specs <= NO_KEY, writers - g_specs
    for r in qs.KEYS:
        assert (r.tag == "G") == (r.refusal is None), r
        assert r.where in ("&CONTROL", "&SYSTEM", "&ELECTRONS", "&IONS", "&CELL") or r.where.startswith("CARD:"), r
        if r.tag == "G":
            assert r.value is None and r.spec, r
    for key, value in L_PAIRS:
        row = qs.key_row(key, value)
        assert row is not None and (row.key, row.value) == (key, value) and row.tag == "L", (key, value)
        assert not base.lint_reason(row.refusal), (key, value, row.refusal)
    for key, value in P_PAIRS:
        row = qs.key_row(key, value)
        assert (row.key, row.value, row.tag) == (key, value, "P"), (key, value)
        assert not base.lint_reason(row.refusal)
    assert {(r.key, r.value) for r in qs.KEYS if r.tag == "L"} == set(L_PAIRS)
    assert {(r.key, r.value) for r in qs.KEYS if r.tag == "P"} == set(P_PAIRS)
    print("KEYS: %d rows (G %d, L %d, P %d)" % (len(qs.KEYS), *(sum(r.tag == t for r in qs.KEYS) for t in "GLP")))
    assert qe.key_refusal("tot_charge") is None                          # a G row (PQ-CHG: charged 3D cells)
    assert qe.key_refusal("starting_charge") == caps.R8_START == \
        "Quantum ESPRESSO does not run per-species starting charges (it runs: a net charge on 3D cells and molecules)"
    assert qe.key_refusal("prefix") == "prefix is set by MACE's Quantum ESPRESSO writer (it stages and reads the run through it)"
    assert qe.key_refusal("calculation", "md") == "Quantum ESPRESSO does not run MD (it runs: SP, OPT)"                # A8
    assert qe.key_refusal("calculation") is None and qe.key_refusal("ecutwfc") is None
    assert qe.key_refusal("calculation", "relax") is None                 # falls back to the G key row
    assert qe.key_refusal("cell_dofree", "volume") == caps.R38
    assert qe.key_refusal("no_such_key") is None


# --- 11. the closed input_dft list ---------------------------------------------------------------------------------

def test_input_dft_names():
    tool = REPO_ROOT / "tests" / "tools" / "qe_dft_names.py"
    names = dft_names.PW_DFT_SHORT_NAMES
    if not names:
        pytest.skip("the input_dft list was not built (no qe-7.4.1 source at generation time)")
    copies = REPO_ROOT.parent / "crt-c-w15" / "qe741"
    if copies.is_dir():                                                   # the generator on the pinned files
        out = subprocess.run([sys.executable, "-I", str(tool), "--source", str(copies), "--check"],
                             capture_output=True, text=True, timeout=120)
        assert out.returncode == 0, out.stderr
        assert set(out.stdout.split()) == set(names)
    assert len(names) == 69                                               # the generator's count (module docstring)
    for name in ("PBE", "PBE0", "B3LYP", "HSE", "SCAN", "LDA", "VDW-DF2", "pbesol", "BEEF-VDW", "RVV10"):
        assert dft_names.check_input_dft(name) is None, name
    for name in ("HSESOL", "PBESOL0", "VDW-DF3", "SLA+PW", "SLA", "", "VDW-DF-X"):
        got = dft_names.check_input_dft(name)
        assert got and not base.lint_reason(got), name
    assert dft_names.check_input_dft("HSESOL") == ("HSESOL is not a pw.x functional name MACE can check: pw.x would "
                                                   "accept it silently as a broken functional")
    assert dft_names.check_input_dft("XC-000I-000I-430L-000I-000I-000I") is None                     # QE.md E3


# --- 12. decision 58 over the catalog ------------------------------------------------------------------------------

def test_decision_58_catalog(qe, monkeypatch):
    from test_defaults_overridable import cases, reachable, uncovered
    assert uncovered("qe") == []
    seen = 0
    for kind, cls, s in cases("qe"):
        got = schema.specs_for(s)
        for spec in got:
            if spec.scope == "generic" and isinstance(spec.default, DefaultRule) and reachable(spec, got, s) is not None:
                qe.manual_default(spec.default.setting, kind)            # test_no_dead_controls, inline
                seen += 1
        overrides = qe.override_keys(kind)
        for spec in got:
            if spec.key in ("calc_type", "method.functional", "method.dispersion") or spec.key.startswith("magnetic."):
                assert spec.record is False and spec.key not in overrides
            else:
                assert spec.record is True and spec.key in overrides, (kind, spec.key)
    assert seen
    fn = next(sp for sp in qs.SPECS if sp.key == "method.functional")
    from mace.methods.dft import QE_INPUT_DFT
    assert [c.value for c in schema._offered_choices(fn, {}, None) if c.offered] == list(QE_INPUT_DFT)     # PQ-B2
    # SP: no Optimization spec is reachable (none is listed: their field refs name OPT's generic fields)
    sp_specs = schema.specs_for(sel("SP"))
    assert [sp.key for sp in sp_specs if qs.section_of(sp) == "optimization" and
            reachable(sp, sp_specs, sel("SP")) is not None] == []
    opt_specs = schema.specs_for(sel("OPT"))
    assert all(sp.visible_when is not None and "axis:calc_type" in schema._refs(sp.visible_when)
               for sp in opt_specs if sp.section == "optimization")
    # the hybrid gates read the mirror: each gated spec is reachable through the first name in QE_INPUT_DFT order
    # that opens its gate (qs.HSE_TYPE for screening_parameter, qs.HYBRIDS for the other two; V2: qe/schema.py
    # HYBRIDS, HSE_TYPE); reachable() walks the choices in order, so no earlier name (PBE, PBESOL) opens one
    gated = [sp for sp in opt_specs if "field:method.functional" in schema._refs(sp.visible_when)]
    assert {sp.key for sp in gated} == {"qe.screening_parameter", "qe.exx_fraction", "qe.exx_maxstep"}
    for sp in gated:
        opens = qs.HSE_TYPE if sp.key == "qe.screening_parameter" else qs.HYBRIDS
        first = next(n for n in QE_INPUT_DFT if n in opens)
        assert reachable(sp, opt_specs, sel("OPT")) == {"method.functional": first}, sp.key


# --- 13. UX-2 §1: the method type and the functional groups (README rule 3) ---------------------------------------

#: CRYSTAL's group of each functional both codes list (V2: d12_constants.py:784-928, the category each sits in)
CRYSTAL_GROUP = {"SVWN": "LDA/LSD Functionals", "BLYP": "GGA Functionals", "PBE": "GGA Functionals",
                 "PBESOL": "GGA Functionals", "PWGGA": "GGA Functionals", "SOGGA": "GGA Functionals",
                 "WCGGA": "GGA Functionals", "SCAN": "meta-GGA Functionals", "r2SCAN": "meta-GGA Functionals",
                 "SCAN0": "meta-GGA Functionals", "B3LYP": "Hybrid Functionals (including range-separated)",
                 "PBE0": "Hybrid Functionals (including range-separated)",
                 "PBESOL0": "Hybrid Functionals (including range-separated)",
                 "HSE06": "Hybrid Functionals (including range-separated)",
                 "HSEsol": "Hybrid Functionals (including range-separated)"}


def test_functional_groups_and_method_type(qe):
    from mace.codes import labels
    fn = next(s for s in qs.SPECS if s.key == "method.functional")
    assert [g for g, _ in fn.choice_groups] == [g for _, g in labels.DFT_GROUPS]      # fixed groups, fixed numbers
    assert dict(fn.choice_groups)["Composite (3c)"] == ()                              # empty, listed grayed
    assert labels.SHORT_REASONS[("qe", "method.functional", "group:3C")] == "none in Quantum ESPRESSO"
    assert qs.NONLOCAL_VDW_SUFFIX == labels.NONLOCAL_VDW_SUFFIX
    for name, group in CRYSTAL_GROUP.items():
        assert labels.group_label_of(fn, name) == group, name
    gga = dict(fn.choice_groups)["GGA Functionals"]
    # V2: qe/schema.py RUNGS (the nonlocal vdW family is rung GGA), caps.NONLOCAL_VDW's order, numbered 7-11
    assert list(gga[6:]) == list(caps.NONLOCAL_VDW)
    nums = dict(zip(fn.choices, labels.choice_numbers(fn)))
    assert [nums[n] for n in caps.NONLOCAL_VDW] == [7, 8, 9, 10, 11]
    lab = dict(zip(fn.choices, fn.choice_labels))
    assert lab["vdW-DF"] == "vdW-DF (nonlocal vdW)" and lab["HSE06"] == "HSE06"
    choices = schema._offered_choices(fn, {}, None)
    assert schema._parse_answer(fn, "vdW-DF", choices) == "vdW-DF"                    # typed name still selects
    mt = qs.method_types()
    assert [(c.value, c.label, c.offered) for c in mt] == [
        ("HF", "Hartree-Fock (HF)", False), ("DFT", "Density Functional Theory (DFT)", True), ("POSTHF", "Post-HF", False)]
    assert [(c.value, c.label) for c in mt] == list(labels.METHOD_TYPES) == list(qs.METHOD_TYPES)
    assert mt[0].reason == caps.R6 and mt[0].short == labels.SHORT_REASONS[("qe", "method_type", "HF")]
    assert mt[2].short == "later" and mt[2].later
    assert schema._not_available(mt[0]) == "Hartree-Fock (HF) is not available: " + caps.R6
    pf = next(s for s in qs.SPECS if s.key == "qe.pseudo_family")
    assert pf.choice_groups == (("PseudoDojo (norm-conserving)", qs.PSEUDO_FAMILIES[:3]),
                                ("Your own", ("user",)))
    assert [c.label for c in qs.pseudo_family_choices()] == ["PBE v0.5", "PBE v0.4.1", "PBEsol v0.4.1", "Folder (pseudo_dir)"]


#: UX-2 §1, copied: each section's Basic and Advanced keys in order (a merged control's keys in its place: the
#: wavefunction cutoff, the k-point mesh, SCF tolerances, What to optimize, Convergence); qe.dftd3_threebody is in no
#: section (R10: the -3B dispersion names set it, step 0)
UX2_LAYOUT = {
    "structure": (("qe.vacuum",),
                  ("qe.periodicity", "qe.assume_isolated", "qe.symmetry", "qe.cell", "qe.symprec", "qe.noinv",
                   "qe.use_all_frac")),
    "method": (("method.functional", "method.dispersion", "qe.pseudo_family", "qe.cutoff_hint", "qe.ecutwfc",
                "qe.ecutrho", "spin.polarized", "magnetic.order", "magnetic.cell", "magnetic.supercell", "magnetic.pick",
                "magnetic.with_fm", "magnetic.with_nm"),          # ecutrho Basic: round 70 Q1 (QE's DFT-grid counterpart)
               ("magnetic.moments", "magnetic.symprec", "qe.starting_magnetization", "spin.initial_moment", "spin.lock", "qe.float_smearing",
                "qe.nbnd", "qe.screening_parameter", "qe.exx_fraction", "qe.exxdiv_treatment",
                "qe.x_gamma_extrapolation", "qe.nqx", "qe.ecutvcut", "qe.ecutfock")),
    "kpoints_scf": (("kmesh.grid", "kmesh.spacing", "scf.tier", "scf.energy_tol", "scf.max_cycles", "scf.smearing",
                     "scf.smearing_width", "qe.smearing"),
                    ("qe.smearing_temperature", "qe.mixing_beta", "qe.mixing_mode", "qe.mixing_ndim",
                     "qe.diagonalization", "qe.startingwfc", "qe.startingpot", "qe.scf_must_converge",
                     "qe.exx_maxstep", "qe.disk_io", "qe.max_seconds", "qe.nr", "qe.nrs")),
    "optimization": (("opt.cell_relax", "qe.cell_only", "opt.tier", "opt.grad_rms_tol", "opt.energy_tol",
                      "qe.press_conv_thr", "qe.press", "opt.max_steps"),   # Target pressure Basic, as CRYSTAL's
                     ("qe.cell_dofree", "opt.trust_radius_max", "qe.trust_radius_min", "qe.trust_radius_ini",
                      "qe.ion_dynamics", "qe.cell_dynamics", "qe.bfgs_ndim", "qe.upscale", "qe.pot_extrapolation",
                      "qe.wfc_extrapolation", "qe.cell_factor", "qe.wmass", "qe.fixed_atoms")),
    "charge": (("qe.tot_charge",), ()),
}


def test_every_key_in_its_section_basic_or_advanced(qe):
    from mace.codes.qe import prompts
    lay = prompts.layout(sel("OPT"))
    adv = dict(lay.advanced)
    got = {}
    for _, key, _ in qs.CATALOG:
        sec = lay.section_of[key]
        if sec in lay.hidden_sections:
            continue
        basic, advanced = got.setdefault(sec, ([], []))
        (advanced if adv[key] else basic).append(key)
    assert {s: (tuple(b), tuple(a)) for s, (b, a) in got.items()} == UX2_LAYOUT
    assert lay.section_of["qe.dftd3_threebody"] in lay.hidden_sections
    merged = {m.id: m.keys for m in lay.merged}
    assert merged == {"basis.cutoff": ("qe.cutoff_hint", "qe.ecutwfc"), "kmesh": ("kmesh.grid", "kmesh.spacing"),
                      "scf.tolerances": ("scf.tier", "scf.energy_tol"),
                      "opt.what": ("opt.cell_relax", "qe.cell_only", "qe.cell_dofree"),
                      "opt.convergence": ("opt.tier", "opt.grad_rms_tol", "opt.energy_tol")}
    assert [(q.id, q.before) for q in lay.questions] == [("method.type", "method.functional")]
