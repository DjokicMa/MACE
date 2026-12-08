"""The pw.x input writer (``mace.codes.qe.write``; PQ-B §2, QE.md Q1-Q10).

``qe`` is registered for this module (as ``tests/test_codes_qe_capabilities.py`` does) and unregistered after,
unless it was registered already. No UPF is committed: each test writes synthetic UPF text, named as the
PseudoDojo files (``<El>_std.upf``, ``pseudo_type="NC"``, the ``z_valence`` below), into ``tmp_path`` and names it
in a site file (``use_user_folder``: ``[qe] pseudo_dir`` and ``default_pseudo_family = "user"``, PQ-D §1.6). The
goldens under ``tests/data/qe/golden_inputs/`` are compared byte for byte; the pw.x 7.4.1 runs of PQ-B §5 used them
with the real PseudoDojo files.
"""
import json
import math
import re
from pathlib import Path

import pytest

from mace import codes
from mace.codes import schema
from mace.codes.qe import capabilities as caps
from mace.codes.qe import schema as qschema
from mace.codes.qe import write
from mace.core.calculation import CalculationSpec
from mace.core.methods import MethodDescriptor
from mace.core.refusal import RefusedError
from mace.core.selection import OfferContext, PartialSelection
from mace.core.units import BOHR_TO_ANGSTROM

import qe_cells as cells

DATA = Path(__file__).resolve().parent / "data" / "qe"
GOLDEN = DATA / "golden_inputs"
ENTRY = codes.CodeEntry("qe", "mace.codes.qe.backend:QEBackend", "QE")

#: test data, not physics: the valence charges the synthetic UPFs carry (PseudoDojo NC SR v0.4.1's; Fe 16 and
#: Ni 18 as PQ-H0 F10 and F11 divide by them: 0.1375 = 2.2 / 16, 0.0944444444 = 1.7 / 18)
Z_VALENCE = {"H": 1, "B": 3, "C": 4, "N": 5, "O": 6, "Si": 4, "Fe": 16, "Ni": 18}
#: the functional each synthetic file names (Si is the PBEsol table's file, as F12 ran it)
FUNCTIONAL = {"Si": "PBESOL"}


def upf_text(element: str) -> str:
    return ('<UPF version="2.0.1">\n<PP_INFO>synthetic test data for MACE</PP_INFO>\n<PP_HEADER\n'
            '   element="%s"\n   pseudo_type="NC"\n   functional="%s"\n   z_valence="%8.2f"\n/>\n</UPF>\n'
            % (element, FUNCTIONAL.get(element, "PBE"), Z_VALENCE[element]))


def write_upfs(folder: Path, elements=tuple(Z_VALENCE)) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for el in elements:
        (folder / ("%s_std.upf" % el)).write_text(upf_text(el), encoding="utf-8", newline="\n")
    return folder


@pytest.fixture(scope="module", autouse=True)
def qe_code():
    added = False
    try:
        codes.entry("qe")
    except codes.UnknownCode:
        codes.register(ENTRY)
        added = True
    yield
    if added:
        codes._unregister("qe")


def use_user_folder(monkeypatch, site: Path, folder: Path) -> None:
    """The user folder through the production route (PQ-D §1.6): a site file naming it as ``[qe] pseudo_dir`` and
    ``[qe] default_pseudo_family = "user"``, so a run without ``qe.pseudo_family`` takes it."""
    site.write_text('[qe]\npseudo_dir = "%s"\ndefault_pseudo_family = "user"\n' % folder, encoding="utf-8")
    monkeypatch.setenv("MACE_SITE_CONFIG", str(site))


@pytest.fixture
def pseudo(tmp_path, monkeypatch):
    folder = write_upfs(tmp_path / "pseudo")
    use_user_folder(monkeypatch, tmp_path / "site.toml", folder)
    return folder


def selection(kind):
    return PartialSelection(code="qe", calc_type=kind, extra={"method_class": "dft"})


def make_calc(kind, values=None, *, name="PBE", dispersion="D3BJ", rung="GGA", checked=True):
    """The calculation a caller builds: validated without a structure, the options map recorded (CODES §10)."""
    sel = selection(kind)
    specs = schema.specs_for(sel)
    values = dict(values or {})
    mirrors = {s.key: s for s in specs}
    if name in mirrors["method.functional"].choices:
        values.setdefault("method.functional", name)
    values.setdefault("method.dispersion", dispersion or "none")
    resolved, refusals = schema.validate_with_origins(specs, values, sel, draw_seed=True)
    assert not (checked and refusals), refusals
    options = schema.provenance_settings(resolved, specs)["options"]
    method = MethodDescriptor("dft", name, rung=rung, dispersion=dispersion)
    return CalculationSpec(method=method, calc_type=kind, code="qe", settings={"options": options})


def _write(kind, structure, values, folder, **method):
    folder.mkdir(parents=True, exist_ok=True)
    return write.write_input(codes.get("qe"), make_calc(kind, values, **method), folder, structure=structure,
                             parent=None, job_name="job")


def write_case(kind, structure, values, folder, **method):
    """A write that must succeed; it needs ASE's masses (QE.md Q3 item 6), which CI's main job does not install."""
    pytest.importorskip("ase")
    return _write(kind, structure, values, folder, **method)


def refused(kind, structure, values, folder, **method):
    with pytest.raises(RefusedError) as exc:
        _write(kind, structure, values, folder, **method)
    assert not list(folder.iterdir()) if folder.exists() else True
    return [r.reason for r in exc.value.refusals]


def pwi_keys(text):
    """``{key: value text}`` of the namelists and the cards of a pw.x input."""
    out, card = {}, None
    for line in text.splitlines():
        s = line.strip()
        m = re.match(r"([A-Za-z_0-9()]+)\s*=\s*(.+)$", s)
        if m and card is None:
            out[m.group(1)] = m.group(2).strip()
        elif s.startswith("&") or s == "/":
            card = None
        elif re.match(r"(ATOMIC_SPECIES|CELL_PARAMETERS|ATOMIC_POSITIONS|K_POINTS)\b", s):
            card = s.split()[0]
            out[card] = []
        elif card and s:
            out[card].append(s)
    return out


# --- 1. goldens -------------------------------------------------------------------------------------------------
# case -> (kind, structure factory, user values, method). Explicit qe.ecutwfc everywhere (QB-1): the PQ-H0
# fixture's value for a paired case (F03 82, F04/F05 90, F08 96, F10 90, F11 98, F12 36, F24 82/90 Ry), 60 Ry for
# the 8-atom pw.x checks. User k meshes only where a pw.x check runs a large cell (time; PQ-B §5).
GOLDENS = {
    "diamond_sp": ("SP", cells.diamond_primitive, {"qe.ecutwfc": 82.0}, {}),
    "diamond_relax": ("OPT", cells.diamond_f04, {"qe.ecutwfc": 90.0, "opt.cell_relax": False}, {}),
    "diamond_vcrelax": ("OPT", cells.diamond_primitive, {"qe.ecutwfc": 90.0}, {}),
    "diamond_vcrelax_press10": ("OPT", cells.diamond_primitive, {"qe.ecutwfc": 90.0, "qe.press": 10.0}, {}),
    "diamond_nosym": ("SP", cells.diamond_primitive, {"qe.ecutwfc": 82.0, "qe.symmetry": "off",
                                                      "kmesh.grid": (6, 6, 6)}, {}),
    "diamond_conventional": ("SP", cells.diamond_primitive, {"qe.ecutwfc": 60.0, "qe.cell": "conventional",
                                                             "kmesh.grid": (4, 4, 4)}, {}),
    "c8_shape": ("OPT", cells.diamond_c8_displaced, {"qe.ecutwfc": 60.0, "qe.cell": "input",
                                                     "qe.cell_dofree": "shape", "kmesh.grid": (4, 4, 4)}, {}),
    "c8_cell_only": ("OPT", cells.diamond_c8_displaced, {"qe.ecutwfc": 60.0, "qe.cell": "input",
                                                         "qe.cell_only": True, "kmesh.grid": (4, 4, 4)}, {}),
    "c8_fixed12": ("OPT", cells.diamond_c8_displaced, {"qe.ecutwfc": 60.0, "qe.cell": "input",
                                                       "opt.cell_relax": False, "qe.fixed_atoms": (0, 1),
                                                       "kmesh.grid": (4, 4, 4)}, {}),
    "hbn_sp": ("SP", cells.hbn_monolayer, {"qe.ecutwfc": 96.0}, {}),
    "hbn_relax": ("OPT", cells.hbn_monolayer, {"qe.ecutwfc": 96.0, "opt.cell_relax": False}, {}),
    "hbn_vcrelax_2dxy": ("OPT", cells.hbn_monolayer, {"qe.ecutwfc": 96.0}, {}),
    "pa_sp": ("SP", cells.polyacetylene, {"qe.ecutwfc": 82.0}, {}),
    "pa_relax": ("OPT", cells.polyacetylene, {"qe.ecutwfc": 90.0, "opt.cell_relax": False}, {}),
    "pa_vcrelax_x": ("OPT", cells.polyacetylene, {"qe.ecutwfc": 90.0}, {}),
    "si_pbesol": ("SP", cells.silicon_primitive, {"qe.ecutwfc": 36.0}, {"name": "PBESOL"}),
    "fe_bcc_fm": ("SP", cells.iron_bcc, {"qe.ecutwfc": 90.0}, {}),
    "nio_afm": ("SP", cells.nio_afm, {"qe.ecutwfc": 98.0}, {}),
    # PQ-B2 hybrids, each as its PQ-H0 run (key by key in tests/test_codes_qe_hybrids.py): F06a 82 Ry k 4 4 4,
    # F07 90 Ry k 4 4 4 (atoms only, R21), F09 84 Ry k 6 6 1, F16b/F15/F16_pbe0 36 Ry k 2 2 2
    "diamond_hse06_sp": ("SP", cells.diamond_primitive, {"qe.ecutwfc": 82.0, "kmesh.grid": (4, 4, 4)},
                         {"name": "HSE06", "rung": "hybrid"}),
    "diamond_hse06_relax": ("OPT", cells.diamond_f04, {"qe.ecutwfc": 90.0, "kmesh.grid": (4, 4, 4)},
                            {"name": "HSE06", "rung": "hybrid"}),
    "hbn_hse06_sp": ("SP", cells.hbn_monolayer, {"qe.ecutwfc": 84.0, "kmesh.grid": (6, 6, 1)},
                     {"name": "HSE06", "rung": "hybrid"}),
    # no D3: QE has no D3 parameters for HSEsol (QC2; a direct HSEsol + D3 is refused, PX-A's handoff drops it)
    "si_hsesol_sp": ("SP", cells.silicon_primitive, {"qe.ecutwfc": 36.0, "kmesh.grid": (2, 2, 2)},
                     {"name": "HSEsol", "rung": "hybrid", "dispersion": None}),
    "si_scan_sp": ("SP", cells.silicon_primitive, {"qe.ecutwfc": 36.0, "kmesh.grid": (2, 2, 2)},
                   {"name": "SCAN", "rung": "meta-GGA"}),
    "si_pbe0_sp": ("SP", cells.silicon_primitive, {"qe.ecutwfc": 36.0, "kmesh.grid": (2, 2, 2)},
                   {"name": "PBE0", "rung": "hybrid"}),
    # PQ-CHG charged 3D cells: diamond_sp at charge +2 (6 electrons), +1 with spin lock 1 and +1 without a lock
    # (7 electrons, the odd note); facts and the pw.x 7.4.1 runs in tests/test_codes_qe_charged.py
    "diamond_sp_charge_p2": ("SP", cells.diamond_primitive, {"qe.ecutwfc": 82.0, "qe.tot_charge": 2.0}, {}),
    "diamond_sp_charge_p1_lock1": ("SP", cells.diamond_primitive,
                                   {"qe.ecutwfc": 82.0, "qe.tot_charge": 1.0, "spin.lock": 1}, {}),
    "diamond_sp_charge_p1": ("SP", cells.diamond_primitive, {"qe.ecutwfc": 82.0, "qe.tot_charge": 1.0}, {}),
}
SUFFIXES = (".pwi", ".mace.json", ".pseudo.sha256")


def write_golden(case, folder):
    kind, factory, values, method = GOLDENS[case]
    return write_case(kind, factory(), values, folder, **method)


def without_inputs(side, written):
    """The bytes of the run record ``side`` without ``run.inputs`` (work order D6: the hashes of the inputs written,
    not kept in a golden), after checking that key by the writer's rule: one entry per input MACE wrote
    (``written``: ``{file name: role}``), each sha256 recomputed from the file beside the record."""
    import hashlib
    from mace.core.identity import canonical_json
    data = json.loads(side.read_text(encoding="utf-8"))
    inputs = data["run"].pop("inputs")
    assert inputs == [{"file": name, "role": role,
                       "sha256": hashlib.sha256((side.parent / name).read_bytes()).hexdigest()}
                      for name, role in written.items()], inputs
    return (canonical_json(data) + "\n").encode("utf-8")


@pytest.mark.parametrize("case", sorted(GOLDENS))
def test_golden_inputs(case, pseudo, tmp_path):
    paths = write_golden(case, tmp_path / case)
    assert [p.name for p in paths] == ["job" + s for s in SUFFIXES]
    for p in paths:
        want = (GOLDEN / case / p.name).read_bytes()
        assert b"\r" not in want
        got = without_inputs(p, {"job.pwi": "main"}) if p.name.endswith(".mace.json") else p.read_bytes()
        assert got == want, (case, p.name)


def test_every_golden_is_a_case():
    assert sorted(p.name for p in GOLDEN.iterdir() if p.is_dir()) == sorted(GOLDENS)


# --- 2. key by key against the PQ-H0 inputs that ran in pw.x 7.4.1 (QB-3, V2) ------------------------------------
PAIRS = {"diamond_sp": "F03_diamond_pbe_scf", "diamond_relax": "F04_diamond_relax",
         "diamond_vcrelax": "F05_diamond_vcrelax", "hbn_relax": "F08a_hbn_relax_2d",
         "hbn_vcrelax_2dxy": "F08b_hbn_vcrelax_2dxy", "fe_bcc_fm": "F10_fe_bcc_fm", "nio_afm": "F11_nio_afm_741",
         "si_pbesol": "F12_si_pbesol_d3bj", "pa_sp": "F24_polyacetylene_v20", "pa_vcrelax_x": "F24_polyacetylene_vc_x"}
COMPARED = ("ecutwfc", "ecutrho", "conv_thr", "K_POINTS", "occupations", "smearing", "degauss", "nspin",
            "starting_magnetization", "vdw_corr", "dftd3_version", "dftd3_threebody", "cell_dofree", "nstep")
#: every difference from the PQ-H0 input, with its decision (listed in the PQ-B hand-off)
DECISIONS = {
    ("diamond_sp", "vdw_corr"): "goldens default to D3BJ (QE.md D15); PQ-H0 F03 ran plain PBE",
    ("diamond_sp", "dftd3_version"): "as vdw_corr",
    ("diamond_sp", "dftd3_threebody"): "as vdw_corr",
    ("diamond_relax", "vdw_corr"): "as diamond_sp", ("diamond_relax", "dftd3_version"): "as diamond_sp",
    ("diamond_relax", "dftd3_threebody"): "as diamond_sp",
    ("diamond_vcrelax", "vdw_corr"): "as diamond_sp", ("diamond_vcrelax", "dftd3_version"): "as diamond_sp",
    ("diamond_vcrelax", "dftd3_threebody"): "as diamond_sp",
    ("diamond_vcrelax", "cell"): "F03's lattice (a = 3.5668 Å) for the §5 pressure baseline; F05 starts at "
                                 "a = 3.6 Å (CRT-E E8, E10)",
    ("diamond_vcrelax", "positions"): "as cell",
    ("hbn_relax", "positions"): "the golden is the flat layer; F08a displaced N by 0.05 Å along z to give a force",
    ("fe_bcc_fm", "vdw_corr"): "D3BJ default; F10 ran plain PBE", ("fe_bcc_fm", "dftd3_version"): "as vdw_corr",
    ("fe_bcc_fm", "dftd3_threebody"): "as vdw_corr",
    ("nio_afm", "vdw_corr"): "D3BJ default; F11 ran plain PBE", ("nio_afm", "dftd3_version"): "as vdw_corr",
    ("nio_afm", "dftd3_threebody"): "as vdw_corr",
    ("nio_afm", "K_POINTS"): "scf_density on the hexagonal conventional cell of R-3m gives 12 12 3; on the "
                             "rhombohedral vectors one factor, 12 12 12 (O4, FIX-W15: CRYSTAL's centered rule); "
                             "PQ-H0 F11 wrote 6 6 6 by script",
    ("diamond_relax", "K_POINTS"): "scf_density on the displaced cell's own space group (F04's start is below "
                                   "Fd-3m, Imma) gives 16 16 12 on its conventional cell; on the body-centered "
                                   "primitive vectors one factor, 16 16 16 (O4, FIX-W15); PQ-H0 F04 kept F03's "
                                   "12 12 12",
    ("hbn_vcrelax_2dxy", "cell"): "the golden is F08a's a = 2.504 Å; F08b starts strained at a = 2.53 Å so that "
                                  "2Dxy moves",
    ("hbn_vcrelax_2dxy", "positions"): "as cell",
    ("pa_sp", "nspin"): "spin-polarized is MACE's default (QE.md D6); F24 ran nspin = 1 by script",
    ("pa_sp", "starting_magnetization"): "as nspin", ("pa_sp", "occupations"): "as nspin",
    ("pa_sp", "smearing"): "as nspin", ("pa_sp", "degauss"): "as nspin",
    ("pa_vcrelax_x", "nspin"): "as pa_sp", ("pa_vcrelax_x", "starting_magnetization"): "as pa_sp",
    ("pa_vcrelax_x", "occupations"): "as pa_sp", ("pa_vcrelax_x", "smearing"): "as pa_sp",
    ("pa_vcrelax_x", "degauss"): "as pa_sp",
    ("pa_vcrelax_x", "nstep"): "MACE's 400 (QE.md D27); F24's single-step check ran nstep = 2",
}


def _standard_cartesian(keys):
    """The spglib-standardized primitive cell (rows, Cartesian positions sorted) of a parsed input's cell."""
    import spglib
    lattice = [[float(x) for x in row.split()] for row in keys["CELL_PARAMETERS"]]
    labels = [row.split()[0] for row in keys["ATOMIC_POSITIONS"]]
    fracs = [[float(x) for x in row.split()[1:4]] for row in keys["ATOMIC_POSITIONS"]]
    kinds = sorted(set(labels))
    std = spglib.standardize_cell((lattice, fracs, [kinds.index(lab) + 1 for lab in labels]), to_primitive=True,
                                  symprec=1e-5)
    lat, pos, _ = std
    return [list(r) for r in lat], [list(p) for p in pos]


def _pair_vectors(lattice, fracs):
    """The sorted lengths (Å) of every pair difference, each wrapped to (-½, ½]: positions up to a global
    translation (spglib may pick another of the equivalent origins of an already standard cell)."""
    out = []
    for i, f in enumerate(fracs):
        for g in fracs[i + 1:]:
            d = [((a - b + 0.5) % 1.0) - 0.5 for a, b in zip(f, g)]
            out.append(math.sqrt(sum(sum(d[k] * lattice[k][j] for k in range(3)) ** 2 for j in range(3))))
    return sorted(out)


def _cell_differs(golden, fixture, three_d):
    if three_d:
        (la, fa), (lb, fb) = _standard_cartesian(golden), _standard_cartesian(fixture)
    else:
        def raw(k):
            return ([[float(x) for x in row.split()] for row in k["CELL_PARAMETERS"]],
                    [[float(x) for x in row.split()[1:4]] for row in k["ATOMIC_POSITIONS"]])
        (la, fa), (lb, fb) = raw(golden), raw(fixture)
    cell = any(abs(x - y) > 1e-8 for r, s in zip(la, lb) for x, y in zip(r, s))
    pa, pb = _pair_vectors(la, fa), _pair_vectors(lb, fb)
    positions = len(fa) != len(fb) or any(abs(x - y) > 1e-8 for x, y in zip(pa, pb))
    return cell, positions


def test_goldens_key_by_key_against_pq_h0(pseudo, tmp_path):
    pytest.importorskip("spglib")
    found = set()
    for case, fixture in sorted(PAIRS.items()):
        g = pwi_keys(write_golden(case, tmp_path / case)[0].read_text())
        f = pwi_keys((DATA / fixture / (fixture + ".pwi")).read_text())
        for key in COMPARED:
            gk = {k: v for k, v in g.items() if k == key or k.startswith(key + "(")}
            fk = {k: v for k, v in f.items() if k == key or k.startswith(key + "(")}
            if key in ("ecutwfc", "ecutrho", "conv_thr", "degauss"):
                same = gk.keys() == fk.keys() and all(math.isclose(float(gk[k]), float(fk[k]), rel_tol=1e-9)
                                                      for k in gk)
            elif key == "starting_magnetization":
                same = gk.keys() == fk.keys() and all(abs(float(gk[k]) - float(fk[k])) < 1e-9 for k in gk)
            else:
                same = gk == fk
            if not same:
                found.add((case, key))
        cell, positions = _cell_differs(g, f, "assume_isolated" not in g and case[:2] != "pa")
        if cell:
            found.add((case, "cell"))
        if positions:
            found.add((case, "positions"))
    assert found == set(DECISIONS), sorted(found ^ set(DECISIONS))


# --- 3. W1, Q7 rows and degauss -------------------------------------------------------------------------------------

def test_q3_cycles_and_q4_tight_forces_written(pseudo, tmp_path):
    """QE's code-scoped rows (UX-2 §2; MARCUS_RULINGS round 52 Q3 (b), Q4 (a); DEFAULTS_DEVIATIONS.md §10)."""
    d = cells.diamond_primitive()
    sp = pwi_keys(write_case("SP", d, {"qe.ecutwfc": 82.0}, tmp_path / "sp")[0].read_text())
    # INPUT_PW 7.5, electron_maxstep https://www.quantum-espresso.org/Doc/INPUT_PW.html#electron_maxstep: 100;
    # QE's row factor 3.0: 100 × 3 = 300
    assert sp["electron_maxstep"] == "300"
    tight = pwi_keys(write_case("OPT", d, {"qe.ecutwfc": 82.0, "opt.tier": "Tight"}, tmp_path / "t")[0].read_text())
    # INPUT_PW 7.5, forc_conv_thr https://www.quantum-espresso.org/Doc/INPUT_PW.html#forc_conv_thr: 1.0D-3 Ry/bohr;
    # QE's Tight row factor 0.3: 1e-3 × 0.3 = 3e-4 Ry/bohr, which write._fmt_float(3e-4) prints "0.0003"
    assert tight["forc_conv_thr"] == "0.0003"
    standard = pwi_keys(write_case("OPT", d, {"qe.ecutwfc": 82.0}, tmp_path / "s")[0].read_text())
    assert standard["forc_conv_thr"] == "0.001"           # Standard: the manual's 1.0D-3 (row none)


def test_w1_written_and_omitted_by_origin(pseudo, tmp_path):
    d = cells.diamond_primitive()
    base = pwi_keys(write_case("SP", d, {"qe.ecutwfc": 82.0}, tmp_path / "a")[0].read_text())
    # pw.x's own default given by the user: written (origin user)
    user = pwi_keys(write_case("SP", d, {"qe.ecutwfc": 82.0, "qe.mixing_beta": 0.7}, tmp_path / "b")[0].read_text())
    assert "mixing_beta" not in base and user["mixing_beta"] == "0.7"
    # INPUT_PW's default trust radius (0.8 bohr, MACE's row none) omitted; a user value written in bohr
    opt = pwi_keys(write_case("OPT", d, {"qe.ecutwfc": 90.0}, tmp_path / "c")[0].read_text())
    assert "trust_radius_max" not in opt
    given = pwi_keys(write_case("OPT", d, {"qe.ecutwfc": 90.0, "opt.trust_radius_max": 0.529177210903},
                                tmp_path / "d")[0].read_text())
    assert given["trust_radius_max"] == "1"                 # 0.529177210903 Å = 1 bohr (BOHR_TO_ANGSTROM)
    # the generic path writes a qe.* spec under its KEYS row
    assert qschema.key_row("mixing_beta").where == "&ELECTRONS"


def test_occupation_rows_and_degauss(pseudo, tmp_path):
    d = cells.diamond_primitive()
    rows = {
        1: {"scf.smearing": True},
        2: {"spin.lock": 0},
        3: {},
        4: {"spin.polarized": False},
    }
    got = {n: pwi_keys(write_case("SP", d, {"qe.ecutwfc": 82.0, **v}, tmp_path / str(n))[0].read_text())
           for n, v in rows.items()}
    # Q7 row 1: fermi-dirac, D11's 0.272114 eV = 0.02 Ry (QE.md Q0 D11)
    assert (got[1]["occupations"], got[1]["smearing"], got[1]["degauss"]) == ("'smearing'", "'fermi-dirac'", "0.02")
    # row 2: fixed with tot_magnetization, no starting_magnetization (INPUT_PW NOTE 2)
    assert got[2]["occupations"] == "'fixed'" and got[2]["tot_magnetization"] == "0"
    assert not any(k.startswith("starting_magnetization") for k in got[2])
    # row 3: the D57 float smearing, Gaussian 0.068028 eV = 0.005 Ry (QE.md D12)
    assert (got[3]["occupations"], got[3]["smearing"], got[3]["degauss"]) == ("'smearing'", "'gaussian'", "0.005")
    # row 4: nspin = 1, no occupations written
    assert got[4]["nspin"] == "1" and "occupations" not in got[4]
    # 298.15 K: 2 × 298.15 / 315775 = 0.0018883698836 Ry (d12_interactive.py:897-898, 1 Ha = 315775 K), .5g
    t = pwi_keys(write_case("SP", d, {"qe.ecutwfc": 82.0, "scf.smearing": True, "qe.smearing_temperature": 298.15},
                            tmp_path / "t")[0].read_text())
    assert t["degauss"] == "0.0018884"


# --- 4. boxes ------------------------------------------------------------------------------------------------------

def test_2d_box_and_r15(pseudo, tmp_path):
    layer = cells.hbn_monolayer()
    k = pwi_keys(write_case("SP", layer, {"qe.ecutwfc": 96.0}, tmp_path / "a")[0].read_text())
    assert k["CELL_PARAMETERS"][2] == "0 0 20" and k["assume_isolated"] == "'2D'" and k["K_POINTS"][0].endswith("1 0 0 0")
    # a flat layer with a user vacuum of 8 Å: c = 8 < max(2 × (0 + 10 bohr), 20 bohr) = 10.583544 Å -> R15
    reasons = refused("SP", layer, {"qe.ecutwfc": 96.0, "qe.periodicity": 2, "qe.vacuum": 8.0}, tmp_path / "b")
    assert reasons == [caps.R15.format(n=round(20 * BOHR_TO_ANGSTROM, 3), t=0.0)]
    # the default vacuum is raised instead (note): vacuum 20 is never short for a flat layer, so check the rule
    assert math.isclose(write.TWENTY_BOHR_A, 10.583544218, rel_tol=1e-9)


def test_1d_box(pseudo, tmp_path):
    paths = write_case("SP", cells.polyacetylene(), {"qe.ecutwfc": 82.0}, tmp_path / "a")
    k = pwi_keys(paths[0].read_text())
    # F24's box: b = extent_y + 20 = 22.84059 Å, c = extent_z + 20 = 20.000073 Å (F24_polyacetylene_v20.pwi)
    assert k["CELL_PARAMETERS"] == ["2.45932205 0 0", "0 22.84059 0", "0 0 20.000073"]
    assert "assume_isolated" not in k and k["K_POINTS"] == ["18 1 1 0 0 0"]
    run = json.loads(paths[1].read_text())["run"]
    assert run["vacuum_A"] == pytest.approx(20.0) and caps.N2.format(v="20") in run["qe"]["notes"]


def test_0d_box_rule(pseudo, tmp_path):
    ec = _ec_molecule()
    k = pwi_keys(write_case("SP", ec, {"qe.ecutwfc": 80.0}, tmp_path / "a")[0].read_text())
    assert k["assume_isolated"] == "'martyna-tuckerman'" and k["K_POINTS"] == ["1 1 1 0 0 0"]
    # E6 at vacuum 20 Å: extent + 20 dominates for EC, so the box is F26's (F26_ec_mt_vac20.pwi CELL_PARAMETERS)
    extents = [max(p[k] for p in ec.positions) - min(p[k] for p in ec.positions) for k in range(3)]
    box = write.box_0d(extents, 20.0)
    assert box == pytest.approx((22.729181, 23.837782, 22.860513), abs=2e-6)
    # at 5 Å the 2 × (extent + 10 bohr) term dominates: hand calculation 2 × (2.729181 + 5.29177210903)
    assert write.box_0d([2.729181], 5.0)[0] == pytest.approx(2 * (2.729181 + 10 * BOHR_TO_ANGSTROM))


def _ec_molecule():
    lines = (DATA / "F26_ec_mt_vac20" / "F26_ec_mt_vac20.pwi").read_text().splitlines()
    k = pwi_keys("\n".join(lines))
    box = [float(r.split()[i]) for i, r in enumerate(k["CELL_PARAMETERS"])]
    sym = {"C": 6, "O": 8, "H": 1}
    numbers = [sym[r.split()[0]] for r in k["ATOMIC_POSITIONS"]]
    pos = [tuple(float(x) * box[i] for i, x in enumerate(r.split()[1:4])) for r in k["ATOMIC_POSITIONS"]]
    return cells.molecule(numbers, pos)


def test_0d_opt_relaxes_the_atoms_only(pseudo, tmp_path):
    """The D28 default and R22 (CRT-C M1) on a molecule."""
    ec = _ec_molecule()
    paths = write_case("OPT", ec, {"qe.ecutwfc": 80.0}, tmp_path / "a")
    k = pwi_keys(paths[0].read_text())
    assert k["calculation"] == "'relax'" and k["assume_isolated"] == "'martyna-tuckerman'"
    assert k["K_POINTS"] == ["1 1 1 0 0 0"]
    opts = json.loads(paths[1].read_text())["run"]["options"]
    assert opts["opt.cell_relax"] == {"value": False, "origin": "policy", "note": write.NOTE_0D_ATOMS_ONLY}
    assert refused("OPT", ec, {"qe.ecutwfc": 80.0, "opt.cell_relax": True}, tmp_path / "b") == [caps.R22]


# --- 5. refusals: nothing written ----------------------------------------------------------------------------------

def test_label_and_species_limits():
    # 11 moment groups of one element: 11 species > ntypx = 10 (Modules/parameters.f90:18)
    labels, species = write.species_labels([26] * 11, [0.5 + 0.1 * i for i in range(11)])
    assert len(species) == 11 and write.label_refusals(species)[0].reason == caps.R16.format(El="Fe")
    # a 7-character label (pw.x truncates it, F18d): refused; 6 characters pass (ions_base.f90:47)
    assert write.label_refusals([("Fe12345", "Fe", 1.0)])[0].reason == caps.R16.format(El="Fe")
    assert write.label_refusals([("Fe1234", "Fe", 1.0)]) == []
    # labels by |m| descending (Fe1 = 1.5 μB), species in order of first appearance (0.5 μB first)
    assert labels[-1] == "Fe1" and labels[0] == "Fe11" and species[0] == ("Fe11", "Fe", 0.5)


def test_r16_r17_w1_and_r36(pseudo, tmp_path):
    many = cells.from_fractions([26] * 11, [(i / 11, 0, 0) for i in range(11)],
                                cells.cell_from_parameters(30.0, 5.0, 5.0), magmoms=[1.0 + 0.1 * i for i in range(11)])
    assert refused("SP", many, {"qe.ecutwfc": 90.0}, tmp_path / "a") == [caps.R16.format(El="Fe")]
    d = cells.diamond_primitive()
    paths = write_case("SP", d, {"qe.ecutwfc": 82.0, "qe.ecutrho": 246.0}, tmp_path / "c")     # 3 × ecutwfc
    run = json.loads(paths[1].read_text())["run"]
    assert json.loads(run["flags_json"]) == {"ecutrho_below_4x": True} and caps.W1 in run["qe"]["notes"]
    # R36 (PQ-A's check_fn) also surfaces from the writer's own pass, for a map no caller validated
    calc = make_calc("OPT", {"qe.ecutwfc": 90.0, "qe.cell_only": True, "qe.fixed_atoms": (0,)}, checked=False)
    with pytest.raises(RefusedError) as exc:
        write.write_input(codes.get("qe"), calc, tmp_path / "e", structure=d, parent=None, job_name="job")
    assert caps.R36 in [r.reason for r in exc.value.refusals] and not (tmp_path / "e").exists()


# --- fixed atoms as their own species (FIX-W15; PQ-B pw.x run 8) -------------------------------------------------
# A fixed atom sharing a symmetry orbit with free atoms stopped pw.x 7.4.1 ("Error in routine checkallsym (1): some
# of the original symmetry operations not satisfied", PQ-B run 8); as their own species (INPUT_PW ATOMIC_SPECIES:
# "chemical symbol plus a number or a letter, as in "Xn" (e.g. Fe1) ... max total length cannot exceed 3
# characters", INPUT_PW.def:3601-3605) pw.x keeps only the operations that map fixed atoms onto fixed atoms.

def test_species_labels_split_fixed_atoms():
    assert write.species_labels([6] * 3, ()) == (["C"] * 3, [("C", "C", 0.0)])           # no fixed atom: Q6 as is
    labels, species = write.species_labels([6, 6, 6, 1], (), fixed=frozenset({0}))
    assert labels == ["C2", "C1", "C1", "H"] and [s[0] for s in species] == ["C2", "C1", "H"]
    assert write.species_labels([6, 1, 1], (), fixed=frozenset({0}))[0] == ["C", "H", "H"]    # all C fixed
    # free groups by moment first (Q6's order), then the fixed ones
    assert write.species_labels([26] * 4, (2.0, -2.0, 2.0, -2.0), fixed=frozenset({2}))[0] == \
        ["Fe1", "Fe2", "Fe3", "Fe2"]
    # one user moment per element (collapse) still splits the fixed atoms off
    assert write.species_labels([26] * 3, (2.0, -2.0, 2.0), collapse=frozenset({"Fe"}), fixed=frozenset({1}))[0] \
        == ["Fe1", "Fe2", "Fe1"]


def _maps_fixed_onto_fixed(rot, trans, fractions, fixed, tol=1e-5):
    for i in fixed:
        image = [sum(rot[r][c] * fractions[i][c] for c in range(3)) + trans[r] for r in range(3)]
        if not any(all(abs((image[r] - fractions[j][r] + 0.5) % 1.0 - 0.5) < tol for r in range(3)) for j in fixed):
            return False
    return True


def test_fixed_atoms_round_trip_and_symmetry(pseudo, tmp_path):
    spglib = pytest.importorskip("spglib")
    from mace.codes.qe import read as qread
    paths = write_golden("c8_fixed12", tmp_path / "w")
    p = qread.parse_input(paths[0])
    assert p.refusal is None
    # PQ-C's reader maps the labels back to the element; same UPF for both species
    assert {qread.element_of(lab) for lab in p.labels} == {"C"}
    assert qread.input_structure(paths[0]).numbers == (6,) * 8
    assert {line.split()[-1] for line in p.cards["ATOMIC_SPECIES"]["lines"]} == {"C_std.upf"}
    fixed = [i for i, f in enumerate(p.if_pos) if tuple(f) == (0, 0, 0)]
    assert fixed == [0, 1] and all(len(lab) <= write.MAX_FIXED_LABEL for lab in p.labels)
    assert {p.labels[i] for i in fixed}.isdisjoint(p.labels[i] for i in range(2, 8))
    # the written species keep exactly the operations of the element-only cell that map fixed onto fixed atoms
    lattice = [list(r) for r in p.cell_A]
    inv = write._inverse(lattice)
    fractions = [[sum(x[k] * inv[k][c] for k in range(3)) for c in range(3)] for x in p.positions_A]
    by_label = spglib.get_symmetry((lattice, fractions, [sorted(set(p.labels)).index(lab) for lab in p.labels]),
                                   symprec=write.SYMPREC)
    by_element = spglib.get_symmetry((lattice, fractions, [6] * 8), symprec=write.SYMPREC)
    kept = [k for k, (r, t) in enumerate(zip(by_element["rotations"], by_element["translations"]))
            if _maps_fixed_onto_fixed(r, t, fractions, fixed)]
    assert len(by_label["rotations"]) == len(kept) < len(by_element["rotations"])
    # pw.x 7.4.1 on this golden (FIX-W15 run 8, dev-intel18, fix-w15/pwx/runs/run8/job.pwo:109 and :157):
    # "2 Sym. Ops. (no inversion) found" and "number of k points=    24" (spin-free, PQ-B deviation 1); JOB DONE
    assert len(kept) == 2
    run = json.loads(paths[1].read_text())["run"]
    assert run["kmesh"]["n_irr"] == 24
    assert caps.N_FIXED.format(labels=p.labels[0]) in run["qe"]["notes"]


def test_fixed_atoms_are_numbered_on_the_users_structure(pseudo, tmp_path):
    """REV-W15 finding 1: with fixed atoms the input cell is written (spglib's primitive cell of the 8-atom
    conventional diamond has 2 atoms in its own order); an explicit primitive or conventional cell is refused."""
    from mace.codes.qe import read as qread
    c8 = cells.diamond_c8_displaced()
    values = {"qe.ecutwfc": 60.0, "opt.cell_relax": False, "qe.fixed_atoms": (5,), "kmesh.grid": (4, 4, 4)}
    paths = write_case("OPT", c8, values, tmp_path / "a")
    p = qread.parse_input(paths[0])
    assert len(p.labels) == 8 and [i for i, f in enumerate(p.if_pos) if tuple(f) == (0, 0, 0)] == [5]
    lattice = [list(r) for r in p.cell_A]
    assert all(abs(a - b) < 1e-9 for r, s in zip(lattice, c8.lattice) for a, b in zip(r, s))
    assert all(abs(a - b) < 1e-8 for r, s in zip(p.positions_A, c8.positions) for a, b in zip(r, s))
    run = json.loads(paths[1].read_text())["run"]
    assert write.NOTE_FIXED_INPUT in run["qe"]["notes"] and run["qe"]["cell"]["form"] == "input"
    for form in ("primitive", "conventional"):
        assert refused("OPT", c8, {**values, "qe.cell": form}, tmp_path / form) == [caps.R36b]


def test_mesh_breaks_by_hand():
    four = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]            # a 4-fold axis along c (direct basis)
    assert write.mesh_breaks((4, 6, 2), [four]) == [(0, 1)] and write.mesh_breaks((4, 4, 2), [four]) == []
    # taken as the inverse of a group element, the shear acts on k as its transpose: the step b1/n1 goes to
    # (b1 + b2)/n1, a mesh point only when n1 divides n2 (hand calculation)
    shear = [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
    assert write.mesh_breaks((2, 4, 1), [shear]) == [] and write.mesh_breaks((4, 2, 1), [shear]) == [(0, 1)]


def test_site_keyed_moments_split_the_species_as_known_moments_do(pseudo, tmp_path):
    """QE.md Q6 with site labels ("both a and b", Marcus Djokic, 2026-11-14): F11's cell with no moments and the
    site labels Ni1/Ni2, given Ni1 = 0.6 and Ni2 = -0.6, writes the species, cell, positions and k mesh the known
    moments (±1.7 μB) write; only the starting magnetization differs (the given fractions; O keeps the default
    rule, no moment being known)."""
    import dataclasses
    known = cells.nio_afm()
    plain = dataclasses.replace(known, magmoms=(), labels=("Ni1", "Ni2", "O1", "O1"))
    a = write_case("SP", known, {"qe.ecutwfc": 98.0}, tmp_path / "known")[0].read_text()
    b = write_case("SP", plain, {"qe.ecutwfc": 98.0, "qe.starting_magnetization": {"Ni1": 0.6, "Ni2": -0.6}},
                   tmp_path / "sites")[0].read_text()
    rest = lambda t: [x for x in t.splitlines() if "starting_magnetization" not in x]
    assert rest(b) == rest(a)
    k = pwi_keys(b)
    assert (k["starting_magnetization(1)"], k["starting_magnetization(2)"], k["starting_magnetization(3)"]) == \
        ("0.6", "-0.6", "0.1")


def test_o4_user_mesh_on_a_centered_cell(pseudo, tmp_path):
    """O4: a given mesh the written rhombohedral cell does not map onto itself is refused (R44; CRYSTAL stops on
    SHRINK BREAKS SYMMETRY); one factor, the conventional cell, or symmetry off write it."""
    pytest.importorskip("ase")                  # R44 comes after the writer's masses (QE.md Q3 item 6)
    nio = cells.nio_afm()
    assert refused("SP", nio, {"qe.ecutwfc": 98.0, "kmesh.grid": (12, 12, 3)}, tmp_path / "a") == \
        [caps.R44.format(grid="12 12 3", vectors="1, 2, 3")]
    for i, extra in enumerate(({"kmesh.grid": (6, 6, 6)}, {"kmesh.grid": (12, 12, 3), "qe.cell": "conventional"},
                               {"kmesh.grid": (12, 12, 3), "qe.symmetry": "off"})):
        pwi = write_case("SP", nio, {"qe.ecutwfc": 98.0, **extra}, tmp_path / str(i))[0]
        assert "K_POINTS automatic\n  %d %d %d 0 0 0\n" % extra["kmesh.grid"] in pwi.read_text()


def test_fixed_atoms_r16f_and_symmetry_off(pseudo, tmp_path):
    # nine moment groups (Fe1..Fe9, within R16) and a fixed site: its group would be Fe10, over 3 characters
    chain = cells.from_fractions([26] * 10, [(i / 10, 0, 0) for i in range(10)],
                                 cells.cell_from_parameters(30.0, 5.0, 5.0),
                                 magmoms=[1.0 + 0.1 * i for i in range(9)] + [1.0])
    values = {"qe.ecutwfc": 90.0, "opt.cell_relax": False, "qe.fixed_atoms": (9,)}
    assert refused("OPT", chain, values, tmp_path / "a") == [caps.R16F.format(El="Fe")]
    # symmetry off: nothing to keep, so the labels stay plain
    pwi = write_case("OPT", cells.diamond_c8_displaced(), {"qe.ecutwfc": 60.0, "qe.cell": "input", "qe.symmetry": "off",
                                                         "opt.cell_relax": False, "qe.fixed_atoms": (0, 1),
                                                         "kmesh.grid": (4, 4, 4)}, tmp_path / "b")[0]
    text = pwi.read_text()
    assert "ntyp = 1" in text and "\n  C 12.011000 C_std.upf\n" in text and "nosym = .true." in text


def test_hybrid_intent_refused_before_any_file(pseudo, tmp_path):
    """A functional QE does not offer (M06L: never run in pw.x by PQ-H0, PQ-B2 §1.1) is refused before any file."""
    reasons = refused("SP", cells.diamond_primitive(), {"qe.ecutwfc": 82.0}, tmp_path / "a", name="M06L",
                      rung="meta-GGA")
    assert reasons and "M06L" in reasons[0]


def test_hybrid_atoms_only_default_and_r21(pseudo, tmp_path):
    """HSE06 (offered from PQ-B2): the default OPT writes relax, a user cell relaxation is R21."""
    d = cells.diamond_primitive()
    paths = write_case("OPT", d, {"qe.ecutwfc": 90.0}, tmp_path / "a", name="HSE06", rung="hybrid")
    k = pwi_keys(paths[0].read_text())
    assert k["calculation"] == "'relax'" and k["input_dft"] == "'HSE'"
    opts = json.loads(paths[1].read_text())["run"]["options"]
    assert opts["opt.cell_relax"] == {"value": False, "origin": "policy", "note": write.NOTE_HYBRID_ATOMS_ONLY}
    assert refused("OPT", d, {"qe.ecutwfc": 90.0, "opt.cell_relax": True}, tmp_path / "b", name="HSE06",
                   rung="hybrid") == [caps.R21]


def test_r37_width_and_temperature(pseudo, tmp_path):
    d = cells.diamond_primitive()
    both = {"qe.ecutwfc": 82.0, "scf.smearing": True, "scf.smearing_width": 0.1, "qe.smearing_temperature": 300.0}
    assert refused("SP", d, both, tmp_path / "a") == [caps.R37]
    alone = {"qe.ecutwfc": 82.0, "scf.smearing": True, "qe.smearing_temperature": 300.0}
    assert pwi_keys(write_case("SP", d, alone, tmp_path / "b")[0].read_text())["degauss"] == "0.0019001"


def test_r40_on_the_written_cell(pseudo, tmp_path):
    """INPUT_PW.def:2957-2959 ("the cell must be ... orthogonal" for the component values) and
    Modules/cell_base.f90:762-830@qe-7.4.1 (iforceh: c, z, fixc, epitaxial_ab touch only axis 3's column or
    entry (3,3)): the per-value condition of QE.md E28."""
    def opt(dofree, **extra):
        return {"qe.ecutwfc": 90.0, "qe.cell_dofree": dofree, **extra}
    need_all = caps.R40.format(value="xy", need=caps.R40_ORTHOGONAL)
    assert refused("OPT", cells.diamond_primitive(), opt("xy"), tmp_path / "a") == [need_all]     # 60° axes
    tri = cells.from_fractions([6, 6], [(0, 0, 0), (0.3, 0.4, 0.45)], cells.cell_from_parameters(3.1, 3.4, 3.9, 77, 83, 71))
    assert refused("OPT", tri, opt("2Dxy", **{"qe.cell": "input"}), tmp_path / "b") == \
        [caps.R40.format(value="2Dxy", need=caps.R40_PERPENDICULAR)]
    tp = cells.from_fractions([6, 6], [(0, 0, 0), (0.5, 0.5, 0.3)], cells.cell_from_parameters(3.0, 3.0, 4.5))
    write_case("OPT", tp, opt("xy", **{"qe.cell": "conventional"}), tmp_path / "c")
    hbn = cells.hbn_bulk()
    for value in ("epitaxial_ab", "c", "z", "fixc"):
        write_case("OPT", hbn, opt(value), tmp_path / value)
    assert refused("OPT", hbn, opt("a"), tmp_path / "x") == [caps.R40.format(value="a", need=caps.R40_ORTHOGONAL)]


def test_pseudo_seam_refuses_without_a_folder(tmp_path, monkeypatch):
    """R_USER_NO_FOLDER (REV-W17 finding 5): the run names the user folder and no site file sets ``[qe] pseudo_dir``."""
    from mace.codes.qe import pseudo
    monkeypatch.setenv("MACE_SITE_CONFIG", "none")
    assert write._user_pseudo_folder(make_calc("SP")) is None
    reasons = refused("SP", cells.diamond_primitive(), {"qe.ecutwfc": 82.0, "qe.pseudo_family": "user"},
                      tmp_path / "a")
    assert reasons == [pseudo.R_USER_NO_FOLDER]


def test_cutoff_without_hints_or_value_refused(pseudo, tmp_path):
    assert refused("SP", cells.diamond_primitive(), {}, tmp_path / "a") == [write.CUTOFF_NEEDED]


# --- 6. round trip, sidecar, helpers --------------------------------------------------------------------------------

def test_ase_round_trip(pseudo, tmp_path):
    ase_io = pytest.importorskip("ase.io")
    for case in ("diamond_sp", "c8_shape", "hbn_sp", "pa_sp", "nio_afm"):
        paths = write_golden(case, tmp_path / case)
        atoms = ase_io.read(str(paths[0]), format="espresso-in")
        k = pwi_keys(paths[0].read_text())
        cell = [[float(x) for x in r.split()] for r in k["CELL_PARAMETERS"]]
        assert max(abs(a - b) for r, s in zip(atoms.cell.tolist(), cell) for a, b in zip(r, s)) <= 1e-8
        frac = [[float(x) for x in r.split()[1:4]] for r in k["ATOMIC_POSITIONS"]]
        cart = [[sum(f[i] * cell[i][j] for i in range(3)) for j in range(3)] for f in frac]
        assert max(abs(a - b) for r, s in zip(atoms.positions.tolist(), cart) for a, b in zip(r, s)) <= 1e-8


def test_sidecar_keys_and_n_irr(pseudo, tmp_path):
    pytest.importorskip("spglib")
    d = cells.diamond_primitive()
    run = json.loads(write_case("SP", d, {"qe.ecutwfc": 82.0}, tmp_path / "a")[1].read_text())["run"]
    assert {"options", "kmesh", "pseudo", "qe", "flags_json", "method_json"} <= set(run)
    assert "resolved" not in run
    # 12 12 12 Γ on fcc Oh: 72 points (F03_diamond_pbe_scf.pwo:102 "number of k points=    72", a list of 72
    # distinct points, k(37) differs from k(1), :140; pw.x prints LSDA counts spin-free, nk_ = nkstot/2,
    # PW/src/summary.f90:313-317@qe-7.4.1), and the pw.x 7.4.1 run of this golden printed 72 (PQ-B §5 run 1)
    assert run["kmesh"] == {"grid": [12, 12, 12], "shift": [0, 0, 0], "rule": "scf_density", "n_irr": 72,
                            "notes": [run["kmesh"]["notes"][0]]}
    assert run["options"]["kmesh.grid"]["origin"] == "policy" and run["options"]["qe.periodicity"]["value"] == 3
    # nosym: time reversal only, (6³ + 8) / 2 = 112 (the 8 points with 2k ≡ 0); with noinv the full 216
    sym = {"qe.ecutwfc": 82.0, "qe.symmetry": "off", "kmesh.grid": (6, 6, 6)}
    assert json.loads(write_case("SP", d, sym, tmp_path / "b")[1].read_text())["run"]["kmesh"]["n_irr"] == 112
    sym["qe.noinv"] = True
    assert json.loads(write_case("SP", d, sym, tmp_path / "c")[1].read_text())["run"]["kmesh"]["n_irr"] == 216
    sums = (tmp_path / "a" / "job.pseudo.sha256").read_text()
    assert re.fullmatch(r"[0-9a-f]{64}  C_std\.upf\n", sums)


def test_choose_pools():
    assert write.choose_pools(72, 2, 16, hybrid=True, stress=True) == 1          # QC4
    assert write.choose_pools(72, 2, 16, hybrid=False, stress=True) == 4         # 16 / 4 = 4 ranks per pool
    assert write.choose_pools(1, 1, 16, hybrid=False, stress=True) == 1          # nk ≤ n_irr × 1
    assert write.choose_pools(1, 2, 16, hybrid=False, stress=True) == 2          # LSDA pools over spin


def test_n_electrons_from_the_upf_valences(pseudo):
    from mace.codes.qe import pseudo_files
    for structure, want in ((cells.diamond_primitive(), 2 * 4), (cells.hbn_monolayer(), 3 + 5),
                            (cells.nio_afm(), 2 * 18 + 2 * 6)):
        els = sorted({write._symbol(z) for z in structure.numbers})
        files = pseudo_files.describe(pseudo_files.find(pseudo, els)[0], source="user")
        assert write._n_electrons(structure, files, charge=0.0) == want
        assert write._n_electrons(structure, files, charge=1.0) == want - 1


def test_cutoff_hints_from_a_manifest(pseudo, tmp_path):
    """QB-1: the hint path with a manifest written here (test data, not physics: 20 Ha normal, 25 Ha high)."""
    from mace.codes.qe import pseudo_files
    files = pseudo_files.describe(pseudo_files.find(pseudo, ["C"])[0], source="user")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"family": "test", "elements": {"C": {
        "file": "C_std.upf", "sha256": files["C"].sha256, "z_valence": 4.0,
        "hints": {"low": 15.0, "normal": 20.0, "high": 25.0}}}}))
    assert write._cutoff_hints(None, files, [manifest]) == {"C": {"low": 15.0, "normal": 20.0, "high": 25.0}}
    assert write._cutoff_hints(None, files) is None
    # through write_input: SP normal 20 Ha -> 40 Ry, OPT high 25 Ha -> 50 Ry (× 2, Ha -> Ry, QE.md D21)
    real = write._cutoff_hints
    import unittest.mock as mock
    with mock.patch.object(write, "_cutoff_hints", lambda calc, f: real(calc, f, [manifest])):
        sp = write_case("SP", cells.diamond_primitive(), {}, tmp_path / "sp")
        op = write_case("OPT", cells.diamond_primitive(), {}, tmp_path / "op")
        # R17 with the derived cutoff (the caller's check_fn saw no ecutwfc): 30 Ry ≤ 40 Ry
        assert refused("SP", cells.diamond_primitive(), {"qe.ecutrho": 30.0}, tmp_path / "r17") == \
            [caps.R17.format(x=40.0)]
    assert pwi_keys(sp[0].read_text())["ecutwfc"] == "40" and pwi_keys(op[0].read_text())["ecutwfc"] == "50"
    assert json.loads(sp[1].read_text())["run"]["options"]["qe.ecutwfc"]["origin"] == "policy"


def test_kmesh_policy_resolves_with_a_structure(monkeypatch):
    """CRT-E E2: the impl is installed here, never relied on from the import."""
    pytest.importorskip("spglib")
    from mace.codes.qe import backend
    from mace.core import kmesh
    monkeypatch.setitem(kmesh._POLICY_IMPLS, "scf_density", backend._scf_density)
    sel = selection("SP")
    spec = next(s for s in schema.specs_for(sel) if s.key == "kmesh.grid")
    got = schema.resolve_default(spec, code="qe", selection=sel, ctx=OfferContext(structure=cells.diamond_primitive()))
    # rule A on the conventional cell, a = 3.5668 Å, Fd-3m (227): 12 on every axis (F03 ran 12 12 12)
    assert (got.value, got.origin) == ((12, 12, 12), "policy")
