"""Every keyword the frequency writer prints is one CRYSTAL23 takes, in the block it takes it in.

The writer printed a THERMO block, IR/RAMAN/ALL (COMBMODE's) in FREQCALC, TOLSCF and MIXING in VSCF, an END
after VSCF, labels in FREQCALC's BANDS and an ANHARM block after the geometry's END. CRYSTAL23 stopped on each
of them ("INPFREQ **** KEYWORD THERMO NOT ALLOWED"). The lists below give the manual page (crystal23.pdf) of
each keyword; every one of them was also run on CRYSTAL23.
"""
import ast
import copy
import io
import json
import re
from fractions import Fraction
from pathlib import Path

import pytest

from mace.codes.crystal.d12 import d12_calc_freq as F
from mace.codes.crystal.d12 import menu_nav
from mace.codes.crystal.d12.d12_input_parser import CrystalInputParser
from mace.codes.crystal.properties.extractor import CrystalPropertyExtractor

FREQCALC = {
    "ADP": 234, "ANALYSIS": 214, "ANHAPES": 242, "CHI2TENS": 214, "DIELISO": 215, "DIELTENS": 215,
    "FRAGMENT": 216, "FREQSCAL": 218, "INTENS": 220, "INTLOC": 221, "INTRAMAN": 222, "ISOTOPES": 216,
    "MULTITASK": 217, "NEGLEFRE": 217, "NOANALYSIS": 217, "NOECKART": 217, "NOINTENS": 217, "NOMODES": 217,
    "NORENORM": 224, "NORMBORN": 217, "NUMDERIV": 218, "PRESSURE": 218, "RAMANEXP": 218, "RESTART": 219,
    "SCANMODE": 225, "STEPSIZE": 218, "TEMPERAT": 218, "TENSONLY": 224, "VCI": 247, "VSCF": 244,
    "VSCFMIX": 246, "VSCFTOL": 246,
    # phonon dispersion and density of states
    "BANDS": 234, "DISPERSION": 232, "INS": 237, "INTERPHESS": 234, "PDOS": 236, "WANG": 234,
}
#: the sub-blocks, each closed by its own END
BLOCKS = {
    "PREOPTGEOM": (213, {"FINALRUN": 213, "FULLOPTG": 213, "TOLDEG": 213, "TOLDEX": 213}),
    "COMBMODE": (215, {"ALL": 215, "FREQRANGE": 215, "IR": 215, "RAMAN": 215}),
    "DIPOMOME": (222, {"RELOCAL": 222}),
    "INTCPHF": (222, {"FMIXING": 222, "FMIXING2": 224, "MAXCYCLE": 222, "MAXCYCLE2": 224, "TOLALPHA": 222,
                      "TOLGAMMA": 224}),
    "IRSPEC": (228, {"ANGLE": 230, "DAMPFAC": 230, "DIELFUN": 230, "GAUSS": 230, "LENSTEP": 230, "RANGE": 230,
                     "REFRIND": 230}),
    "RAMSPEC": (230, {"DAMPFAC": 232, "LENSTEP": 232, "RANGE": 232, "VOIGT": 232}),
}
#: keywords of the geometry input, beside FREQCALC
GEOMETRY = {"FREQCALC": 212, "SCELPHONO": 73}
ANHARM = {"ANHARM": 237, "ISOTOPES": 238, "KEEPSYMM": 238, "NOGUESS": 238, "POINTS26": 238}
#: any word that starts with END closes a block (p. 212)
ENDS = {"END", "ENDCPHF", "ENDFREQ"}

MODES = {"modes": [4, 5, 6], "scheme": 3, "step": 0.9}
TENSOR = [4.5, 0, 0, 0, 4.5, 0, 0, 0, 4.5]
#: settings that together reach every keyword of the writer
SETTINGS = {
    "calculation": dict(restart=True, preoptgeom=True, analysis=True, eckart=False, fragment=[1],
                        optgeom_settings=dict(fulloptg=True, toldeg=3e-4, toldex=1.2e-3, finalrun=4),
                        isotopes={1: 13.0}, numderiv=2, stepsize=0.005, neglectfreq=1, multitask=2,
                        print_modes=False, freqscale=0.97, adp={}),
    "noanalysis": dict(noanalysis=True, nomodes=True),
    "modes IR": dict(mode_selection="IR"),
    "modes ALL": dict(mode_selection="ALL"),
    "combination modes": dict(combmode="RAMAN", combmode_range=(0, 3000)),
    "scan": dict(scanmode=dict(modes=[4], range=(-1, 1, 0.4))),
    "ranges": dict(temprange=(20, 0, 400), pressrange=(3, 0, 10), thermo=True),
    "one temperature": dict(thermo=True, thermo_type="CRYSTAL", temperature=298.15, pressure=0.5),
    "wannier": dict(intensities=True, ir_method="WANNIER", relocalize_wannier=True, born_tensor_norm=True,
                    dielectric_tensor=TENSOR),
    "ir": dict(intensities=True, ir_method="CPHF", cphf_settings=dict(fmixing=50, tolalpha=4, maxcycle=100),
               dielectric_constant=4.5, irspec=True, spec_range=[0, 2000], spec_step=2, spec_dampfac=10,
               spec_gaussian=True, spec_angle=20, spec_refrind=True, spec_dielfun=True),
    "raman": dict(raman=True, cphf_settings=dict(fmixing2=50, tolgamma=4, maxcycle2=100), chi2tensor=[0.0] * 27,
                  ramanexp=(300, 532), norenorm=True, tensonly=True, ramspec=True, spec_range=[0, 2000],
                  spec_step=2, raman_voigt=0.5, raman_dampfac=10),
    "vscf": dict(anhapes=MODES, vscf=dict(tolerance=5, mixing=40), vci=dict(quanta=6, modes=3, guess=1)),
    "vscf defaults": dict(anhapes=MODES, vscf={}),
    "settings of 1.2.0-preview": dict(vscf=True, vscf_level=2),
    "dispersion": dict(dispersion=True, scelphono=[2, 2, 2], interphess={}, wang=TENSOR,
                       bands=dict(shrink=8, npoints=5, path=[[0, 0, 0, 4, 0, 4]]), pdos={}, ins={}),
    "label path": dict(dispersion=True, bands=dict(shrink=0, npoints=5, path=["G X", "X W"])),
    "mixed path": dict(dispersion=True, bands=dict(shrink=0, npoints=5, mixed_path=True,
                                                   path=["G X", [[0.5, 0.0, 0.5], [0.0, 0.0, 0.0]]])),
}


def _deck(settings, group=(F.crystal_system_with_lattice(227), 227)):
    out = io.StringIO()
    F.write_frequency_section(out, dict(settings), *group)
    return [line.strip() for line in out.getvalue().splitlines()]


def _check(lines):
    """Read a deck part as CRYSTAL does: a word belongs to the innermost open block, END closes it."""
    opened = []
    for line in lines:
        word = line.split()[0]
        if re.match(r"[-+.\d]", word):
            continue
        if word in ENDS:
            assert opened, "an END too many"
            opened.pop()
            continue
        block = opened[-1] if opened else None
        known = GEOMETRY if block is None else (set(FREQCALC) | set(BLOCKS)) if block == "FREQCALC" else BLOCKS[block][1]
        assert line in known, f"'{line}' is no keyword of {block or 'the geometry input'}"
        if word == "FREQCALC" or word in BLOCKS:
            opened.append(word)
    assert opened == []


def test_every_keyword_in_the_writer_is_listed_with_its_page():
    listed = {**FREQCALC, **GEOMETRY, **ANHARM, **BLOCKS}
    for _page, words in BLOCKS.values():
        listed.update(words)
    printed = set()
    for node in ast.walk(ast.parse(Path(F.__file__).read_text(encoding="utf-8"))):
        if (isinstance(node, ast.Call) and getattr(node.func, "id", "") == "print" and node.args
                and any(k.arg == "file" for k in node.keywords)
                and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
            printed.add(node.args[0].value)
    assert len(printed) > 60
    assert sorted(printed - set(listed) - ENDS) == []


@pytest.mark.parametrize("name", sorted(SETTINGS))
def test_every_keyword_is_in_the_block_that_takes_it(name):
    _check(_deck(SETTINGS[name]))


@pytest.mark.parametrize("name", sorted(F.FREQ_TEMPLATES))
def test_every_preset_writes_only_keywords_crystal_takes(name):
    _check(_deck(F.FREQ_TEMPLATES[name]))


def test_one_temperature_and_pressure_are_ranges_of_one_point():
    lines = _deck(SETTINGS["one temperature"])
    assert lines == ["FREQCALC", "TEMPERAT", "1 298.15 298.15", "PRESSURE", "1 0.5 0.5", "NOINTENS", "ENDFREQ"]


def test_anharmonic_states_are_in_the_manuals_form():
    """Pages 243-247: "scheme step" on one record, VSCFTOL N for 10^-N, VSCFMIX a percentage."""
    lines = _deck(SETTINGS["vscf"])
    assert lines[lines.index("ANHAPES"):] == ["ANHAPES", "3", "4 5 6", "3 0.9", "VSCF", "VSCFTOL", "5", "VSCFMIX",
                                              "40", "VCI", "6 3", "1", "ENDFREQ"]
    lines = _deck(dict(anhapes={"modes": [4]}, vscf=dict(tolerance=1e-4, mixing=0.3)))
    assert lines[lines.index("ANHAPES"):] == ["ANHAPES", "1", "4", "3 0.9", "VSCF", "VSCFTOL", "4", "VSCFMIX", "30",
                                              "ENDFREQ"]


@pytest.mark.parametrize("method, tail", [
    ("2", []),
    ("3", ["VSCF", "VSCFTOL", "3", "VSCFMIX", "25"]),
    ("4", ["VCI", "4 3", "1"]),
])
def test_the_anharmonic_menu_writes_what_it_offers(monkeypatch, method, tail):
    """Its three answers ended in a TypeError or AttributeError when the deck was written."""
    modes = iter("789")
    answers = {"Configure advanced": "y", "Calculate anharmonic corrections?": "y", "Select method (1-4)": method}

    def answer(prompt=""):
        if "Mode number" in prompt:
            return next(modes)
        return next((a for key, a in answers.items() if key in prompt), "")

    monkeypatch.setattr(menu_nav, "_REAL_INPUT", answer)
    monkeypatch.setattr("builtins.input", answer)
    lines = _deck(F.get_advanced_frequency_settings())
    assert lines == ["FREQCALC", "NOINTENS", "ANHAPES", "3", "7 8 9", "3 0.9", *tail, "ENDFREQ"]


# ------------------------------------------------------------------ the phonon band path
@pytest.mark.parametrize("answers, records", [
    ({"Select method (1-4)": "3", "Path:": "G X W | L G"}, ["0 0 0 8 0 8", "8 0 8 8 4 12", "8 8 8 0 0 0"]),
    ({"Select method (1-4)": "4", "Number of path segments": "1", "Start point": "0 0 0",
      "End point": "0.375 0.375 0.75"}, ["0 0 0 6 6 12"]),
    ({"Select method (1-4)": "2", "Select system": "1", "Select template (0-3)": "2"},
     ["8 0 8 0 0 0", "0 0 0 8 8 8", "8 8 8 8 4 12", "8 4 12 0 0 0"]),
])
def test_a_chosen_phonon_path_is_written_as_integers(monkeypatch, answers, records):
    """Preset 6 wrote its automatic path whatever path was chosen; preset 8 wrote the labels."""
    answers = {"Select template (1-8)": "6", **answers}

    def answer(prompt=""):
        return next((a for key, a in answers.items() if key in prompt), "")

    monkeypatch.setattr(menu_nav, "_REAL_INPUT", answer)
    monkeypatch.setattr("builtins.input", answer)
    lines = _deck(F.get_advanced_frequency_settings())
    i = lines.index("BANDS")
    assert lines[i + 1:-1] == ["16 100", str(len(records)), *records]


def test_a_label_the_structure_does_not_have_is_refused():
    with pytest.raises(F.PhononDispersionRefused, match="'G K' is not a pair of k points of the cubic_fc system"):
        _deck(dict(dispersion=True, bands=dict(shrink=0, npoints=5, path=["G K"])))


def test_the_wang_tensor_is_written_by_rows():
    """CRYSTAL23 stopped on nine values in one record ("FORMAT ERROR IN FREQCALC INPUT DECK")."""
    lines = _deck(SETTINGS["dispersion"])
    i = lines.index("WANG")
    assert [[float(v) for v in line.split()] for line in lines[i + 1:i + 4]] == [[4.5, 0, 0], [0, 4.5, 0], [0, 0, 4.5]]


# ------------------------------------------------------------------ ANHARM
def test_anharm_is_written_inside_the_geometry_input():
    """Through both writers: mace cif2d12 and opt2d12 hand the menu's answers to write_frequency_section, which
    wrote a harmonic FREQCALC for them."""
    chosen = {"freq_mode": "ANHARM", "anharm_settings": {
        "h_atom": 2, "keep_symmetry": True, "points26": True, "isotopes": [(2, 2.014)]}}
    block = ["ANHARM", "2", "ISOTOPES", "1", "2 2.014", "KEEPSYMM", "POINTS26", "END"]
    assert _deck(chosen) == block
    out = io.StringIO()
    F.write_frequency_calculation(out, chosen)
    assert out.getvalue().splitlines() == block


# ------------------------------------------------------------------ inputs written by 1.2.0-preview and older
OLD = """diamond
CRYSTAL
0 0 0
227
3.60
1
6 0.125 0.125 0.125
FREQCALC
{block}
ENDFREQ
BASISSET
POB-TZVP-REV2
DFT
PBE
ENDDFT
SHRINK
4 4
END
"""


@pytest.mark.parametrize("old, new", [
    ("TEMPERAT\n20 0 400\nNOINTENS\nTHERMO\nEND", ["TEMPERAT", "20 0 400", "NOINTENS"]),
    ("NOINTENS\nTHERMO\nCRYSTAL\nTEMP\n298.15\nPRES\n0.5\nEND",
     ["TEMPERAT", "1 298.15 298.15", "PRESSURE", "1 0.5 0.5", "NOINTENS"]),
    ("IR\nNUMDERIV\n2\nNOINTENS", ["NUMDERIV", "2", "NOINTENS"]),
    ("NOINTENS\nANHAPES\n2\n4 5\n3\n0.9\nVSCF\nTOLSCF\n5\nMIXING\n40\nEND\nVCI\n6\n3\n1",
     ["NOINTENS", "ANHAPES", "2", "4 5", "3 0.9", "VSCF", "VSCFTOL", "5", "VSCFMIX", "40", "VCI", "6 3", "1"]),
    ("NOINTENS\nANHAPES\n1\n4\n3\nVSCF\nEND", ["NOINTENS", "ANHAPES", "1", "4", "3 0.9", "VSCF"]),
    ("NOINTENS\nDISPERSION\nWANG\n4.5 0 0 0 4.5 0 0 0 4.5",
     ["NOINTENS", "DISPERSION", "WANG", "4.5 0.0 0.0", "0.0 4.5 0.0", "0.0 0.0 4.5"]),
    ("NOINTENS\nDISPERSION\nBANDS\n0 5\n1\nG X", ["NOINTENS", "DISPERSION", "BANDS", "16 5", "1", "0 0 0 8 0 8"]),
])
def test_an_old_input_is_read_and_written_without_the_old_lines(tmp_path, old, new):
    deck = tmp_path / "old.d12"
    deck.write_text(OLD.format(block=old))
    settings = CrystalInputParser(str(deck)).parse()
    assert "freq_unparsed" not in settings
    assert settings["functional"] == "PBE"
    lines = _deck(settings["freq_settings"])
    assert lines == ["FREQCALC", *new, "ENDFREQ"]
    # and the new form reads back to itself
    deck.write_text(OLD.format(block="\n".join(new)))
    settings = CrystalInputParser(str(deck)).parse()
    assert "freq_unparsed" not in settings and _deck(settings["freq_settings"]) == lines


# ------------------------------------------------------------------ the 0 K row of the output
def test_a_temperature_range_from_0_k_gives_a_gibbs_energy(tmp_path):
    """CRYSTAL prints NaN for ET, TS, G, S and Cv at 0 K (a real CRYSTAL23 output, diamond)."""
    text = (Path(__file__).parent / "data" / "freq_0k" / "diamond_thermo_from_0K.out.txt").read_text()
    assert text.count("NaN") > 0
    got = CrystalPropertyExtractor(str(tmp_path / "m.db"))._extract_thermodynamic_properties(text)
    assert got["thermodynamic_temperature_k"] == 21.05
    assert got["gibbs_free_energy_au"] == -75.230840233500
    assert got["electronic_energy_au"] == -75.240906907849
    from mace.properties.defs.thermodynamics import points
    first, second = points(text)
    assert first["temperature_k"] == 0.0 and "gibbs_free_energy_au" not in first
    assert second["gibbs_free_energy_au"] == got["gibbs_free_energy_au"]


def test_the_values_are_those_nearest_to_room_temperature(tmp_path):
    """A range has one Gibbs energy to name: that of the printed temperature nearest to 298.15 K, not the first."""
    block = ("\n THERMODYNAMIC FUNCTIONS WITH VIBRATIONAL CONTRIBUTIONS\n\n AT (T = {t:7.2f} K, P =   0.10132500E+00 MPA):\n\n"
             "                          AU/CELL             EV/CELL                 KJ/MOL\n"
             " ET            :  0.1 0.1 0.1\n PV            :  0.1 0.1 0.1\n TS            :  0.1 0.1 0.1\n"
             " ET+PV-TS      :  0.1 0.1 0.1\n EL+E0+ET+PV-TS:  {g} {g} {g}\n\n OTHER THERMODYNAMIC FUNCTIONS:\n")
    text = "".join(block.format(t=t, g=-t) for t in (100.0, 294.74, 315.79))
    got = CrystalPropertyExtractor(str(tmp_path / "m.db"))._extract_thermodynamic_properties(text)
    assert (got["thermodynamic_temperature_k"], got["gibbs_free_energy_au"]) == (294.74, -294.74)


SLAB_OUT = " TWO-SIDED PLANE GROUP N. 78 : P -6 M 2\n CORRESPONDING SPACE GROUP N. 187\n"


@pytest.mark.parametrize("path, records", [
    (["G M", "M K", "K G"], ["0 0 9 0", "9 0 6 6", "6 6 0 0"]),
    ([[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]], ["0 0 8 0"]),
    ([[0, 0, 0, 0.5, 0, 0], [0, 0, 0, 0, 1, 0]], ["0 0 8 0", "0 0 0 16"]),
    ([[9, 0, 0, 0], [0, 0, 6, 6]], ["9 0 0 0", "0 0 6 6"]),      # an input read back
])
def test_a_slabs_chosen_path_is_written(path, records):
    """The slab writer dropped the segments with G and those given by their end points."""
    out = io.StringIO()
    F.write_frequency_section(out, dict(dispersion=True, bands=dict(shrink=18 if len(path[0]) == 4 else 16, npoints=5,
                                                                    path=path)), None, 187, SLAB_OUT, "SLAB")
    lines = out.getvalue().splitlines()
    assert lines[lines.index("BANDS") + 3:-1] == records


def test_a_slab_path_partly_out_of_the_plane_says_so(capsys):
    out = io.StringIO()
    F.write_frequency_section(out, dict(dispersion=True, bands=dict(shrink=0, npoints=5, path=["G M", "M L"])),
                              None, 187, SLAB_OUT, "SLAB")
    assert out.getvalue().splitlines()[-3:-1] == ["1", "0 0 8 0"]
    assert "1 of the 2 parts of the phonon band path lie outside the slab's plane" in capsys.readouterr().out


def test_a_slab_path_out_of_the_plane_is_refused():
    with pytest.raises(F.PhononDispersionRefused, match="lies in the slab's plane"):
        F.write_frequency_section(io.StringIO(), dict(dispersion=True, bands=dict(shrink=0, npoints=5, path=["G A"])),
                                  None, 187, SLAB_OUT, "SLAB")


# --------------------------------------------------- the phonon band path's templates (both menus)
#: the special points in the primitive reciprocal cell: CRYSTAL23 manual, Table 14.1 (p. 311: P and FC cubic,
#: hexagonal) and Table 14.2 (p. 312: BC tetragonal)
MANUAL_POINTS = {
    "sc": {"G": "0 0 0", "M": "1/2 1/2 0", "R": "1/2 1/2 1/2", "X": "0 1/2 0"},
    "fcc": {"G": "0 0 0", "X": "1/2 0 1/2", "L": "1/2 1/2 1/2", "W": "1/2 1/4 3/4"},
    "hexagonal": {"G": "0 0 0", "M": "1/2 0 0", "K": "1/3 1/3 0", "A": "0 0 1/2", "L": "1/2 0 1/2",
                  "H": "1/3 1/3 1/2"},
    "bct": {"G": "0 0 0", "M": "1/2 1/2 -1/2", "P": "1/2 1/2 1/2", "X": "0 0 1/2"},
}
FCC_OUT = " SPACE GROUP (CENTROSYMMETRIC) : F M 3 M\n"
#: a structure: (writer arguments, its lattice's table, its automatic path, its own template's answers); a sheet keeps
#: the parts in its plane
STRUCTURES = {
    "MgO, from a CIF": ((F.crystal_system_with_lattice(225), 225), "fcc", "X G L W G", ("1", "2")),
    "MgO, from an output": (("cubic", 225, FCC_OUT), "fcc", "X G L W G", ("1", "2")),
    "wurtzite": ((F.crystal_system_with_lattice(186), 186), "hexagonal", "M G K A G L H G", ("2", "")),
    "anatase": ((F.crystal_system_with_lattice(141), 141), "bct", "M G P X G", ("3", "2")),
    "BN sheet": ((None, 187, SLAB_OUT, "SLAB"), "hexagonal", "M G K", ("2", "")),
}
MENUS = {
    "template": {"Select template (1-8)": "6", "Select method (1-4)": "2"},
    "custom": {"Select template (1-8)": "8", "Select mode (1-2)": "2", "Select path method (1-4)": "2"},
}


def _template_answers(monkeypatch, menu, system, template=""):
    answers = {**MENUS[menu], "Select system (": system, "Select template (0-": template}

    def answer(prompt=""):
        return next((a for key, a in answers.items() if key in prompt), "")

    monkeypatch.setattr(menu_nav, "_REAL_INPUT", answer)
    monkeypatch.setattr("builtins.input", answer)
    return F.get_advanced_frequency_settings()


def _points(settings, structure):
    """The end points of the deck's BANDS records, as fractions of the primitive reciprocal cell."""
    out = io.StringIO()
    F.write_frequency_section(out, copy.deepcopy(settings), *structure)
    lines = out.getvalue().splitlines()
    i = lines.index("BANDS")
    shrink, count = int(lines[i + 1].split()[0]), int(lines[i + 2])
    records = [[Fraction(int(v), shrink) for v in line.split()] for line in lines[i + 3:i + 3 + count]]
    return [(r[:len(r) // 2], r[len(r) // 2:]) for r in records]


def _from_manual(table, path, slab=False):
    points = [[Fraction(v) for v in MANUAL_POINTS[table][label].split()][:2 if slab else 3] for label in path.split()]
    return list(zip(points, points[1:]))


@pytest.mark.parametrize("menu", MENUS)
@pytest.mark.parametrize("name", STRUCTURES)
def test_enter_at_a_template_question_is_the_structures_own_path(monkeypatch, capsys, menu, name):
    """Enter was the simple cubic template for every structure."""
    structure, table, path, own = STRUCTURES[name]
    slab = structure[-1] == "SLAB"
    right = _from_manual(table, path, slab)
    automatic = {"dispersion": True, "bands": {"shrink": 0, "npoints": 100, "path": "AUTO", "auto_path": True}}
    assert _points(automatic, structure) == right
    # Enter at the crystal system, then at the templates of a system that has several; 0 is the same answer
    for answers in (("",), ("1", ""), ("3", ""), ("4", ""), ("5", ""), ("0",), ("4", "0")):
        settings = _template_answers(monkeypatch, menu, *answers)
        assert "template" not in settings["bands"], answers
        assert _points(settings, structure) == right, answers
    # the structure's own template is the same path, and says nothing
    settings = _template_answers(monkeypatch, menu, *own)
    capsys.readouterr()
    assert _points(settings, structure) == right
    assert F.BAND_TEMPLATE_WARNING not in capsys.readouterr().out


@pytest.mark.parametrize("menu", MENUS)
@pytest.mark.parametrize("name, lattice", [
    ("MgO, from a CIF", "face-centered cubic (fcc) (space group 225)"),
    ("MgO, from an output", "face-centered cubic (fcc) (space group 225)"),
    ("wurtzite", "hexagonal (space group 186)"),
    ("anatase", "body-centered tetragonal (space group 141)"),
    ("BN sheet", "hexagonal (space group 187)"),
])
def test_another_lattices_template_is_written_with_one_warning(monkeypatch, capsys, menu, name, lattice):
    structure = STRUCTURES[name][0]
    settings = _template_answers(monkeypatch, menu, "1", "1")
    assert settings["bands"]["template"] == "cubic_simple"
    capsys.readouterr()
    slab = structure[-1] == "SLAB"
    points = _points(settings, structure)
    if slab:            # the parts in the sheet's plane
        assert points == _from_manual("sc", "M G", True) + _from_manual("sc", "X G", True)
    else:
        assert points == _from_manual("sc", "M G R X G")
    said = [line for line in capsys.readouterr().out.splitlines() if line.startswith(F.BAND_TEMPLATE_WARNING)]
    assert len(said) == 1
    assert f"template Simple cubic (sc), but this structure's lattice is {lattice}." in said[0]
    system, choice = STRUCTURES[name][3]
    words = dict(F.BAND_TEMPLATES)[["Cubic", "Hexagonal", "Tetragonal"][int(system) - 1]][int(choice or 1) - 1][1]
    assert 'Choose the automatic path ("auto_path": true in a settings file), or the template ' in said[0]
    assert said[0].endswith(f"{words}.")
    # Setup's Problems and MCP's notes show it whole
    from mace.gui.setup import problems_from
    assert [p["message"] for p in problems_from(said[0])] == [said[0][len("Warning: "):]]


def test_the_template_warning_for_every_space_group():
    """No warning for the group's own template, one for every other; a rhombohedral crystal has none in the menu."""
    from mace.codes.crystal.d3.d3_kpoints import get_crystal_system_from_space_group
    templates = [key for _, rows in F.BAND_TEMPLATES for key, _ in rows]
    for group in range(1, 231):
        letter = F.crystal_system_with_lattice(group).split("-")[1]
        own = get_crystal_system_from_space_group(group, letter)
        assert own in templates or own == "rhombohedral"
        for template in templates:
            said = F.band_template_warning({"template": template, "path": ["G X"]}, group, letter)
            assert (said is None) == (template == own), (group, template)
            assert len(said or "") < 400        # problems_from's limit
            assert ("or the template" in (said or "")) == (own not in (template, "rhombohedral"))
    # unknown centering: nothing is said
    out = io.StringIO()
    F.write_frequency_section(out, {"dispersion": True, "bands": {"shrink": 0, "npoints": 5, "path": ["G X"],
                                                                  "template": "cubic_simple"}}, "cubic", 225)


@pytest.mark.parametrize("answers", [{"Select template (1-8)": "6", "Select method (1-4)": "3"},
                                     {"Select template (1-8)": "8", "Select mode (1-2)": "2",
                                      "Select path method (1-4)": "3"}])
def test_enter_at_the_labels_question_is_the_automatic_path(monkeypatch, answers):
    """Its own default, G X M G, is a path a face-centered crystal does not have."""
    def answer(prompt=""):
        return next((a for key, a in answers.items() if key in prompt), "")

    monkeypatch.setattr(menu_nav, "_REAL_INPUT", answer)
    monkeypatch.setattr("builtins.input", answer)
    lines = _deck(F.get_advanced_frequency_settings())
    assert lines[lines.index("BANDS") + 2:][:5] == ["4", "8 0 8 0 0 0", "0 0 0 8 8 8", "8 8 8 8 4 12", "8 4 12 0 0 0"]


# ------------------------------------------------------------------ answers that wrote nothing
def test_the_cphf_answers_reach_the_input(monkeypatch):
    def lines(**more):
        answers = {"Select template (1-8)": "8", "Calculate IR intensities?": "y", "Generate IR spectrum": "n", **more}

        def answer(prompt=""):
            return next((a for key, a in answers.items() if key in prompt), "")
        monkeypatch.setattr(menu_nav, "_REAL_INPUT", answer)
        monkeypatch.setattr("builtins.input", answer)
        return _deck(F.get_advanced_frequency_settings())
    assert lines() == ["FREQCALC", "INTENS", "INTCPHF", "ENDCPHF", "ENDFREQ"]
    assert lines(**{"Maximum CPHF iterations": "50", "CPHF convergence tolerance": "6"}) == [
        "FREQCALC", "INTENS", "INTCPHF", "TOLALPHA", "6", "MAXCYCLE", "50", "ENDCPHF", "ENDFREQ"]
    # a typed answer is written, also CRYSTAL's own value
    assert lines(**{"Maximum CPHF iterations": "200", "CPHF convergence tolerance": "3"}) == [
        "FREQCALC", "INTENS", "INTCPHF", "TOLALPHA", "3", "MAXCYCLE", "200", "ENDCPHF", "ENDFREQ"]


@pytest.mark.parametrize("temperatures, records", [
    ([298.15], []), ([400.0], ["TEMPERAT", "1 400 400"]), ([300.0, 400.0, 500.0], ["TEMPERAT", "3 300 500"]),
    ([500.0, 100.0, 200.0], ["TEMPERAT", "3 100 500"]), ([300.0, 300.0], ["TEMPERAT", "1 300 300"]),
])
def test_the_planners_temperatures_reach_the_input(temperatures, records, capsys):
    lines = _deck(dict(mode="GAMMA", temperatures=temperatures))
    assert [[float(v) for v in line.split()] if line[0].isdigit() else line for line in lines] == [
        "FREQCALC", *([records[0], [float(v) for v in records[1].split()]] if records else []), "NOINTENS", "ENDFREQ"]
    said = "evenly spaced temperatures: 100, 300, 500 K are written" in capsys.readouterr().out
    assert said == (temperatures == [500.0, 100.0, 200.0])


# ------------------------------------------------------------------ a saved simple cubic template, on each route
#: what 1.2.0-preview saves for Enter at the template questions of Custom settings
SAVED = {"mode": "DISPERSION", "dispersion": True, "scelphono": [2, 2, 2],
         "interphess": {"expand": [2, 2, 2], "print": 0},
         "bands": {"shrink": 0, "npoints": 100, "path": ["M GAMMA", "GAMMA R", "R X", "X GAMMA"],
                   "template": "cubic_simple"}}


def test_a_saved_template_with_the_automatic_path_stays_automatic(capsys):
    """1.2.0-preview's phonon band template saved both: its decks had the automatic path, and still have."""
    bands = dict(SAVED["bands"], auto_path=True, path_method="labels", format="labels", kpath_source="template")
    assert _points(dict(SAVED, bands=bands), STRUCTURES["MgO, from a CIF"][0]) == _from_manual("fcc", "X G L W G")
    assert F.BAND_TEMPLATE_WARNING not in capsys.readouterr().out


def test_a_saved_template_of_another_lattice_warns_in_opt2d12(tmp_path):
    import listed_p6d
    name = listed_p6d.suite_parent("diamond", tmp_path)
    (tmp_path / "freq.json").write_text(json.dumps({"calculation_type": "FREQ", "freq_settings": SAVED}))
    run = listed_p6d._opt2d12(tmp_path, ["--out-file", f"{name}.out", "--d12-file", f"{name}.d12", "--config-file",
                                         "freq.json", "--output-dir", "o"])
    (deck,) = (tmp_path / "o").glob("*.d12")
    assert "8 8 0 0 0 0" in deck.read_text().splitlines(), "the chosen path is kept"
    said = [line for line in run.stdout.splitlines() if line.startswith(F.BAND_TEMPLATE_WARNING)]
    assert len(said) == 1 and "face-centered cubic (fcc) (space group 227)" in said[0], run.stdout + run.stderr


def test_a_saved_template_of_another_lattice_warns_in_a_workflow_step(tmp_path, capsys):
    """The engine keeps opt2d12's output for itself; this line it passes on."""
    import listed_p6d
    import test_numbered_calc_keeps_parent_method as base
    name = listed_p6d.suite_parent("diamond", tmp_path / "parent")
    parent = tmp_path / "parent" / name
    where = tmp_path / "work"
    where.mkdir()
    eng = base._engine(where, parent.with_suffix(".d12").read_text(), parent.with_suffix(".out").read_text(),
                       {"FREQ_3": {"calculation_type": "FREQ", "frequency_settings": SAVED}})
    capsys.readouterr()
    with pytest.raises(RuntimeError, match="past deck generation"):     # the harness stops it after the deck
        eng.generate_numbered_calculation("c1", "FREQ")
    out = capsys.readouterr().out
    assert out.count(F.BAND_TEMPLATE_WARNING) == 1, out
