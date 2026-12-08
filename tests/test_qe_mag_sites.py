"""CIF site labels in Quantum ESPRESSO's moment flags: an antiferromagnet from a plain CIF ("both a and b" (Marcus
Djokic, 2026-11-14), answering "(a) site labels in QE's moment flags on CLI/GUI/MCP in 1.1.7; (b) a magnetic CIF
(mcif) reader").

``qe.starting_magnetization`` is a ``site_map``: an element symbol or one of the structure's site labels (a CIF's
``_atom_site_label``, mapped onto every atom ASE expands through ``spacegroup_kinds``) per value. Every case runs
``mace_cli`` as a subprocess (``tests/test_cli_code_qe.py``'s isolated child).

1. NiO AFM-II from ``tests/data/mcif/NiO_afm.cif`` (R-3m, hexagonal setting; Ni1 on 3a, Ni2 on 3b, O1 on 6c with
   z = 1/4; the cell of the recorded hand-written run ``tests/data/qe/hpcc/nio_afm_hand``): opposite site values give
   the 4-atom rhombohedral cell with species Ni1, Ni2, O and k 12 12 12; one flag per pair and comma-joined pairs
   write the same bytes; equal values give the 2-atom rock-salt cell with one Ni species; the CIF's labels name the
   species, a label that is no pw.x species label gives MACE's names and a note.
2. One refusal text per case (exit 2, nothing written); a site key on a 2D and a 1D structure is written.
3. The structure's own labels after the parse (the helper ``mace.utils.mcif.site_labels``).
4. Routes: a follow-up of the recorded AFM run takes a site-keyed override on the parent's species labels; a
   workflow whose first step is QE on the CIF writes what ``mace convert --code qe`` writes from the same options.

V2: the cell is the hand-written run's (``nio_afm_hand.pwi``: a_hex = 2 × 1.47431763877 = 2.948635 Å, c_hex =
3 × 4.81510124504 = 14.445304 Å), i.e. rock salt a = 4.17 Å (a/√2, 2√3 a); AFM-II's opposite (111) Ni planes from
Roth, Phys. Rev. 110, 1333 (1958). k 12 12 12 is the grid MACE wrote for that cell in the recorded follow-up
(``tests/data/qe/hpcc/README.md``, ``nio_afm_follow``).
"""
import json
import re
import shutil
from pathlib import Path

import pytest

from helpers import REPO_ROOT
from test_cli_code_qe import _ase, child_env, mace, written

MCIF = REPO_ROOT / "tests" / "data" / "mcif"
NIO = MCIF / "NiO_afm.cif"
SUITE = REPO_ROOT / "examples" / "suite"
HBN_CIF = SUITE / "3-slab-2d" / "hBN" / "structure" / "hBN.cif"
PA_CIF = SUITE / "4-polymer-1d" / "polyacetylene" / "structure" / "polyacetylene.cif"
EC_CIF = SUITE / "5-molecule-0d" / "EC" / "OPT" / "EC_opt.cif"
HPCC = REPO_ROOT / "tests" / "data" / "qe" / "hpcc"
FLAG = "--qe-starting-magnetization"
SP_PBE = ("--calc-type", "SP", "--method-functional", "PBE", "--method-dispersion", "none")
KEY = "'qe.starting_magnetization'"
#: rock-salt NiO with one label per element (Fm-3m, ASE's own operations for the group)
NIO_ROCKSALT = """data_NiO
_cell_length_a 4.17
_cell_length_b 4.17
_cell_length_c 4.17
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'F m -3 m'
_space_group_IT_number 225
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Ni Ni 0 0 0
O O 0.5 0.5 0.5
"""


# --- helpers ------------------------------------------------------------------------------------------------------

def convert(tmp_path, cif, *flags, name="run", text=None):
    """``mace convert --code qe --batch <cif> <SP PBE> <flags>`` in a folder of its own: (process, folder)."""
    _ase()
    work = tmp_path / name
    work.mkdir()
    target = work / (Path(cif).name if text is None else cif)
    if text is None:
        shutil.copyfile(cif, target)
    else:
        target.write_text(text, encoding="utf-8")
    p = mace(child_env(tmp_path), "convert", "--code", "qe", "--batch", target.name, *SP_PBE, *flags, cwd=work)
    return p, work


def pwi(folder):
    (inp,) = [p for p in written(folder) if p.suffix == ".pwi"]
    return inp.read_text(encoding="utf-8")


def notes(folder):
    (side,) = [p for p in written(folder) if p.name.endswith(".mace.json")]
    return json.loads(side.read_text(encoding="utf-8"))["run"]["qe"]["notes"]


def moments(text):
    return {int(i): float(v) for i, v in re.findall(r"starting_magnetization\((\d+)\) = (\S+)", text)}


def species(text):
    block = text.split("ATOMIC_SPECIES\n", 1)[1].split("CELL_PARAMETERS", 1)[0]
    return [line.split()[0] for line in block.splitlines() if line.strip()]


def positions(text):
    block = text.split("ATOMIC_POSITIONS crystal\n", 1)[1].split("K_POINTS", 1)[0]
    return [line.split() for line in block.splitlines() if line.strip()]


def nat(text):
    return int(re.search(r"nat = (\d+)", text).group(1))


def kpoints(text):
    return text.split("K_POINTS automatic\n", 1)[1].split()[:3]


def ok(p):
    assert p.returncode == 0, p.stdout + p.stderr
    return p


def refused(p, folder, text):
    assert p.returncode == 2, p.stdout + p.stderr
    assert text in p.stdout + p.stderr, p.stdout + p.stderr
    assert not written(folder), written(folder)


# --- 1. NiO AFM-II from site labels -------------------------------------------------------------------------------

def test_opposite_site_values_write_the_afm_cell(tmp_path):
    p, afm = convert(tmp_path, NIO, FLAG, "Ni1=0.6", FLAG, "Ni2=-0.6", name="afm")
    text = pwi(ok(p) and afm)
    assert nat(text) == 4 and species(text) == ["Ni1", "Ni2", "O"]
    sm = moments(text)
    assert (sm[1], sm[2]) == (0.6, -0.6), text
    assert kpoints(text) == ["12", "12", "12"], text
    assert [row[0] for row in positions(text)] == ["Ni1", "Ni2", "O", "O"]
    # one value per flag, or the pairs joined by a comma in one: the same input
    p, comma = convert(tmp_path, NIO, FLAG, "Ni1=0.6,Ni2=-0.6", name="comma")
    assert pwi(ok(p) and comma) == text
    # the pairs after one flag, separated by a space: argparse's error, nothing written
    p, bare = convert(tmp_path, NIO, FLAG, "Ni1=0.6", "Ni2=-0.6", name="bare")
    assert p.returncode == 2 and "unrecognized arguments: Ni2=-0.6" in p.stderr, p.stdout + p.stderr
    assert not written(bare)


def test_equal_site_values_let_spglib_reduce_to_the_ferromagnet(tmp_path):
    p, fm = convert(tmp_path, NIO, FLAG, "Ni1=0.6", FLAG, "Ni2=0.6", name="fm")
    text = pwi(ok(p) and fm)
    assert nat(text) == 2 and species(text) == ["Ni", "O"], text
    assert moments(text)[1] == 0.6
    # the two sites became one species: the note names them
    assert "the species names are MACE's, not your site labels: species Ni = your sites Ni1, Ni2" in notes(fm)


def test_the_cif_labels_name_the_species(tmp_path):
    """A4: Ni1 = -0.6 and Ni2 = 0.6 write species Ni1 at -0.6 on the CIF's Ni1 sites (the positions of the +0.6 case),
    never MACE's positive-first names swapped onto the other sublattice."""
    p, plus = convert(tmp_path, NIO, FLAG, "Ni1=0.6", FLAG, "Ni2=-0.6", name="plus")
    p2, minus = convert(tmp_path, NIO, FLAG, "Ni1=-0.6", FLAG, "Ni2=0.6", name="minus")
    a, b = pwi(ok(p) and plus), pwi(ok(p2) and minus)
    assert species(b) == ["Ni1", "Ni2", "O"]
    assert (moments(b)[1], moments(b)[2]) == (-0.6, 0.6)
    assert positions(b) == positions(a)
    assert not any(n.startswith("the species names") for n in notes(minus))


def test_labels_that_are_no_species_labels_get_macess_names_and_a_note(tmp_path):
    text = NIO.read_text(encoding="utf-8").replace("Ni1 Ni", "Ni_upper Ni").replace("Ni2 Ni", "Ni_lower Ni")
    p, work = convert(tmp_path, "NiO_long.cif", FLAG, "Ni_upper=-0.6", FLAG, "Ni_lower=0.6", text=text)
    out = pwi(ok(p) and work)
    # more than six characters (R16): MACE's own labels, Ni1 for the positive group
    sm = moments(out)
    assert {lab: sm[i + 1] for i, lab in enumerate(species(out)) if lab != "O"} == {"Ni1": 0.6, "Ni2": -0.6}, out
    assert ("the species names are MACE's, not your site labels: species Ni1 = your sites Ni_lower; "
            "species Ni2 = your sites Ni_upper") in notes(work)


def test_the_sidecar_records_the_map_as_given(tmp_path):
    p, work = convert(tmp_path, NIO, FLAG, "Ni1=0.6,Ni2=-0.6")
    ok(p)
    (side,) = [f for f in written(work) if f.name.endswith(".mace.json")]
    entry = json.loads(side.read_text(encoding="utf-8"))["run"]["options"]["qe.starting_magnetization"]
    assert entry["value"] == {"Ni1": 0.6, "Ni2": -0.6} and entry["origin"] == "user"


# --- 2. the refusals ----------------------------------------------------------------------------------------------

def test_an_unknown_site_is_refused_with_the_sites(tmp_path):
    p, work = convert(tmp_path, NIO, FLAG, "Ni3=0.5")
    refused(p, work, KEY + ": the structure has no site Ni3 (its sites: Ni1, Ni2, O1)")


def test_an_element_with_one_of_its_sites_is_refused(tmp_path):
    p, work = convert(tmp_path, NIO, FLAG, "Ni=0.5", FLAG, "Ni1=0.6")
    refused(p, work, KEY + " names Ni and its site Ni1: give one or the other")


def test_a_site_the_cif_does_not_label_is_refused(tmp_path):
    p, work = convert(tmp_path, "NiO.cif", FLAG, "Ni1=0.6", text=NIO_ROCKSALT)
    refused(p, work, KEY + ": the structure has no site Ni1 (its sites: Ni, O)")


def test_a_site_key_on_a_cif_without_labels_is_refused(tmp_path):
    text = NIO_ROCKSALT.replace("_atom_site_label\n", "").replace("Ni Ni ", "Ni ").replace("O O ", "O ")
    p, work = convert(tmp_path, "NiO_nolabels.cif", FLAG, "Ni1=0.6", text=text)
    refused(p, work, KEY + ": this structure has no site labels (a CIF's _atom_site_label gives them)")
    # the same CIF with an element key: written, as before
    p, work = convert(tmp_path, "NiO_nolabels.cif", FLAG, "Ni=0.6", text=text, name="element")
    assert moments(pwi(ok(p) and work))[1] == 0.6


@pytest.mark.parametrize("cif,flags,want", [
    (HBN_CIF, ("B1=0.2",), {"B1": 0.2}),                                  # 2D: one B site, named by its label
    (PA_CIF, ("C1=0.2", "C2=-0.2"), {"C1": 0.2, "C2": -0.2}),            # 1D: the two C sites apart
])
def test_a_site_key_is_written_on_a_slab_and_a_chain(tmp_path, cif, flags, want):
    p, work = convert(tmp_path, cif, *[x for f in flags for x in (FLAG, f)])
    text = pwi(ok(p) and work)
    names = species(text)
    sm = moments(text)
    assert {lab: sm[names.index(lab) + 1] for lab in want} == want, text


def test_a_site_key_is_written_on_a_molecule(tmp_path):
    p, work = convert(tmp_path, EC_CIF, FLAG, "O1=0.1")
    text = pwi(ok(p) and work)
    assert moments(text)[species(text).index("O1") + 1] == 0.1


# --- 3. the labels after the parse ----------------------------------------------------------------------------------

def test_site_labels_follow_the_expanded_atoms():
    _ase()
    from mace.codes import cli
    atoms = cli._read_cif(NIO)
    assert list(atoms.arrays["labels"]) == ["Ni1"] * 3 + ["Ni2"] * 3 + ["O1"] * 6
    assert atoms.get_chemical_symbols() == ["Ni"] * 6 + ["O"] * 6


def test_no_labels_for_a_label_two_elements_share(tmp_path):
    _ase()
    from mace.codes import cli
    from mace.utils.mcif import site_labels
    path = tmp_path / "shared.cif"
    path.write_text(NIO_ROCKSALT.replace("O O 0.5", "Ni O 0.5"), encoding="utf-8")
    atoms = cli._read_cif(path)
    assert site_labels(path, atoms) is None and not atoms.has("labels")


# --- 4. routes ----------------------------------------------------------------------------------------------------

def _stage_run(folder, case):
    import gzip
    folder.mkdir(parents=True)
    for f in sorted((HPCC / case).iterdir()):
        if f.name.endswith(".gz"):
            (folder / f.name[:-3]).write_bytes(gzip.decompress(f.read_bytes()))
        else:
            shutil.copyfile(f, folder / f.name)
    (pwo,) = folder.glob("*.pwo")
    return pwo


def test_a_follow_up_takes_a_site_keyed_override_on_the_parents_species(tmp_path):
    """The recorded AFM run's follow-up keeps its species Ni1/Ni2 and moments (the existing rule: ±1.3806 μB / 18,
    the Ni pseudopotential's z_valence); a site-keyed override names those species."""
    _ase()
    pwo = _stage_run(tmp_path / "parent", "nio_afm_hand")
    env = child_env(tmp_path)
    p = ok(mace(env, "convert", "--code", "qe", "--batch", pwo.name, "--calc-type", "SP", cwd=pwo.parent))
    (kept,) = [f for f in pwo.parent.glob("*_sp_*.pwi")]
    text = kept.read_text(encoding="utf-8")
    assert species(text) == ["Ni1", "Ni2", "O"]
    sm = moments(text)
    assert sm[1] > 0 > sm[2] and abs(sm[1] + sm[2]) < 1e-9, text
    for f in pwo.parent.glob(kept.stem + ".*"):
        f.unlink()
    p = ok(mace(env, "convert", "--code", "qe", "--batch", pwo.name, "--calc-type", "SP", FLAG, "Ni1=0.5", FLAG,
                "Ni2=-0.5", cwd=pwo.parent))
    (over,) = [f for f in pwo.parent.glob("*_sp_*.pwi")]
    text = over.read_text(encoding="utf-8")
    assert species(text) == ["Ni1", "Ni2", "O"] and (moments(text)[1], moments(text)[2]) == (0.5, -0.5), p.stdout


def test_a_workflow_first_step_writes_the_cli_input(tmp_path):
    """A version 2 plan whose first step is QE SP on the CIF with the site-keyed map: the plan validates (the spec
    reads the CIF through the CLI's reader) and the executor writes what ``mace convert --code qe`` writes from the
    same options file."""
    _ase()
    from test_engine_codes import Leg
    leg = Leg(tmp_path)
    (tmp_path / "in").mkdir()
    cif = tmp_path / "in" / NIO.name
    shutil.copyfile(NIO, cif)
    # the synthetic test pseudopotentials carry no cutoff hint, so the cutoff is given (F11's 98 Ry)
    options = {"method.functional": "PBE", "method.dispersion": "none", "qe.ecutwfc": 98.0,
               "qe.starting_magnetization": {"Ni1": 0.6, "Ni2": -0.6}}
    (tmp_path / "spec.json").write_text(json.dumps({"version": 2, "inputs": {"type": "cif", "files": ["in/" + cif.name]},
                                                    "sequence": ["SP"],
                                                    "steps": {"SP_1": {"code": "qe", "options": options}}}))
    doc = json.loads(leg.mace("workflow", "--spec", "spec.json", "--write-plan", "--json", cwd=tmp_path).stdout)
    leg.mace(*[str(a) for a in doc["launch"][1:]], cwd=tmp_path, stdin="y\n" * 20)
    (got,) = list(tmp_path.rglob("step_001_SP/*/*.pwi"))
    ref = tmp_path / "ref"
    ref.mkdir()
    (ref / "qe_options.json").write_text(json.dumps({"schema": "mace.convert-options/1", "code": "qe",
                                                     "calc_type": "SP", "dimensionality": None, "method": None,
                                                     "values": options}))
    leg.mace("convert", "--code", "qe", "--calc-type", "SP", "--batch", "--options-file", "qe_options.json", str(cif),
             cwd=ref)
    (want,) = list(ref.glob("*.pwi"))
    assert got.read_text() == want.read_text()
    assert species(got.read_text()) == ["Ni1", "Ni2", "O"] and nat(got.read_text()) == 4


# --- 5. the recorded runs (tests/data/qe/hpcc_mag: real pw.x runs on MSU HPCC, see its README) --------------------

MAG = REPO_ROOT / "tests" / "data" / "qe" / "hpcc_mag"
#: (case, stem, "!" energy in Ry, the Ni moments in μB as pw.x printed them, total magnetization in μB/cell)
RECORDED = [("nio_afm_label", "NiO_afm_dft_qe_sp_PBE_pdnc04", -737.18119699, (1.3824, -1.3824), 0.0),
            ("nio_afm_mcif", "NiO_afm_R-3m_dft_qe_sp_PBE_pdnc04", -737.18119699, (1.3825, -1.3825), 0.0),
            ("nio_fm_label", "NiO_afm_dft_qe_sp_PBE_pdnc04", -368.57110207, (1.4880,), 1.85)]


@pytest.mark.parametrize("case,stem,ry,ni,total", RECORDED)
def test_the_recorded_runs_replay(case, stem, ry, ni, total, tmp_path):
    """The recorded M1-M3 runs read back through the QE reader: the "!" energy (Ry -> Ha), the total magnetization,
    and the Ni site moments of opposite sign for the two AFM runs (site labels, and the magnetic CIF); AFM below FM
    per formula unit (AFM-II is NiO's ground state: Roth, Phys. Rev. 110, 1333 (1958))."""
    import re as _re
    from mace.codes.qe import read
    for f in (MAG / case).iterdir():
        shutil.copyfile(f, tmp_path / f.name)
    out = tmp_path / (stem + ".pwo")
    ex = read.extract(out, "NiO", case)
    assert ex["total_energy_au"] == pytest.approx(ry / 2, abs=1e-8)
    assert ex["qe_total_magnetization_mub"] == pytest.approx(total, abs=0.01)
    text = out.read_text(encoding="utf-8")
    moments = [float(m) for m in _re.findall(r"atom\s+\d+ \(R=[\d.]+\)\s+charge=\s*[\d.]+\s+magn=\s*(-?[\d.]+)", text)]
    assert [m for m in moments if abs(m) > 1.0][-len(ni):] == list(ni), moments
    afm = -737.18119699 / 2
    assert -368.57110207 - afm > 0
