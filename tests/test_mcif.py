"""The magnetic CIF reader (``mace.utils.mcif.read_mcif``) and ``.mcif`` as a structure source: "both a and b"
(Marcus Djokic, 2026-11-14), answering "(a) site labels in QE's moment flags on CLI/GUI/MCP in 1.1.7; (b) a magnetic
CIF (mcif) reader".

The fixtures (``tests/data/mcif/``) are MACE's own: NiO AFM-II in its R-3m' hexagonal cell and in its rhombohedral
primitive cell (P1), and three files MACE refuses (noncollinear, incommensurate, partly occupied).

1. The hand-derived oracle: the 12 sites and moments of ``NiO_afm_R-3m.mcif`` worked by hand from the file's own
   rows and operations, compared with the reader's expansion. The reader and the oracle need no ASE, so these cases
   run on every interpreter (a skip is a failure of this file).
2. The P1 file reads to the same moments per site, the bad fixtures to their reasons.
3. ``.mcif`` through ``mace convert`` (subprocess): QE writes species Ni1 and Ni2 at ±1.9/18 with no flag (the Ni
   pseudopotential's z_valence 18, ``tests/data/qe/hpcc/nio_afm_hand``: 1.7 μB written 0.0944444444), the R-3m and P1
   files the same cell; a site-keyed flag overrides the file; LAMMPS writes the positions; the bad files exit 2.
4. The GUI file kind, the viewer's cell, a workflow from an ``.mcif`` (strict xfail).

The oracle (B5). The file's sites: Ni1 (0, 0, 0) with m = +1.9 μB along c, Ni2 (0, 0, 1/2) with m = -1.9 μB along
c, O1 (0, 0, 1/4) with none. Its operations (W, θ): the rotations 1, 3⁺, 3⁻ and -1, -3⁺, -3⁻ with θ = +1, the twofold
axes y,x,-z / x-y,-y,-z / -x,-x+y,-z and the mirrors -y,-x,z / -x+y,y,z / x,x-y,z with θ = -1; the centering
translations (0, 0, 0), (2/3, 1/3, 1/3), (1/3, 2/3, 2/3) with θ = +1. A moment along c, m = (0, 0, μ/c) in the
lattice basis, goes to θ det(W) W m:
  - a rotation keeps W m = m and det = +1: +m (θ = +1);
  - -1 and -3: W m = -m, det = -1: +m (θ = +1);
  - a twofold axis: W m = -m (z -> -z), det = +1, θ = -1: +m;
  - a mirror: W m = m (z kept), det = -1, θ = -1: +m.
So every operation keeps a c moment, and each orbit's moment is its row's. The positions r' = W r + t (mod 1):
Ni1 at 0 is fixed by every W, so its orbit is the three centering translations; Ni2 at (0, 0, 1/2) likewise
((0, 0, -1/2) = (0, 0, 1/2) mod 1): (0, 0, 1/2), (2/3, 1/3, 5/6), (1/3, 2/3, 1/6); O1 at (0, 0, 1/4) goes to
(0, 0, ±1/4) under the point operations, then each centering: z = 1/4, 3/4; 7/12, 1/12; 11/12, 5/12.
"""
import json
import math
import shutil
from pathlib import Path

import pytest

from helpers import REPO_ROOT

from mace.utils import mcif

DATA = REPO_ROOT / "tests" / "data" / "mcif"
R3M = DATA / "NiO_afm_R-3m.mcif"
P1 = DATA / "NiO_afm_P1.mcif"
BAD = {"noncollinear.mcif": mcif.NONCOLLINEAR, "incommensurate.mcif": mcif.INCOMMENSURATE,
       "partial.mcif": mcif.PARTIAL}

#: the oracle (module docstring): (label, fractional position, moment along c in μB)
ORACLE = [
    ("Ni1", (0, 0, 0), 1.9), ("Ni1", (2 / 3, 1 / 3, 1 / 3), 1.9), ("Ni1", (1 / 3, 2 / 3, 2 / 3), 1.9),
    ("Ni2", (0, 0, 1 / 2), -1.9), ("Ni2", (2 / 3, 1 / 3, 5 / 6), -1.9), ("Ni2", (1 / 3, 2 / 3, 1 / 6), -1.9),
    ("O1", (0, 0, 1 / 4), 0.0), ("O1", (0, 0, 3 / 4), 0.0), ("O1", (2 / 3, 1 / 3, 7 / 12), 0.0),
    ("O1", (2 / 3, 1 / 3, 1 / 12), 0.0), ("O1", (1 / 3, 2 / 3, 11 / 12), 0.0), ("O1", (1 / 3, 2 / 3, 5 / 12), 0.0),
]


def _key(label, f):
    return (label,) + tuple(round(x % 1.0, 6) % 1.0 for x in f)


# --- 1. the oracle ------------------------------------------------------------------------------------------------

def test_the_reader_expands_the_r3m_file_as_the_hand_oracle():
    cell = mcif.read_mcif(R3M)
    assert cell.cellpar == (2.948635278, 2.948635278, 14.445303735, 90.0, 90.0, 120.0)
    got = {_key(lab, f): m for lab, f, m in zip(cell.labels, cell.fractions, cell.moments)}
    want = {_key(lab, f): m for lab, f, m in ORACLE}
    assert set(got) == set(want) and len(cell.labels) == 12
    for k, m in want.items():
        assert math.isclose(got[k], m, abs_tol=1e-9), (k, got[k], m)
    assert cell.symbols == ["Ni"] * 6 + ["O"] * 6
    # the moment axis is c, along z in the a-along-x frame
    assert all(math.isclose(a, b, abs_tol=1e-12) for a, b in zip(cell.axis, (0.0, 0.0, 1.0)))


def test_operations_parse_by_hand():
    assert mcif.operation("x,y,z,+1") == (((1, 0, 0), (0, 1, 0), (0, 0, 1)), (0.0, 0.0, 0.0), 1)
    assert mcif.operation("-x+y,y,z,-1") == (((-1, 1, 0), (0, 1, 0), (0, 0, 1)), (0.0, 0.0, 0.0), -1)
    w, t, theta = mcif.operation("x+2/3,y+1/3,z+1/3,+1")
    assert t == (2 / 3, 1 / 3, 1 / 3) and theta == 1
    with pytest.raises(mcif.McifError):
        mcif.operation("x,y,z")


def test_the_tokenizer_takes_quotes_text_fields_and_both_spellings():
    text = ("data_a\n_cell_length_a 1.5(2)\n_name 'it''s here' # a comment\n_note\n;\nline one\nline two\n;\n"
            "loop_\n_atom_site_moment.label\n_atom_site_moment.crystalaxis_x\nNi1 0.5\n")
    (name, tags), = mcif.parse(text)
    assert name == "a" and tags["_cell_length_a"] == ["1.5(2)"] and tags["_note"] == ["line one\nline two"]
    assert tags["_name"] == ["it''s here"]
    assert tags["_atom_site_moment_label"] == ["Ni1"] and tags["_atom_site_moment_crystalaxis_x"] == ["0.5"]


# --- 2. the P1 file and the refusals --------------------------------------------------------------------------------

def test_the_p1_file_has_the_same_moments_per_site():
    cell = mcif.read_mcif(P1)
    assert cell.labels == ["Ni1", "Ni2", "O1", "O2"] and cell.symbols == ["Ni", "Ni", "O", "O"]
    assert [round(m, 6) for m in cell.moments] == [1.9, -1.9, 0.0, 0.0]


@pytest.mark.parametrize("name", sorted(BAD))
def test_the_bad_files_are_refused_with_their_reasons(name):
    with pytest.raises(mcif.McifError) as info:
        mcif.read_mcif(DATA / name)
    head = BAD[name].split("{name}: ")[1].split("{")[0]
    assert str(info.value).startswith(name + ": " + head), str(info.value)


# --- 3. .mcif through mace convert ---------------------------------------------------------------------------------

def _convert(tmp_path, src, *flags, code="qe", name="run"):
    from test_cli_code_qe import _ase, child_env, mace
    _ase()
    work = tmp_path / name
    work.mkdir()
    shutil.copyfile(src, work / src.name)
    extra = ("--calc-type", "SP", "--method-functional", "PBE", "--method-dispersion", "none") if code == "qe" else ()
    p = mace(child_env(tmp_path), "convert", "--code", code, "--batch", src.name, *extra, *flags, cwd=work)
    return p, work


def _pwi(work):
    (f,) = work.glob("*.pwi")
    return f.read_text(encoding="utf-8")


def test_qe_takes_the_files_moments_with_no_flag(tmp_path):
    from test_qe_mag_sites import moments, nat, species
    p, work = _convert(tmp_path, R3M)
    assert p.returncode == 0, p.stdout + p.stderr
    text = _pwi(work)
    assert nat(text) == 4 and species(text) == ["Ni1", "Ni2", "O"]
    sm = moments(text)
    assert math.isclose(sm[1], 1.9 / 18, abs_tol=1e-9) and math.isclose(sm[2], -1.9 / 18, abs_tol=1e-9), text
    # the P1 file: the same species, moments and atoms (spglib's cell of the same crystal, to the files' digits)
    p, work1 = _convert(tmp_path, P1, name="p1")
    assert p.returncode == 0, p.stdout + p.stderr
    other = _pwi(work1)
    assert species(other) == species(text) and moments(other) == moments(text) and nat(other) == 4
    # a site-keyed flag overrides the file (decision 58: the file's moments are a default)
    p, work2 = _convert(tmp_path, R3M, "--qe-starting-magnetization", "Ni1=0.5", "--qe-starting-magnetization",
                        "Ni2=-0.5", name="flag")
    assert p.returncode == 0, p.stdout + p.stderr
    assert (moments(_pwi(work2))[1], moments(_pwi(work2))[2]) == (0.5, -0.5)


def test_lammps_writes_the_positions(tmp_path):
    p, work = _convert(tmp_path, R3M, "--calc-type", "SP", code="lammps")
    assert p.returncode == 0, p.stdout + p.stderr
    (data,) = work.glob("*.data")
    text = data.read_text(encoding="utf-8")
    # the file's 12 atoms in LAMMPS's own supercell (its header names it): 12 × 4 × 4 × 1 = 192
    assert "(3D, supercell 4 4 1)" in text.splitlines()[0] and "\n192 atoms\n" in text, text[:300]


@pytest.mark.parametrize("name", sorted(BAD))
def test_the_cli_refuses_the_bad_files(tmp_path, name):
    p, work = _convert(tmp_path, DATA / name)
    assert p.returncode == 2 and name + ": " in p.stderr + p.stdout, p.stdout + p.stderr
    assert not list(work.glob("*.pwi"))


# --- 4. the GUI kind, the viewer and the routes --------------------------------------------------------------------

def test_mcif_is_a_code_structure_kind_of_its_own():
    from mace.gui import filekind
    assert filekind.kind_by_name("NiO_afm_R-3m.mcif") == "mcif" and filekind.kind_by_name("x.MCIF") == "mcif"
    assert filekind.kind_by_name("x.cif") == "cif"
    assert "mcif" in filekind.CODE_STRUCTURE_KINDS
    shell = (REPO_ROOT / "mace" / "gui" / "static" / "js" / "shell.js").read_text(encoding="utf-8")
    assert 'const CODE_STRUCTURE_KINDS = ["pwi", "pwo", "lmp", "trj", "mcif"];' in shell


def test_the_viewer_shows_the_expanded_cell():
    pytest.importorskip("ase", reason="the viewer's structure payload is built with ASE's cell")
    from mace.gui import structures
    data = structures._read_structure(R3M)
    assert len(data["numbers"]) == 12 and sorted(set(data["numbers"])) == [8, 28]


def test_setup_takes_the_mcif_as_a_new_calculation(tmp_path):
    from mace.gui import code_setup

    class St:
        root = tmp_path

        def resolve(self, rel, must_exist=False):
            return tmp_path / rel
    shutil.copyfile(R3M, tmp_path / R3M.name)
    path, note = code_setup._cif(St(), {"path": R3M.name})
    assert path == tmp_path / R3M.name and note == "" and not code_setup._is_run(path)


def test_a_workflow_from_an_mcif(tmp_path, monkeypatch):
    from mace.workflow.spec import load_spec
    monkeypatch.chdir(tmp_path)
    (tmp_path / "in").mkdir()
    shutil.copyfile(R3M, tmp_path / "in" / R3M.name)
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"version": 2, "inputs": {"type": "cif", "files": ["in/" + R3M.name]},
                                "sequence": ["SP"], "steps": {"SP_1": {"code": "qe", "options": {}}}}))
    assert load_spec(spec)["inputs"]["files"]
