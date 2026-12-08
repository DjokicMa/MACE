"""MAG-p row 2: a hand-written or hand-edited Quantum ESPRESSO input as the source of ``mace convert --code qe``
(MAG-SPEC §4.9 (b), ``mace.codes.qe.from_input``).

Three hand-written inputs (``tests/data/mag_golden/inputs/``): a plain SCF of NiO with two Ni species, an automatic
mesh and ``input_dft`` keeps its cutoffs, mesh, functional, smearing and the two species of opposite starting
magnetization, and only the pseudopotential family and "which values were defaults" are not read; listed k-points
without ``input_dft``: the Note names both and ``--batch`` refuses to guess the functional; Hubbard terms and
``ibrav = 2``: the Note names both and the written input holds no Hubbard term. A round trip: MACE writes an input
from options, its record is deleted, and ``values`` gives back every option the keyword table maps one to one.
"""
import json
import math
import shutil

import pytest

from helpers import REPO_ROOT
from test_cli_code_qe import child_env, mace
from test_mag_b_study import NIO_CIF

INPUTS = REPO_ROOT / "tests" / "data" / "mag_golden" / "inputs"


@pytest.fixture(autouse=True)
def _ase():
    pytest.importorskip("ase", reason="mace convert writes Quantum ESPRESSO inputs through ASE's cell tools")


def _copy(tmp_path, name):
    w = tmp_path / "w"
    w.mkdir(exist_ok=True)
    shutil.copy(INPUTS / name, w / name)
    return w / name


def _keys(text):
    return {ln.split("=")[0].strip(): ln.split("=")[1].strip() for ln in text.splitlines() if " = " in ln}


def _notes(stderr):
    return [ln for ln in stderr.splitlines() if ln.startswith("Note: read from the input itself; not read: ")]


def test_a_plain_scf_keeps_its_settings(tmp_path):
    from mace.codes.qe import from_input
    pwi = _copy(tmp_path, "NiO_scf_hand.pwi")
    values, unread = from_input.values(pwi)
    got = {k: v["value"] for k, v in values.items()}
    assert {v["origin"] for v in values.values()} == {"input"}
    assert got["qe.ecutwfc"] == 80 and got["qe.ecutrho"] == 320
    assert got["kmesh.grid"] == [6, 6, 6]
    assert got["method.functional"] == "PBE" and got["method.dispersion"] == "none"
    assert got["scf.smearing"] is True and got["qe.smearing"] == "gaussian"
    assert math.isclose(got["scf.smearing_width"], 0.01 * 13.605693122994, rel_tol=1e-9)
    assert got["spin.polarized"] is True
    assert got["qe.starting_magnetization"] == {"Ni1": 0.5, "Ni2": -0.5, "O": 0.0}
    assert got["qe.mixing_beta"] == 0.3 and got["scf.max_cycles"] == 200
    assert unread == [from_input.FAMILY.format(files="Ni_std.upf, O_std.upf"), from_input.DEFAULTS]
    env = child_env(tmp_path)
    p = mace(env, "convert", "--code", "qe", "--batch", pwi.name, "--output-dir", "new", cwd=pwi.parent)
    assert p.returncode == 0, p.stderr
    assert _notes(p.stderr) == ["Note: read from the input itself; not read: %s." % "; ".join(unread)]
    out = next((pwi.parent / "new").glob("*.pwi"))
    text = out.read_text(encoding="utf-8")
    k = _keys(text)
    assert k["calculation"] == "'scf'" and k["ecutwfc"] == "80" and k["ecutrho"] == "320"
    assert k["occupations"] == "'smearing'" and k["smearing"] == "'gaussian'" and k["degauss"] == "0.01"
    assert k["mixing_beta"] == "0.3" and k["electron_maxstep"] == "200" and "vdw_corr" not in k
    assert "K_POINTS automatic\n  6 6 6 0 0 0\n" in text
    species = [ln.split()[0] for ln in text.split("ATOMIC_SPECIES\n")[1].splitlines()[:3]]
    mags = {species[i - 1]: float(k["starting_magnetization(%d)" % i]) for i in (1, 2, 3)}
    assert mags == {"Ni1": 0.5, "Ni2": -0.5, "O": 0.0}
    method = json.loads(json.loads(out.with_suffix(".mace.json").read_text())["run"]["method_json"])
    assert method["name"] == "PBE" and method["dispersion"] is None


def test_listed_k_points_and_no_functional_are_named_and_not_guessed(tmp_path):
    from mace.codes.qe import from_input
    pwi = _copy(tmp_path, "NiO_kpoints_hand.pwi")
    values, unread = from_input.values(pwi)
    assert from_input.NO_FUNCTIONAL in unread and from_input.LISTED_K.format(kind="tpiba") in unread
    assert "method.functional" not in values and "kmesh.grid" not in values
    env = child_env(tmp_path)
    p = mace(env, "convert", "--code", "qe", "--batch", pwi.name, "--output-dir", "new", cwd=pwi.parent)
    assert p.returncode == 2
    note = _notes(p.stderr)
    assert len(note) == 1 and "the functional (the input has no input_dft)" in note[0]
    assert "the listed k-points (K_POINTS tpiba)" in note[0]
    assert p.stderr.splitlines()[-1] == ("the functional of NiO_kpoints_hand.pwi is not read from it: give "
                                         "--method-functional")
    assert not (pwi.parent / "new").exists() or not any((pwi.parent / "new").iterdir())


def test_hubbard_terms_and_ibrav_are_named_and_not_written(tmp_path):
    from mace.codes.qe import from_input
    pwi = _copy(tmp_path, "NiO_hubbard_hand.pwi")
    _, unread = from_input.values(pwi)
    assert from_input.HUBBARD in unread and from_input.IBRAV.format(value=2) in unread
    env = child_env(tmp_path)
    p = mace(env, "convert", "--code", "qe", "--batch", pwi.name, "--output-dir", "new", cwd=pwi.parent)
    assert p.returncode == 0, p.stderr
    note = _notes(p.stderr)
    assert len(note) == 1 and "the Hubbard terms" in note[0]
    assert "the lattice setting ibrav = 2 (the cell is written as its vectors)" in note[0]
    text = next((pwi.parent / "new").glob("*.pwi")).read_text(encoding="utf-8")
    assert "hubbard" not in text.lower() and "lda_plus_u" not in text
    assert _keys(text)["ibrav"] == "0" and _keys(text)["ecutwfc"] == "70"


def test_a_hand_edited_input_is_read_from_its_text(tmp_path):
    env = child_env(tmp_path)
    w = tmp_path / "w"
    w.mkdir()
    (w / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    p = mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "SP", "--method-functional", "PBE",
             "--method-dispersion", "none", "NiO.cif", cwd=w)
    assert p.returncode == 0, p.stderr
    pwi = next(w.glob("*.pwi"))
    pwi.write_text(pwi.read_text(encoding="utf-8").replace("electron_maxstep = 300", "electron_maxstep = 123"),
                   encoding="utf-8")
    p = mace(env, "convert", "--code", "qe", "--batch", pwi.name, "--output-dir", "new", cwd=w)
    assert p.returncode == 0, p.stderr
    assert len(_notes(p.stderr)) == 1
    assert "Note: settings and geometry are read from the input itself, not from a finished run." not in p.stderr
    assert _keys(next((w / "new").glob("*.pwi")).read_text(encoding="utf-8"))["electron_maxstep"] == "123"


#: options the keyword table does not map one to one (each written through a rule of its own or derived)
NOT_ONE_TO_ONE = ("qe.cutoff_hint", "qe.pseudo_family", "qe.cell", "qe.symprec", "qe.vacuum", "qe.periodicity",
                  "spin.initial_moment", "qe.float_smearing", "qe.smearing_temperature", "kmesh.spacing",
                  "qe.fixed_atoms", "qe.cell_only", "qe.tot_charge", "qe.assume_isolated", "scf.tier")
#: the round trip's options: (key, flag words; None for a switch's --no- form)
ROUND_TRIP = (
    ("qe.ecutwfc", ["60"]),
    ("qe.ecutrho", ["480"]),
    ("scf.energy_tol", ["2e-06"]),
    ("scf.max_cycles", ["150"]),
    ("qe.mixing_beta", ["0.4"]),
    ("qe.mixing_ndim", ["6"]),
    ("qe.diagonalization", ["cg"]),
    ("qe.nbnd", ["40"]),
    ("kmesh.grid", ["5", "5", "5"]),
    ("opt.max_steps", ["77"]),
    ("opt.energy_tol", ["0.0002"]),
    ("opt.grad_rms_tol", ["0.02"]),
    ("opt.trust_radius_max", ["0.3"]),
    ("scf.smearing", []),
    ("scf.smearing_width", ["0.1"]),
    ("qe.smearing", ["marzari-vanderbilt"]),
    ("qe.symmetry", ["off"]),
    ("qe.disk_io", ["medium"]),
    ("spin.polarized", None),
)


def test_a_round_trip_gives_back_every_option_the_table_maps(tmp_path):
    from mace.codes import schema
    from mace.codes.qe import from_input
    from mace.core.selection import PartialSelection
    specs = {s.key: s for s in schema.specs_for(PartialSelection(code="qe", calc_type="OPT",
                                                                 extra={"method_class": "dft"}))}
    env = child_env(tmp_path)
    w = tmp_path / "w"
    w.mkdir()
    (w / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    args = ["--method-functional", "PBE", "--method-dispersion", "none"]
    for key, words in ROUND_TRIP:                    # a switch: its flag alone, or its --no- form (None)
        flag = schema._flag(specs[key])
        args += ["--no-" + flag[2:]] if words is None else [flag] + words
    p = mace(env, "convert", "--code", "qe", "--batch", "--calc-type", "OPT", *args, "NiO.cif", cwd=w)
    assert p.returncode == 0, p.stderr
    pwi = next(w.glob("*.pwi"))
    record = json.loads(pwi.with_suffix(".mace.json").read_text(encoding="utf-8"))["run"]["options"]
    pwi.with_suffix(".mace.json").unlink()
    values, unread = from_input.values(pwi)
    got = {k: v["value"] for k, v in values.items()}
    for key, _ in ROUND_TRIP:                        # each as MACE recorded it (canonical units), as written
        want = record[key]["value"]
        assert key in got, key
        if isinstance(want, float):
            assert math.isclose(got[key], want, rel_tol=1e-4), (key, got[key], want)
        else:
            assert got[key] == want, (key, got[key], want)
    assert got["calc_type"] == "OPT"
    # PBE on PBE pseudopotentials is written without input_dft: the functional is not given back (listed as not read)
    assert "method.functional" not in got and got["method.dispersion"] == "none"
    assert from_input.NO_FUNCTIONAL in unread
    assert not set(got) & set(NOT_ONE_TO_ONE), set(got) & set(NOT_ONE_TO_ONE)
