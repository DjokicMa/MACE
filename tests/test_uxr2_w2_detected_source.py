"""The source words of the written periodicity, and a molecule's What to optimize (U-032 parts a and c).

(a) A periodicity equal to the detected one reads "detected from the structure"; one the user answered against the
detection keeps "your dimensionality answer (detected 2D)". (c) A molecule has one choice of what to optimize: its
note is "a molecule has no cell to relax", not the hybrid functional's stress note. ``mace_cli`` as a subprocess.
"""
import shutil

from mace.codes import labels, schema
from mace.core.selection import PartialSelection

from test_cli_code_qe import DIAMOND_CIF, EC_CIF, HBN_CIF, _ase, child_env, mace
from test_uxr2_w2_banner_labels import banner


def _rows(tmp_path, cif, *extra, kind="SP"):
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(cif, work / cif.name)
    proc = mace(child_env(tmp_path), "convert", "--code", "qe", "--calc-type", kind, *extra, cif.name, cwd=work,
                stdin="\n" * 12)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    return banner(proc.stdout, "QE")


def test_a_detected_periodicity_says_so(tmp_path):
    rows = _rows(tmp_path, DIAMOND_CIF)
    row = next(r for r in rows if r.startswith("    Periodic directions written: "))
    assert row.endswith(" · detected from the structure"), row


def test_an_answer_against_the_detection_keeps_its_words(tmp_path):
    rows = _rows(tmp_path, HBN_CIF, "--dimensionality", "3")
    row = next(r for r in rows if r.startswith("    Periodic directions written: "))
    assert row.endswith(" · your dimensionality answer (detected 2D)"), row


def test_the_default_line_of_a_detected_value():
    sel = PartialSelection(code="qe", calc_type="SP", dimensionality=3, extra={"method_class": "dft"})
    spec = next(s for s in schema.specs_for(sel) if s.key == "qe.periodicity")
    choices = schema._offered_choices(spec, {}, None)
    r = schema.ResolvedDefault(3, "policy")
    assert labels.default_line(spec, r, None, "qe", choices=choices, policy="qe_periodicity:detected",
                               detected=3) == "Default 1 - 3D · detected from the structure"
    # without a detection named (the form's structure is built at the answer), the answer's words stay
    assert labels.default_line(spec, r, None, "qe", choices=choices, policy="qe_periodicity:detected") == \
        "Default 1 - 3D · your dimensionality answer"


def test_a_molecule_has_no_cell_to_relax(tmp_path):
    rows = _rows(tmp_path, EC_CIF, kind="OPT")
    row = next(r for r in rows if r.startswith("    What to optimize: "))
    assert row.endswith(" · a molecule has no cell to relax"), row
