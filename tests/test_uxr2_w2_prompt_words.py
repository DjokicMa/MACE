"""The question words after the code's name (U-314, UXR-CLI-315; CODES §10.2 grammar kept).

(i) Quantum ESPRESSO's key-table gate says what it opens ("QE set other pw.x keys? [y/N] ", from the section's own
label); every other gate keeps its words. (ii) A yes/no or value question reads in lower case after a registered
code's name, as the ``Select`` questions already do (``labels.select_text``: abbreviations and a one-letter symbol
kept); the Builder's questions keep theirs. The known-question patterns follow (S1 stays: none is a CRYSTAL one).
"""
import re
import shutil

from mace import codes
from mace.codes import schema
from mace.core.selection import PartialSelection

from test_cli_code_qe import DIAMOND_CIF, _ase, child_env, mace


def _qe(kind="SP", d=3):
    sel = PartialSelection(code="qe", calc_type=kind, dimensionality=d, extra={"method_class": "dft"})
    specs = tuple(s for s in schema.specs_for(sel) if s.key != "calc_type")
    return sel, specs, codes.get("qe").prompt_layout(sel)


def test_the_custom_route_asks_in_lower_case(tmp_path):
    _ase()
    work = tmp_path / "w"
    work.mkdir()
    shutil.copy(DIAMOND_CIF, work / DIAMOND_CIF.name)
    proc = mace(child_env(tmp_path), "convert", "--code", "qe", "--calc-type", "SP", DIAMOND_CIF.name, cwd=work,
                stdin="\nn\n" + "\n" * 60)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    out = proc.stdout
    assert "QE charge-density cutoff (Ry) [" in out, out[-4000:]
    assert "QE spin polarized? [Y/n] " in out
    assert "QE set other pw.x keys? [y/N] " in out
    assert "QE Other pw.x keys advanced settings?" not in out
    assert "QE Method advanced settings? [y/N] " in out           # a section's own gate keeps its words


def test_symbols_abbreviations_and_other_prompters_keep_their_words():
    sel, specs, layout = _qe()
    by_key = {s.key: s for s in specs}
    assert schema._prompt(by_key["qe.x_gamma_extrapolation"], "QE", None).startswith("QE G = 0 extrapolation? ")
    assert schema._prompt(by_key["qe.ecutvcut"], "QE", None).startswith("QE Coulomb correction cutoff (Ry) [")
    assert schema._prompt(by_key["qe.nr"], "QE", None).startswith("QE dense FFT grid [")
    assert schema._prompt(by_key["scf.max_cycles"], "QE", 300).startswith("QE SCF max cycles [")
    assert schema._prompt(by_key["qe.ecutrho"], "Builder", None).startswith("Builder Charge-density cutoff")
    known = schema.tui_known_questions(specs, label="QE", layout=layout)
    for spec in specs:
        prompt = schema._prompt(spec, "QE", None, schema._offered_choices(spec, {}, None))
        assert any(re.search(rx, prompt) for rx in known), prompt
    assert any(re.search(rx, "QE set other pw.x keys? [y/N] ") for rx in known)
