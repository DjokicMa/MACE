"""F-PXH-3 (FIX3-P456b row 4): ``mace convert --code`` reads only the options file it saves.

The saved form is ``cli.options_data``'s: ``"schema": "mace.convert-options/1"``, the axes, and every setting in a
``"values"`` object (``cli._typed`` reads ``values`` only). A file of another form was "Loaded" and every key in it
ignored: a flat ``{"opt.cell_relax": false}`` wrote ``vc-relax`` for an OPT that asked for atoms only (PX-HPCC §2).
Such a file is refused with one sentence naming the file and the saved form, and nothing is written; the saved form
still writes ``relax``, and the forms MACE's own writers give pass the same check.

Every CLI case runs ``mace_cli`` as a subprocess with ``cwd=`` set, an isolated home and site file
(``tests/test_code_opts.py``'s helpers)."""
import json
import re
from pathlib import Path

import pytest

from test_code_opts import OPTIONS_SCHEMA, _ase, _env, _mace, _work

#: what the refusal says, whatever its exact words: the file, and the saved form's two parts
FORM_WORDS = ('"values"', '"schema": "%s"' % OPTIONS_SCHEMA)
#: the forms that are not the saved one: a flat file (PX-HPCC's), a saved file with a setting beside ``values``,
#: another schema, ``values`` that is not an object, no ``values`` at all
NOT_SAVED = {
    "flat": {"opt.cell_relax": False},
    "beside": {"schema": OPTIONS_SCHEMA, "code": "qe", "calc_type": "OPT", "values": {}, "opt.cell_relax": False},
    "schema": {"schema": "mace.convert-options/0", "code": "qe", "values": {"opt.cell_relax": False}},
    "values": {"schema": OPTIONS_SCHEMA, "code": "qe", "values": [["opt.cell_relax", False]]},
    "none": {"schema": OPTIONS_SCHEMA, "code": "qe", "calc_type": "OPT"},
}


def _calculation(folder):
    """The ``calculation`` of the one pw.x input in ``folder``."""
    (pwi,) = sorted(Path(folder).glob("*.pwi"))
    return re.search(r"calculation\s*=\s*'([^']+)'", pwi.read_text(encoding="utf-8")).group(1)


@pytest.mark.parametrize("form", sorted(NOT_SAVED))
def test_a_file_that_is_not_the_saved_form_is_refused_and_nothing_is_written(tmp_path, form):
    _ase()
    work = _work(tmp_path)
    (work / "flat.json").write_text(json.dumps(NOT_SAVED[form]), encoding="utf-8")
    before = sorted(p.name for p in work.iterdir())
    r = _mace(_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "OPT", "--options-file",
              "flat.json", "diamond.cif", cwd=work)
    assert r.returncode == 2, r.stdout[-2000:] + r.stderr[-2000:]
    lines = r.stderr.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("flat.json "), r.stderr[-2000:]
    assert all(w in lines[0] for w in FORM_WORDS), lines[0]
    assert "Loaded options" not in r.stdout and "Wrote" not in r.stdout, r.stdout[-2000:]
    assert sorted(p.name for p in work.iterdir()) == before


def test_the_saved_form_still_writes_atoms_only(tmp_path):
    """The same setting in the saved form: ``relax`` (QE's atoms-only OPT), the file named as loaded; without it a
    PBE OPT is ``vc-relax`` (QE.md Q18: cell and atoms; a hybrid's default is atoms only), so the setting is what
    changed the input."""
    _ase()
    work = _work(tmp_path)
    saved = {"schema": OPTIONS_SCHEMA, "code": "qe", "calc_type": "OPT", "dimensionality": None, "method": None,
             "values": {"opt.cell_relax": False, "method.functional": "PBE"}}
    (work / "saved.json").write_text(json.dumps(saved), encoding="utf-8")
    r = _mace(_env(tmp_path), "convert", "--code", "qe", "--batch", "--options-file", "saved.json", "diamond.cif",
              cwd=work)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "Loaded options from saved.json" in r.stdout
    assert _calculation(work) == "relax"
    plain = _work(tmp_path, "plain")
    r = _mace(_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "OPT", "--method-functional", "PBE",
              "diamond.cif", cwd=plain)
    assert r.returncode == 0, r.stderr[-3000:]
    assert _calculation(plain) == "vc-relax"


@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_the_file_save_options_writes_reads_back(tmp_path, code):
    """``--save-options`` (``cli.options_data``, ``cli.options_text``) gives a file ``--options-file`` takes."""
    _ase()
    work = _work(tmp_path)
    r = _mace(_env(tmp_path), "convert", "--code", code, "--batch", "--calc-type", "SP", "--save-options",
              "--options-file", "mine.json", "diamond.cif", cwd=work)
    assert r.returncode == 0, r.stderr[-3000:]
    assert json.loads((work / "mine.json").read_text(encoding="utf-8"))["schema"] == OPTIONS_SCHEMA
    again = _work(tmp_path, "again")
    (again / "mine.json").write_bytes((work / "mine.json").read_bytes())
    r = _mace(_env(tmp_path), "convert", "--code", code, "--batch", "--options-file", "mine.json", "diamond.cif",
              cwd=again)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "Loaded options from mine.json" in r.stdout


def test_the_writers_forms_pass_the_one_check(tmp_path):
    """The forms MACE writes or the suite's fixtures hold pass ``cli.read_options`` (the check both readers call):
    ``options_data`` (the CLI's save, the GUI's view and save, Batch Setup's template), the workflow executor's
    first-step file (``mace/workflow/executor.py``), and a file of ``values`` alone (``tests/test_cli_refusal_
    spelling.py``'s): every key of each is read."""
    from mace.codes import cli
    forms = {"options_data": cli.options_data("qe", "SP", 3, None, {"qe.ecutwfc": 61.0}),
             "executor": {"schema": cli.OPTIONS_SCHEMA, "code": "lammps", "calc_type": "MD", "dimensionality": None,
                          "method": None, "values": {}},
             "values_only": {"values": {"lammps.box_relax": True}}}
    for name, data in forms.items():
        p = tmp_path / ("%s.json" % name)
        p.write_text(cli.options_text(data), encoding="utf-8")
        assert cli.read_options(p) == data, name
