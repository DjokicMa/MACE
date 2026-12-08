"""F-PXH-3's second reader (FIX3-P456b row 4, CRT-FIX3 M4): the code pane's Options file (JSON) section loads a file
as ``mace convert --code <code> --batch --options-file`` reads it (``code_setup.load_options``, ``setup/code/options``
``load``). A file that is not the saved form (PX-HPCC's flat ``{"opt.cell_relax": false}``) was taken with every key
ignored; it is refused with the CLI's own sentence, and the saved form still loads.

The route runs in-process with ``tests/test_code_opts.py``'s handler; the CLI's sentence is read from a real
``mace_cli`` child on the same file (V2: never retyped)."""
import json

from test_code_opts import OPTIONS_SCHEMA, _ase, _body, _env, _mace, _route, _work

FLAT = {"opt.cell_relax": False}


def test_the_options_section_refuses_a_flat_file_with_the_clis_sentence(tmp_path):
    _ase()
    root = _work(tmp_path)
    (root / "flat.json").write_text(json.dumps(FLAT), encoding="utf-8")
    cli = _mace(_env(tmp_path), "convert", "--code", "qe", "--batch", "--calc-type", "OPT", "--options-file",
                "flat.json", "diamond.cif", cwd=root)
    assert cli.returncode == 2, cli.stdout[-2000:] + cli.stderr[-2000:]
    sentence = cli.stderr.strip()
    st, r = _route(root, "options", {**_body("qe"), "action": "load", "name": "flat.json"})
    assert (st, r) == (400, {"error": sentence}), (st, r)
    assert sentence.startswith("flat.json ") and '"values"' in sentence and OPTIONS_SCHEMA in sentence, sentence


def test_the_saved_form_still_loads(tmp_path):
    _ase()
    root = _work(tmp_path)
    saved = {"schema": OPTIONS_SCHEMA, "code": "qe", "calc_type": "OPT", "dimensionality": None, "method": None,
             "values": FLAT}
    (root / "saved.json").write_text(json.dumps(saved), encoding="utf-8")
    st, r = _route(root, "options", {**_body("qe"), "action": "load", "name": "saved.json"})
    assert st == 200, r
    assert r["values"] == FLAT and r["selection"]["calc_type"] == "OPT", r
