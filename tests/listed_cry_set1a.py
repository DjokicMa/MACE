"""Adapters for the CRY-SET1a listed-change pins (tests/data/listed_changes/CRY-SET1a-*.json).

Each takes the case's text (JSON or a repo path) and returns plain JSON data:
* scf_block: the SCF block mace convert writes for a 2-atom diamond cell with the case's scf_settings (JSON);
* scf_modifications: the plan key's check, description and the settings it sets;
* toldee: the TOLDEE a module or phonopy deck gets for a tolerance set (JSON) and the explicit flag;
* qha_298k: the QHA keys at 298.15 K of a committed QHA output (repo path), rounded to 6 significant digits;
* dos_custom: the carrier keys of a suite DOSS run at a DOS carrier temperature (MACE_DOS_TEMPERATURE_K);
* licenses: CRYSTAL's license records, component, license and commercial flag.
"""
import contextlib
import io
import json
import os
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "tests" / "data" / "cry_set1"


def _sig(v):
    return float(f"{v:.6g}")


def scf_block(text):
    """The SCF block mace convert writes for a 2-atom diamond cell (options_sp.json's tolerances, mesh 12, DIIS,
    MAXCYCLE 800, FMIXING 30, PPAN) with the case's scf_settings (JSON, or null): create_d12_file's arguments of
    the answers (NewCifToD12.scf_answers) through the SCF writer, in process, so no CIF reader is needed.
    tests/test_cry_set1a.py runs the same answers through mace_cli convert."""
    import io as _io
    from mace.codes.crystal.d12.NewCifToD12 import scf_answers
    from mace.codes.crystal.d12.d12_writer import write_scf_section
    opts = json.loads((DATA / "options_sp.json").read_text())
    scf = json.loads(text) or {}
    f = _io.StringIO()
    write_scf_section(f, opts["tolerances"], (12, 12, 12), "CRYSTAL", False, 0.0, "DIIS", 800, 30, 2, 227,
                      ppan=bool(scf.get("ppan", True)), **scf_answers(scf, 2))
    return f.getvalue().splitlines()


def scf_modifications(text):
    from mace.codes.crystal.d12 import d12_constants as C
    mods = C.check_scf_modifications(json.loads(text))
    opts = {}
    C.apply_scf_modifications(opts, mods)
    return {"checked": mods, "described": C.describe_scf_modifications(mods), "scf_settings": opts["scf_settings"]}


def toldee(text, module, explicit):
    from mace.codes.crystal.d12 import d12_calc_elastic as E, d12_calc_phonopy as P
    tol, said = json.loads(text), []
    if module == "PHONOPY":
        got = P.toldee_floor(tol, said.append, explicit=explicit)
    else:
        floor = E.QHA_TOLDEE if module == "QHA" else E.MODULE_TOLDEE
        got = E.scf_tolerances_for(tol, said.append, floor=floor, explicit=explicit, calc_type=module)
    return {"TOLDEE": got["TOLDEE"], "warning": any("Warning" in s for s in said)}


def qha_298k(text):
    from mace.elastic import analysis as A, properties as P
    path = REPO_ROOT / text
    allp = P.all_properties(A.analyze(path.read_text()))
    return {k: (_sig(v["value"]) if isinstance(v["value"], float) else v["value"]) for k, v in sorted(allp.items())
            if k.startswith("qha_") and ("_298k" in k or "_300k" in k)}


def dos_custom(text, temperature):
    import listed_fix_w12_dos as A
    old = os.environ.get("MACE_DOS_TEMPERATURE_K")
    os.environ["MACE_DOS_TEMPERATURE_K"] = str(temperature)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            got = A.extract(text, Path(tmp))
    finally:
        if old is None:
            os.environ.pop("MACE_DOS_TEMPERATURE_K", None)
        else:
            os.environ["MACE_DOS_TEMPERATURE_K"] = old
    out = {k: _sig(v) for k, v in sorted(got.items()) if (k.endswith("_ev") or "_cm" in k or k.endswith("_k"))
           and ("custom" in k or k == "carrier_temperature_k") and isinstance(v, float)}
    out["custom_curve_temperature_k"] = (got.get("carrier_concentration_custom") or {}).get("temperature_k")
    return out


def licenses(text):
    import mace.codes
    with contextlib.redirect_stdout(io.StringIO()):
        recs = mace.codes.get("crystal").model.licenses()
    return [[r.component, r.license, r.commercial] for r in recs]
