"""Looking up CRYSTAL's code is light, and recovery goes on past a code that cannot be loaded.

The contract's gate for ``codes.get()`` (CODES, the registry section): the record's accepts tables are
built lazily, or ``get()`` validates without importing CRYSTAL sources, and a subprocess test proves
``get("crystal")`` loads no ``CRYSTALOptToD3`` (the D3 generator, which imports numpy, scipy and seekpath).
"""
import subprocess
import sys

import pytest

from conftest import REPO_ROOT

D3 = "mace.codes.crystal.d3.CRYSTALOptToD3"


def _probe(code):
    p = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); " + code],
                       cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout.strip()


def test_tables_read_the_periodic_only_kinds_without_the_d3_generator():
    out = _probe("from mace.codes.crystal import capabilities as c; t = c.tables(); "
                 "import mace.codes.crystal.d3_scope as p; "
                 "print(all(t['calc_kind_limits'][(k, 0)] == p.molecule_refusal(k, 0) for k in p.PERIODIC_ONLY))")
    assert out.splitlines()[-1] == "True"


# (11) the gate
def test_get_crystal_loads_no_d3_generator():
    out = _probe(f"import mace.codes as c; c.get('crystal'); print({D3!r} in sys.modules, 'numpy' in sys.modules)")
    assert out.splitlines()[-1] == "False False"


# (12) one definition, re-exported
def test_periodic_only_and_molecule_refusal_are_the_same_objects():
    from mace.codes.crystal import d3_scope as periodic
    from mace.codes.crystal.d3 import CRYSTALOptToD3
    assert CRYSTALOptToD3.PERIODIC_ONLY is periodic.PERIODIC_ONLY
    assert CRYSTALOptToD3.molecule_refusal is periodic.molecule_refusal
    assert set(periodic.PERIODIC_ONLY) == {"BAND", "DOSS", "TRANSPORT", "COOP", "XFAC"}
    # COOP: CRYSTAL23 refuses a molecule (measured) and the manual says why (pp. 320-321)
    assert periodic.molecule_refusal("COOP", 0).startswith("COOP requires a periodic structure")
    assert "p. 321" in periodic.molecule_refusal("COOP", 0) and "p. 320" in periodic.molecule_refusal("COOP", 0)
    assert periodic.molecule_refusal("BAND", 0).startswith("BAND requires a periodic structure")
    assert periodic.molecule_refusal("BAND", 3) is None and periodic.molecule_refusal("CHARGE", 0) is None


# (13) mace recover goes on with the next calculation
def test_recovery_goes_on_past_a_code_that_cannot_be_loaded(tmp_path, monkeypatch, capsys):
    import mace.codes
    from mace.recovery.recovery import ErrorRecoveryEngine
    eng = ErrorRecoveryEngine(db_path=str(tmp_path / "rec.db"))
    error_type = "memory_error"
    handler_name = eng.config["error_recovery"][error_type]["handler"]
    ids = []
    for name in ("first", "second"):
        work = tmp_path / name
        work.mkdir()
        (work / f"{name}.d12").write_text("deck\n")
        eng.db.create_material(name, "C")
        cid = eng.db.create_calculation(material_id=name, calc_type="OPT", input_file=str(work / f"{name}.d12"),
                                        work_dir=str(work))
        eng.db.update_calculation_status(cid, "failed", slurm_job_id=str(12345 + len(ids)), error_type=error_type,
                                         error_message="KILLED BY SIGNAL: 9 (Killed)")
        ids.append(cid)
    handled = []

    def handler(engine, calc, config):
        handled.append(calc["calc_id"])
        fixed = tmp_path / calc["material_id"] / "fixed.d12"
        fixed.write_text("fixed deck\n")
        return fixed

    class Backend:
        def recovery_handlers(self):
            return {handler_name: handler}

    calls = []

    def get(name="crystal"):
        calls.append(name)
        if len(calls) == 1:
            raise mace.codes.CodeUnavailable("CRYSTAL is not available in this installation (a test)")
        return Backend()

    monkeypatch.setattr(mace.codes, "get", get)
    n = eng.detect_and_recover_errors()
    out = capsys.readouterr().out
    assert len(calls) == 2, out
    skipped = [c for c in ids if f"Recovery skipped for {c}: CRYSTAL is not available in this installation" in out]
    assert len(skipped) == 1, out
    assert handled == [c for c in ids if c not in skipped], out
    assert n == 1, out
