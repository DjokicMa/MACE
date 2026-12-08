"""The inert method record of `mace calc` and `mace preopt` provenance (CORE CS2-CS3; P2-G): the keys
``method_descriptor``, ``method_fingerprint`` and ``calculation`` through the real mace_cli, including a
``--model-file`` run and forced failures (a run never fails because of them)."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("ase")
pytest.importorskip("spglib")
import calc_fixtures as CF  # noqa: E402
from calc_fixtures import preopt_sandbox  # noqa: E402,F401

CLI = CF.REPO / "mace_cli"
NEW = {"method_descriptor", "method_fingerprint", "calculation"}
# today's keys: tasks.provenance and Backend.provenance (the optional ones only when present)
TODAY = {"backend", "backend_label", "method", "method_label", "license", "citation", "note", "tool",
         "mace_version", "task", "settings", "utc"}
OPTIONAL = {"device_text", "versions", "code_version"}


def mace(*args, cwd=None, env=None, timeout=300):
    e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_XTB", "MACE_DFTB", "MACE_MLIP_PYTHON")}
    e.update(env or {})
    p = subprocess.run([sys.executable, str(CLI), "--no-banner", *args], cwd=cwd, env=e, capture_output=True,
                       text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


@pytest.fixture
def cif(tmp_path):
    p = tmp_path / "NaCl.cif"
    shutil.copy(CF.F.EXAMPLES / "NaCl.cif", p)
    return p


def _prov(path):
    return json.loads(path.read_text())["provenance"]


def _plain_keys(p):
    assert not (set(p) - NEW) - TODAY - OPTIONAL, set(p)
    assert TODAY <= set(p)


def test_uff_eqeq_and_md_runs_record_the_method(cif, tmp_path):
    from mace import methods
    out = tmp_path / "out"
    rc, _, err = mace("calc", "sp", str(cif), "-b", "uff", "-o", str(out))
    assert rc == 0, err
    p = _prov(out / "NaCl_uff-uff4mof_sp.json")
    assert set(p) - OPTIONAL == TODAY | NEW
    assert p["method_descriptor"] == methods.descriptor("UFF4MOF").to_dict()
    assert p["method_fingerprint"] == methods.descriptor("UFF4MOF").fingerprint()
    assert p["calculation"] == {"code": "ase", "calc_type": "SP"}
    rc, _, err = mace("calc", "charges", str(cif), "-o", str(out))
    assert rc == 0, err
    p = _prov(out / "NaCl_eqeq-eqeq_charges.json")
    assert set(p) - OPTIONAL == TODAY | NEW
    assert p["method_descriptor"] == methods.descriptor("EQeq").to_dict()
    assert p["calculation"] == {"code": "ase", "calc_type": "SP"}
    rc, _, err = mace("calc", "md", str(cif), "-b", "uff", "--md-steps", "20", "--interval", "10", "--seed", "1",
                      "-o", str(out))
    assert rc == 0, err
    p = _prov(out / "NaCl_uff-uff4mof_md.json")
    assert set(p) - OPTIONAL == TODAY | NEW
    assert p["calculation"] == {"code": "ase", "calc_type": "MD"}
    assert p["method_descriptor"]["name"] == "UFF4MOF"


def test_model_file_run_records_the_file_by_content(cif, tmp_path):
    f = tmp_path / "my-mace-off23.model"
    f.write_bytes(b"a model file the user supplies")
    py = CF.F.make_fake_python(tmp_path / "venv")
    rc, out, err = mace("calc", "sp", str(cif), "-b", "mlip", "--model-file", str(f), "--model-backend", "mace-torch",
                        "--model-license-ok", "--device", "cpu", "-o", str(tmp_path / "out"),
                        env={"MACE_MLIP_PYTHON": str(py), "FAKE_ENV_LOG": str(tmp_path / "env.json")})
    assert rc == 0 and "Traceback" not in err, err
    p = _prov(tmp_path / "out" / "NaCl_mlip-user-my-mace-off23.model_sp.json")
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    assert p["method_descriptor"]["name"] == "user:" + sha and p["method_descriptor"]["source"] == "user"
    assert p["method_descriptor"]["method_class"] == "mlip"
    assert p["calculation"] == {"code": "mlip", "calc_type": "SP"} and p["method_fingerprint"]


FORCED = textwrap.dedent("""
    import runpy, sys
    import mace.codes, mace.methods
    what = sys.argv[1]
    def boom_value(*a, **k):
        raise ValueError("CS2: forced")
    def boom_key(*a, **k):
        raise KeyError("forced")
    if what == "cs2":
        mace.methods.calculation_from_calcspec = boom_value
    else:
        mace.codes.code_for_backend = boom_key
    sys.argv = ["mace_cli", "--no-banner"] + sys.argv[2:]
    runpy.run_path(%r, run_name="__main__")
""" % str(CLI))


@pytest.mark.parametrize("what", ["cs2", "code"])
def test_a_failing_record_never_fails_the_run(cif, tmp_path, what):
    script = tmp_path / "forced.py"
    script.write_text(FORCED)
    out = tmp_path / "out"
    e = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    e["PYTHONPATH"] = str(CF.REPO)
    p = subprocess.run([sys.executable, str(script), what, "calc", "sp", str(cif), "-b", "uff", "-o", str(out)],
                       env=e, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0 and "Traceback" not in p.stderr, p.stderr
    prov = _prov(out / "NaCl_uff-uff4mof_sp.json")
    assert not NEW & set(prov)
    assert TODAY <= set(prov) and not set(prov) - TODAY - OPTIONAL


def test_preopt_records_the_method(tmp_path):
    from mace import methods
    from mace.preopt import core, marker
    import preopt_fixtures as PF
    work = tmp_path / "work"
    work.mkdir()
    shutil.copy(PF.EXAMPLES / "NaCl.cif", work / "NaCl.cif")
    env = {"MACE_MLIP_PYTHON": str(PF.make_fake_python(tmp_path / "venv")), "FAKE_HELLO_LOG": str(tmp_path / "h.log")}
    rc, out, err = mace("preopt", "NaCl.cif", "--method", "mlip:chgnet-0.3.0", cwd=work, env=env)
    assert rc == 0, err
    p = json.loads((work / "NaCl_preopt.json").read_text())
    d = methods.descriptor("chgnet-0.3.0")
    assert p["method_descriptor"] == d.to_dict() and p["method_fingerprint"] == d.fingerprint()
    assert p["calculation"] == {"code": "mlip", "calc_type": "OPT"}
    cif = (work / "NaCl_preopt.cif").read_text()
    assert marker.line("mlip:chgnet-0.3.0", "chgnet-0.3.0") in cif.splitlines()
    shutil.copy(PF.EXAMPLES / "Si.cif", work / "Si.cif")
    rc, out, err = mace("preopt", "Si.cif", cwd=work)
    assert rc == 0, err
    p = json.loads((work / "Si_preopt.json").read_text())
    assert not NEW & set(p) and p["method_ran"] == "springs"
    assert marker.line("springs") in (work / "Si_preopt.cif").read_text().splitlines()
    # GFN-FF needs the xtb program: the same record from a result that ran it (its tier is stubbed elsewhere)
    r = core.preoptimize(PF.wurtzite(), "springs")
    r.method_ran = "gfnff"
    p = core.provenance(r)
    g = methods.descriptor("GFN-FF")
    assert p["method_descriptor"] == g.to_dict() and p["calculation"] == {"code": "xtb", "calc_type": "OPT"}
