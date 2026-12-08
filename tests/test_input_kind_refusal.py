"""An input of another code whose calculation MACE does not set up is refused with its reason, never run as an SP.

QE's ``calculation = 'nscf'`` (and ``'bands'``, ``'md'``, ``'vc-md'``) has no MACE kind (``QEBackend.calc_kind_of_input``
is None for it). ``mace submit``, ``mace run`` and the callback's ``register_run`` took such an input for an SP; they
refuse it now with the reason of the code's own schema row (``key_refusal``: QE's NOT_YET for BAND and DOSS, NOT_RUN
for MD), through ``mace.codes.input_kind.kind_or_refusal``. QE submission is new in 1.1.7, so no 1.1.6 behavior
changes.

The input is PQ-B's golden ``diamond_sp`` (``tests/data/qe/golden_inputs/diamond_sp/job.pwi``, ``calculation =
'scf'``) with that one line changed; every expected text is read from the code at run time.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import REPO_ROOT
from fake_slurm import FakeSlurm
from test_cli_code_qe import child_env, user_site

GOLDEN = REPO_ROOT / "tests" / "data" / "qe" / "golden_inputs" / "diamond_sp"
NAME = "diamond_nscf"


def _input(folder, calculation):
    """The golden's three files under ``NAME``, its ``calculation`` line set to ``calculation``."""
    folder.mkdir(parents=True, exist_ok=True)
    for p in GOLDEN.iterdir():
        shutil.copyfile(p, folder / p.name.replace("job", NAME, 1))
    pwi = folder / (NAME + ".pwi")
    text, n = re.subn(r"(?m)^(\s*calculation\s*=\s*)'scf'", r"\g<1>'%s'" % calculation, pwi.read_text())
    if n == 0:          # the golden leaves calculation at pw.x's default 'scf' (INPUT_PW)
        text, n = re.subn(r"(?mi)^&CONTROL\s*$", "&CONTROL\n  calculation = '%s'" % calculation, text, count=1)
    assert n == 1, text[:400]
    pwi.write_text(text)
    return pwi


def _reason(calculation):
    from mace import codes
    from mace.codes.input_kind import kind_or_refusal
    pwi = Path("x.pwi")
    text = "&CONTROL\n  calculation = '%s'\n/\nATOMIC_POSITIONS crystal\nC 0 0 0\n" % calculation
    kind, why = kind_or_refusal(codes.get("qe"), pwi, text)
    assert kind is None and why
    return why


def _mace(env, *args, cwd):
    return subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", *args], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=300)


@pytest.mark.parametrize("calculation", ["nscf", "bands", "md", "vc-md"])
def test_the_reason_is_the_codes_own(calculation):
    from mace import codes
    why = _reason(calculation)
    assert why == codes.get("qe").key_refusal("calculation", calculation)       # the schema row's own text


def test_mace_submit_refuses_an_nscf_input_and_writes_no_script(tmp_path):
    work = tmp_path / "run"
    pwi = _input(work, "nscf")
    fake = FakeSlurm(tmp_path / "fs")
    env = child_env(tmp_path, user_site(tmp_path), PATH=fake.env["PATH"], FAKE_SLURM_STATE=fake.env["FAKE_SLURM_STATE"],
                    FAKE_SLURM_LOG=fake.env["FAKE_SLURM_LOG"])
    proc = _mace(env, "submit", "--nosubmit", pwi.name, cwd=work)
    (tmp_path / "transcript.txt").write_text(proc.stdout + proc.stderr, encoding="utf-8")
    assert proc.returncode == 2, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert f"{pwi.name}: {_reason('nscf')}" in proc.stderr
    assert not list(work.glob("*.sh")) and fake.calls("sbatch") == []


def test_mace_run_refuses_it(tmp_path):
    work = tmp_path / "run"
    pwi = _input(work, "bands")
    env = child_env(tmp_path, user_site(tmp_path))
    proc = _mace(env, "run", "--dry-run", pwi.name, cwd=work)
    assert proc.returncode == 2, proc.stdout[-2000:] + proc.stderr[-2000:]
    assert f"{pwi.name}: {_reason('bands')}" in proc.stderr
    assert not list(work.glob("*.sh"))


def test_register_run_refuses_it(tmp_path, monkeypatch):
    from mace.core.refusal import RefusedError
    from mace.queue.manager import EnhancedCrystalQueueManager
    site = tmp_path / "site.toml"
    site.write_text(user_site(tmp_path))
    monkeypatch.setenv("MACE_SITE_CONFIG", str(site))
    work = tmp_path / "run"
    pwi = _input(work, "md")
    mgr = EnhancedCrystalQueueManager(d12_dir=str(work), db_path=str(work / "materials.db"), enable_tracking=True,
                                      organize_outputs=False)
    with pytest.raises(RefusedError) as exc:
        mgr.register_run(pwi, work_dir=work, status="submitted")
    assert exc.value.refusals[0].reason == f"{pwi.name}: {_reason('md')}"
    assert mgr.db.get_all_calculations() == []
