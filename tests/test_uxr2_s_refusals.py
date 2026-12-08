"""U-251, U-239, U-244: refusals of ``mace analyze`` and ``mace monitor`` (UXR2-s rows 9b, 10, 12; S-20f).

- ``mace analyze`` alone, and ``mace analyze bogus x.cif``: one sentence on stderr, exit status 2 (0 in 1.1.6,
  with a usage line).
- ``mace monitor --status --json``: "--status has no JSON form", exit status 2 (0 with the text in 1.1.6).
- ``mace analyze --convergence`` on another code's output (a Quantum ESPRESSO ``.pwo``, a LAMMPS log): it reads
  CRYSTAL outputs and names the code the file is from, exit status 2 (1.1.6 printed a CRYSTAL verdict and 0); a
  CRYSTAL output is read as before.

Every case runs ``mace_cli`` as a subprocess on the example suite's files.
"""
import lzma
import shutil
import subprocess
import sys

import pytest

from helpers import MACE_CLI, REPO_ROOT, mace_env

SUITE = REPO_ROOT / "examples" / "suite"


def _mace(tmp_path, cwd, *args):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", *args], cwd=str(cwd),
                          env=mace_env(tmp_path, MACE_SITE_CONFIG="none", USER="tester", COLUMNS="80"),
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600)


def _work(tmp_path):
    d = tmp_path / "work"
    d.mkdir()
    return d


def test_analyze_alone_names_what_it_needs(tmp_path):
    p = _mace(tmp_path, _work(tmp_path), "analyze")
    assert p.stderr.strip() == "mace analyze: name a tool or --extract-properties DIR (mace analyze --help)", p.stderr
    assert p.stdout.strip() == ""
    assert p.returncode == 2


def test_analyze_with_an_unknown_tool_names_it(tmp_path):
    p = _mace(tmp_path, _work(tmp_path), "analyze", "bogus", "x.cif")
    assert p.stderr.strip() == "mace analyze: 'bogus' is not an analysis tool. mace analyze --help lists them.", \
        p.stderr
    assert p.stdout.strip() == ""
    assert p.returncode == 2


@pytest.mark.parametrize("argv", [("monitor", "--status", "--json"), ("status", "--json")])
def test_monitor_status_has_no_json_form(tmp_path, argv):
    work = _work(tmp_path)
    p = _mace(tmp_path, work, *argv)
    assert p.stderr.strip().splitlines()[-1] == "mace monitor: --status has no JSON form", p.stderr
    assert p.returncode == 2
    assert sorted(x.name for x in work.iterdir()) == []


@pytest.mark.parametrize("rel, product", [
    ("qe/2-dense-3d/NiO/SP/NiO_afm_R-3m_dft_qe_sp_PBE_pdnc04.pwo", "Quantum ESPRESSO"),
    ("lammps/2-dense-3d/diamond/SP/diamond_ff_lmp_sp_UFF4MOF.log", "LAMMPS"),
])
def test_convergence_refuses_another_codes_output(tmp_path, rel, product):
    work = _work(tmp_path)
    shutil.copy(SUITE / rel, work)
    name = (SUITE / rel).name
    p = _mace(tmp_path, work, "analyze", "--convergence", name)
    assert p.stderr.strip() == f"mace analyze --convergence: reads CRYSTAL outputs; {name} is a {product} output.", \
        p.stderr
    assert p.stdout.strip() == "", p.stdout
    assert p.returncode == 2


def test_convergence_reads_a_crystal_output_as_before(tmp_path):
    work = _work(tmp_path)
    src = SUITE / "1-porous" / "SOD" / "OPT" / "SOD_opt.out.xz"
    (work / "SOD_opt.out").write_bytes(lzma.decompress(src.read_bytes()))
    p = _mace(tmp_path, work, "analyze", "--convergence", "SOD_opt.out")
    assert p.returncode == 0, p.stderr
    assert "reads CRYSTAL outputs" not in p.stderr and p.stdout.strip(), p.stdout
