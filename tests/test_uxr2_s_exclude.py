"""U-443: ``mace submit``'s node-exclusion lines (UXR2-s row 14).

``--exclude-amd20`` says in one line which nodes it excludes ("Excluding the AMD20 nodes (--exclude=...).") and
``--exclude-type TYPE`` the same with the count; no "Exclude string:" line, no "Querying SLURM ..." and "Found N
nodes" lines, no line that starts with an empty line. The job scripts are written as before (the same
``#SBATCH --exclude=`` and ``--constraint=`` directives).

Every case runs ``mace submit --nosubmit`` through ``mace_cli`` against the fake SLURM of
``tests/test_fix_p3a_queue_site.py`` (its node table: amr-000, amr-001, nvf-000).
"""
import os
import re
import shutil
import subprocess
import sys

import listed_fix_w12_amd20 as A
from conftest import REPO_ROOT
from fake_slurm import FakeSlurm
from test_array_default_path_golden import _env as submit_env
from test_fix_p3a_queue_site import FEATURES, SUITE_SP, _directives
from test_submit_code_inputs import lammps_input
from test_submitqe_template import FIXTURE_SITE


def _submit(tmp_path, cwd, *args, features=None):
    fake = FakeSlurm(tmp_path / "fs", {"nodes": A.NODES})
    env = submit_env(tmp_path, fake)
    site = tmp_path / "site.toml"
    site.write_text(FIXTURE_SITE + (f'[crystal]\nnode_features = "{features}"\n' if features else ""),
                    encoding="utf-8")
    env["MACE_SITE_CONFIG"] = str(site)
    env["MACE_QE_PSEUDO_ROOT"] = os.environ.get("MACE_QE_PSEUDO_ROOT", "")
    p = subprocess.run([sys.executable, str(REPO_ROOT / "mace_cli"), "--no-banner", "submit", "--nosubmit", *args],
                       cwd=str(cwd), env=env, input="", capture_output=True, text=True, timeout=600)
    return p, p.stdout + p.stderr


def _no_old_lines(out):
    assert "Exclude string:" not in out and "Excluding all AMD20 nodes" not in out, out[-3000:]
    assert "Querying SLURM for all" not in out and "Found 2 nodes" not in out, out[-3000:]


def test_exclude_amd20_on_a_lammps_input_says_it_in_one_line(tmp_path):
    inp = lammps_input(tmp_path / "w", "job")
    p, out = _submit(tmp_path, inp.parent, "--exclude-amd20", inp.name)
    assert p.returncode == 0, out[-3000:]
    assert f"Excluding the AMD20 nodes (--exclude={A.AMD20})." in out, out[-3000:]
    _no_old_lines(out)
    assert _directives(inp.with_suffix(".sh")) == ([A.AMD20], [])


def test_exclude_amd20_on_a_crystal_deck_says_it_in_one_line(tmp_path):
    d = tmp_path / "w"
    d.mkdir()
    shutil.copyfile(SUITE_SP, d / "diamond_sp.d12")
    p, out = _submit(tmp_path, d, "--exclude-amd20", "diamond_sp.d12")
    assert p.returncode == 0, out[-3000:]
    assert f"Excluding the AMD20 nodes (--exclude={A.AMD20})." in out, out[-3000:]
    _no_old_lines(out)
    assert _directives(d / "diamond_sp.sh") == ([A.AMD20], [])


def test_the_node_types_line_starts_no_empty_line(tmp_path):
    d = tmp_path / "w"
    d.mkdir()
    shutil.copyfile(SUITE_SP, d / "diamond_sp.d12")
    p, out = _submit(tmp_path, d, "--exclude-amd20", "diamond_sp.d12", features=FEATURES)
    assert p.returncode == 0, out[-3000:]
    # the line is the note itself, not a note mark alone on a line and the text under it
    lines = p.stdout.splitlines()
    k = next(i for i, ln in enumerate(lines) if "Keeping CRYSTAL jobs to the node types" in ln)
    assert lines[k].startswith("[i] Keeping CRYSTAL jobs"), p.stdout[-3000:]
    assert k == 0 or lines[k - 1].strip() not in ("", "[i]"), p.stdout[-3000:]
    assert _directives(d / "diamond_sp.sh") == ([], [FEATURES])


def test_exclude_type_says_the_count_in_one_line(tmp_path):
    d = tmp_path / "w"
    d.mkdir()
    shutil.copyfile(SUITE_SP, d / "diamond_sp.d12")
    p, out = _submit(tmp_path, d, "--exclude-type", "amr", "diamond_sp.d12")
    assert p.returncode == 0, out[-3000:]
    assert re.search(r"Excluding the 2 'amr' nodes \(--exclude=\S+\)\.", out), out[-3000:]
    _no_old_lines(out)
