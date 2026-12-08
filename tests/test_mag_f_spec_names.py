"""Two orderings of one magnetic study listed as two files of a workflow file are refused (MAG-SPEC §11.4, §12.2),
``mace_cli workflow --spec`` in check mode.

The study's files share their name (``NiO/AFM-1/NiO.mcif``, ``NiO/AFM-2/NiO.mcif``): they are two orderings of one
structure, which a version 1 workflow file does not run side by side, so the check refuses them with exit status 2 and the
sentence. Two files of one name from unrelated folders are two structures: accepted, each under the run name the
names table shows. The workflow files the repository ships still check as they did.
"""
import json
import shutil
import subprocess
import sys

import pytest

from conftest import REPO_ROOT
from helpers import MACE_CLI
from test_mag_b_study import NIO_CIF

pytest.importorskip("ase", reason="the CIF conversion reads CIF files with ASE")
pytest.importorskip("spglib", reason="the orderings are searched with spglib")

MCIF = REPO_ROOT / "tests" / "data" / "mcif" / "NiO_afm_R-3m.mcif"
REFUSAL = ("inputs.files: NiO/AFM-1/NiO.mcif and NiO/AFM-2/NiO.mcif are two orderings of one magnetic study: running "
           'them side by side needs a version 2 spec ("version": 2)')


def _env(tmp):
    import os
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MACE_HOME", "COLORTERM", "TERM",
                                                            "NO_COLOR", "MACE_WORKFLOW_ID")}
    env.update(HOME=str(tmp / "home"), MACE_SITE_CONFIG="none", MACE_FOLDER_SETTINGS="none", MACE_NO_BANNER="1",
               XDG_CONFIG_HOME=str(tmp / "xdg"), XDG_CACHE_HOME=str(tmp / "cache"), XDG_DATA_HOME=str(tmp / "data"))
    (tmp / "home").mkdir(exist_ok=True)
    return env


def _check(tmp, cwd, spec):
    return subprocess.run([sys.executable, str(MACE_CLI), "--no-banner", "workflow", "--spec", str(spec)],
                          cwd=str(cwd), env=_env(tmp), stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          timeout=600)


def _spec(root, files):
    (root / "spec.json").write_text(json.dumps({"version": 1, "inputs": {"type": "cif", "files": files},
                                                "template": "basic_opt"}))
    return root / "spec.json"


def _study(root):
    """NiO's two antiferromagnetic orderings up to 2x written as a study (``mace.magnetic.study.write``)."""
    from mace.magnetic import cli, study
    (root / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    req = study.Request(order="antiferromagnetic", cell="2x", pick="all")
    st = study.plan(cli.read_structure(root / "NiO.cif"), req, code="crystal", source=root / "NiO.cif")
    written = study.write(st, study.pick(st), root, name="NiO")
    assert [e["id"] for e, _, _ in written] == ["AFM-1", "AFM-2"]


def test_two_orderings_of_one_study_are_refused(tmp_path):
    root = tmp_path / "wf"
    root.mkdir()
    _study(root)
    p = _check(tmp_path, root, _spec(root, ["NiO/AFM-1/NiO.mcif", "NiO/AFM-2/NiO.mcif"]))
    assert p.returncode == 2, p.stdout[-3000:] + p.stderr[-3000:]
    assert REFUSAL in p.stderr, p.stderr[-3000:]
    assert not (root / "workflow_configs").exists() or not list((root / "workflow_configs").glob("workflow_plan_*"))


def test_one_ordering_of_a_study_is_accepted(tmp_path):
    root = tmp_path / "wf"
    root.mkdir()
    _study(root)
    p = _check(tmp_path, root, _spec(root, ["NiO/AFM-2/NiO.mcif"]))
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]


def test_two_files_of_one_name_from_unrelated_folders_are_two_structures(tmp_path):
    root = tmp_path / "wf"
    (root / "A").mkdir(parents=True)
    (root / "B").mkdir()
    (root / "A" / "NiO.cif").write_text(NIO_CIF, encoding="utf-8")
    shutil.copyfile(MCIF, root / "B" / "NiO.mcif")
    p = _check(tmp_path, root, _spec(root, ["A/NiO.cif", "B/NiO.mcif"]))
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    lines = p.stdout.splitlines()
    assert lines[0] == "Inputs: 2 files.", p.stdout[:2000]
    shown = [x.split()[:2] for x in lines[2:4]]
    assert sorted(shown) == [["A/NiO.cif", "NiO_A"], ["B/NiO.mcif", "NiO_B"]], p.stdout[:2000]


@pytest.mark.parametrize("spec", sorted((REPO_ROOT / "examples" / "workflows").glob("*.json")), ids=lambda p: p.name)
def test_the_shipped_workflow_files_still_check(spec, tmp_path):
    p = _check(tmp_path, spec.parent, spec)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    assert "orderings of one study" not in p.stdout + p.stderr
