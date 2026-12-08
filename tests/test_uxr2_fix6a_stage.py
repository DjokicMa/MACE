"""UXR2-FIX6a row 6 (U6-EH-8): only the folders MACE stages for itself count as a stage of the names rule
(``mace.core.names.is_stage``): a folder named ``.mace-*``, a folder MACE made in the temporary folder (the
``mace_*`` and ``mace-*`` folders of its ``tempfile`` calls) and what lies in them, or the variable
``MACE_NAMES_STAGE``. Before, every folder under the temporary folder counted, so a project kept under ``$TMPDIR``
(a job's local scratch on many clusters) got 1.1.6's overwrite and no ``.mace_names.json``.

The command runs as ``tests/test_names_tools_opt2d3.py`` runs it (``mace_cli opt2d3`` as a subprocess, the suite's
diamond outputs), with the project inside the folder ``TMPDIR`` names.
"""
import json
import tempfile

from helpers import mace_env, run_mace
from test_names_tools_opt2d3 import RECORD, files, two_folders


def test_a_project_in_the_temporary_folder_gets_its_names_and_record(tmp_path):
    p = two_folders(tmp_path)
    env = mace_env(tmp_path / "env", MACE_FOLDER_SETTINGS="none", TMPDIR=str(tmp_path))
    for out in ("A/NiO_sp.out", "B/NiO_sp.out"):
        proc = run_mace("opt2d3", "-i", out, "-t", "DOSS", "-o", "props", "--non-interactive", cwd=p, env=env,
                        stdin=None)
        assert proc.returncode == 0, proc.stdout + proc.stderr
    assert files(p / "props") == [RECORD, RECORD + ".lock", "NiO_B_doss.d3", "NiO_B_doss.f9", "NiO_B_doss.handoff",
                                  "NiO_doss.d3", "NiO_doss.f9", "NiO_doss.handoff"], proc.stdout
    record = json.loads((p / "props" / RECORD).read_text())["names"]
    assert record["NiO_B_doss.d3"]["source"] == "../B/NiO_sp.out"


def test_only_the_folders_mace_makes_in_the_temporary_folder_are_stages(tmp_path, monkeypatch):
    from mace.core import names as N
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.delenv(N.STAGE_ENV, raising=False)
    assert not N.is_stage(tmp_path / "project" / "props")
    assert not N.is_stage(tmp_path)
    for made in (tempfile.mkdtemp(prefix="mace_gui_deck_"), tempfile.mkdtemp(prefix="mace-next-")):
        assert N.is_stage(made) and N.is_stage(f"{made}/props")
    assert N.is_stage(tmp_path / "project" / ".mace-decks-x")
