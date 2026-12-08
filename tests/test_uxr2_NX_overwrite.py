"""``mace next --overwrite`` on the finished parent's own input is refused: status 2, nothing written, one sentence
pointing to ``--output-dir DIR`` (decided on UXR2-w2's question). ``mace_cli`` as a subprocess:
a QE SP written by ``mace next``, finished (the parent's output under its name), is the parent of the next SP."""
import shutil

import pytest

from test_cli_code_qe import child_env, mace
from test_cli_next import _qe_parent

KEPT = "{file} is the input of the finished parent run, which --overwrite does not replace: give --output-dir DIR"


@pytest.fixture(autouse=True)
def _ase():
    pytest.importorskip("ase", reason="the QE writer needs ASE")


def _files(folder):
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file()}


@pytest.mark.parametrize("batch", [(), ("--batch",)], ids=["asked", "batch"])
def test_overwrite_on_the_parents_own_input_is_refused(tmp_path, batch):
    out = _qe_parent(tmp_path, kind="SP")
    child = tmp_path / "child"
    child.mkdir()
    first = mace(child_env(tmp_path), "next", "--code", "qe", "--calc-type", "SP", "--batch", str(out), cwd=child)
    assert first.returncode == 0, first.stderr[-2000:]
    (pwi,) = child.glob("*.pwi")                 # that SP, finished: the next SP of it has its own input's name
    shutil.copyfile(out, pwi.with_suffix(out.suffix))
    before = _files(child)
    own = mace(child_env(tmp_path), "next", "--code", "qe", "--calc-type", "SP", "--overwrite", *batch,
               str(pwi.with_suffix(out.suffix)), cwd=child, stdin="\n" * 40)
    assert own.returncode == 2, (own.stdout[-2000:], own.stderr[-2000:])
    said = " ".join(own.stderr.split())
    assert KEPT.format(file=pwi.name) in said, said
    assert "Select QE" not in own.stdout and "keep these default settings" not in own.stdout, own.stdout[-2000:]
    assert _files(child) == before
