"""The input's name is checked before the first question (U-318, UXR-CLI-331).

``mace next`` for an SP whose input already exists refused only after every question was answered; the refusal now
comes first, and when the name is the finished parent run's own input it says to give --output-dir. ``mace_cli`` as
a subprocess: the first ``mace next`` writes the SP's input, a second one meets it; that SP, finished (the parent's
pw.x output under its name), is then the parent of another SP of the same name."""
import shutil

from test_cli_code_qe import child_env, mace
from test_cli_next import _qe_parent

EXISTS = "exists: rename it, move it, or give --overwrite"
OWN = "(the parent's own input has this name: give --output-dir DIR)"


def _files(folder):
    return {p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file()}


def _next(tmp_path, out, folder):
    return mace(child_env(tmp_path), "next", "--code", "qe", "--calc-type", "SP", str(out), cwd=folder,
                stdin="\n" * 40)


def test_an_existing_name_is_refused_before_any_question(tmp_path):
    out = _qe_parent(tmp_path, kind="SP")
    child = tmp_path / "child"
    child.mkdir()
    first = _next(tmp_path, out, child)
    assert first.returncode == 0, (first.stdout[-2000:], first.stderr[-2000:])
    before = _files(child)
    again = _next(tmp_path, out, child)
    assert again.returncode == 2, (again.stdout[-2000:], again.stderr[-2000:])
    assert EXISTS in again.stderr and OWN not in again.stderr, again.stderr
    assert "Select QE" not in again.stdout and "keep these default settings" not in again.stdout, again.stdout[-2000:]
    assert _files(child) == before

    (pwi,) = child.glob("*.pwi")                 # that SP, finished: the next SP of it has its own input's name
    shutil.copyfile(out, pwi.with_suffix(out.suffix))
    before = _files(child)
    own = _next(tmp_path, pwi.with_suffix(out.suffix), child)
    assert own.returncode == 2, (own.stdout[-2000:], own.stderr[-2000:])
    assert "%s %s" % (EXISTS, OWN) in own.stderr, own.stderr
    assert "Select QE" not in own.stdout, own.stdout[-2000:]
    assert _files(child) == before
