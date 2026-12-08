"""Rule B (S-71) for the schema flows: ``mace convert --code qe|lammps`` and ``mace next`` with piped answers write
nothing and end with status 2 after a refused answer (Q1's one check, ``piped_answers.stop_if_answers_refused``).
``mace_cli`` as a subprocess."""
import shutil

import pytest

from test_cli_code_qe import DIAMOND_CIF, child_env, mace
from test_cli_next import _qe_parent

REFUSED = "piped answer was refused, so the answers after it are out of step with the questions; nothing was written."


@pytest.fixture(autouse=True)
def _ase():
    pytest.importorskip("ase", reason="the QE and LAMMPS writers need ASE")



# --- Rule B: a refused piped answer writes nothing ---------------------------------------------------------------------

@pytest.mark.parametrize("code", ["qe", "lammps"])
def test_a_refused_piped_answer_in_convert_writes_nothing(tmp_path, code):
    work = tmp_path / "w"
    work.mkdir()
    shutil.copyfile(DIAMOND_CIF, work / "diamond.cif")
    p = mace(child_env(tmp_path), "convert", "--code", code, "--calc-type", "SP", "diamond.cif", cwd=work,
             stdin="9\n" + "\n" * 40)
    assert p.returncode == 2, (p.stdout[-2000:], p.stderr[-2000:])
    assert 'mace convert: answer 1 "9" was refused at' in p.stderr and REFUSED in p.stderr, p.stderr
    assert sorted(x.name for x in work.iterdir()) == ["diamond.cif"]


@pytest.mark.parametrize("stdin, where", [("9\n" + "\n" * 40, 'answer 1 "9"'), ("zz\n" + "\n" * 40, 'answer 1 "zz"')],
                         ids=["schema-question", "code-question"])
def test_a_refused_piped_answer_in_next_writes_nothing(tmp_path, stdin, where):
    out = _qe_parent(tmp_path, kind="SP")
    child = tmp_path / "child"
    child.mkdir()
    flags = ("--code", "qe") if where.endswith('"9"') else ()
    p = mace(child_env(tmp_path), "next", *flags, "--calc-type", "SP", str(out), cwd=child, stdin=stdin)
    assert p.returncode == 2, (p.stdout[-2000:], p.stderr[-2000:])
    assert "mace next: %s was refused at" % where in p.stderr and REFUSED in p.stderr, p.stderr
    assert list(child.iterdir()) == []
